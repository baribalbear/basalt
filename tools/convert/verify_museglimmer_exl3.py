"""Read a museglimmer EXL3 pack back against the EXL3 checkpoint it was built from (checkpoint_museglimmer_exl3.py):
every section's SHA-256, the sources and config.json against the meta, the tensor table against the plan, and
every byte independently: each exl3 blob's trellis, suh and svh against the checkpoint's (nothing is requantized,
so the comparison is byte for byte), the embedding and the norms against the checkpoint's, and -- with
--vision-from / --drafter -- the tower's and drafter's tensors against their releases. Writes nothing; returns
True when everything agrees. Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint_museglimmer as M  # noqa: E402
import checkpoint_museglimmer_exl3 as EX  # noqa: E402
import checkpoint_museglimmer_drafter as D  # noqa: E402
import checkpoint_museglimmer_drafter_exl3 as DEX  # noqa: E402
import checkpoint_museglimmer_vision as V  # noqa: E402
import convert_job  # noqa: E402
import exl3_checkpoint as E  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import SECTION_ALIGN, ModelFile, Stream  # noqa: E402


def _same_bytes(path, off, want: bytes, what: str, problems: list[str]) -> None:
    with open(path, "rb") as f:
        f.seek(off)
        got = f.read(len(want))
    if got != want:
        problems.append(f"{what}: bytes differ from the checkpoint")
        print("  FAIL", what, flush=True)


def verify(pack: str, checkpoint: str, drafter: str | None = None, vision_from: str | None = None,
           embedding_from: str | None = None) -> bool:
    t0 = time.time()
    problems: list[str] = []

    def bad(msg):
        problems.append(msg)
        print("  FAIL", msg, flush=True)

    m = ModelFile(pack)
    meta = json.loads(m.read("meta"))
    if meta.get("arch") != M.ARCH:
        raise S.ConvertError(f"{pack}: arch {meta.get('arch')!r}, not {M.ARCH}")
    if meta.get("exl3", {}).get("format") != "exl3 mul1 v1":
        bad("meta.exl3 does not name exl3 mul1 v1")
    E.Exl3Checkpoint(checkpoint)
    ck = M.Checkpoint(checkpoint)
    print(f"{pack}: {len(m.names())} sections, {m.total_bytes} bytes; checkpoint {len(ck.shards)} shards, {len(ck.t)} tensors")
    for n in m.names():
        off, size = m.section(n)
        ok = m.verify(n)
        print(f"  {n:<24} {off:>16} {size:>16}  {'sha256 ok' if ok else 'sha256 MISMATCH'}")
        if not ok or off % SECTION_ALIGN:
            bad(f"section {n}: " + ("checksum differs" if not ok else "not 2 MiB aligned"))
    have = {s["path"]: s for s in meta.get("sources", [])}
    for p in ck.shards:
        s = have.pop(p.name, None)
        if s is None:
            bad(f"{p.name}: not a source of the pack")
        elif s["size"] != p.stat().st_size or s["fingerprint_sha256_first_last_64mib_and_size"] != convert_job.fingerprint(p):
            bad(f"{p.name}: differs from the source the pack records")
    for name in have:
        bad(f"{name}: a source of the pack the checkpoint lacks")
    if meta["checkpoint"]["config_sha256"] != hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest():
        bad("config.json: differs from the one the pack was built from")

    g = EX._geometry(ck)
    dck = None
    if ("drafter" in meta) != bool(drafter):
        bad("the pack carries a drafter: give --drafter DIR" if drafter is None else "the pack carries no drafter")
    elif drafter:
        dck = M.Checkpoint(drafter, single=True)
        if meta["drafter"]["config_sha256"] != hashlib.sha256((dck.dir / "config.json").read_bytes()).hexdigest():
            bad("drafter config.json: differs from the one the pack was built from")
    vck = None
    if ("vision" in meta) != bool(vision_from):
        bad("the pack's tower is another release's: give --vision-from DIR" if vision_from is None
            else "the pack records no --vision-from release")
    elif vision_from:
        vck = M.Checkpoint(vision_from)
        if meta["vision"]["config_sha256"] != hashlib.sha256((vck.dir / "config.json").read_bytes()).hexdigest():
            bad("--vision-from config.json: differs from the one the pack was built from")
    eck = None
    if ("embedding" in meta) != bool(embedding_from):
        bad("the pack's embedding is the NVFP4 release's: give --embedding-from DIR" if embedding_from is None
            else "the pack records no --embedding-from release")
    elif embedding_from:
        eck = M.Checkpoint(embedding_from)
        if meta["embedding"]["config_sha256"] != hashlib.sha256((eck.dir / "config.json").read_bytes()).hexdigest():
            bad("--embedding-from config.json: differs from the one the pack was built from")

    blobs = EX.plan_blobs(ck, g)
    plan = EX.gguf_plan(ck, g, dck, vck, eck)
    drafter_blobs = DEX.plan_blobs(dck, plan.dg) if dck is not None and DEX.is_exl3(dck) else []
    blobs += drafter_blobs
    if plan.vision_exl3 is not None:
        import checkpoint_museglimmer_vision_exl3 as VEX
        blobs += VEX.plan_blobs(ck, plan.vision_exl3)
        if "vision_exl3" not in meta:
            bad("the checkpoint's EXL3 vision tower is not recorded in the meta")
    want = {n: t for n, t in meta["tensors"].items() if t.get("section") == "gguf"}
    if list(want) != [it[0] for it in plan.items]:
        bad("the gguf tensor table's names or order differ from the checkpoint's plan")
    gpath, goff, _ = m.at("gguf")
    for it, t in zip(plan.items, want.values()):
        name, type_name, ne, _, how, _ = it
        if (t["type"], t["shape"], t["bytes"], t["how"]) != (type_name, [int(x) for x in ne],
                                                             M.Plan.type_bytes(type_name, ne), how):
            bad(f"{name}: tensor table differs from the plan")
            continue
        data = plan.tensor_bytes(it)
        _same_bytes(gpath, goff + t["offset"],
                    data if isinstance(data, bytes) else b"".join(data.chunks), name, problems)

    xpath, xoff, _ = m.at("exl3")
    layout = m.read("exl3.layout").decode()
    lines = layout.splitlines()
    if not lines or lines[0] != "# exl3 mul1 v1 codebook=mul1 tile_order=checkpoint hadamard=128":
        bad("exl3.layout header differs")
    if len(lines) - 1 != len(blobs):
        bad("exl3.layout does not list every blob")
    for b, line in zip(blobs, lines[1:]):
        want_line = (f"{b.pack_name}.weight k2={b.k2} K={b.K} rows={b.rows} "
                     f"offset={meta['tensors'][b.pack_name + '.weight']['offset']} bytes={b.nbytes}")
        if line != want_line:
            bad(f"{b.pack_name}: exl3.layout line differs: {line!r} != {want_line!r}")
        t = meta["tensors"][b.pack_name + ".weight"]
        if (t["type_id"], t["shape"], t["bytes"], t.get("k2")) != (b.type_id, [b.K, b.rows], b.nbytes, b.k2):
            bad(f"{b.pack_name}: tensor table differs from the plan")
            continue
        pos = xoff + t["offset"]
        for p, off, n in b.parts(dck if b in drafter_blobs else ck):
            with open(p, "rb") as f:
                f.seek(off)
                src = f.read(n)
            _same_bytes(xpath, pos, src, f"{b.pack_name}", problems)
            pos += n
    print(f"verify: {len(problems)} problems in {time.time() - t0:.1f} s")
    return not problems


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--drafter")
    ap.add_argument("--vision-from")
    ap.add_argument("--embedding-from")
    a = ap.parse_args()
    sys.exit(0 if verify(a.pack, a.checkpoint, a.drafter, a.vision_from, a.embedding_from) else 1)
