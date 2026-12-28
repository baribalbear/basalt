"""A museglimmer pack from an EXL3 (ExLlamaV3) checkpoint of Muse Glimmer 1.5: the text projections as native
EXL3 mul1 trellis blobs in a new `exl3` section, the token embedding and the norms as stored, the output head
as a trellis blob, and -- with --vision-from and --drafter -- the NVFP4 release's vision tower and DFlash 2
drafter byte for byte (checkpoint_museglimmer.py's MXFP8 path takes the tower the same way). Without
--vision-from, a checkpoint carrying its own EXL3 vision tower keeps it: its projections become exl3 blobs
(checkpoint_museglimmer_vision_exl3.py), its norms and biases BF16 as stored. An EXL3 --drafter instead puts its
projections in the exl3 section as mul1 blobs (checkpoint_museglimmer_drafter_exl3.py).

Nothing is requantized. Every projection's trellis, suh and svh bytes are copied as stored, in checkpoint tile
order, and the engine decodes them on the fly (the format is in exl3.py; the decode kernel is the follow-up
this converter's pack format is designed for). The checkpoint is validated with exl3_checkpoint.py first, so a
non-mul1 codebook or a short tensor is refused before anything is written.

  exl3               one blob per projection: trellis uint16 [K/16][rows/16][words] as stored, then suh fp16
                     [K], then svh fp16 [rows]; type 228 + k2 (k2 = 2 x bits per weight, 2..16), shape [K, rows]
  exl3.layout        "# exl3 mul1 v1" header, then one line per blob: name, k2, K, rows, offset, bytes
  gguf               token_embd.weight (BF16 as stored, padded with zero rows to a multiple of 128; with
                     --embedding-from, the NVFP4 release's embedding as NVFP4_PLANES instead, byte for byte), the
                     norms BF16 as stored, and the v.* / dflash.* tensors when --vision-from / --drafter are given
  meta.exl3          format, codebook, tile order and the source checkpoint

Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import tempfile
import time

import numpy as np

import checkpoint_museglimmer as M
import checkpoint_museglimmer_drafter as D
import checkpoint_museglimmer_drafter_exl3 as DEX
import checkpoint_museglimmer_vision as V
import exl3 as X
import exl3_checkpoint as E
import model_sections as S
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_file import TENSOR_ALIGN, Stream  # noqa: E402

TYPE_BASE = 228          # engine type id of a dense EXL3 mul1 matrix: TYPE_BASE + k2 (k2 = 2 x bits per weight)
CODE_CHUNK = 64 << 20    # bytes of one tensor read at once


def exl3_type(k2: int) -> int:
    return TYPE_BASE + k2


def blob_bytes(K: int, rows: int, k2: int) -> int:
    """trellis words (8 x k2 uint16 per 16 x 16 tile) plus suh[K] and svh[rows] fp16."""
    return (K // 16) * (rows // 16) * (8 * k2) * 2 + 2 * (K + rows)


def _geometry(ck: M.Checkpoint) -> M.Geometry:
    """Check the text geometry (M.Geometry's checks) and the EXL3 quantisation, then mark the pack as EXL3."""
    q = ck.config.get("quantization_config") or {}
    if q.get("quant_method") != "exl3":
        raise S.ConvertError(f"config.json: quantization_config.quant_method is {q.get('quant_method')!r}, expected "
                             "'exl3' (use checkpoint_museglimmer.py for the NVFP4 release or a BF16 checkpoint)")
    if q.get("codebook") not in (None, "mul1"):
        raise S.ConvertError(f"config.json: codebook {q.get('codebook')!r}; only mul1 is read")
    # No `bits` / `head_bits` required: KFC and Ember checkpoints name neither. The rate of every blob is read
    # from its trellis words, and the mul1 markers are checked against the tensors (exl3_checkpoint.py, Blob).
    # M.Geometry refuses a quantisation_config it does not know; run its geometry checks by hand instead.
    g = object.__new__(M.Geometry)
    g.__dict__.update(_text_geometry(ck))
    g.exl3, g.mx8 = True, False
    return g


def _text_geometry(ck: M.Checkpoint) -> dict:
    """The fields M.Geometry derives from text_config, without its quantisation checks."""
    c, tc = ck.config, ck.text
    if c.get("model_type") != "muse_glimmer" or tc.get("model_type") != "muse_glimmer_text":
        raise S.ConvertError(f"config.json: model_type {c.get('model_type')} / {tc.get('model_type')}, expected "
                             "muse_glimmer / muse_glimmer_text")
    for k, want in (("attention_bias", False), ("hidden_activation", "silu"), ("tie_word_embeddings", False)):
        if tc.get(k, want) != want:
            raise S.ConvertError(f"config.json: {k} = {tc.get(k)!r}; the engine runs {want!r}")
    out = {"n_layers": int(tc["num_hidden_layers"]), "h": int(tc["hidden_size"]), "ff": int(tc["intermediate_size"]),
           "n_vocab": int(tc["vocab_size"]), "n_head": int(tc["num_attention_heads"]),
           "n_kv": int(tc["num_key_value_heads"]), "hd": int(tc["head_dim"]), "window": int(tc["sliding_window"]),
           "kinds": list(tc["layer_types"]), "thetas": [float(t) for t in tc["layer_rope_theta"]],
           "eps": float(tc["rms_norm_eps"]), "post_eps": float(tc["post_norm_eps"]),
           "q_scale": float(tc["qk_scale_factor"]), "out_mult": float(tc["output_multiplier"]),
           "softcap": float(tc["final_logit_softcapping"]), "context": int(tc["max_position_embeddings"])}
    rope = tc.get("rope_parameters", {})
    if rope.get("rope_type", "default") != "default":
        raise S.ConvertError(f"config.json: rope_type {rope.get('rope_type')}; the engine runs the default rotation")
    out["theta"] = float(rope["rope_theta"])
    if len(out["kinds"]) != out["n_layers"] or len(out["thetas"]) != out["n_layers"]:
        raise S.ConvertError("config.json: layer_types / layer_rope_theta do not cover every layer")
    for l, (k, t) in enumerate(zip(out["kinds"], out["thetas"])):
        if (k, t) not in (("sliding_attention", out["theta"]), ("full_attention", 0.0)):
            raise S.ConvertError(f"config.json: layer {l} is {k} with rope theta {t}; the engine runs sliding "
                                 f"layers at {out['theta']} and full layers without rotary positions")
    if out["h"] % 256 or out["ff"] % 256 or (out["n_head"] * out["hd"]) % 256:
        raise S.ConvertError("config.json: widths must be multiples of 256 (the prompt's FP4 products)")
    if out["hd"] != 128:
        raise S.ConvertError(f"config.json: head_dim {out['hd']}; the engine runs 128")
    return out


class Blob:
    """One EXL3 projection: its checkpoint stem and the pack name, shape and rate the blob carries."""

    def __init__(self, ck: M.Checkpoint, pack_name: str, stem: str, K: int, rows: int):
        self.pack_name, self.stem, self.K, self.rows = pack_name, stem, K, rows
        t = ck.t[stem + ".trellis"]
        if t[2] != "I16" or len(t[3]) != 3:
            raise S.ConvertError(f"{stem}.trellis is {t[2]} {t[3]}, expected an I16 trellis")
        try:
            self.k2 = X.k2_of_words(t[3][2])
        except X.Exl3Error as err:
            raise S.ConvertError(f"{stem}: {err}") from None
        if t[3][0] * 16 != K or t[3][1] * 16 != rows:
            raise S.ConvertError(f"{stem}: trellis {t[3]} is {t[3][0] * 16}x{t[3][1] * 16}, expected {K}x{rows}")
        for q, shape in (("suh", [K]), ("svh", [rows])):
            ck.need(stem + "." + q, "F16", shape)
        if stem + ".mul1" not in ck.t:
            raise S.ConvertError(f"the checkpoint has no {stem}.mul1 (only the mul1 codebook is read)")

    @property
    def type_id(self) -> int:
        return exl3_type(self.k2)

    @property
    def nbytes(self) -> int:
        return blob_bytes(self.K, self.rows, self.k2)

    def parts(self, ck: M.Checkpoint) -> list[tuple]:
        """The (path, offset, bytes) ranges in blob order: trellis, then suh, then svh, as stored."""
        return [(ck.t[self.stem + "." + part][0], ck.t[self.stem + "." + part][1], ck.t[self.stem + "." + part][4])
                for part in ("trellis", "suh", "svh")]

    def chunks(self, ck: M.Checkpoint):
        """The blob's bytes: trellis as stored, then suh, then svh."""
        for p, off, n in self.parts(ck):
            for r0 in range(0, n, CODE_CHUNK):
                yield np.fromfile(p, dtype=np.uint8, count=min(CODE_CHUNK, n - r0), offset=off + r0).tobytes()


def plan_blobs(ck: M.Checkpoint, g: M.Geometry) -> list[Blob]:
    """Every text projection in pack order: the output head first, then per layer q, gate, k, v, output, gate, up,
    down. The embedding is BF16 and stays in gguf; the norms are BF16 and stay in gguf."""
    P, blobs = M.TEXT, []
    head_rows = M.pad128(g.n_vocab)
    blobs.append(Blob(ck, "output", "lm_head", g.h, head_rows))
    qd, kd = g.n_head * g.hd, g.n_kv * g.hd
    for l in range(g.n_layers):
        L, b = f"{P}layers.{l}.", f"blk.{l}."
        blobs += [Blob(ck, b + "attn_q", L + "self_attn.q_proj", g.h, qd),
                  Blob(ck, b + "attn_gate", L + "self_attn.gate_proj", g.h, qd),
                  Blob(ck, b + "attn_k", L + "self_attn.k_proj", g.h, kd),
                  Blob(ck, b + "attn_v", L + "self_attn.v_proj", g.h, kd),
                  Blob(ck, b + "attn_output", L + "self_attn.o_proj", qd, g.h),
                  Blob(ck, b + "ffn_gate", L + "mlp.gate_proj", g.h, g.ff),
                  Blob(ck, b + "ffn_up", L + "mlp.up_proj", g.h, g.ff),
                  Blob(ck, b + "ffn_down", L + "mlp.down_proj", g.ff, g.h)]
    return blobs


def gguf_plan(ck: M.Checkpoint, g: M.Geometry, dck: M.Checkpoint | None, vck: M.Checkpoint | None,
              eck: M.Checkpoint | None = None) -> M.Plan:
    """The gguf section: the token embedding and the norms as stored, plus the drafter and the tower when given.
    The projections and the head live in the exl3 section, not here. With `eck` (the NVFP4 release), the embedding
    is that release's NVFP4 embedding as stored, not the EXL3 checkpoint's BF16 one: nothing is requantized, the
    codes are copied byte for byte."""
    plan = object.__new__(M.Plan)
    plan.ck, plan.g, plan.items = ck, g, []
    if eck is not None:
        if eck.text.get("hidden_size") != g.h or eck.text.get("vocab_size") != g.n_vocab:
            raise S.ConvertError("--embedding-from: the NVFP4 release's hidden_size / vocab_size differ from the "
                                 "EXL3 checkpoint's")
        plan.fp4("token_embd", [M.TEXT + "embed_tokens"], g.h, ck=eck)
    else:
        # the embedding is BF16 as stored: copy its rows whole, padded with zero rows to a multiple of 128
        plan.add("token_embd.weight", "BF16", [g.h, M.pad128(g.n_vocab)], lambda: _embed_bytes(ck, g), "as_stored",
                 [M.TEXT + "embed_tokens.weight"])
    plan.norm("output_norm.weight", M.TEXT + "norm.weight")
    for l in range(g.n_layers):
        L, b = f"{M.TEXT}layers.{l}.", f"blk.{l}."
        plan.norm(b + "attn_norm.weight", L + "input_layernorm.weight")
        plan.norm(b + "post_attention_norm.weight", L + "post_attention_layernorm.weight")
        plan.norm(b + "ffn_norm.weight", L + "pre_feedforward_layernorm.weight")
        plan.norm(b + "post_ffw_norm.weight", L + "post_feedforward_layernorm.weight")
    plan.dg = None
    if dck is not None:
        if DEX.is_exl3(dck):
            DEX.add(plan, dck)   # its projections go in the exl3 section (plan_blobs), its plain tensors here
        elif (dck.config.get("quantization_config") or {}).get("quant_method") == "modelopt":
            D.add(plan, dck)
        else:
            raise S.ConvertError(f"{dck.dir.name}: a drafter of quant_method "
                                 f"{(dck.config.get('quantization_config') or {}).get('quant_method')!r}; "
                                 "only the NVFP4 and EXL3 releases are converted")
    plan.vck = _tower(ck, g, vck)
    if plan.vck is not None:
        V.add(plan, plan.vck)
    plan.vision_exl3 = None
    if plan.vck is None:
        import checkpoint_museglimmer_vision_exl3 as VEX
        if VEX.present(ck):
            plan.vision_exl3 = VEX.add_gguf(plan, ck)   # the checkpoint's own EXL3 tower; its blobs follow in build()
    return plan


def _tower(ck: M.Checkpoint, g: M.Geometry, vck: M.Checkpoint | None) -> M.Checkpoint | None:
    """The --vision-from check, as M.tower's BF16 branch runs it: the EXL3 pack takes the NVFP4 release's tower
    byte for byte, and the EXL3 checkpoint's own tower is not read."""
    if vck is None:
        return None
    if not V.present(vck):
        raise S.ConvertError(f"{vck.dir.name}: no vision tower (config.json has no vision_config)")
    for k in M.TOWER_KEYS:
        if ck.config.get(k) != vck.config.get(k):
            raise S.ConvertError(f"--vision-from: config.json's {k} differs from the checkpoint's")
    if ck.text.get("hidden_size") != vck.text.get("hidden_size"):
        raise S.ConvertError("--vision-from: the text model's hidden_size differs from the checkpoint's")
    a, b = ck.dir / "processor_config.json", vck.dir / "processor_config.json"
    if a.is_file() and (not b.is_file() or json.loads(a.read_text(encoding="utf-8")) != json.loads(b.read_text(encoding="utf-8"))):
        raise S.ConvertError("--vision-from: processor_config.json differs from the checkpoint's")
    return vck


def _embed_bytes(ck: M.Checkpoint, g: M.Geometry) -> bytes:
    name = M.TEXT + "embed_tokens.weight"
    ck.need(name, "BF16", [g.n_vocab, g.h])
    body = ck.raw(name)
    pad = M.pad128(g.n_vocab) - g.n_vocab
    return body + bytes(pad * 2 * g.h) if pad else body


def model_kv(ck: M.Checkpoint, g: M.Geometry, name: str, dg=None, vck=None) -> dict:
    """M.model_kv with the EXL3 pack's file type: the embedding is BF16, so no single matrix format names the pack.
    M.model_kv runs M.tower's --vision-from check through an mx8 view, as _tower does it here."""
    view = object.__new__(M.Geometry)
    view.__dict__.update(g.__dict__)
    view.mx8 = True
    kv = M.model_kv(ck, view, name, dg, vck)
    kv["general.file_type"] = M.TYPE_ID["BF16"]
    return kv


def meta_json(a, ck: M.Checkpoint, kv: dict, tens: dict, name: str, fingerprint, dck=None, vck=None, eck=None,
              vision_exl3=False) -> dict:
    meta = {
        "format": "basalt", "version": 2, "name": name, "arch": M.ARCH,
        "converter": {"tool": "tools/convert/convert.py", "module": "checkpoint_museglimmer_exl3.py"},
        "sources": [{"path": p.name, "size": p.stat().st_size,
                     "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in ck.shards],
        "gguf_kv": kv, "tensors": tens, "license": {"name": "Apache-2.0"},
        "checkpoint": {
            "dir": pathlib.Path(a.checkpoint).name,
            "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
            "exl3": "EXL3 mul1 trellis blobs in the `exl3` section (trellis as stored, then suh and svh fp16), "
                    "type 228 + k2 (k2 = 2 x bits per weight); token embedding and norms BF16 as stored; the "
                    "vision tower and the drafter, when present, are the NVFP4 release's bytes"
                    + ("; the token embedding is the NVFP4 release's NVFP4_PLANES as stored (--embedding-from), "
                       "not the EXL3 checkpoint's BF16 one" if eck is not None else ""),
            "norms": "BF16 as stored (the engine applies 1 + w for a layer's centered norms)",
        },
        "exl3": {"format": "exl3 mul1 v1", "codebook": "mul1", "mul1": f"0x{X.MUL1_MULT:08x}",
                 "tile_order": "checkpoint", "hadamard": 128, "section": "exl3"},
    }
    if dck is not None:
        meta["drafter"] = DEX.record(dck, fingerprint) if DEX.is_exl3(dck) else D.record(dck, fingerprint)
    if vck is not None:
        meta["vision"] = V.record(vck, fingerprint)
    if vision_exl3:
        import checkpoint_museglimmer_vision_exl3 as VEX
        meta["vision_exl3"] = VEX.record(ck)
    if eck is not None:
        meta["embedding"] = {"dir": eck.dir.name,
                             "config_sha256": hashlib.sha256((eck.dir / "config.json").read_bytes()).hexdigest(),
                             "sources": [{"path": p.name, "size": p.stat().st_size,
                                          "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)}
                                         for p in eck.shards],
                             "bits": "token_embd: NVFP4_PLANES from the NVFP4 release as stored (codes as stored, "
                                     "block scales tiled, weight_scale_2 as token_embd.scale); nothing requantized"}
    return meta


def layout_text(blobs: list[Blob], offsets: list[int]) -> str:
    lines = ["# exl3 mul1 v1 codebook=mul1 tile_order=checkpoint hadamard=128"]
    for b, off in zip(blobs, offsets):
        lines.append(f"{b.pack_name}.weight k2={b.k2} K={b.K} rows={b.rows} offset={off} bytes={b.nbytes}")
    return "\n".join(lines) + "\n"


def build(a, Job, fingerprint, die) -> None:
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        E.Exl3Checkpoint(a.checkpoint)   # validate extents and mul1 markers before writing anything
        ck = M.Checkpoint(a.checkpoint)
        g = _geometry(ck)
        dck = M.Checkpoint(a.drafter, single=True) if D.present(a) else None
        vck = M.Checkpoint(a.vision_from) if getattr(a, "vision_from", None) else None
        eck = M.Checkpoint(a.embedding_from) if getattr(a, "embedding_from", None) else None
        blobs = plan_blobs(ck, g)
        plan = gguf_plan(ck, g, dck, vck, eck)
        drafter_blobs = DEX.plan_blobs(dck, plan.dg) if dck is not None and DEX.is_exl3(dck) else []
        blobs += drafter_blobs
        if plan.vision_exl3 is not None:
            import checkpoint_museglimmer_vision_exl3 as VEX
            blobs += VEX.plan_blobs(ck, plan.vision_exl3)
        name = a.name or "Muse Glimmer 1.5 30B EXL3"
        kv = model_kv(ck, g, name, plan.dg, plan.vck)
        if plan.vision_exl3 is not None:
            import checkpoint_museglimmer_vision_exl3 as VEX
            kv.update(VEX.kv(ck, plan.vision_exl3))
    except S.ConvertError as e:
        die(str(e))
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            import tokenizer
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            t = time.time()
            offs = w.add_parts("gguf", [plan.tensor_bytes(it) for it in plan.items], TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            tens = {}
            for (name_, type_name, ne, _, how, _), off in zip(plan.items, offs):
                tens[name_] = {"type": type_name, "type_id": M.TYPE_ID[type_name], "shape": [int(x) for x in ne],
                               "bytes": M.Plan.type_bytes(type_name, ne), "offset": off, "how": how,
                               "section": "gguf"}
            t = time.time()
            xoffs = w.add_parts("exl3", [Stream(b.nbytes, b.chunks(dck if b in drafter_blobs else ck)) for b in blobs],
                                TENSOR_ALIGN)
            job._report("exl3", w.entries[-1][2], time.time() - t)
            for b, off in zip(blobs, xoffs):
                tens[b.pack_name + ".weight"] = {"type": "EXL3_MUL1", "type_id": b.type_id,
                                                 "shape": [b.K, b.rows], "bytes": b.nbytes, "offset": off,
                                                 "k2": b.k2, "section": "exl3"}
            job.bytes("exl3.layout", layout_text(blobs, xoffs).encode())
            meta = meta_json(a, ck, kv, tens, name, fingerprint, dck, plan.vck, eck,
                             vision_exl3=plan.vision_exl3 is not None)
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode())
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")
