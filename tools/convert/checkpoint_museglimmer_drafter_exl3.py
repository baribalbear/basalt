"""The DFlash 2 block drafter of an EXL3 (ExLlamaV3) museglimmer pack, from an EXL3 assistant release
(Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw: a DFlash2DraftModel of five non-causal sliding-window
layers, its projections EXL3 mul1 trellis quartets at per-tensor bitrates), for
checkpoint_museglimmer_exl3.py --drafter DIR; and the byte check of those tensors for
verify_museglimmer_exl3.py.

  exl3               one blob per projection (fc cut by target layer, the layers' q, k, v, o, gate, up, down):
                     trellis uint16 [K/16][rows/16][words] as stored, then suh fp16 [K], then svh fp16 [rows];
                     type 228 + k2 (k2 = 2 x bits per weight), shape [K, rows]. The feature projection is one
                     trellis blob [T H][H] in the release; its K tiles cut at whole 16-value tiles into one
                     [H][H] blob per target layer J, suh sliced with it, svh whole (the cut is lossless: tiles
                     are independent, and the engine projects a target layer's rows as the layer ends, as with
                     the NVFP4 drafter's fc.J slices)
  gguf               norms and convolution base kernels BF16 as stored; the convolutions' kernel projections
                     and the selector's hidden projection BF16 (the release stores them F16; rounded to
                     BF16 round-to-nearest-even, the format the NVFP4 drafter's release ships them in);
                     the selector's codebooks BF16 as stored

Nothing is requantized: every trellis, suh and svh byte is copied as stored. The release's `.mul1` scalars are
per-matrix values (not the codebook marker); the engine's decode kernel does not read them, so they are only
checked to be present as I32 scalars. Needs numpy.
"""
from __future__ import annotations

import hashlib
import pathlib

import numpy as np

import checkpoint_museglimmer as M
import checkpoint_museglimmer_exl3 as X3
import checkpoint_museglimmer_drafter as D
import exl3 as X
import exl3_checkpoint as E
import model_sections as S

FP4 = D.FP4  # pack suffix under dflash.blk.L. -> release name under layers.L.
LAYER_BF16 = D.LAYER_BF16  # pack suffix -> release suffix under layers.L.
GLOBAL_BF16 = D.GLOBAL_BF16


def is_exl3(dck) -> bool:
    """The drafter release's quant_method is exl3."""
    return (dck.config.get("quantization_config") or {}).get("quant_method") == "exl3"


def validate(dck) -> None:
    """The EXL3 drafter release's shape: quant_method exl3, mul1 codebook, tensor extents and `.mul1` scalars."""
    q = dck.config.get("quantization_config") or {}
    if q.get("quant_method") != "exl3":
        raise S.ConvertError(f"{dck.dir.name}: quantization_config.quant_method is {q.get('quant_method')!r}, expected 'exl3'")
    if q.get("codebook") != "mul1":
        raise S.ConvertError(f"{dck.dir.name}: codebook {q.get('codebook')!r}; only mul1 is read")
    if not q.get("bits") or not q.get("head_bits"):
        raise S.ConvertError(f"{dck.dir.name}: an EXL3 checkpoint needs bits and head_bits")
    for k, (p, _, dt, shape, n) in dck.t.items():
        size = E.ITEMSIZE.get(dt)
        if size is None:
            raise S.ConvertError(f"{k} in {p.name} is {dt}, a type this converter does not know the size of")
        if n != size * int(np.prod(shape, dtype=np.int64)):
            raise S.ConvertError(f"{k} in {p.name} holds {n} bytes, but {dt} {shape} is "
                                 f"{size * int(np.prod(shape, dtype=np.int64))}")
    for k, (p, off, dt, shape, n) in dck.t.items():
        if k.endswith(".mul1") and (dt != "I32" or shape or n != 4):
            raise S.ConvertError(f"{k} is {dt} {shape}, expected an I32 scalar")
    for k in dck.t:
        if k.endswith(".trellis") and k[:-len(".trellis")] + ".mul1" not in dck.t:
            raise S.ConvertError(f"the drafter has no {k[:-len('.trellis')]}.mul1 (only the mul1 codebook is read)")


class Geometry:
    """The drafter's shape from its config.json, checked against the text model's and against what the engine runs."""

    def __init__(self, dck, ck):
        c = dck.config
        if c.get("architectures") != ["DFlash2DraftModel"]:
            raise S.ConvertError(f"{dck.dir}: not a DFlash2DraftModel")
        dc = c.get("dflash_config") or {}
        self.layers = int(c["num_hidden_layers"])
        self.h, self.ff, self.vocab = int(c["hidden_size"]), int(c["intermediate_size"]), int(c["vocab_size"])
        self.n_head, self.n_kv, self.hd = int(c["num_attention_heads"]), int(c["num_key_value_heads"]), int(c["head_dim"])
        self.eps = float(c["rms_norm_eps"])
        rope = c.get("rope_parameters") or {}
        if rope.get("rope_type", "default") != "default":
            raise S.ConvertError(f"{dck.dir}: rope_type {rope.get('rope_type')}; the engine runs the default rotation")
        self.theta = float(rope["rope_theta"])
        self.window = int(c["sliding_window"])
        self.block = int(dc["block_size"])
        self.mask = int(dc["mask_token_id"])
        self.targets = [int(t) for t in dc["target_layer_ids"]]
        self.conv_kernel, self.conv_group = int(dc["conv_kernel_size"]), int(dc["conv_group_size"])
        self.rank, self.top_k = int(dc["selector_rank"]), int(dc["selector_top_k"])
        tc = ck.text
        if self.h != int(tc["hidden_size"]) or self.vocab != int(tc["vocab_size"]):
            raise S.ConvertError(f"{dck.dir}: the drafter's width or vocabulary differs from the model's")
        if int(c.get("num_target_layers", tc["num_hidden_layers"])) != int(tc["num_hidden_layers"]):
            raise S.ConvertError(f"{dck.dir}: drafted for a model of {c.get('num_target_layers')} layers")
        if any(t < 0 or t >= int(tc["num_hidden_layers"]) for t in self.targets) or not self.targets:
            raise S.ConvertError(f"{dck.dir}: a target layer past the model's layers")
        if c.get("is_causal") is not False or set(c.get("layer_types", [])) != {"sliding_attention"} \
                or not c.get("use_sliding_window", True):
            raise S.ConvertError(f"{dck.dir}: only the non-causal sliding-window drafter is converted")
        if c.get("hidden_act", "silu") != "silu" or c.get("attention_bias", False):
            raise S.ConvertError(f"{dck.dir}: the engine runs SiLU and no attention bias")
        if self.conv_kernel != 2 or self.h % self.conv_group:
            raise S.ConvertError(f"{dck.dir}: the engine runs two-tap convolutions over whole groups")
        if not 0 <= self.mask < self.vocab or not 2 <= self.block <= 16:
            raise S.ConvertError(f"{dck.dir}: mask token {self.mask} or block {self.block} out of range")
        if not 1 <= self.top_k <= 64 or self.rank % 32 or not 0 < self.rank <= 1024:
            raise S.ConvertError(f"{dck.dir}: selector rank {self.rank} / top-k {self.top_k}")


class FcSlice:
    """One target layer's [H][H] slice of the feature projection's [T H][H] trellis blob."""

    def __init__(self, dck, j: int, H: int, n_targets: int):
        self.pack_name, self.stem, self.K, self.rows, self.j = f"dflash.fc.{j}", "fc", H, H, j
        t = dck.t["fc.trellis"]
        if t[2] != "I16" or len(t[3]) != 3:
            raise S.ConvertError(f"fc.trellis is {t[2]} {t[3]}, expected an I16 trellis")
        try:
            self.k2 = X.k2_of_words(t[3][2])
        except X.Exl3Error as err:
            raise S.ConvertError(f"fc: {err}") from None
        if t[3][0] * 16 != n_targets * H or t[3][1] * 16 != H:
            raise S.ConvertError(f"fc: trellis {t[3]} is {t[3][0] * 16}x{t[3][1] * 16}, expected {n_targets * H}x{H}")
        dck.need("fc.suh", "F16", [n_targets * H])
        dck.need("fc.svh", "F16", [H])
        if "fc.mul1" not in dck.t:
            raise S.ConvertError("the drafter has no fc.mul1 (only the mul1 codebook is read)")
        self.words = t[3][2]

    @property
    def type_id(self) -> int:
        return X3.exl3_type(self.k2)

    @property
    def nbytes(self) -> int:
        return X3.blob_bytes(self.K, self.rows, self.k2)

    def parts(self, ck) -> list[tuple]:
        """The (path, offset, bytes) ranges in blob order: this slice's trellis tiles, suh slice, whole svh."""
        H, nt = self.K, self.rows // 16
        tr = ck.t["fc.trellis"]
        tile_bytes = nt * self.words * 2
        t0 = (self.j * H // 16) * tile_bytes
        return [(tr[0], tr[1] + t0, (H // 16) * tile_bytes),
                (ck.t["fc.suh"][0], ck.t["fc.suh"][1] + 2 * self.j * H, 2 * H),
                (ck.t["fc.svh"][0], ck.t["fc.svh"][1], 2 * H)]

    def chunks(self, ck):
        for p, off, n in self.parts(ck):
            for r0 in range(0, n, X3.CODE_CHUNK):
                yield np.fromfile(p, dtype=np.uint8, count=min(X3.CODE_CHUNK, n - r0), offset=off + r0).tobytes()


def plan_blobs(dck, dg: Geometry) -> list:
    """Every drafter projection in pack order: the feature projection's slices, then per layer q, k, v, o, gate, up,
    down. The norms, convolutions and selector stay in gguf."""
    H, FF = dg.h, dg.ff
    qd, kd = dg.n_head * dg.hd, dg.n_kv * dg.hd
    blobs: list = [FcSlice(dck, j, H, len(dg.targets)) for j in range(len(dg.targets))]
    for l in range(dg.layers):
        P, b = f"layers.{l}.", f"dflash.blk.{l}."
        blobs += [X3.Blob(dck, b + "attn_q", P + "self_attn.q_proj", H, qd),
                  X3.Blob(dck, b + "attn_k", P + "self_attn.k_proj", H, kd),
                  X3.Blob(dck, b + "attn_v", P + "self_attn.v_proj", H, kd),
                  X3.Blob(dck, b + "attn_output", P + "self_attn.o_proj", qd, H),
                  X3.Blob(dck, b + "ffn_gate", P + "mlp.gate_proj", H, FF),
                  X3.Blob(dck, b + "ffn_up", P + "mlp.up_proj", H, FF),
                  X3.Blob(dck, b + "ffn_down", P + "mlp.down_proj", FF, H)]
    return blobs


def f16_to_bf16(raw: bytes) -> bytes:
    """F16 bytes to BF16, round-to-nearest-even (the plain weights the NVFP4 drafter's release ships as BF16)."""
    x = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if not np.isfinite(x).all():
        raise S.ConvertError("an F16 drafter tensor has a non-finite value")
    u = x.view(np.uint32)
    return ((u.astype(np.uint64) + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes()


def add(plan, dck) -> None:
    """The drafter's gguf tensors appended to `plan` (checkpoint_museglimmer_exl3's Plan) from the EXL3 drafter `dck`;
    its projections go in the exl3 section (plan_blobs)."""
    validate(dck)
    dg = Geometry(dck, plan.ck)
    plan.dg = dg
    H, FF = dg.h, dg.ff
    dyn = 2 * dg.conv_kernel * (H // dg.conv_group)
    for name, src in GLOBAL_BF16.items():
        shape = {"dflash.selector.hidden.weight": [dg.rank, H], "dflash.selector.pred": [dg.vocab, dg.rank],
                 "dflash.selector.succ": [dg.vocab, dg.rank]}.get(name, [H])
        if name == "dflash.selector.hidden.weight":
            f16(plan, dck, name, src, shape)
        else:
            bf16(plan, dck, name, src, shape)
    for l in range(dg.layers):
        P, b = f"layers.{l}.", f"dflash.blk.{l}."
        for suf, src in LAYER_BF16.items():
            shape = {"attn_q_norm.weight": [dg.hd], "attn_k_norm.weight": [dg.hd],
                     "attn_conv.base": [dg.conv_kernel, 2, H], "ffn_conv.base": [dg.conv_kernel, 2, H],
                     "attn_conv.weight": [dyn, H], "ffn_conv.weight": [dyn, H]}.get(suf, [H])
            if suf in ("attn_conv.weight", "ffn_conv.weight"):
                f16(plan, dck, b + suf, P + src, shape)
            else:
                bf16(plan, dck, b + suf, P + src, shape)
    used = {s for it in plan.items for s in it[5] if it[0].startswith("dflash.")}
    for stem in (["fc"] + [f"layers.{l}.{s}" for l in range(dg.layers) for s in FP4.values()]):
        used |= {stem + "." + part for part in ("trellis", "suh", "svh", "mul1")}
    left = [k for k in dck.t if k not in used]
    if left:
        raise S.ConvertError("drafter tensors with no pack counterpart: " + ", ".join(left[:8]))


def bf16(plan, dck, name, src, shape):
    """A BF16 tensor of the drafter as stored; `shape` the release's (rows first), ne the GGUF order."""
    dck.need(src, "BF16", shape)
    plan.add(name, "BF16", list(reversed(shape)), lambda: dck.raw(src), "as_stored", [src])


def f16(plan, dck, name, src, shape):
    """An F16 tensor of the drafter stored as BF16, round-to-nearest-even; `shape` the release's (rows first)."""
    dck.need(src, "F16", shape)
    plan.add(name, "BF16", list(reversed(shape)), lambda: f16_to_bf16(dck.raw(src)), "f16_to_bf16", [src])


def record(dck, fingerprint) -> dict:
    """The meta's account of the EXL3 drafter release (verify_museglimmer_exl3 checks it)."""
    return {"dir": dck.dir.name, "config_sha256": hashlib.sha256((dck.dir / "config.json").read_bytes()).hexdigest(),
            "sources": [{"path": p.name, "size": p.stat().st_size,
                         "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in dck.shards],
            "bits": "dflash.*: fc and the layers' projections as EXL3 mul1 blobs in the exl3 section (trellis, suh "
                    "and svh as stored, fc cut by target layer); norms, convolution base kernels and the selector's "
                    "codebooks BF16 as stored; the convolutions' kernel projections and the selector's hidden "
                    "projection F16 rounded to BF16"}


def release_bits(meta: dict, tensor, dck, bad) -> set:
    """Each EXL3 drafter gguf tensor rebuilt from the pack's dflash.* bytes alone and compared with the release's;
    returns the release names the pack holds (the exl3 blobs are checked by the layout pass)."""
    covered = set()

    def same_d(src, got):
        covered.add(src)
        want = np.frombuffer(bytes(dck.raw(src)), np.uint8)
        if want.size != got.size or not np.array_equal(want, np.asarray(got).reshape(-1)):
            bad(f"drafter {src}: the pack's bytes differ from the release's")

    for name, t in meta["tensors"].items():
        if not name.startswith("dflash.") or t.get("section") != "gguf":
            continue
        how = t.get("how")
        if how == "as_stored":
            src = GLOBAL_BF16.get(name)
            if src is None:
                l, rest = name[len("dflash.blk."):].split(".", 1)
                src = f"layers.{l}." + LAYER_BF16[rest] if rest in LAYER_BF16 else None
            if src is None:
                bad(f"{name}: no drafter tensor of that name")
                continue
            same_d(src, tensor(name)[0])
        elif how == "f16_to_bf16":
            l, rest = name[len("dflash.blk."):].split(".", 1)
            src = f"layers.{l}." + LAYER_BF16[rest] if rest in LAYER_BF16 else GLOBAL_BF16.get(name)
            if src is None:
                bad(f"{name}: no drafter tensor of that name")
                continue
            covered.add(src)
            if np.frombuffer(bytes(tensor(name)[0]), np.uint8).tobytes() != f16_to_bf16(dck.raw(src)):
                bad(f"drafter {src}: the pack's BF16 differs from the release's F16 rounded to BF16")
        else:
            bad(f"{name}: an unknown move {how!r}")
    return covered
