"""The vision tower of an EXL3 museglimmer pack, from the EXL3 checkpoint's own tower (the main shards, or a
`model-vision-exl3.safetensors` beside them): every projection as a native EXL3 mul1 trellis blob in the pack's
`exl3` section, the norms, biases, patch embedding and position table BF16 as stored in `gguf`. Nothing is
requantized; the engine runs the trellis blobs with its EXL3 dense GEMM (fp32 residual stream, GELU MLP), the same
path as the text model. For checkpoint_museglimmer_exl3.py; the NVFP4 release's tower stays
checkpoint_museglimmer_vision.py's, taken with --vision-from.

  exl3   v.blk.L.attn_q / attn_k / attn_v, attn_out, ffn_up, ffn_down (one blob per projection, type 228 + k2,
         shape [K, rows]); v.adapter_fc1, v.adapter_fc2, v.projection. All projections of one tower share one k2
         (the engine stages one rate); a tower at more than one rate is refused.
  gguf   v.patch_embd, v.position_embd, v.ln_pre.*, v.ln_post.*, v.blk.L.ln1.*, v.blk.L.ln2.*, the biases
         (v.blk.L.attn_q.bias, attn_k.bias, attn_v.bias, attn_out.bias, ffn_up.bias, ffn_down.bias) BF16 as stored
"""
from __future__ import annotations

import hashlib

import numpy as np

import checkpoint_museglimmer_exl3 as EX
import checkpoint_museglimmer_vision as V
import model_sections as S

VIS = V.VIS
ARCH = V.ARCH


def present(ck) -> bool:
    """The checkpoint carries its own EXL3 vision tower (config names one, and its projections are trellis)."""
    return bool(ck.config.get("vision_config")) and (VIS + "layers.0.attn.q_proj.trellis") in ck.t


class VisionGeometry:
    """The tower's shape from config.json, checked against what the engine runs (as V.VisionGeometry, without the
    NVFP4 release's per-layer quantisation checks: an EXL3 tower's rates come from its trellis words)."""

    def __init__(self, ck):
        c, v = ck.config, ck.config["vision_config"]
        if v.get("model_type") != "muse_glimmer_vision":
            raise S.ConvertError(f"config.json: vision model_type {v.get('model_type')!r}, expected muse_glimmer_vision")
        self.w = int(v["hidden_size"])
        self.ff = int(v["intermediate_size"])
        self.layers = int(v["num_hidden_layers"])
        self.heads = int(v["num_attention_heads"])
        self.patch = int(v["patch_size"])
        self.merge = int(v["merge_size"])
        self.temporal = int(v["patch_temporal"])
        self.pos_h, self.pos_w = int(v["pos_emb_height"]), int(v["pos_emb_width"])
        self.eps = float(v["layer_norm_eps"])
        self.theta = float(v.get("rope_parameters", {}).get("rope_theta", 10000.0))
        self.kinds = list(v["layer_types"])
        self.video_ratio = v.get("video_compression_ratio")
        self.proj_hidden = int(c["projector_hidden_size"])
        self.out_hidden = int(c["out_hidden_size"])
        self.text_w = int(ck.text["hidden_size"])
        if self.w % self.heads or self.w // self.heads != 96:
            raise S.ConvertError(f"config.json: vision heads of {self.w // max(self.heads, 1)}; the engine runs 96")
        if self.merge != 2 or self.temporal != 2 or self.pos_h != self.pos_w:
            raise S.ConvertError("config.json: the engine runs a 2 x 2 merge, 2-frame patches and a square position table")
        if self.out_hidden != self.w * self.merge ** 2:
            raise S.ConvertError(f"config.json: out_hidden_size {self.out_hidden} is not the merged width {self.w * 4}")
        if v.get("hidden_act") != "gelu":
            raise S.ConvertError(f"config.json: vision hidden_act {v.get('hidden_act')!r}; the engine runs gelu")
        if c.get("projector_hidden_act") != "gelu":
            raise S.ConvertError(f"config.json: projector_hidden_act {c.get('projector_hidden_act')!r}; the engine runs gelu")
        if len(self.kinds) != self.layers or set(self.kinds) - {"window_attention", "full_attention"}:
            raise S.ConvertError("config.json: vision layer_types do not name window or full attention for every layer")
        if self.w % 128 or self.ff % 128 or self.proj_hidden % 128 or self.text_w % 128:
            raise S.ConvertError("config.json: vision widths must be whole 128-value blocks (the EXL3 dense GEMM)")


def plan_blobs(ck, vg: VisionGeometry) -> list[EX.Blob]:
    """Every vision projection as a blob, in pack order: per layer q, k, v, out, up, down, then the adapter and the
    projection. One k2 for the whole tower."""
    W, F, P, E = vg.w, vg.ff, vg.proj_hidden, vg.text_w
    blobs: list[EX.Blob] = []
    for l in range(vg.layers):
        Q, b = f"{VIS}layers.{l}.", f"v.blk.{l}."
        blobs += [EX.Blob(ck, b + "attn_q", Q + "attn.q_proj", W, W),
                  EX.Blob(ck, b + "attn_k", Q + "attn.k_proj", W, W),
                  EX.Blob(ck, b + "attn_v", Q + "attn.v_proj", W, W),
                  EX.Blob(ck, b + "attn_out", Q + "attn.proj", W, W),
                  EX.Blob(ck, b + "ffn_up", Q + "mlp.fc1", W, F),
                  EX.Blob(ck, b + "ffn_down", Q + "mlp.fc2", F, W)]
    blobs += [EX.Blob(ck, "v.adapter_fc1", "model.vision_adapter.fc1", 4 * W, P),
              EX.Blob(ck, "v.adapter_fc2", "model.vision_adapter.fc2", P, P),
              EX.Blob(ck, "v.projection", "model.vision_projection", P, E)]
    k2s = {b.k2 for b in blobs}
    if len(k2s) != 1:
        raise S.ConvertError(f"the EXL3 vision tower is at rates {sorted(k2s)}; the engine stages one rate")
    return blobs


def f16_to_bf16(raw: bytes) -> bytes:
    """F16 bytes to BF16, round-to-nearest-even (Honkware's tower stores its norms and biases as F16; the engine
    stages them BF16 and widens to fp32, so the rounding is the only loss)."""
    x = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if not np.isfinite(x).all():
        raise S.ConvertError("an F16 vision tensor has a non-finite value")
    u = x.view(np.uint32)
    return ((u.astype(np.uint64) + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes()


def plain(plan, ck, name, src, shape):
    """A plain vision tensor as BF16: as stored when the checkpoint stores it BF16, F16 rounded to BF16 when it
    stores it F16 (Honkware's tower)."""
    dt = ck.t[src][2] if src in ck.t else None
    if dt == "BF16":
        V.bf16(plan, ck, name, src, shape)
    elif dt == "F16":
        ck.need(src, "F16", shape)
        plan.add(name, "BF16", list(reversed(shape)), lambda: f16_to_bf16(ck.raw(src)), "f16_to_bf16", [src])
    else:
        raise S.ConvertError(f"{src} is {dt}, expected BF16 or F16")


def add_gguf(plan, ck) -> VisionGeometry:
    """The tower's plain tensors appended to `plan` (checkpoint_museglimmer_exl3.gguf_plan), from the checkpoint's
    own tower: the norms, biases, patch embedding and position table, BF16 as stored or F16 rounded to BF16."""
    vg = VisionGeometry(ck)
    W, F = vg.w, vg.ff
    shapes = {"v.patch_embd": [W, vg.temporal * 3 * vg.patch ** 2], "v.position_embd": [vg.pos_h * vg.pos_w, W]}
    for name, src in V.GLOBALS.items():
        if name in ("v.adapter_fc1", "v.adapter_fc2", "v.projection"):
            continue                                  # EXL3 blobs, not plain
        plain(plan, ck, name, src, shapes.get(name, [W]))
    for l in range(vg.layers):
        Q, b = f"{VIS}layers.{l}.", f"v.blk.{l}."
        plain(plan, ck, b + "ln1.weight", Q + "norm1.weight", [W])
        plain(plan, ck, b + "ln1.bias", Q + "norm1.bias", [W])
        plain(plan, ck, b + "ln2.weight", Q + "norm2.weight", [W])
        plain(plan, ck, b + "ln2.bias", Q + "norm2.bias", [W])
        plain(plan, ck, b + "attn_q.bias", Q + "attn.q_proj.bias", [W])
        plain(plan, ck, b + "attn_k.bias", Q + "attn.k_proj.bias", [W])
        plain(plan, ck, b + "attn_v.bias", Q + "attn.v_proj.bias", [W])
        plain(plan, ck, b + "attn_out.bias", Q + "attn.proj.bias", [W])
        plain(plan, ck, b + "ffn_up.bias", Q + "mlp.fc1.bias", [F])
        plain(plan, ck, b + "ffn_down.bias", Q + "mlp.fc2.bias", [W])
    return vg


def kv(ck, vg: VisionGeometry) -> dict:
    """The tower's GGUF metadata, with the EXL3 flags the engine reads (as V.kv, from this tower's geometry)."""
    import json

    A = ARCH + ".vision."
    pp = ck.dir / "processor_config.json"
    proc = json.loads(pp.read_text(encoding="utf-8")) if pp.is_file() else {}
    img, vid = proc.get("image_processor", {}), proc.get("video_processor", {})
    return {
        A + "block_count": vg.layers,
        A + "embedding_length": vg.w,
        A + "feed_forward_length": vg.ff,
        A + "attention.head_count": vg.heads,
        A + "attention.layer_norm_epsilon": float(np.float32(vg.eps)),
        A + "full_attention_pattern": [k == "full_attention" for k in vg.kinds],
        A + "patch_size": vg.patch,
        A + "merge_size": vg.merge,
        A + "temporal_patch_size": vg.temporal,
        A + "position_grid": vg.pos_h,
        A + "rope.freq_base": float(np.float32(vg.theta)),
        A + "projector_hidden_size": vg.proj_hidden,
        A + "max_image_tokens": int(img.get("max_image_tokens", 4096)),
        A + "max_video_frame_tokens": int(vid.get("max_video_frame_tokens", 256)),
        A + "video_fps": float(np.float32(vid.get("fps", 2.0))),
        A + "video_max_frames": int(vid.get("num_frames", 600)),
        A + "video_compression_ratio": V.video_ratio(vg.video_ratio, vid),
        A + "exl3": 1,
        A + "exl3_k2": plan_blobs(ck, vg)[0].k2,
    }


def record(ck) -> dict:
    """The meta's account of the checkpoint's own EXL3 tower (verify_museglimmer_exl3 checks it)."""
    return {"dir": ck.dir.name, "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
            "sources": [{"path": p.name, "size": p.stat().st_size} for p in ck.files]}
