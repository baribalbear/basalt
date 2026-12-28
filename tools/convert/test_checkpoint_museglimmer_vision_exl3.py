"""EXL3 vision for checkpoint_museglimmer_exl3.py: a synthetic EXL3 checkpoint (test_checkpoint_museglimmer_exl3's
mini text model) with its vision tower in a separate model-vision-exl3.safetensors, at 6.0 bpw (k2=12), converted
with convert.py --checkpoint and read back by verify_museglimmer_exl3.py. The config is Ember/KFC-shaped: no
`codebook`, `bits` only, no `head_bits`. Checks the exl3 vision blobs, the BF16 norms and biases, and the
museglimmer.vision.exl3 kv flags."""
from __future__ import annotations

import json
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import checkpoint_museglimmer as M  # noqa: E402
import checkpoint_museglimmer_exl3 as X3  # noqa: E402
import test_checkpoint_museglimmer as T  # noqa: E402
import test_checkpoint_museglimmer_exl3 as TX  # noqa: E402
import verify_museglimmer_exl3 as VEX  # noqa: E402
from model_file import ModelFile  # noqa: E402

VW, VFF, VHEADS, VL, VP, VGRID, VK2 = 384, 512, 4, 1, 256, 2, 12   # vision width, ff, heads, layers, projector, grid, k2
VIS = "model.vision_tower."


def trellis_v(K: int, rows: int, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, (K // 16, rows // 16, 256 * VK2), np.uint8)
    words = np.zeros((K // 16, rows // 16, 8 * VK2), np.uint16)
    for w in range(8 * VK2):
        for j in range(16):
            words[:, :, w] |= bits[:, :, w * 16 + j].astype(np.uint16) << np.uint16(j)
    return words.astype("<u2").tobytes()


def vision_checkpoint(d: pathlib.Path) -> dict:
    """TX.exl3_checkpoint(d) plus an EXL3 vision tower in model-vision-exl3.safetensors; returns its tensor bytes."""
    tens = TX.exl3_checkpoint(d)
    rng = np.random.default_rng(23)
    vis = {}

    def bf16(name, shape):
        x = rng.standard_normal(shape).astype(np.float32) * 0.1
        vis[name] = ("BF16", shape, (x.view(np.uint32) >> 16).astype("<u2").tobytes())

    def proj(stem, K, rows):
        vis[stem + ".trellis"] = ("I16", (K // 16, rows // 16, 8 * VK2), trellis_v(K, rows, len(vis)))
        vis[stem + ".suh"] = ("F16", (K,), np.ones(K, np.float16).astype("<f2").tobytes())
        vis[stem + ".svh"] = ("F16", (rows,), np.ones(rows, np.float16).astype("<f2").tobytes())
        vis[stem + ".mul1"] = ("I32", (), struct.pack("<I", 0x83DCD12D))

    bf16(VIS + "patch_embedder.patch_embedding.weight", (VW, 2 * 3 * 14 * 14))
    bf16(VIS + "patch_embedder.position_embedding_table.weight", (VGRID * VGRID, VW))
    bf16(VIS + "ln_pre.weight", (VW,)); bf16(VIS + "ln_pre.bias", (VW,))
    bf16(VIS + "ln_post.weight", (VW,)); bf16(VIS + "ln_post.bias", (VW,))
    for l in range(VL):
        Q = f"{VIS}layers.{l}."
        bf16(Q + "norm1.weight", (VW,)); bf16(Q + "norm1.bias", (VW,))
        bf16(Q + "norm2.weight", (VW,)); bf16(Q + "norm2.bias", (VW,))
        for n in ("q_proj", "k_proj", "v_proj", "proj"):
            proj(Q + "attn." + n, VW, VW)
            bf16(Q + "attn." + n + ".bias", (VW,))
        proj(Q + "mlp.fc1", VW, VFF); bf16(Q + "mlp.fc1.bias", (VFF,))
        proj(Q + "mlp.fc2", VFF, VW); bf16(Q + "mlp.fc2.bias", (VW,))
    proj("model.vision_adapter.fc1", 4 * VW, VP)
    proj("model.vision_adapter.fc2", VP, VP)
    proj("model.vision_projection", VP, TX.H)
    T.write_safetensors(d / "model-vision-exl3.safetensors", vis)
    cfg = json.loads((d / "config.json").read_text())
    cfg["quantization_config"] = {"quant_method": "exl3", "version": "1.7.0", "bits": 4, "vision_bits": 6}
    cfg["projector_hidden_size"] = VP
    cfg["out_hidden_size"] = 4 * VW
    cfg["projector_hidden_act"] = "gelu"
    cfg["vision_config"] = {"model_type": "muse_glimmer_vision", "hidden_size": VW, "intermediate_size": VFF,
                            "num_hidden_layers": VL, "num_attention_heads": VHEADS, "patch_size": 14, "merge_size": 2,
                            "patch_temporal": 2, "pos_emb_height": VGRID, "pos_emb_width": VGRID,
                            "layer_norm_eps": 1e-5, "hidden_act": "gelu", "layer_types": ["window_attention"],
                            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
                            "video_compression_ratio": 4}
    (d / "config.json").write_text(json.dumps(cfg))
    return vis


def convert(ck, out):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(ck), "--out", str(out)],
                          capture_output=True, text=True)


class MuseGlimmerVisionExl3Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = pathlib.Path(cls.tmp.name)
        (cls.d / "exl3").mkdir()
        cls.vis = vision_checkpoint(cls.d / "exl3")
        cls.pack = cls.d / "exl3-vision.basalt"
        r = convert(cls.d / "exl3", cls.pack)
        if r.returncode:
            raise AssertionError(r.stdout + r.stderr)
        cls.m = ModelFile(str(cls.pack))
        cls.meta = json.loads(cls.m.read("meta"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_verify_passes(self):
        self.assertTrue(VEX.verify(str(self.pack), str(self.d / "exl3")))

    def test_vision_blobs(self):
        want = {}
        for l in range(VL):
            want.update({f"v.blk.{l}.attn_q": (VW, VW), f"v.blk.{l}.attn_k": (VW, VW), f"v.blk.{l}.attn_v": (VW, VW),
                         f"v.blk.{l}.attn_out": (VW, VW), f"v.blk.{l}.ffn_up": (VW, VFF), f"v.blk.{l}.ffn_down": (VFF, VW)})
        want.update({"v.adapter_fc1": (4 * VW, VP), "v.adapter_fc2": (VP, VP), "v.projection": (VP, TX.H)})
        got = {k[:-7]: t for k, t in self.meta["tensors"].items() if k.startswith("v.") and t.get("section") == "exl3"}
        self.assertEqual(set(got), set(want))
        for name, (K, rows) in want.items():
            t = got[name]
            self.assertEqual((t["type_id"], t["shape"], t["bytes"], t["k2"]),
                             (X3.exl3_type(VK2), [K, rows], X3.blob_bytes(K, rows, VK2), VK2), name)

    def test_vision_blob_bytes(self):
        xpath, xoff, _ = self.m.at("exl3")
        t = self.meta["tensors"]["v.adapter_fc1.weight"]
        pos = xoff + t["offset"]
        for part in ("trellis", "suh", "svh"):
            raw = self.vis["model.vision_adapter.fc1." + part][2]
            with open(xpath, "rb") as f:
                f.seek(pos)
                self.assertEqual(f.read(len(raw)), raw, part)
            pos += len(raw)

    def test_vision_gguf_and_kv(self):
        for name in ("v.patch_embd", "v.position_embd", "v.ln_pre.weight", "v.blk.0.ln1.weight",
                     "v.blk.0.attn_q.bias", "v.blk.0.attn_k.bias", "v.blk.0.attn_v.bias", "v.blk.0.attn_out.bias",
                     "v.blk.0.ffn_up.bias", "v.blk.0.ffn_down.bias"):
            self.assertEqual(self.meta["tensors"][name]["type"], "BF16", name)
            self.assertEqual(self.meta["tensors"][name]["section"], "gguf", name)
        kv = self.meta["gguf_kv"]
        self.assertEqual(kv["museglimmer.vision.exl3"], 1)
        self.assertEqual(kv["museglimmer.vision.exl3_k2"], VK2)
        self.assertEqual(kv["museglimmer.vision.embedding_length"], VW)
        self.assertEqual(self.meta["vision_exl3"]["dir"], "exl3")


if __name__ == "__main__":
    unittest.main()
