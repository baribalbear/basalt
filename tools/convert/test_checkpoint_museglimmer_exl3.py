"""End-to-end tests for tools/convert/checkpoint_museglimmer_exl3.py: a synthetic mini EXL3 checkpoint (the mini
release of test_checkpoint_museglimmer.py with its text projections as mul1 trellis blobs), converted with
convert.py --checkpoint, read back by verify_museglimmer_exl3.py, and checked: the exl3 section's blobs byte
for byte against the checkpoint, the tensor table and layout, the BF16 embedding and norms, and the refusals
(a non-mul1 codebook, a non-EXL3 quantisation).
"""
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
import verify_museglimmer_exl3 as VEX  # noqa: E402
from model_file import ModelFile  # noqa: E402

H, FF, NH, NKV, HD, V, L = T.H, T.FF, T.NH, T.NKV, T.HD, T.V, T.L
TEXT = M.TEXT
QD, KD = NH * HD, NKV * HD
K2 = 8  # 4 bpw


def trellis(K: int, rows: int, seed: int) -> bytes:
    """A [K/16][rows/16][8*k2] uint16 trellis of deterministic bits."""
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, (K // 16, rows // 16, 256 * K2), np.uint8)
    words = np.zeros((K // 16, rows // 16, 8 * K2), np.uint16)
    for w in range(8 * K2):
        for j in range(16):
            words[:, :, w] |= bits[:, :, w * 16 + j].astype(np.uint16) << np.uint16(j)
    return words.astype("<u2").tobytes()


def exl3_checkpoint(d: pathlib.Path, codebook: str = "mul1", quant_method: str = "exl3") -> dict:
    """A mini EXL3 checkpoint in `d`: the mini release's tokenizer and config with an EXL3 quantisation_config,
    and text tensors only (embed BF16, norms BF16, projections trellis quartets). Returns the tensor bytes."""
    T.Release(d)
    rng = np.random.default_rng(7)
    tens = {}

    def bf16(name, shape):
        x = rng.standard_normal(shape).astype(np.float32) * 0.1
        tens[name] = ("BF16", shape, (x.view(np.uint32) >> 16).astype("<u2").tobytes())

    def proj(stem, K, rows):
        tens[stem + ".trellis"] = ("I16", (K // 16, rows // 16, 8 * K2), trellis(K, rows, len(tens)))
        tens[stem + ".suh"] = ("F16", (K,), np.ones(K, np.float16).astype("<f2").tobytes())
        tens[stem + ".svh"] = ("F16", (rows,), np.ones(rows, np.float16).astype("<f2").tobytes())
        tens[stem + ".mul1"] = ("I32", (), struct.pack("<I", 0x83DCD12D))

    bf16(TEXT + "embed_tokens.weight", (V, H))
    bf16(TEXT + "norm.weight", (H,))
    proj("lm_head", H, M.pad128(V))
    for l in range(L):
        P = f"{TEXT}layers.{l}."
        proj(P + "self_attn.q_proj", H, QD)
        proj(P + "self_attn.gate_proj", H, QD)
        proj(P + "self_attn.k_proj", H, KD)
        proj(P + "self_attn.v_proj", H, KD)
        proj(P + "self_attn.o_proj", QD, H)
        proj(P + "mlp.gate_proj", H, FF)
        proj(P + "mlp.up_proj", H, FF)
        proj(P + "mlp.down_proj", FF, H)
        for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            bf16(P + n + ".weight", (H,))
    T.write_safetensors(d / "model-00001-of-00001.safetensors", tens)
    cfg = json.loads((d / "config.json").read_text())
    cfg["quantization_config"] = {"quant_method": quant_method, "version": "1.7.5", "bits": 4.0, "head_bits": 6,
                                  "calibration": {"rows": 217, "cols": 2048}, "out_scales": "auto",
                                  "codebook": codebook, "vision_bits": 6}
    (d / "config.json").write_text(json.dumps(cfg))
    return tens


def convert(ck, out, *more):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(ck), "--out", str(out), *map(str, more)],
                          capture_output=True, text=True)


class MuseGlimmerExl3ConvertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = pathlib.Path(cls.tmp.name)
        (cls.d / "exl3").mkdir()
        cls.tens = exl3_checkpoint(cls.d / "exl3")
        cls.pack = cls.d / "exl3.basalt"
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

    def test_the_exl3_table(self):
        want = {"output": (H, M.pad128(V))}
        for l in range(L):
            want.update({f"blk.{l}.attn_q": (H, QD), f"blk.{l}.attn_gate": (H, QD), f"blk.{l}.attn_k": (H, KD),
                         f"blk.{l}.attn_v": (H, KD), f"blk.{l}.attn_output": (QD, H), f"blk.{l}.ffn_gate": (H, FF),
                         f"blk.{l}.ffn_up": (H, FF), f"blk.{l}.ffn_down": (FF, H)})
        got = {k[:-7]: t for k, t in self.meta["tensors"].items() if t.get("section") == "exl3"}
        self.assertEqual(set(got), set(want))
        for name, (K, rows) in want.items():
            t = got[name]
            self.assertEqual((t["type_id"], t["shape"], t["bytes"], t["k2"]),
                             (X3.exl3_type(K2), [K, rows], X3.blob_bytes(K, rows, K2), K2), name)
        self.assertEqual(self.meta["exl3"]["format"], "exl3 mul1 v1")
        self.assertEqual(self.meta["gguf_kv"]["general.file_type"], 30)

    def test_blobs_are_the_checkpoint_bytes(self):
        xpath, xoff, _ = self.m.at("exl3")
        for name, t in self.meta["tensors"].items():
            if t.get("section") != "exl3":
                continue
            stem = {"output": "lm_head"}.get(name[:-7], None)
            if stem is None:
                l, kind = name[:-7].split(".", 2)[1], name[:-7].split(".", 2)[2]
                stem = f"{TEXT}layers.{l}.self_attn." + {"attn_q": "q_proj", "attn_gate": "gate_proj", "attn_k": "k_proj",
                                                          "attn_v": "v_proj", "attn_output": "o_proj"}[kind] \
                    if kind.startswith("attn") else \
                    f"{TEXT}layers.{l}.mlp." + {"ffn_gate": "gate_proj", "ffn_up": "up_proj", "ffn_down": "down_proj"}[kind]
            pos = xoff + t["offset"]
            for part in ("trellis", "suh", "svh"):
                raw = self.tens[stem + "." + part][2]
                with open(xpath, "rb") as f:
                    f.seek(pos)
                    self.assertEqual(f.read(len(raw)), raw, f"{name} {part}")
                pos += len(raw)

    def test_embedding_and_norms_are_the_checkpoint_bytes(self):
        gpath, goff, _ = self.m.at("gguf")
        t = self.meta["tensors"]["token_embd.weight"]
        with open(gpath, "rb") as f:
            f.seek(goff + t["offset"])
            got = f.read(t["bytes"])
        self.assertEqual(got[:len(self.tens[TEXT + "embed_tokens.weight"][2])], self.tens[TEXT + "embed_tokens.weight"][2])
        self.assertEqual(got[len(self.tens[TEXT + "embed_tokens.weight"][2]):], bytes(t["bytes"] - len(self.tens[TEXT + "embed_tokens.weight"][2])))
        self.assertEqual(t["shape"], [H, M.pad128(V)])

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = pathlib.Path(tmp)
            for n in ("badcode", "notexl3"):
                (d / n).mkdir()
            exl3_checkpoint(d / "badcode", codebook="mcg")
            r = convert(d / "badcode", d / "x.basalt")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("only mul1 is read", r.stdout + r.stderr)
            exl3_checkpoint(d / "notexl3", quant_method="modelopt")
            r = convert(d / "notexl3", d / "y.basalt")
            self.assertNotEqual(r.returncode, 0)
            self.assertFalse((d / "y.basalt").exists())


class MuseGlimmerExl3EmbeddingFromTest(unittest.TestCase):
    """--embedding-from: the pack's token_embd is the NVFP4 release's, NVFP4_PLANES, byte for byte; the head and
    projections stay EXL3."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = pathlib.Path(cls.tmp.name)
        (cls.d / "exl3").mkdir()
        exl3_checkpoint(cls.d / "exl3")
        (cls.d / "nvfp4").mkdir()
        cls.rel = T.Release(cls.d / "nvfp4")
        cls.pack = cls.d / "exl3-embd.basalt"
        r = convert(cls.d / "exl3", cls.pack, "--embedding-from", cls.d / "nvfp4")
        if r.returncode:
            raise AssertionError(r.stdout + r.stderr)
        cls.m = ModelFile(str(cls.pack))
        cls.meta = json.loads(cls.m.read("meta"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_verify_passes(self):
        self.assertTrue(VEX.verify(str(self.pack), str(self.d / "exl3"), embedding_from=str(self.d / "nvfp4")))

    def test_embedding_is_the_nvfp4_releases(self):
        t = self.meta["tensors"]["token_embd.weight"]
        self.assertEqual((t["type"], t["shape"], t["bytes"], t["how"]),
                         ("NVFP4_PLANES", [H, M.pad128(V)], M.Plan.type_bytes("NVFP4_PLANES", [H, M.pad128(V)]),
                          "nvfp4_as_stored"))
        self.assertEqual(self.meta["tensors"]["token_embd.scale"]["type"], "F32")
        self.assertEqual(self.meta["embedding"]["dir"], "nvfp4")
        gpath, goff, _ = self.m.at("gguf")
        with open(gpath, "rb") as f:
            f.seek(goff + t["offset"])
            got = f.read(t["bytes"])
        src = self.rel.tens[TEXT + "embed_tokens.weight"][2]
        self.assertEqual(got[:len(src)], src)   # the codes, byte for byte; the pad rows and scales follow
        with open(gpath, "rb") as f:
            f.seek(goff + self.meta["tensors"]["token_embd.scale"]["offset"])
            self.assertEqual(f.read(4), self.rel.tens[TEXT + "embed_tokens.weight_scale_2"][2])
        self.assertEqual(self.meta["tensors"]["output.weight"]["type"], "EXL3_MUL1")   # the head stays EXL3


def exl3_drafter_checkpoint(d: pathlib.Path) -> dict:
    """A mini EXL3 DFlash 2 drafter: trellis quartets (k2=8), BF16 norms/bases/codebooks, F16 conv and selector
    projections. Returns the tensor bytes."""
    rng = np.random.default_rng(11)
    tens = {}

    def bf16(name, shape):
        x = rng.standard_normal(shape).astype(np.float32) * 0.1
        tens[name] = ("BF16", shape, (x.view(np.uint32) >> 16).astype("<u2").tobytes())

    def f16(name, shape):
        tens[name] = ("F16", shape, (rng.standard_normal(shape) * 0.1).astype("<f2").tobytes())

    def proj(stem, K, rows):
        tens[stem + ".trellis"] = ("I16", (K // 16, rows // 16, 8 * K2), trellis(K, rows, len(tens)))
        tens[stem + ".suh"] = ("F16", (K,), np.ones(K, np.float16).astype("<f2").tobytes())
        tens[stem + ".svh"] = ("F16", (rows,), np.ones(rows, np.float16).astype("<f2").tobytes())
        tens[stem + ".mul1"] = ("I32", (), struct.pack("<I", 0x3bf6bc1b))   # Honkware's per-matrix scalar, not the marker

    DL, RANK, GROUP = 2, 32, 16
    dyn = 4 * H // GROUP
    proj("fc", 2 * H, H)
    bf16("hidden_norm.weight", (H,))
    bf16("norm.weight", (H,))
    f16("candidate_selector.hidden_projection.weight", (RANK, H))
    bf16("candidate_selector.predecessor_codebook", (V, RANK))
    bf16("candidate_selector.successor_codebook", (V, RANK))
    for l in range(DL):
        P = f"layers.{l}."
        proj(P + "self_attn.q_proj", H, QD)
        proj(P + "self_attn.k_proj", H, KD)
        proj(P + "self_attn.v_proj", H, KD)
        proj(P + "self_attn.o_proj", QD, H)
        proj(P + "mlp.gate_proj", H, FF)
        proj(P + "mlp.up_proj", H, FF)
        proj(P + "mlp.down_proj", FF, H)
        bf16(P + "input_layernorm.weight", (H,))
        bf16(P + "post_attention_layernorm.weight", (H,))
        bf16(P + "self_attn.q_norm.weight", (HD,))
        bf16(P + "self_attn.k_norm.weight", (HD,))
        for c in ("attention_conv", "mlp_conv"):
            bf16(P + c + ".base_kernel", (2, 2, H))
            f16(P + c + ".kernel_projection.weight", (dyn, H))
    T.write_safetensors(d / "model.safetensors", tens)
    cfg = {"architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": H, "intermediate_size": FF,
           "num_hidden_layers": DL, "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": HD,
           "rms_norm_eps": 1e-5, "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
           "vocab_size": V, "hidden_act": "silu", "attention_bias": False, "is_causal": False,
           "num_target_layers": L, "sliding_window": 2048, "use_sliding_window": True,
           "layer_types": ["sliding_attention"] * DL,
           "dflash_config": {"block_size": 16, "mask_token_id": 299, "target_layer_ids": [0, 1],
                             "conv_kernel_size": 2, "conv_group_size": GROUP, "selector_rank": RANK, "selector_top_k": 16},
           "quantization_config": {"quant_method": "exl3", "version": "1.7.5", "bits": 3.0, "head_bits": 16,
                                   "calibration": {"rows": 250, "cols": 2048}, "out_scales": "auto", "codebook": "mul1"}}
    (d / "config.json").write_text(json.dumps(cfg))
    return tens


class MuseGlimmerExl3DrafterTest(unittest.TestCase):
    """--drafter with an EXL3 assistant: its projections are mul1 blobs in the exl3 section, fc cut by target layer;
    the plain tensors stay in gguf, the F16 ones as BF16."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = pathlib.Path(cls.tmp.name)
        (cls.d / "exl3").mkdir()
        exl3_checkpoint(cls.d / "exl3")
        (cls.d / "draft").mkdir()
        cls.dtens = exl3_drafter_checkpoint(cls.d / "draft")
        cls.pack = cls.d / "exl3-draft.basalt"
        r = convert(cls.d / "exl3", cls.pack, "--drafter", cls.d / "draft")
        if r.returncode:
            raise AssertionError(r.stdout + r.stderr)
        cls.m = ModelFile(str(cls.pack))
        cls.meta = json.loads(cls.m.read("meta"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_verify_passes(self):
        self.assertTrue(VEX.verify(str(self.pack), str(self.d / "exl3"), drafter=str(self.d / "draft")))

    def test_drafter_blobs(self):
        want = {"dflash.fc.0": (H, H), "dflash.fc.1": (H, H)}
        for l in range(2):
            want.update({f"dflash.blk.{l}.attn_q": (H, QD), f"dflash.blk.{l}.attn_k": (H, KD),
                         f"dflash.blk.{l}.attn_v": (H, KD), f"dflash.blk.{l}.attn_output": (QD, H),
                         f"dflash.blk.{l}.ffn_gate": (H, FF), f"dflash.blk.{l}.ffn_up": (H, FF),
                         f"dflash.blk.{l}.ffn_down": (FF, H)})
        got = {k[:-7]: t for k, t in self.meta["tensors"].items() if k.startswith("dflash.") and t.get("section") == "exl3"}
        self.assertEqual(set(got), set(want))
        for name, (K, rows) in want.items():
            self.assertEqual((got[name]["type_id"], got[name]["shape"], got[name]["bytes"], got[name]["k2"]),
                             (X3.exl3_type(K2), [K, rows], X3.blob_bytes(K, rows, K2), K2), name)

    def test_fc_slices_are_its_columns(self):
        import checkpoint_museglimmer_drafter_exl3 as DEX
        xpath, xoff, _ = self.m.at("exl3")
        tr = np.frombuffer(self.dtens["fc.trellis"][2], np.uint16).reshape(2 * H // 16, H // 16, 8 * K2)
        suh = np.frombuffer(self.dtens["fc.suh"][2], "<f2")
        for j in range(2):
            t = self.meta["tensors"][f"dflash.fc.{j}.weight"]
            with open(xpath, "rb") as f:
                f.seek(xoff + t["offset"])
                got = f.read(t["bytes"])
            want = tr[j * H // 16:(j + 1) * H // 16].astype("<u2").tobytes() \
                + suh[j * H:(j + 1) * H].astype("<f2").tobytes() + self.dtens["fc.svh"][2]
            self.assertEqual(got, want)

    def test_plain_tensors(self):
        import checkpoint_museglimmer_drafter_exl3 as DEX
        gpath, goff, _ = self.m.at("gguf")
        for name, src in (("dflash.blk.0.attn_conv.base", "layers.0.attention_conv.base_kernel"),
                          ("dflash.selector.pred", "candidate_selector.predecessor_codebook")):
            t = self.meta["tensors"][name]
            with open(gpath, "rb") as f:
                f.seek(goff + t["offset"])
                self.assertEqual(f.read(t["bytes"]), self.dtens[src][2], name)
        t = self.meta["tensors"]["dflash.blk.1.ffn_conv.weight"]
        self.assertEqual((t["type"], t["how"]), ("BF16", "f16_to_bf16"))
        with open(gpath, "rb") as f:
            f.seek(goff + t["offset"])
            self.assertEqual(f.read(t["bytes"]),
                             DEX.f16_to_bf16(self.dtens["layers.1.mlp_conv.kernel_projection.weight"][2]))
        self.assertEqual(self.meta["drafter"]["dir"], "draft")


if __name__ == "__main__":
    unittest.main()
