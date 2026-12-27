# Muse Glimmer 1.5 EXL3 pack

A pack from an EXL3 (ExLlamaV3) checkpoint of Muse Glimmer 1.5, built by
`tools/convert/convert.py --checkpoint DIR` when `config.json` names `quant_method: exl3`
(`checkpoint_museglimmer_exl3.py`). Nothing is requantized: the text projections keep their mul1
trellis, `suh` and `svh` bytes as stored, and the engine decodes them on the fly. This is the
quantize-once form of an EXL3 source; rounding its dequantized weights into MXFP8 or NVFP4 would be a
second rounding and is not an accepted path.

## What the file holds

| Part | Format |
| --- | --- |
| Text projections (per layer: `attn_q`, `attn_gate`, `attn_k`, `attn_v`, `attn_output`, `ffn_gate`, `ffn_up`, `ffn_down`; and `output` for the head) | EXL3 mul1 blob in the `exl3` section: trellis uint16 `[K/16][rows/16][words]` in checkpoint tile order, then `suh` fp16 `[K]`, then `svh` fp16 `[rows]`. Type `228 + k2` (`k2` = 2 x bits per weight, 2..16), shape `[K, rows]`. |
| Token embedding and the norms | BF16 as stored, in `gguf` (the embedding padded with zero rows to a multiple of 128). |
| Vision tower, when `--vision-from` is given | The NVFP4 release's `v.*` tensors, byte for byte (the EXL3 checkpoint's own tower is not read). |
| DFlash 2 drafter, when `--drafter` is given | The NVFP4 assistant release's `dflash.*` tensors, as in the NVFP4 pack. |

`exl3.layout` lists every blob (`name k2 K rows offset bytes`) under a
`# exl3 mul1 v1 codebook=mul1 tile_order=checkpoint hadamard=128` header, and `meta.exl3` records the
format, the mul1 multiplier and the hadamard width. `tools/convert/verify_museglimmer_exl3.py` reads the
pack back against the checkpoint and compares every blob, embedding and norm byte for byte.

## Status

The converter, verifier and pack loader are in. The loader validates the `exl3` section, layout and
`meta.exl3` exactly as it validates STQ packs, and then refuses the pack at load: the EXL3 decode
kernel is not built yet. A converted pack is a valid, verifiable artifact, not a runnable one.

## The decode kernel to build

One kernel, two entry points, mirroring the STQ dense path:

1. **Decode** (windows of up to 16 rows): dequantize one 16 x 16 trellis tile per warp into fp16
   (the mul1 codebook is `exl3.py`'s `mul1_table` over the 16-bit state, then the Hadamard-128
   butterflies of `diag(suh) H inner H diag(svh)`), accumulate against fp16 activations in fp32,
   fold the output scale once per row. The Flash-Next EXL3 dequantizer (`src/kernels/cuda/exl3_dequant.cuh`)
   already rebuilds a matrix in its original basis as fp16; the dense kernel needs it fused with the
   activation product, not as a separate materialization.
2. **Prompt** (chunks up to 4096): the same dequantization feeding the prompt GEMM, or MXFP8
   dequantized weights per chunk, whichever the ABBA shows faster at decode parity. Decode comes first.

Then: `model.cpp` loads `Exl3Mat` blobs beside `Mat`/`StqMat`, `session_decode` and `session_prompt`
dispatch on the blob type, split forward reads the same blobs, and the `has_exl3` refusal in `plan`
is removed. A parity test compares the kernel against `exl3.py`'s `weight()` in double, at decode
and prompt widths, before any speed claim; the quality suite then runs the pack against BF16.
