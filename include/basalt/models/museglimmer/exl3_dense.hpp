// include/basalt/models/museglimmer/exl3_dense.hpp - EXL3 mul1 decode GEMM for Muse Glimmer:
// y = W^T x with W = diag(suh) Hk inner Hn diag(svh), H the normalized 128-wide Sylvester-Hadamard matrix.
// The trellis is in checkpoint tile order: uint16 [K/16][rows/16][words], words = 16 * k2 / 2, followed by
// suh[K] and svh[rows] fp16. Tensor-core kernel: one block per 16 output rows and 8 tokens, K split over 8 warps
// and summed in a fixed order; fp16 codebook values and fp16 rotated activations, fp32 sums (exllamav3's math).
#pragma once

#include <cstdint>

namespace basalt::models::museglimmer {

struct Exl3DenseMat {
    const uint16_t* trellis = nullptr;
    const uint16_t* suh = nullptr;
    const uint16_t* svh = nullptr;
    int64_t rows = 0, K = 0;
    int k2 = 0;   ///< 2 x bits per weight (2..16, odd for half-integer bitrates)
};

/// y[t * ld_y + r] = (W * x[t])_r for T tokens. `x` is [T][m.K] in BF16 (`x_bf16` true) or FP32.
void exl3_dense_gemm(const Exl3DenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int T,
                     void* stream);

/// act_h = silu(gate) * up, BF16 [rows][n_ff], from two FP32 [rows][n_ff] products (the EXL3 MLP's gate and up).
void exl3_swiglu(const float* gate, const float* up, uint16_t* act_h, int64_t rows, int64_t n_ff, void* stream);

}  // namespace basalt::models::museglimmer
