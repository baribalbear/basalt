// src/models/museglimmer/kernels/exl3_dense.cu - EXL3 mul1 decode GEMM on tensor cores (T tokens).
// y = Hn (inner^T (Hk (suh * x))) * svh with both Hadamards normalized (1/sqrt(128) each).
//
// Shape (after Ember's gl_exl3_tiles): one 256-thread block per 16-column tile and 8 tokens; its 8 warps split K
// in 128-wide input blocks and are summed in a fixed order, so results do not depend on timing. Per warp:
//   - each 128-wide input block is rotated once (x * suh, warp Hadamard, fp16 hi + lo planes) into the warp's shared rows;
//   - trellis tiles are loaded coalesced a pair ahead in registers, parked in per-warp shared memory, and every
//     lane decodes the 8 states of its mma.m16n8k16 A fragment from one bit window (Ember's Q4wWindow): the
//     checkpoint's tile permutation is the tensor-core fragment order, lane l owns steps 8l..8l+7;
//   - mul1 is exllamav3's fp16 codebook value: hfma2(fp16(1024 + bytesum(state * 0x83DCD12D)), K_INV, K_BIAS).
// The block writes the raw column sums; a second kernel applies the output Hadamard and svh in place.
// The trellis is tail-biting: a state that starts before bit 0 of a tile continues from the tile's own end.
#include "basalt/models/museglimmer/exl3_dense.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>

namespace basalt::models::museglimmer {
namespace {

constexpr int kWarps = 8;    // K split inside a block
constexpr int kTok = 8;      // tokens per block: the n of m16n8k16
constexpr int kXPad = 136;   // halfs per shared activation row: stride 68 words keeps the B loads conflict-free

/// Two mul1 weights as a half2 (low = s0), exllamav3's fp16 arithmetic: 0x6400 is fp16 1024, the byte sum
/// (at most 1020) lands in its mantissa, then one fp16 fma with K_INV = 0x1EEE and K_BIAS = 0xC931.
__device__ __forceinline__ uint32_t mul1_x2(uint32_t s0, uint32_t s1) {
    const uint32_t sum0 = __dp4a(s0 * 0x83DCD12Du, 0x01010101u, 0x6400u);
    const uint32_t sum1 = __dp4a(s1 * 0x83DCD12Du, 0x01010101u, 0x6400u);
    const uint32_t packed = __byte_perm(sum0, sum1, 0x5410u);
    constexpr uint32_t k_inv_u = 0x1EEE1EEEu, k_bias_u = 0xC931C931u;
    const __half2 h = *reinterpret_cast<const __half2*>(&packed);
    const __half2 k_inv = *reinterpret_cast<const __half2*>(&k_inv_u);
    const __half2 k_bias = *reinterpret_cast<const __half2*>(&k_bias_u);
    const __half2 r = __hfma2(h, k_inv, k_bias);
    return *reinterpret_cast<const uint32_t*>(&r);
}

/// One lane's 8 states of a 16 x 16 tile with K2 = 2 x bits per weight. Step t ends at bit step_end(K2, t) of the
/// tile's bitstream (MSB first in little-endian uint32 words) and its state is the 16 bits before that. Lane l's
/// last step, 8l + 7, ends at e = 8 (l + 1) K2 / 2 for even and odd K2 alike; step 8l + J ends ((7 - J) K2 + 1) / 2
/// bits earlier. The lane reads the words that hold bits [e - span, e) once and cuts the 8 states with constant shifts.
template <int K2> struct Exl3Win {
    static constexpr int W = 4 * K2;                      // uint32 per tile
    static constexpr int span = 16 + (7 * K2 + 1) / 2;    // bits from the start of state 0 to e
    static constexpr int step = (4 * K2) % 32;            // e advances 4 K2 bits per lane
    static constexpr int align = step == 0 ? 32 : (step & -step);
    static constexpr int s_max = 32 - align;              // largest (-e) mod 32
    static constexpr int NW = (span + s_max + 31) / 32;   // words to read
    static_assert(NW <= 3, "window wider than three words");
    int at[NW];
    int s;
    __device__ __forceinline__ explicit Exl3Win(int lane) {
        const int e = (lane + 1) * 4 * K2, hi = (e - 1) >> 5;
        s = (-e) & 31;
#pragma unroll
        for (int i = 0; i < NW; ++i) at[i] = hi - i < 0 ? hi - i + W : hi - i;   // tail-biting wrap
    }
    /// The state of step 8 lane + J from the normalized window (bit 0 of n[0] = bit e - 1 of the stream).
    template <int J> __device__ __forceinline__ static uint32_t state(const uint32_t (&n)[3]) {
        constexpr int p = ((7 - J) * K2 + 1) / 2, w = p >> 5, b = p & 31;
        if constexpr (b <= 16) return (n[w] >> b) & 0xFFFFu;
        else return __funnelshift_r(n[w], n[w + 1], b) & 0xFFFFu;
    }
    /// The lane's A fragment {a0, a1, a2, a3} of mma.m16n8k16 (A row = output column, A col = k), fp16.
    __device__ __forceinline__ void decode(const uint32_t* ws, uint32_t& a0, uint32_t& a1, uint32_t& a2,
                                           uint32_t& a3) const {
        uint32_t w[NW];
#pragma unroll
        for (int i = 0; i < NW; ++i) w[i] = ws[at[i]];
        uint32_t n[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const uint32_t lo = i < NW ? w[i < NW ? i : NW - 1] : 0u;
            const uint32_t hi = i + 1 < NW ? w[i + 1 < NW ? i + 1 : NW - 1] : 0u;
            n[i] = s_max == 0 ? lo : __funnelshift_r(lo, hi, s);
        }
        // steps 8l + {0, 1} -> (row g, k 2t, 2t + 1), {2, 3} -> (g, 2t + 8), {4, 5} -> (g + 8, 2t), {6, 7} -> (g + 8, 2t + 8)
        a0 = mul1_x2(state<0>(n), state<1>(n));
        a2 = mul1_x2(state<2>(n), state<3>(n));
        a1 = mul1_x2(state<4>(n), state<5>(n));
        a3 = mul1_x2(state<6>(n), state<7>(n));
    }
};

__device__ __forceinline__ void mma_f16(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
                                        uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/// Normalized Sylvester-Hadamard transform of 128 values, 4 per lane (element 4 lane + i), natural order.
__device__ __forceinline__ void warp_hadamard_128(float (&v)[4]) {
    const float a0 = v[0] + v[1], a1 = v[0] - v[1];
    const float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float peer = __shfl_xor_sync(0xFFFFFFFFu, v[i], mask);
            v[i] = hi ? (peer - v[i]) : (v[i] + peer);
        }
    }
    constexpr float inv_sqrt128 = 0.08838834764831845f;
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= inv_sqrt128;
}

// The rotated activations go to the tensor cores as an fp16 hi/lo pair (v = hi + lo / 2048, error at most
// 2^-23 |v|, the order of fp32's own rounding), so only fp32 summation error is left. The lo plane is scaled by 2^11
// so it stays out of fp16 subnormals and gets its own accumulators. Shared memory is 38.5 KiB a block (xs + xs_lo +
// ws): 2 blocks of 256 threads per SM on sm_120's 100 KiB, hence min-blocks 2 (4 would cap registers at 64 for an
// occupancy the shared memory cannot reach).
constexpr float kLoScale = 2048.0f, kLoInv = 1.0f / 2048.0f;

template <int K2>
__global__ __launch_bounds__(256, 2) void exl3_mma_kernel(const uint32_t* __restrict__ trellis,
                                                          const uint16_t* __restrict__ suh, int64_t rows, int64_t K,
                                                          const void* __restrict__ x, bool x_bf16,
                                                          float* __restrict__ y, int64_t ld_y, int T) {
    using Win = Exl3Win<K2>;
    constexpr int W = Win::W;
    __shared__ __align__(16) __half xs[kWarps][kTok][kXPad];      // rotated activations of the current input block, hi
    __shared__ __align__(16) __half xs_lo[kWarps][kTok][kXPad];   // lo: (v - hi) * 2048
    __shared__ __align__(16) uint32_t ws[kWarps][2][64];          // the parked tile pair
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, group = lane >> 2, tid4 = lane & 3;
    const int64_t tn = blockIdx.x, nt_count = rows / 16;
    const int tok0 = blockIdx.y * kTok, ntok = min(kTok, T - tok0);
    const int nkb = (int) (K / 128);
    const int kb0 = (int) ((int64_t) nkb * warp / kWarps), kb1 = (int) ((int64_t) nkb * (warp + 1) / kWarps);
    __half (*xw)[kXPad] = xs[warp];
    __half (*xlw)[kXPad] = xs_lo[warp];
    uint32_t (*wsw)[64] = ws[warp];
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;   // lo-plane partials, scaled by 2048

    if (kb0 < kb1) {
        const Win win(lane);
        const size_t stride = (size_t) nt_count * W;   // one k-tile further
        const uint32_t* g = trellis + ((size_t) kb0 * 8 * nt_count + tn) * W;
        auto load = [&](uint2 (&p)[2]) {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const uint32_t* gt = g + t * stride;
                p[t] = make_uint2(0u, 0u);
                if constexpr (W <= 32) {
                    if (lane < W) p[t].x = __ldg(gt + lane);
                } else {
                    if (lane < W / 2) {
                        p[t].x = __ldg(gt + 2 * lane);
                        p[t].y = __ldg(gt + 2 * lane + 1);
                    }
                }
            }
            g += 2 * stride;
        };
        uint2 cur[2], nxt[2] = {make_uint2(0u, 0u), make_uint2(0u, 0u)};
        load(cur);
        const int pairs = (kb1 - kb0) * 4;
#pragma unroll 1
        for (int p = 0; p < pairs; ++p) {
            if ((p & 3) == 0) {   // a new 128-wide input block: rotate it for every token of the block
                const int64_t k0 = (int64_t) (kb0 + (p >> 2)) * 128 + lane * 4;
                float sv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) sv[i] = __half2float(__ushort_as_half(suh[k0 + i]));
                for (int tt = 0; tt < ntok; ++tt) {   // warp-uniform
                    const int64_t base = (int64_t) (tok0 + tt) * K + k0;
                    float v[4];
                    if (x_bf16) {
                        const uint16_t* xb = static_cast<const uint16_t*>(x) + base;
#pragma unroll
                        for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(__ushort_as_bfloat16(xb[i])) * sv[i];
                    } else {
                        const float* xf = static_cast<const float*>(x) + base;
#pragma unroll
                        for (int i = 0; i < 4; ++i) v[i] = xf[i] * sv[i];
                    }
                    warp_hadamard_128(v);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const __half h = __float2half_rn(v[i]);
                        xw[tt][lane * 4 + i] = h;
                        xlw[tt][lane * 4 + i] = __float2half_rn((v[i] - __half2float(h)) * kLoScale);   // exact difference
                    }
                }
            }
            // park the current pair, then fetch the next one while this one is decoded
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                if constexpr (W <= 32) {
                    if (lane < W) wsw[t][lane] = cur[t].x;
                } else {
                    if (lane < W / 2) {
                        wsw[t][2 * lane] = cur[t].x;
                        wsw[t][2 * lane + 1] = cur[t].y;
                    }
                }
            }
            if (p + 1 < pairs) load(nxt);
            __syncwarp();
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t a0, a1, a2, a3;
                win.decode(wsw[t], a0, a1, a2, a3);
                const int kk = ((2 * p + t) & 7) * 16 + tid4 * 2;
                uint32_t b0 = 0u, b1 = 0u, l0 = 0u, l1 = 0u;
                if (group < ntok) {
                    b0 = *reinterpret_cast<const uint32_t*>(&xw[group][kk]);
                    b1 = *reinterpret_cast<const uint32_t*>(&xw[group][kk + 8]);
                    l0 = *reinterpret_cast<const uint32_t*>(&xlw[group][kk]);
                    l1 = *reinterpret_cast<const uint32_t*>(&xlw[group][kk + 8]);
                }
                mma_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                mma_f16(e0, e1, e2, e3, a0, a1, a2, a3, l0, l1);   // same decoded A fragment
            }
            __syncwarp();
            cur[0] = nxt[0];
            cur[1] = nxt[1];
        }
    }

    // fixed-order sum of the 8 warps' partials (d0: column g, token 2t; d1: g, 2t + 1; d2: g + 8, 2t; d3: g + 8, 2t + 1)
    d0 = fmaf(e0, kLoInv, d0);   // exact scaling by a power of two
    d1 = fmaf(e1, kLoInv, d1);
    d2 = fmaf(e2, kLoInv, d2);
    d3 = fmaf(e3, kLoInv, d3);
    __syncthreads();
    float* red = reinterpret_cast<float*>(&xs[0][0][0]);   // [kWarps][32][4], 4 KiB of the 17 KiB
    red[(warp * 32 + lane) * 4 + 0] = d0;
    red[(warp * 32 + lane) * 4 + 1] = d1;
    red[(warp * 32 + lane) * 4 + 2] = d2;
    red[(warp * 32 + lane) * 4 + 3] = d3;
    __syncthreads();
    if (warp == 0) {
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int w = 0; w < kWarps; ++w) {
#pragma unroll
            for (int i = 0; i < 4; ++i) s[i] += red[(w * 32 + lane) * 4 + i];
        }
        const int t0 = 2 * tid4, t1 = t0 + 1;
        const int64_t c = tn * 16 + group;
        if (t0 < ntok) {
            y[(int64_t) (tok0 + t0) * ld_y + c] = s[0];
            y[(int64_t) (tok0 + t0) * ld_y + c + 8] = s[2];
        }
        if (t1 < ntok) {
            y[(int64_t) (tok0 + t1) * ld_y + c] = s[1];
            y[(int64_t) (tok0 + t1) * ld_y + c + 8] = s[3];
        }
    }
}

/// y[t][128 b + i] = svh * H(y[t][128 b ..]) in place. Grid (rows / 128, T), one warp.
__global__ void exl3_out_had_kernel(float* __restrict__ y, const uint16_t* __restrict__ svh, int64_t ld_y) {
    const int lane = threadIdx.x & 31;
    const int64_t col = (int64_t) blockIdx.x * 128 + lane * 4;
    float* p = y + (int64_t) blockIdx.y * ld_y + col;
    float v[4] = {p[0], p[1], p[2], p[3]};
    warp_hadamard_128(v);
#pragma unroll
    for (int i = 0; i < 4; ++i) p[i] = v[i] * __half2float(__ushort_as_half(svh[col + i]));
}

__global__ void exl3_swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                   uint16_t* __restrict__ act_h, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float g = gate[i];
        act_h[i] = __bfloat16_as_ushort(__float2bfloat16(g / (1.0f + expf(-g)) * up[i]));   // BF16 bits
    }
}

template <int K2>
void launch_mma(const Exl3DenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int T, cudaStream_t s) {
    const dim3 grid((unsigned) (m.rows / 16), (unsigned) ((T + kTok - 1) / kTok));
    exl3_mma_kernel<K2><<<grid, 256, 0, s>>>(reinterpret_cast<const uint32_t*>(m.trellis), m.suh, m.rows, m.K, x,
                                              x_bf16, y, ld_y, T);
}

}  // namespace

void exl3_swiglu(const float* gate, const float* up, uint16_t* act_h, int64_t rows, int64_t n_ff, void* stream) {
    const int64_t n = rows * n_ff;
    if (n <= 0) return;
    exl3_swiglu_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(gate, up, act_h, n);
}

void exl3_dense_gemm(const Exl3DenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int T,
                     void* stream) {
    if (!m.trellis || !m.suh || !m.svh) throw std::invalid_argument("exl3_dense: null matrix pointer");
    if (m.K % 128 || m.rows % 128 || m.K <= 0 || m.rows <= 0)
        throw std::invalid_argument("exl3_dense: K and rows must be multiples of 128");
    if (T < 1) throw std::invalid_argument("exl3_dense: T must be at least 1");
    const cudaStream_t s = (cudaStream_t) stream;
    constexpr int kChunk = 65535;   // grid.y limit of the output kernel; the GEMM's is kTok times that
    for (int t0 = 0; t0 < T; t0 += kChunk) {
        const int n = T - t0 < kChunk ? T - t0 : kChunk;
        const void* xc = static_cast<const char*>(x) + (size_t) t0 * m.K * (x_bf16 ? 2 : 4);
        float* yc = y + (size_t) t0 * ld_y;
        switch (m.k2) {
            case 2: launch_mma<2>(m, xc, x_bf16, yc, ld_y, n, s); break;
            case 3: launch_mma<3>(m, xc, x_bf16, yc, ld_y, n, s); break;
            case 4: launch_mma<4>(m, xc, x_bf16, yc, ld_y, n, s); break;
            case 5: launch_mma<5>(m, xc, x_bf16, yc, ld_y, n, s); break;
            case 6: launch_mma<6>(m, xc, x_bf16, yc, ld_y, n, s); break;
            case 7: launch_mma<7>(m, xc, x_bf16, yc, ld_y, n, s); break;
            case 8: launch_mma<8>(m, xc, x_bf16, yc, ld_y, n, s); break;
            case 10: launch_mma<10>(m, xc, x_bf16, yc, ld_y, n, s); break;
            case 12: launch_mma<12>(m, xc, x_bf16, yc, ld_y, n, s); break;
            case 14: launch_mma<14>(m, xc, x_bf16, yc, ld_y, n, s); break;
            case 16: launch_mma<16>(m, xc, x_bf16, yc, ld_y, n, s); break;
            default: throw std::invalid_argument("exl3_dense: invalid k2");
        }
        exl3_out_had_kernel<<<dim3((unsigned) (m.rows / 128), (unsigned) n), 32, 0, s>>>(yc, m.svh, ld_y);
    }
}

}  // namespace basalt::models::museglimmer
