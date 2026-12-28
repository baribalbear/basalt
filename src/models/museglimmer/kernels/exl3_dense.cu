// src/models/museglimmer/kernels/exl3_dense.cu - EXL3 mul1 decode GEMM (T tokens, one 128-thread block per
// 128 output rows per token). The inner matrix is never materialized: each thread unpacks the 16 states of its
// output column from every 16 x 16 tile, one mul1 value each, against the input block's Hadamard transform.
// y = Hn (inner^T (Hk (suh * x))) * svh; both Hadamards run unnormalized, so the result is divided by 128.
#include "basalt/models/museglimmer/exl3_dense.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>

namespace basalt::models::museglimmer {
namespace {

// _INV_PERM from tools/convert/exl3.py: _INV_PERM[PERM[t]] == t, so element (row, col) of a tile is step
// _INV_PERM[row * 16 + col].
__device__ const int kInvPerm[256] = {
    0, 32, 64, 96, 128, 160, 192, 224, 4, 36, 68, 100, 132, 164, 196, 228,
    1, 33, 65, 97, 129, 161, 193, 225, 5, 37, 69, 101, 133, 165, 197, 229,
    8, 40, 72, 104, 136, 168, 200, 232, 12, 44, 76, 108, 140, 172, 204, 236,
    9, 41, 73, 105, 137, 169, 201, 233, 13, 45, 77, 109, 141, 173, 205, 237,
    16, 48, 80, 112, 144, 176, 208, 240, 20, 52, 84, 116, 148, 180, 212, 244,
    17, 49, 81, 113, 145, 177, 209, 241, 21, 53, 85, 117, 149, 181, 213, 245,
    24, 56, 88, 120, 152, 184, 216, 248, 28, 60, 92, 124, 156, 188, 220, 252,
    25, 57, 89, 121, 153, 185, 217, 249, 29, 61, 93, 125, 157, 189, 221, 253,
    2, 34, 66, 98, 130, 162, 194, 226, 6, 38, 70, 102, 134, 166, 198, 230,
    3, 35, 67, 99, 131, 163, 195, 227, 7, 39, 71, 103, 135, 167, 199, 231,
    10, 42, 74, 106, 138, 170, 202, 234, 14, 46, 78, 110, 142, 174, 206, 238,
    11, 43, 75, 107, 139, 171, 203, 235, 15, 47, 79, 111, 143, 175, 207, 239,
    18, 50, 82, 114, 146, 178, 210, 242, 22, 54, 86, 118, 150, 182, 214, 246,
    19, 51, 83, 115, 147, 179, 211, 243, 23, 55, 87, 119, 151, 183, 215, 247,
    26, 58, 90, 122, 154, 186, 218, 250, 30, 62, 94, 126, 158, 190, 222, 254,
    27, 59, 91, 123, 155, 187, 219, 251, 31, 63, 95, 127, 159, 191, 223, 255,
};

__device__ __forceinline__ int step_end(int k2, int t) {
    if ((k2 & 1) == 0) return (t + 1) * (k2 / 2);
    const int ka = k2 / 2;
    return ((t + 1) / 2) * k2 + ((t & 1) == 0 ? ka : 0);
}

/// The 16-bit state of step `t` of a tile, as tools/convert/exl3.py's _unpack_states_u32 reads it:
/// the 16 bits ending at step_end(t) - 1, most significant bit first, from little-endian uint32 words.
__device__ __forceinline__ uint16_t tile_state(const uint32_t* w, int k2, int t) {
    const int e = step_end(k2, t);
    const int hi = (e - 1) / 32;
    const int sh = (hi + 1) * 32 - e;
    uint32_t v = w[hi] >> sh;
    if (sh > 16) {
        const int lo = (hi - 1) % (4 * k2);
        v |= w[lo] << (32 - sh);
    }
    return (uint16_t) v;
}

/// The mul1 weight of a state: fp16(fma(1024 + bytesum(state * 0x83DCD12D mod 2^32), K_INV, K_BIAS)).
__device__ __forceinline__ float mul1_value(uint16_t state) {
    const uint32_t p = (uint32_t) state * 0x83DCD12Du;
    const float bytesum = (float) ((p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + ((p >> 24) & 0xFFu));
    const float kinv = __half2float(__ushort_as_half(0x1EEE));
    const float kbias = __half2float(__ushort_as_half(0xC931));
    return (1024.0f + bytesum) * kinv + kbias;
}

/// Unnormalized Sylvester-Hadamard transform of 128 shared values, one butterfly pair per thread per stage.
__device__ __forceinline__ void hadamard128(float* a) {
    for (int len = 1; len < 128; len <<= 1) {
        const int i = threadIdx.x;
        if ((i & len) == 0) {
            const float u = a[i], v = a[i + len];
            a[i] = u + v;
            a[i + len] = u - v;
        }
        __syncthreads();
    }
}

__global__ void exl3_dense_kernel(const uint16_t* trellis, const uint16_t* suh, const uint16_t* svh,
                                  int64_t rows, int64_t K, int k2, const void* x, bool x_bf16, float* y,
                                  int64_t ld_y) {
    __shared__ float b[128];   // one input block's transform
    __shared__ float c[128];   // this output block's pre-Hadamard accumulators
    const int o = threadIdx.x;                 // output position in the block
    const int nt_local = o / 16, col = o % 16;
    const int nblock = blockIdx.x, token = blockIdx.y;
    const int words = 8 * k2;                  // uint16 per tile
    const int64_t nt_count = rows / 16;
    c[o] = 0.0f;
    __syncthreads();
    for (int64_t kblock = 0; kblock < K / 128; ++kblock) {
        const int64_t k0 = kblock * 128;
        float xv = x_bf16 ? __bfloat162float(__ushort_as_bfloat16(((const uint16_t*) x)[token * K + k0 + o]))
                          : ((const float*) x)[token * K + k0 + o];
        b[o] = xv * __half2float(__ushort_as_half(suh[k0 + o]));
        __syncthreads();
        hadamard128(b);
        for (int kt = 0; kt < 8; ++kt) {
            const int64_t kt_global = kblock * 8 + kt;
            const int64_t nt_global = nblock * 8 + nt_local;
            const uint32_t* tile = (const uint32_t*) (trellis + (kt_global * nt_count + nt_global) * words);
            float acc = 0.0f;
            for (int r = 0; r < 16; ++r) {
                const uint16_t state = tile_state(tile, k2, kInvPerm[r * 16 + col]);
                acc += mul1_value(state) * b[kt * 16 + r];
            }
            c[o] += acc;
        }
        __syncthreads();
    }
    hadamard128(c);
    y[token * ld_y + nblock * 128 + o] = c[o] * __half2float(__ushort_as_half(svh[nblock * 128 + o])) / 128.0f;
}

__global__ void exl3_swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                   uint16_t* __restrict__ act_h, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float g = gate[i];
        act_h[i] = __float2half(g / (1.0f + expf(-g)) * up[i]);
    }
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
    if (m.k2 < 2 || m.k2 > 16 || (m.k2 % 2 == 1 && m.k2 != 3 && m.k2 != 5 && m.k2 != 7))
        throw std::invalid_argument("exl3_dense: invalid k2");
    if (T < 1) throw std::invalid_argument("exl3_dense: T must be at least 1");
    dim3 grid((unsigned) (m.rows / 128), (unsigned) T);
    exl3_dense_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(m.trellis, m.suh, m.svh, m.rows, m.K, m.k2, x,
                                                                x_bf16, y, ld_y);
}

}  // namespace basalt::models::museglimmer
