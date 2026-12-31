// tests/models/museglimmer/exl3_dense_parity.cu - EXL3 mul1 decode GEMM against a double-precision host reference
// transcribed from tools/convert/exl3.py (tile unpacking, mul1, Hadamard), for k2 = 8 (4 bpw) and k2 = 7 (3.5 bpw).
#include "basalt/models/museglimmer/exl3_dense.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace mg = basalt::models::museglimmer;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}
void need(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

uint16_t f16(float v) {
    // the fp16 bits of v (round-to-nearest-even), not the half value
    return __half_as_ushort(__float2half(v));
}

// The reference, in double, from exl3.py: W = diag(suh) Hk inner Hn diag(svh), y = W^T x.
double mul1_ref(uint16_t state) {
    uint32_t p = (uint32_t) state * 0x83DCD12Du;
    double bytesum = (p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + ((p >> 24) & 0xFFu);
    double kinv = (double) __half2float(__ushort_as_half(0x1EEE));
    double kbias = (double) __half2float(__ushort_as_half(0xC931));
    // exllamav3's codebook is fp16: one fp16 fma. The float product and sum are exact here (22 + 11 bits), so a
    // single rounding to fp16 gives the same value as the kernel's __hfma2.
    const float exact = (float) ((1024.0 + bytesum) * kinv + kbias);
    return (double) __half2float(__float2half(exact));
}

int step_end(int k2, int t) {
    if ((k2 & 1) == 0) return (t + 1) * (k2 / 2);
    const int ka = k2 / 2;
    return ((t + 1) / 2) * k2 + ((t & 1) == 0 ? ka : 0);
}

uint16_t state_ref(const uint32_t* w, int k2, int t) {
    const int e = step_end(k2, t);
    const int hi = (e - 1) / 32;
    const int sh = (hi + 1) * 32 - e;
    uint32_t v = w[hi] >> sh;
    if (sh > 16) v |= w[(hi - 1 + 4 * k2) % (4 * k2)] << (32 - sh);   // tail-biting: exl3.py's (hi - 1) % nw
    return (uint16_t) v;
}

void hadamard_ref(std::vector<double>& a) {
    const int n = (int) a.size();
    for (int len = 1; len < n; len <<= 1)
        for (int i = 0; i < n; i += 2 * len)
            for (int j = 0; j < len; ++j) {
                const double u = a[i + j], v = a[i + j + len];
                a[i + j] = u + v;
                a[i + j + len] = u - v;
            }
    const double s = 1.0 / std::sqrt((double) n);
    for (double& v : a) v *= s;
}

std::vector<double> reference(const std::vector<uint16_t>& trellis, const std::vector<uint16_t>& suh,
                              const std::vector<uint16_t>& svh, int64_t K, int64_t rows, int k2,
                              const std::vector<float>& x, int T) {
    // inner [K][rows] in double
    std::vector<double> inner((size_t) K * rows);
    const int words = 8 * k2;
    // PERM from exl3.py
    std::vector<int> perm(256);
    for (int t = 0; t < 32; ++t) {
        const int r0 = (t % 4) * 2, c0 = t / 4;
        const int rc[8][2] = {{r0, c0}, {r0 + 1, c0}, {r0 + 8, c0}, {r0 + 9, c0},
                              {r0, c0 + 8}, {r0 + 1, c0 + 8}, {r0 + 8, c0 + 8}, {r0 + 9, c0 + 8}};
        for (int j = 0; j < 8; ++j) perm[t * 8 + j] = rc[j][0] * 16 + rc[j][1];
    }
    for (int64_t kt = 0; kt < K / 16; ++kt)
        for (int64_t nt = 0; nt < rows / 16; ++nt) {
            const uint32_t* w = (const uint32_t*) (trellis.data() + (kt * (rows / 16) + nt) * words);
            for (int t = 0; t < 256; ++t) {
                const int el = perm[t];
                inner[(kt * 16 + el / 16) * rows + (nt * 16 + el % 16)] = mul1_ref(state_ref(w, k2, t));
            }
        }
    std::vector<double> y((size_t) T * rows);
    for (int t = 0; t < T; ++t) {
        std::vector<double> b(K);
        for (int64_t i = 0; i < K; ++i) b[(size_t) i] = (double) x[(size_t) t * K + i] * __half2float(__ushort_as_half(suh[(size_t) i]));
        for (int64_t blk = 0; blk < K / 128; ++blk) {
            std::vector<double> seg(b.begin() + blk * 128, b.begin() + (blk + 1) * 128);
            hadamard_ref(seg);
            for (int64_t i = 0; i < 128; ++i) b[(size_t) blk * 128 + i] = seg[(size_t) i];
        }
        std::vector<double> c(rows, 0.0);
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t i = 0; i < K; ++i) c[(size_t) r] += inner[(size_t) i * rows + r] * b[(size_t) i];
        for (int64_t blk = 0; blk < rows / 128; ++blk) {
            std::vector<double> seg(c.begin() + blk * 128, c.begin() + (blk + 1) * 128);
            hadamard_ref(seg);
            for (int64_t i = 0; i < 128; ++i) c[(size_t) blk * 128 + i] = seg[(size_t) i];
        }
        for (int64_t r = 0; r < rows; ++r)
            y[(size_t) t * rows + r] = c[(size_t) r] * __half2float(__ushort_as_half(svh[(size_t) r]));
    }
    return y;
}

void run_case(int64_t K, int64_t rows, int k2, int T, uint32_t seed) {
    std::mt19937 rng(seed);
    const int words = 8 * k2;
    std::vector<uint16_t> trellis((size_t) (K / 16) * (rows / 16) * words);
    for (auto& v : trellis) v = (uint16_t) rng();
    std::uniform_real_distribution<float> sd(0.25f, 1.5f);
    std::vector<uint16_t> suh((size_t) K), svh((size_t) rows);
    for (int64_t i = 0; i < K; ++i) suh[(size_t) i] = f16((rng() & 1 ? 1.f : -1.f) * sd(rng));
    for (int64_t i = 0; i < rows; ++i) svh[(size_t) i] = f16((rng() & 1 ? 1.f : -1.f) * sd(rng));
    std::uniform_real_distribution<float> xd(-1.f, 1.f);
    std::vector<float> x((size_t) T * K);
    for (auto& v : x) v = xd(rng);

    uint16_t *d_t, *d_suh, *d_svh;
    float *d_x, *d_y;
    need(cudaMalloc(&d_t, trellis.size() * 2), "trellis");
    need(cudaMalloc(&d_suh, suh.size() * 2), "suh");
    need(cudaMalloc(&d_svh, svh.size() * 2), "svh");
    need(cudaMalloc(&d_x, x.size() * 4), "x");
    need(cudaMalloc(&d_y, (size_t) T * rows * 4), "y");
    need(cudaMemcpy(d_t, trellis.data(), trellis.size() * 2, cudaMemcpyHostToDevice), "h2d trellis");
    need(cudaMemcpy(d_suh, suh.data(), suh.size() * 2, cudaMemcpyHostToDevice), "h2d suh");
    need(cudaMemcpy(d_svh, svh.data(), svh.size() * 2, cudaMemcpyHostToDevice), "h2d svh");
    need(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "h2d x");
    mg::Exl3DenseMat m{d_t, d_suh, d_svh, rows, K, k2};
    mg::exl3_dense_gemm(m, d_x, false, d_y, rows, T, nullptr);
    need(cudaGetLastError(), "launch");
    need(cudaDeviceSynchronize(), "sync");
    std::vector<float> got((size_t) T * rows);
    need(cudaMemcpy(got.data(), d_y, got.size() * 4, cudaMemcpyDeviceToHost), "d2h y");
    const auto want = reference(trellis, suh, svh, K, rows, k2, x, T);
    // the kernel rounds the rotated activations to fp16 (as exllamav3 does): ~3e-4 of max_ref is expected
    double max_err = 0, max_ref = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        max_err = std::max(max_err, std::abs((double) got[i] - want[i]));
        max_ref = std::max(max_ref, std::abs(want[i]));
    }
    char what[128];
    std::snprintf(what, sizeof what, "K=%lld rows=%lld k2=%d T=%d max_err=%.3g max_ref=%.3g", (long long) K,
                  (long long) rows, k2, T, max_err, max_ref);
    check(max_err <= 1e-3 * std::max(1.0, max_ref), what);
    // the BF16-input path (the text and vision paths feed bf16 rows): x rounded to BF16, round-to-nearest-even
    std::vector<uint16_t> xb(x.size());
    std::vector<float> xb_f(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        uint32_t u;
        std::memcpy(&u, &x[i], 4);
        const uint32_t r = (u + 0x7fffu + ((u >> 16) & 1u)) & ~0xffffu;
        xb[i] = (uint16_t) (r >> 16);
        std::memcpy(&xb_f[i], &r, 4);
    }
    uint16_t* d_xb;
    need(cudaMalloc(&d_xb, xb.size() * 2), "x bf16");
    need(cudaMemcpy(d_xb, xb.data(), xb.size() * 2, cudaMemcpyHostToDevice), "h2d x bf16");
    mg::exl3_dense_gemm(m, d_xb, true, d_y, rows, T, nullptr);
    need(cudaGetLastError(), "launch bf16");
    need(cudaDeviceSynchronize(), "sync bf16");
    need(cudaMemcpy(got.data(), d_y, got.size() * 4, cudaMemcpyDeviceToHost), "d2h y bf16");
    const auto want_b = reference(trellis, suh, svh, K, rows, k2, xb_f, T);
    max_err = 0;
    max_ref = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        max_err = std::max(max_err, std::abs((double) got[i] - want_b[i]));
        max_ref = std::max(max_ref, std::abs(want_b[i]));
    }
    std::snprintf(what, sizeof what, "bf16 K=%lld rows=%lld k2=%d T=%d max_err=%.3g max_ref=%.3g", (long long) K,
                  (long long) rows, k2, T, max_err, max_ref);
    check(max_err <= 1e-3 * std::max(1.0, max_ref), what);
    cudaFree(d_xb);
    cudaFree(d_t);
    cudaFree(d_suh);
    cudaFree(d_svh);
    cudaFree(d_x);
    cudaFree(d_y);
}

}  // namespace

int main() {
    run_case(128, 128, 8, 3, 1234);
    run_case(128, 128, 7, 2, 5678);
    run_case(256, 256, 8, 1, 42);
    run_case(128, 256, 3, 4, 99);
    run_case(1536, 1536, 12, 16, 31337);   // the vision tower's q/k/v/out dims at 6.0 bpw
    run_case(1024, 256, 16, 9, 7);         // 8 bpw: two-word tile loads, a part-filled token block
    run_case(2048, 384, 5, 1, 11);         // 2.5 bpw, single-token decode, K split over all 8 warps
    if (failures) std::printf("FAIL: %d case(s)\n", failures);
    return failures ? 1 : 0;
}
