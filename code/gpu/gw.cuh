// gw.cuh — per-thread work functions shared by the GPU benchmark and the CPU self-test.
// Every function here is plain arithmetic on 64-bit words, so the same code runs on the
// GPU (inside kernels) and on the CPU (selftest.cpp), which lets the logic be checked
// without a GPU.
//
// Consume mode: each output word w is folded into a 64-bit sum as mix(w) = w ^ (w >> 31).
// The sum is order-independent, so all methods must produce the same checksum.
// mix is nonlinear on purpose: with a plain XOR, the compiler (or a clever kernel) could
// replace the across-rows loop by a closed form, and the benchmark would be meaningless.
#pragma once
#include <cstdint>

#if defined(__CUDACC__)
#define HD __host__ __device__ __forceinline__
#else
#define HD inline
#endif

namespace gw {

using u64 = std::uint64_t;
constexpr int kW = 65;  // binomial table is kW x kW, row-major: tbl[n * kW + k] = C(n, k)

HD u64 binom(const u64* tbl, int n, int k) {
    return (k < 0 || n < 0 || k > n) ? 0 : tbl[n * kW + k];
}

HD int ctz64(u64 v) {
#if defined(__CUDA_ARCH__)
    return __ffsll((long long)v) - 1;
#else
    return __builtin_ctzll(v);
#endif
}

HD int msb64(u64 v) {  // v != 0
#if defined(__CUDA_ARCH__)
    return 63 - __clzll((long long)v);
#else
    return 63 - __builtin_clzll(v);
#endif
}

HD u64 mix(u64 w) { return w ^ (w >> 31); }

// m-th (0-based) N-bit word of weight H in ascending order (colex unranking).
HD u64 unrank(const u64* tbl, u64 m, int N, int H) {
    u64 v = 0;
    int c = N - 1;
    for (int h = H; h >= 1; --h) {
        while (binom(tbl, c, h) > m) --c;
        v |= 1ULL << c;
        m -= binom(tbl, c, h);
        --c;
    }
    return v;
}

// Next larger word with the same popcount (Gosper / Anderson, division-free).
HD u64 gosper_next(u64 v) {
    const u64 t = v | (v - 1);
    const int s = ctz64(v) + 1;
    const u64 lo = (~t & (t + 1)) - 1;
    return (t + 1) | (s >= 64 ? 0 : (lo >> s));
}

// Method 1 — per-thread Gosper: ranks [r0, r1) of S(N, H).
HD u64 work_gosper(const u64* tbl, u64 r0, u64 r1, int N, int H) {
    if (r0 >= r1) return 0;
    u64 acc = 0, v = unrank(tbl, r0, N, H);
    for (u64 i = r0;; ) {
        acc += mix(v);
        if (++i == r1) break;
        v = gosper_next(v);
    }
    return acc;
}

// Method 2 — stateless: unrank one element.
HD u64 work_unrank(const u64* tbl, u64 m, int N, int H) {
    return mix(unrank(tbl, m, N, H));
}

// Method 3 — across rows: b[j] for j in [j0, j1) of S(N-1, H-1) by Gosper; each b is
// shared by every row e with b < 2^e, i.e. e = msb(b)+1 .. N-1. Requires H >= 2.
HD u64 work_column(const u64* tbl, u64 j0, u64 j1, int N, int H) {
    if (j0 >= j1) return 0;
    u64 acc = 0, b = unrank(tbl, j0, N - 1, H - 1);
    for (u64 j = j0;; ) {
        for (int e = msb64(b) + 1; e <= N - 1; ++e) acc += mix((1ULL << e) | b);
        if (++j == j1) break;
        b = gosper_next(b);
    }
    return acc;
}

}  // namespace gw
