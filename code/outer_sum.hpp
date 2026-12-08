// outer_sum.hpp — two-vector masked outer sum: S(N,H) = { a_i + b_j : b_j < a_i },
//   a = [2^(H-1), ..., 2^(N-1)],  b = S(N-1, H-1) built bottom-up.
// Row i (MSB e = H-1+i) starts at C(e,H) and has length C(e,H-1); its b-elements
// are exactly the prefix b[0 .. C(e,H-1)). No carries occur, so + and | agree.
//
// Changes from the first draft:
//   * binomials come from cw::binom (exact table) instead of an overflowing loop;
//   * prefix lengths and row offsets use the closed forms instead of linear scans;
//   * the final outer sum is split into fixed-size (row, j-range) tasks, so the
//     last row (H/N of all output) no longer lands on a single thread.
#pragma once
#include <vector>
#include "common.hpp"
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace cw {

namespace detail {
// dst[j] = P + src[j] for j in [0, n)
inline void broadcast_add(u64* dst, const u64* src, std::size_t n, u64 P) {
    std::size_t j = 0;
#if defined(__AVX2__)
    const __m256i vP = _mm256_set1_epi64x((long long)P);
    for (; j + 4 <= n; j += 4)
        _mm256_storeu_si256((__m256i*)(dst + j),
                            _mm256_add_epi64(vP, _mm256_loadu_si256((const __m256i*)(src + j))));
#elif defined(__ARM_NEON)
    const uint64x2_t vP = vdupq_n_u64(P);
    for (; j + 2 <= n; j += 2) vst1q_u64(dst + j, vaddq_u64(vP, vld1q_u64(src + j)));
#endif
    for (; j < n; ++j) dst[j] = P + src[j];
}
}  // namespace detail

// Builds S(n, h) into `dst` using `tmp` as ping-pong space. Both need C(n,h) slots.
// Layer w is truncated to the bits it can ever use: max bit < n - (h - w).
inline void build_bitmask_layer(u64* dst, u64* tmp, int n, int h) {
    // Choose the starting buffer so that layer h lands in dst.
    u64* cur = (h % 2 == 1) ? dst : tmp;
    u64* nxt = (h % 2 == 1) ? tmp : dst;
    const int n1 = n - h + 1;
    for (int j = 0; j < n1; ++j) cur[j] = 1ULL << j;           // S(n-h+1, 1)
    for (int w = 2; w <= h; ++w) {
        const int max_n = n - (h - w);
        std::size_t out = 0;
        for (int bit = w - 1; bit < max_n; ++bit) {
            const std::size_t cnt = binom(bit, w - 1);          // #{ x in layer w-1 : x < 2^bit }
            detail::broadcast_add(nxt + out, cur, cnt, 1ULL << bit);
            out += cnt;
        }
        std::swap(cur, nxt);
    }
}

// out needs C(N,H) slots; aux needs C(N-1,H-1) slots.
inline std::size_t outer_sum_parallel(u64* out, u64* aux, int N, int H,
                                      std::size_t block = 1 << 15) {
    if (H <= 0 || H > N || N > 64) return 0;
    if (H == 1) { for (int j = 0; j < N; ++j) out[j] = 1ULL << j; return N; }

    // b = S(N-1, H-1) into aux; `out` is free until the final pass, so use it as scratch.
    build_bitmask_layer(aux, out, N - 1, H - 1);
    const u64* b = aux;

    struct Task { int e; std::size_t j0, j1; };
    std::vector<Task> tasks;
    for (int e = H - 1; e <= N - 1; ++e) {
        const std::size_t len = binom(e, H - 1);
        for (std::size_t j0 = 0; j0 < len; j0 += block)
            tasks.push_back({e, j0, j0 + block < len ? j0 + block : len});
    }
    #pragma omp parallel for schedule(dynamic, 1)
    for (std::size_t t = 0; t < tasks.size(); ++t) {
        const Task& T = tasks[t];
        u64* dst = out + binom(T.e, H) + T.j0;
        detail::broadcast_add(dst, b + T.j0, T.j1 - T.j0, 1ULL << T.e);
    }
    return binom(N, H);
}

// Convenience wrapper with the original signature.
inline std::vector<u64> generate_parallel_outer_sum(int N, int H) {
    if (H <= 0 || H > N || N > 64) return {};
    std::vector<u64> out(binom(N, H)), aux(H >= 2 ? binom(N - 1, H - 1) : 1);
    outer_sum_parallel(out.data(), aux.data(), N, H);
    return out;
}

}  // namespace cw
