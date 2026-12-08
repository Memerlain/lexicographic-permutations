// parallel.hpp — multi-threaded (OpenMP) versions.
//
//   bootstrap_parallel_levels : parallel form of the self-bootstrapping row
//       recurrence. The sequential algorithm cannot be split across threads
//       as-is (every row reads all earlier output, and reads its own appends).
//       Using the closed-form row layout — row with MSB e of S(n,h) starts at
//       C(e,h) and has length C(e,h-1) — each level S(n,h) is built from the
//       complete previous level S(n-1,h-1) with independent, perfectly
//       parallel broadcast-OR blocks, from S(N-H+1,1) up to S(N,H).
//       Trade-off vs. the original: the lower sequence is materialized level by
//       level instead of being fed back from the output's odd elements.
//       Total work = sum_{h=1..H} C(N-H+h, h) <= C(N,H) * (1 + H/N + ...).
//   gosper_parallel          : rank-range split, each thread runs AVX-512 Gosper
//   two_level_parallel       : hi-range split, offsets from count_less()
#pragma once
#include <omp.h>
#include <immintrin.h>
#include <vector>
#include "baselines.hpp"

namespace cw {

// out needs C(N,H)+kSlack slots, scratch needs C(N-1,H-1)+kSlack slots.
// Level h lives in `out` if (H-h) is even, else in `scratch`, so the final
// level lands in `out` and every level's source is in the other buffer.
inline std::size_t bootstrap_parallel_levels(u64* out, u64* scratch, int N, int H,
                                             std::size_t block = 1 << 15) {
    auto buf = [&](int h) { return ((H - h) % 2 == 0) ? out : scratch; };
    u64* first = buf(1);
    const int n1 = N - H + 1;
    for (int j = 0; j < n1; ++j) first[j] = 1ULL << j;     // S(N-H+1, 1)
    struct Task { int e; std::size_t j0, j1, off; };
    std::vector<Task> tasks;
    for (int h = 2; h <= H; ++h) {
        const int n = N - H + h;
        const u64* src = buf(h - 1);
        u64* dst = buf(h);
        tasks.clear();
        for (int e = h - 1; e <= n - 1; ++e) {
            const std::size_t off = binom(e, h), len = binom(e, h - 1);
            for (std::size_t j0 = 0; j0 < len; j0 += block)
                tasks.push_back({e, j0, j0 + block < len ? j0 + block : len, off});
        }
        #pragma omp parallel for schedule(dynamic, 1)
        for (std::size_t t = 0; t < tasks.size(); ++t) {
            const Task& T = tasks[t];
            const u64 P = 1ULL << T.e;
            u64* o = dst + T.off;
            std::size_t j = T.j0;
#if defined(__AVX512F__)
            const __m512i vP = _mm512_set1_epi64((long long)P);
            for (; j + 8 <= T.j1; j += 8)
                _mm512_storeu_si512(o + j, _mm512_or_si512(vP, _mm512_loadu_si512(src + j)));
#endif
            for (; j < T.j1; ++j) o[j] = P | src[j];
        }
    }
    return binom(N, H);
}

#if defined(__AVX512F__) && defined(__AVX512CD__)
inline std::size_t gosper_parallel(u64* out, int N, int H) {
    const u64 cnt = binom(N, H);
    #pragma omp parallel
    {
        const int T = omp_get_num_threads(), t = omp_get_thread_num();
        const u64 r0 = cnt * t / T, r1 = cnt * (t + 1) / T;
        gosper_avx512_range<4>(out, N, H, r0, r1);
    }
    return cnt;
}
#endif

inline std::size_t two_level_parallel(u64* out, int N, int H) {
    if (H == N) { out[0] = low_ones(H); return 1; }
    const LowTables Tb(N, H);
    const int m = N - Tb.k;
    const u64 hi_end = m >= 64 ? ~0ULL : (1ULL << m);
    const int chunks_wanted = 64 * omp_get_max_threads();
    const u64 nchunks = hi_end < (u64)chunks_wanted ? hi_end : (u64)chunks_wanted;
    #pragma omp parallel for schedule(dynamic, 1)
    for (u64 c = 0; c < nchunks; ++c) {
        const u64 lo = hi_end / nchunks * c + (c < hi_end % nchunks ? c : hi_end % nchunks);
        const u64 hi = lo + hi_end / nchunks + (c < hi_end % nchunks ? 1 : 0);
        const u64 off = count_less(lo << Tb.k, H);   // rank of first word with this hi
        two_level_range(out + off, Tb, N, H, lo, hi);
    }
    return binom(N, H);
}

}  // namespace cw
