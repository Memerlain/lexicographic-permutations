// baselines.hpp — single-thread comparison baselines.
//   gosper_scalar      : B1, Gosper's hack (latency-bound reference)
//   gosper_multi<K>    : B2, K interleaved chains seeded by unranking (ILP)
//   gosper_avx512_range: B3, 32 lane-parallel chains with 8x8 transposed stores
//   concat_rows        : B4, ablation: the row recurrence with S(N-1,H-1) given
//   two_level          : B5, high bits enumerated in order, low k bits from
//                        cache-resident tables (k chosen adaptively);
//                        inner loop = broadcast OR + store
#pragma once
#include <immintrin.h>
#include <algorithm>
#include <bit>
#include <vector>
#include "common.hpp"

namespace cw {

// ---------------- B1 ----------------
inline std::size_t gosper_scalar(u64* out, int N, int H) {
    const std::size_t cnt = binom(N, H);
    u64 v = low_ones(H);
    for (std::size_t i = 0; i + 1 < cnt; ++i) { out[i] = v; v = gosper_next(v); }
    out[cnt - 1] = v;
    return cnt;
}

// Scalar range [r0, r1) — used by tails and by the parallel driver.
inline void gosper_scalar_range(u64* out, int N, int H, u64 r0, u64 r1) {
    if (r0 >= r1) return;
    u64 v = unrank(r0, N, H);
    for (u64 i = r0; i < r1; ++i) { out[i] = v; if (i + 1 < r1) v = gosper_next(v); }
}

// ---------------- B2 ----------------
template <int K>
inline std::size_t gosper_multi(u64* out, int N, int H) {
    const std::size_t cnt = binom(N, H);
    if (cnt < (std::size_t)K * 4) return gosper_scalar(out, N, H);
    const std::size_t len = cnt / K;
    u64 v[K];
    std::size_t base[K];
    for (int k = 0; k < K; ++k) { base[k] = k * len; v[k] = unrank(base[k], N, H); }
    for (std::size_t i = 0; i + 1 < len; ++i)
        for (int k = 0; k < K; ++k) { out[base[k] + i] = v[k]; v[k] = gosper_next(v[k]); }
    for (int k = 0; k < K; ++k) out[base[k] + len - 1] = v[k];
    gosper_scalar_range(out, N, H, (u64)K * len, cnt);
    return cnt;
}

#if defined(__AVX512F__) && defined(__AVX512CD__)
// ---------------- B3 ----------------
namespace detail {
inline __m512i gosper_next_512(__m512i v) {
    const __m512i one = _mm512_set1_epi64(1);
    __m512i t   = _mm512_or_si512(v, _mm512_sub_epi64(v, one));
    __m512i t1  = _mm512_add_epi64(t, one);
    __m512i lsb = _mm512_and_si512(v, _mm512_sub_epi64(_mm512_setzero_si512(), v));
    __m512i sh  = _mm512_sub_epi64(_mm512_set1_epi64(64), _mm512_lzcnt_epi64(lsb));  // ctz(v)+1
    __m512i lo  = _mm512_srlv_epi64(_mm512_sub_epi64(_mm512_andnot_si512(t, t1), one), sh);
    return _mm512_or_si512(t1, lo);
}
inline void transpose8x8(__m512i r[8]) {
    __m512i a0 = _mm512_unpacklo_epi64(r[0], r[1]), a1 = _mm512_unpackhi_epi64(r[0], r[1]);
    __m512i a2 = _mm512_unpacklo_epi64(r[2], r[3]), a3 = _mm512_unpackhi_epi64(r[2], r[3]);
    __m512i a4 = _mm512_unpacklo_epi64(r[4], r[5]), a5 = _mm512_unpackhi_epi64(r[4], r[5]);
    __m512i a6 = _mm512_unpacklo_epi64(r[6], r[7]), a7 = _mm512_unpackhi_epi64(r[6], r[7]);
    __m512i b0 = _mm512_shuffle_i64x2(a0, a2, 0x88), b1 = _mm512_shuffle_i64x2(a1, a3, 0x88);
    __m512i b2 = _mm512_shuffle_i64x2(a0, a2, 0xDD), b3 = _mm512_shuffle_i64x2(a1, a3, 0xDD);
    __m512i b4 = _mm512_shuffle_i64x2(a4, a6, 0x88), b5 = _mm512_shuffle_i64x2(a5, a7, 0x88);
    __m512i b6 = _mm512_shuffle_i64x2(a4, a6, 0xDD), b7 = _mm512_shuffle_i64x2(a5, a7, 0xDD);
    r[0] = _mm512_shuffle_i64x2(b0, b4, 0x88); r[1] = _mm512_shuffle_i64x2(b1, b5, 0x88);
    r[2] = _mm512_shuffle_i64x2(b2, b6, 0x88); r[3] = _mm512_shuffle_i64x2(b3, b7, 0x88);
    r[4] = _mm512_shuffle_i64x2(b0, b4, 0xDD); r[5] = _mm512_shuffle_i64x2(b1, b5, 0xDD);
    r[6] = _mm512_shuffle_i64x2(b2, b6, 0xDD); r[7] = _mm512_shuffle_i64x2(b3, b7, 0xDD);
}
}  // namespace detail

// Fills out[r0..r1) with ranks r0..r1-1. 8*V chains; each vector step produces
// step s of 8 chains; 8 steps are transposed so each chain gets one contiguous
// 64-byte store.
template <int V = 4>
inline void gosper_avx512_range(u64* out, int N, int H, u64 r0, u64 r1) {
    constexpr int C = 8 * V;
    const u64 total = r1 - r0;
    const u64 len = (total / C) & ~u64(7);
    if (len < 64) { gosper_scalar_range(out, N, H, r0, r1); return; }
    alignas(64) u64 seed[C];
    for (int k = 0; k < C; ++k) seed[k] = unrank(r0 + (u64)k * len, N, H);
    __m512i v[V];
    for (int j = 0; j < V; ++j) v[j] = _mm512_load_si512(seed + 8 * j);
    u64* o = out + r0;
    for (u64 i = 0; i < len; i += 8) {
        for (int j = 0; j < V; ++j) {
            __m512i r[8];
            for (int s = 0; s < 8; ++s) { r[s] = v[j]; v[j] = detail::gosper_next_512(v[j]); }
            detail::transpose8x8(r);
            for (int l = 0; l < 8; ++l) _mm512_storeu_si512(o + (u64)(8 * j + l) * len + i, r[l]);
        }
    }
    gosper_scalar_range(out, N, H, r0 + (u64)C * len, r1);
}
inline std::size_t gosper_avx512(u64* out, int N, int H) {
    const std::size_t cnt = binom(N, H);
    gosper_avx512_range<4>(out, N, H, 0, cnt);
    return cnt;
}
#endif

// ---------------- B4 (ablation) ----------------
// B = S(N-1,H-1), precomputed by the caller. Row with MSB e starts at C(e,H)
// and has length C(e,H-1); its elements of B are the prefix of that length.
inline std::size_t concat_rows(u64* out, const u64* B, int N, int H) {
    std::size_t n = 0;
    for (int e = H - 1; e <= N - 1; ++e) {
        const u64 P = 1ULL << e;
        const std::size_t m = binom(e, H - 1);
        for (std::size_t j = 0; j < m; ++j) out[n + j] = P | B[j];
        n += m;
    }
    return n;
}

// ---------------- B5: two-level table + OR ----------------
// Word = (hi << k) | lo. hi is enumerated in ascending numeric order over
// values whose weight w lets the low part supply H - w bits (0 <= H-w <= k);
// lo runs over the ascending table S(k, H-w). Output is strictly ascending.
struct LowTables {
    // Tables S(k, w) for w in [wlo, whi] (the only weights the low part can need).
    // k is chosen as large as possible such that the tables fit `budget` words,
    // which minimizes the number of hi iterations. Construction cost is part of
    // the timed run (budget <= C(N,H)/16 keeps it small).
    int k = 0, wlo = 0, whi = 0;
    std::vector<u64> data;
    std::size_t off[66]{}, len[66]{};
    static std::size_t words_needed(int N, int H, int k) {
        const int m = N - k, lo = H - m > 0 ? H - m : 0, hi = H < k ? H : k;
        std::size_t s = 0;
        for (int w = lo; w <= hi; ++w) s += binom(k, w);
        return s;
    }
    LowTables(int N, int H, std::size_t budget = 1 << 15) {
        const std::size_t cap = std::min<std::size_t>(budget, std::max<std::size_t>(binom(N, H) / 16, 64));
        k = 1;
        for (int kk = N - 1; kk >= 1; --kk)
            if (words_needed(N, H, kk) <= cap) { k = kk; break; }
        const int m = N - k;
        wlo = H - m > 0 ? H - m : 0;
        whi = H < k ? H : k;
        data.reserve(words_needed(N, H, k) + kSlack);
        for (int w = wlo; w <= whi; ++w) {
            off[w] = data.size();
            const std::size_t L = binom(k, w);
            if (w == 0) data.push_back(0);
            else { u64 v = low_ones(w); for (std::size_t i = 0; i < L; ++i) { data.push_back(v); if (i + 1 < L) v = gosper_next(v); } }
            len[w] = L;
        }
        data.resize(data.size() + kSlack);
    }
    const u64* table(int w) const { return data.data() + off[w]; }
};

// Smallest y' >= y with popcount in [a, b], or `limit` if none below limit.
inline u64 next_weight_in_range(u64 y, int a, int b, u64 limit) {
    while (y < limit) {
        int pc = std::popcount(y);
        if (pc > b)      y += y & (0 - y);   // clear lowest run via carry: lowers popcount
        else if (pc < a) y |= y + 1;         // set lowest zero bit: smallest y' with pc+1
        else             return y;
    }
    return limit;
}

// Emits all words whose hi part lies in [hi_lo, hi_hi); returns elements written.
inline std::size_t two_level_range(u64* out, const LowTables& T, int N, int H, u64 hi_lo, u64 hi_hi) {
    const int k = T.k, m = N - k;
    const int a = H - k > 0 ? H - k : 0, b = H < m ? H : m;
    const u64 limit = hi_hi;
    std::size_t n = 0;
    for (u64 hi = next_weight_in_range(hi_lo, a, b, limit); hi < limit;
         hi = next_weight_in_range(hi + 1, a, b, limit)) {
        const int w = std::popcount(hi);
        const u64* lo = T.table(H - w);
        const std::size_t L = T.len[H - w];
        const u64 base = hi << k;
        u64* o = out + n;
#if defined(__AVX512F__)
        const __m512i vb = _mm512_set1_epi64((long long)base);
        std::size_t j = 0;
        for (; j + 8 <= L; j += 8)
            _mm512_storeu_si512(o + j, _mm512_or_si512(vb, _mm512_loadu_si512(lo + j)));
        if (j < L) {
            __mmask8 mk = (__mmask8)((1u << (L - j)) - 1);
            _mm512_mask_storeu_epi64(o + j, mk, _mm512_or_si512(vb, _mm512_maskz_loadu_epi64(mk, lo + j)));
        }
#else
        for (std::size_t j = 0; j < L; ++j) o[j] = base | lo[j];
#endif
        n += L;
        if (hi + 1 == 0) break;
    }
    return n;
}

inline std::size_t two_level(u64* out, int N, int H) {
    if (H == N) { out[0] = low_ones(H); return 1; }
    const LowTables T(N, H);
    const int m = N - T.k;
    const u64 hi_end = m >= 64 ? ~0ULL : (1ULL << m);
    return two_level_range(out, T, N, H, 0, hi_end);
}

}  // namespace cw
