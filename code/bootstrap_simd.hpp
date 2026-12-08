// bootstrap_simd.hpp — vectorized self-bootstrapping kernels (AVX-512, AVX2).
//
// Loop-termination fact used throughout: during row P, every odd element in
// c[0..n) — including ones appended in this same row — maps to b = x>>1 < P.
// A row therefore ends exactly when the read cursor i reaches the write
// cursor n. A vector load at c[i..i+W) is only legal for lanes < n, so near
// the end of each row the kernels fall back to masked loads of min(W, n-i)
// lanes. Compressed results are written with full-width stores, so every
// buffer needs kSlack spare slots.
//
// Two layouts:
//   faithful — operates on the output array only (same memory as scalar).
//   compact  — keeps the self-synthesized B stream (x>>1 for odd x) in a
//              separate array of size C(N-1,H-1) (= H/N of the output). Reads
//              per output drop from (N+1)/(H+1) to ~1; output stores become
//              contiguous; only the B append needs a compress.
#pragma once
#include <immintrin.h>
#include "bootstrap_scalar.hpp"

namespace cw {

#if defined(__AVX512F__)
// ---------------- AVX-512 faithful ----------------
inline std::size_t bootstrap_avx512_faithful(u64* c, int N, int H) {
    if (H == 1 || H == N) return bootstrap_raw(c, N, H);
    std::size_t n = 0;
    c[n++] = low_ones(H);
    const u64 P_max = 1ULL << (N - 1);
    const __m512i one = _mm512_set1_epi64(1);
    for (u64 P = 1ULL << H;; P <<= 1) {
        const __m512i vP = _mm512_set1_epi64((long long)P);
        std::size_t i = 0;
        while (i + 8 <= n) {                       // full vectors while the gap allows
            __m512i x = _mm512_loadu_si512(c + i);
            __mmask8 odd = _mm512_test_epi64_mask(x, one);
            __m512i y = _mm512_or_si512(vP, _mm512_srli_epi64(x, 1));
            _mm512_storeu_si512(c + n, _mm512_maskz_compress_epi64(odd, y));
            n += (unsigned)_mm_popcnt_u32(odd);
            i += 8;
        }
        while (i < n) {                            // gap < 8: masked lanes until cursors meet
            const unsigned k = (unsigned)(n - i);
            const __mmask8 live = (__mmask8)((1u << k) - 1);
            __m512i x = _mm512_maskz_loadu_epi64(live, c + i);
            __mmask8 odd = _mm512_mask_test_epi64_mask(live, x, one);
            __m512i y = _mm512_or_si512(vP, _mm512_srli_epi64(x, 1));
            _mm512_storeu_si512(c + n, _mm512_maskz_compress_epi64(odd, y));
            i += k;
            n += (unsigned)_mm_popcnt_u32(odd);
        }
        if (P == P_max) break;
    }
    return n;
}

// ---------------- AVX-512 compact (separate odd stream Bv) ----------------
// Bv must hold C(N-1,H-1) + kSlack elements.
inline std::size_t bootstrap_avx512_compact(u64* c, u64* Bv, int N, int H) {
    if (H == 1 || H == N) return bootstrap_raw(c, N, H);
    std::size_t n = 0, m = 0;
    c[n++] = low_ones(H);
    Bv[m++] = low_ones(H - 1);
    const u64 P_max = 1ULL << (N - 1);
    const __m512i one = _mm512_set1_epi64(1);
    for (u64 P = 1ULL << H;; P <<= 1) {
        const __m512i vP = _mm512_set1_epi64((long long)P);
        std::size_t j = 0;
        while (j + 8 <= m) {
            __m512i b = _mm512_loadu_si512(Bv + j);
            __m512i y = _mm512_or_si512(vP, b);
            _mm512_storeu_si512(c + n, y);
            n += 8;
            __mmask8 odd = _mm512_test_epi64_mask(b, one);   // P|b odd  <=>  b odd
            _mm512_storeu_si512(Bv + m, _mm512_maskz_compress_epi64(odd, _mm512_srli_epi64(y, 1)));
            m += (unsigned)_mm_popcnt_u32(odd);
            j += 8;
        }
        while (j < m) {
            const unsigned k = (unsigned)(m - j);
            const __mmask8 live = (__mmask8)((1u << k) - 1);
            __m512i b = _mm512_maskz_loadu_epi64(live, Bv + j);
            __m512i y = _mm512_or_si512(vP, b);
            _mm512_mask_storeu_epi64(c + n, live, y);
            n += k;
            __mmask8 odd = _mm512_mask_test_epi64_mask(live, b, one);
            _mm512_storeu_si512(Bv + m, _mm512_maskz_compress_epi64(odd, _mm512_srli_epi64(y, 1)));
            j += k;
            m += (unsigned)_mm_popcnt_u32(odd);
        }
        if (P == P_max) break;   // last row still self-feeds: appends above are consumed
    }
    return n;
}
#endif  // __AVX512F__

#if defined(__AVX2__)
// ---------------- AVX2 helpers: 4 x 64-bit left-pack via vpermd LUT ----------------
namespace detail {
struct PackLut {
    alignas(32) std::uint32_t idx[16][8];
    PackLut() {
        for (int m = 0; m < 16; ++m) {
            int o = 0;
            for (int l = 0; l < 4; ++l)
                if (m >> l & 1) { idx[m][2 * o] = 2 * l; idx[m][2 * o + 1] = 2 * l + 1; ++o; }
            for (; o < 4; ++o) { idx[m][2 * o] = 0; idx[m][2 * o + 1] = 1; }
        }
    }
};
inline const PackLut kPack{};
inline __m256i pack4(__m256i v, unsigned mask) {
    return _mm256_permutevar8x32_epi32(v, _mm256_load_si256((const __m256i*)kPack.idx[mask]));
}
inline unsigned odd_mask4(__m256i x) {
    return (unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_slli_epi64(x, 63)));
}
inline __m256i lanemask4(unsigned k) {
    return _mm256_cmpgt_epi64(_mm256_set1_epi64x(k), _mm256_setr_epi64x(0, 1, 2, 3));
}
}  // namespace detail

// ---------------- AVX2 faithful ----------------
inline std::size_t bootstrap_avx2_faithful(u64* c, int N, int H) {
    using namespace detail;
    if (H == 1 || H == N) return bootstrap_raw(c, N, H);
    std::size_t n = 0;
    c[n++] = low_ones(H);
    const u64 P_max = 1ULL << (N - 1);
    for (u64 P = 1ULL << H;; P <<= 1) {
        const __m256i vP = _mm256_set1_epi64x((long long)P);
        std::size_t i = 0;
        while (i + 4 <= n) {
            __m256i x = _mm256_loadu_si256((const __m256i*)(c + i));
            unsigned odd = odd_mask4(x);
            __m256i y = _mm256_or_si256(vP, _mm256_srli_epi64(x, 1));
            _mm256_storeu_si256((__m256i*)(c + n), pack4(y, odd));
            n += (unsigned)_mm_popcnt_u32(odd);
            i += 4;
        }
        while (i < n) {
            const unsigned k = (unsigned)(n - i);
            __m256i x = _mm256_maskload_epi64((const long long*)(c + i), lanemask4(k));
            unsigned odd = odd_mask4(x) & ((1u << k) - 1);
            __m256i y = _mm256_or_si256(vP, _mm256_srli_epi64(x, 1));
            _mm256_storeu_si256((__m256i*)(c + n), pack4(y, odd));
            i += k;
            n += (unsigned)_mm_popcnt_u32(odd);
        }
        if (P == P_max) break;
    }
    return n;
}

// ---------------- AVX2 compact ----------------
inline std::size_t bootstrap_avx2_compact(u64* c, u64* Bv, int N, int H) {
    using namespace detail;
    if (H == 1 || H == N) return bootstrap_raw(c, N, H);
    std::size_t n = 0, m = 0;
    c[n++] = low_ones(H);
    Bv[m++] = low_ones(H - 1);
    const u64 P_max = 1ULL << (N - 1);
    for (u64 P = 1ULL << H;; P <<= 1) {
        const __m256i vP = _mm256_set1_epi64x((long long)P);
        std::size_t j = 0;
        while (j + 4 <= m) {
            __m256i b = _mm256_loadu_si256((const __m256i*)(Bv + j));
            __m256i y = _mm256_or_si256(vP, b);
            _mm256_storeu_si256((__m256i*)(c + n), y);
            n += 4;
            unsigned odd = odd_mask4(b);
            _mm256_storeu_si256((__m256i*)(Bv + m), pack4(_mm256_srli_epi64(y, 1), odd));
            m += (unsigned)_mm_popcnt_u32(odd);
            j += 4;
        }
        while (j < m) {
            const unsigned k = (unsigned)(m - j);
            __m256i lm = lanemask4(k);
            __m256i b = _mm256_maskload_epi64((const long long*)(Bv + j), lm);
            __m256i y = _mm256_or_si256(vP, b);
            _mm256_maskstore_epi64((long long*)(c + n), lm, y);
            n += k;
            unsigned odd = odd_mask4(b) & ((1u << k) - 1);
            _mm256_storeu_si256((__m256i*)(Bv + m), pack4(_mm256_srli_epi64(y, 1), odd));
            j += k;
            m += (unsigned)_mm_popcnt_u32(odd);
        }
        if (P == P_max) break;
    }
    return n;
}
#endif  // __AVX2__

}  // namespace cw
