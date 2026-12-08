// Regions marked for llvm-mca. Each mirrors one inner loop of column.cpp / gosper_consume.
#include "../baselines.hpp"
using namespace cw;
#define BEGIN(n) asm volatile("# LLVM-MCA-BEGIN " #n)
#define END(n)   asm volatile("# LLVM-MCA-END " #n)
// R1: Gosper consume, one iteration = 4 vectors x 8 lanes = 32 outputs
u64 r1(__m512i* v, __m512i* x, u64 n) {
    for (u64 i = 0; i < n; ++i) {
        BEGIN(gosper_consume_32);
        for (int j = 0; j < 4; ++j) { x[j] = _mm512_xor_si512(x[j], v[j]); v[j] = detail::gosper_next_512(v[j]); }
        END(gosper_consume_32);
    }
    return 0;
}
// R2: column row iteration, masked (as measured) = up to 8 outputs
__m512i r2(__m512i v, __mmask8 valid, int e0, int N) {
    __m512i acc = _mm512_setzero_si512();
    for (int e = e0; e <= N - 1; ++e) {
        BEGIN(column_row_masked);
        const __m512i P = _mm512_set1_epi64((long long)(1ULL << e));
        const __mmask8 m = valid & _mm512_cmplt_epu64_mask(v, P);
        acc = _mm512_mask_xor_epi64(acc, m, acc, _mm512_or_si512(v, P));
        END(column_row_masked);
    }
    return acc;
}
// R2u: column row iteration, unmasked (proposed optimization) = 8 outputs
__m512i r2u(__m512i v, int e0, int N) {
    __m512i acc = _mm512_setzero_si512();
    for (int e = e0; e <= N - 1; ++e) {
        BEGIN(column_row_unmasked);
        const __m512i P = _mm512_set1_epi64((long long)(1ULL << e));
        acc = _mm512_xor_si512(acc, _mm512_or_si512(v, P));
        END(column_row_unmasked);
    }
    return acc;
}
// R4: tile generation = one i-iteration of gosper_avx512_range<4>: 32 chains x 8 steps = 256 b, with stores
void r4(u64* o, __m512i* v, u64 len, u64 n) {
    for (u64 i = 0; i < n; i += 8) {
        BEGIN(tile_gosper_store_256);
        for (int j = 0; j < 4; ++j) {
            __m512i r[8];
            for (int s = 0; s < 8; ++s) { r[s] = v[j]; v[j] = detail::gosper_next_512(v[j]); }
            detail::transpose8x8(r);
            for (int l = 0; l < 8; ++l) _mm512_storeu_si512(o + (u64)(8 * j + l) * len + i, r[l]);
        }
        END(tile_gosper_store_256);
    }
}
