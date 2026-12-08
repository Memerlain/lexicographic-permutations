// bootstrap_scalar.hpp — the self-bootstrapping corecursive algorithm (scalar).
//
// Row r of S(N,H) is P_r + B_j for every B_j in S(N-1,H-1) with B_j < P_r,
// where P_r = 2^(H-1+r). The B_j stream is synthesized from the output itself:
// the odd elements of S(N,H), shifted right by one, are exactly S(N-1,H-1)
// in order (LSB form of Pascal's rule; cf. OEIS A084468 for H = 3).
//
// Proven properties (see README):
//   * the `b >= P` break is unreachable: every odd element present during
//     row P maps to b < P, so a row ends exactly when the read cursor meets
//     the write cursor;
//   * a row reads elements it appended itself (self-feeding within a row);
//   * total reads / outputs = (N+1)/(H+1);
//   * row with MSB e starts at index C(e,H) and has length C(e,H-1).
#pragma once
#include <vector>
#include "common.hpp"

namespace cw {

// Reference implementation, exactly as originally written (std::vector).
inline std::vector<u64> bootstrap_reference(int N, int H) {
    std::vector<u64> c;
    if (H <= 0 || H > N || N > 64) return c;
    c.reserve(binom(N, H));
    if (H == 1) { for (int j = 0; j < N; ++j) c.push_back(1ULL << j); return c; }
    c.push_back(low_ones(H));
    if (H == N) return c;
    const u64 P_max = 1ULL << (N - 1);
    u64 P = 1ULL << H;
    while (true) {
        std::size_t read_idx = 0;
        while (read_idx < c.size()) {
            u64 val = c[read_idx];
            if ((val & 1ULL) == 0) { ++read_idx; continue; }  // skip even elements
            u64 b_val = val >> 1;                              // reverse step
            if (b_val >= P) break;                             // provably never taken
            c.push_back(P + b_val);                            // forward step
            ++read_idx;
        }
        if (P == P_max) break;
        P <<= 1;
    }
    return c;
}

// Same algorithm on a caller-provided buffer (size >= C(N,H) + kSlack).
// The dead branch is removed; the loop ends when the cursors meet.
inline std::size_t bootstrap_raw(u64* c, int N, int H) {
    if (H == 1) { for (int j = 0; j < N; ++j) c[j] = 1ULL << j; return N; }
    std::size_t n = 0;
    c[n++] = low_ones(H);
    if (H == N) return n;
    const u64 P_max = 1ULL << (N - 1);
    for (u64 P = 1ULL << H;; P <<= 1) {
        for (std::size_t i = 0; i < n; ++i) {  // n grows inside the loop
            u64 x = c[i];
            if (x & 1) c[n++] = P | (x >> 1);
        }
        if (P == P_max) break;
    }
    return n;
}

}  // namespace cw
