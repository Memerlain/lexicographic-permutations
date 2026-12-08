// common.hpp — shared utilities: binomials, ranking/unranking, Gosper step.
#pragma once
#include <bit>
#include <cstddef>
#include <cstdint>

namespace cw {

using u64 = std::uint64_t;

// Binomial table C(n,k) for 0 <= n,k <= 64 (C(64,32) < 2^63, fits in u64).
struct BinomialTable {
    u64 c[65][65]{};
    constexpr BinomialTable() {
        for (int n = 0; n <= 64; ++n) {
            c[n][0] = 1;
            for (int k = 1; k <= n; ++k) c[n][k] = c[n - 1][k - 1] + (k <= n - 1 ? c[n - 1][k] : 0);
        }
    }
};
inline constexpr BinomialTable kBin{};

constexpr u64 binom(int n, int k) { return (k < 0 || n < 0 || k > n) ? 0 : kBin.c[n][k]; }

// The m-th (0-based) N-bit word of weight H in ascending order
// (combinatorial number system / colex unranking).
inline u64 unrank(u64 m, int N, int H) {
    u64 v = 0;
    int c = N - 1;
    for (int h = H; h >= 1; --h) {
        while (binom(c, h) > m) --c;
        v |= 1ULL << c;
        m -= binom(c, h);
        --c;
    }
    return v;
}

// Number of weight-H words strictly less than v (rank of v if v has weight H).
inline u64 count_less(u64 v, int H) {
    u64 r = 0;
    int h = H;
    for (int i = 63; i >= 0 && h >= 0; --i) {
        if (v >> i & 1) { r += binom(i, h); --h; }
    }
    return r;
}

// Gosper's hack, division-free form. Next larger word with the same popcount.
inline u64 gosper_next(u64 v) {
    u64 t = v | (v - 1);
    return (t + 1) | (((~t & (t + 1)) - 1) >> (std::countr_zero(v) + 1));
}

inline u64 low_ones(int H) { return H >= 64 ? ~0ULL : ((1ULL << H) - 1); }

// Every kernel may write up to this many slots past the logical end of a buffer.
inline constexpr std::size_t kSlack = 64;

}  // namespace cw
