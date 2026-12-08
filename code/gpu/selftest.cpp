// selftest.cpp — checks the per-thread logic in gw.cuh on the CPU, against brute force.
// Build: g++ -O2 -std=c++17 selftest.cpp -o selftest && ./selftest
// It splits each problem into chunks exactly the way the GPU kernels do, so chunk-boundary
// bugs show up here too.
#include <bit>
#include <cstdio>
#include <vector>
#include "gw.cuh"
using namespace gw;

int main() {
    std::vector<u64> tbl(kW * kW, 0);
    for (int n = 0; n < kW; ++n) {
        tbl[n * kW] = 1;
        for (int k = 1; k <= n; ++k) tbl[n * kW + k] = tbl[(n - 1) * kW + k - 1] + (k <= n - 1 ? tbl[(n - 1) * kW + k] : 0);
    }
    const u64* T = tbl.data();
    int cases = 0, bad = 0;
    for (int N = 2; N <= 22; ++N)
        for (int H = 2; H <= N; ++H) {
            u64 ref = 0;
            for (u64 x = 0; x < (1ULL << N); ++x) if (std::popcount(x) == H) ref += mix(x);
            const u64 C = binom(T, N, H), Cb = binom(T, N - 1, H - 1);
            for (u64 L : {1ULL, 7ULL, 64ULL}) {            // chunk sizes, as on the GPU
                u64 g = 0, c = 0, u = 0;
                for (u64 r = 0; r < C; r += L) g += work_gosper(T, r, r + L < C ? r + L : C, N, H);
                for (u64 j = 0; j < Cb; j += L) c += work_column(T, j, j + L < Cb ? j + L : Cb, N, H);
                for (u64 m = 0; m < C; ++m) u += work_unrank(T, m, N, H);
                ++cases;
                if (g != ref || c != ref || u != ref) { ++bad; std::printf("MISMATCH N=%d H=%d L=%llu\n", N, H, (unsigned long long)L); }
            }
        }
    // A few large-N cases (no brute force: compare the three methods with each other).
    for (auto [N, H] : std::vector<std::pair<int, int>>{{64, 2}, {64, 3}, {63, 3}, {40, 4}}) {
        const u64 C = binom(T, N, H), Cb = binom(T, N - 1, H - 1);
        u64 g = 0, c = 0, u = 0;
        for (u64 r = 0; r < C; r += 64) g += work_gosper(T, r, r + 64 < C ? r + 64 : C, N, H);
        for (u64 j = 0; j < Cb; j += 16) c += work_column(T, j, j + 16 < Cb ? j + 16 : Cb, N, H);
        for (u64 m = 0; m < C; ++m) u += work_unrank(T, m, N, H);
        ++cases;
        if (g != c || g != u) { ++bad; std::printf("MISMATCH N=%d H=%d\n", N, H); }
    }
    std::printf("selftest: %d cases, %d failures\n", cases, bad);
    return bad != 0;
}
