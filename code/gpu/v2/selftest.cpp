// selftest.cpp (v2): checks the per-thread logic in gw.cuh on the CPU against brute force.
// Build: g++ -O2 -std=c++20 selftest.cpp -o selftest && ./selftest
// Uses a table truncated to rows k <= H (as the kernels keep in shared memory) and the
// same chunking as the GPU kernels, so both the small-table change and chunk-boundary
// bugs would show up here.
#include <bit>
#include <cstdio>
#include <vector>
#include "gw.cuh"
using namespace gw;

static std::vector<u64> full_table() {
    std::vector<u64> t(kW * kW, 0);
    for (int n = 0; n < kW; ++n) t[0 * kW + n] = 1;
    for (int k = 1; k < kW; ++k)
        for (int n = k; n < kW; ++n) t[k * kW + n] = t[(k - 1) * kW + n - 1] + (n - 1 >= k ? t[k * kW + n - 1] : 0);
    return t;
}

int main() {
    const std::vector<u64> full = full_table();
    int cases = 0, bad = 0;
    auto check = [&](int N, int H, bool brute) {
        // Truncated copy: only rows k <= H are valid; everything else is poisoned.
        std::vector<u64> T((H + 1) * kW + kW * kW, ~0ULL);
        for (int k = 0; k <= H; ++k) for (int n = 0; n < kW; ++n) T[k * kW + n] = full[k * kW + n];
        const u64* t = T.data();
        const u64 C = binom(full.data(), N, H), Cb = binom(full.data(), N - 1, H - 1);
        u64 ref = 0;
        if (brute) { for (u64 x = 0; x < (1ULL << N); ++x) if (std::popcount(x) == H) ref += mix(x); }
        for (u64 L : {1ULL, 7ULL, 64ULL}) {
            u64 g = 0, c = 0, two = 0;
            for (u64 r = 0; r < C; r += L) g += work_gosper(t, r, r + L < C ? r + L : C, N, H);
            for (u64 j = 0; j < Cb; j += L) c += work_column(t, j, j + L < Cb ? j + L : Cb, N, H);
            for (int budget : {16, 1024}) {
                TwoLevelPlan P = plan_twolevel(full.data(), N, H, budget, L);
                std::vector<u64> lo(P.lowords + 1);
                build_lotables(P, H, lo.data());
                u64 tw = 0;
                for (int s = 0; s < P.nseg; ++s)
                    for (u64 j = 0; j < P.hicount[s]; j += L)
                        tw += work_twolevel(t, lo.data() + P.looff[s], P.lolen[s], P.k, P.m, P.w[s], j,
                                            j + L < P.hicount[s] ? j + L : P.hicount[s]);
                if (budget == 1024) two = tw; else if (tw != g) { ++bad; std::printf("TWOLEVEL budget16 MISMATCH N=%d H=%d\n", N, H); }
            }
            ++cases;
            const u64 want = brute ? ref : g;
            if (g != want || c != want || two != want) { ++bad; std::printf("MISMATCH N=%d H=%d L=%llu\n", N, H, (unsigned long long)L); }
        }
    };
    for (int N = 2; N <= 20; ++N) for (int H = 2; H <= N; ++H) check(N, H, true);
    for (auto [N, H] : std::vector<std::pair<int, int>>{{64, 2}, {64, 3}, {63, 3}, {40, 4}, {32, 5}}) check(N, H, false);
    std::printf("selftest v2: %d cases, %d failures\n", cases, bad);
    return bad != 0;
}
