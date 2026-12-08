// bench.cpp — correctness sweep + benchmarks for all implementations.
// Build: make            (g++ -std=c++20 -O3 -march=native -fopenmp)
// Run:   ./bench             full grid
//        ./bench N H         single case
//        OMP_NUM_THREADS=k ./bench
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "bootstrap_scalar.hpp"
#include "bootstrap_simd.hpp"
#include "baselines.hpp"
#include "parallel.hpp"

using namespace cw;

struct Impl {
    const char* name;
    bool parallel;
    std::function<std::size_t(u64* out, u64* aux, int N, int H)> run;  // aux >= C(N-1,H-1)+kSlack
};

static std::vector<Impl> make_impls(const std::vector<u64>* B) {
    std::vector<Impl> v;
    v.push_back({"boot_raw", false, [](u64* o, u64*, int N, int H) { return bootstrap_raw(o, N, H); }});
#if defined(__AVX512F__)
    v.push_back({"boot512_faith", false, [](u64* o, u64*, int N, int H) { return bootstrap_avx512_faithful(o, N, H); }});
    v.push_back({"boot512_cmpct", false, [](u64* o, u64* a, int N, int H) { return bootstrap_avx512_compact(o, a, N, H); }});
#endif
#if defined(__AVX2__)
    v.push_back({"boot2_faith", false, [](u64* o, u64*, int N, int H) { return bootstrap_avx2_faithful(o, N, H); }});
    v.push_back({"boot2_cmpct", false, [](u64* o, u64* a, int N, int H) { return bootstrap_avx2_compact(o, a, N, H); }});
#endif
    v.push_back({"gosper", false, [](u64* o, u64*, int N, int H) { return gosper_scalar(o, N, H); }});
    v.push_back({"gosper_x8", false, [](u64* o, u64*, int N, int H) { return gosper_multi<8>(o, N, H); }});
#if defined(__AVX512F__) && defined(__AVX512CD__)
    v.push_back({"gosper512", false, [](u64* o, u64*, int N, int H) { return gosper_avx512(o, N, H); }});
#endif
    v.push_back({"two_level", false, [](u64* o, u64*, int N, int H) { return two_level(o, N, H); }});
    if (B) v.push_back({"concat*", false, [B](u64* o, u64*, int N, int H) { return concat_rows(o, B->data(), N, H); }});
    v.push_back({"P:boot_levels", true, [](u64* o, u64* a, int N, int H) { return bootstrap_parallel_levels(o, a, N, H); }});
#if defined(__AVX512F__) && defined(__AVX512CD__)
    v.push_back({"P:gosper512", true, [](u64* o, u64*, int N, int H) { return gosper_parallel(o, N, H); }});
#endif
    v.push_back({"P:two_level", true, [](u64* o, u64*, int N, int H) { return two_level_parallel(o, N, H); }});
    return v;
}

static double best_ns(const std::function<void()>& f, int reps) {
    double best = 1e300;
    for (int r = 0; r < reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        f();
        auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count());
    }
    return best;
}

int main(int argc, char** argv) {
    // ---------------- correctness ----------------
    int cases = 0;
    std::vector<std::pair<int, int>> chk;
    for (int N = 1; N <= 24; ++N) for (int H = 1; H <= N; ++H) chk.push_back({N, H});
    for (auto p : std::vector<std::pair<int, int>>{{64, 1}, {64, 2}, {64, 3}, {64, 63}, {64, 64}, {40, 5}, {33, 30}, {30, 15}})
        chk.push_back(p);
    for (auto [N, H] : chk) {
        auto ref = bootstrap_reference(N, H);
        if (ref.size() != binom(N, H)) { std::printf("reference count mismatch N=%d H=%d\n", N, H); return 1; }
        std::vector<u64> B;
        if (H >= 2) B = bootstrap_reference(N - 1, H - 1);
        std::vector<u64> out(ref.size() + kSlack), aux(binom(N - 1, H - 1) + kSlack + 64);
        for (auto& im : make_impls(H >= 2 ? &B : nullptr)) {
            std::fill(out.begin(), out.end(), 0xDEADBEEFULL);
            std::size_t got = im.run(out.data(), aux.data(), N, H);
            if (got != ref.size() || std::memcmp(out.data(), ref.data(), ref.size() * 8)) {
                std::printf("MISMATCH %s N=%d H=%d\n", im.name, N, H);
                return 1;
            }
        }
        ++cases;
    }
    std::printf("correctness: %d (N,H) cases OK for every implementation\n", cases);
    std::printf("threads: %d\n\n", omp_get_max_threads());

    // ---------------- benchmark ----------------
    std::vector<std::pair<int, int>> grid = {{64, 3}, {64, 4}, {40, 5}, {36, 6}, {30, 8}, {20, 10},
                                            {24, 12}, {28, 14}, {30, 25}, {40, 35}};
    if (argc > 2) grid = {{std::atoi(argv[1]), std::atoi(argv[2])}};
    bool header = false;
    for (auto [N, H] : grid) {
        const std::size_t cnt = binom(N, H);
        std::vector<u64> out(cnt + kSlack), aux(binom(N - 1, H - 1) + kSlack + 64);
        std::vector<u64> B = bootstrap_reference(N - 1, H - 1);  // for concat* (untimed)
        auto impls = make_impls(&B);
        if (!header) {
            std::printf("%-7s %10s", "N,H", "count");
            for (auto& im : impls) std::printf(" %13s", im.name);
            std::printf("\n");
            header = true;
        }
        std::printf("%-7s %10zu", (std::to_string(N) + "," + std::to_string(H)).c_str(), cnt);
        const int reps = cnt > 20000000 ? 3 : (cnt > 1000000 ? 7 : 25);
        for (auto& im : impls) {
            im.run(out.data(), aux.data(), N, H);  // warm-up (also touches pages)
            double ns = best_ns([&] { im.run(out.data(), aux.data(), N, H); }, reps);
            std::printf(" %13.3f", ns / cnt);
        }
        std::printf("\n");
    }
    std::printf("\nns per element, best of reps (lower is better). P: = multi-threaded.\n");
    std::printf("concat* excludes building S(N-1,H-1) (ablation of the bootstrap trick).\n");
}
