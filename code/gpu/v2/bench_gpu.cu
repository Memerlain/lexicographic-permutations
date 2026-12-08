// bench_gpu.cu (v2) — consume-mode GPU comparison for constant-weight word generation.
//
//   gosper   : baseline. Each thread unranks the start of a chunk of L ranks of S(N,H)
//              and steps with Gosper's hack.
//   column   : across rows. Each thread takes Lb consecutive b in S(N-1,H-1), steps b by
//              Gosper, and folds 2^e | b for every row e > msb(b).
//   twolevel : baseline B5. Word = (hi << k) | lo; each thread steps Lh values of hi by
//              Gosper and runs through a shared-memory table of every lo of weight H - w.
//
// Changes from v1:
//   - the binomial table is stored k-major and only rows k <= H are copied to shared memory
//     (about 5 KB at H = 8 instead of 34 KB), so occupancy is no longer limited to 1 block/SM;
//   - about 1 s of warm-up work before any timing (v1's first long kernel ran at a low clock);
//   - 3 interleaved rounds per case; reported time = median over rounds of the per-round best;
//   - defaults L = 1024, Lb = 64 (best in the v1 sweep), Lh = 16;
//   - the stateless unrank method is dropped (it lost by 25-60x in v1).
//
// Each output word w is folded into a checksum via mix(w) = w ^ (w >> 31) (see gw.cuh).
// Nothing is written to memory. All methods must report the same checksum.
//
// Build:  nvcc -O3 -std=c++17 -arch=sm_75 bench_gpu.cu -o bench_gpu   (use your GPU's sm_XY)
// Run:    ./bench_gpu                 default grid
//         ./bench_gpu 64 6            one case
//         ./bench_gpu 64 6 L Lb Lh    one case with chunk sizes
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>
#include "gw.cuh"

using gw::u64;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

constexpr int kThreads = 256;
constexpr int kLoBudget = 1024;   // two-level: low tables limited to 1024 words (8 KB)

// Copy rows k = 0..H of the k-major binomial table into shared memory.
__device__ __forceinline__ void load_rows(u64* s, const u64* g, int H) {
    for (int i = threadIdx.x; i < (H + 1) * gw::kW; i += blockDim.x) s[i] = g[i];
}

__device__ __forceinline__ void reduce_add(u64 acc, unsigned long long* out) {
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, (unsigned long long)acc);
}

__global__ void k_gosper(const u64* gtbl, int N, int H, u64 total, u64 L, unsigned long long* out) {
    extern __shared__ u64 sm[];
    load_rows(sm, gtbl, H); __syncthreads();
    const u64 nchunks = (total + L - 1) / L;
    u64 acc = 0;
    for (u64 c = blockIdx.x * (u64)blockDim.x + threadIdx.x; c < nchunks; c += (u64)gridDim.x * blockDim.x) {
        const u64 r0 = c * L, r1 = r0 + L < total ? r0 + L : total;
        acc += gw::work_gosper(sm, r0, r1, N, H);
    }
    reduce_add(acc, out);
}

__global__ void k_column(const u64* gtbl, int N, int H, u64 totalb, u64 Lb, unsigned long long* out) {
    extern __shared__ u64 sm[];
    load_rows(sm, gtbl, H); __syncthreads();
    const u64 nchunks = (totalb + Lb - 1) / Lb;
    u64 acc = 0;
    for (u64 c = blockIdx.x * (u64)blockDim.x + threadIdx.x; c < nchunks; c += (u64)gridDim.x * blockDim.x) {
        const u64 j0 = c * Lb, j1 = j0 + Lb < totalb ? j0 + Lb : totalb;
        acc += gw::work_column(sm, j0, j1, N, H);
    }
    reduce_add(acc, out);
}

__global__ void k_twolevel(const u64* gtbl, const u64* glo, gw::TwoLevelPlan P, int H, u64 Lh,
                           unsigned long long* out) {
    extern __shared__ u64 sm[];
    u64* tbl = sm;
    u64* lo = sm + (H + 1) * gw::kW;
    load_rows(tbl, gtbl, H);
    for (int i = threadIdx.x; i < P.lowords; i += blockDim.x) lo[i] = glo[i];
    __syncthreads();
    const u64 nchunks = P.chunk0[P.nseg];
    u64 acc = 0;
    int s = 0;
    for (u64 c = blockIdx.x * (u64)blockDim.x + threadIdx.x; c < nchunks; c += (u64)gridDim.x * blockDim.x) {
        while (c >= P.chunk0[s + 1]) ++s;            // chunks only increase per thread
        const u64 j0 = (c - P.chunk0[s]) * Lh;
        const u64 j1 = j0 + Lh < P.hicount[s] ? j0 + Lh : P.hicount[s];
        acc += gw::work_twolevel(tbl, lo + P.looff[s], P.lolen[s], P.k, P.m, P.w[s], j0, j1);
    }
    reduce_add(acc, out);
}

struct Timed { double best_ms; u64 sum; };

template <class Launch>
static Timed time_once(Launch launch, unsigned long long* d_out, int reps) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    Timed r{1e300, 0};
    for (int i = 0; i <= reps; ++i) {                 // i == 0 is a warm-up launch
        CK(cudaMemset(d_out, 0, sizeof(unsigned long long)));
        CK(cudaEventRecord(a));
        launch();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        CK(cudaGetLastError());
        float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
        unsigned long long s = 0; CK(cudaMemcpy(&s, d_out, sizeof s, cudaMemcpyDeviceToHost));
        if (i == 0) r.sum = s;
        else { r.best_ms = std::min(r.best_ms, (double)ms); if (s != r.sum) { std::fprintf(stderr, "nondeterministic sum\n"); std::exit(1); } }
    }
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return r;
}

static double median3(double a, double b, double c) { return std::max(std::min(a, b), std::min(std::max(a, b), c)); }

int main(int argc, char** argv) {
    // k-major binomial table: tbl[k * kW + n] = C(n, k)
    std::vector<u64> tbl(gw::kW * gw::kW, 0);
    for (int n = 0; n < gw::kW; ++n) tbl[n] = 1;
    for (int k = 1; k < gw::kW; ++k)
        for (int n = k; n < gw::kW; ++n) tbl[k * gw::kW + n] = tbl[(k - 1) * gw::kW + n - 1] + (n - 1 >= k ? tbl[k * gw::kW + n - 1] : 0);
    u64 *d_tbl, *d_lo; unsigned long long* d_out;
    CK(cudaMalloc(&d_tbl, tbl.size() * sizeof(u64)));
    CK(cudaMemcpy(d_tbl, tbl.data(), tbl.size() * sizeof(u64), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_lo, kLoBudget * sizeof(u64)));
    CK(cudaMalloc(&d_out, sizeof(unsigned long long)));

    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    const int SM = p.multiProcessorCount;
    std::printf("GPU: %s, %d SMs\n", p.name, SM);

    std::vector<std::pair<int, int>> grid = {{64, 3}, {64, 4}, {64, 5}, {64, 6}, {64, 7}, {64, 8},
                                             {48, 6}, {40, 8}, {32, 8}, {32, 16}, {36, 30}};
    u64 L = 1024, Lb = 64, Lh = 16;
    if (argc >= 3) grid = {{std::atoi(argv[1]), std::atoi(argv[2])}};
    if (argc >= 6) { L = std::strtoull(argv[3], nullptr, 10); Lb = std::strtoull(argv[4], nullptr, 10); Lh = std::strtoull(argv[5], nullptr, 10); }
    std::printf("chunk sizes: gosper L = %llu, column Lb = %llu, two-level Lh = %llu; low-table budget %d words\n",
                (unsigned long long)L, (unsigned long long)Lb, (unsigned long long)Lh, kLoBudget);

    // Warm-up: about 1 s of real work so the GPU reaches its working clock before timing.
    {
        const int N = 64, H = 7;
        const size_t smem = (H + 1) * gw::kW * sizeof(u64);
        int bps = 1; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, k_gosper, kThreads, smem));
        auto t0 = std::chrono::steady_clock::now(); int n = 0;
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 1.0) {
            k_gosper<<<SM * std::max(bps, 1), kThreads, smem>>>(d_tbl, N, H, gw::binom(tbl.data(), N, H), L, d_out);
            CK(cudaDeviceSynchronize()); ++n;
        }
        std::printf("warm-up: %d launches in ~1 s\n\n", n);
    }

    std::printf("%-6s %14s %6s | %9s %9s %9s | %8s %8s %8s | %-8s | %s\n", "N,H", "count", "N/H",
                "gosper", "column", "twolevel", "col/gos", "two/gos", "col/two", "blk/SM", "checksums");
    std::printf("%-6s %14s %6s | %9s %9s %9s | %8s %8s %8s | %-8s |\n", "", "", "", "ps/elem", "ps/elem", "ps/elem",
                "speedup", "speedup", "speedup", "g/c/t");
    for (const auto& nh_ : grid) {
        const int N = nh_.first, H = nh_.second;
        if (H < 2 || H > N || N > 64) { std::printf("skip N=%d H=%d (needs 2 <= H <= N <= 64)\n", N, H); continue; }
        const u64 C = gw::binom(tbl.data(), N, H), Cb = gw::binom(tbl.data(), N - 1, H - 1);
        const int reps = C > 1000000000ULL ? 3 : (C > 10000000ULL ? 5 : 9);

        gw::TwoLevelPlan P = gw::plan_twolevel(tbl.data(), N, H, kLoBudget, Lh);
        std::vector<u64> lo(std::max(P.lowords, 1));
        gw::build_lotables(P, H, lo.data());
        CK(cudaMemcpy(d_lo, lo.data(), P.lowords * sizeof(u64), cudaMemcpyHostToDevice));

        const size_t smem_t = (H + 1) * gw::kW * sizeof(u64);
        const size_t smem_two = smem_t + P.lowords * sizeof(u64);
        int bg = 1, bc = 1, bt = 1;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bg, k_gosper, kThreads, smem_t));
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bc, k_column, kThreads, smem_t));
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bt, k_twolevel, kThreads, smem_two));
        bg = std::max(bg, 1); bc = std::max(bc, 1); bt = std::max(bt, 1);

        double tg[3], tc[3], tt[3]; u64 sg = 0, sc = 0, st = 0;
        for (int round = 0; round < 3; ++round) {      // interleave the kernels to cancel clock drift
            Timed g = time_once([&] { k_gosper<<<SM * bg, kThreads, smem_t>>>(d_tbl, N, H, C, L, d_out); }, d_out, reps);
            Timed c = time_once([&] { k_column<<<SM * bc, kThreads, smem_t>>>(d_tbl, N, H, Cb, Lb, d_out); }, d_out, reps);
            Timed t = time_once([&] { k_twolevel<<<SM * bt, kThreads, smem_two>>>(d_tbl, d_lo, P, H, Lh, d_out); }, d_out, reps);
            tg[round] = g.best_ms; tc[round] = c.best_ms; tt[round] = t.best_ms;
            sg = g.sum; sc = c.sum; st = t.sum;
        }
        const double g = median3(tg[0], tg[1], tg[2]), c = median3(tc[0], tc[1], tc[2]), t = median3(tt[0], tt[1], tt[2]);
        const bool ok = (sg == sc) && (sg == st);
        const double ps = 1e9 / (double)C;
        char nh[16]; std::snprintf(nh, sizeof nh, "%d,%d", N, H);
        char occ[24]; std::snprintf(occ, sizeof occ, "%d/%d/%d", bg, bc, bt);
        std::printf("%-6s %14llu %6.1f | %9.2f %9.2f %9.2f | %7.2fx %7.2fx %7.2fx | %-8s | %s\n", nh, (unsigned long long)C,
                    (double)N / H, g * ps, c * ps, t * ps, g / c, g / t, t / c, occ, ok ? "match" : "MISMATCH");
        if (!ok) return 1;
    }
    std::printf("\nps/elem = picoseconds per output element (lower is better): median over 3 rounds of the best of reps.\n");
    std::printf("blk/SM = resident blocks per SM (occupancy) for gosper/column/twolevel.\n");
    std::printf("Small cases (count < ~10M) are dominated by launch overhead; read them with care.\n");
    CK(cudaFree(d_tbl)); CK(cudaFree(d_lo)); CK(cudaFree(d_out));
}
