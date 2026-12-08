// bench_gpu.cu — consume-mode GPU comparison for constant-weight word generation.
//
//   gosper  : baseline. Each thread unranks the start of a chunk of L ranks of S(N,H)
//             and steps with Gosper's hack (Anderson's next-bit-permutation).
//   unrank  : stateless. Every element is unranked independently.
//   column  : across rows. Each thread takes a chunk of Lb consecutive b in S(N-1,H-1),
//             steps b by Gosper, and folds 2^e | b for every row e > msb(b).
//
// Nothing is written to memory: each output word w is folded into a checksum via
// mix(w) = w ^ (w >> 31) (see gw.cuh), so the run measures generation, not stores.
// All three methods must report the same checksum.
//
// Build:  nvcc -O3 -std=c++17 -arch=native bench_gpu.cu -o bench_gpu
//         (or -arch=sm_80 for A100, sm_90 for H100, sm_70 for V100)
// Run:    ./bench_gpu                 default grid (N = 64, H = 3..8, plus a few others)
//         ./bench_gpu 64 6            one case
//         ./bench_gpu 64 6 128 32     one case with chunk sizes L (gosper) and Lb (column)
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>
#include "gw.cuh"

using gw::u64;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

constexpr int kThreads = 256;

// Binomial table in shared memory: unrank reads different entries per lane, which would
// serialize in __constant__ memory. 65*65*8 = 33,800 bytes.
__device__ __forceinline__ void load_table(u64* s, const u64* g) {
    for (int i = threadIdx.x; i < gw::kW * gw::kW; i += blockDim.x) s[i] = g[i];
    __syncthreads();
}

__device__ __forceinline__ void reduce_add(u64 acc, unsigned long long* out) {
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, (unsigned long long)acc);
}

// Persistent grid: a fixed number of blocks loops over chunks, so the table is loaded
// once per block rather than once per chunk.
__global__ void k_gosper(const u64* gtbl, int N, int H, u64 total, u64 L, unsigned long long* out) {
    __shared__ u64 tbl[gw::kW * gw::kW];
    load_table(tbl, gtbl);
    const u64 nchunks = (total + L - 1) / L;
    u64 acc = 0;
    for (u64 c = blockIdx.x * (u64)blockDim.x + threadIdx.x; c < nchunks; c += (u64)gridDim.x * blockDim.x) {
        const u64 r0 = c * L, r1 = r0 + L < total ? r0 + L : total;
        acc += gw::work_gosper(tbl, r0, r1, N, H);
    }
    reduce_add(acc, out);
}

__global__ void k_unrank(const u64* gtbl, int N, int H, u64 total, unsigned long long* out) {
    __shared__ u64 tbl[gw::kW * gw::kW];
    load_table(tbl, gtbl);
    u64 acc = 0;
    for (u64 m = blockIdx.x * (u64)blockDim.x + threadIdx.x; m < total; m += (u64)gridDim.x * blockDim.x)
        acc += gw::work_unrank(tbl, m, N, H);
    reduce_add(acc, out);
}

__global__ void k_column(const u64* gtbl, int N, int H, u64 totalb, u64 Lb, unsigned long long* out) {
    __shared__ u64 tbl[gw::kW * gw::kW];
    load_table(tbl, gtbl);
    const u64 nchunks = (totalb + Lb - 1) / Lb;
    u64 acc = 0;
    for (u64 c = blockIdx.x * (u64)blockDim.x + threadIdx.x; c < nchunks; c += (u64)gridDim.x * blockDim.x) {
        const u64 j0 = c * Lb, j1 = j0 + Lb < totalb ? j0 + Lb : totalb;
        acc += gw::work_column(tbl, j0, j1, N, H);
    }
    reduce_add(acc, out);
}

struct Result { double ms; u64 sum; };

template <class Launch>
static Result time_kernel(Launch launch, unsigned long long* d_out, int reps) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    Result r{1e300, 0};
    for (int i = 0; i <= reps; ++i) {                 // i == 0 is warm-up
        CK(cudaMemset(d_out, 0, sizeof(unsigned long long)));
        CK(cudaEventRecord(a));
        launch();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        CK(cudaGetLastError());
        float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
        unsigned long long s = 0; CK(cudaMemcpy(&s, d_out, sizeof s, cudaMemcpyDeviceToHost));
        if (i == 0) r.sum = s;
        else { r.ms = std::min(r.ms, (double)ms); if (s != r.sum) { std::fprintf(stderr, "nondeterministic sum\n"); std::exit(1); } }
    }
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return r;
}

int main(int argc, char** argv) {
    std::vector<u64> tbl(gw::kW * gw::kW, 0);
    for (int n = 0; n < gw::kW; ++n) {
        tbl[n * gw::kW] = 1;
        for (int k = 1; k <= n; ++k)
            tbl[n * gw::kW + k] = tbl[(n - 1) * gw::kW + k - 1] + (k <= n - 1 ? tbl[(n - 1) * gw::kW + k] : 0);
    }
    u64* d_tbl; unsigned long long* d_out;
    CK(cudaMalloc(&d_tbl, tbl.size() * sizeof(u64)));
    CK(cudaMemcpy(d_tbl, tbl.data(), tbl.size() * sizeof(u64), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_out, sizeof(unsigned long long)));

    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    int bpsm = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, k_column, kThreads, 0));
    const int blocks = p.multiProcessorCount * std::max(bpsm, 1);
    std::printf("GPU: %s, %d SMs, %d blocks x %d threads (persistent grid)\n",
                p.name, p.multiProcessorCount, blocks, kThreads);

    std::vector<std::pair<int, int>> grid = {{64, 3}, {64, 4}, {64, 5}, {64, 6}, {64, 7}, {64, 8},
                                             {48, 6}, {40, 8}, {32, 8}, {32, 16}, {36, 30}};
    u64 L = 256, Lb = 16;   // L = 256 keeps the baseline's unrank cost under ~8% (see README)
    if (argc >= 3) grid = {{std::atoi(argv[1]), std::atoi(argv[2])}};
    if (argc >= 5) { L = std::strtoull(argv[3], nullptr, 10); Lb = std::strtoull(argv[4], nullptr, 10); }
    std::printf("chunk sizes: gosper L = %llu, column Lb = %llu\n\n", (unsigned long long)L, (unsigned long long)Lb);

    std::printf("%-6s %14s %6s | %9s %9s %9s | %8s %8s | %s\n", "N,H", "count", "N/H",
                "gosper", "unrank", "column", "col/gos", "col/unr", "checksums");
    std::printf("%-6s %14s %6s | %9s %9s %9s | %8s %8s |\n", "", "", "", "ps/elem", "ps/elem", "ps/elem", "speedup", "speedup");
    for (const auto& nh_ : grid) {
        const int N = nh_.first, H = nh_.second;
        if (H < 2 || H > N || N > 64) { std::printf("skip N=%d H=%d (needs 2 <= H <= N <= 64)\n", N, H); continue; }
        const u64 C = gw::binom(tbl.data(), N, H), Cb = gw::binom(tbl.data(), N - 1, H - 1);
        const int reps = C > 1000000000ULL ? 3 : (C > 10000000ULL ? 7 : 15);
        Result g = time_kernel([&] { k_gosper<<<blocks, kThreads>>>(d_tbl, N, H, C, L, d_out); }, d_out, reps);
        Result u = time_kernel([&] { k_unrank<<<blocks, kThreads>>>(d_tbl, N, H, C, d_out); }, d_out, reps);
        Result c = time_kernel([&] { k_column<<<blocks, kThreads>>>(d_tbl, N, H, Cb, Lb, d_out); }, d_out, reps);
        const bool ok = (g.sum == u.sum) && (g.sum == c.sum);
        const double ps = 1e9 / (double)C;  // ms -> ps per element
        char nh[16]; std::snprintf(nh, sizeof nh, "%d,%d", N, H);
        std::printf("%-6s %14llu %6.1f | %9.2f %9.2f %9.2f | %7.2fx %7.2fx | %s\n", nh, (unsigned long long)C,
                    (double)N / H, g.ms * ps, u.ms * ps, c.ms * ps, g.ms / c.ms, u.ms / c.ms, ok ? "match" : "MISMATCH");
        if (!ok) return 1;
    }
    std::printf("\nps/elem = picoseconds per output element (lower is better), best of reps.\n");
    std::printf("Small cases (count < ~10M) are dominated by launch overhead; read them with care.\n");
    CK(cudaFree(d_tbl)); CK(cudaFree(d_out));
}
