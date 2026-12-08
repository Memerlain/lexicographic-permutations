// probe.cu — tiny kernels whose loop bodies isolate one per-element step each,
// so the SASS instruction count per iteration can be read off directly.
#include "gw.cuh"
using gw::u64;
// (a) Gosper baseline step: fold one output, advance by Gosper.
__global__ void p_gosper(u64* io, int n) {
    u64 v = io[threadIdx.x], acc = 0;
    #pragma unroll 1
    for (int i = 0; i < n; ++i) { acc += gw::mix(v); v = gw::gosper_next(v); }
    io[threadIdx.x] = acc ^ v;
}
// (b) Column inner loop: one row of one b.
__global__ void p_col_inner(u64* io, int e0, int N) {
    u64 b = io[threadIdx.x], acc = 0;
    #pragma unroll 1
    for (int e = e0; e <= N - 1; ++e) acc += gw::mix((1ULL << e) | b);
    io[threadIdx.x] = acc;
}
// (c) Column per-b overhead: msb + Gosper step on b (inner loop excluded).
__global__ void p_col_outer(u64* io, int n) {
    u64 b = io[threadIdx.x], acc = 0;
    #pragma unroll 1
    for (int i = 0; i < n; ++i) { acc += (u64)(gw::msb64(b) + 1); b = gw::gosper_next(b); }
    io[threadIdx.x] = acc ^ b;
}
// (d) Unrank one element (shared-memory table), excluding the per-element loop.
__global__ void p_unrank(const u64* g, u64* io, int N, int H) {
    __shared__ u64 tbl[gw::kW * gw::kW];
    for (int i = threadIdx.x; i < gw::kW * gw::kW; i += blockDim.x) tbl[i] = g[i];  // full table (probe only)
    __syncthreads();
    io[threadIdx.x] = gw::unrank(tbl, io[threadIdx.x], N, H);
}
// (e) Two-level inner loop: one output from a shared-memory low table.
__global__ void p_two_inner(u64* io, int n) {
    __shared__ u64 lo[1024];
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) lo[i] = io[i];
    __syncthreads();
    const u64 base = io[threadIdx.x] << 11;
    u64 acc = 0;
    #pragma unroll 1
    for (int i = 0; i < n; ++i) acc += gw::mix(base | lo[i]);
    io[threadIdx.x] = acc;
}
