// cc.cu: prints "major minor SM_count" for GPU 0.
#include <cstdio>
#include <cuda_runtime.h>
int main() {
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) { std::printf("no GPU\n"); return 1; }
    std::printf("%d %d %d %s\n", p.major, p.minor, p.multiProcessorCount, p.name);
    return 0;
}
