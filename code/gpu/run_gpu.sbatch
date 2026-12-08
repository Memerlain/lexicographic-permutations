#!/bin/bash
# Slurm template for the GPU consume-mode benchmark.
# Fill in the partition/account for your cluster (see your cluster's GPU documentation).
#SBATCH --job-name=cw-gpu-bench
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=bench_gpu_%j.out
##SBATCH --partition=<gpu partition>
##SBATCH --account=<your account>

set -euo pipefail
module load cuda 2>/dev/null || true    # module name differs by cluster; check `module avail cuda`

nvidia-smi
g++ -O2 -std=c++20 selftest.cpp -o selftest && ./selftest
nvcc -O3 -std=c++17 -arch=native -Xptxas -v bench_gpu.cu -o bench_gpu
./bench_gpu
for L in 64 1024; do for Lb in 4 64; do ./bench_gpu 64 6 $L $Lb; done; done
