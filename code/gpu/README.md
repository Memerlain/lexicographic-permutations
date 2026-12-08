# GPU consume-mode benchmark

Tests whether the across-rows ("column") kernel beats per-thread Gosper on a GPU when
the output is consumed on the device rather than written to memory.

| Method | What each thread does |
|---|---|
| `gosper` (baseline) | unranks the start of a chunk of L ranks of S(N,H), then steps with Gosper's hack |
| `unrank` | unranks every element independently (stateless) |
| `column` | takes a chunk of Lb consecutive b in S(N−1,H−1), steps b by Gosper, and folds 2^e \| b into every row e > msb(b) |

Each output word w is folded into a checksum as `w ^ (w >> 31)`. Nothing is stored, so
the run measures generation cost, not memory bandwidth. The fold is nonlinear on
purpose: with a plain XOR, the column loop over rows has a closed form, and the
comparison would be meaningless. All three methods must print the same checksum.

## Quickest way to run: Colab or Kaggle

Open `gpu_benchmark.ipynb` in Google Colab (free tier, usually a T4) or Kaggle
Notebooks (free weekly GPU quota, T4 or P100), select a GPU runtime, and run all
cells. The notebook writes every source file itself, so nothing else needs uploading.
It prints the model's prediction for that exact GPU **before** running the benchmark,
then compares the two.

### Predictions on record for the T4 (made 2026-11-15, before any GPU run)

T4 (sm_75) SASS counts are identical to sm_80 and sm_90: 37 / 13 / 39 instructions,
with 1 / 0 / 2 FLO. Speedup = Gosper time / across-rows time:

| N,H | model | CPU-calibrated (×1/1.45) |
|---|---|---|
| 64,4 | 2.23× | 1.54× |
| 64,5 | 2.09× | 1.44× |
| 64,6 | 1.94× | 1.34× |
| 64,7 | 1.81× | 1.24× |
| 64,8 | 1.69× | 1.16× |
| 48,6 | 1.78× | 1.23× |
| 40,8 | 1.43× | 0.98× |
| 32,16 | 0.76× | 0.53× |

Absolute, assuming 40 SMs at 1.59 GHz: Gosper ≈ 10.7 ps/elem; across rows ≈ 4.8–6.4
ps/elem at N = 64 (model) or ≈ 7–9 ps/elem (CPU-calibrated). The test passes if large
cases land in the [calibrated, model] range.

## Files

| File | Contents |
|---|---|
| `gw.cuh` | per-thread work functions, shared by the GPU and CPU builds |
| `bench_gpu.cu` | kernels, timing and the benchmark grid |
| `selftest.cpp` | CPU check of the same functions against brute force (no GPU needed) |
| `run_gpu.sbatch` | Slurm job script template |
| `probe.cu` | minimal kernels used to read per-iteration SASS instruction counts |
| `predict.py` | reads `probe.cu`'s SASS and predicts the benchmark (writes `predictions.json`) |
| `compare.py` | compares `bench_gpu` output with `predictions.json` |
| `cc.cu` | prints the GPU's compute capability and SM count (used by the notebook) |
| `gpu_benchmark.ipynb` | self-contained Colab/Kaggle notebook: build, predict, measure, compare |

## What has been verified (without a GPU)

- `selftest`: 697 cases pass, covering every 2 ≤ H ≤ N ≤ 22 with chunk sizes 1, 7 and
  64, plus N = 64 cases where the three methods are compared with each other.
- `bench_gpu.cu` compiles for sm_70, sm_80 and sm_90 (clang CUDA front end). ptxas
  reports no register spills (30–40 registers per thread).
- **Not yet run on a GPU.** No timings exist yet.

## Build and run

```
g++ -O2 -std=c++20 selftest.cpp -o selftest && ./selftest     # CPU check first

nvcc -O3 -std=c++17 -arch=native bench_gpu.cu -o bench_gpu      # or -arch=sm_80 (A100), sm_90 (H100), sm_70 (V100)
./bench_gpu                 # default grid: N = 64, H = 3..8, plus a few others
./bench_gpu 64 6            # one case
./bench_gpu 64 6 128 32     # one case, chunk sizes L (gosper) and Lb (column)
```

On a Slurm cluster, edit the partition/account lines in `run_gpu.sbatch` and run
`sbatch run_gpu.sbatch`.

## Reading the output

- `ps/elem`: picoseconds per output element, best of several runs.
- `col/gos` above 1 means the column kernel beats the Gosper baseline.
- Prediction (from the CPU results and GPU 64-bit integer costs): `column` should win
  only at small H/N, where each b is shared by about N/H rows, and lose at H/N ≳ 0.25.
- Counts below roughly 10M are dominated by kernel-launch overhead. Don't draw
  conclusions from them.

## Predicted results (instruction-count model, before any GPU run)

Instruction counts per loop iteration, read from the SASS that ptxas generates for
sm_80 and sm_90 (identical on both; see `probe.cu`):

| Step | SASS instructions | of which FLO |
|---|---|---|
| Gosper: fold one output + successor | 37 | 1 |
| Column inner loop: fold one output for one row | 13 | 0 |
| Column per b: msb + successor | 39 | 2 |
| Unrank (worst lane of a warp) | ≈ 13·(N−H) + 30·H | 0 |

Assumptions: the kernels are limited by the integer pipe (64 lanes/clock/SM on A100 and
H100); FLO costs 4× an IADD3/LOP3/SHF; warp divergence in the column inner loop is
computed exactly for this benchmark's thread layout (efficiency ≈ 1.00 except (64,3),
which is too small to fill a GPU anyway).

Per output: Gosper ≈ 40 + U(N,H)/L; column ≈ 13 + (45 + U(N−1,H−1)/Lb)·H/N.

| N,H | N/H | Gosper (L=256) | column (Lb=16) | predicted speedup | A100 ps/elem, Gosper / column |
|---|---|---|---|---|---|
| 64,4 | 16 | 43.5 | 19.5 | 2.2× | 4.5 / 2.0 |
| 64,6 | 10.7 | 43.6 | 22.5 | 1.9× | 4.5 / 2.3 |
| 64,8 | 8 | 43.8 | 26.0 | 1.7× | 4.5 / 2.7 |
| 40,8 | 5 | 42.6 | 29.8 | 1.4× | 4.4 / 3.1 |
| 32,16 | 2 | 42.7 | 56.1 | 0.76× | 4.4 / 5.8 |
| 36,30 | 1.2 | 43.8 | 99.9 | 0.44× | 4.5 / 10.3 |

Break-even is around H/N ≈ 0.4. The ps/elem figures are peak-throughput bounds; expect
measured times 1.3–2× higher. If measurements disagree with the *ratio*, the model's
assumptions are what to check first.

**The win depends on a cheap consumer.** Both methods spend about 6 instructions on
the fold. With a consumer costing K instructions per element, the speedup becomes
about (40 + K) / (13 + K + …). For a real hash (hundreds of instructions) the
difference disappears. The across-rows kernel only matters when per-element work is
light: filtering, counting, testing a predicate.

## Worth trying after the first run

- Chunk sizes: `L` in {64, 256, 1024} and `Lb` in {4, 16, 64}. Small `Lb` spreads the
  uneven per-b work (low b values feed more rows) more evenly across a warp.
- `nvcc -Xptxas -v` to confirm there are no spills on your toolchain.
- Nsight Compute on the (64,6) case, to see whether each kernel is limited by integer
  throughput, as the prediction assumes.

## First GPU run: Tesla T4 (Colab), 2026-11-15

Prediction printed before measuring; all 11 checksums matched. Large cases only
(count ≥ 10M; smaller ones are dominated by launch overhead):

| N,H | measured speedup | predicted range [calibrated, model] | note |
|---|---|---|---|
| 64,6 | 1.47× (sweep, L=256, Lb=16) | 1.34–1.94× | main-grid 2.22× discarded: Gosper 15.35 ps in the grid vs 10.30 ps in the single-case sweep (warm-up artifact, see below) |
| 64,7 | 1.34× | 1.24–1.81× | within |
| 64,8 | 1.30× | 1.16–1.69× | within |
| 48,6 | 1.21× | 1.23–1.78× | within (10% slack) |
| 40,8 | 0.96× | 0.98–1.43× | within (10% slack) |
| 32,8 | 0.89× | 0.90–1.30× | within (10% slack) |
| 32,16 | 0.43× | 0.53–0.76× | worse than predicted |

- Best chunk size for each method at (64,6): Gosper L=1024 → 9.59 ps/elem;
  across rows Lb=64 → 5.62 ps/elem; **1.71×**. Model for those settings: 1.51–2.19×.
- Absolute: Gosper predicted 10.7 ps/elem, measured 10.3 (sweep). Across rows
  predicted 5.5 (model) to 8.0 (calibrated), measured 7.0.
- Break-even ≈ H/N 0.2, matching the calibrated model (raw model said ~0.4).
- Model miss: unranking costs ~1.5× more than estimated (standalone unrank kernel
  ~350 ps/elem measured vs ~230 modeled at (64,6); Gosper's L sensitivity also larger
  than predicted). Likely shared-memory bank conflicts. Explains (32,16), where the
  column kernel's per-chunk unranking is a large share of its work.
- **Replicated on Kaggle (also a T4)**: every large case within 1–3% of Colab
  (64,7: 1.35×; 64,8: 1.27×; 48,6: 1.23×; 40,8: 0.98×; 32,8: 0.90×; 32,16: 0.44×;
  best-vs-best at (64,6): 9.56 / 5.64 ps = 1.70×).
- **The (64,6) anomaly is systematic, not random.** In both runs Gosper was slow at
  (64,6) only inside the main grid (15.35 ps on Colab, 19.78 ps on Kaggle) and fast in
  every single-case sweep run (~10.3 ps); the column kernel, timed right after it, was
  unaffected. The grid starts with tiny cases, so (64,6) Gosper is the first long
  kernel: the GPU is most likely still raising its clock. Fix for the next run: a ~1 s
  warm-up kernel before any timing, and medians over repeats.
- Caveats: occupancy was 1 block (8
  warps) per SM because the 33.8 KB shared table allows only one 256-thread block per
  T4 SM. Next run: shrink the table to k ≤ H, repeat 3×, report medians, add the
  `two_level` baseline.
