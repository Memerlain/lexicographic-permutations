# Performance model: validation on the CPU

Goal: before trusting the GPU predictions in `code/gpu/README.md`, check that the same
method (count instructions per loop iteration, then multiply by exact iteration counts)
predicts measured CPU results.

Machine: Intel Xeon (Sapphire Rapids, AVX-512 with FP16/BF16), 2 vCPUs. The clock was
measured at **2.80 GHz** with a dependent-add chain (1 cycle per add).

## Inputs

| Quantity | Value | Source |
|---|---|---|
| Gosper consume, 32 outputs (4 vectors) | 24.0 cycles | llvm-mca `-mcpu=sapphirerapids` on the g++ loop |
| Tile Gosper + transpose + 8 stores, 64 b | 36–57 cycles | llvm-mca (throughput bound .. as scheduled) |
| Row loop, masked (first kernel) | 2.41 cycles / 8 lanes | llvm-mca on the real loop from `column.cpp` |
| Row loop, unmasked, 2^e by doubling | 1.00 cycles / 8 lanes | llvm-mca |
| Unrank one seed | 160–470 cycles | timed (branchy loop; llvm-mca can't model it) |
| Per-8-b chunk overhead | 3 cycles | estimate |

Row-loop iteration counts were computed exactly from the binomial row layout
(`cpumodel.py`).

## Result 1: the model explains the first across-rows kernel

| | Predicted | Measured |
|---|---|---|
| Gosper consume, ns/elem | 0.268 | 0.265–0.276 (all cases large enough to time) |
| Column kernel, ns/elem | within 0–30% for H/N ≥ 0.12 | (64,3) and (64,4) off more: runs too short to time reliably |

Diagnosis the model produced: **50–80% of the first column kernel's time was unranking
32 seeds per tile of 2,048**, not the row loop.

## Result 2: a prediction made before building, then tested

Predicted for an optimized kernel (seeds once per thread, unmasked rows, 2^e by
doubling), then built as `column_consume.cpp` and measured (1 thread, two runs agree
within 2%):

| N,H | predicted speedup | measured speedup | measured/predicted time |
|---|---|---|---|
| 64,3 | 4.00× | 2.26–2.30× | 1.9× |
| 64,4 | 3.57× | 2.35–2.36× | 1.5× |
| 40,5 | 2.53× | 1.65–1.66× | 1.5× |
| 36,6 | 2.09× | 1.42–1.43× | 1.4× |
| 30,8 | 1.49× | 1.03× | 1.4× |
| 28,14 | 0.86× | 0.62–0.63× | 1.4× |
| 40,35 | 0.54× | 0.38–0.39× | 1.4× |

With 2 threads, measured speedups are 1.75× at (64,4) and 1.32× at (40,5) and (36,6).

What this says about the model:
- **Ordering and crossover: correct.** The predicted win region (small H/N) and the
  break-even (H/N ≈ 0.25–0.3) match the measurements.
- **Absolute time: consistently 1.4–1.5× optimistic** for the new kernel. A uniform
  factor points to a per-chunk cost missing from the static model: the vector spill
  for the two scalar msb values, loop setup, and branch behaviour at loop exits. These
  are exactly what llvm-mca does not model.
- **The diagnosis was right.** Removing per-tile unranking took the kernel from 1.10× to
  2.35× at (64,4).

## Implication for the GPU predictions

The GPU model (`code/gpu/README.md`) uses the same method. If the same optimism
carries over to the across-rows kernel only, the predicted GPU speedups of 1.7–2.2× at
N = 64 would shrink to roughly 1.2–1.5×. The predicted crossover (H/N ≈ 0.4) is the
more trustworthy number.

## Files

- `cpu_probe.cpp`: loop regions marked for llvm-mca
  (`g++ -O3 -march=native -S`, then `llvm-mca -mcpu=sapphirerapids`).
- `cpumodel.py`: the model (inputs hard-coded from the table above).
- `../column_consume.cpp`: the optimized kernel and its benchmark against AVX-512 Gosper.
  Not yet run against the project's own `baselines.hpp`; it was compiled against an
  identical copy of those functions.
