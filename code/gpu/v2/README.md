# GPU consume-mode benchmark, v2

Run `gpu_benchmark_v2.ipynb` on Colab or Kaggle (GPU runtime). It writes every source
file itself, prints the prediction for that GPU, then measures and compares.

## Changes from v1 (see `../README.md` for v1 and its T4 results)

| v1 problem | v2 fix |
|---|---|
| 33.8 KB shared table → 1 block (8 warps) per T4 SM | table stored k-major; only rows k ≤ H are copied (≈5 KB at H = 8) |
| first long kernel ran at a low clock (Gosper at (64,6) 15–20 ps vs 10.3) | ~1 s of warm-up work before any timing |
| one measurement per case | 3 interleaved rounds; median of the per-round best |
| default chunk sizes not each method's best | L = 1024, Lb = 64 (best in v1's sweep); Lh = 16 |
| only Gosper as a baseline | adds two-level (B5): high bits by Gosper, low bits from a shared-memory table |
| unrank-every-element method lost by 25–60× | dropped |

The two-level low tables are limited to 1,024 words (8 KB); k is the largest value
whose tables fit.

## What has been verified without a GPU

- `selftest`: 585 cases pass (every 2 ≤ H ≤ N ≤ 20 with chunk sizes 1, 7 and 64, plus
  N = 64 cases), using a binomial table truncated to rows k ≤ H with every other row
  poisoned, and two low-table budgets for two-level.
- `bench_gpu.cu`, `probe.cu` and `cc.cu` compile for sm_75 and sm_80; ptxas reports no
  register spills (40–58 registers).

## Predictions on record for the T4 (2026-11-15, before any v2 run)

SASS per iteration on sm_75: Gosper 37 (1 FLO), across-rows inner 13, across-rows per-b
39 (2 FLO), two-level inner 13 (includes a broadcast `LDS` and two uniform-datapath
`UIADD3`, all counted as full instructions, so two-level is modeled pessimistically).

| N,H | col/gos | two/gos | predicted fastest |
|---|---|---|---|
| 64,6 | 1.48–2.21× | 0.49–0.85× | across rows |
| 64,7 | 1.41–2.10× | 0.55–0.95× | across rows |
| 64,8 | 1.34–2.00× | 0.61–1.05× | across rows |
| 48,6 | 1.37–2.03× | 0.72–1.20× | across rows |
| 40,8 | 1.13–1.70× | 1.23–1.92× | two-level (close) |
| 32,8 | 1.03–1.54× | 1.61–2.42× | two-level |
| 32,16 | 0.66–1.00× | 2.08–3.02× | two-level |

Ranges: [pessimistic: unranking ×1.5 as measured on the v1 T4 runs, plus the CPU
correction 1/1.45; raw model]. Two-level is weak at N = 64 because only about 12 low
bits fit in 1,024 words, so many high parts pair with a 1-entry table and Gosper's
per-high-part cost is barely amortized.

If this holds, the across-rows kernel's advantage lies exactly where two-level is weak
(large N, small H), and the two methods together cover the grid.
