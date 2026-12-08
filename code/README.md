# Self-bootstrapping constant-weight generator — code

Generates all N-bit integers of Hamming weight H (N ≤ 64) in strictly ascending
order: the self-bootstrapping corecursive algorithm, its SIMD and multi-threaded
versions, and the baselines it is measured against.

## Files

| File | Contents |
|---|---|
| `common.hpp` | binomial table, unrank / rank (`count_less`), Gosper step |
| `bootstrap_scalar.hpp` | reference implementation (as originally written) and raw-pointer version |
| `bootstrap_simd.hpp` | AVX-512 and AVX2 kernels, each in *faithful* and *compact* layouts |
| `parallel.hpp` | OpenMP: parallel level recurrence, parallel AVX-512 Gosper, parallel two-level |
| `baselines.hpp` | scalar Gosper, 8-chain Gosper, AVX-512 Gosper, concat ablation, two-level table + OR |
| `bench.cpp` | correctness sweep (every implementation vs the reference) and benchmark grid |
| `Makefile` | `make`, `make run` |

Build and run (x86-64, GCC ≥ 11 or Clang ≥ 14):

```
make
./bench              # full grid
./bench 28 14        # one (N, H) case
OMP_NUM_THREADS=8 ./bench
```

The AVX-512 code paths need AVX-512F and AVX-512CD. `-march=native` turns them on when
the CPU has them; otherwise the AVX2 and scalar paths still build. Nothing here targets
NEON or CUDA yet.

## The algorithm

Row r of S(N, H) is `P_r | B_j` for every B_j in S(N−1, H−1) with B_j < P_r, where
P_r = 2^(H−1+r). The addition never carries, so `+` and `|` are the same.

B_j is never stored separately. The algorithm recovers it from its own output: the
odd elements of S(N, H), shifted right by one, are exactly S(N−1, H−1), in order.
Proof: a word is odd iff bit 0 is set, so the odd words are `2y+1` with y ∈ S(N−1, H−1),
and `x >> 1` is strictly increasing on odd numbers. This identity is elementary and
already known; OEIS A084468 states it for H = 3. What may be new is the
construction: one self-referential stream that combines the MSB split (rows) with
the LSB split (feedback), in the style of Allison's circular programs.

## Proven properties

1. **The masking branch `b >= P` never fires.** Every element present when row P
   starts has its MSB below P, so its shift is below P/2. Every odd element appended
   during row P has the form P|b, so its shift is P/2 | b>>1 < P. Checked
   empirically on 300 cases.
2. **A row ends exactly when the read cursor meets the write cursor.** Rows also
   read elements they appended themselves. For example, with N = 3, H = 2:
   3 → 5, then 5 >> 1 = 2 → 6.
3. **Reads per output = (N+1)/(H+1).** Each row rescans everything written so far,
   even elements included, and the rescans add up to C(N+1, H+1) reads. This matches
   instrumented counts.
4. **Closed-form layout.** The row with MSB e starts at index C(e, H) and has
   length C(e, H−1).

## Kernels

- **faithful** (AVX-512 / AVX2): same memory as the scalar version. Per vector it does a
  masked load, an odd test, `P | x>>1`, an in-register compress (`vpcompressq`, or on
  AVX2 a `vpermd` lookup table), a full-width store at `c+n`, then `n += popcnt`. Near
  the end of each row the cursor gap drops below one vector, so the load is masked to
  lanes below n.
- **compact**: the self-synthesized B stream lives in its own array of size
  C(N−1, H−1), which is H/N of the output. Reads per output drop to about 1, and output
  stores become contiguous. In the last row, B appends are still consumed.
- **P:boot_levels**: the multi-threaded form. The sequential algorithm can't be split
  across threads as-is, so this version builds the levels
  S(N−H+1, 1) → S(N−H+2, 2) → … → S(N, H). Each level is built from the full previous
  level using independent broadcast-OR blocks at the closed-form offsets. The cost: the
  lower sequence is stored level by level instead of being fed back from the output.

## Results (this machine)

Intel cloud VM with AVX-512, 2 vCPUs, about 2 MB L2 per core. Times are ns per
element, best of several runs. Treat differences under about 20% as noise.

| N,H | count | boot_raw | boot512 faith | boot512 compact | gosper512 | two_level | P:boot_levels | P:gosper512 | P:two_level |
|---|---|---|---|---|---|---|---|---|---|
| 64,3 | 41,664 | 10.9 | 3.12 | **0.25** | 0.35 | 1.82 | 0.63 | 0.22 | 1.21 |
| 40,5 | 658,008 | 4.83 | 1.73 | 0.38 | **0.33** | 0.40 | 0.30 | 0.18 | 0.28 |
| 30,8 | 5,852,925 | 2.71 | 1.22 | 0.70 | **0.37** | 0.40 | 0.49 | 0.23 | 0.22 |
| 24,12 | 2,704,156 | 1.30 | 0.88 | 0.82 | **0.38** | 0.45 | 0.70 | 0.27 | 0.25 |
| 28,14 | 40,116,600 | 1.90 | 1.68 | 1.73 | **0.72** | 0.93 | 1.29 | 0.44 | 0.46 |
| 30,25 | 142,506 | 0.58 | **0.24** | 0.60 | 0.36 | 0.32 | 2.15 | 0.19 | 0.34 |
| 40,35 | 658,008 | 0.57 | 0.36 | 0.85 | **0.34** | 0.50 | 2.62 | 0.22 | 0.42 |

Run `./bench` for every column, including scalar Gosper, 8-chain Gosper, AVX2 and concat.

What the numbers show:

- **SIMD versus the scalar bootstrap:** the vectorized bootstrap runs 2–40× faster.
- **Against AVX-512 Gosper, single-thread:** the bootstrap wins only at the extremes.
  The compact kernel wins at very low H/N, and the faithful kernel at very high H/N.
  In the mid-range it loses about 2×: once the arrays leave L2, each row's rescan
  streams the array through memory again, while Gosper only writes.
- **The two-level table:** it doesn't beat AVX-512 Gosper on this machine, even with
  an adaptive split. That needs re-checking on hardware with more memory bandwidth.
- **The parallel level recurrence:** it scales, but at high H it loses to the other
  parallel methods because of per-level overhead (H small levels). Two cores is too
  few to judge scaling.

## Next steps

- A cache-blocked kernel. The closed-form row offsets let one tile of B feed every row
  that uses it.
- A consume mode (XOR-reduce or hash) next to the materialize mode, so generation
  can be measured separately from store bandwidth.
- CUDA: a warp-per-high-value two-level kernel with coalesced stores, plus a GPU form
  of the parallel level recurrence.
- NEON: compress via `vqtbl1q_u8`. There is no 64-bit ctz/lzcnt, which also handicaps
  SIMD Gosper there.
