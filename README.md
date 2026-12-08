# Self-bootstrapping generator for fixed-weight bit patterns

A corecursive algorithm that generates every N-bit word with exactly H ones, in
ascending order, by reading its own output. This repo has the algorithm, its proofs,
SIMD (AVX-512 / AVX2), OpenMP and CUDA versions, and benchmarks against
Gosper's Hack, the standard method.

## The idea

Split the output by its highest set bit. The row with top bit `P = 2^e` is
`P | b` for every word `b` with H − 1 ones below `P`. Those `b` words never need to be
stored: **the odd words already written, shifted right by one, are exactly the
(H − 1)-weight words, in order.** So each row reads the stream written so far and
appends to it.

```cpp
c.push_back((1ULL << H) - 1);                  // seed: the smallest word, 0…01^H
for (int e = H; e < N; ++e)                    // one row per top-bit position
    for (size_t i = 0; i < c.size(); ++i)      // c grows while the row reads it
        if (c[i] & 1) c.push_back((1ULL << e) | (c[i] >> 1));
```

That's the whole sequential algorithm (`examples/bootstrap_sequential.cpp`).

## What's proven

- A row ends exactly when the read cursor meets the write cursor.
- Each output costs (N + 1) / (H + 1) reads on average.
- The row with top bit e starts at index C(e, H) and has C(e, H − 1) elements, so any
  row can be located without generating the ones before it.
- The read-dependencies form a tree of height exactly H, so the stream can be built in
  H + 1 parallel rounds instead of row by row
  ([`code/model/STREAM_PARALLELISM.md`](code/model/STREAM_PARALLELISM.md)).

Every claim is checked by brute force (`code/model/gap*.py`, all 1 ≤ H ≤ N ≤ 18).

## Results

The "across-rows" kernel processes one `b` for every row that uses it, so it wins when
each `b` is shared by many rows: large N, small H. It loses when H/N is high.

**CPU, one core** (Intel Sapphire Rapids, AVX-512, output consumed without storing it):

| N, H | Speedup over vectorized Gosper |
|---|---|
| 64, 4 | **2.35×** |
| 40, 5 | 1.65× |
| 36, 6 | 1.42× |
| 30, 8 | 1.03× |
| 28, 14 | 0.62× |

**GPU** (NVIDIA Tesla T4, replicated on Colab and Kaggle within 1–3%): **1.71×** over
per-thread Gosper at (64, 6) with each method at its best chunk size; break-even near
H/N ≈ 0.2.

**Predicted before measured.** An instruction-count performance model (llvm-mca on CPU,
SASS counts on GPU) predicted which kernel wins and where the break-even falls before
the CPU kernel was built and before the GPU runs. Both held; absolute CPU times came in
1.4–1.5× slower than modeled. Details:
[`code/model/NOTES.md`](code/model/NOTES.md), [`code/gpu/README.md`](code/gpu/README.md).

## Repository layout

| Path | Contents |
|---|---|
| `examples/` | The plain sequential algorithm and a standalone test against Gosper's Hack (27 cases, up to N = 64) |
| `code/` | Scalar, AVX-512 / AVX2 and OpenMP kernels, baselines, and the benchmark ([`code/README.md`](code/README.md)) |
| `code/gpu/` | CUDA kernels, self-tests, and the GPU benchmark and model |
| `code/model/` | Performance models and the parallelism analysis |
| `papers/` | Related work and references ([`papers/README.md`](papers/README.md)) |

## Run it

Sequential version and tests (any machine with a C++17 compiler):

```sh
g++ -O2 -std=c++17 examples/bootstrap_sequential.cpp -o bootstrap_sequential
./bootstrap_sequential --test     # all 210 cases with 1 <= H <= N <= 20
./bootstrap_sequential 6 3        # print every 6-bit word with three ones

g++ -O2 -std=c++17 examples/hamming_algo_test.cpp -o hamming_algo_test
./hamming_algo_test               # 27 cases, including N = 64 edge cases
```

SIMD and OpenMP benchmark (x86-64 with AVX-512 or AVX2, GCC 11+ or Clang 14+):

```sh
cd code && make && ./bench        # or ./bench 64 4 for one case
```

CUDA (the self-test runs on any CPU first):

```sh
cd code/gpu
g++ -O2 -std=c++20 selftest.cpp -o selftest && ./selftest
nvcc -O3 -std=c++17 -arch=native bench_gpu.cu -o bench_gpu && ./bench_gpu
```

## Related work

The identity behind the feedback (odd words shifted right give the lower-weight
words) is elementary and already known. What may be new is the construction: one
self-referential stream that combines the top-bit split with the bottom-bit feedback,
in the style of Allison's circular programs. The closest recent work is Donnelly &
Gowanlock (2025) on parallel combination generators and He & Little (2025), who
argue such generators are hard to vectorize; see [`papers/README.md`](papers/README.md).

## License

MIT, see [LICENSE](LICENSE).
