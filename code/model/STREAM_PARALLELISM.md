# How much parallelism the self-bootstrapping stream exposes

Step 2 of the performance analysis. Every claim in sections 1–2 is proved in section 4
and was also checked by brute force for every 1 ≤ H ≤ N ≤ 18 (`gap.py`, `gap2.py`,
`gap3.py`). The gap fractions in section 3 are measurements only.

## 1. The dependencies form a tree

In the stream, each output y = 2^e | b (e = msb(y)) is produced by reading exactly
one earlier element: the odd word 2b + 1, whose right shift is b. So every element
except the seed 0…01^H has exactly one parent:

    d(y) = 2·(y − 2^msb(y)) + 1

**Bit-pattern view (proof sketch).** Write y = 1 0^a₁ 1 0^a₂ … 1 0^a_H, where a_i is
the run of zeros after the i-th one. d deletes the top 1 together with the zeros after
it (they become leading zeros) and appends a 1 at the bottom. So the zero-run sequence
shifts:

    (a₁, a₂, …, a_H)  →  (a₂, …, a_H, 0)

The seed is the only word with all a_i = 0.

Consequences (all brute-force checked):

| Property | Statement |
|---|---|
| Depth | depth(y) = index of the last nonzero zero-run (0 for the seed) |
| Height | the tree has height exactly **H**, for every N > H |
| Level sizes | level k has **C(N−H−1+k, k)** elements (these sum to C(N,H) by the hockey-stick identity) |
| Level shape | for k < H, level k is exactly the words ending in 0 1^(H−k); level H is the even words |
| Children | the children of an odd x are {2^e \| (x >> 1) : msb(x >> 1) < e < N}; even words are leaves |

The children rule is the across-rows kernel's inner loop. So the across-rows kernel
and the self-bootstrapping stream traverse the same tree: the stream in row order, the
kernel by expanding every internal node at once.

## 2. The row order, not the feedback, is what serializes

Synchronized parallel rounds (each round processes every element whose parent is
already available):

| Execution order | Rounds | Checked |
|---|---|---|
| Row by row (the stream as written), each row in parallel rounds | **(N − H)(H + 1)** | every row takes exactly H + 1 rounds; all 153 cases |
| Level by level (breadth-first over the tree) | **H + 1** | follows from height = H |

| N,H | rounds, row by row | rounds, level by level | average width, row by row | average width, level by level |
|---|---|---|---|---|
| 20,10 | 110 | 11 | 3,206 | 16,796 |
| 24,6 | 126 | 7 | 3,815 | 19,228 |
| 24,12 | 156 | 13 | 33,335 | 208,012 |

**This corrects an earlier claim in the project discussion,** that self-feeding and
parallelism exclude each other. The feedback itself needs only H + 1 synchronization
rounds, independent of N. The factor N − H comes from insisting on row order.

A level-by-level algorithm follows directly: level k+1 is the children of level k, and
every element of levels 0 to H−1 is odd, so every one has children. It is
self-feeding (each level is computed only from the previous level's output) and
parallel within each level. Its costs:
- The output is not in ascending order. Fine in consume mode. To write sorted output,
  each element needs its rank (closed form, about O(H) work), and the writes scatter.
- The early levels are small (level 1 has N − H elements), the same weakness as
  `boot_levels`.
- Not yet implemented or benchmarked. The novelty of this construction is unchecked.

## 3. The cursor gap in the sequential stream

Gap = elements written but not yet read, at each read. A W-wide SIMD read needs
gap ≥ W to avoid masking.

| N,H | reads per output | % of reads with gap < 8 | gap < 32 | gap < 1024 |
|---|---|---|---|---|
| 16,4 | 3.40 | 1.6% | 6.6% | 91.6% |
| 20,10 | 1.91 | 0.03% | 0.13% | 3.7% |
| 22,8 | 2.56 | 0.016% | 0.07% | 1.9% |
| 24,12 | 1.92 | 0.002% | 0.01% | 0.32% |
| 24,20 | 1.19 | 0.55% | 3.2% | 56% |

- Small gaps occur only at the tails of rows, where a row reads its own fresh appends.
  For CPU SIMD widths (8–16), masking affects a vanishing fraction of reads on
  realistic sizes. This is why the faithful AVX-512 kernel's masked tail costs little.
- For GPU-scale widths (~1000 threads), the row-ordered stream is too narrow in small
  and high-H/N cases. The level-by-level order above is the better fit for a GPU.
- A per-row bound "at most W reads with gap < W" was tested and is **false**: it
  fails in 1,763 (row, W) cases, mostly when H is close to N. Only the measured
  fractions above are reported.

## 4. Proofs

Throughout, S = S(N, H) with N > H ≥ 1, seed s = 2^H − 1, and for y ≠ s,
d(y) = 2·(y − 2^msb(y)) + 1.

**Encoding.** Every y ∈ S is written uniquely, most significant bit first, as
1 0^a₁ 1 0^a₂ … 1 0^a_H with every a_i ≥ 0. Its length is H + Σa_i = msb(y) + 1 ≤ N.
This is a bijection between S and the sequences (a₁, …, a_H) of nonnegative integers
with Σa_i ≤ N − H. The seed is (0, …, 0).

**Lemma 1 (d shifts the zero-runs).** For y ≠ s, d(y) has encoding (a₂, …, a_H, 0),
and msb(d(y)) = msb(y) − a₁.
*Proof.* y − 2^msb(y) removes the top 1. The a₁ zeros after it become leading zeros,
so the remainder b has encoding 1 0^a₂ … 1 0^a_H. Then 2b + 1 appends a final 1, giving
(a₂, …, a_H, 0). The length drops by a₁, so the msb drops by a₁. The new sum is
Σa_i − a₁ ≤ N − H, so d(y) ∈ S. ∎

**Theorem 1 (tree, depth, height).** Repeatedly applying d to any y reaches s, so the
dependency graph is a tree rooted at s. depth(y) = max{i : a_i > 0} (0 for s), and the
height is H.
*Proof.* By Lemma 1, k applications give (a_{k+1}, …, a_H, 0, …, 0), which is all zeros
exactly when a_j = 0 for every j > k. So the first k at which s is reached is
max{i : a_i > 0}, and it is at most H, so no element cycles. Depth H requires a_H > 0,
which some element has (for example 1^H 0^(N−H)) because N > H. ∎

**Theorem 2 (levels).** For 1 ≤ k ≤ H, level k has C(N−H−1+k, k) elements. For k < H
these are exactly the words ending in 0 1^(H−k). Level H is the even words.
*Proof.* depth = k means a_k ≥ 1 and a_{k+1} = … = a_H = 0. Substituting a_k' = a_k − 1
leaves k nonnegative integers with sum ≤ N − H − 1. There are C(N − H − 1 + k, k) such
sequences (stars and bars, with one slack variable). In bits, a_{k+1..H} = 0 with
a_k ≥ 1 means the word ends in 0 followed by H − k ones. For k = H that is "ends in 0",
i.e. even. ∎

**Theorem 3 (children).** d(y) = x holds exactly when x is odd and
y = 2^e | (x >> 1) for some e with msb(x >> 1) < e ≤ N − 1 (excluding y = s).
*Proof.* d(y) = 2b + 1 is odd with b = x >> 1 the lower part of y. Conversely, every
such e gives a word of weight H in S whose lower part is b, so d(y) = x. The only
excluded case is y = s, which is its own image (d(s) = s), not a child. ∎
So even words are leaves, there are C(N−1, H−1) internal nodes, and an odd x has
N − 1 − msb(x >> 1) children.

**Theorem 4 (rounds in row order).** In the row-by-row stream, each row e ≥ H takes
exactly H + 1 read passes, so the stream needs (N − H)(H + 1) passes in total.
*Proof.* Row e generates the words with msb e. By Lemma 1, y's parent lies in the same
row exactly when a₁ = 0. Following parents, y stays in row e for as many steps as its
encoding has leading zero runs. By induction on t, the elements of row e with exactly t leading zero runs are
generated in pass t + 1: for t = 0 the parent is in an earlier row, available from
the start; for t > 0 the parent is in row e with t − 1 leading zero runs. Since
Σa_i = e + 1 − H ≥ 1, an element has at most H − 1 leading zero runs, and
(0, …, 0, e + 1 − H) attains H − 1. So the last generation is pass H, and one more pass
reads those last appends and finds nothing new: H + 1 passes per row. Level-by-level
execution needs one pass per level, H + 1 in total. ∎

Note on counting: section 2 counts *read passes*. In generation steps, the numbers
are H(N − H) for row order against H for level order. The ratio N − H is the same.

## Open questions

1. Is the level-by-level construction known? The levels look like a shifted copy of
   the `boot_levels` recurrence: level k is S(N−H−1+k, k) shifted left, with a fixed
   low pattern.
2. Does a vectorizability criterion for self-referential streams generalize this
   example: the critical path set by the dependency tree, versus the critical path
   imposed by the output order?
