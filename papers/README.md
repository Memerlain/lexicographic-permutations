# Reading list: self-bootstrapping constant-weight generator

Papers and references for the related-work section and for choosing baselines.
PDFs are not stored here. Each entry has a link; open-access copies are noted where
they exist. BibTeX entries are in `references.bib`.

**Verification:** ✓ means I checked the bibliographic details against a primary or
indexing source when compiling this list. ⚠ means the details are from memory or partial;
check them before citing.

---

## 1. Parallel and GPU combination generation (closest related work)

**Donnelly & Gowanlock (2025). *Performance Characterization of Parallel Combination Generators on CPU and GPU Systems.* IPDPSW 2025, pp. 4–14. DOI 10.1109/IPDPSW66978.2025.00009** ✓
- Why: the most recent and most directly comparable evaluation. They parallelize 7
  classic generators and optimize one (Algorithm 515 with a binomial table). They run
  on 2× AMD EPYC 7542 + A100 and 2× Xeon 8358, consume output in-kernel (SHA3
  hashing), and recommend Algorithm 94 on CPU, Pnxcb on GPU, and Algorithm 515 (Table)
  overall.
- Take: their methodology (seed per thread by ranking or unranking, blocks of about
  10⁴ combinations, a consume workload). Note that their generators emit index tuples,
  not ascending bitmask words.
- https://experts.nau.edu/en/publications/performance-characterization-of-parallel-combination-generators-o/

**Donnelly, B. (2025). *Scalable Searches in High-Dimensional Spaces: Leveraging Multi- and Many-Core Architectures.* PhD dissertation, Northern Arizona University. Ch. 5.** ✓
- Why: the extended version of the paper above, with the algorithm list, tables and
  profiling (A100 at n = 512, k = 4).
- https://jan.ucc.nau.edu/mg2745/publications/Donnelly_Dissertation_2025.pdf (open access)

**He, X. & Little, M. A. (2025). *Combination generators with optimal cache utilization and communication free parallel execution.* arXiv:2507.03980.** ✓
- Why: they argue that lexicographic and Gray-code generators are "difficult to
  vectorize" and "hard to parallelize", and propose a divide-and-conquer
  (Vandermonde) generator for all combinations of size ≤ K. Their peel-one-element
  "sequential form" is structurally the same as our row recurrence. Their claims are
  theoretical; they say no experiments were done yet.
- Take: our measured SIMD results qualify the "difficult to vectorize" observation.
  Don't present our work as a refutation (see project notes).
- https://arxiv.org/abs/2507.03980 (open access)

**Borsos, I. (2023). *Generating small random grids with a given number of occupied sites.* GPU Day 2023 (talk slides).** ✓
- Why: a GPU throughput reference point for bit-parallel k-subset generation. The
  slides report about 28.5 billion random subsets/s on an RTX 3060 Ti, and analyze warp
  divergence.
- https://indico.wigner.hu/event/1482/contributions/3497/attachments/2466/4905/Borsos-GPUDAY-2023.pdf

**Kokosiński, Z. (1996). *Unranking combinations in parallel.* Proc. PDPTA'96, pp. 79–82.** ⚠ (seen only in another paper's reference list)
- Why: an early parallel-unranking reference, useful for historical context.

---

## 2. Ranking and unranking (parallel seeding, random access)

**Buckles, B. & Lybanon, M. (1977). *Algorithm 515: Generation of a Vector from the Lexicographical Index.* ACM TOMS 3(2), 180–182.** ✓
- Why: the unranking algorithm Donnelly & Gowanlock recommend, in its table-based
  version. A standard baseline.
- Code: https://people.sc.fsu.edu/~jburkardt/c_src/toms515/toms515.html (ports in C,
  C++, Fortran, Python, MATLAB)

**Genitrini, A. & Pépin, M. (2021). *Lexicographic Unranking of Combinations Revisited.* Algorithms 14(3), 97. DOI 10.3390/a14030097** ✓
- Why: a modern comparative analysis of lexicographic unranking algorithms, with
  run-time tables.
- https://www.mdpi.com/1999-4893/14/3/97 (open access)

**(2022). *Unranking Small Combinations of a Large Set in Co-Lexicographic Order.* Algorithms 15(2), 36. DOI 10.3390/a15020036** ✓ title and DOI; authors not checked
- Why: colex order is exactly our ascending-integer order. The paper covers unranking
  when k is much smaller than n, which matches the low-H regime.
- https://www.mdpi.com/1999-4893/15/2/36 (open access)

**Akl, S. G. (1981). *A comparison of combination generation methods.* ACM TOMS 7(1), 42–45.** ✓ (via a citing paper's reference list)
- Why: the classic sequential comparison of combination generators.

---

## 3. Classical sequential generation and orders

**Knuth, D. E. (2011). *The Art of Computer Programming, Vol. 4A: Combinatorial Algorithms, Part 1.* Addison-Wesley. §7.2.1.3 "Generating all combinations".** ⚠
- Why: the canonical reference. Before claiming the self-bootstrapping construction is
  new, **check its exercises for it.** Still unchecked (not available online).

**Beeler, M., Gosper, R. W. & Schroeppel, R. (1972). *HAKMEM.* MIT AI Memo 239. Item 175.** ✓ (via OEIS A014311)
- Why: the original source of Gosper's hack, our main baseline.

**Warren, H. S. (2012). *Hacker's Delight*, 2nd ed. Addison-Wesley. §2-1 ("snoob").** ⚠
- Why: the standard textbook form of Gosper's hack, including the division-free
  variant.

**Ruskey, F. & Williams, A. (2009). *The coolest way to generate combinations.* Discrete Mathematics 309(17), 5305–5320. DOI 10.1016/j.disc.2007.11.048** ✓
- Why: cool-lex order. It is very fast for single-word bitstrings but not ascending,
  so it is context, not a competitor. The paper also gives iterative and recursive
  definitions of colex, which is worth citing for the row (top-bit) split.
- https://webhome.cs.uvic.ca/~ruskey/Publications/Coollex/CoolComb.html (open access)

**Arndt, J. (2010). *Matters Computational: Ideas, Algorithms, Source Code.* Springer.** ⚠
- Why: a practical compendium of bit-level combination generators. **Check it for prior
  art** too. The sections to read are §1.24 "Generating bit combinations" and §6.2
  "Lexicographic and co-lexicographic order" (from the table of contents). A free PDF
  is on the author's site (jjj.de). Still unchecked: the PDF could not be fetched.

**Reynolds, M. B. (2023). *Popcount walks: next, previous, toward and nearest.* Blog post.** ✓
- Why: modern bit-twiddling variants of the next and previous same-popcount word.
- https://marc-b-reynolds.github.io/math/2023/11/09/PopNextPrev.html

---

## 4. The identity and self-referential streams (credit these)

**OEIS A084468 (odd numbers with exactly 3 ones), A014311 (weight 3), A018900 (weight 2).** ✓
- Why: A084468 states a(n) = 2·A018900(n) + 1. That is our odd/shift identity for
  H = 3, so cite it as prior art for the identity.
- A014311 also has a comment by Ralf Stephan (Aug 16 2013): start from A084468 and
  close under doubling (if n is a term, so is 2n). That is the bottom-bit split
  (odds from weight H−1, evens from weight H) stated as a set-closure rule, for H = 3
  only. It is not a stream algorithm, and the Haskell program on the page
  (Zumkeller, 2012) is a plain triple loop over bit positions.
- https://oeis.org/A084468 · https://oeis.org/A014311 · https://oeis.org/A018900

**Allison, L. (1989). *Circular Programs and Self-Referential Structures.* Software: Practice and Experience 19(2), 99–109.** ✓
- Why: the origin of the self-referential lazy list or queue technique. Our algorithm is
  an instance of it: the output is fed back through filter-odd, shift and OR.

**Smith, L. P. (2009). *Lloyd Allison's Corecursive Queues: Why Continuations Matter.* The Monad Reader, Issue 14.** ✓
- Why: a modern treatment of corecursive queues. It's useful vocabulary for describing
  the read and write cursors.

**Also to find:** a citable source for Dijkstra's Hamming-numbers stream (numbers of
the form 2^i·3^j·5^k), the best-known example of a self-feeding ascending stream.
Not yet located. (The Haskell one-liner appears on Wikipedia's "Haskell features"
page, which is fine for orientation but not as a citation.)

---

## 4b. Compiling or vectorizing recursive and self-referential programs

Added after the novelty check below. These are the closest systems and
programming-language prior art for running a corecursive stream as SIMD code.

**Giavitto, J.-L., De Vito, D. & Michel, O. (1997). *Semantics and Compilation of Recursive Sequential Streams in 8½.* PLILP 1997, LNCS 1292, pp. 207–223. Springer.** ✓ (via researchr and Springer)
- Why: gives a denotational semantics for recursively defined streams and compiles
  them to efficient imperative code, using a clock analysis to decide when each
  stream value is produced. A reviewer from programming languages may know it.
- Difference: time-indexed streams at the compiler level, not one buffer that reads
  its own appends.
- https://link.springer.com/chapter/10.1007/BFb0033846

**De Vito, D. & Michel, O. (1996). *Effective SIMD code generation for the high-level declarative data-parallel language 8½.* EUROMICRO 96, pp. 114–119. IEEE. DOI 10.1109/EURMIC.1996.546372** ✓ (via an indexing record)
- Why: code generation from the same stream language for sequential, vector or SIMD
  targets. A companion technical report (LRI no. 1044, 1996) covers compiling
  sequential streams into static SIMD code. ⚠ The report itself was seen only in a
  reference list.

**Ren, B., Jo, Y., Krishnamoorthy, S., Agrawal, K. & Kulkarni, M. (2015). *Efficient Execution of Recursive Programs on Commodity Vector Hardware.* PLDI 2015.** ✓ title and authors; ⚠ DOI and pages not checked
- Why: the closest systems prior art. Code transformations that expose the data
  parallelism hidden in recursive, task-parallel programs (a breadth-first expansion
  of the computation tree), plus a stream-compaction scheme that keeps SIMD lanes
  busy. Our in-register compress plays the same role as their compaction.
- Difference: they vectorize independent recursive tasks; we vectorize a single
  stream that consumes its own output.
- https://www.cs.wm.edu/~bren/files/papers/PLDI15.pdf (open access)

**Ren, B., Balakrishna, S., Jo, Y., et al. (2019). *Extracting SIMD Parallelism from Recursive Task-Parallel Programs.* ACM Trans. Parallel Comput. 6(4), Article 24. DOI 10.1145/3365663** ✓ title, venue and DOI; ⚠ full author list not checked
- Why: the extended journal version of the PLDI paper, with AVX-512 results.
- https://par.nsf.gov/servlets/purl/10208423 (open access)

---

## Novelty check for claim 5 (2026-11-14)

Claim 5: a corecursive program for constant-weight words that runs as fast SIMD code.

| Part of the claim | Status |
|---|---|
| Identity (odd elements >> 1 = S(N−1, H−1)) | Known: OEIS A084468, and Stephan's closure rule on A014311 |
| Self-referential stream as a technique | Known: Allison 1989; Dijkstra's Hamming stream |
| This stream for constant-weight words (top-bit rows + bottom-bit feedback) | Not found in web searches |
| A SIMD circular program reading its own appends | Not found. Related but different: the 8½ papers (1996–97) and Ren et al. (2015, 2019) |

Not yet checked: Knuth 4A §7.2.1.3 (including exercises), Arndt §1.24 and §6.2, code
repositories, and closed-access papers.

Wording that can be defended until those checks are done:

> To our knowledge, this is the first constant-weight generator written as a single
> self-referential stream that combines the top-bit row split with bottom-bit
> feedback, and the first SIMD implementation of such a stream. The underlying
> identity is known (OEIS A084468, A014311), and the technique follows Allison's
> circular programs.

---

## 5. Performance methodology

**Williams, S., Waterman, A. & Patterson, D. (2009). *Roofline: An Insightful Visual Performance Model for Multicore Architectures.* CACM 52(4), 65–76. DOI 10.1145/1498765.1498785** ✓
- Why: frame every result as a fraction of the memory or compute ceiling. All
  efficient generators end up limited by the cost of storing each output word.
- Open-access tech report: https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html

**McCalpin, J. D. (1995). *Memory Bandwidth and Machine Balance in Current High Performance Computers.* IEEE TCCA Newsletter (STREAM).** ⚠
- Why: STREAM, the standard way to measure the bandwidth ceiling for the materialize
  mode.

**Fog, A. *Instruction tables* and *Optimizing subroutines in assembly language*.** ⚠ (no fixed edition; cite the access date)
- Why: latency and throughput of `vpcompressq`, `vplzcntq`, `vpermd` and others on each
  microarchitecture. Use these to justify kernel choices, such as preferring
  in-register compress to the memory-form compress-store.
- https://www.agner.org/optimize/

---

## 6. Application domain: ranking fixed-weight words

**Lin, H. Q. (1990). *Exact diagonalization of quantum-spin models.* Phys. Rev. B 42, 6561–6567. DOI 10.1103/PhysRevB.42.6561** ✓
- Why: the "Lin tables" trick. It ranks fixed-particle-number basis states (fixed-weight
  words) with a two-table split, replacing hashing. This is the real-world ranking
  problem where the closed-form row structure could be tested.

**Weiße, A. (2013). *Divide and conquer the Hilbert space of translation-symmetric spin systems.* arXiv:1210.1701.** ✓ title and arXiv ID; ⚠ author not checked
- Why: extends Lin's trick with divide-and-conquer table lookups, a modern state of the
  art for that application.
- https://arxiv.org/abs/1210.1701

---

## Reading order

1. Donnelly & Gowanlock 2025, then He & Little 2025. These define the field you're
   positioning against.
2. Knuth §7.2.1.3 and Arndt §1.24 / §6.2, for the prior-art check on the construction.
3. Ren et al. 2015 (PLDI), the closest systems prior art for vectorizing a recursive
   program.
4. Roofline, to frame the results.
5. Lin 1990, for the application angle (ranking).
