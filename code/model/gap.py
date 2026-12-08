# Step 2: exact parallelism of the self-bootstrapping stream.
from math import comb
from collections import Counter

def faithful(N, H):
    """The sequential self-bootstrapping stream, instrumented.
    Row e (MSB 2^e) rescans the output from index 0; every odd x read yields b = x>>1,
    and if b < 2^e the row appends 2^e | b. The row ends when the read cursor meets
    the write cursor. Returns the output and the gap (write - read) at every read."""
    out = [(1 << H) - 1]                       # seed: the smallest word, 0...01^H
    gaps, rowinfo = [], []
    for e in range(H, N):
        P = 1 << e
        r = 0
        row_gaps = []
        while r < len(out):
            g = len(out) - r
            gaps.append(g); row_gaps.append(g)
            x = out[r]; r += 1
            if x & 1:
                b = x >> 1
                assert b < P                     # the masking branch never fires (README property 1)
                out.append(P | b)
        rowinfo.append((e, row_gaps))
    return out, gaps, rowinfo

def parent(y):                               # d(y) = 2*(y - 2^msb(y)) + 1
    return 2 * (y - (1 << (y.bit_length() - 1))) + 1

def depth(y, seed):
    k = 0
    while y != seed:
        y = parent(y); k += 1
    return k

def depth_closed_form(y, H):
    """Position (1..H) of the last nonzero zero-run in y = 1 0^a1 1 0^a2 ... 1 0^aH; 0 if none."""
    bits = bin(y)[2:]
    runs, cur = [], None
    for ch in bits:
        if ch == '1':
            if cur is not None: runs.append(cur)
            cur = 0
        else:
            cur += 1
    runs.append(cur)
    nz = [i + 1 for i, a in enumerate(runs) if a > 0]
    return nz[-1] if nz else 0

ok = True; cases = 0
for N in range(1, 19):
    for H in range(1, N + 1):
        out, gaps, rows = faithful(N, H)
        ref = [x for x in range(1 << N) if bin(x).count('1') == H]
        seed = (1 << H) - 1
        if out != ref: ok = False; print("OUTPUT MISMATCH", N, H)
        d = [depth(y, seed) for y in out]
        if any(depth_closed_form(y, H) != dy for y, dy in zip(out, d)): ok = False; print("DEPTH FORMULA MISMATCH", N, H)
        height = max(d)
        if height != (H if N > H else 0): ok = False; print("HEIGHT", N, H, height)
        lev = Counter(d)
        pred = {0: 1, **{k: comb(N - H - 1 + k, k) for k in range(1, H + 1)}} if N > H else {0: 1}
        if any(lev.get(k, 0) != v for k, v in pred.items()): ok = False; print("LEVEL SIZES", N, H, dict(lev), pred)
        # children of odd x are exactly {2^e | (x>>1) : msb(x>>1) < e < N}; even x are leaves
        kids = {}
        for y in out:
            if y != seed: kids.setdefault(parent(y), []).append(y)
        S = set(out)
        for x in out:
            got = sorted(kids.get(x, []))
            expect = sorted((1 << e) | (x >> 1) for e in range((x >> 1).bit_length(), N)
                            if ((1 << e) | (x >> 1)) != seed) if x & 1 else []
            if got != expect: ok = False; print("CHILDREN", N, H, x); break
        cases += 1
print(f"checked {cases} (N,H) cases with N <= 18: {'all claims hold' if ok else 'FAILURES above'}")
print("  - stream output equals sorted brute force")
print("  - depth(y) = position of last nonzero zero-run; tree height = H (N > H)")
print("  - level k has C(N-H-1+k, k) elements")
print("  - children of odd x are {2^e | x>>1 : e > msb(x>>1)}; even elements are leaves")
