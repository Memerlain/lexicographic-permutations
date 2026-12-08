from gap2 import row_rounds
from gap import faithful
bad_rounds = bad_w = 0; cases = 0; worst = {}
for N in range(2, 19):
    for H in range(1, N):
        rr, _ = row_rounds(N, H)
        if sum(rr) != (N - H) * (H + 1) or any(k != H + 1 for k in rr): bad_rounds += 1
        out, gaps, rows = faithful(N, H)
        for W in (2, 4, 8, 16, 32):
            for e, g in rows:
                c = sum(1 for x in g if x < W)
                worst[W] = max(worst.get(W, 0), c)
                if c > W: bad_w += 1
        cases += 1
print(f"{cases} cases (N <= 18, H < N)")
print(f"  every row takes exactly H+1 parallel rounds, total (N-H)(H+1): {'holds' if bad_rounds == 0 else f'{bad_rounds} failures'}")
print(f"  reads with gap < W per row never exceed W: {'holds' if bad_w == 0 else f'{bad_w} failures'}; worst counts {worst}")
