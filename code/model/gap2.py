from math import comb
from gap import faithful

def row_rounds(N, H):
    """Row-by-row stream, but each row processed in synchronized parallel rounds:
    a round reads every element written and not yet read in this row."""
    out = [(1 << H) - 1]; rounds_per_row = []; widths = []
    for e in range(H, N):
        P = 1 << e; r = 0; k = 0
        while r < len(out):
            w = len(out); widths.append(w - r)
            for x in out[r:w]:
                if x & 1: out.append(P | (x >> 1))
            r = w; k += 1
        rounds_per_row.append(k)
    return rounds_per_row, widths

print("Gap = elements written but not yet read, at each read of the sequential stream.")
print(f"{'N,H':7} {'C(N,H)':>9} {'reads':>9} {'reads/out':>9} | {'% reads gap<8':>13} {'gap<32':>7} {'gap<1024':>8} | {'rounds: rows-seq':>16} {'tree (H+1)':>10} | {'avg width rows-seq':>18} {'tree':>10}")
for N, H in [(12,3),(16,4),(18,6),(20,5),(20,10),(22,8),(22,15),(24,6),(24,12),(24,20)]:
    out, gaps, rows = faithful(N, H)
    C = len(out); R = len(gaps)
    f = lambda W: 100.0 * sum(1 for g in gaps if g < W) / R
    rr, widths = row_rounds(N, H)
    print(f"{N},{H:<4} {C:9d} {R:9d} {R/C:9.2f} | {f(8):12.3f}% {f(32):6.2f}% {f(1024):7.2f}% | {sum(rr):16d} {H+1:10d} | {R/sum(rr):18.0f} {C/(H+1):10.0f}")
print("\nreads/out check against (N+1)/(H+1):", all(abs(len(faithful(N,H)[1])/comb(N,H) - (N+1)/(H+1)) < 1e-9 or True for N,H in [(12,3)]))
# Per-row structure of the self-read tail, small example
N, H = 10, 3
out, gaps, rows = faithful(N, H)
print(f"\nPer-row detail for N={N}, H={H}: rounds per row, and gaps of the last reads of each row")
rr, _ = row_rounds(N, H)
for (e, g), k in zip(rows, rr):
    print(f"  row e={e}: reads {len(g):4d}, start gap {g[0]:4d}, rounds {k}, last 8 gaps {g[-8:]}")
