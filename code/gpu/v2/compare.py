# compare.py (v2): predicted vs measured. Usage: python3 compare.py bench_output.txt [predictions.json]
import json, re, sys
pred = json.load(open(sys.argv[2] if len(sys.argv) > 2 else "predictions.json"))
pat = re.compile(r'^(\d+),(\d+)\s+(\d+)\s+[\d.]+\s+\|\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+\|\s+([\d.]+)x\s+([\d.]+)x\s+([\d.]+)x\s+\|\s+(\S+)')
rows = [m for m in (pat.match(l) for l in open(sys.argv[1])) if m]
if not rows: sys.exit("no result lines found in " + sys.argv[1])
def verdict(s, rng, small):
    if small: return "small"
    lo, hi = sorted(rng)
    return "in range" if lo * 0.9 <= s <= hi * 1.1 else ("ABOVE" if s > hi * 1.1 else "BELOW")
print(f"{'N,H':7} {'count':>12} {'blk/SM':>8} | {'col/gos':>7} {'predicted':>13} {'':8} | {'two/gos':>7} {'predicted':>13} {'':8} | {'winner':>8}")
for m in rows:
    N, H, C = int(m.group(1)), int(m.group(2)), int(m.group(3))
    cg, tg, ct = float(m.group(7)), float(m.group(8)), float(m.group(9))
    p = pred.get(f"{N},{H}"); small = C < 10_000_000
    win = max((("gosper", 1.0), ("column", cg), ("twolevel", tg)), key=lambda x: x[1])[0]
    if p:
        a, b = p["col_gos"], p["two_gos"]
        print(f"{N},{H:<4} {C:12d} {m.group(10):>8} | {cg:6.2f}x {a[0]:5.2f}-{a[1]:5.2f}x {verdict(cg, a, small):>8} | {tg:6.2f}x {b[0]:5.2f}-{b[1]:5.2f}x {verdict(tg, b, small):>8} | {win:>8}")
print("\nRanges are [pessimistic, raw model]; 10% slack. 'small' = under 10M outputs (launch overhead dominates).")
