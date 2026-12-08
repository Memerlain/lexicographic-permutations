# compare.py: predicted vs measured speedup. Usage: python3 compare.py bench_output.txt [predictions.json]
import json, re, sys
pred = json.load(open(sys.argv[2] if len(sys.argv) > 2 else "predictions.json"))
rows = []
for line in open(sys.argv[1]):
    m = re.match(r'^(\d+),(\d+)\s+(\d+)\s+[\d.]+\s+\|\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+\|\s+([\d.]+)x', line)
    if m:
        N, H, C = int(m.group(1)), int(m.group(2)), int(m.group(3))
        rows.append((N, H, C, float(m.group(4)), float(m.group(6)), float(m.group(7))))
if not rows: sys.exit("no result lines found in " + sys.argv[1])
print(f"{'N,H':7} {'count':>12} | {'gosper ps':>9} {'column ps':>9} | {'measured':>8} {'model':>7} {'calibrated':>10} | note")
for N, H, C, g, c, s in rows:
    p = pred.get(f"{N},{H}")
    note = "too small to trust (launch overhead)" if C < 10_000_000 else ""
    if p:
        lo, hi = sorted((p["calibrated"], p["model"]))
        if not note: note = "within predicted range" if lo * 0.9 <= s <= hi * 1.1 else ("better than model" if s > hi * 1.1 else "worse than calibrated model")
        print(f"{N},{H:<4} {C:12d} | {g:9.2f} {c:9.2f} | {s:7.2f}x {p['model']:6.2f}x {p['calibrated']:9.2f}x | {note}")
    else:
        print(f"{N},{H:<4} {C:12d} | {g:9.2f} {c:9.2f} | {s:7.2f}x {'-':>7} {'-':>10} | no prediction")
print("\nPredicted range = [CPU-calibrated, model], with 10% slack. Speedup = gosper time / column time.")
