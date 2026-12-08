# predict.py: instruction-count model for the consume-mode GPU benchmark.
# Usage: python3 predict.py probe.sass  [num_SMs  clock_GHz]
# Reads the SASS of probe.cu, counts instructions per loop iteration, and predicts
# per-element costs for bench_gpu.cu's default grid. Prints a table and writes
# predictions.json. Run it BEFORE bench_gpu so the comparison is a real test.
import json, re, sys
from math import comb
import numpy as np

GRID = [(64,3),(64,4),(64,5),(64,6),(64,7),(64,8),(48,6),(40,8),(32,8),(32,16),(36,30)]
L, LB = 256, 16          # bench_gpu defaults
FLO_W = 4                # assumption: FLO at 1/4 the rate of IADD3/LOP3/SHF/IMAD
CPU_CORRECTION = 1.45    # the CPU validation found column kernels ~1.4-1.5x slower than modeled

def loops(sass):
    """Return {function_name: (instr_count, flo_count)} for the innermost backward loop of each probe."""
    res = {}
    for f in re.split(r'\n\s*Function : ', sass)[1:]:
        name = f.split('\n')[0].strip()
        ins = [(int(m.group(1), 16), m.group(2).strip()) for m in re.finditer(r'/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;', f)]
        best = None
        for a, s in ins:
            m = re.search(r'BRA\s+(?:`?\(?\.?L?_?x?_?)?0x([0-9a-f]+)', s)
            if m and int(m.group(1), 16) < a:
                t = int(m.group(1), 16)
                body = [x for _, x in ins if t <= _ <= a]
                if best is None or len(body) < len(best): best = body
        if best:
            res[name] = (len(best), sum(1 for b in best if re.search(r'\bFLO\b', b)))
    return res

def pick(res, key):
    for k, v in res.items():
        if key in k: return v
    raise SystemExit(f"probe loop {key} not found in SASS; functions seen: {list(res)}")

def unrank_cost(N, H): return 13 * (N - H) + 30 * H      # from sm_80 SASS; worst lane of a warp

def eta(N, H, Lb):
    Cb, C = comb(N-1, H-1), comb(N, H)
    bounds = np.array([comb(m, H-1) for m in range(H-2, N)], dtype=np.float64)
    nw = (Cb + 32*Lb - 1) // (32*Lb); tot = 0.0
    for s in range(Lb):
        r = np.arange(nw, dtype=np.float64) * 32 * Lb + s
        r = r[r < Cb]
        m = np.searchsorted(bounds, r, side='right') - 1 + (H - 2)
        tot += float(np.sum((N - 1) - m))
    return C / (32 * tot)

def main():
    sass = open(sys.argv[1]).read()
    sms = int(sys.argv[2]) if len(sys.argv) > 2 else None
    ghz = float(sys.argv[3]) if len(sys.argv) > 3 else None
    res = loops(sass)
    g_n, g_f = pick(res, 'p_gosper'); i_n, i_f = pick(res, 'p_col_inner'); o_n, o_f = pick(res, 'p_col_outer')
    G = g_n + (FLO_W - 1) * g_f; IN = i_n + (FLO_W - 1) * i_f; OUT = o_n + (FLO_W - 1) * o_f
    print(f"SASS per iteration: gosper {g_n} (FLO {g_f}), column inner {i_n} (FLO {i_f}), column per-b {o_n} (FLO {o_f})")
    lanes = (sms * 64 * ghz * 1e9) if sms and ghz else None
    print(f"\n{'N,H':7} {'N/H':>5} | {'gosper':>7} {'column':>7} {'eta':>5} | {'speedup: model':>14} {'CPU-calibrated':>14}" + (f" | {'ps/elem gos':>11} {'col':>6}" if lanes else ""))
    out = {}
    for N, H in GRID:
        g = G + unrank_cost(N, H) / L
        e = eta(N, H, LB)
        c = IN / e + (OUT + unrank_cost(N-1, H-1) / LB) * H / N
        s_model, s_cal = g / c, g / (c * CPU_CORRECTION)
        line = f"{N},{H:<4} {N/H:5.1f} | {g:7.1f} {c:7.1f} {e:5.2f} | {s_model:13.2f}x {s_cal:13.2f}x"
        if lanes: line += f" | {g/lanes*1e12:11.2f} {c/lanes*1e12:6.2f}"
        print(line)
        out[f"{N},{H}"] = {"model": s_model, "calibrated": s_cal}
    json.dump(out, open("predictions.json", "w"), indent=1)
    print("\nunits: integer-pipe instructions per output element (FLO weighted x4); lower is better.")
    print("'CPU-calibrated' applies the 1.45x optimism the CPU test found to the column kernel only.")
    print("Wrote predictions.json")

if __name__ == "__main__":
    main()
