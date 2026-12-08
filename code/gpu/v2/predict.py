# predict.py (v2): instruction-count model for the consume-mode GPU benchmark.
# Usage: python3 predict.py probe.sass  [num_SMs  clock_GHz]
# Reads the SASS of probe.cu, counts instructions per loop iteration, and predicts
# per-element costs for bench_gpu.cu's default grid. Prints a table and writes
# predictions.json. Run it BEFORE bench_gpu so the comparison is a real test.
import json, re, sys
from math import comb
import numpy as np

GRID = [(64,3),(64,4),(64,5),(64,6),(64,7),(64,8),(48,6),(40,8),(32,8),(32,16),(36,30)]
L, LB, LH, LO_BUDGET = 1024, 64, 16, 1024   # bench_gpu v2 defaults
UNRANK_T4 = 1.5          # v1 T4 runs: unranking measured ~1.5x costlier than the estimate below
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
                if any(re.search(r'\b(STS|LDG)\b', b) for b in body): continue   # table-copy loop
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

def plan_twolevel(N, H, budget=LO_BUDGET):
    """Same choice as gw::plan_twolevel: largest k whose low tables fit the budget."""
    for k in range(N - 1, 0, -1):
        segs = [(w, H - w) for w in range(0, H + 1) if 0 <= H - w <= k and w <= N - k]
        if sum(comb(k, lw) for _, lw in segs) <= budget:
            return k, N - k, segs
    return 1, N - 1, [(w, H - w) for w in range(0, H + 1) if 0 <= H - w <= 1 and w <= N - 1]

def main():
    sass = open(sys.argv[1]).read()
    sms = int(sys.argv[2]) if len(sys.argv) > 2 else None
    ghz = float(sys.argv[3]) if len(sys.argv) > 3 else None
    res = loops(sass)
    g_n, g_f = pick(res, 'p_gosper'); i_n, i_f = pick(res, 'p_col_inner'); o_n, o_f = pick(res, 'p_col_outer')
    t_n, t_f = pick(res, 'p_two_inner')
    G = g_n + (FLO_W - 1) * g_f; IN = i_n + (FLO_W - 1) * i_f; OUT = o_n + (FLO_W - 1) * o_f; TIN = t_n + (FLO_W - 1) * t_f
    print(f"SASS per iteration: gosper {g_n} (FLO {g_f}), column inner {i_n}, column per-b {o_n} (FLO {o_f}), two-level inner {t_n}")
    print(f"chunk sizes: L = {L}, Lb = {LB}, Lh = {LH}; low-table budget {LO_BUDGET} words\n")
    lanes = (sms * 64 * ghz * 1e9) if sms and ghz else None
    hdr = f"{'N,H':7} {'N/H':>5} | {'gosper':>7} {'column':>7} {'twolvl':>7} | {'col/gos':>8} {'two/gos':>8} {'col/two':>8} | unrank x{UNRANK_T4}: {'col/gos':>7} {'two/gos':>7}"
    print(hdr)
    out = {}
    for N, H in GRID:
        def costs(uf):
            U = lambda n, h: uf * unrank_cost(n, h)
            g = G + U(N, H) / L
            c = IN / eta(N, H, LB) + (OUT + U(N - 1, H - 1) / LB) * H / N
            k, m, segs = plan_twolevel(N, H)
            C = comb(N, H)
            nhi = sum(comb(m, w) for w, _ in segs)
            per_hi = G + sum(comb(m, w) * U(m, w) for w, _ in segs) / max(nhi, 1) / LH
            t = TIN + per_hi * nhi / C
            return g, c, t
        g, c, t = costs(1.0); g2, c2, t2 = costs(UNRANK_T4)
        print(f"{N},{H:<4} {N/H:5.1f} | {g:7.1f} {c:7.1f} {t:7.1f} | {g/c:7.2f}x {g/t:7.2f}x {t/c:7.2f}x | {'':10}{g2/c2:6.2f}x {g2/t2:6.2f}x")
        out[f"{N},{H}"] = {"col_gos": [g2/c2/CPU_CORRECTION, g/c], "two_gos": [g2/t2/CPU_CORRECTION, g/t]}
    json.dump(out, open("predictions.json", "w"), indent=1)
    print("\nunits: integer-pipe instructions per output element (FLO weighted x4); lower is better.")
    print("All SASS instructions weighted 1, including the two-level loop's broadcast LDS and two")
    print("uniform-datapath UIADD3 (which run off the main integer pipe): two-level is modeled pessimistically.")
    print("predictions.json stores a range per ratio: [unrank x1.5 and CPU correction 1/1.45, raw model].")
    print("Wrote predictions.json")

if __name__ == "__main__":
    main()
