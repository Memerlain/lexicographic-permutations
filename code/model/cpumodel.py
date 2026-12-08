import numpy as np
from math import comb
F = 2.80                       # GHz, measured
G_ITER = 24.0                  # llvm-mca: Gosper consume, cycles per 32 outputs
TILE_LO, TILE_HI = 36.0, 57.0  # llvm-mca: tile Gosper+store, cycles per 64 b (throughput bound .. as-scheduled)
ROW = {'masked (as measured)': 2.41, 'unmasked, broadcast': 1.35, 'unmasked, doubling': 1.00}  # cycles per row-iteration of 8 lanes
CHUNK = 3.0                    # cycles per 8-b chunk: masked load, scalar lzcnt, loop entry (estimate)
T = 2048
UNRANK = {(64,3):161.8,(64,4):227.2,(40,5):236.8,(36,6):271.6,(30,8):318.6,(20,10):326.9,(24,12):400.7,(28,14):470.2,(30,25):314.4,(40,35):361.7}
MEAS_G = {(64,3):.307,(64,4):.286,(40,5):.265,(36,6):.270,(30,8):.268,(20,10):.268,(24,12):.271,(28,14):.276,(30,25):.275,(40,35):.276}
MEAS_C = {(64,3):.279,(64,4):.259,(40,5):.262,(36,6):.368,(30,8):.566,(20,10):1.037,(24,12):1.151,(28,14):1.226,(30,25):1.786,(40,35):2.171}
def row_iters(N,H):
    Cb = comb(N-1,H-1)
    bounds = np.array([comb(m,H-1) for m in range(H-2,N)], dtype=np.float64)
    ranks = np.arange(0, Cb, 8, dtype=np.float64)               # first b of each 8-chunk
    msb = np.searchsorted(bounds, ranks, side='right') - 1 + (H-2)
    return float(np.sum((N-1) - msb)), len(ranks)
print(f"{'N,H':7} | {'Gosper ns/elem':>15} {'meas':>6} | {'column ns/elem pred':>20} {'meas':>6} | {'speedup pred':>12} {'meas':>6} | {'share of column time: unrank/tile/rows':>38}")
rows=[]
for (N,H),u in UNRANK.items():
    C, Cb = comb(N,H), comb(N-1,H-1)
    R, nch = row_iters(N,H)
    tiles = -(-Cb//T)
    g = G_ITER/32*C
    def col(tile, row):
        un = tiles*32*u; tg = Cb/64*tile; rw = R*row; ch = nch*CHUNK
        return un+tg+rw+ch, (un, tg, rw+ch)
    lo,_ = col(TILE_LO, ROW['masked (as measured)']); hi,parts = col(TILE_HI, ROW['masked (as measured)'])
    gp = g/C/F; clo, chi = lo/C/F, hi/C/F; mid=(clo+chi)/2
    tot=sum(parts)
    print(f"{N},{H:<4} | {gp:15.3f} {MEAS_G[(N,H)]:6.3f} | {clo:9.3f} .. {chi:7.3f} {MEAS_C[(N,H)]:6.3f} | {gp/chi:5.2f}..{gp/clo:4.2f}x {MEAS_G[(N,H)]/MEAS_C[(N,H)]:5.2f}x | {parts[0]/tot:9.0%} {parts[1]/tot:9.0%} {parts[2]/tot:9.0%}")
    rows.append((N,H,C,Cb,R,nch,tiles,u,g))
print("\nPredicted ns/elem for optimized column kernels (tile cost at the as-scheduled bound):")
print(f"{'N,H':7} | {'Gosper':>7} | {'as measured':>11} {'(a) unmasked rows':>17} {'(b) +doubling':>13} {'(c) +1 seed/tile':>16} | {'best speedup':>12}")
for N,H,C,Cb,R,nch,tiles,u,g in rows:
    gp=g/C/F
    def c(row, seeds): return (tiles*seeds*u + Cb/64*TILE_HI + R*row + nch*CHUNK)/C/F
    a=c(ROW['masked (as measured)'],32); b=c(ROW['unmasked, broadcast'],32); d=c(ROW['unmasked, doubling'],32); e=c(ROW['unmasked, doubling'],1)
    print(f"{N},{H:<4} | {gp:7.3f} | {a:11.3f} {b:17.3f} {d:13.3f} {e:16.3f} | {gp/e:11.2f}x")
