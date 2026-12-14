"""Robust fixed-window edges across orange stripe | black strip | gold, rows 585-615, 30x source."""
import cv2, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
OUT = Path("mvi0020_motion"); SPF = 30 / (30000 / 1001); R0, R1 = 585, 615
def cross(v, xs, a, b, lvl, falling):
    seg = v[a:b]; k = np.where(seg < lvl)[0] if falling else np.where(seg > lvl)[0]
    if len(k) == 0: return np.nan
    i = a + k[0]
    return xs[i - 1] + (lvl - v[i - 1]) / (v[i] - v[i - 1])
c = cv2.VideoCapture("MVI_0020_30x.mp4"); rec = []; prof = []
while True:
    ok, fr = c.read()
    if not ok: break
    v = fr[R0:R1, 790:870].astype(float).mean(axis=(0, 2)); xs = np.arange(790, 870); prof.append(v)
    black = v[:15].mean(); orange = v[25:36].max(); gold = v[65:].mean(); gap = v[40:52].min()
    rec.append(dict(orange_left=cross(v, xs, 15, 35, (black + orange) / 2, False),      # black muscle -> orange
                    orange_right=cross(v, xs, 25 + np.argmax(v[25:36]), 55, (orange + gap) / 2, True),  # orange -> black strip
                    gold_left=cross(v, xs, 40, 65, (gap + gold) / 2, False),            # black strip -> gold
                    orange_peak=orange, gap_min=gap, orange_x=xs[25 + np.argmax(v[25:36])]))
D = pd.DataFrame(rec); D["t_s"] = np.arange(len(D)) * SPF; D["black_width"] = D.gold_left - D.orange_right; D["black_centre"] = (D.gold_left + D.orange_right) / 2
D.to_csv(OUT / "black_strip_edges_30x.csv", index=False)
for col in ["orange_left", "orange_right", "gold_left", "black_width", "black_centre"]:
    s = D[col].interpolate().values; med = pd.Series(s).rolling(201, center=True, min_periods=50).median().values; r = s - med
    f = np.fft.rfftfreq(len(r), d=SPF); P = np.abs(np.fft.rfft(r - r.mean())) ** 2; sel = (f > 1 / 1443) & (f < 0.2); top = np.argsort(P[sel])[-3:][::-1]
    print(f"{col:14s} t0 {s[:5].mean():6.1f} | 3min {s[175:185].mean()-s[:5].mean():+5.1f} | 5min {s[295:305].mean()-s[:5].mean():+5.1f} | 8min {s[475:485].mean()-s[:5].mean():+5.1f} | end {s[-5:].mean()-s[:5].mean():+5.1f} px"
          f" | f2f sd {np.diff(s).std():.2f} | rms about median {r.std():.2f} | top periods {[round(1/f[sel][i]) for i in top]} s @ {[round(P[sel][i]/P[sel].sum()*100,1) for i in top]} %")
# when does orange_right move: print 30 s means from 2 to 7 min
s = D.orange_right.values
print("orange->black edge, 30 s means from min 2 to 7:", [round(s[i:i+30].mean() - s[:5].mean(), 1) for i in range(120, 420, 30)])
fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
for col, lab, cc in [("orange_left", "orange stripe, left edge (black muscle -> orange)", "#8b4513"), ("orange_right", "orange stripe, right edge = black strip LEFT edge", "#d2691e"), ("gold_left", "black strip RIGHT edge (black -> gold)", "#d4a017"), ("black_centre", "black strip centre", "k")]:
    ax[0].plot(D.t_s / 60, D[col] - D[col].iloc[:5].mean(), lw=0.8, color=cc, label=lab)
t = D.t_s.values; cv = 4 * np.abs((t / 1600) % 1 - 0.5) - 1; ax[0].plot(t / 60, cv * 2, ls=":", color="grey", lw=0.8, label="shape of a 2.5 mV/s CV (1600 s period), scaled +-2 px")
ax[0].set_ylabel("x shift from t = 0 (px)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3); ax[0].set_title("Rows 585-615 of the 30x source: lateral edges across orange stripe | black strip | gold, every second", fontsize=10)
ax[1].plot(D.t_s / 60, D.black_width, color="k", lw=0.8, label="black strip width (px)"); ax[1].plot(D.t_s / 60, D.gap_min, color="grey", lw=0.8, label="black strip darkness (min brightness, 0-255)")
ax[1].set_xlabel("real time (min)"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(OUT / "black_strip_lateral.png", dpi=130)
