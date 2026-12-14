"""Lateral (x) motion of the gold strip circled in this_part_sways.png (frame px ~ (837,599) in MVI_0020_30x.mp4).
Measures, per frame, the x-centroid and the left/right edges of the yellow strip in a band of rows below the waterline
(the circled part), the same strip above the waterline (optical control: same object, no water in front), the black
muscle's left edge on the same rows, and the blue reference-electrode x (static control under water).
Runs on both the 30x file (1 frame = 1.001 s) and the 500x loop5 file the user watches (1 frame = 16.7 s, 5 loops)."""
import cv2, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
OUT = Path("mvi0020_motion"); SCR = "/private/tmp/claude-501/-Users-yitong-Documents-GitHub-chicken-necrobots/234c2aa4-5735-47a3-8ea1-1c12c79f662e/scratchpad"

def yellow(fr):  # yellowness map: high R,G, low B
    b, g, r = [fr[..., i].astype(float) for i in range(3)]
    return np.clip((r + g) / 2 - b - 40, 0, None)

def strip_x(fr, rows, x0=760, x1=920):
    """x-centroid and 20%-level edges of the yellow strip within [x0,x1) on the given rows."""
    y = yellow(fr)[rows[0]:rows[1], x0:x1].mean(0); xs = np.arange(x0, x1)
    if y.sum() < 1: return np.nan, np.nan, np.nan
    cx = (y * xs).sum() / y.sum(); lvl = 0.2 * y.max(); on = np.where(y > lvl)[0]
    return cx, xs[on[0]], xs[on[-1]]

def dark_edge(fr, rows, x0=700, x1=800):
    """left edge of the black muscle (first x where grey < half-way between bg and black)."""
    g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)[rows[0]:rows[1], x0:x1].astype(float).mean(0)
    lvl = (g[:10].mean() + g[-10:].mean()) / 2; k = np.where(g < lvl)[0]
    if len(k) == 0: return np.nan
    i = k[0]; return x0 + i - 1 + (g[i - 1] - lvl) / (g[i - 1] - g[i]) if i > 0 else x0

def blue_x(fr, rows=(820, 860), x0=1100, x1=1190):
    b, g, r = [fr[rows[0]:rows[1], x0:x1, i].astype(float).mean(0) for i in range(3)]
    w = np.clip(b - (r + g) / 2 - 20, 0, None); xs = np.arange(x0, x1)
    return (w * xs).sum() / w.sum() if w.sum() > 0 else np.nan

def run(path, spf, label):
    c = cv2.VideoCapture(path); rec = []; kymo = []; i = 0
    while True:
        ok, fr = c.read()
        if not ok: break
        cb, lb, rb = strip_x(fr, (585, 615))      # circled part, below water
        ca, la, ra = strip_x(fr, (470, 500), 780, 900)  # same strip above water
        rec.append(dict(frame=i, t_s=i * spf, strip_below_cx=cb, strip_below_left=lb, strip_below_right=rb,
                        strip_above_cx=ca, muscle_left_edge=dark_edge(fr, (585, 615)), blue_electrode_x=blue_x(fr)))
        kymo.append(fr[599, 700:950].copy()); i += 1
    D = pd.DataFrame(rec); D.to_csv(OUT / f"lateral_{label}.csv", index=False)
    return D, np.array(kymo)

D30, K30 = run("MVI_0020_30x.mp4", 30 / (30000 / 1001), "30x")
D500, K500 = run("good-stuff--MVI_0020_500x_loop5.mp4", 500 / (30000 / 1001), "500x_loop5")

# ---- numbers
for lab, D in (("30x", D30), ("500x loop5", D500)):
    print(f"\n== {lab}: {len(D)} frames")
    for col in ["strip_below_cx", "strip_below_left", "strip_below_right", "strip_above_cx", "muscle_left_edge", "blue_electrode_x"]:
        s = D[col].dropna(); d = s - s.iloc[:5].mean()
        print(f"  {col:20s} start {s.iloc[:5].mean():7.2f}  end {s.iloc[-5:].mean():7.2f}  net {d.iloc[-5:].mean():+6.2f} px  "
              f"frame-to-frame sd {s.diff().std():.2f} px  range {s.max()-s.min():.2f} px")
# periodicity of the circled strip (30x): detrend with a 200 s running median, then periodogram
s = D30.strip_below_cx.interpolate().values; t = D30.t_s.values
trend = pd.Series(s).rolling(201, center=True, min_periods=50).median().values; r = s - trend
f = np.fft.rfftfreq(len(r), d=t[1] - t[0]); P = np.abs(np.fft.rfft(r - np.nanmean(r))) ** 2
k = (f > 1 / 1443) & (f < 0.1); fk, Pk = f[k], P[k]; top = np.argsort(Pk)[-5:][::-1]
print("\nstrongest periods in the detrended circled-strip x (30x):", [(round(1 / fk[j]), round(Pk[j] / Pk.sum() * 100, 1)) for j in top], "% of power")
print("rms of detrended x:", np.nanstd(r).round(2), "px; rms of frame-to-frame diff:", np.nanstd(np.diff(s)).round(2), "px")
# ---- figure
fig, ax = plt.subplots(4, 1, figsize=(11, 12), gridspec_kw=dict(height_ratios=[1.6, 1.6, 1, 1]))
ax[0].imshow(K30[:, :, ::-1], aspect="auto", extent=[700, 950, t[-1] / 60, 0]); ax[0].set_title("Kymograph, 30x file: row y = 599 (through the circled strip), x = 700-950, every frame (1 s) stacked downwards", fontsize=10)
ax[0].set_ylabel("real time (min)"); ax[0].set_xlabel("x (px)"); ax[0].axvline(D30.strip_below_cx.iloc[0], color="r", lw=0.6, ls="--")
tt = D500.t_s.values / 60
ax[1].imshow(K500[:, :, ::-1], aspect="auto", extent=[700, 950, len(K500), 0]); ax[1].set_title("Kymograph, 500x loop5 file (what you watch): same row, every frame (16.7 s) stacked; 5 loops of 87 frames", fontsize=10)
for L in range(1, 5): ax[1].axhline(L * len(K500) / 5, color="w", lw=0.6, ls=":")
ax[1].set_ylabel("frame"); ax[1].set_xlabel("x (px)"); ax[1].axvline(D500.strip_below_cx.iloc[0], color="r", lw=0.6, ls="--")
for col, lab, c in [("strip_below_cx", "circled strip (below water), x-centroid", "#d4a017"), ("strip_below_left", "its left edge", "#b07d00"), ("strip_below_right", "its right edge", "#8a5a00"),
                    ("strip_above_cx", "same strip above water (optical control)", "#4c8c2b"), ("muscle_left_edge", "black muscle left edge, same rows", "k"), ("blue_electrode_x", "blue electrode x (static control)", "#2a78d6")]:
    d = D30[col] - D30[col].iloc[:5].mean(); ax[2].plot(t / 60, d, lw=0.8, color=c, label=lab)
ax[2].set_ylabel("x shift from t = 0 (px)"); ax[2].set_xlabel("real time (min)"); ax[2].legend(fontsize=7.5, ncol=2, loc="upper left"); ax[2].grid(alpha=.3); ax[2].set_title("30x file: lateral position of each feature, every frame", fontsize=10)
for ph in (0, 400):
    cv = 4 * np.abs(((t + ph) / 1600) % 1 - 0.5) - 1; ax[2].plot(t / 60, cv * 3, lw=0.8, ls=":", color="grey", alpha=.7)
ax[2].text(0.99, 0.04, "dotted grey: shape a 2.5 mV/s +-1 V CV would impose (period 1600 s, two phases), scaled to +-3 px", transform=ax[2].transAxes, ha="right", fontsize=7.5, color="grey")
d = D500.strip_below_cx - D500.strip_below_cx.iloc[:3].mean(); ax[3].plot(D500.frame, d, ".-", lw=0.8, ms=3, color="#d4a017", label="circled strip x-centroid, 500x loop5 file")
d2 = D500.blue_electrode_x - D500.blue_electrode_x.iloc[:3].mean(); ax[3].plot(D500.frame, d2, ".-", lw=0.8, ms=3, color="#2a78d6", label="blue electrode x, same file")
for L in range(1, 5): ax[3].axvline(L * len(K500) / 5, color="grey", lw=0.6, ls=":")
ax[3].set_ylabel("x shift (px)"); ax[3].set_xlabel("frame of the 500x loop5 file (vertical dotted = loop restarts)"); ax[3].legend(fontsize=8); ax[3].grid(alpha=.3)
fig.tight_layout(); fig.savefig(OUT / "lateral_sway.png", dpi=130); print("saved", OUT / "lateral_sway.png")
# zoomed crop strip around the circle for 0, 5, 12, 24 min
c = cv2.VideoCapture("MVI_0020_30x.mp4"); fr = []
for m in (0, 5, 12, 24):
    c.set(cv2.CAP_PROP_POS_FRAMES, min(int(m * 60 / (30 / (30000 / 1001))), 1442)); ok, f = c.read(); im = f[520:680, 740:940].copy()
    cv2.putText(im, f"{m} min", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2); fr.append(im)
mont = np.hstack(fr); mont = cv2.resize(mont, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST); cv2.imwrite(str(OUT / "circled_strip_0_5_12_24min.jpg"), mont, [cv2.IMWRITE_JPEG_QUALITY, 92])
