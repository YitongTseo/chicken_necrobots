"""Edge-based motion measurement for MVI_0020 (follows mvi0020_motion_tracking.py; raw-pixel version, no templates).
 - wing tip: along row y=665, the x where the smoothed intensity crosses the mid-level between the dark tip band and the water to
   its right (the tip's right edge), per frame, sub-pixel by linear interpolation
 - black muscle (PPy-infused upper arm, 'bicep' side): along column x=820, the y of the bright reflection line at its upper edge
   (intensity-weighted centroid of the brightest 12 px band)
 - blue reference-electrode tip (should be still): along column x=1140, the y of the dark band (centroid of the darkest band)
Each fitted with x(t) = x_inf + A exp(-t/tau) and compared with the triangle wave a 2.5 mV/s CV over +-1 V would impose
(period 1600 s). Output: mvi0020_motion/motion_summary.png, motion_edges.csv."""
import cv2, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.ndimage import uniform_filter1d
FR = 30 / (30000 / 1001); c = cv2.VideoCapture("MVI_0020_30x.mp4"); rows = []; k = 0
while True:
    ok, f = c.read()
    if not ok: break
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(float)
    # wing tip right edge
    r = uniform_filter1d(g[663:668].mean(axis=0)[1150:1260], 5); lo, hi = r[:40].min(), r[60:].max(); mid = (lo + hi) / 2
    i = np.argmax(r[30:] > mid) + 30; xt = 1150 + i - 1 + (mid - r[i - 1]) / (r[i] - r[i - 1])
    # black muscle upper edge: bright line
    col = uniform_filter1d(g[560:640, 818:823].mean(axis=1), 3); j = np.argmax(col); w = slice(max(j - 6, 0), j + 7); yy = np.arange(560, 640)[w]; wt = col[w] - col[w].min(); ym = (yy * wt).sum() / wt.sum()
    # blue electrode dark band
    col2 = uniform_filter1d(g[800:880, 1138:1143].mean(axis=1), 3); j2 = np.argmin(col2); w2 = slice(max(j2 - 6, 0), j2 + 7); yy2 = np.arange(800, 880)[w2]; wt2 = col2[w2].max() - col2[w2]; ye = (yy2 * wt2).sum() / wt2.sum()
    rows.append(dict(frame=k, t_s=k * FR, tip_x=xt, muscle_y=ym, electrode_y=ye)); k += 1
D = pd.DataFrame(rows); D.to_csv("mvi0020_motion/motion_edges.csv", index=False); t = D.t_s.values
def ex(t, a, tau, b): return b + a * np.exp(-t / tau)
fits = {}
for col in ("tip_x", "muscle_y", "electrode_y"):
    y = D[col].values - D[col].values[:5].mean(); p, _ = curve_fit(ex, t, y, p0=(y[-1], 300, y[-1]), maxfev=20000); fits[col] = p
    print(f"{col}: total change {y[-1]:+.1f} px; exp fit amplitude {-p[0]:+.1f} px, tau {p[1]:.0f} s; change in first 5 min {y[(t > 290) & (t < 310)].mean():+.1f} px, 5-24 min {y[-20:].mean() - y[(t > 290) & (t < 310)].mean():+.1f} px")
fig, ax = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
for a, (col, lab, sgn) in zip(ax, (("tip_x", "wing tip, horizontal position (+ = right)", 1), ("muscle_y", "black PPy muscle, upper edge, vertical position (+ = up)", -1), ("electrode_y", "blue reference-electrode tip, vertical (control, should be still)", -1))):
    y = sgn * (D[col].values - D[col].values[:5].mean()); p = fits[col]
    a.plot(t / 60, y, lw=0.8, color="#2a78d6", label="measured from the raw frames (1 point per real second)")
    a.plot(t / 60, sgn * ex(t, *p), color="k", lw=1.2, ls="--", label=f"one-way settling fit: {abs(p[0]):.1f} px with time constant {p[1]:.0f} s")
    a.set_ylabel("px"); a.set_title(lab, loc="left", fontsize=10); a.grid(alpha=0.3); a.legend(fontsize=8, loc="lower right" if sgn * p[0] > 0 else "upper right")
# what a 2.5 mV/s CV would impose: triangle, period 1600 s, unknown phase -> draw two phases scaled to the tip's total change
amp = abs(fits["tip_x"][0]); tri = lambda tt, ph: amp * (2 * np.abs(((tt + ph) / 1600) % 1 - 0.5) - 0.5) * 2
for ph, ls in ((0, ":"), (400, "-.")):
    ax[0].plot(t / 60, tri(t, ph) - tri(0, ph), color="#eb6834", lw=1, ls=ls, label=f"shape a 2.5 mV/s CV (±1 V, period 1600 s) would give, phase {ph} s" if ph == 0 else None)
ax[0].legend(fontsize=8, loc="lower left"); ax[-1].set_xlabel("real time since the start of MVI_0020 (min); 24.1 min total")
fig.suptitle("MVI_0020 (2026-10-07): is the wing moving? Edge positions read from the raw frames. All motion is one-way and mostly in the first 5 min; a CV would reverse every 800 s.", fontsize=10)
fig.tight_layout(); fig.savefig("mvi0020_motion/motion_summary.png", dpi=140); print("wrote")
