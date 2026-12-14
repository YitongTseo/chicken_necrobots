"""Motion analysis of MVI_0020 (quail wing in the beaker, filmed 2026-10-07 ~17:00-17:22 NZDT, 24 min real time).
Source: MVI_0020_30x.mp4 (1443 frames, 30x speed-up -> 1 frame = 30/29.97 = 1.001 s real). Camera checked static (< 1 px drift).
Method: normalised cross-correlation template tracking (41 px templates from frame 0, +-30 px search, parabolic sub-pixel peak)
of points on the wing and of static references (blue tip of the reference electrode, beaker rim, black clip); the mean of the
static references is subtracted from every wing point so refraction / lighting drift common to the beaker cancels.
Outputs in mvi0020_motion/: tracks.csv, tracks.png, points.jpg (where the points are), spectrum.png."""
import cv2, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
OUT = Path("mvi0020_motion"); FPS_REAL = 30 / (30000 / 1001)        # s of real time per frame of the 30x file
PTS = {"wing tip": (1190, 665), "forearm mid": (1020, 680), "black muscle, lower edge": (790, 720), "black muscle, upper": (820, 600), "black loop behind, right": (1140, 600),
       "REF blue electrode tip": (1140, 840), "REF beaker rim": (1220, 262), "REF black clip": (850, 430)}
T = 20; W = 30
c = cv2.VideoCapture("MVI_0020_30x.mp4"); _, f0 = c.read(); g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
tpl = {k: g0[y - T:y + T + 1, x - T:x + T + 1].copy() for k, (x, y) in PTS.items()}
im = f0.copy()
for k, (x, y) in PTS.items():
    col = (60, 60, 230) if k.startswith("REF") else (40, 200, 40); cv2.rectangle(im, (x - T, y - T), (x + T, y + T), col, 2); cv2.putText(im, k, (x + T + 4, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
cv2.imwrite(str(OUT / "points.jpg"), im[150:950, 560:1420], [cv2.IMWRITE_JPEG_QUALITY, 90])
def track(g, k):
    x, y = PTS[k]; roi = g[y - T - W:y + T + W + 1, x - T - W:x + T + W + 1]; r = cv2.matchTemplate(roi, tpl[k], cv2.TM_CCOEFF_NORMED)
    j, i = np.unravel_index(np.argmax(r), r.shape); dx = dy = 0.0
    if 0 < i < r.shape[1] - 1: a, b, c_ = r[j, i - 1], r[j, i], r[j, i + 1]; dx = 0.5 * (a - c_) / (a - 2 * b + c_) if (a - 2 * b + c_) != 0 else 0
    if 0 < j < r.shape[0] - 1: a, b, c_ = r[j - 1, i], r[j, i], r[j + 1, i]; dy = 0.5 * (a - c_) / (a - 2 * b + c_) if (a - 2 * b + c_) != 0 else 0
    return i - W + dx, j - W + dy, r[j, i]
rows = [dict(frame=0, t_s=0.0, **{f"{k}_{a}": 0.0 for k in PTS for a in ("dx", "dy")}, **{f"{k}_ncc": 1.0 for k in PTS})]
n = 0
while True:
    ok, f = c.read()
    if not ok: break
    n += 1; g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY); row = dict(frame=n, t_s=n * FPS_REAL)
    for k in PTS: dx, dy, nc = track(g, k); row[f"{k}_dx"] = dx; row[f"{k}_dy"] = dy; row[f"{k}_ncc"] = nc
    rows.append(row)
D = pd.DataFrame(rows); refs = [k for k in PTS if k.startswith("REF")]; wing = [k for k in PTS if not k.startswith("REF")]
for a in ("dx", "dy"):
    D[f"REF mean_{a}"] = D[[f"{k}_{a}" for k in refs]].mean(axis=1)
    for k in wing: D[f"{k}_{a}_corr"] = D[f"{k}_{a}"] - D[f"REF mean_{a}"]
D.to_csv(OUT / "tracks.csv", index=False)
print("frames", n, "real s", round(n * FPS_REAL)); print("min NCC per point:", {k: round(D[f"{k}_ncc"].min(), 2) for k in PTS})
print("ref spread (px, sd):", {k: (round(D[f"{k}_dx"].std(), 2), round(D[f"{k}_dy"].std(), 2)) for k in refs})
for k in wing: print(f"{k}: dx range {D[k+'_dx_corr'].min():.1f}..{D[k+'_dx_corr'].max():.1f}, dy range {D[k+'_dy_corr'].min():.1f}..{D[k+'_dy_corr'].max():.1f} px (corrected)")
fig, ax = plt.subplots(len(wing) + 1, 1, figsize=(14, 2.3 * (len(wing) + 1)), sharex=True)
for a, k in zip(ax, wing):
    a.plot(D.t_s / 60, D[f"{k}_dx_corr"], lw=0.9, label="horizontal (+ = right)"); a.plot(D.t_s / 60, -D[f"{k}_dy_corr"], lw=0.9, label="vertical (+ = up)"); a.set_ylabel("px"); a.set_title(k, loc="left", fontsize=9); a.grid(alpha=0.3)
ax[0].legend(fontsize=8, ncol=2)
for k in refs: ax[-1].plot(D.t_s / 60, D[f"{k}_dx"], lw=0.7, label=f"{k} dx"); ax[-1].plot(D.t_s / 60, -D[f"{k}_dy"], lw=0.7, ls="--", label=f"{k} dy")
ax[-1].set_title("static references, raw (should be flat)", loc="left", fontsize=9); ax[-1].legend(fontsize=7, ncol=3); ax[-1].set_xlabel("real time (min); 1920 px = full frame width"); ax[-1].grid(alpha=0.3)
fig.suptitle("MVI_0020 (2026-10-07): template-tracked displacement of wing features, reference-corrected, vs real time", fontsize=10); fig.tight_layout(); fig.savefig(OUT / "tracks.png", dpi=140)
