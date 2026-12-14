"""Part 2: sub-pixel edges of the circled gold strip in the 30x source vs the 500x loop5 file, loop-to-loop check,
and a magnified real-time clip of the circled region with fixed reference lines (no loop restart)."""
import cv2, numpy as np, pandas as pd, matplotlib, subprocess
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
OUT = Path("mvi0020_motion"); SPF30 = 30 / (30000 / 1001); SPF500 = 500 / (30000 / 1001)
R0, R1 = 585, 615

def edges(fr):
    """sub-pixel left (dark gap -> gold, brightness) and right (gold -> glass, yellowness) edges of the strip at rows R0:R1."""
    b, g, r = [fr[R0:R1, 760:940, i].astype(float).mean(0) for i in range(3)]
    y = (r + g) / 2 - b; v = (r + g + b) / 3; xs = np.arange(760, 940)
    lvl = (v[72:84].min() + v[95:120].mean()) / 2                      # dark gap at x~832-844 vs gold plateau x~855-880
    i = np.where(v[76:] > lvl)[0][0] + 76; L = xs[i - 1] + (lvl - v[i - 1]) / (v[i] - v[i - 1])
    lvl2 = (y[95:120].mean() + y[-20:].mean()) / 2
    j = np.where(y[100:] < lvl2)[0][0] + 100; Rr = xs[j - 1] + (lvl2 - y[j - 1]) / (y[j] - y[j - 1])
    return L, Rr

def read_all(path):
    c = cv2.VideoCapture(path); F = []
    while True:
        ok, fr = c.read()
        if not ok: break
        F.append(fr)
    return F
F30 = read_all("MVI_0020_30x.mp4"); F500 = read_all("good-stuff--MVI_0020_500x_loop5.mp4")
E30 = np.array([edges(f) for f in F30]); E500 = np.array([edges(f) for f in F500])
t30 = np.arange(len(F30)) * SPF30; n = len(F500) // 5; t500 = np.arange(n) * SPF500
# 30x sampled at the instants of the 500x frames
idx = np.clip(np.round(t500 / SPF30).astype(int), 0, len(F30) - 1); E30s = E30[idx]
print("30x  left edge: net %+.2f px, frame-to-frame sd %.2f px, rms about 200 s running median %.2f px" % (E30[-5:, 0].mean() - E30[:5, 0].mean(), np.diff(E30[:, 0]).std(), (E30[:, 0] - pd.Series(E30[:, 0]).rolling(201, center=True, min_periods=50).median()).std()))
print("30x right edge: net %+.2f px, frame-to-frame sd %.2f px, rms about running median %.2f px" % (E30[-5:, 1].mean() - E30[:5, 1].mean(), np.diff(E30[:, 1]).std(), (E30[:, 1] - pd.Series(E30[:, 1]).rolling(201, center=True, min_periods=50).median()).std()))
for L in range(5):
    e = E500[L * n:(L + 1) * n]
    print(f"loop {L+1}: left net {e[-3:,0].mean()-e[:3,0].mean():+.2f}, right net {e[-3:,1].mean()-e[:3,1].mean():+.2f}; "
          f"frame-to-frame sd left {np.diff(e[:,0]).std():.2f} right {np.diff(e[:,1]).std():.2f}; "
          f"rms(500x - 30x at same instant) left {np.std(e[:,0]-E30s[:,0]):.2f} right {np.std(e[:,1]-E30s[:,1]):.2f} px; "
          f"max |loop - loop1| pixel diff {np.abs(F500[L*n+40].astype(int)-F500[40].astype(int)).max()}")
# jump at each loop restart (what the eye sees at the seam)
print("jump at loop seam (last frame -> first frame): left %+.2f px, right %+.2f px; drift within a loop: left %+.2f, right %+.2f px over 2.9 s of viewing"
      % (E500[0, 0] - E500[n - 1, 0], E500[0, 1] - E500[n - 1, 1], E500[n - 1, 0] - E500[0, 0], E500[n - 1, 1] - E500[0, 1]))
# periodogram of 500x within-loop edges after removing the 30x-sampled trend
res = E500[:n] - E30s; f = np.fft.rfftfreq(n, d=SPF500)
for k, nm in enumerate(["left", "right"]):
    P = np.abs(np.fft.rfft(res[:, k] - res[:, k].mean())) ** 2; j = np.argsort(P[1:])[-3:][::-1] + 1
    print(f"500x-minus-30x residual, {nm} edge: top periods {[round(1/f[i]) for i in j]} s  ({[round(1/f[i]/SPF500,1) for i in j]} frames), rms {res[:,k].std():.2f} px")
pd.DataFrame(dict(t_s=t30, left_edge_px=E30[:, 0], right_edge_px=E30[:, 1])).to_csv(OUT / "lateral_strip_edges_30x.csv", index=False)
pd.DataFrame(dict(frame=np.arange(len(F500)), loop=np.arange(len(F500)) // n + 1, t_in_loop_s=(np.arange(len(F500)) % n) * SPF500, left_edge_px=E500[:, 0], right_edge_px=E500[:, 1])).to_csv(OUT / "lateral_strip_edges_500x_loop5.csv", index=False)

fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
for k, nm in enumerate(["left edge (dark -> gold)", "right edge (gold -> glass)"]):
    ax[k].plot(t30 / 60, E30[:, k] - E30[:5, k].mean(), lw=0.8, color="#d4a017", label="30x source, every second")
    for L in range(5):
        e = E500[L * n:(L + 1) * n, k]; ax[k].plot(t500 / 60, e - E500[:3, k].mean(), ".", ms=3, color="#2a78d6", alpha=0.5, label="500x loop5 file, each of the 5 loops" if L == 0 else None)
    ax[k].set_ylabel(f"{nm}\nx shift from t = 0 (px)"); ax[k].grid(alpha=.3); ax[k].legend(fontsize=8, loc="upper right")
    cv = 4 * np.abs((t30 / 1600) % 1 - 0.5) - 1; ax[k].plot(t30 / 60, cv * 1.5, ls=":", color="grey", lw=0.8)
ax[0].set_title("Circled gold strip (rows 585-615): sub-pixel lateral edge position. Dotted grey: what a 2.5 mV/s CV would do (1600 s period), scaled to +-1.5 px", fontsize=9.5)
ax[1].set_xlabel("real time (min)"); fig.tight_layout(); fig.savefig(OUT / "lateral_strip_edges.png", dpi=130)


# ---- magnified real-time clip, 30x source, no loop restart: crop x 740-940, y 520-680, x4
X0, X1, Y0, Y1 = 740, 940, 520, 680; S = 4; W, H = (X1 - X0) * S, (Y1 - Y0) * S + 40
tmp = str(Path(OUT) / "_zoom_tmp.mp4"); vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), 30000 / 1001, (W, H))
l0, r0 = E30[:5].mean(0)
for i, fr in enumerate(F30):
    im = cv2.resize(fr[Y0:Y1, X0:X1], (W, H - 40), interpolation=cv2.INTER_CUBIC); im = np.vstack([im, np.zeros((40, W, 3), np.uint8)])
    for x in (l0, r0): cv2.line(im, (int(round((x - X0) * S)), 0), (int(round((x - X0) * S)), H - 40), (0, 255, 255), 1)
    yy = int((599 - Y0) * S); cv2.line(im, (0, yy), (W, yy), (0, 255, 255), 1)
    t = i * SPF30; cv2.putText(im, f"real time {int(t//60):02d}:{int(t%60):02d}   30x, 1 frame = 1 s   x4 zoom, yellow lines = edges at t = 0", (8, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    vw.write(im)
vw.release(); subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", tmp, "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "this_part_sways_zoom_30x_realtime.mp4"], check=True); Path(tmp).unlink()
print("wrote this_part_sways_zoom_30x_realtime.mp4", W, H)
