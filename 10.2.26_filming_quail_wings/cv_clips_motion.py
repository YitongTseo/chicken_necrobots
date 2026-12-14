"""Does the quail wing move with the CV? Two 100x clips from 10.08 (1 frame = 100/29.97 = 3.337 s real):
  MVI_0040-0043: 2.5 mV/s, 4 cycles +1 -> -1 -> +1 V, period 1600 s (export SLOW_CV_4cycles, start 19:21:13)
  MVI_0035:      ~10 mV/s, 3 cycles, period 400 s           (export goingbacktoolder_quail_wing_CV, start 18:29:15)
Video start vs CV start offset is unknown (<= ~40 s for 0040-0043 from the durations); the phase is fitted.
Method: Shi-Tomasi corners inside the wing box on frame 0 -> NCC template tracking (31 px, +-25 px, parabolic sub-pixel),
static reference points tracked the same way and their median subtracted (camera motion); groups = muscle / mid / tip thirds
of the wing box. Test: amplitude of the best-phase CV triangle fitted to each detrended group trace, compared with the
amplitude spectrum's noise floor; kymographs through the tip row and the muscle column as the raw view."""
import cv2, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
OUT = Path("cv_clips_motion"); SPF = 100 / (30000 / 1001)
CFG = {
 "MVI_0040-0043_2.5mVs": dict(path="good_stuff/2.5mVpersec_4cycles_MVI_0040-0043_100x.mp4", period=1600, ncyc=4, rate="2.5 mV/s",
        box=(820, 560, 1360, 840), refs={"rim right": (1430, 190), "rim left": (660, 190), "white rod": (1215, 440), "grey box": (150, 600)},
        tip_row=700, muscle_col=850, blob=(1000, 840, 1300, 1000), ref_frame=10),
 "MVI_0035_10mVs": dict(path="good_stuff/10.08.26_10mVpersec_CV_good_construct_MVI_0035_100x.mp4", period=400, ncyc=3, rate="~10 mV/s",
        box=(560, 600, 1230, 880), refs={"rim right": (1270, 200), "rim left": (460, 200), "white rod": (1070, 430), "grey box": (80, 650)},
        tip_row=700, muscle_col=640, blob=(800, 880, 1100, 1040), ref_frame=6),
}
T, W = 15, 25
def track(g, tpl, x, y):
    x0, y0 = int(round(x)), int(round(y)); a = g[y0 - T - W:y0 + T + W + 1, x0 - T - W:x0 + T + W + 1]
    if a.shape[0] < 2 * (T + W) + 1 or a.shape[1] < 2 * (T + W) + 1: return np.nan, np.nan, 0
    r = cv2.matchTemplate(a, tpl, cv2.TM_CCOEFF_NORMED); _, mx, _, (px, py) = cv2.minMaxLoc(r)
    dx = dy = 0.0
    if 0 < px < r.shape[1] - 1:
        l, c, rr = r[py, px - 1], r[py, px], r[py, px + 1]; dx = 0.5 * (l - rr) / (l - 2 * c + rr) if (l - 2 * c + rr) != 0 else 0
    if 0 < py < r.shape[0] - 1:
        u, c, d = r[py - 1, px], r[py, px], r[py + 1, px]; dy = 0.5 * (u - d) / (u - 2 * c + d) if (u - 2 * c + d) != 0 else 0
    return x0 - W + px + dx, y0 - W + py + dy, mx

def tri(t, period, ph):  # +1 at t=0 -> -1 at period/2 -> +1
    return 4 * np.abs(((t + ph) / period) % 1 - 0.5) - 1

for name, C in CFG.items():
    c = cv2.VideoCapture(C["path"]); N = int(c.get(7)); c.set(1, C["ref_frame"]); ok, f0 = c.read(); g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY); c.set(1, 0)
    x0, y0, x1, y1 = C["box"]; mask = np.zeros_like(g0); mask[y0:y1, x0:x1] = 255
    pts = cv2.goodFeaturesToTrack(g0, 60, 0.03, 22, mask=mask, blockSize=7).reshape(-1, 2)
    allpts = {f"w{i}": tuple(p) for i, p in enumerate(pts)}; allpts.update({f"REF {k}": v for k, v in C["refs"].items()})
    tpl = {k: g0[int(y) - T:int(y) + T + 1, int(x) - T:int(x) + T + 1].copy() for k, (x, y) in allpts.items()}
    pos = {k: list(v) for k, v in allpts.items()}
    rec = {k: np.full((N, 3), np.nan) for k in allpts}; kr = []; kc = []; blob = []
    i = 0; ok, fr = c.read()
    while True:
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        if i < C["ref_frame"]:
            kr.append(fr[C["tip_row"], x0:x1 + 100].copy()); kc.append(fr[y0 - 60:y1, C["muscle_col"]].copy()); blob.append(np.nan); i += 1; ok, fr = c.read()
            if not ok: break
            continue
        for k in allpts:
            xx, yy, s = track(g, tpl[k], *allpts[k]); rec[k][i] = (xx, yy, s)   # always search around the frame-0 position (no drift accumulation)
        kr.append(fr[C["tip_row"], x0:x1 + 100].copy()); kc.append(fr[y0 - 60:y1, C["muscle_col"]].copy())
        bx0, by0, bx1, by1 = C["blob"]; blob.append((g[by0:by1, bx0:bx1] < 60).mean() * 100)
        i += 1; ok, fr = c.read()
        if not ok: break
    N = i; t = np.arange(N) * SPF
    X = pd.DataFrame({k: rec[k][:N, 0] for k in allpts}); Y = pd.DataFrame({k: rec[k][:N, 1] for k in allpts}); S = pd.DataFrame({k: rec[k][:N, 2] for k in allpts})
    X[S < 0.6] = np.nan; Y[S < 0.6] = np.nan
    X.to_csv(OUT / f"{name}_tracks_x.csv", index=False); Y.to_csv(OUT / f"{name}_tracks_y.csv", index=False); S.to_csv(OUT / f"{name}_tracks_score.csv", index=False); pd.DataFrame(dict(pt=list(allpts), x0=[allpts[k][0] for k in allpts], y0=[allpts[k][1] for k in allpts])).to_csv(OUT / f"{name}_points.csv", index=False)
    refs = [k for k in allpts if k.startswith("REF") and "white rod" not in k]; wing = [k for k in allpts if not k.startswith("REF")]
    R0 = C["ref_frame"]; camx = X[refs].sub(X[refs].iloc[R0]).median(1); camy = Y[refs].sub(Y[refs].iloc[R0]).median(1)
    print("per-ref net shift (px) and fraction of frames locked:", {k: (round(float(X[k].iloc[-20:].mean()-X[k].iloc[R0]),1), round(float(Y[k].iloc[-20:].mean()-Y[k].iloc[R0]),1), round(float(S[k].ge(0.6).mean()),2)) for k in refs})
    print(f"\n=== {name}: {N} frames = {t[-1]/60:.1f} min; {len(wing)} wing points; camera (median of refs) net dx {camx.iloc[-5:].mean():+.2f} dy {camy.iloc[-5:].mean():+.2f} px, "
          f"range dx {camx.max()-camx.min():.2f} dy {camy.max()-camy.min():.2f}; ref scatter sd {X[refs].sub(X[refs].iloc[R0]).sub(camx,axis=0).std().mean():.2f} px")
    thirds = np.array([(allpts[k][0] - x0) / (x1 - x0) for k in wing]); grp = {"muscle": [k for k, q in zip(wing, thirds) if q < 1 / 3], "mid": [k for k, q in zip(wing, thirds) if 1 / 3 <= q < 2 / 3], "tip": [k for k, q in zip(wing, thirds) if q >= 2 / 3]}
    res = []; G = {}
    for gname, ks in grp.items():
        for axn, D, cam in (("x", X, camx), ("y", Y, camy)):
            d = D[ks].sub(D[ks].iloc[R0]).sub(cam, axis=0).median(1).interpolate().bfill().ffill().values; G[(gname, axn)] = d
            m = np.isfinite(d); p = np.polyfit(t[m], d[m], 2); r = d - np.polyval(p, t)
            phs = np.arange(0, C["period"], 10); amp = np.array([np.polyfit(tri(t, C["period"], ph), r, 1)[0] for ph in phs]); j = np.argmax(np.abs(amp))
            f = np.fft.rfftfreq(N, SPF); A = np.abs(np.fft.rfft(r - r.mean())) * 2 / N; fcv = 1 / C["period"]; jc = np.argmin(np.abs(f - fcv))
            near = (f > 0.5 * fcv) & (f < 4 * fcv) & (np.abs(f - fcv) > 0.25 * fcv); floor = np.median(A[near]); maxother = A[near].max()
            res.append(dict(clip=name, group=gname, axis=axn, n_pts=len(ks), net_px=d[-5:].mean(), range_px=d.max() - d.min(), rms_detrended_px=r.std(),
                            cv_fit_amp_px=amp[j], cv_fit_phase_s=phs[j], fft_amp_at_fcv_px=A[jc], fft_noise_floor_px=floor, fft_max_other_px=maxother,
                            top_period_s=1 / f[1:][np.argmax(A[1:])] if N > 2 else np.nan))
    R = pd.DataFrame(res); print(R.round(2).to_string(index=False)); R.to_csv(OUT / f"{name}_summary.csv", index=False)
    pd.DataFrame(dict(t_s=t, cam_x=camx, cam_y=camy, blob_dark_pct=blob, **{f"{g}_{a}": v for (g, a), v in G.items()})).to_csv(OUT / f"{name}_traces.csv", index=False)
    # ---------- figure
    fig = plt.figure(figsize=(14, 15)); gs = fig.add_gridspec(4, 2, height_ratios=[1.5, 1.2, 1.2, 1.2])
    ax = fig.add_subplot(gs[0, 0]); im = f0[y0 - 120:y1 + 120, x0 - 80:x1 + 120, ::-1].copy(); ax.imshow(im)
    col = {"muscle": "#2a78d6", "mid": "#2ca02c", "tip": "#d62728"}
    for gname, ks in grp.items():
        ax.scatter([allpts[k][0] - x0 + 80 for k in ks], [allpts[k][1] - y0 + 120 for k in ks], s=12, color=col[gname], label=f"{gname} ({len(ks)} pts)")
    ax.axhline(C["tip_row"] - y0 + 120, color="y", lw=0.6, ls="--"); ax.axvline(C["muscle_col"] - x0 + 80, color="y", lw=0.6, ls="--")
    ax.legend(fontsize=8, loc="lower right"); ax.set_title(f"{name}: tracked points on the reference frame (dashed = kymograph row / column)", fontsize=9.5); ax.axis("off")
    ax = fig.add_subplot(gs[0, 1]); K = np.array(kr); ax.imshow(K[:, :, ::-1], aspect="auto", extent=[x0, x1 + 100, t[-1] / 60, 0]); ax.set_title(f"kymograph, row y = {C['tip_row']} through the wing tip (one line per 3.3 s)", fontsize=9.5); ax.set_ylabel("real time (min)"); ax.set_xlabel("x (px)")
    for k in range(1, C["ncyc"] + 1): ax.axhline(k * C["period"] / 60, color="w", lw=0.5, ls=":")
    for row, axn in ((1, "x"), (2, "y")):
        ax = fig.add_subplot(gs[row, :])
        for gname in grp: ax.plot(t / 60, G[(gname, axn)], lw=0.9, color=col[gname], label=f"{gname} median {axn}")
        ax.plot(t / 60, (camx if axn == "x" else camy), lw=0.7, color="grey", label="camera (static refs)")
        ax2 = ax.twinx(); ax2.plot(t / 60, tri(t, C["period"], 0), color="k", lw=0.8, ls=":", alpha=0.6); ax2.set_ylabel("applied E (V), video start = CV start", fontsize=8); ax2.set_ylim(-4, 4)
        ax.set_ylabel(f"{axn} shift from ref frame (px)\n(camera subtracted)"); ax.grid(alpha=.3); ax.legend(fontsize=8, loc="upper left", ncol=4); ax.set_xlim(0, t[-1] / 60)
        ax.set_title(f"{axn}: group-median displacement; dotted = CV sweep {C['rate']}, period {C['period']} s", fontsize=9.5)
    ax = fig.add_subplot(gs[3, 0]); f = np.fft.rfftfreq(N, SPF)
    for gname in grp:
        for axn, ls in (("x", "-"), ("y", "--")):
            d = G[(gname, axn)]; r = d - np.polyval(np.polyfit(t, d, 2), t); A = np.abs(np.fft.rfft(r - r.mean())) * 2 / N; ax.plot(1 / f[1:], A[1:], lw=0.8, ls=ls, color=col[gname], label=f"{gname} {axn}")
    ax.axvline(C["period"], color="k", lw=1, ls=":"); ax.set_xscale("log"); ax.set_xlabel("period (s)"); ax.set_ylabel("amplitude (px)"); ax.legend(fontsize=7, ncol=2); ax.grid(alpha=.3); ax.set_title("amplitude spectrum of the detrended traces; dotted = CV period", fontsize=9.5)
    ax = fig.add_subplot(gs[3, 1]); ax.plot(t / 60, blob, color="k", lw=0.8); ax.set_xlabel("real time (min)"); ax.set_ylabel("dark pixels below the wing (%)"); ax.grid(alpha=.3); ax.set_title(f"dark material in box {C['blob']} (debris / detached film appearing?)", fontsize=9.5)
    fig.tight_layout(); fig.savefig(OUT / f"{name}_tracker_raw.png", dpi=120)   # superseded by cv_clips_analyse.py (lost-point rejection); plt.close(fig)
    Kc = np.array(kc); fig, ax = plt.subplots(figsize=(6, 9)); ax.imshow(Kc[:, :, ::-1].transpose(1, 0, 2), aspect="auto", extent=[0, t[-1] / 60, y1, y0 - 60]); ax.set_xlabel("real time (min)"); ax.set_ylabel("y (px)"); ax.set_title(f"{name}: kymograph, column x = {C['muscle_col']} through the muscle", fontsize=9)
    for k in range(1, C["ncyc"] + 1): ax.axvline(k * C["period"] / 60, color="w", lw=0.5, ls=":")
    fig.tight_layout(); fig.savefig(OUT / f"{name}_muscle_kymograph.png", dpi=120); plt.close(fig)
