"""Analysis of the saved tracks from cv_clips_motion.py with proper rejection of lost points:
a point is 'lost' in a frame when NCC score < 0.6 or the match sits at the search border (|shift| > 22 px);
points locked in < 90 % of frames are dropped. Camera = median of beaker-rim / grey-box refs."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
OUT = Path("cv_clips_motion"); SPF = 100 / (30000 / 1001)
CL = {"MVI_0040-0043_2.5mVs": dict(period=1600, ncyc=4, rate="2.5 mV/s", ref_frame=10, box=(820, 560, 1360, 840)),
      "MVI_0035_10mVs": dict(period=400, ncyc=3, rate="~10 mV/s", ref_frame=6, box=(560, 600, 1230, 880))}
tri = lambda t, p, ph: 4 * np.abs(((t + ph) / p) % 1 - 0.5) - 1
col = {"muscle": "#2a78d6", "mid": "#2ca02c", "tip": "#d62728"}
allres = []
for name, C in CL.items():
    X = pd.read_csv(OUT / f"{name}_tracks_x.csv"); Y = pd.read_csv(OUT / f"{name}_tracks_y.csv"); S = pd.read_csv(OUT / f"{name}_tracks_score.csv"); P = pd.read_csv(OUT / f"{name}_points.csv").set_index("pt")
    R0 = C["ref_frame"]; N = len(X); t = np.arange(N) * SPF
    lost = (S < 0.6) | ((X - P.x0).abs() > 22) | ((Y - P.y0).abs() > 22); X[lost] = np.nan; Y[lost] = np.nan
    good = [k for k in X.columns if X[k].iloc[R0:].notna().mean() >= 0.9]
    refs = [k for k in good if k.startswith("REF") and "rod" not in k]; wing = [k for k in good if not k.startswith("REF")]
    camx = X[refs].sub(X[refs].iloc[R0]).median(1); camy = Y[refs].sub(Y[refs].iloc[R0]).median(1)
    x0, y0, x1, y1 = C["box"]; q = (P.x0[wing] - x0) / (x1 - x0)
    grp = {"muscle": [k for k in wing if q[k] < 1 / 3], "mid": [k for k in wing if 1 / 3 <= q[k] < 2 / 3], "tip": [k for k in wing if q[k] >= 2 / 3]}
    print(f"\n=== {name}: {len(wing)} of {sum(not k.startswith('REF') for k in X.columns)} wing points kept; refs {refs}; camera net dx {camx.iloc[-20:].mean():+.1f} dy {camy.iloc[-20:].mean():+.1f} px, ref scatter {X[refs].sub(X[refs].iloc[R0]).sub(camx, axis=0).std().mean():.2f} px")
    G = {}; rows = []
    for g, ks in grp.items():
        for axn, D, cam in (("x", X, camx), ("y", Y, camy)):
            d = D[ks].sub(D[ks].iloc[R0]).sub(cam, axis=0).median(1).values; d[:R0] = np.nan
            m = np.isfinite(d); dd = pd.Series(d).interpolate().bfill().ffill().values; G[(g, axn)] = dd
            r = dd - np.polyval(np.polyfit(t[m], dd[m], 2), t)
            phs = np.arange(0, C["period"], 10); amp = np.array([np.polyfit(tri(t, C["period"], ph), r, 1)[0] for ph in phs]); j = np.argmax(np.abs(amp))
            f = np.fft.rfftfreq(N, SPF); A = np.abs(np.fft.rfft(r - r.mean())) * 2 / N; fcv = 1 / C["period"]; jc = np.argmin(np.abs(f - fcv))
            near = (f > 0.5 * fcv) & (f < 4 * fcv) & (np.abs(f - fcv) > 0.25 * fcv)
            rows.append(dict(clip=name, group=g, axis=axn, n_pts=len(ks), net_px=dd[-20:].mean(), range_px=np.nanmax(d) - np.nanmin(d), rms_detrended_px=r.std(), cv_fit_amp_px=amp[j], cv_fit_phase_s=phs[j],
                             fft_amp_at_fcv_px=A[jc], fft_noise_floor_px=np.median(A[near]), fft_max_other_px=A[near].max(), top_period_s=1 / f[1:][np.argmax(A[1:])]))
    R = pd.DataFrame(rows); print(R.round(2).to_string(index=False)); allres.append(R)
    fig, ax = plt.subplots(3, 1, figsize=(13, 10), gridspec_kw=dict(height_ratios=[1, 1, 0.8]))
    for row, axn in ((0, "x"), (1, "y")):
        for g in grp: ax[row].plot(t / 60, G[(g, axn)], lw=0.9, color=col[g], label=f"{g} ({len(grp[g])} pts), median {axn}")
        ax[row].plot(t / 60, camx if axn == "x" else camy, lw=0.7, color="grey", label="camera (beaker rim + bench refs)")
        a2 = ax[row].twinx(); a2.plot(t / 60, tri(t, C["period"], 0), color="k", lw=0.8, ls=":", alpha=0.6); a2.set_ylim(-4, 4); a2.set_ylabel("applied E (V), if video start = CV start", fontsize=8)
        ax[row].set_ylabel(f"{axn} shift (px), camera subtracted"); ax[row].grid(alpha=.3); ax[row].legend(fontsize=8, loc="upper left", ncol=4); ax[row].set_xlim(0, t[-1] / 60)
        ax[row].set_title(f"{name}: {axn} displacement of tracked wing points (lost points rejected); dotted = CV {C['rate']}, period {C['period']} s", fontsize=9.5)
    ax[1].set_xlabel("real time (min)")
    f = np.fft.rfftfreq(N, SPF)
    for g in grp:
        for axn, ls in (("x", "-"), ("y", "--")):
            d = G[(g, axn)]; r = d - np.polyval(np.polyfit(t, d, 2), t); A = np.abs(np.fft.rfft(r - r.mean())) * 2 / N; ax[2].plot(1 / f[1:], A[1:], lw=0.8, ls=ls, color=col[g], label=f"{g} {axn}")
    ax[2].axvline(C["period"], color="k", lw=1, ls=":"); ax[2].text(C["period"] * 1.05, ax[2].get_ylim()[1] * 0.9, "CV period", fontsize=8); ax[2].set_xscale("log"); ax[2].set_xlabel("period (s)"); ax[2].set_ylabel("amplitude (px)"); ax[2].legend(fontsize=7, ncol=3); ax[2].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / f"{name}_motion_clean.png", dpi=120); plt.close(fig)
pd.concat(allres).to_csv(OUT / "summary_clean.csv", index=False)
