"""
Which creep baseline to use? Apply several baseline methods to the SAME square-wave blocks and look at the
apparent swing they leave on the raw decell ECM (no PPy -> cannot actuate -> any swing is artifact), and at how
much the PPy samples' swings move between methods (sensitivity).

Methods (all simple):
  raw        : none
  glob_lin   : one straight line through the whole run (all cycle anchors of all blocks)
  glob_log   : a + b ln(t - t_start + 60 s) through the same anchors   (classic viscoelastic log-creep)
  glob_sqrt  : a + b sqrt(t - t_start)                                 (diffusion-like)
  block_lin  : one straight line per block through its cycle anchors   (v1 "closed")
  cycle_chord: straight chord between consecutive anchors (piecewise linear; the v2 primary)
Anchors = the lever reading at the start of each +1 V half step (same phase every cycle) + block end.
Output: results/comparison/creep_baseline_check.csv/.png and the decell drift with global fits.
"""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, ORDER, RESULTS

OUT = RESULTS / "comparison"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.color": "#e1e0d9", "axes.spines.top": False, "axes.spines.right": False})
METHODS = ["raw", "glob_lin", "glob_log", "glob_sqrt", "block_lin", "cycle_chord"]
rows, fits_store = [], {}
for s in ORDER:
    for m in ("LENGTH", "FORCE"):
        p = RESULTS / s / f"{m}_"; res = pickle.load(open(f"{p}res.pkl", "rb")); meta = pd.read_csv(f"{p}meta.csv", header=None, index_col=0)[1]
        norm = float(meta["norm"]); t_sc, y_sc = res["t_sc"], res["y_sc"]; sw = res["swing"]; closed = res["closed"]
        ysm = np.interp  # noqa
        # anchors across all blocks (absolute scope time)
        A_t, A_y = [], []
        blk_t0 = {}
        for k, c in closed.items():
            # closed[k]["anchors"] are relative to block start; recover block start from the swing/steps tables
            st = res["steps"]; t0 = st[st.block == k].start_scope_s.min()
            blk_t0[k] = t0
            A_t.append(t0 + c["anchors"]); A_y.append(np.interp(t0 + c["anchors"], t_sc, y_sc))
        A_t, A_y = np.concatenate(A_t), np.concatenate(A_y)
        ts = t_sc[0]
        gl = np.polyfit(A_t, A_y, 1)
        X = np.log(A_t - ts + 60); glog = np.polyfit(X, A_y, 1)
        Xs = np.sqrt(A_t - ts); gsq = np.polyfit(Xs, A_y, 1)
        fits_store[(s, m)] = dict(A_t=A_t, A_y=A_y, gl=gl, glog=glog, gsq=gsq, ts=ts, norm=norm, t_sc=t_sc, y_sc=y_sc)
        for k, c in closed.items():
            t0 = blk_t0[k]; tt = t0 + c["t"]; yy = np.interp(tt, t_sc, y_sc); an = t0 + c["anchors"]; ay = np.interp(an, t_sc, y_sc)
            base = {"raw": np.zeros_like(tt), "glob_lin": np.polyval(gl, tt), "glob_log": np.polyval(glog, np.log(tt - ts + 60)),
                    "glob_sqrt": np.polyval(gsq, np.sqrt(np.clip(tt - ts, 0, None))), "block_lin": np.polyval(np.polyfit(an, ay, 1), tt),
                    "cycle_chord": np.interp(tt, an, ay)}
            r = sw[sw.block == k].iloc[0]
            out = dict(sample=s, mode=m, block=k, label=r.label, f_Hz=r.f_Hz, half_s=r.half_s)
            for meth, b in base.items():
                yc = yy - b; pp = []
                for j in range(len(an) - 1):
                    mm = (tt >= an[j]) & (tt < an[j + 1])
                    if mm.sum() > 3: pp.append(yc[mm].max() - yc[mm].min())
                out[meth] = np.mean(pp) * norm
            rows.append(out)
df = pd.DataFrame(rows); df.to_csv(OUT / "creep_baseline_check.csv", index=False)
pd.set_option("display.width", 250, "display.float_format", "{:.3g}".format)
print(df.to_string(index=False))

# --- figure 1: apparent swing per method, decell (floor) and the PPy samples
fig, ax = plt.subplots(2, 4, figsize=(18, 8.5), sharey="row")
mk = {"raw": ("+", "#999"), "glob_lin": ("x", "#7b5cd6"), "glob_log": ("^", "#eda100"), "glob_sqrt": ("v", "#e87ba4"), "block_lin": ("d", "#1baf7a"), "cycle_chord": ("s", "#1a1a19")}
for j, m in enumerate(("LENGTH", "FORCE")):
    un = "%" if m == "LENGTH" else "kPa"
    for n, s in enumerate(ORDER):
        a = ax[j, n]; d = df[(df["sample"] == s) & (df["mode"] == m)]
        for meth in METHODS:
            a.plot(d.f_Hz, d[meth], mk[meth][0], color=mk[meth][1], ms=7 if meth == "cycle_chord" else 6, mfc="none" if meth != "cycle_chord" else mk[meth][1], label=meth)
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("f (Hz)"); a.set_title(f"{SAMPLES[s]['short']} {m}: apparent swing per cycle ({un})", fontsize=9)
        if n == 0: a.legend(fontsize=7)
fig.suptitle("Baseline-method sensitivity: apparent swing per cycle by method. decell (no PPy) = pure artifact; PPy samples = how much the choice matters", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(OUT / "creep_baseline_check.png"); plt.close(fig)

# --- figure 2: the decell drift with the global fits (the "hint" from the control)
fig, ax = plt.subplots(2, 4, figsize=(18, 8))
for j, m in enumerate(("LENGTH", "FORCE")):
    un = "%" if m == "LENGTH" else "kPa"
    for n, s in enumerate(ORDER):
        F = fits_store[(s, m)]; a = ax[j, n]; nm = F["norm"]
        a.plot(F["t_sc"] / 3600, F["y_sc"] * nm, color="#c3c2b7", lw=0.5, label="lever")
        a.plot(F["A_t"] / 3600, F["A_y"] * nm, ".", color="#1a1a19", ms=3, label="cycle anchors")
        tt = np.linspace(F["A_t"].min(), F["A_t"].max(), 400)
        for key, lab, col, xf in (("gl", "linear", "#7b5cd6", lambda t: t), ("glog", "a + b ln(t+60 s)", "#eda100", lambda t: np.log(t - F["ts"] + 60)), ("gsq", "a + b sqrt(t)", "#e87ba4", lambda t: np.sqrt(t - F["ts"]))):
            res_ = F["A_y"] - np.polyval(F[key], xf(F["A_t"]))
            a.plot(tt / 3600, np.polyval(F[key], xf(tt)) * nm, color=col, lw=1.2, label=f"{lab}: rms {np.sqrt(np.mean(res_**2))*nm:.3g} {un}")
        a.set_xlabel("time (h)"); a.set_ylabel(un); a.set_title(f"{SAMPLES[s]['short']} {m}: background through the cycle anchors", fontsize=9); a.legend(fontsize=6.5)
fig.suptitle("Global creep fits through the square-wave cycle anchors (the decell panels show what creep looks like with no actuation)", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(OUT / "creep_global_fits.png"); plt.close(fig)
print("wrote", OUT)
