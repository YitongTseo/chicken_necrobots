"""Two "guiding light" figures across the four samples:
  guide_swing_vs_f.png : strain swing (LENGTH run) and stress swing (FORCE run) vs frequency, square waves and CVs in separate panels
  guide_j_Q_vs_f.png   : volumetric current density j_peak and charge density Q_V vs frequency, square waves and CVs separately
f for square waves = 1 / (2 x hold); for CVs = scan rate / 4 V (one full cycle of the +-1 V triangle).  Decell = no-PPy floor."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, ORDER, RESULTS

OUT = RESULTS / "comparison"
plt.rcParams.update({"figure.dpi": 140, "font.size": 10, "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7"})
jq = pd.read_csv(OUT / "compare_j_Q_table.csv")


def panel(a, m, kind, ycol, ylab, title, from_jq=False, both_runs=False):
    lo = np.inf
    for s in ORDER:
        S = SAMPLES[s]
        runs = ("LENGTH", "FORCE") if both_runs else (m,)
        for r_, run in enumerate(runs):
            if from_jq:
                d = jq[(jq["sample"] == s) & (jq["mode"] == run) & (jq.kind == kind)].sort_values("f_Hz"); x, y = d.f_Hz.values, d[ycol].values; err = None
            else:
                p = RESULTS / s / f"{run}_"
                if kind == "step":
                    d = pd.read_csv(f"{p}square_wave_swing.csv").sort_values("f_Hz"); x, y, err = d.f_Hz.values, d.swing_cycle_norm.values, d.swing_cycle_sd.values * float(pd.read_csv(f"{p}meta.csv", header=None, index_col=0)[1]["norm"])
                else:
                    cv = pd.read_csv(f"{p}cv_scan_rate.csv"); nc = cv[~cv.label.str.contains("cond")]; d = nc.loc[nc.groupby("rate_mV_s").block.idxmax()].sort_values("rate_mV_s")
                    x, y, err = d.rate_mV_s.values / 4000, d.swing_norm.values, None
            lo = min(lo, np.nanmin(y[y > 0]))
            mk = ("s" if kind == "step" else "o"); ls = "-" if s != "decell" else "--"
            mfc = S["color"] if (r_ == 0) else "none"
            lab = S["short"] + (f" ({run} run)" if both_runs else "")
            if s == "decell" and not both_runs:
                a.fill_between(x, 1e-12, y, color=S["color"], alpha=0.12)
            if err is not None:
                a.errorbar(x, y, yerr=err, fmt=mk + ls, color=S["color"], mfc=mfc, ms=5, lw=1.4, capsize=2, label=lab + (" (floor)" if s == "decell" else ""))
            else:
                a.plot(x, y, mk + ls, color=S["color"], mfc=mfc, ms=5, lw=1.4, label=lab + (" (floor)" if s == "decell" else ""))
    a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(bottom=lo * 0.4); a.set_xlabel("f (Hz)"); a.set_ylabel(ylab); a.set_title(title, fontsize=10.5); a.legend(fontsize=7.5, ncol=1 if not both_runs else 2)


fig, ax = plt.subplots(2, 2, figsize=(13, 10))
panel(ax[0, 0], "LENGTH", "step", None, "strain swing per cycle (%)", "Strain, square waves ±1 V  (f = 1 / 2·hold)")
panel(ax[0, 1], "LENGTH", "CV", None, "strain swing per scan (%)", "Strain, CVs ±1 V  (f = scan rate / 4 V)")
panel(ax[1, 0], "FORCE", "step", None, "stress swing per cycle (kPa)", "Stress, square waves ±1 V")
panel(ax[1, 1], "FORCE", "CV", None, "stress swing per scan (kPa)", "Stress, CVs ±1 V")
fig.suptitle("Actuation swing vs frequency, four samples (n = 1 each). Chord-per-cycle baseline, denoised signal. Shaded = decell ECM without PPy = floor.", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.975)); fig.savefig(OUT / "guide_swing_vs_f.png"); plt.close(fig)

fig, ax = plt.subplots(2, 2, figsize=(13, 10))
panel(ax[0, 0], None, "step", "j_peak", "peak current density (A/cm³)", "j, square waves: peak |i| per volume", from_jq=True, both_runs=True)
panel(ax[0, 1], None, "CV", "j_peak", "peak current density (A/cm³)", "j, CVs: peak |i| per volume", from_jq=True, both_runs=True)
panel(ax[1, 0], None, "step", "Q_V", "charge density per half cycle (C/cm³)", "Q, square waves: cathodic charge of the −1 V step per volume", from_jq=True, both_runs=True)
panel(ax[1, 1], None, "CV", "Q_V", "charge density per scan (C/cm³)", "Q, CVs: cathodic charge per volume", from_jq=True, both_runs=True)
fig.suptitle("j and Q vs frequency, per volume of the actuated piece. Filled = LENGTH run, hollow = FORCE run (same piece).", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.975)); fig.savefig(OUT / "guide_j_Q_vs_f.png"); plt.close(fig)
print("wrote guide figures")
