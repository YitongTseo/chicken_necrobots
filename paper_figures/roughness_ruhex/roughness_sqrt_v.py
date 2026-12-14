"""j vs sqrt(scan rate) for the RuHex CVs, PPy film and ALONG tissue plotted separately, straight-line fit each (Yitong 2026-12-10).
Randles-Sevcik idea: for a diffusion-limited wave, j = k * RF * sqrt(v) with k fixed by D, c and n, so the SLOPE of j vs sqrt(v) per geometric area scales with the roughness factor RF.
  Flat-electrode slope (Randles-Sevcik, 25 C form, n = 1, D = 8.4e-6 cm2/s, c = 5 mM) = 2.69e5 * sqrt(D) * c = 0.123 mA cm-2 per sqrt(mV/s); RF = measured slope / that.
Two current read-outs, both at -0.38..-0.36 V, last scan of each block, per geometric area (PPy 0.27, ALONG 0.22 cm2):
  left  = raw current on the negative-going sweep (what you read straight off the CV; includes the charging current)
  right = mean of the negative- and positive-going sweeps at the same potential (charging current flips sign with sweep direction and drops out)
No peak is resolved (see roughness_ruhex.py), so this is the current at the end of the window, not a peak current: the absolute RF is indicative only.
Outputs roughness_sqrt_v.{png,pdf,svg}, roughness_sqrt_v.csv.  Run: /opt/miniconda3/bin/python paper_figures/roughness_ruhex/roughness_sqrt_v.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "11.03.26_BIG_DATA_MARATHON/code")); from marathon_pipeline import load_pot
sys.path.insert(0, str(OUT.parent)); from piece_set import GCOL
DATA = ROOT / "12.05.26_roughness_RuHex/data/12.05.26-CV_curves_roughness_experiments_ALONG_tissue_finished_beforethat_purePPY_same_surface_area.csv"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "lines.linewidth": 0.8, "axes.grid": False, "axes.spines.top": True, "axes.spines.right": True, "axes.edgecolor": "black", "xtick.color": "black", "ytick.color": "black",
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
PIECES = {"PPy": dict(meas={1: 100, 2: 50, 3: 20, 4: 10, 5: 5, 6: 2, 7: 1, 8: 0.5}, Ageo=0.27, label="PPy film"),
          "ALONG": dict(meas={11: 100, 12: 50, 13: 20, 14: 10, 15: 5, 16: 2, 17: 1, 18: 0.5}, Ageo=0.22, label="ALONG tissue")}
K_FLAT = 2.69e5 * np.sqrt(8.4e-6) * 5e-6 * 1e3 / np.sqrt(1000)          # mA cm-2 per sqrt(mV/s)
BL = load_pot(str(DATA)); g = np.linspace(-0.38, -0.36, 5); rows = []
for name, P in PIECES.items():
    for m, v in P["meas"].items():
        b = [b for b in BL if b["meas"] == m][-1]; x, j = b["x"], b["i_uA"] * 1e-3 / P["Ageo"]; k = np.argmin(x)
        fw = np.interp(g, x[:k][::-1], j[:k][::-1]).mean(); rv = np.interp(g, x[k:], j[k:]).mean()
        rows.append(dict(piece=name, v_mV_s=v, sqrt_v=np.sqrt(v), j_raw=-fw, j_avg=-(fw + rv) / 2))
T = pd.DataFrame(rows); fits = []
fig = plt.figure(figsize=(4.6, 2.0)); W, H = fig.get_size_inches()
for c, (q, ttl) in enumerate((("j_raw", "Negative-going sweep only"), ("j_avg", "Mean of both sweeps"))):
    a = fig.add_axes([(0.45 + 2.15 * c) / W, 0.36 / H, 1.75 / W, 1.35 / H])
    for name, P in PIECES.items():
        d = T[T.piece == name]; s, i0 = np.polyfit(d.sqrt_v, d[q], 1); r2 = np.corrcoef(d.sqrt_v, d[q])[0, 1] ** 2; xx = np.linspace(0, 10.5, 50)
        a.plot(d.sqrt_v, d[q], "o", color=GCOL[name], ms=3, mec="white", mew=0.4, label=P["label"]); a.plot(xx, s * xx + i0, "-", color=GCOL[name], lw=0.7)
        fits.append(dict(readout=q, piece=name, slope_mA_cm2_per_sqrt_mV_s=s, intercept_mA_cm2=i0, R2=r2, RF_vs_flat_RS=s / K_FLAT))
        a.text(*((6.3, s * 6.3 + i0 - 0.35) if name == "ALONG" else (10.3, 0.08)), f"slope {s:.3f}, R² {r2:.2f}", ha="left" if name == "ALONG" else "right", va="top" if name == "ALONG" else "bottom", fontsize=5.5, color=GCOL[name])
    a.plot(xx, K_FLAT * xx, ":", color="0.5", lw=0.7, label="flat electrode (theory)")
    a.set_xlim(0, 10.5); a.set_ylim(0, 3.6); a.set_title(ttl, pad=2); a.set_xlabel("√(scan rate) (√(mV s$^{-1}$))")
    if c == 0: a.set_ylabel("|j| at −0.37 V (mA cm$^{-2}$, geometric)"); a.legend(frameon=False, loc="upper left", handlelength=1.2)
F = pd.DataFrame(fits); T.round(4).to_csv(OUT / "roughness_sqrt_v.csv", index=False); F.round(4).to_csv(OUT / "roughness_sqrt_v_fits.csv", index=False); print(F.round(3).to_string())
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"roughness_sqrt_v.{e}", bbox_inches="tight")
