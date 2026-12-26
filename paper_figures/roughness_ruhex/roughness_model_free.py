"""Model-free roughness from the RuHex CVs (Yitong 2026-12-10: "roughness without *any* modelling").
Same data and scan-rate assignment as roughness_ruhex.py (last scan of each block; inferred last blocks left out).
Recipe (arithmetic only, nothing fitted):
  1. divide each CV by its geometric area (PPy 0.27 cm2, ALONG 0.22 cm2) -> j (mA/cm2)
  2. average the forward and reverse sweep at the same potential: the capacitive current flips sign with sweep direction and cancels;
     the reduction current does not.  Take |j_avg| at -0.38..-0.36 V (end of the window, the largest reduction current).
  3. ratio = j_avg(ALONG) / j_avg(PPy) at the SAME scan rate = how much more electroactive area the tissue shows per cm2 of footprint, relative to the film.
Diffusion length sqrt(D t), t = time spent in the 0.4 V window = 0.4 V / v, D = 8.4e-6 cm2/s (only used to label the top axis, not in the ratio).
Caveat: j_avg still holds PPy's own background current, so the ratio is a relative electroactive area that includes it, and it is relative to the film (film taken as flat).
Outputs: roughness_model_free.{png,pdf,svg}, roughness_model_free.csv
Run: /opt/miniconda3/bin/python paper_figures/roughness_ruhex/roughness_model_free.py"""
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
    "lines.linewidth": 0.8, "axes.grid": False, "axes.spines.top": True, "axes.spines.right": True, "axes.edgecolor": "black", "xtick.color": "black", "ytick.color": "black", "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
PIECES = {"PPy": dict(meas={1: 100, 2: 50, 3: 20, 4: 10, 5: 5, 6: 2, 7: 1, 8: 0.5}, Ageo=0.27, col=GCOL["PPy"], label="PPy film"),
          "ALONG": dict(meas={11: 100, 12: 50, 13: 20, 14: 10, 15: 5, 16: 2, 17: 1, 18: 0.5}, Ageo=0.22, col=GCOL["ALONG"], label="ALONG")}
D = 8.4e-6; BL = load_pot(str(DATA))
def last(m, Ageo):
    b = [b for b in BL if b["meas"] == m][-1]; return b["x"], b["i_uA"] * 1e-3 / Ageo          # V, mA/cm2
def javg(x, j, lo=-0.38, hi=-0.36):
    k = np.argmin(x); g = np.linspace(lo, hi, 5)
    fw = np.interp(g, x[:k][::-1], j[:k][::-1]); rv = np.interp(g, x[k:], j[k:]); return -np.mean((fw + rv) / 2)
rows = []
for name, P in PIECES.items():
    for m, v in P["meas"].items(): x, j = last(m, P["Ageo"]); rows.append(dict(piece=name, v_mV_s=v, j_avg_mA_cm2=javg(x, j)))
T = pd.DataFrame(rows).pivot(index="v_mV_s", columns="piece", values="j_avg_mA_cm2"); T["ratio_ALONG_over_PPy"] = T.ALONG / T.PPy
T["diffusion_length_um"] = np.sqrt(D * 0.4 / (T.index / 1000)) * 1e4; T.round(4).to_csv(OUT / "roughness_model_free.csv"); print(T.round(3).to_string())

fig = plt.figure(figsize=(6.4, 1.95)); W, H = fig.get_size_inches()
SHOW = (100, 10, 1)
for k, v in enumerate(SHOW):
    a = fig.add_axes([(0.45 + 1.38 * k) / W, 0.36 / H, 1.15 / W, 1.3 / H])
    for name, P in PIECES.items():
        m = [m for m, r in P["meas"].items() if r == v][0]; x, j = last(m, P["Ageo"]); a.plot(x, j, color=P["col"], label=P["label"])
    a.axvspan(-0.38, -0.36, color="#ececec", lw=0, zorder=0); a.set_xlim(-0.42, 0.02); a.set_xticks([-0.4, -0.2, 0]); a.set_xticklabels(["−0.4", "−0.2", "0"]); a.set_title(f"{v:g} mV s$^{{-1}}$", pad=2); a.set_xlabel("E (V vs Ag/AgCl)")
    if k == 0: a.set_ylabel("j (mA cm$^{-2}$)"); a.legend(frameon=False, loc="lower right", handlelength=1.2, fontsize=5.5, labelspacing=0.2)
a = fig.add_axes([4.75 / W, 0.36 / H, 1.5 / W, 1.3 / H])
a.plot(T.index, T.ratio_ALONG_over_PPy, "o-", color=GCOL["ALONG"], ms=3, mec="white", mew=0.4)
a.axhline(1, color="0.6", lw=0.5, ls=":"); a.set_xscale("log"); a.tick_params(top=False); a.set_xticks([0.5, 1, 10, 100]); a.set_xticklabels(["0.5", "1", "10", "100"]); a.minorticks_off()
a.set_ylim(0, 5.5); [fig.text(x_ / W, 1.98 / H, l_, fontsize=8, fontweight="bold") for x_, l_ in ((0.05, "a"), (4.3, "b"))]; a.set_xlabel("Scan rate (mV s$^{-1}$)"); a.set_ylabel("j$_{ALONG}$ / j$_{PPy}$")
t = a.secondary_xaxis("top", functions=(lambda v: np.sqrt(D * 0.4 / (np.maximum(v, 1e-6) / 1000)) * 1e4, lambda L: D * 0.4 / (np.maximum(L, 1e-6) / 1e4) ** 2 * 1000))
t.set_xticks([800, 400, 200, 100, 60]); t.set_xticklabels(["800", "400", "200", "100", "60"]); t.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); t.set_xlabel("Diffusion length (µm)", labelpad=2); t.tick_params(direction="in")
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"roughness_model_free_pub.{e}", bbox_inches="tight")
