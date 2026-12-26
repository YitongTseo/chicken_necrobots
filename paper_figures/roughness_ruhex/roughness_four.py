"""RuHex roughness with all four pieces (Yitong 2026-12-16): PPy film 12.05 + PPy #2 (12.15), ALONG 12.05 + ALONG #2 (12.16); ALONG #1 (12.15) dropped as an outlier.
Areas set by Yitong (two-sided): PPy 0.27 cm2 for both films, ALONG 0.22 cm2 for both tissues (ALONG #2's true area unresolved, 36.8 or 69 mm2 one side; PPy #2 measured 89.5 mm2
one side but set to 0.27 "to get some sense").  Rates: 12.05 = 100/50/20/10/5/2/1/0.5; 12.15-16 = 100/50/10/5/2/1/0.5/0.25 (session methods + stamp gaps).  Window 12.05 0..-0.4 V,
new 0..-0.45 V.  Read-out as roughness_model_free.py: mean of the two sweeps at -0.38..-0.36 V, last scan of each block.
Line style: solid = 12.05 pair, dashed = new pair (no piece labels).
Outputs roughness_four_cvs.*, roughness_four_sqrt_v.*, roughness_four.csv.  Run: /opt/miniconda3/bin/python paper_figures/roughness_ruhex/roughness_four.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "11.03.26_BIG_DATA_MARATHON/code")); from marathon_pipeline import load_pot
sys.path.insert(0, str(OUT.parent)); from piece_set import GCOL
O = ROOT / "12.05.26_roughness_RuHex/data/12.05.26-CV_curves_roughness_experiments_ALONG_tissue_finished_beforethat_purePPY_same_surface_area.csv"; N = ROOT / "12.15.26_roughness_RuHex/data"
R8 = [100, 50, 10, 5, 2, 1, 0.5, 0.25]
P = {("PPy", "old"): (O, {1: 100, 2: 50, 3: 20, 4: 10, 5: 5, 6: 2, 7: 1, 8: 0.5}, 0.27),
     ("ALONG", "old"): (O, {11: 100, 12: 50, 13: 20, 14: 10, 15: 5, 16: 2, 17: 1, 18: 0.5}, 0.22),
     ("PPy", "new"): (N / "12.16.26-pure-ppy-roughness-cv-honestlylooksgreat.csv", dict(zip(range(9, 17), R8)), 0.27),
     ("ALONG", "new"): (N / "12.16-along-tissue-roughness-cv-taketwo.csv", dict(zip(range(1, 9), R8)), 0.22)}
LS = {"old": "-", "new": (0, (3, 1.5))}; MK = {"old": "o", "new": "s"}
D = 8.4e-6; K_FLAT = 2.69e5 * np.sqrt(D) * 5e-6 * 1e3 / np.sqrt(1000)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "lines.linewidth": 0.8, "axes.grid": False, "axes.spines.top": True, "axes.spines.right": True, "axes.edgecolor": "black", "xtick.color": "black", "ytick.color": "black", "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
cache = {}
def last(f, m, A):
    if f not in cache: cache[f] = load_pot(str(f))
    b = [b for b in cache[f] if b["meas"] == m][-1]; return b["x"], b["i_uA"] * 1e-3 / A
def javg(x, j):
    k = np.argmin(x); g = np.linspace(-0.38, -0.36, 5); return -np.mean((np.interp(g, x[:k][::-1], j[:k][::-1]) + np.interp(g, x[k:], j[k:])) / 2)
T = pd.DataFrame([dict(group=g, pair=p, v=v, j=javg(*last(f, m, A))) for (g, p), (f, meas, A) in P.items() for m, v in meas.items()])
W_ = T.pivot_table(index="v", columns=["group", "pair"], values="j"); RAT = {p: (W_[("ALONG", p)] / W_[("PPy", p)]).dropna() for p in ("old", "new")}
T.to_csv(OUT / "roughness_four.csv", index=False, float_format="%.4g")
print(W_.round(3).to_string()); print(pd.DataFrame(RAT).round(2).to_string())

# ---- figure 1: CVs at 100 / 10 / 1 mV/s (all four) + ALONG/PPy ratio per pair
fig = plt.figure(figsize=(6.4, 1.95)); W, H = fig.get_size_inches()
for k, v in enumerate((100, 10, 1)):
    a = fig.add_axes([(0.45 + 1.38 * k) / W, 0.36 / H, 1.15 / W, 1.3 / H])
    for (g, p), (f, meas, A) in P.items():
        m = [m for m, r in meas.items() if r == v][0]; x, j = last(f, m, A); a.plot(x, j, color=GCOL[g], ls=LS[p], lw=0.75)
    a.axvspan(-0.38, -0.36, color="#ececec", lw=0, zorder=0); a.set_xlim(-0.47, 0.02); a.set_xticks([-0.4, -0.2, 0]); a.set_xticklabels(["−0.4", "−0.2", "0"])
    a.set_title(f"{v:g} mV s$^{{-1}}$", pad=2); a.set_xlabel("E (V vs Ag/AgCl)")
    if k == 0: a.set_ylabel("j (mA cm$^{-2}$)")
a = fig.add_axes([4.75 / W, 0.36 / H, 1.5 / W, 1.3 / H])
for p, r in RAT.items(): a.plot(r.index, r.values, ls=LS[p], marker=MK[p], color=GCOL["ALONG"], ms=2.8, mec="white" if p == "old" else GCOL["ALONG"], mfc=GCOL["ALONG"] if p == "old" else "white", mew=0.5, lw=0.8)
a.axhline(1, color="0.6", lw=0.5, ls=":"); a.set_xscale("log"); a.tick_params(top=False); a.minorticks_off(); a.set_xticks([0.25, 1, 10, 100]); a.set_xticklabels(["0.25", "1", "10", "100"])
a.set_ylim(0, 8); a.set_xlabel("Scan rate (mV s$^{-1}$)"); a.set_ylabel("j$_{ALONG}$ / j$_{PPy}$")
t = a.secondary_xaxis("top", functions=(lambda v: np.sqrt(D * 0.4 / (np.maximum(v, 1e-6) / 1000)) * 1e4, lambda L: D * 0.4 / (np.maximum(L, 1e-6) / 1e4) ** 2 * 1000))
t.set_xticks([1000, 400, 200, 100, 60]); t.set_xticklabels(["1000", "400", "200", "100", "60"]); t.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); t.set_xlabel("Diffusion length (µm)", labelpad=2); t.tick_params(direction="in")
for x_, l_ in ((0.05, "a"), (4.3, "b")): fig.text(x_ / W, 1.98 / H, l_, fontsize=8, fontweight="bold")
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"roughness_four_cvs.{e}", bbox_inches="tight")
plt.close(fig)

# ---- figure 2: j vs v^1/2, all four, straight-line fits, flat-electrode line
fig = plt.figure(figsize=(2.4, 2.0)); W, H = fig.get_size_inches(); a = fig.add_axes([0.45 / W, 0.36 / H, 1.75 / W, 1.4 / H]); xx = np.linspace(0, 10.5, 50); FITS = []
for (g, p) in P:
    d = T[(T.group == g) & (T.pair == p)].sort_values("v"); s, i0 = np.polyfit(np.sqrt(d.v), d.j, 1)
    FITS.append(dict(group=g, pair=p, slope=s, intercept=i0, R2=np.corrcoef(np.sqrt(d.v), d.j)[0, 1] ** 2))
    a.plot(np.sqrt(d.v), d.j, MK[p], color=GCOL[g], ms=2.8, mec="white" if p == "old" else GCOL[g], mfc=GCOL[g] if p == "old" else "white", mew=0.5)
    a.plot(xx, s * xx + i0, color=GCOL[g], ls=LS[p], lw=0.7)
a.plot(xx, K_FLAT * xx, ":", color="0.5", lw=0.7); a.set_xlim(0, 10.5); a.set_ylim(0, None)
a.set_xlabel("v$^{1/2}$ (mV s$^{-1}$)$^{1/2}$"); a.set_ylabel("|j| at −0.37 V (mA cm$^{-2}$)")
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"roughness_four_sqrt_v.{e}", bbox_inches="tight")
print(pd.DataFrame(FITS).round(3).to_string())

# ---- raw-data version (Yitong 2026-12-16): markers only, no line fits, no flat-electrode line
fig = plt.figure(figsize=(2.4, 2.0)); W, H = fig.get_size_inches(); a = fig.add_axes([0.45 / W, 0.36 / H, 1.75 / W, 1.4 / H])
for (g, p) in P:
    d = T[(T.group == g) & (T.pair == p)].sort_values("v")
    a.plot(np.sqrt(d.v), d.j, MK[p], color=GCOL[g], ms=2.8, mec="white" if p == "old" else GCOL[g], mfc=GCOL[g] if p == "old" else "none", mew=0.5, zorder=3 if p == "old" else 2)   # hollow squares so the 12.05 ALONG dot at 100 mV/s shows
a.set_xlim(0, 10.5); a.set_ylim(0, None); a.set_xlabel("v$^{1/2}$ (mV s$^{-1}$)$^{1/2}$"); a.set_ylabel("|j| at −0.37 V (mA cm$^{-2}$)")
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"roughness_four_sqrt_v_raw.{e}", bbox_inches="tight")
