"""Quick look (2026-12-16) at the 12.15/12.16 RuHex roughness CVs from the USB, next to the 12.05 runs.
Files: 12.15.26_roughness_RuHex/data/  (copied from the USB; pssession holds the methods)
  12.15 export "ALONG"            meas 1-8  = ALONG #1 (session name: "badtissue"), 15:20-17:00
  12.16 export "pure-ppy"         meas 9-16 = PPy film ("goodppy"), 18:10-19:50 on 12.15 (meas 1-8 repeated from the earlier export)
  12.16 export "along take two"   meas 0-8  = ALONG #2, 11:37-13:17 on 12.16
Rates from the session methods AND the stamp gaps (120 s equilibration + n_scans x 0.9 V / v): 100, 50, 10, 5, 2, 1, 0.5, 0.25 mV/s, then 10 mV/s repeat.
Window 0 -> -0.45 -> 0 V (12.05: 0 -> -0.4).  Last scan of each block.  Current shown RAW (mA): areas of the new pieces not yet given."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[3]; OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "11.03.26_BIG_DATA_MARATHON/code")); from marathon_pipeline import load_pot
sys.path.insert(0, str(ROOT / "paper_figures")); from piece_set import GCOL
N = ROOT / "12.15.26_roughness_RuHex/data"; O = ROOT / "12.05.26_roughness_RuHex/data/12.05.26-CV_curves_roughness_experiments_ALONG_tissue_finished_beforethat_purePPY_same_surface_area.csv"
R8 = [100, 50, 10, 5, 2, 1, 0.5, 0.25]
RUNS = {"ALONG #1 (12.15)": (N / "12.15.26-roughness-cv-sweep-ALONG-ppy-tissue.csv", dict(zip(range(1, 9), R8)), "ALONG"),
        "PPy film (12.15)": (N / "12.16.26-pure-ppy-roughness-cv-honestlylooksgreat.csv", dict(zip(range(9, 17), R8)), "PPy"),
        "ALONG #2 (12.16)": (N / "12.16-along-tissue-roughness-cv-taketwo.csv", dict(zip(range(0, 9), [None] + R8)), "ALONG"),
        "PPy film (12.05)": (O, {1: 100, 2: 50, 3: 20, 4: 10, 5: 5, 6: 2, 7: 1, 8: 0.5}, "PPy"),
        "ALONG (12.05)": (O, {11: 100, 12: 50, 13: 20, 14: 10, 15: 5, 16: 2, 17: 1, 18: 0.5}, "ALONG")}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"], "font.size": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.linewidth": 0.6,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "lines.linewidth": 0.7, "savefig.dpi": 300})
CM = plt.get_cmap("viridis"); RN = matplotlib.colors.LogNorm(0.25, 100); col = lambda r: CM(0.92 * RN(r))
cache = {}
def blocks(f):
    if f not in cache: cache[f] = load_pot(str(f))
    return cache[f]
def last(f, m):
    b = [b for b in blocks(f) if b["meas"] == m][-1]; return b["x"], b["i_uA"] * 1e-3
def javg(x, i, lo, hi):
    k = np.argmin(x); g = np.linspace(lo, hi, 5); fw = np.interp(g, x[:k][::-1], i[:k][::-1]); rv = np.interp(g, x[k:], i[k:]); return -np.mean((fw + rv) / 2), np.mean(rv - fw) / 2
fig, ax = plt.subplots(1, 6, figsize=(12, 2.3), gridspec_kw=dict(wspace=0.35)); rows = []
for a, (nm, (f, meas, g)) in zip(ax, RUNS.items()):
    for m, r in meas.items():
        if r is None: continue
        x, i = last(f, m); a.plot(x, i, color=col(r)); jv, jc = javg(x, i, -0.38, -0.36); rows.append(dict(run=nm, v=r, i_far_mA=jv, i_cap_mA=jc, i_min_mA=i.min()))
    a.set_title(nm, color=GCOL[g], fontsize=7); a.set_xlabel("E (V)")
ax[0].set_ylabel("i (mA, raw)")
T = pd.DataFrame(rows); T.to_csv(OUT / "quicklook_currents.csv", index=False, float_format="%.4g")
a = ax[5]
for nm, (f, meas, g) in RUNS.items():
    d = T[T.run == nm].sort_values("v"); a.plot(d.v, d.i_far_mA, "o-" if "12.05" not in nm else "s--", color=GCOL[g], ms=2.5, alpha=1 if "12.05" not in nm else 0.5, label=nm)
a.set(xscale="log", yscale="log", xlabel="v (mV/s)", ylabel="|i| mean of sweeps, −0.37 V (mA)"); a.legend(fontsize=4.5, frameon=False)
fig.savefig(OUT / "quicklook.png", bbox_inches="tight")
print(T.pivot(index="v", columns="run", values="i_far_mA").round(3).to_string())
print(T.pivot(index="v", columns="run", values="i_cap_mA").round(3).to_string())
