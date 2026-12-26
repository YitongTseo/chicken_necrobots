"""Panel (a) of fig_capacitance_film_vs_construct, raw vs divided by wetted area (A = L0 x W, one face), side by side.
Same pieces (n = 3: PPy 2/4/5, ALONG 2-4, AGAINST 2-4), same 3-per-decade frequencies, 3-point-median C; dot = piece, line = group mean.
Data: fig_capacitance_film_vs_construct_freq_data.csv (from fig_capacitance_film_vs_construct.py, run that first).
Run: /opt/miniconda3/bin/python paper_figures/fig_capacitance_freq_area.py"""
from pathlib import Path
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; M = OUT.parent / "11.03.26_BIG_DATA_MARATHON"
sys.path.insert(0, str(M / "code")); from samples import SAMPLES
GCOL = {"PPy": "#3b3b3b", "ALONG": "#2a6fbb", "AGAINST": "#d9622b"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "ytick.right": True, "xtick.top": True, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.3, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
K = pd.read_csv(OUT / "fig_capacitance_film_vs_construct_freq_data.csv"); cols = [c for c in K.columns if c.startswith("C_") and c.endswith("Hz")]
FQ = np.array([float(c[2:-2]) for c in cols]); K["A_cm2"] = [SAMPLES[s]["L0_mm"] * SAMPLES[s]["W_mm"] / 100 for s in K.piece]
rows = []
f = plt.figure(figsize=(5.4, 1.95)); W, H = f.get_size_inches()
for i, (norm, lab, yl) in enumerate(((False, "C (mF)", 140), (True, "C / area (mF cm$^{-2}$)", 1700))):
    a = f.add_axes([(0.45 + 2.75 * i) / W, 0.38 / H, 2.25 / W, 1.3 / H])
    for j, g in enumerate(GCOL):
        k = K[K.group == g]; fx = FQ * 10 ** ((j - 1) * 0.045); V = k[cols].values / (k.A_cm2.values[:, None] if norm else 1)
        for v in V: a.plot(fx, v, "o", ms=2.2, mfc="white", mec=GCOL[g], mew=0.6, ls="none", zorder=3)
        a.plot(fx, V.mean(0), color=GCOL[g], lw=1.0, zorder=2)
        if norm: rows += [dict(group=g, f_Hz=f0, mean=m) for f0, m in zip(FQ, V.mean(0))]
    a.set_xscale("log"); a.set_xlim(14, 0.007); a.set_ylim(0, yl); a.set_ylabel(lab); a.set_xlabel("frequency (Hz)")
    a.set_xticks([10, 1, 0.1, 0.01]); a.set_xticklabels(["10", "1", "0.1", "0.01"])
    if i == 0:
        for n, g in enumerate(GCOL): a.text(12, yl * (0.95 - 0.086 * n), g, color=GCOL[g], ha="left", va="top", fontsize=6)
    f.text((0.0 + 2.75 * i) / W, 1.8 / H, "ab"[i], fontsize=8, fontweight="bold")
for e in ("png", "pdf", "svg"): f.savefig(OUT / f"fig_capacitance_freq_area.{e}", bbox_inches="tight")
R = pd.DataFrame(rows).pivot(index="f_Hz", columns="group", values="mean").sort_index(ascending=False); print(R.round(0))
print(K[["group", "piece", "A_cm2", "C_0.01Hz"]].assign(C_per_A=lambda d: d["C_0.01Hz"] / d.A_cm2).round(3).to_string())
