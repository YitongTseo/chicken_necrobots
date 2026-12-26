"""Capacitance per wetted area vs frequency: all six PPy films vs the PPy-tissue constructs, ALONG and AGAINST pooled
(pooling justified by eis_params_summary: ALONG and AGAINST share Rs, Rct, sigma_W and C within the spread of the pieces).
PPy 1-6 (n = 6) vs ALONG 2-4 + AGAINST 2-4 (the n = 3 actuation sets, pooled n = 6).  C = -1/(2 pi f Z''), 5-point running median at every measured
frequency 10 Hz -> 10 mHz, divided by A = L0 x W (one face; dimensions as in samples.py, being re-measured 2026-12-16).
Line = group mean, band = ±1 SD (film grey fill; constructs blue/orange cross-hatch; construct line striped blue/orange = pooled).  No significance marks in the figure (Yitong 2026-12-16);
two-sided Mann-Whitney U per frequency (uncorrected) is written to _stats.csv only.
Run: /opt/miniconda3/bin/python paper_figures/fig_capacitance_area_pooled.py"""
from pathlib import Path
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
OUT = Path(__file__).resolve().parent; M = OUT.parent / "11.03.26_BIG_DATA_MARATHON"
sys.path.insert(0, str(M / "code")); from samples import SAMPLES
FILM = ["pure_ppy"] + [f"pure_ppy_{i}" for i in range(2, 7)]
CON = {"ALONG": ["along_2", "along_3", "along_4"], "AGAINST": ["against_2", "against_3", "against_4"]}   # n = 3 actuation sets, pooled n = 6 (Yitong 2026-12-16)
GCOL = {"PPy": "#3b3b3b", "ALONG": "#2a6fbb", "AGAINST": "#d9622b"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "ytick.right": True, "xtick.top": True, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.3, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
SP = pd.read_csv(M / "results/eis/eis_spectra.csv"); SP = SP[SP.stage == "before"].copy(); SP["C_mF"] = 1e3 / (2 * np.pi * SP.f_Hz * SP.Zim_ohm.abs())
FQ = np.sort(SP[(SP["sample"] == FILM[0]) & (SP.f_Hz <= 10.5)].f_Hz.values)[::-1]          # every measured frequency, 10 Hz -> 10 mHz
def cpa(s):
    d = SP[SP["sample"] == s].sort_values("f_Hz"); A = SAMPLES[s]["L0_mm"] * SAMPLES[s]["W_mm"] / 100
    return np.array([np.median(d.C_mF.values[max(i - 2, 0):i + 3]) for i in (int(np.argmin(abs(d.f_Hz.values - f0))) for f0 in FQ)]) / A
Vf = np.array([cpa(s) for s in FILM]); Vc = {g: np.array([cpa(s) for s in ss]) for g, ss in CON.items()}; Vca = np.vstack(list(Vc.values()))
P = np.array([mannwhitneyu(Vf[:, k], Vca[:, k]).pvalue for k in range(len(FQ))])
pd.DataFrame([dict(piece=s, group="PPy film", **{f"C_per_A_{f0:.3g}Hz": v for f0, v in zip(FQ, cpa(s))}) for s in FILM] +
             [dict(piece=s, group=g, **{f"C_per_A_{f0:.3g}Hz": v for f0, v in zip(FQ, cpa(s))}) for g, ss in CON.items() for s in ss]).to_csv(OUT / "fig_capacitance_area_pooled_data.csv", index=False, float_format="%.4g")
pd.DataFrame(dict(f_Hz=FQ, film_mean=Vf.mean(0), film_sd=Vf.std(0, ddof=1), construct_mean=Vca.mean(0), construct_sd=Vca.std(0, ddof=1), ratio=Vca.mean(0) / Vf.mean(0), mannwhitney_p=P)).to_csv(OUT / "fig_capacitance_area_pooled_stats.csv", index=False, float_format="%.4g")
f = plt.figure(figsize=(3.4, 2.1)); W, H = f.get_size_inches(); a = f.add_axes([0.5 / W, 0.4 / H, 2.75 / W, 1.6 / H])
plt.rcParams["hatch.linewidth"] = 0.4
m, sd = Vf.mean(0), Vf.std(0, ddof=1); a.fill_between(FQ, m - sd, m + sd, color=GCOL["PPy"], alpha=0.2, lw=0); a.plot(FQ, m, color=GCOL["PPy"], lw=1.1)
m, sd = Vca.mean(0), Vca.std(0, ddof=1)                                           # pooled band: blue / orange cross-hatch
a.fill_between(FQ, m - sd, m + sd, facecolor="none", edgecolor=GCOL["ALONG"], hatch="//////", lw=0, alpha=0.45)
a.fill_between(FQ, m - sd, m + sd, facecolor="none", edgecolor=GCOL["AGAINST"], hatch=6 * "\\", lw=0, alpha=0.45)
a.plot(FQ, m, color=GCOL["ALONG"], lw=1.3); a.plot(FQ, m, color=GCOL["AGAINST"], lw=1.3, ls=(0, (2.5, 2.5)))
ymax = max((Vf.mean(0) + Vf.std(0, ddof=1)).max(), (Vca.mean(0) + Vca.std(0, ddof=1)).max())
a.set_xscale("log"); a.set_xlim(12, 0.0085); a.set_ylim(0, ymax * 1.15); a.set_xlabel("frequency (Hz)"); a.set_ylabel("C / area (mF cm$^{-2}$)")
a.set_xticks([10, 1, 0.1, 0.01]); a.set_xticklabels(["10", "1", "0.1", "0.01"])
a.text(10, ymax * 1.1, f"PPy film (n = {len(FILM)})", color=GCOL["PPy"], ha="left", va="top", fontsize=6)
a.text(10, ymax * 0.99, "ALONG", color=GCOL["ALONG"], ha="left", va="top", fontsize=6); a.text(4.3, ymax * 0.99, "+", ha="left", va="top", fontsize=6)
a.text(3.6, ymax * 0.99, f"AGAINST (n = {len(Vca)})", color=GCOL["AGAINST"], ha="left", va="top", fontsize=6)
for e in ("png", "pdf", "svg"): f.savefig(OUT / f"fig_capacitance_area_pooled.{e}", bbox_inches="tight")
st = pd.read_csv(OUT / "fig_capacitance_area_pooled_stats.csv"); print(st.iloc[::3].round(3).to_string())
