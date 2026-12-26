"""Composite figure: how the PPy film differs from the PPy-tissue constructs (before-actuation EIS, model-free; no fitted diffusion parameters; decell left out).
C = -1/(2 pi f Z''), each value = median of the spectrum point nearest f and its two neighbours (one-point spikes, e.g. ALONG 2 at 0.1 Hz, removed).
a  C from 10 Hz to 10 mHz (3 frequencies per decade), one dot per piece, line = group mean, n = 3 per type (ALONG 2-4, AGAINST 2-4, PPy 2/4/5, the set used in the other EIS paper figures).
b  C per wetted area (A = L0 x W, one face) vs thickness, same n = 3 actuation pieces.
c  C per volume (A x T; for tissues T = whole construct thickness) vs thickness, same pieces.  Dashed (b, c) = the three films' median areal capacitance held constant.
Run: /opt/miniconda3/bin/python paper_figures/fig_capacitance_film_vs_construct.py"""
from pathlib import Path
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; M = OUT.parent / "11.03.26_BIG_DATA_MARATHON"
sys.path.insert(0, str(M / "code")); from samples import SAMPLES
N3 = {"PPy": ["pure_ppy_2", "pure_ppy_4", "pure_ppy_5"], "ALONG": ["along_2", "along_3", "along_4"], "AGAINST": ["against_2", "against_3", "against_4"]}
ALL = {"PPy": ["pure_ppy"] + [f"pure_ppy_{i}" for i in range(2, 7)], "ALONG": ["along"] + [f"along_{i}" for i in range(2, 5)],
       "AGAINST": ["against"] + [f"against_{i}" for i in range(2, 5)]}
GCOL = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "PPy": "#3b3b3b", "Decell": "#16a07a"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "ytick.right": True, "xtick.top": True, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.3, "ytick.minor.size": 1.3, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
SP = pd.read_csv(M / "results/eis/eis_spectra.csv"); SP = SP[SP.stage == "before"].copy(); SP["C_mF"] = 1e3 / (2 * np.pi * SP.f_Hz * SP.Zim_ohm.abs())
def spec(s): return SP[SP["sample"] == s].sort_values("f_Hz")
def area(s): return SAMPLES[s]["L0_mm"] * SAMPLES[s]["W_mm"] / 100
rows = [dict(group=g, piece=s, n3=s in N3[g], T_um=SAMPLES[s]["T_mm"] * 1e3, A_cm2=area(s), C_mF=spec(s).C_mF.iloc[0]) for g, ss in ALL.items() for s in ss]
D = pd.DataFrame(rows); D["C_per_A"] = D.C_mF / D.A_cm2; D["C_per_V"] = D.C_mF * 1e-3 / (D.A_cm2 * D.T_um * 1e-4)
D.to_csv(OUT / "fig_capacitance_film_vs_construct_data.csv", index=False, float_format="%.4g")
ca = D[D.piece.isin(N3["PPy"])].C_per_A.median()

FQ = [10 ** e for e in np.arange(1, -2.01, -1 / 3)]          # 10 Hz -> 10 mHz, 3 per decade
def csm(sp, f0): i = np.argmin(abs(sp.f_Hz.values - f0)); return np.median(sp.C_mF.values[max(i - 1, 0):i + 2])   # median of the point and its neighbours (spike-proof)
K = pd.DataFrame([dict(group=g, piece=s, **{f"C_{f0:.3g}Hz": csm(spec(s), f0) for f0 in FQ}) for g, ss in N3.items() for s in ss])
K["ratio"] = K["C_0.01Hz"] / K["C_0.1Hz"]; K.to_csv(OUT / "fig_capacitance_film_vs_construct_freq_data.csv", index=False, float_format="%.4g")
f = plt.figure(figsize=(7.1, 1.95)); W, H = f.get_size_inches(); y0, ph = 0.38, 1.3
def ax(x, w): return f.add_axes([x / W, y0 / H, w / W, ph / H])
def box(a, x, v, c, w=0.22):
    lo, q1, md, q3, hi = np.percentile(v, [0, 25, 50, 75, 100])
    a.add_patch(plt.Rectangle((x - w / 2, q1), w, max(q3 - q1, 1e-9), facecolor=c, alpha=0.22, edgecolor=c, lw=0.5)); a.plot([x - w / 2, x + w / 2], [md, md], color=c, lw=1.0)
    a.plot([x, x], [lo, q1], color=c, lw=0.5); a.plot([x, x], [q3, hi], color=c, lw=0.5); a.plot([x] * len(v), v, "o", ms=2.0, mfc="white", mec=c, mew=0.6, zorder=3)
# a: every piece as a dot at 3 frequencies per decade (10 Hz -> 10 mHz), small log-offset per group; line = group mean
a = ax(0.42, 2.6)
for j, g in enumerate(N3):
    k = K[K.group == g]; off = 10 ** ((j - 1) * 0.045); fx = np.array(FQ) * off
    for _, r in k.iterrows(): a.plot(fx, [r[f"C_{f0:.3g}Hz"] for f0 in FQ], "o", ms=2.2, mfc="white", mec=GCOL[g], mew=0.6, ls="none", zorder=3)
    a.plot(fx, [k[f"C_{f0:.3g}Hz"].mean() for f0 in FQ], color=GCOL[g], lw=1.0, zorder=2)
a.set_xscale("log"); a.set_xlim(14, 0.007); a.set_ylim(0, 140); a.set_ylabel("C (mF)"); a.set_xlabel("frequency (Hz)")
a.set_xticks([10, 1, 0.1, 0.01]); a.set_xticklabels(["10", "1", "0.1", "0.01"])
for n, g in enumerate(N3): a.text(12, 133 - 12 * n, g, color=GCOL[g], ha="left", va="top", fontsize=6)
# c, d: scaling
tt = np.linspace(12, 180, 200)
for x, k, lab, yl, ref in ((3.75, "C_per_A", "C / area (mF cm$^{-2}$)", (0, 1700), ca + 0 * tt), (5.55, "C_per_V", "C / volume (F cm$^{-3}$)", (0, 250), ca * 1e-3 / (tt * 1e-4))):
    a = ax(x, 1.3); a.plot(tt, ref, color=GCOL["PPy"], lw=0.6, ls="--", zorder=1)
    for g in N3: d = D[D.piece.isin(N3[g])]; a.plot(d.T_um, d[k], "o", ms=2.4, mfc="white", mec=GCOL[g], mew=0.7, zorder=3)
    a.set_xlim(0, 180); a.set_ylim(*yl); a.set_xlabel("thickness (µm)"); a.set_ylabel(lab)
for x, L in zip((0.0, 3.2, 5.0), "abc"): f.text(x / W, (y0 + ph + 0.12) / H, L, fontsize=8, fontweight="bold")
for e in ("png", "pdf", "svg"): f.savefig(OUT / f"fig_capacitance_film_vs_construct.{e}", bbox_inches="tight")
print(D.groupby("group")[["C_mF", "C_per_A", "C_per_V"]].median().round(1))
print(K.to_string(float_format=lambda v: f"{v:.3g}"))
