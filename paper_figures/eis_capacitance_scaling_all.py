"""Capacitance at 10 mHz (before-actuation EIS, model-free: C = 1/(2 pi f |Z''|)) vs thickness for every construct with a before spectrum:
PPy film 1-6, ALONG 1-4, AGAINST 1-4, decell 1-4.  Area A = L0 x W (wetted, one face); volume = A x T, T = measured construct thickness
(for the tissues that is the whole tissue, not a PPy layer).  Dashed = the films' constant areal capacitance (median C/A of the six films).
Run: /opt/miniconda3/bin/python paper_figures/eis_capacitance_scaling_all.py"""
from pathlib import Path
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; M = OUT.parent / "11.03.26_BIG_DATA_MARATHON"
sys.path.insert(0, str(M / "code")); from samples import SAMPLES
GROUPS = {"PPy": ["pure_ppy"] + [f"pure_ppy_{i}" for i in range(2, 7)], "ALONG": ["along"] + [f"along_{i}" for i in range(2, 5)],
          "AGAINST": ["against"] + [f"against_{i}" for i in range(2, 5)], "Decell": ["decell"] + [f"decell_{i}" for i in range(2, 5)]}
GCOL = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "PPy": "#3b3b3b", "Decell": "#16a07a"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "ytick.right": True, "xtick.top": True, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
SP = pd.read_csv(M / "results/eis/eis_spectra.csv"); SP = SP[SP.stage == "before"]
rows = []
for g, ss in GROUPS.items():
    for s in ss:
        r = SP[SP["sample"] == s].sort_values("f_Hz").iloc[0]; S = SAMPLES[s]; A = S["L0_mm"] * S["W_mm"] / 100; T = S["T_mm"] * 1e3
        C = 1 / (2 * np.pi * r.f_Hz * abs(r.Zim_ohm)) * 1e3
        rows.append(dict(group=g, piece=s, T_um=T, A_cm2=A, C_mF=C, C_per_A_mF_cm2=C / A, C_per_V_F_cm3=C * 1e-3 / (A * T * 1e-4)))
D = pd.DataFrame(rows); D.to_csv(OUT / "eis_capacitance_scaling_all_data.csv", index=False, float_format="%.4g")
ca = D[D.group == "PPy"].C_per_A_mF_cm2.median(); tt = np.linspace(12, 180, 200)
PAN = [("C_mF", "C at 10 mHz (mF)", (0, 160), None), ("C_per_A_mF_cm2", "C / area (mF cm$^{-2}$)", (0, 1700), lambda t: ca + 0 * t),
       ("C_per_V_F_cm3", "C / volume (F cm$^{-3}$)", (0, 250), lambda t: ca * 1e-3 / (t * 1e-4))]
f = plt.figure(figsize=(4.6, 1.85)); W, H = f.get_size_inches()
for i, (k, t, yl, ref) in enumerate(PAN):
    a = f.add_axes([(0.45 + 1.55 * i) / W, 0.38 / H, 1.15 / W, 1.3 / H])
    if ref: a.plot(tt, ref(tt), color=GCOL["PPy"], lw=0.6, ls="--", zorder=1)
    for g in GROUPS:
        d = D[D.group == g]; a.plot(d.T_um, d[k], "o", ms=2.6, mfc="white", mec=GCOL[g], mew=0.7, zorder=3)
    a.set_xlim(0, 180); a.set_ylim(*yl); a.set_xlabel("thickness (µm)"); a.set_title(t, pad=3)
    if i == 0:
        for n, g in enumerate(GROUPS): a.text(6, yl[1] * (0.97 - 0.08 * n), g, color=GCOL[g], ha="left", va="top", fontsize=6)
for e in ("png", "pdf", "svg"): f.savefig(OUT / f"eis_capacitance_scaling_all.{e}", bbox_inches="tight")
print(D.to_string(float_format=lambda v: f"{v:.3g}")); print("film median C/A", round(ca))
print(D.groupby("group")[["C_mF", "C_per_A_mF_cm2", "C_per_V_F_cm3"]].median().round(1))
