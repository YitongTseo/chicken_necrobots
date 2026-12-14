"""(1) Circuit diagram: Madden's conducting-polymer circuit with the added series resistance Rct (the model fitted in eis_madden_fit.py,
'Madden+Rct'):  Rs + [ CPE_DL || ( Rct + Z_d ) ],  Z_d = R_D coth(sqrt(j w tau_D)) / sqrt(j w tau_D)  (finite reflective diffusion; C_bulk = tau_D / R_D).
(2) Fitted parameters by group (mean +- SD across pieces, dots = pieces) for the BEFORE-actuation spectra, with a realism band per parameter.
Input: results/eis_madden/madden_fits.csv.  Outputs: results/eis_madden/{madden_rct_circuit.png, madden_rct_params.png, madden_rct_params.csv}
Run: /opt/miniconda3/bin/python code/eis_madden_params.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS, volume_cm3
OUT = RESULTS / "eis_madden"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
GC = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "PPy film": "#3b3b3b", "Decell": "#16a07a"}; NEW = "#c0392b"

# ---------------------------------------------------------------- (1) circuit
f, a = plt.subplots(figsize=(8.6, 4.4)); a.set_xlim(0, 11); a.set_ylim(-1.6, 4.2); a.axis("off"); a.set_aspect("equal")
def wire(x, y, c="k", lw=1.4): a.plot(x, y, color=c, lw=lw, solid_capstyle="round")
def resistor(x0, x1, y, c="k", lab=None, dy=0.55):
    n = 6; xs = np.linspace(x0, x1, 2 * n + 1); ys = y + np.r_[0, np.tile([0.18, -0.18], n)][: len(xs)]; ys[-1] = y; wire(xs, ys, c)
    if lab: a.text((x0 + x1) / 2, y + dy, lab, ha="center", fontsize=13, color=c, style="italic")
def capacitor(x, y, c="k", lab=None, cpe=False):
    for dx in (-0.08, 0.08):
        if cpe: wire([x + dx - 0.07, x + dx + 0.07], [y - 0.3, y + 0.3], c)
        else: wire([x + dx, x + dx], [y - 0.3, y + 0.3], c)
    if lab: a.text(x, y + 0.5, lab, ha="center", fontsize=13, color=c, style="italic")
# nodes: left 1.2, right 7.2; top branch y=3, bottom y=1.2
wire([0.3, 1.2], [2.1, 2.1]); wire([1.2, 1.2], [1.2, 3.0]); wire([7.2, 7.2], [1.2, 3.0]); wire([7.2, 7.9], [2.1, 2.1])
wire([1.2, 4.12], [3, 3]); capacitor(4.2, 3, lab="CPE$_{DL}$", cpe=True); wire([4.28, 7.2], [3, 3])
wire([1.2, 1.7], [1.2, 1.2]); resistor(1.7, 3.1, 1.2, c=NEW, lab="R$_{ct}$  (added)"); wire([3.1, 3.7], [1.2, 1.2], c="k")
# Z_d drawn as what it is: a transmission line (ladder) - the ionic resistance R_D is SPREAD along the film, with a slice of C_bulk at every step
wire([3.1, 3.7], [1.2, 1.2]); xs = np.linspace(3.7, 6.3, 4)
for x0, x1 in zip(xs[:-1], xs[1:]):
    n = 4; xx = np.linspace(x0 + 0.08, x1 - 0.08, 2 * n + 1); yy = 1.2 + np.r_[0, np.tile([0.12, -0.12], n)][: len(xx)]; yy[-1] = 1.2; wire(xx, yy); wire([x0, x0 + 0.08], [1.2, 1.2]); wire([x1 - 0.08, x1], [1.2, 1.2])
for x in xs[1:]:
    wire([x, x], [1.2, 0.95]); wire([x - 0.18, x + 0.18], [0.95, 0.95]); wire([x - 0.18, x + 0.18], [0.85, 0.85]); wire([x, x], [0.85, 0.6])
wire([xs[1], 7.2], [0.6, 0.6]); wire([7.2, 7.2], [0.6, 1.2])          # top rail = ions in the pores (ends at the back face: closed); bottom rail = the polymer (electrons), back to the node
a.add_patch(plt.Rectangle((3.6, 0.4), 2.95, 1.45, fill=False, ls="--", lw=1, ec="0.4"))
a.text(5.0, 1.52, "R$_D$: ion path through the film", ha="center", fontsize=9.5, style="italic"); a.text(5.0, 0.12, "Z$_d$: C$_{bulk}$ in slices at every depth; lower rail = polymer", ha="center", fontsize=10)
resistor(7.9, 9.3, 2.1, lab="R$_s$"); wire([9.3, 10.2, 10.2], [2.1, 2.1, -0.9]); wire([0.3, 0.3], [2.1, -0.9])
wire([0.3, 4.7], [-0.9, -0.9]); wire([5.7, 10.2], [-0.9, -0.9]); a.add_patch(plt.Circle((5.2, -0.9), 0.5, fill=False, lw=1.4)); a.text(5.2, -0.9, "V", ha="center", va="center", fontsize=16)
a.text(5.5, 3.95, "Madden's circuit + a series resistance R$_{ct}$ (red), as fitted", ha="center", fontsize=12)
f.savefig(OUT / "madden_rct_circuit.png"); plt.close(f)
# second arrangement (Albery & Mount 1994, electrons much faster than ions): the Rct || CPE arc in SERIES with Z_d
f, a = plt.subplots(figsize=(8.6, 3.6)); a.set_xlim(0, 11); a.set_ylim(-1.6, 3.2); a.axis("off"); a.set_aspect("equal")
wire([0.3, 0.9], [1.2, 1.2]); wire([0.9, 0.9], [0.6, 1.8]); wire([0.9, 1.6], [1.8, 1.8]); resistor(1.6, 2.8, 1.8, c=NEW, lab="R$_{ct}$", dy=0.35); wire([2.8, 3.5], [1.8, 1.8])
wire([0.9, 2.12], [0.6, 0.6]); capacitor(2.2, 0.6, cpe=True); a.text(2.2, -0.05, "CPE$_{DL}$", ha="center", fontsize=12, style="italic"); wire([2.28, 3.5], [0.6, 0.6]); wire([3.5, 3.5], [0.6, 1.8]); wire([3.5, 4.0], [1.2, 1.2])
xs = np.linspace(4.0, 6.6, 4)
for x0, x1 in zip(xs[:-1], xs[1:]):
    n = 4; xx = np.linspace(x0 + 0.08, x1 - 0.08, 2 * n + 1); yy = 1.2 + np.r_[0, np.tile([0.12, -0.12], n)][: len(xx)]; yy[-1] = 1.2; wire(xx, yy); wire([x0, x0 + 0.08], [1.2, 1.2]); wire([x1 - 0.08, x1], [1.2, 1.2])
for x in xs[1:]:
    wire([x, x], [1.2, 0.95]); wire([x - 0.18, x + 0.18], [0.95, 0.95]); wire([x - 0.18, x + 0.18], [0.85, 0.85]); wire([x, x], [0.85, 0.6])
wire([xs[1], 7.2], [0.6, 0.6]); wire([7.2, 7.2], [0.6, 1.2]); a.add_patch(plt.Rectangle((3.9, 0.4), 2.95, 1.45, fill=False, ls="--", lw=1, ec="0.4")); a.text(5.3, 2.05, "Z$_d$", ha="center", fontsize=12, style="italic")
wire([7.2, 7.9], [1.2, 1.2]); resistor(7.9, 9.3, 1.2, lab="R$_s$"); wire([9.3, 10.2, 10.2], [1.2, 1.2, -0.9]); wire([0.3, 0.3], [1.2, -0.9])
wire([0.3, 4.7], [-0.9, -0.9]); wire([5.7, 10.2], [-0.9, -0.9]); a.add_patch(plt.Circle((5.2, -0.9), 0.5, fill=False, lw=1.4)); a.text(5.2, -0.9, "V", ha="center", va="center", fontsize=16)
a.text(5.5, 2.85, "Series form (Albery & Mount 1994, electrons much faster than ions): R$_s$ + (R$_{ct}$ || CPE) + Z$_d$", ha="center", fontsize=11.5)
f.savefig(OUT / "madden_rct_circuit_series.png"); plt.close(f)

# ---------------------------------------------------------------- (2) parameters
F = pd.read_csv(OUT / "madden_fits.csv"); F = F[F.model == "Madden+Rct"].copy()
F["group"] = F.group.replace({"PPy": "PPy film"})
F["vol_cm3"] = F.piece.map(lambda s: volume_cm3(SAMPLES[s])); F["C_bulk_F_cm3"] = F.C_bulk_mF / 1e3 / F.vol_cm3
F["D_app_cm2_s"] = (F.T_mm / 20) ** 2 / F.tau_D_s; F["Q_dl_mF"] = F.Q_dl * 1e3
F["identifiable"] = ~F.at_bound
P = [("Rs_ohm", "R$_s$ (Ω)", True, (10, 1000), "Electrolyte + contacts: 10–1000 Ω expected"),
     ("Rct_ohm", "R$_{ct}$ (Ω)", True, (5, 1000), "Charge transfer / contact: 5–1000 Ω expected"),
     ("n_dl", "CPE$_{DL}$ exponent n", False, (0.7, 1.0), "A real double layer has n ≈ 0.7–1"),
     ("Q_dl_mF", "CPE$_{DL}$ Q (mF s$^{n-1}$)", True, None, "Only comparable when n ≈ 1"),
     ("R_D_ohm", "R$_D$ (Ω)", True, (10, 2000), "Ionic resistance of the film: 10–2000 Ω"),
     ("tau_D_s", "τ$_D$ (s)", True, (1, 100), "Square-wave τ is 11–34 s"),
     ("C_bulk_mF", "C$_{bulk}$ = τ$_D$/R$_D$ (mF)", True, (30, 300), "CV at 5 mV/s gives 40–140 mF"),
     ("C_bulk_F_cm3", "C$_{bulk}$ per volume (F cm$^{-3}$)", True, (40, 300), "PPy literature ~100 F/cm³"),
     ("D_app_cm2_s", "D$_{app}$ = (T/2)²/τ$_D$ (cm² s$^{-1}$)", True, (1e-9, 1e-6), "Ions in PPy: ~1e-9–1e-6 cm²/s")]
f, ax = plt.subplots(3, 3, figsize=(13, 10.5)); groups = list(GC)
for a, (col, lab, logy, band, note) in zip(ax.flat, P):
    if band: a.axhspan(*band, color="#e8f2e8", lw=0, zorder=0)
    for j, g in enumerate(groups):
        w = F[F.group == g]; ok = w[w.identifiable]; v = ok[col].values
        if len(v): a.bar(j, v.mean(), 0.6, color=GC[g], alpha=0.25, edgecolor=GC[g], zorder=1)
        if len(v) > 1: a.errorbar(j, v.mean(), v.std(ddof=1), color=GC[g], capsize=4, lw=1.2, zorder=3)
        a.plot([j] * len(ok), ok[col], "o", mfc="white", mec=GC[g], mew=1, ms=6, zorder=4)
        bad = w[~w.identifiable]; a.plot([j] * len(bad), bad[col], "x", color=GC[g], ms=7, mew=1.5, zorder=4)
    if logy: a.set_yscale("log")
    a.set_xticks(range(len(groups))); a.set_xticklabels(groups, fontsize=9); a.set_title(lab, fontsize=11); a.text(0.02, 0.97, note, transform=a.transAxes, fontsize=8, va="top", color="0.35")
f.text(0.5, -0.01, "Bars = mean ± SD of the pieces with a well-determined fit (open circles); × = fit ran to a parameter bound (decell 3, 4), left out of the mean. Green band = physically plausible range.", ha="center", fontsize=9)
f.tight_layout(); f.savefig(OUT / "madden_rct_params.png"); plt.close(f)
S = F.groupby("group")[[c for c, *_ in P]].agg(["mean", "std", "count"]); F.to_csv(OUT / "madden_rct_params.csv", index=False, float_format="%.4g")
pd.set_option("display.width", 250); print(F[["piece", "identifiable"] + [c for c, *_ in P]].to_string(float_format=lambda v: f"{v:.3g}"))
