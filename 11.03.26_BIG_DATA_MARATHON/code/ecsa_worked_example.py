"""
Worked example of the ECSA calculation, step by step, on one CV (ALONG #2, LENGTH run, 2.5 mV/s).

Panel 1: the CV, with the gap between the forward and return sweep shaded.
Panel 2: half that gap at every potential = the charging current; its average over the window is i_c.
Panel 3: capacitance C = i_c / scan rate at every scan rate of this run; the slowest scan is the one used.
Panel 4: the arithmetic: ECSA = C / C_s.
Same numbers and constants as ecsa_from_cv.py (which then averages the piece's FORCE and LENGTH runs).
Output: results/ecsa/ecsa_worked_example.png
"""
import sys, pickle
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS
from ecsa_from_cv import C_S_UF_CM2, RATE_REF

OUT = RESULTS / "ecsa"; SAMPLE, MODE = "along_2", "LENGTH"
plt.rcParams.update({"figure.dpi": 130, "font.size": 9.5, "axes.grid": True, "grid.color": "#e1e0d9", "axes.spines.top": False, "axes.spines.right": False})
S = SAMPLES[SAMPLE]; COL = S["color"]; A = S["L0_mm"] * S["W_mm"] / 100
r = pickle.load(open(RESULTS / SAMPLE / f"{MODE}_res.pkl", "rb")); cv = r["cv"]; cv = cv[~cv.label.str.contains("cond")]
last = cv.groupby("rate_mV_s", sort=True).tail(1)
row = last[last.rate_mV_s == RATE_REF].iloc[0]; c = r["cv_curves"][int(row.block)]
EG = c["EG"]; up = (c["sym"] + c["half"]) / 1e3; down = (c["sym"] - c["half"]) / 1e3; half = c["half"]            # mA, mA, uA
i_c = half.mean(); C_mF = i_c / RATE_REF; ecsa = C_mF * 1e-3 / (C_S_UF_CM2 * 1e-6); rf = ecsa / A

fig, ax = plt.subplots(1, 4, figsize=(21, 5.6), gridspec_kw=dict(width_ratios=[1.15, 1, 1, 0.95]))
a = ax[0]
a.fill_between(EG, down, up, color=COL, alpha=0.18, lw=0, label="gap between the two sweeps")
a.plot(EG, up, color=COL, lw=1.6, label="sweep going up (-1 V to +1 V)"); a.plot(EG, down, color=COL, lw=1.6, ls="--", label="sweep coming back down")
k = int(np.argmin(np.abs(EG - 0.0))); a.annotate("", xy=(EG[k], up[k]), xytext=(EG[k], down[k]), arrowprops=dict(arrowstyle="<->", color="0.15", lw=1.2))
a.text(EG[k] + 0.04, (up[k] + down[k]) / 2, f"gap = {(up[k] - down[k]) * 1e3:.0f} uA\nhalf of it = {half[k]:.0f} uA", fontsize=8.5, va="center")
a.axhline(0, color="0.6", lw=0.6); a.set_xlim(-1, 1); a.set_xlabel("potential (V)"); a.set_ylabel("current (mA)"); a.legend(fontsize=7.5, loc="upper left")
a.set_title(f"1. Take one CV ({RATE_REF:g} mV/s)\nand measure the gap between the two sweeps", fontsize=10)

a = ax[1]
a.plot(EG, half, color=COL, lw=1.6); a.axhline(i_c, color="0.15", ls="--", lw=1.1); a.fill_between(EG, 0, half, color=COL, alpha=0.12, lw=0)
a.text(-0.93, i_c * 1.03, f"average  i_c = {i_c:.0f} uA", fontsize=9, va="bottom")
a.set_xlim(-1, 1); a.set_ylim(0, half.max() * 1.15); a.set_xlabel("potential (V)"); a.set_ylabel("charging current = half the gap (uA)")
a.set_title("2. Half the gap is the charging current;\naverage it over the window", fontsize=10)

a = ax[2]
rates = last.rate_mV_s.values; Cs = last.half_width_uA_mean.values / rates
a.loglog(rates, Cs, "o-", color=COL, ms=5, lw=1.3); a.plot(RATE_REF, C_mF, "o", ms=13, mfc="none", mec="0.1", mew=1.6)
a.annotate(f"C = {i_c:.0f} uA / {RATE_REF:g} mV/s\n   = {C_mF:.0f} mF", (RATE_REF, C_mF), xytext=(9, C_mF * 0.75), fontsize=9, arrowprops=dict(arrowstyle="->", color="0.2"))
a.set_xlabel("scan rate (mV/s)"); a.set_ylabel("capacitance C = i_c / scan rate (mF)")
a.set_title("3. Divide by the scan rate to get capacitance;\nuse the slowest scan (most of the material reached)", fontsize=10)

a = ax[3]; a.axis("off")
lines = [("4. Convert capacitance to area", 0.95, 11, "bold"),
         (f"capacitance  C = {C_mF:.0f} mF", 0.80, 10.5, "normal"),
         (f"smooth surface stores  C_s = {C_S_UF_CM2:g} uF per cm2  (assumed)", 0.70, 10.5, "normal"),
         (f"ECSA = C / C_s = {C_mF:.0f} mF / {C_S_UF_CM2:g} uF/cm2", 0.56, 10.5, "normal"),
         (f"        = {ecsa:,.0f} cm2", 0.47, 12.5, "bold"),
         ("For PPy this is an equivalent area: the charge is stored\nthrough the film volume, not only at a surface.\nThe piece's reported value averages its two runs.", 0.04, 8.5, "normal")]
for txt, y, fs, w in lines: a.text(0.0, y, txt, transform=a.transAxes, fontsize=fs, weight=w, va="top")
fig.suptitle(f"How the ECSA estimate is calculated: worked example on {S['short']} ({MODE} run)", y=0.995, fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "ecsa_worked_example.png", dpi=200); plt.close(fig)
print(f"i_c {i_c:.1f} uA, C {C_mF:.1f} mF, ECSA {ecsa:.0f} cm2; wrote", OUT / "ecsa_worked_example.png")
