"""Headline comparison as figures (grouped bars, four samples) from results/comparison/compare_headline_table.csv
and results/eis/eis_table.csv + eis_fits.csv. Decell (no PPy) bars are the measurement floor."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, ORDER, RESULTS

OUT = RESULTS / "comparison"
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.color": "#e1e0d9", "axes.spines.top": False, "axes.spines.right": False})
T = pd.read_csv(OUT / "compare_headline_table.csv", index_col=0)
eis = pd.read_csv(RESULTS / "eis" / "eis_table.csv"); fits = pd.read_csv(RESULTS / "eis" / "eis_fits.csv")
fits = fits[fits.model == "R-Wo"]
COL = [SAMPLES[s]["color"] for s in ORDER]; NAMES = [SAMPLES[s]["short"] for s in ORDER]


def val(key, s):
    try: return float(T.loc[key, s])
    except (KeyError, ValueError): return np.nan


def grouped(a, keys, labels, title, ylab, logy=False, hatch_decell=True, fmt="{:.3g}"):
    """keys: list of row keys -> one group per key, four sample bars per group."""
    x = np.arange(len(keys)); w = 0.8 / len(ORDER)
    for j, s in enumerate(ORDER):
        vals = [val(k, s) for k in keys]
        bars = a.bar(x + (j - 1.5) * w, vals, w, color=COL[j], label=NAMES[j], hatch="///" if (s == "decell" and hatch_decell) else "", edgecolor="white", alpha=0.6 if s == "decell" else 1)
        for xi, v in zip(x + (j - 1.5) * w, vals):
            if np.isfinite(v): a.text(xi, v, fmt.format(v), ha="center", va="bottom", fontsize=6, rotation=90)
    a.set_xticks(x); a.set_xticklabels(labels, fontsize=8); a.set_title(title, fontsize=9.5); a.set_ylabel(ylab)
    if logy: a.set_yscale("log")


fig, ax = plt.subplots(3, 3, figsize=(17, 13))
grouped(ax[0, 0], ["LENGTH_CV5_strain_%", "LENGTH_step5s_strain_%", "LENGTH_step100s_strain_%", "LENGTH_step1500s_strain_%"],
        ["CV 5 mV/s", "steps 5 s", "steps 100 s", "step 1500 s"], "strain swing (LENGTH run)", "strain swing per cycle (%)", logy=True)
grouped(ax[0, 1], ["FORCE_CV5_stress_kPa", "FORCE_step5s_stress_kPa", "FORCE_step100s_stress_kPa", "FORCE_step1500s_stress_kPa"],
        ["CV 5 mV/s", "steps 5 s", "steps 100 s", "step 1500 s"], "stress swing (FORCE run)", "stress swing per cycle (kPa)", logy=True)
grouped(ax[0, 2], ["FORCE_pretension_kPa", "FORCE_pretension_mN"], ["pretension (kPa)", "pretension (mN)"], "pretension at the start of the FORCE run", "", logy=True, hatch_decell=False)
grouped(ax[1, 0], ["LENGTH_step100s_QV_C_cm3", "FORCE_step100s_QV_C_cm3", "LENGTH_CV5_QV_C_cm3", "FORCE_CV5_QV_C_cm3"],
        ["100 s step\n(LENGTH run)", "100 s step\n(FORCE run)", "CV 5 mV/s\n(LENGTH run)", "CV 5 mV/s\n(FORCE run)"], "cathodic charge per volume", "C/cm3", logy=True, hatch_decell=False)
grouped(ax[1, 1], ["LENGTH_step100s_strain_per_QV", "FORCE_step100s_stress_per_QV"], ["strain per Q_V\n(% per C/cm3)", "stress per Q_V\n(kPa per C/cm3)"],
        "mechanical output per unit volumetric charge, 100 s steps", "", logy=True)
grouped(ax[1, 2], ["LENGTH_tau_s", "FORCE_tau_s", "LENGTH_maxrate_100s_%_per_s", "FORCE_maxrate_100s_kPa_per_s"],
        ["tau LENGTH (s)", "tau FORCE (s)", "peak strain rate\n(%/s, 100 s)", "peak stress rate\n(kPa/s, 100 s)"], "kinetics of the -1 V step (slab-fit tau; peak rate in the first 60 s)", "", logy=True, hatch_decell=False)
grouped(ax[2, 0], ["LENGTH_net_change_%", "LENGTH_drift_unpowered_%_per_h"], ["net length change\nover the run (%)", "unpowered drift\nbefore protocol (%/h)"], "LENGTH run: background drift (+ = longer)", "", hatch_decell=False, fmt="{:+.2f}")
grouped(ax[2, 1], ["FORCE_net_change_kPa", "FORCE_drift_unpowered_kPa_per_h"], ["net stress change\nover the run (kPa)", "unpowered drift\nbefore protocol (kPa/h)"], "FORCE run: background drift (+ = tension rising)", "", hatch_decell=False, fmt="{:+.0f}")
# EIS before/after
a = ax[2, 2]; x = np.arange(3); w = 0.8 / 4
for j, s in enumerate(ORDER):
    e = eis[eis["sample"] == s]; f = fits[fits["sample"] == s]
    b = [e[e.stage == "before"].Rs_ohm.iloc[0], e[e.stage == "before"].Z_10mHz_ohm.iloc[0], f[f.stage == "before"].Rct.iloc[0]]
    af = [e[e.stage == "after"].Rs_ohm.iloc[0], e[e.stage == "after"].Z_10mHz_ohm.iloc[0], f[f.stage == "after"].Rct.iloc[0]]
    a.bar(x + (j - 1.5) * w, b, w * 0.48, color=COL[j], label=f"{NAMES[j]} before"); a.bar(x + (j - 1.5) * w + w * 0.5, af, w * 0.48, color=COL[j], alpha=0.5, hatch="//", edgecolor="white", label=f"{NAMES[j]} after")
    for xi, v in zip(x + (j - 1.5) * w, b): a.text(xi, v, f"{v:.0f}", ha="center", va="bottom", fontsize=5.5, rotation=90)
    for xi, v in zip(x + (j - 1.5) * w + w * 0.5, af): a.text(xi, v, f"{v:.0f}", ha="center", va="bottom", fontsize=5.5, rotation=90)
a.set_xticks(x); a.set_xticklabels(["Rs = Z'(50 kHz)", "|Z| at 10 mHz", "Rct (Randles + Warburg fit)"], fontsize=8); a.set_yscale("log"); a.set_ylabel("ohm")
a.set_title("EIS before (solid) vs after (hatched) the marathon", fontsize=9.5); a.legend(fontsize=5.5, ncol=2)
ax[0, 0].legend(fontsize=7)
fig.suptitle("Four-sample headline comparison, n = 1 per group. Hatched decell = raw ECM without PPy = measurement floor (its kPa values are inflated by its 0.024 mm thickness).", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(OUT / "compare_headline_figure.png"); plt.close(fig)
print("wrote", OUT / "compare_headline_figure.png")
