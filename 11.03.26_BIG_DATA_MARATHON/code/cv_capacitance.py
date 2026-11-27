"""Apparent capacitance from the scan-rate CVs, all pieces (results/all_pieces/{FORCE,LENGTH}_cv_scan_rate.csv):
   C_hw  = loop half-width current / scan rate           (uA / (mV/s) = mF)   - the capacitive plateau reading
   C_Q   = cathodic charge per cycle / 2 V window        (mC / V = mF)        - the total charge passed on the reducing sweep
both also per volume (F/cm3, piece L0 x W x T). One line per piece coloured by type, with the per-type mean +- sd at each rate.
Outputs results/all_pieces/cv_capacitance.png, cv_capacitance.csv, cv_capacitance_by_type.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS
OUT = RESULTS / "all_pieces"
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.color": "#e1e0d9", "axes.spines.top": False, "axes.spines.right": False})
TYPE_COL = {"PPy": "#1a1a19", "decell": "#1baf7a", "ALONG": "#2a78d6", "AGAINST": "#eb6834"}
name_of = {f"{v['short']} ({v['date'][5:]})": k for k, v in SAMPLES.items()}
rows = []
for mode in ("FORCE", "LENGTH"):
    d = pd.read_csv(OUT / f"{mode}_cv_scan_rate.csv"); d["run_mode"] = mode
    d["sample"] = d.run.map(name_of); d["type"] = d.run.str.split(" ").str[0]
    vol = d["sample"].map(lambda s: SAMPLES[s]["L0_mm"] * SAMPLES[s]["W_mm"] * SAMPLES[s]["T_mm"] * 1e-3)          # cm3
    d["C_hw_mF"] = d.half_width_uA_mean / d.rate_mV_s; d["C_hw_F_per_cm3"] = d.C_hw_mF * 1e-3 / vol
    d["C_Q_mF"] = d.Q_cath_C_per_cm3 * vol / 2.0 * 1e3; d["C_Q_F_per_cm3"] = d.Q_cath_C_per_cm3 / 2.0                  # 2 V window (-1 .. +1 V)
    d["vol_cm3"] = vol; rows.append(d)
D = pd.concat(rows); D = D[~D.label.str.contains("cond")]
D.to_csv(OUT / "cv_capacitance.csv", index=False)
T = D.groupby(["type", "rate_mV_s"]).agg(C_hw_mF=("C_hw_mF", "mean"), C_hw_mF_sd=("C_hw_mF", "std"), C_hw_F_per_cm3=("C_hw_F_per_cm3", "mean"), C_hw_F_per_cm3_sd=("C_hw_F_per_cm3", "std"),
                                         C_Q_mF=("C_Q_mF", "mean"), C_Q_mF_sd=("C_Q_mF", "std"), C_Q_F_per_cm3=("C_Q_F_per_cm3", "mean"), C_Q_F_per_cm3_sd=("C_Q_F_per_cm3", "std"), n=("run", "size")).reset_index()
T.to_csv(OUT / "cv_capacitance_by_type.csv", index=False)
fig, ax = plt.subplots(2, 2, figsize=(14, 9.5), sharex=True)
for a, (col, lab) in zip(ax.flat, (("C_hw_mF", "half-width / scan rate (mF)"), ("C_hw_F_per_cm3", "half-width / scan rate, per volume (F/cm3)"), ("C_Q_mF", "cathodic charge / 2 V window (mF)"), ("C_Q_F_per_cm3", "cathodic charge / 2 V, per volume (F/cm3)"))):
    for (run, mode), g in D.groupby(["run", "run_mode"]):
        g = g.sort_values("rate_mV_s"); c = TYPE_COL[run.split(" ")[0]]
        a.loglog(g.rate_mV_s, g[col], "-" if mode == "LENGTH" else ":", color=c, lw=0.9, alpha=0.45, marker="o" if mode == "LENGTH" else "s", ms=3.5, mfc=c if mode == "LENGTH" else "white", label=f"{run} {mode}")
    for t, g in T.groupby("type"):
        a.errorbar(g.rate_mV_s * (1.03 if t in ("ALONG", "PPy") else 0.97), g[col], yerr=g[col + "_sd"].fillna(0), fmt="D", color=TYPE_COL[t], ms=6, capsize=3, lw=1.6, label=f"{t}: mean +- sd (n = {int(g.n.max())} runs)")
    a.set_ylabel(lab); a.set_title(lab, fontsize=9.5)
for a in ax[1]: a.set_xlabel("scan rate (mV/s)")
h, l = ax[0, 0].get_legend_handles_labels(); ax[0, 1].legend(h, l, fontsize=6.2, ncol=2, loc="lower left")
fig.suptitle("Apparent capacitance from the +-1 V scan-rate CVs, all pieces (thin lines: pieces, LENGTH solid / FORCE dotted; diamonds: per-type mean +- sd). Large-signal, not the EIS small-signal value.", fontsize=9.5)
fig.tight_layout(); fig.savefig(OUT / "cv_capacitance.png", dpi=150); plt.close(fig)
pd.set_option("display.width", 200); print(T.pivot_table(index="type", columns="rate_mV_s", values=["C_hw_mF", "C_hw_F_per_cm3", "C_Q_mF", "C_Q_F_per_cm3"]).round(1).to_string())
