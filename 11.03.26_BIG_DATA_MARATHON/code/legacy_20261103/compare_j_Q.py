"""
Volumetric current density j (A/cm3) and charge density Q_V (C/cm3) across the four samples, and strain / stress
normalised by both.  j_peak = max |i| in the block / volume; j_plateau = |i| in the last 10 % of the -1 V hold / volume;
Q_V = cathodic charge per half-cycle / volume (steps: -1 V step; CVs: cathodic branch).  Volume = L0 x W x T of the
actuated piece.  Outputs: results/comparison/compare_j_Q.png, compare_j_Q_bars.png, compare_j_Q_table.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, ORDER, RESULTS, volume_cm3

OUT = RESULTS / "comparison"
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.color": "#e1e0d9", "axes.spines.top": False, "axes.spines.right": False})
MODES = {"LENGTH": ("strain", "%"), "FORCE": ("stress", "kPa")}
rows = []
for s in ORDER:
    vol = volume_cm3(SAMPLES[s])
    for m, (name, un) in MODES.items():
        p = RESULTS / s / f"{m}_"; cv = pd.read_csv(f"{p}cv_scan_rate.csv"); sw = pd.read_csv(f"{p}square_wave_swing.csv"); st = pd.read_csv(f"{p}square_wave_steps.csv")
        nc = cv[~cv.label.str.contains("cond")]; last = nc.loc[nc.groupby("rate_mV_s").block.idxmax()]
        for _, r in last.iterrows():
            rows.append(dict(sample=s, mode=m, kind="CV", x=r.rate_mV_s, f_Hz=r.rate_mV_s / 4000, j_peak=r.i_peak_A_per_cm3, j_plateau=np.nan,
                             Q_V=r.Q_cath_C_per_cm3, swing=r.swing_norm, unit=un))
        for _, r in sw.iterrows():
            neg = st[(st.block == r.block) & (st.E_V < 0)]
            rows.append(dict(sample=s, mode=m, kind="step", x=r.half_s, f_Hz=r.f_Hz, j_peak=neg.i_peak_uA.abs().mean() * 1e-6 / vol,
                             j_plateau=neg.i_plateau_uA.abs().mean() * 1e-6 / vol, Q_V=r.Q_neg_C_per_cm3, swing=r.swing_cycle_norm, unit=un))
df = pd.DataFrame(rows); df["swing_per_Q"] = df.swing / df.Q_V; df["swing_per_j"] = df.swing / df.j_peak
df.to_csv(OUT / "compare_j_Q_table.csv", index=False)

fig, ax = plt.subplots(3, 2, figsize=(14, 13))
for j, m in enumerate(("LENGTH", "FORCE")):
    name, un = MODES[m]
    for s in ORDER:
        S = SAMPLES[s]; d = df[(df["sample"] == s) & (df["mode"] == m)]; stp, cvd = d[d.kind == "step"], d[d.kind == "CV"]
        mk = "s-" if s != "decell" else "s--"
        a = ax[0, j]
        a.loglog(stp.f_Hz, stp.j_peak, mk, color=S["color"], ms=4, lw=1.2, label=f"{S['short']} steps, peak")
        a.loglog(stp.f_Hz, stp.j_plateau, "v:", color=S["color"], ms=4, lw=1, mfc="none", label=f"{S['short']} steps, plateau")
        a.loglog(cvd.f_Hz, cvd.j_peak, "o:", color=S["color"], ms=4, lw=1, mfc="none", label=f"{S['short']} CV peak")
        ax[1, j].loglog(stp.f_Hz, stp.swing_per_Q, mk, color=S["color"], ms=4, lw=1.2, label=f"{S['short']} steps"); ax[1, j].loglog(cvd.f_Hz, cvd.swing_per_Q, "o:", color=S["color"], ms=4, mfc="none", lw=1, label=f"{S['short']} CVs")
        ax[2, j].loglog(stp.f_Hz, stp.swing_per_j, mk, color=S["color"], ms=4, lw=1.2, label=f"{S['short']} steps"); ax[2, j].loglog(cvd.f_Hz, cvd.swing_per_j, "o:", color=S["color"], ms=4, mfc="none", lw=1, label=f"{S['short']} CVs")
    ax[0, j].set_title(f"{m} run: volumetric current density j", fontsize=9.5); ax[0, j].set_ylabel("j (A/cm3)"); ax[0, j].legend(fontsize=6, ncol=2)
    ax[1, j].set_title(f"{m}: {name} swing per unit charge density", fontsize=9.5); ax[1, j].set_ylabel(f"{name} / Q_V  ({un} per C/cm3)"); ax[1, j].legend(fontsize=6.5, ncol=2)
    ax[2, j].set_title(f"{m}: {name} swing per unit peak current density", fontsize=9.5); ax[2, j].set_ylabel(f"{name} / j_peak  ({un} per A/cm3)"); ax[2, j].legend(fontsize=6.5, ncol=2)
    for a in ax[:, j]: a.set_xlabel("f (Hz)   [steps 1/(2 x hold); CV = scan rate / 4 V]")
fig.suptitle("j and Q normalisation across samples (volume = L0 x W x T of the actuated piece; decell = no-PPy control)", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(OUT / "compare_j_Q.png"); plt.close(fig)

# bars at the 100 s step and the 5 mV/s CV
fig, ax = plt.subplots(2, 4, figsize=(17, 8))
sel = [("step", 100, "100 s steps"), ("CV", 5, "CV 5 mV/s")]
for r_, (kind, xval, lab) in enumerate(sel):
    for c_, (key, title) in enumerate((("j_peak", "j_peak (A/cm3)"), ("Q_V", "Q_V (C/cm3)"), ("swing_per_Q", "swing / Q_V"), ("swing_per_j", "swing / j_peak"))):
        a = ax[r_, c_]; x = np.arange(4); w = 0.38
        for jm, (m, hatch) in enumerate((("LENGTH", ""), ("FORCE", "//"))):
            vals = []
            for s in ORDER:
                d = df[(df["sample"] == s) & (df["mode"] == m) & (df.kind == kind) & np.isclose(df.x, xval, rtol=0.03)]
                vals.append(d[key].iloc[0] if len(d) else np.nan)
            bars = a.bar(x + (jm - 0.5) * w, vals, w, color=[SAMPLES[s]["color"] for s in ORDER], alpha=1 if jm == 0 else 0.55, hatch=hatch, edgecolor="white",
                         label=f"{m} run" + (" (strain %)" if (m == "LENGTH" and key.startswith("swing")) else " (stress kPa)" if key.startswith("swing") else ""))
            for xi, v in zip(x + (jm - 0.5) * w, vals):
                if np.isfinite(v): a.text(xi, v, f"{v:.3g}", ha="center", va="bottom", fontsize=6.5, rotation=90)
        a.set_xticks(x); a.set_xticklabels([SAMPLES[s]["short"] for s in ORDER]); a.set_yscale("log"); a.set_title(f"{lab}: {title}", fontsize=9.5); a.legend(fontsize=6.5, loc="lower left")
fig.suptitle("j, Q_V and normalised swings at two reference conditions. Solid = LENGTH run (strain), hatched = FORCE run (stress); same piece, two runs.", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(OUT / "compare_j_Q_bars.png"); plt.close(fig)
pd.set_option("display.width", 220, "display.float_format", "{:.3g}".format)
print(df[(df.kind == "step") & np.isclose(df.x, 100, rtol=0.03)][["sample", "mode", "j_peak", "j_plateau", "Q_V", "swing", "unit", "swing_per_Q", "swing_per_j"]].to_string(index=False))
print("wrote", OUT)
