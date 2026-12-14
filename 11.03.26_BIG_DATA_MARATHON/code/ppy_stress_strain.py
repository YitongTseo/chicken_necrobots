"""Stress and strain of the PPy films #2 #3 #4 side by side (Yitong 2026-12-01: is PPy #3's length wrong?), plus raw lever units, which use no dimensions.
Outputs results/pure_ppy_comparisons/ppy_stress_strain.png, .csv"""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS
IDS = {"pure_ppy_2": "#2a78d6", "pure_ppy_3": "#eb6834", "pure_ppy_4": "#1baf7a"}
fig, ax = plt.subplots(2, 3, figsize=(17, 9.5)); rows = []
for r, (m, n, u, ru) in enumerate((("LENGTH", "strain", "%", "um"), ("FORCE", "stress", "kPa", "mN"))):
    for s, c in IDS.items():
        R = pickle.load(open(RESULTS / s / f"{m}_res.pkl", "rb")); sw = R["swing"]; S = SAMPLES[s]
        if not len(sw): continue
        lab = f"{S['short']}: {S['L0_mm']} L x {S['W_mm']} W x {S['T_mm']} T mm"; norm = float(R["meta"]["norm"])
        ax[r, 0].loglog(sw.half_s, sw.swing_cycle_norm, "o-", color=c, label=lab); ax[r, 1].loglog(sw.half_s, sw.swing_cycle, "o-", color=c, label=lab)
        k = int(sw[np.isclose(sw.half_s, 200, rtol=.02)].block.iloc[0]); w = R["closed"][k]; ax[r, 2].plot(w["wave_t"], w["wave"] * norm, color=c, label=S["short"])
        for _, x in sw.iterrows(): rows.append(dict(piece=S["short"], mode=m, hold_s=round(x.half_s), swing_norm=x.swing_cycle_norm, swing_raw=x.swing_cycle, Q_mC=x.Q_neg_step_mC, Q_C_cm3=x.Q_neg_C_per_cm3))
    ax[r, 0].set_ylabel(f"{n} swing ({u})"); ax[r, 1].set_ylabel(f"raw lever swing ({ru})"); ax[r, 2].set_ylabel(f"{n} ({u})")
    ax[r, 0].set_title(f"{n} swing vs hold"); ax[r, 1].set_title("same, raw (no dimensions used)"); ax[r, 2].set_title("200 s steps, averaged cycle (+1 V, then -1 V)"); ax[r, 2].axvline(200, color="0.6", ls=":"); ax[r, 2].set_xlabel("s in cycle")
    for a in ax[r]: a.grid(alpha=.3); a.legend(fontsize=8)
    for a in ax[r, :2]: a.set_xlabel("hold (s)")
ax[1, 0].text(.97, .04, "PPy #2: no usable FORCE run", transform=ax[1, 0].transAxes, ha="right", color="0.4")
fig.suptitle("Pure PPy films: strain (top) and stress (bottom)"); fig.tight_layout(); fig.savefig(RESULTS / "pure_ppy_comparisons" / "ppy_stress_strain.png", dpi=110)
D = pd.DataFrame(rows); D.to_csv(RESULTS / "pure_ppy_comparisons" / "ppy_stress_strain.csv", index=False)
for m in ("LENGTH", "FORCE"):
    for v in ("swing_norm", "swing_raw", "Q_mC", "Q_C_cm3"): print(m, v); print(D[D["mode"] == m].pivot(index="hold_s", columns="piece", values=v).round(3))
