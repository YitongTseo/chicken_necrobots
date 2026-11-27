"""
10.08.26 quail-wing PalmSens exports (folder 10.2.26_filming_quail_wings/electrical_signals).
Plots every file; nothing is fitted. Run from anywhere with /opt/miniconda3/bin/python.

Files, in measurement order (start time from each export header):
  10.07 19:06  chronopot                    - CP E vs t, 60000 s (16.7 h); applied current
                                              is NOT in the export
  10.08 16:40  CV tricep-bicep-astwoopposites - 1.5 scans, 10 mV steps; 43 % of points sit
                                              at the +/-30 mA range limit -> CLIPPED
  10.08 16:44  CV tricep "not bad" 50 mV/s  - 3 scans, 10 mV steps
  10.08 16:53  twostep amperage tricep      - 100 s / 100 s alternating steps, 1000 s
  10.08 17:12  twostep tricep-bicep switching -1V - 100 s / 10 s steps, 660 s
  10.08 18:09  "going back to older" twostep - 100 s / 100 s, 670 s
  10.08 18:29  "going back to older" CV     - 3 scans; rate not in file, ~10 mV/s from the
                                              timestamps (12 V of sweep, saved 1339 s later)
  10.08 18:54  "going back to older" coool bicep-tricep switching 1V - 100 s / 10 s, 550 s
  10.08 19:21  "going back to older" SLOW CV 4 cycles - rate not in file, 2.5 mV/s from the
                                              timestamps (16 V of sweep, saved 6436 s later =
                                              6400 s at 2.5 mV/s; matches video MVI_0040-0043)
  "twostep_amperage_tricep_bicep_CV_babyee_bignoe" is a byte-identical copy of the SLOW CV
  (same 19:21:13 start, identical data) - plotted once.

Step POTENTIALS are not stored in MultiStep exports; only the timing is. Each step's charge
is integrated from the current (mC) and written to quail_wing_steps_per_step.csv.
In both "switching" runs the current drops to ~0 uA for ~1-1.5 s, 0.5-3 s into the 100 s
step that follows each 10 s pulse - consistent with the circuit being open briefly (e.g. a
lead/clip being moved); per-step "near_zero_s" in the CSV records it.
The first point or two of most files read 2998.72 uA: that is the instrument's starting
current range, not data, and is dropped.

CV panels read -1 V on the left -> +1 V on the right (potentiostat convention).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
P = "10.08.26-"
CVS = [
    ("quail-wing-CV-tricep-bicep-astwoopposites.csv",
     "16:40  tricep + bicep as two opposites\nrate not recorded - CLIPPED at +/-30 mA", True),
    ("quail-wing-CV-tricep-not bad-50mVpersec.csv", "16:44  tricep, 50 mV/s (\"not bad\")", False),
    ("goingbacktoolder_quail_wing_CV.csv", "18:29  going back to older, ~10 mV/s (inferred)", False),
    ("goingbacktoolder_quail_wing_SLOW_CV_4cycles.csv",
     "19:21  going back to older, SLOW, 2.5 mV/s (inferred)", False),
]
STEPS = [
    ("quail-wing-twostep_amperage_tricep.csv", "16:53  two-step, tricep", [100, 100]),
    ("quail-wing-twostep_amperage_tricep_bicep_switching_neg1V.csv",
     "17:12  tricep-bicep switching, -1 V", [100, 10]),
    ("goingbacktoolder_quail_wing_twostep.csv", "18:09  going back to older, two-step", [100, 100]),
    ("goingbacktoolder_quail_wing_coool_bicep_tricep_switching_1v.csv",
     "18:54  going back to older, bicep-tricep switching, 1 V (\"coool\")", [100, 10]),
]
RANGE_START = 2998.72          # uA - first-sample range artefact
CLIP = 29987.2                 # uA - 30 mA range limit
SCAN_COL = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]


def read(name):
    return pd.read_csv(P + name, encoding="utf-16", skiprows=5).apply(
        pd.to_numeric, errors="coerce").dropna(how="all", axis=1)


def drop_range_start(x, y):
    k = 0
    while k < len(y) and np.isclose(abs(y[k]), RANGE_START, rtol=1e-5):
        k += 1
    return x[k:], y[k:]


plt.rcParams.update({"figure.dpi": 130, "font.size": 10})

# ================================ CVs =====================================================
fig, axs = plt.subplots(2, 2, figsize=(15, 10.5))
for ax, (name, title, clipped) in zip(axs.flat, CVS):
    d = read(name)
    n = d.shape[1] // 2
    for k in range(n):
        v = d.iloc[:, 2 * k].dropna().values
        i = d.iloc[:, 2 * k + 1].dropna().values
        v, i = drop_range_start(v, i)
        partial = len(v) < 0.9 * len(d.iloc[:, 0].dropna())
        ax.plot(v, i / 1000, color=SCAN_COL[k], lw=1.3,
                label=f"scan {k + 1}" + (" (partial)" if partial else ""))
    if clipped:
        ax.axhspan(CLIP / 1000 * 0.995, CLIP / 1000 * 1.05, color="r", alpha=0.15)
        ax.axhspan(-CLIP / 1000 * 1.05, -CLIP / 1000 * 0.995, color="r", alpha=0.15)
        ax.text(0.02, 0.5, "flat tops = 30 mA\nrange limit, not data", transform=ax.transAxes,
                color="#c53030", fontsize=9)
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel="potential (V)", ylabel="current (mA)")
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.suptitle("10.08.26 quail wing - cyclic voltammetry, +1 -> -1 -> +1 V (raw PalmSens exports)",
             fontweight="bold")
fig.tight_layout()
fig.savefig("quail_wing_cv_20261008.png", bbox_inches="tight")
plt.close(fig)

# ============================ step runs ====================================================
rows = []
fig, axs = plt.subplots(len(STEPS), 1, figsize=(15, 3.3 * len(STEPS)))
for ax, (name, title, prog) in zip(axs, STEPS):
    d = read(name).dropna()
    t, i = drop_range_start(d.iloc[:, 0].values, d.iloc[:, 1].values)
    ax.plot(t, i / 1000, color="k", lw=0.7)
    # programmed step boundaries
    edges, s, k = [0.0], 0.0, 0
    while s < t[-1]:
        s += prog[k % 2]; edges.append(min(s, t[-1])); k += 1
    for j in range(len(edges) - 1):
        a, b = edges[j], edges[j + 1]
        m = (t >= a + 0.15) & (t < b - 0.05)       # skip the switching sample
        if m.sum() < 3:
            continue
        q = np.trapezoid(i[m], t[m]) / 1000                       # mC
        mean_i = i[m].mean()
        ax.axvspan(a, b, color="#2b6cb0" if mean_i > 0 else "#c05621", alpha=0.08, lw=0)
        ax.text((a + b) / 2, 0.97, f"{q:+.0f}", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7, color="0.3")
        z = (np.abs(i[m]) < 20)
        rows.append(dict(file=name, step=j + 1, t_start_s=a, t_end_s=b, duration_s=b - a,
                         complete=(b - a) >= prog[j % 2] - 0.5,
                         sign="+" if mean_i > 0 else "-",
                         i_first_uA=i[m][0], i_last_uA=i[m][-1],
                         i_last_over_first=i[m][-1] / i[m][0], charge_mC=q,
                         near_zero_s=z.sum() * np.median(np.diff(t))))
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel="time (s)", ylabel="current (mA)", xlim=(0, t[-1]))
    ax.set_title(f"{title}   (steps {prog[0]} s / {prog[1]} s; numbers = charge per step, mC; "
                 f"blue = anodic, orange = cathodic)", fontsize=10, fontweight="bold")
    ax.grid(alpha=0.3)
fig.suptitle("10.08.26 quail wing - multistep amperometry (step potentials not stored in the export)",
             fontweight="bold")
fig.tight_layout()
fig.savefig("quail_wing_steps_20261008.png", bbox_inches="tight")
plt.close(fig)
steps = pd.DataFrame(rows)
steps.round(3).to_csv("quail_wing_steps_per_step.csv", index=False)

# ============================ chronopotentiometry ===========================================
d = read("quail-wing-chronopot.csv").dropna()
t, e = d.iloc[:, 0].values, d.iloc[:, 1].values
fig, ax = plt.subplots(figsize=(11, 4.8))
ax.plot(t / 3600, e, color="#2f855a", lw=1)
k = int(np.argmax(e))
ax.annotate(f"max {e[k]:.3f} V at {t[k]/3600:.2f} h", (t[k] / 3600, e[k]),
            xytext=(30, -5), textcoords="offset points", fontsize=8,
            arrowprops=dict(arrowstyle="-", color="0.5"))
ax.set(xlabel="time (h)", ylabel="potential (V)")
ax.grid(alpha=0.3)
ax.set_title(f"10.07.26 19:06 quail wing - chronopotentiometry, {t[-1]/3600:.1f} h "
             f"(start {e[0]:.3f} V, end {e[-1]:.3f} V; applied current not in export)",
             fontsize=10, fontweight="bold")
fig.tight_layout()
fig.savefig("quail_wing_chronopot_20261007.png", bbox_inches="tight")
plt.close(fig)

pd.set_option("display.width", 200, "display.max_columns", 20)
print(steps.groupby(["file", "sign"])[["charge_mC", "i_last_over_first"]]
      .agg(["mean", "count"]).round(2).to_string())
print(f"chronopot: {e[0]:.3f} -> max {e[k]:.3f} V at {t[k]/3600:.2f} h -> {e[-1]:.3f} V")
print("saved quail_wing_cv_20261008.png, quail_wing_steps_20261008.png, "
      "quail_wing_chronopot_20261007.png, quail_wing_steps_per_step.csv")
