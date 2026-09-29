"""
The final cycles only, 2026-09-12 squished formalin-fixed chicken + PPy (-30 C) - the
best actuator so far, 1.88 % strain / 81.4 kPa.  L0 3.2 mm, 2.4 x 0.1080 mm = 0.259 mm^2.

Stripped-down companion to cv_20260912_squished_best_run_cv.py, which overlays all three
cycles. Here only the quoted cycle of each run is drawn:
  FORCE    cycle 3   isometric, the last of three complete cycles
  LENGTH   cycle 2   isotonic, the last COMPLETE cycle (its scope log stops at 3385 s)
plus the measured potentiostat scan belonging to each of those two cycles.

Cycle 1 is deliberately left out: it is the conditioning scan on both runs, passing ~1.5x
the charge and giving ~1.5x the swing, so it is not representative of steady cycling.

Processing is imported unchanged from
../8.17.26_no_fix_decell_tissue_experiments/cv_nofix_force_length_analysis.py (MAD outlier
filter -> Savitzky-Golay -> per-cycle linear creep removal, measured potential).
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

ANALYSIS_DIR = "../8.17.26_no_fix_decell_tissue_experiments"
sys.path.insert(0, ANALYSIS_DIR)
_here = os.getcwd()
os.chdir(ANALYSIS_DIR)                     # sample paths are relative to that folder
import cv_nofix_force_length_analysis as cva

KEY = "20260912_squished_fixed"
SAMPLE = cva.SAMPLES[KEY]
RUNS = {tag: cva.load_run(SAMPLE, tag) for tag in ("FORCE", "LENGTH")}
os.chdir(_here)

FINAL = {"FORCE": 3, "LENGTH": 2}          # cycle numbers, 1-based
COLOUR = {"FORCE": "#1f77b4", "LENGTH": "#d62728"}
AREA = SAMPLE["W"] * SAMPLE["T"]

plt.rcParams.update({"figure.dpi": 130, "font.size": 10})
fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.4),
                         gridspec_kw=dict(wspace=0.46))

for j, tag in enumerate(("FORCE", "LENGTH")):
    d, pot, cfg = RUNS[tag]
    fwd, _ = cva.norm_fns(SAMPLE, cfg)
    c = FINAL[tag] - 1
    s = d[d["cycle"] == c].sort_values("t")
    y = s["smooth_closed"].values - s["smooth_closed"].values[0]
    swing = y.max() - y.min()

    ax = axes[j]
    ax.plot(s["v_applied"], y, color=COLOUR[tag], lw=2.2)
    ax.scatter([s["v_applied"].values[0], s["v_applied"].values[-1]], [y[0], y[-1]],
               s=46, color=COLOUR[tag], ec="k", lw=0.5, zorder=5,
               label="cycle start / end")
    ax.axhline(0, color="k", lw=0.5, alpha=0.5)
    ax.invert_xaxis()                      # sweep runs +1 -> -1 V, so read left to right
    ax.set_xlabel("Measured potential (V)")
    ax.set_ylabel(f"$\\Delta$ {cfg['label'].lower()} from +1 V start ({cfg['unit']})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title(f"{tag} run - cycle {FINAL[tag]}, creep-corrected\n"
                 f"swing {swing:.3g} {cfg['unit']} = {fwd(swing):.3g} "
                 f"{cfg['norm_unit']}", fontsize=10.5, fontweight="bold")
    sec = ax.secondary_yaxis("right", functions=cva.norm_fns(SAMPLE, cfg))
    sec.tick_params(labelsize=8, colors="#7a4fa3")
    sec.set_ylabel(f"{cfg['norm_name']} ({cfg['norm_unit']})", color="#7a4fa3",
                   fontsize=9)

# --- the potentiostat scans behind those two cycles --------------------------
axi = axes[2]
for tag in ("FORCE", "LENGTH"):
    _, pot, _ = RUNS[tag]
    p = pot[pot["cycle"] == FINAL[tag] - 1]
    q_ox = np.trapezoid(np.clip(p["i_uA"], 0, None), p["t"]) / 1000.0
    q_red = -np.trapezoid(np.clip(p["i_uA"], None, 0), p["t"]) / 1000.0
    axi.plot(p["v"], p["i_uA"] / 1000.0, color=COLOUR[tag], lw=1.9,
             label=f"{tag} cycle {FINAL[tag]}   Q$_{{ox}}$ {q_ox:.0f} mC, "
                   f"Q$_{{red}}$/Q$_{{ox}}$ {q_red / q_ox:.2f}")
axi.axhline(0, color="k", lw=0.5, alpha=0.5)
# CV convention: -1 V on the left, +1 V on the right (the sweep starts at +1 V)
axi.set_xlabel("Measured potential (V)")
axi.set_ylabel("current (mA)")
axi.grid(alpha=0.3)
axi.legend(fontsize=8, loc="lower left")
axi.set_title("Potentiostat - the same two cycles\n"
              "2.5 mV/s, measured i vs E   (-1 V at left)",
              fontsize=10.5, fontweight="bold")

fig.suptitle("2026-09-12 squished, formalin-fixed chicken + PPy (-30 C) - final cycles   "
             f"|   L0 {SAMPLE['L0']} mm, {SAMPLE['W']} x {SAMPLE['T']} mm "
             f"(area {AREA:.3f} mm$^2$), 2.5 mV/s",
             fontweight="bold", fontsize=12, y=1.07)
fig.savefig("cv_20260912_squished_final_cycles.png", bbox_inches="tight", dpi=140)
plt.close(fig)
print("saved cv_20260912_squished_final_cycles.png")
