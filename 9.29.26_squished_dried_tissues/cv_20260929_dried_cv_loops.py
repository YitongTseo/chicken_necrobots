"""
CV actuation loops of the two 9.29.26 squished, DRIED samples (not the LiTFSI-PC runs),
and how their loops compare with every other sample run through the same pipeline
before the LiTFSI-PC experiments.

Reuses 8.17.26_no_fix_decell_tissue_experiments/cv_nofix_force_length_analysis.py
(load_run: outlier removal, per-cycle Savitzky-Golay, per-cycle linear creep removal),
so every number here matches cv_force_length_per_cycle.csv.

Loops are drawn NORMALISED (stress kPa, strain %) so samples of different geometry share
an axis; every loop starts at 0 at the +1 V start of its cycle.

  row 1 - take 1 vs take 2, cycle 2 solid (the quoted cycle), cycle 1 dotted.
          FORCE cycle 1 of both takes is NOT actuation (pretension collapse at
          600-800 s), which is why it is dotted and the swing quoted is cycle 2.
  row 2 - the two dried takes (bold) against the last complete cycle of every
          pre-LiTFSI sample in the pipeline (08.18 -> 09.17; the re-squashed 09.17
          re-run is left out, as in the cross-sample figure). The 6.xx / 7.xx samples
          were processed by their own notebooks and are not in this pipeline - they
          are on cv_20260929_dried_vs_all_samples_preLiTFSI.png instead.

Potential for both dried takes (and 08.27) is the SYNTHESIZED +1 -> -1 -> +1 V protocol
triangle - no PalmSens export exists - so there is no current / i-vs-E panel.
Actuation loops read +1 V on the left (sweep start), as in every other CV figure.

Run from anywhere:  /opt/miniconda3/bin/python cv_20260929_dried_cv_loops.py
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.join(HERE, "..", "8.17.26_no_fix_decell_tissue_experiments")
sys.path.insert(0, PIPE)
os.chdir(PIPE)                     # SAMPLES use paths relative to the pipeline folder
import cv_nofix_force_length_analysis as cv   # noqa: E402

DRIED = {"20260929_squished_dried": ("09.29 dried, take 1", "#c53030"),
         "20260929_squished_dried_take2": ("09.29 dried, take 2", "#b7791f")}
# same colours as cv_nofix_vs_all_samples.py
CONTEXT = {"20260818_nofix": ("08.18 no-fix", "#c05621"),
           "20260821_nofix_electropol": ("08.21 no-fix 0.1mA", "#dd8a4a"),
           "20260825_freezedried_fixed": ("08.25 freeze-dried fixed", "#7d5ba6"),
           "20260827_aceticacid_nofix": ("08.27 acetic acid, -30C", "#2f855a"),
           "20260912_squished_fixed": ("09.12 squished, -30C", "#d53f8c"),
           "20260917_neg40C_squished": ("09.17 -40C squished", "#0f8b8d")}


def loops(key):
    """{tag: (cfg, {cycle: (v, normalised y)})} for one sample."""
    sample = cv.SAMPLES[key]
    out = {}
    for tag in [t for t in ("FORCE", "LENGTH") if t in sample["runs"]]:
        d, pot, cfg = cv.load_run(sample, tag)
        fwd, _ = cv.norm_fns(sample, cfg)
        cyc = {}
        for c in range(pot.attrs["n_cycles"]):
            s = d[d["cycle"] == c].sort_values("t")
            if len(s) < 2:
                continue
            y = s["smooth_closed"].values - s["smooth_closed"].values[0]
            cyc[c] = (s["v_applied"].values, fwd(y))
        out[tag] = (cfg, cyc)
    return out


def last_complete(cfg):
    return max(c for c, ok in cfg["complete"].items() if ok)


plt.rcParams.update({"figure.dpi": 130, "font.size": 10})
data = {k: loops(k) for k in list(DRIED) + list(CONTEXT)}

fig, axes = plt.subplots(2, 2, figsize=(15, 11.5))
rows = []
for j, (tag, unit, name) in enumerate([("FORCE", "kPa", "stress"),
                                       ("LENGTH", "%", "strain")]):
    # --- row 1: take 1 vs take 2 --------------------------------------------
    ax = axes[0, j]
    for key, (lab, col) in DRIED.items():
        cfg, cyc = data[key][tag]
        v1, y1 = cyc[0]
        v2, y2 = cyc[1]
        sw1, sw2 = np.ptp(y1), np.ptp(y2)
        ax.plot(v1, y1, color=col, lw=1.1, ls=":", alpha=0.7,
                label=f"{lab}, cycle 1 ({sw1:.3g} {unit})"
                      + ("  - pretension collapse, not actuation" if tag == "FORCE" else ""))
        ax.plot(v2, y2, color=col, lw=2.2, label=f"{lab}, cycle 2 ({sw2:.3g} {unit})")
        ax.scatter([v2[0]], [y2[0]], color=col, s=40, ec="k", lw=0.5, zorder=5)
        s = cv.SAMPLES[key]
        rows.append(dict(sample=lab, run=tag, L0=s["L0"], W=s["W"], T=s["T"],
                         cycle1=sw1, cycle2=sw2, unit=unit,
                         v_at_max_c2=v2[np.argmax(y2)], v_at_min_c2=v2[np.argmin(y2)]))
    ax.set_title(f"{name.capitalize()} CV - 09.29 dried takes, creep-corrected",
                 fontweight="bold")
    # --- row 2: in context -----------------------------------------------------
    axc = axes[1, j]
    for key, (lab, col) in CONTEXT.items():
        if tag not in data[key]:
            continue                      # 08.25 has no LENGTH run
        cfg, cyc = data[key][tag]
        c = last_complete(cfg)
        v, y = cyc[c]
        axc.plot(v, y, color=col, lw=1.2, alpha=0.75,
                 label=f"{lab} (c{c + 1}, {np.ptp(y):.3g} {unit})")
    for key, (lab, col) in DRIED.items():
        v, y = data[key][tag][1][1]
        axc.plot(v, y, color=col, lw=2.8, label=f"{lab} (c2, {np.ptp(y):.3g} {unit})")
    axc.set_title(f"{name.capitalize()} CV - dried takes vs every earlier pipeline sample "
                  f"(last complete cycle)", fontweight="bold", fontsize=10)
    for a in (ax, axc):
        a.axhline(0, color="k", lw=0.5, alpha=0.5)
        a.invert_xaxis()                  # +1 V sweep start on the left
        a.set_xlabel("potential (V)  - synthesized for 09.29 & 08.27, measured otherwise")
        a.set_ylabel(f"$\\Delta$ {name} from +1 V start ({unit})")
        a.grid(alpha=0.3)
        a.legend(fontsize=7.6, loc="best")

fig.suptitle("9.29.26 squished, DRIED tissue + PPy - actuation CV loops, 2.5 mV/s, "
             "+1 -> -1 -> +1 V, 2 cycles (synthesized potential)\n"
             "take 1: L0 4.0, 1.8 x 0.105 mm (0.189 mm$^2$)   |   "
             "take 2: L0 4.0, 2.7 x 0.147 mm (0.397 mm$^2$)   |   LiTFSI-PC runs excluded",
             fontweight="bold", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.94])
out = os.path.join(HERE, "cv_20260929_dried_cv_loops.png")
fig.savefig(out, bbox_inches="tight")
pd.DataFrame(rows).round(5).to_csv(os.path.join(HERE, "cv_20260929_dried_cv_loops.csv"),
                                   index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
print(f"saved {out}")
