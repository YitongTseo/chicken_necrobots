"""
Force and strain of the two 2026-09-17 -40 C squished measurements, overlaid.

  construct 1  fresh from electropol   L0 3.8 mm, 3.5 x 0.120 mm
  construct 2  same piece squashed again after construct 1's runs   L0 3.0, 2.8 x 0.100 mm

Processing is imported unchanged from
../8.17.26_no_fix_decell_tissue_experiments/cv_nofix_force_length_analysis.py (MAD outlier
filter -> Savitzky-Golay -> per-cycle linear creep removal, measured potential), so the
curves here are the same ones behind that script's per-sample CV figures and swings.

Top row: creep-corrected loops against measured potential, each cycle referenced to its
+1 V start. Bold = the cycle quoted in the summaries (FORCE cycle 2 for both; LENGTH cycle
1 for construct 1, whose scope log stops at 2276 s, and cycle 2 for construct 2). Thin
dotted = the other complete cycle. Construct 1's partial LENGTH cycle 2 is left off the
loop panel and shown dashed on the time panel.
Bottom row: the same creep-corrected signals across the whole run, with the potential.
Force is shown in mN, not kPa - the constructs differ in area (0.420 vs 0.280 mm^2), so
their stress scales differ; stress swings are given in the legend.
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

CONSTRUCTS = [
    dict(key="20260917_neg40C_squished", name="construct 1 - fresh from electropol",
         colour="#0f8b8d", final={"FORCE": 1, "LENGTH": 0}),
    dict(key="20260917_neg40C_resquished", name="construct 2 - squashed again",
         colour="#c05621", final={"FORCE": 1, "LENGTH": 1}),
]

runs = {}
for c in CONSTRUCTS:
    sample = cva.SAMPLES[c["key"]]
    for tag in ("FORCE", "LENGTH"):
        print(f"{c['name']} / {tag}")
        runs[(c["key"], tag)] = cva.load_run(sample, tag)
os.chdir(_here)


def to_plot_units(sample, tag, y):
    """Creep-corrected mN stays mN; mm becomes strain %."""
    return y if tag == "FORCE" else y / sample["L0"] * 100.0


plt.rcParams.update({"figure.dpi": 130, "font.size": 10})
fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5),
                         gridspec_kw=dict(height_ratios=[1.25, 1], hspace=0.32, wspace=0.34))
YLAB = {"FORCE": "$\\Delta$ force (mN)", "LENGTH": "strain (%)"}

for j, tag in enumerate(("FORCE", "LENGTH")):
    ax_loop, ax_t = axes[0, j], axes[1, j]
    for c in CONSTRUCTS:
        sample = cva.SAMPLES[c["key"]]
        d, pot, cfg = runs[(c["key"], tag)]
        fwd, _ = cva.norm_fns(sample, cfg)
        for cyc in range(pot.attrs["n_cycles"]):
            s = d[d["cycle"] == cyc].sort_values("t")
            if len(s) < 2:
                continue
            y = s["smooth_closed"].values - s["smooth_closed"].values[0]
            yp = to_plot_units(sample, tag, y)
            done = cfg["complete"][cyc]
            final = cyc == c["final"][tag]

            # --- whole-run time trace, every cycle referenced to its own start
            ax_t.plot(s["t"], yp, color=c["colour"], lw=1.6 if done else 1.2,
                      ls="-" if done else "--",
                      label=(c["name"] if cyc == 0 else None))

            # --- loops: complete cycles only
            if not done:
                continue
            swing = y.max() - y.min()
            if final:
                lab = (f"{c['name']}, cycle {cyc + 1}:  {swing:.2f} mN = {fwd(swing):.1f} kPa"
                       if tag == "FORCE" else
                       f"{c['name']}, cycle {cyc + 1}:  {fwd(swing):.3f} % ({swing:.4f} mm)")
            else:
                lab = f"{c['name']}, cycle {cyc + 1}"
            ax_loop.plot(s["v_applied"], yp, color=c["colour"],
                         lw=2.4 if final else 1.1, ls="-" if final else ":",
                         alpha=1.0 if final else 0.75, label=lab, zorder=3 if final else 2)
        if (c["key"], tag) == ("20260917_neg40C_squished", "LENGTH"):
            ax_t.axvspan(cfg["t_end"], pot.attrs["total_s"], color="0.9", zorder=0)
            ax_t.text(cfg["t_end"] + 25, 0.04, "construct 1\nLENGTH log\nstopped",
                      transform=ax_t.get_xaxis_transform(), fontsize=7.5, color="0.4")

    if tag == "FORCE":
        # construct 2's FORCE log dropped out at 593-605 s (excluded); the knock left a
        # ~0.9 mN step, which is the notch in its cycle 1
        ax_t.annotate("construct 2: knock at ~600 s\n(dropout excluded)", xy=(600, 5.0),
                      xytext=(900, 4.4), fontsize=7.5, color="#c05621",
                      arrowprops=dict(arrowstyle="-", color="#c05621", lw=0.7))
    ax_loop.axhline(0, color="k", lw=0.5, alpha=0.5)
    ax_loop.invert_xaxis()
    ax_loop.set(xlabel="Measured potential (V)", ylabel=YLAB[tag] + " from +1 V start")
    ax_loop.set_title(f"{'Force' if tag == 'FORCE' else 'Strain'} loops, creep-corrected "
                      f"(bold = cycle quoted, dotted = other cycle)", fontsize=10.5)
    ax_loop.grid(alpha=0.3)
    ax_loop.margins(y=0.12 if tag == "FORCE" else 0.28)   # headroom for the legend
    ax_loop.legend(fontsize=8, loc="upper left")

    # potential under the time traces (same protocol for all four runs)
    pot = runs[(CONSTRUCTS[0]["key"], tag)][1]
    axv = ax_t.twinx()
    axv.plot(pot["t"], pot["v"], color="k", lw=0.9, alpha=0.3)
    axv.set_ylabel("measured potential (V)", color="0.45")
    axv.tick_params(axis="y", colors="0.45")
    for b in np.arange(0, pot.attrs["total_s"] + 1, pot.attrs["scan_s"] / 2):
        ax_t.axvline(b, color="k", ls=":", alpha=0.3, lw=0.8)
    ax_t.axhline(0, color="k", lw=0.5, alpha=0.5)
    ax_t.set(xlabel="elapsed time (s)", ylabel=YLAB[tag] + " from cycle start")
    ax_t.set_title(f"{'Force' if tag == 'FORCE' else 'Strain'} vs time, creep-corrected "
                   f"per cycle (grey = potential)", fontsize=10.5)
    ax_t.grid(alpha=0.3)
    ax_t.legend(fontsize=8, loc="lower left")

s1, s2 = (cva.SAMPLES[c["key"]] for c in CONSTRUCTS)
fig.suptitle("2026-09-17 -40 C squished construct - force & strain before vs after "
             "re-squashing\n"
             f"construct 1: L0 {s1['L0']}, {s1['W']} x {s1['T']} mm "
             f"({s1['W'] * s1['T']:.3f} mm$^2$)     construct 2: L0 {s2['L0']}, "
             f"{s2['W']} x {s2['T']} mm ({s2['W'] * s2['T']:.3f} mm$^2$)     "
             "2.5 mV/s, measured potential", fontweight="bold", fontsize=12.5)
fig.savefig("cv_20260917_squished_force_strain_overlay.png", bbox_inches="tight")
print("saved cv_20260917_squished_force_strain_overlay.png")
