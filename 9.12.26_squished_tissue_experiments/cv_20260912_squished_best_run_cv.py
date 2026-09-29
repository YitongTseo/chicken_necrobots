"""
CV curves of the best actuator so far: 2026-09-12 squished, formalin-fixed chicken + PPy,
polymerised at -30 C.  L0 3.2 mm, 2.4 x 0.1080 mm -> 0.259 mm^2, the smallest tissue
cross-section measured on this rig.

It is the best run on both normalised measures: 1.88 % strain (#1 of 13) and 81.4 kPa
(#1 of 14, next best 22.9 kPa) - though the raw force, 21 mN, is only mid-pack, so the
stress record is carried largely by that tiny area.

Two separate runs, each 3 CV cycles at 2.5 mV/s (+1 -> -1 -> +1 V, 1600 s/cycle):
  FORCE   isometric, force out      full 4808 s, all three cycles complete
  LENGTH  isotonic, length out      scope log stops at 3385 s -> cycle 3 partial
Both were logged on scope CH2, and both PalmSens exports are present, so the potential
AND the current here are measured, not synthesized from the protocol. The LENGTH export
stops at 3386 s - 1 s after its scope log - so the potentiostat and the scope were
stopped together, confirming the t0 = 0 timebase convention for this rig.

Signal processing is imported unchanged from
../8.17.26_no_fix_decell_tissue_experiments/cv_nofix_force_length_analysis.py (MAD outlier
filter -> Savitzky-Golay -> per-cycle linear creep removal), so these are the same curves
behind that script's per-sample figures and the swings it tabulates.

Top row: the electrochemical CV, i vs E. Bottom row: the actuation CV, the mechanical
response against the same measured potential, each cycle referenced to its +1 V start.
Cycle 1 is the conditioning scan on both - it passes ~1.5x the charge of cycle 2 and
gives a ~1.5x bigger mechanical swing; cycles 2 and 3 repeat each other closely, so the
quoted numbers come from cycle 3 for FORCE and cycle 2 for LENGTH (the last complete one).
"""

import os
import sys

import numpy as np
import pandas as pd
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

QUOTED = {"FORCE": 3, "LENGTH": 2}         # last complete cycle of each run
PALETTE = cva.PALETTE
AREA = SAMPLE["W"] * SAMPLE["T"]
FOOTPRINT = SAMPLE["L0"] * SAMPLE["W"]     # proxy for the coated area


def scan_metrics(p):
    """Charge and peak positions of one measured CV scan."""
    q_ox = np.trapezoid(np.clip(p["i_uA"], 0, None), p["t"]) / 1000.0        # mC
    q_red = -np.trapezoid(np.clip(p["i_uA"], None, 0), p["t"]) / 1000.0
    turn = p["v"].values.argmin()
    leg = np.where(np.arange(len(p)) <= turn, "cathodic", "anodic")
    # drop the first/last 0.1 V of the sweep, where the switching transient sits
    inside = p["v"].between(-0.9, 0.9).values
    cat = p[(leg == "cathodic") & inside]
    an = p[(leg == "anodic") & inside]
    out = dict(Q_ox_mC=q_ox, Q_red_mC=q_red, Q_red_over_ox=q_red / q_ox,
               Q_ox_per_mm2=q_ox / FOOTPRINT)
    if len(cat):
        out.update(i_cat_peak_uA=cat["i_uA"].min(),
                   E_cat_peak_V=cat.loc[cat["i_uA"].idxmin(), "v"])
    if len(an):
        out.update(i_an_peak_uA=an["i_uA"].max(),
                   E_an_peak_V=an.loc[an["i_uA"].idxmax(), "v"])
    return out


# ------------------------------------------------------------------ numbers ---
rows = []
for tag, (d, pot, cfg) in RUNS.items():
    fwd, _ = cva.norm_fns(SAMPLE, cfg)
    for c in range(pot.attrs["n_cycles"]):
        p = pot[pot["cycle"] == c]
        s = d[d["cycle"] == c].sort_values("t")
        y = s["smooth_closed"].values - s["smooth_closed"].values[0]
        swing = y.max() - y.min()
        rows.append(dict(run=tag, cycle=c + 1, complete=cfg["complete"][c],
                         quoted=(c + 1 == QUOTED[tag]),
                         scan_s=p["t"].max() - p["t"].min(),
                         swing=swing, unit=cfg["unit"],
                         normalised=fwd(swing), norm_unit=cfg["norm_unit"],
                         **scan_metrics(p)))
tab = pd.DataFrame(rows)
tab.to_csv("cv_20260912_squished_best_run_cv.csv", index=False)

# ----------------------------------------------------------------- plotting ---
plt.rcParams.update({"figure.dpi": 130, "font.size": 10})
fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.6),
                         gridspec_kw=dict(hspace=0.30, wspace=0.34))

for j, tag in enumerate(("FORCE", "LENGTH")):
    d, pot, cfg = RUNS[tag]
    fwd, _ = cva.norm_fns(SAMPLE, cfg)
    n_cyc = pot.attrs["n_cycles"]

    # --- electrochemical CV: i vs E -----------------------------------------
    axi = axes[0, j]
    for c in range(n_cyc):
        p = pot[pot["cycle"] == c]
        m = tab[(tab["run"] == tag) & (tab["cycle"] == c + 1)].iloc[0]
        done = m["scan_s"] > 0.95 * pot.attrs["scan_s"]
        lab = (f"cycle {c+1}   Q$_{{ox}}$ {m.Q_ox_mC:.0f} mC, "
               f"Q$_{{red}}$/Q$_{{ox}}$ {m.Q_red_over_ox:.2f}" if done
               else f"cycle {c+1} - PARTIAL, {m['scan_s']:.0f} of "
                    f"{pot.attrs['scan_s']:.0f} s")
        axi.plot(p["v"], p["i_uA"] / 1000.0, color=PALETTE[c] if done else "0.6",
                 lw=1.9 if m["quoted"] else 1.1, ls="-" if done else "--",
                 alpha=1.0 if done else 0.8, label=lab, zorder=3 if m["quoted"] else 2)
        if done:
            axi.scatter([m.E_cat_peak_V], [m.i_cat_peak_uA / 1000.0], s=34,
                        color=PALETTE[c], ec="k", lw=0.5, zorder=5)
    axi.axhline(0, color="k", lw=0.5, alpha=0.5)
    # CV convention: -1 V on the left, +1 V on the right (the sweep itself starts
    # at +1 V, so the trace runs right-to-left)
    axi.set_xlabel("Measured potential (V)")
    axi.set_ylabel("current (mA)")
    axi.grid(alpha=0.3)
    axi.legend(fontsize=8, loc="best")
    axi.set_title(f"{tag} run - electrochemical CV, i vs E\n"
                  "(dots = cathodic peak within $\\pm$0.9 V)",
                  fontsize=10.5, fontweight="bold")

    # --- actuation CV: mechanics vs the same E ------------------------------
    axa = axes[1, j]
    for c in range(n_cyc):
        s = d[d["cycle"] == c].sort_values("t")
        if len(s) < 2:
            continue
        m = tab[(tab["run"] == tag) & (tab["cycle"] == c + 1)].iloc[0]
        y = s["smooth_closed"].values - s["smooth_closed"].values[0]
        done = bool(m["complete"])
        lab = (f"cycle {c+1}   swing {m.normalised:.3g} {m.norm_unit}" if done
               else f"cycle {c+1} - PARTIAL ({m.normalised:.2g} {m.norm_unit})")
        axa.plot(s["v_applied"], y, color=PALETTE[c] if done else "0.6",
                 lw=2.0 if m["quoted"] else 1.2, ls="-" if done else "--",
                 alpha=1.0 if done else 0.8, label=lab, zorder=3 if m["quoted"] else 2)
    axa.axhline(0, color="k", lw=0.5, alpha=0.5)
    axa.invert_xaxis()
    axa.set_xlabel("Measured potential (V)")
    axa.set_ylabel(f"$\\Delta$ {cfg['label'].lower()} from +1 V start ({cfg['unit']})")
    axa.grid(alpha=0.3)
    axa.legend(fontsize=8, loc="best")
    best = tab[(tab["run"] == tag) & tab["quoted"]].iloc[0]
    axa.set_title(f"{tag} run - actuation CV, creep-corrected\n"
                  f"(quoted: cycle {QUOTED[tag]}, "
                  f"{best.swing:.3g} {best.unit} = {best.normalised:.3g} "
                  f"{best.norm_unit})", fontsize=10.5, fontweight="bold")
    # normalised axis only - the raw-volts third axis of the per-sample figures needs
    # more room than this 2x2 grid has
    sec = axa.secondary_yaxis("right", functions=cva.norm_fns(SAMPLE, cfg))
    sec.tick_params(labelsize=8, colors="#7a4fa3")
    sec.set_ylabel(f"{cfg['norm_name']} ({cfg['norm_unit']})", color="#7a4fa3",
                   fontsize=9)

fig.suptitle("2026-09-12 squished, formalin-fixed chicken + PPy (-30 C) - best actuator "
             "so far, 1.88 % strain / 81.4 kPa\n"
             f"L0 {SAMPLE['L0']} mm, {SAMPLE['W']} x {SAMPLE['T']} mm "
             f"(area {AREA:.3f} mm$^2$), 3 cycles at 2.5 mV/s, "
             "measured potential and current",
             fontweight="bold", fontsize=12.5)
fig.savefig("cv_20260912_squished_best_run_cv.png", bbox_inches="tight", dpi=140)
plt.close(fig)

pd.set_option("display.width", 200, "display.max_columns", 25)
print("\n=== 2026-09-12 squished formalin-fixed - per-cycle CV metrics ===")
print(tab.round(3).to_string(index=False))
print("\nsaved cv_20260912_squished_best_run_cv.png"
      " and cv_20260912_squished_best_run_cv.csv")
