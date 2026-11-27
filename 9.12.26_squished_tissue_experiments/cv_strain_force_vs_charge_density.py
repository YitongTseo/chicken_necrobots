"""
Strain and stress against volumetric charge density (epsilon vs Q, sigma vs Q).

Top row - the 2026-09-12 squished formalin-fixed sample (-30 C), quoted cycles only
(LENGTH cycle 2, FORCE cycle 3): the creep-corrected actuation trace plotted against the
charge passed since the +1 V start of that cycle, per unit sample volume.

Bottom row - every sample that has a MEASURED potentiostat export, one point each: the
quoted-cycle swing against that cycle's charge density, on log-log axes, with the
literature strain-to-charge slope (0.7-0.8 % per C/cm^3) drawn for comparison.

Definitions
  volume          L0 x W x T, the gauge volume between the clamps. Any tissue that sits
                  in the electrolyte outside the gauge length also draws current, so this
                  is a LOWER bound on the wetted volume (upper bound on charge density).
  q(t)            cumulative integral of the measured current from the start of the
                  cycle, / volume. Each run uses its OWN potentiostat export - FORCE and
                  LENGTH are separate CV runs.
  charge density  for the per-sample points: Q_red / volume. Q_red < Q_ox on every run,
                  so the reduction charge is the most that can have been exchanged
                  reversibly; using it gives the most favourable strain-per-charge.
  quoted cycle    the last COMPLETE cycle of each run, as everywhere else.

Processing is imported unchanged from
../8.17.26_no_fix_decell_tissue_experiments/cv_nofix_force_length_analysis.py (MAD outlier
filter -> Savitzky-Golay -> per-cycle linear creep removal, measured potential, t0 = 0).
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS_DIR = os.path.join(HERE, "../8.17.26_no_fix_decell_tissue_experiments")
sys.path.insert(0, ANALYSIS_DIR)
os.chdir(ANALYSIS_DIR)                     # sample paths are relative to that folder
import cv_nofix_force_length_analysis as cva

KEY = "20260912_squished_fixed"
REF_SLOPE = (0.7, 0.8)                     # literature, % strain per C/cm^3
LEG_COLOUR = {"cathodic": "#1f77b4", "anodic": "#d62728"}
MARKERS = ["o", "s", "^", "D", "P", "X", "v"]


def volume_cm3(sample):
    return sample["L0"] * sample["W"] * sample["T"] / 1000.0      # mm^3 -> cm^3


def quoted_cycle(cfg):
    return max(c for c, ok in cfg["complete"].items() if ok)


def cycle_charge(pot, c):
    """Q_ox, Q_red (mC) and the cumulative charge trace (mC) of one scan."""
    p = pot[pot["cycle"] == c]
    t, i = p["t"].values, p["i_uA"].values
    q_ox = np.trapezoid(np.clip(i, 0, None), t) / 1000.0
    q_red = -np.trapezoid(np.clip(i, None, 0), t) / 1000.0
    q_cum = np.concatenate([[0.0], np.cumsum(0.5 * (i[1:] + i[:-1]) * np.diff(t))]) / 1000.0
    return q_ox, q_red, t, q_cum


rows, traces = [], {}
for key, sample in cva.SAMPLES.items():
    vol = volume_cm3(sample)
    for tag, spec in sample["runs"].items():
        if not spec["pot"]:
            continue                       # synthesized potential -> no current
        print(f"{sample['short']} {tag}")
        d, pot, cfg = cva.load_run(sample, tag)
        fwd, _ = cva.norm_fns(sample, cfg)
        c = quoted_cycle(cfg)
        q_ox, q_red, tq, q_cum = cycle_charge(pot, c)

        s = d[d["cycle"] == c].sort_values("t")
        y = fwd(s["smooth_closed"].values - s["smooth_closed"].values[0])
        q = np.interp(s["t"].values, tq, q_cum) / 1000.0 / vol     # C/cm^3
        swing = y.max() - y.min()
        rows.append(dict(
            sample=sample["short"], run=tag, cycle=c + 1, volume_mm3=vol * 1000.0,
            swing=swing, unit=cfg["norm_unit"], Q_ox_mC=q_ox, Q_red_mC=q_red,
            Q_ox_C_per_cm3=q_ox / 1000.0 / vol, Q_red_C_per_cm3=q_red / 1000.0 / vol,
            swing_per_Q_red=swing / (q_red / 1000.0 / vol),
            swing_per_Q_ox=swing / (q_ox / 1000.0 / vol)))
        if key == KEY:
            traces[tag] = (s, q, y, cfg, c, swing, q_red / 1000.0 / vol)

os.chdir(HERE)
res = pd.DataFrame(rows)
res.to_csv("cv_strain_force_vs_charge_density.csv", index=False)
print(res.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

# -------------------------------------------------------------------- figure ---
plt.rcParams.update({"figure.dpi": 130, "font.size": 10})
fig, axes = plt.subplots(2, 2, figsize=(14.5, 11.2),
                         gridspec_kw=dict(hspace=0.36, wspace=0.26))
SAMPLE = cva.SAMPLES[KEY]

for ax, tag in zip(axes[0], ("LENGTH", "FORCE")):
    s, q, y, cfg, c, swing, q_red = traces[tag]
    turn = int(np.argmin(s["v_applied"].values))       # -1 V turning point
    idx = np.arange(len(s))
    for leg, col in LEG_COLOUR.items():
        m = idx <= turn if leg == "cathodic" else idx >= turn
        ax.plot(q[m], y[m], color=col, lw=2.2,
                label=f"{leg} leg ({'+1 -> -1 V' if leg == 'cathodic' else '-1 -> +1 V'})")
    ax.scatter([q[0], q[-1]], [y[0], y[-1]], s=46, color="w", ec="k", lw=1.0, zorder=5,
               label="cycle start / end")
    ax.axhline(0, color="k", lw=0.5, alpha=0.5)
    ax.axvline(0, color="k", lw=0.5, alpha=0.5)
    ax.set_xlabel("charge density passed since +1 V start (C/cm$^3$)")
    ax.set_ylabel(f"$\\Delta$ {cfg['norm_name']} from +1 V start ({cfg['norm_unit']})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    ax.set_title(f"09.12 squished fixed - {tag} run, cycle {c + 1}\n"
                 f"swing {swing:.3g} {cfg['norm_unit']} over Q$_{{red}}$ {q_red:.0f} "
                 f"C/cm$^3$  =  {swing / q_red:.2g} {cfg['norm_unit']} per C/cm$^3$",
                 fontsize=10.5, fontweight="bold")

for ax, tag in zip(axes[1], ("LENGTH", "FORCE")):
    r = res[res["run"] == tag].reset_index(drop=True)
    for k, row in r.iterrows():
        focus = row["sample"] == SAMPLE["short"]
        ax.scatter(row["Q_red_C_per_cm3"], row["swing"], marker=MARKERS[k % len(MARKERS)],
                   s=150 if focus else 80, color="#e7298a" if focus else "0.35",
                   ec="k", lw=0.8, zorder=4,
                   label=f"{row['sample']} (c{row['cycle']})")
    unit = r["unit"].iloc[0]
    ax.set_xscale("log")
    ax.set_yscale("log")
    if tag == "LENGTH":
        xs = np.array([0.05, 3000.0])
        ax.fill_between(xs, REF_SLOPE[0] * xs, REF_SLOPE[1] * xs, color="#2ca02c",
                        alpha=0.35, label="literature slope, 0.7-0.8 % per C/cm$^3$")
        ax.set_xlim(0.2, 3000)
        ax.set_ylim(0.1, 2000)
        ax.set_ylabel("strain swing, quoted cycle (%)")
        med = r["swing_per_Q_red"].median()
        ax.set_title("Strain vs charge density - all samples with measured current\n"
                     f"median {med:.2g} % per C/cm$^3$, "
                     f"{np.mean(REF_SLOPE) / med:.0f}x below the literature slope",
                     fontsize=10.5, fontweight="bold")
    else:
        ax.set_xlim(150, 1200)
        ax.set_ylim(3, 120)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(ScalarFormatter())
            axis.set_minor_formatter(ScalarFormatter())
        ax.tick_params(which="minor", labelsize=8)
        ax.set_ylabel("stress swing, quoted cycle (kPa)")
        ax.set_title("Stress vs charge density - all samples with measured current",
                     fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Q$_{red}$ / gauge volume, quoted cycle (C/cm$^3$)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="upper left" if tag == "LENGTH" else "best")

fig.suptitle("Actuation vs volumetric charge density   |   charge = measured PalmSens "
             "current, volume = L0 x W x T, 2.5 mV/s, +1 <-> -1 V",
             fontweight="bold", fontsize=12, y=0.95)
fig.savefig("cv_strain_force_vs_charge_density.png", bbox_inches="tight", dpi=140)
plt.close(fig)
print("saved cv_strain_force_vs_charge_density.png")
