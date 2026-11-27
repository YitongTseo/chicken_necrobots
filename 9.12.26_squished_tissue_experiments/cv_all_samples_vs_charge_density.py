"""
Strain vs charge density, stress vs charge density and the CV for EVERY sample that has
a measured potentiostat current - one row per sample.

Extends cv_strain_force_vs_charge_density.py (the 2026-08/09 samples only) back to the
2026-06 formalin-day set, the needle-thru slice, the 07.29 ALONG sample and, as a
pure-polymer reference, the 2026-06-03 distilled-PPy film.

  column 1  LENGTH run - creep-corrected strain against the charge passed since the
            +1 V start of each cycle, per unit gauge volume
  column 2  FORCE run  - the same for stress
  column 3  the measured i-vs-E scans behind the two quoted cycles (-1 V at left)
Every complete cycle is drawn; the quoted (last complete) one is bold. A second figure
puts the quoted-cycle swings of all samples on one pair of log-log axes.

Not included, because no current was logged for them (potential synthesized): 07.20
1000um, 08.27 acetic acid, both 09.29 dried samples. The 06.18 HA-doped film has a
FORCE run only and no recorded geometry.

ALL samples go through the one pipeline imported from
../8.17.26_no_fix_decell_tissue_experiments/cv_nofix_force_length_analysis.py (MAD outlier
filter -> Savitzky-Golay -> per-cycle linear creep removal, t0 = 0). The 2026-06 notebooks
used a single global linear-slippage fit instead, so the June swings here differ slightly
from the ones those notebooks report; the csv written next to this script has both the
swings and the charges as computed here.

Definitions as in cv_strain_force_vs_charge_density.py: volume = L0 x W x T (gauge volume,
a lower bound on the wetted volume), q(t) = cumulative measured charge from the start of
the cycle / volume, per-sample charge density = Q_red / volume.
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS_DIR = os.path.join(HERE, "../8.17.26_no_fix_decell_tissue_experiments")
sys.path.insert(0, ANALYSIS_DIR)
os.chdir(ANALYSIS_DIR)                     # sample paths are relative to that folder
import cv_nofix_force_length_analysis as cva

REF_SLOPE = (0.7, 0.8)                     # literature, % strain per C/cm^3
RUN_COLOUR = {"LENGTH": "#d62728", "FORCE": "#1f77b4"}

F616 = "../6.16.26_formalin_fixed_decell_chicken_experiments/"
F618 = "../6.18.26_misc_experiments/"
F522 = "../cold_pyrrole_in_tissue_experiments_5.22.26/"
F728 = "../7.28_electropol_experiments_new_cell/"


def older(short, L0, W, T, folder, pot_dir, f_scope, f_pot, l_scope, l_pot):
    return dict(short=short, L0=L0, W=W, T=T, scope_dir=folder, pot_dir=folder + pot_dir,
                runs={"FORCE": dict(scope=f_scope, pot=f_pot),
                      "LENGTH": dict(scope=l_scope, pot=l_pot)})


# geometry: 6.16 sizes.csv, needle_thru_sizes.csv, _build_geometry.py (film), 07.30 notes
OLDER = {
    "20260603_distilled_ppy_film": older(
        "06.03 DISTILLED PPy FILM (no tissue)", 3.5, 3.0, 0.028, F522,
        "Potentiostat_measurements/",
        "scope_log_20260603_141224_distilled_pyrrole_neg25C_synthesis_2.5mVperSec.csv",
        "06.03.26-neg25C_distilledpyrrole_FORC_2.5mVpersec.csv",
        "scope_log_20260603_160853_neg25C-distilledppy_golden_child_LENGTH.csv",
        "06.03.26-neg25C_distilledpyrrole_LENGTH_2.5mVpersec.csv"),
    "20260618_formalin_1day": older(
        "06.18 FORMALIN 1-DAY", 7.0, 4.0, 0.360, F616, "potentiostat/",
        "1day_10%_formalin_fixed_FORCE_scope_log_20260618_115506.csv",
        "06.18.26-1Day-formalin-decell_tissue-FORC-2.5mvperSec.csv",
        "1day_10%_formalin_fixed_LENGTH_scope_log_20260618_131839.csv",
        "06.18.26-1Day-formalin-decell_tissue-LENGTH-2.5mvperSec.csv"),
    "20260615_formalin_2day": older(
        "06.15 FORMALIN 2-DAY", 9.0, 2.8, 0.450, F616, "potentiostat/",
        "2day_10%_formalin_fixed_FORCE_scope_log_20260615_134504_2Day_10%_formalin_2.5mVperSecond_FORCE.csv",
        "06.15.26-2Day-formalin-decell_tissue-FORC-2.5mvperSec.csv",
        "2day_10%_formalin_fixed_LENGTHscope_log_20260615_170309_2Day_10%_formalin_2.5mVperSecond_LENGTH.csv",
        "06.15.26-2Day-formalin-decell_tissue-LENGTH-2.5mvperSec.csv"),
    "20260617_formalin_3day": older(
        "06.17 FORMALIN 3-DAY t1", 5.0, 3.1, 0.426, F616, "potentiostat/",
        "3day_10%_formalin_fixed_FORCE_scope_log_20260617_135652.csv",
        "06.17.26-3Day-formalin-decell_tissue-FORCE-2.5mvperSec.csv",
        "3day_10%_formalin_fixed_LENGTH_scope_log_20260617_153455.csv",
        "06.17.26-3Day-formalin-decell_tissue-LENGTH-2.5mvperSec.csv"),
    "20260619_formalin_3day_take2": older(
        "06.19 FORMALIN 3-DAY t2", 11.0, 2.5, 0.696, F616, "potentiostat/",
        "3day_take2_10%)formalin_fixed_FORCE_scope_log_20260619_135752.csv",
        "06.19.26-3Day-take2-formalin-decell_tissue-FORCE-2.5mvperSec.csv",
        "3day_take2_10%_formalin_fixed_LENGTH_scope_log_20260619_152237.csv",
        "06.19.26-3Day-take2-formalin-decell_tissue-LENGTH-2.5mvperSec.csv"),
    "20260616_formalin_4day": older(
        "06.16 FORMALIN 4-DAY", 11.0, 3.4, 0.374, F616, "potentiostat/",
        "4day_10%_formalin_fixed_FORCE_scope_log_20260616_141521.csv",
        "06.16.26-4Day-formalin-decell_tissue-FORCE-2.5mvperSec.csv",
        "4day_10%_formalin_fixed_LENGTH_scope_log_20260616_154045.csv",
        "06.16.26-4Day-formalin-decell_tissue-LENGTH-2.5mvperSec.csv"),
    "20260622_needle_thru": older(
        "06.22 NEEDLE-THRU", 7.0, 2.7, 0.808, F618, "potentiostat/",
        "6.22.26_needle_thru_polymerization_FORCE_scope_log_20260622_133652.csv",
        "06.22.26-decell-tissue-with_needl_thru-FORCE-2.5mvperSec.csv",
        "6.22.26_needle_thru_polymerization_LENGTH_scope_log_20260622_150048.csv",
        "06.22.26-decell-tissue-with_needl_thru-LENGTH-2.5mvperSec.csv"),
    "20260729_along": older(
        "07.29 ALONG", 4.0, 5.0, 0.2230, F728, "potentiostat/",
        "1000um_ALONG_FORCE_scope_log_20260729_150114.csv",
        "07-29-26_FORCE_2.5mvpersec_1000um_ALONG.csv",
        "1000um_ALONG_LENGTH_scope_log_20260729_162518.csv",
        "07-29-26_LENGTH_2.5mvpersec_1000um_ALONG.csv"),
}
SAMPLES = {**OLDER, **{k: s for k, s in cva.SAMPLES.items()
                       if any(r["pot"] for r in s["runs"].values())}}


def group_of(key):
    if "film" in key:
        return "pure PPy film (06.03)"
    return "June-July tissue" if key in OLDER else "Aug-Sep tissue"


GROUP_STYLE = {"pure PPy film (06.03)": dict(color="#1f77b4", ls="-"),
               "June-July tissue": dict(color="#d95f02", ls="--"),
               "Aug-Sep tissue": dict(color="#7570b3", ls=":")}


def volume_cm3(sample):
    return sample["L0"] * sample["W"] * sample["T"] / 1000.0      # mm^3 -> cm^3


def cycle_charge(pot, c):
    """Q_ox, Q_red (mC) and the cumulative charge trace (mC) of one scan."""
    p = pot[pot["cycle"] == c]
    t, i = p["t"].values, p["i_uA"].values
    q_ox = np.trapezoid(np.clip(i, 0, None), t) / 1000.0
    q_red = -np.trapezoid(np.clip(i, None, 0), t) / 1000.0
    q_cum = np.concatenate([[0.0], np.cumsum(0.5 * (i[1:] + i[:-1]) * np.diff(t))]) / 1000.0
    return q_ox, q_red, t, q_cum


rows, loaded = [], {}
for key, sample in SAMPLES.items():
    vol = volume_cm3(sample)
    for tag in ("LENGTH", "FORCE"):
        spec = sample["runs"].get(tag)
        if not spec or not spec["pot"]:
            continue
        print(f"{sample['short']} {tag}")
        d, pot, cfg = cva.load_run(sample, tag)
        fwd, _ = cva.norm_fns(sample, cfg)
        cycles = [c for c, ok in cfg["complete"].items() if ok]
        quoted = max(cycles)
        curves = {}
        for c in cycles:
            q_ox, q_red, tq, q_cum = cycle_charge(pot, c)
            s = d[d["cycle"] == c].sort_values("t")
            y = fwd(s["smooth_closed"].values - s["smooth_closed"].values[0])
            q = np.interp(s["t"].values, tq, q_cum) / 1000.0 / vol      # C/cm^3
            curves[c] = (q, y)
            if c == quoted:
                swing = y.max() - y.min()
                in_cycle = abs(np.polyfit(q, y, 1)[0])   # regression over the whole loop
                rows.append(dict(
                    sample=sample["short"], run=tag, cycle=c + 1,
                    volume_mm3=vol * 1000.0, swing=swing, unit=cfg["norm_unit"],
                    Q_ox_mC=q_ox, Q_red_mC=q_red,
                    Q_ox_C_per_cm3=q_ox / 1000.0 / vol,
                    Q_red_C_per_cm3=q_red / 1000.0 / vol,
                    swing_per_Q_red=swing / (q_red / 1000.0 / vol),
                    slope_in_cycle=in_cycle, group=group_of(key)))
        loaded[key, tag] = (curves, quoted, pot, cfg, rows[-1])

os.chdir(HERE)
res = pd.DataFrame(rows)
res.to_csv("cv_all_samples_vs_charge_density.csv", index=False)
print(res.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

# ------------------------------------------------------- figure 1: the grid ---
plt.rcParams.update({"figure.dpi": 110, "font.size": 9.5})
n = len(SAMPLES)
fig, axes = plt.subplots(n, 3, figsize=(16.5, 3.7 * n),
                         gridspec_kw=dict(hspace=0.5, wspace=0.24))
for r, (key, sample) in enumerate(SAMPLES.items()):
    axi = axes[r, 2]
    for j, tag in enumerate(("LENGTH", "FORCE")):
        ax = axes[r, j]
        if (key, tag) not in loaded:
            ax.text(0.5, 0.5, f"no {tag} run", ha="center", va="center",
                    transform=ax.transAxes, color="0.5")
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        curves, quoted, pot, cfg, row = loaded[key, tag]
        for c, (q, y) in curves.items():
            main = c == quoted
            ax.plot(q, y, color=RUN_COLOUR[tag] if main else "0.6",
                    lw=2.0 if main else 0.9, zorder=3 if main else 2,
                    label=f"cycle {c + 1}" + (" (quoted)" if main else ""))
        ax.axhline(0, color="k", lw=0.5, alpha=0.5)
        ax.axvline(0, color="k", lw=0.5, alpha=0.5)
        ax.set_xlabel("charge density since +1 V start (C/cm$^3$)")
        ax.set_ylabel(f"$\\Delta$ {cfg['norm_name']} ({cfg['norm_unit']})")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="best")
        ax.set_title(f"{cfg['norm_name']} vs charge - {row['swing']:.3g} {row['unit']} over "
                     f"{row['Q_red_C_per_cm3']:.0f} C/cm$^3$ = "
                     f"{row['swing_per_Q_red']:.2g} {row['unit']} per C/cm$^3$", fontsize=9)

        p = pot[pot["cycle"] == quoted]
        axi.plot(p["v"], p["i_uA"] / 1000.0, color=RUN_COLOUR[tag], lw=1.5,
                 label=f"{tag} c{quoted + 1}: Q$_{{ox}}$ {row['Q_ox_mC']:.0f} mC, "
                       f"Q$_{{red}}$/Q$_{{ox}}$ {row['Q_red_mC'] / row['Q_ox_mC']:.2f}")
    axi.axhline(0, color="k", lw=0.5, alpha=0.5)
    axi.set_xlabel("measured potential (V)")       # ascending: -1 V at left
    axi.set_ylabel("current (mA)")
    axi.grid(alpha=0.3)
    axi.legend(fontsize=7, loc="upper left")
    axi.set_title("CV, quoted cycles (-1 V at left)", fontsize=9)
    axes[r, 0].annotate(
        f"{sample['short']}   |   L0 {sample['L0']} mm, {sample['W']} x {sample['T']} mm, "
        f"gauge volume {volume_cm3(sample) * 1000:.3g} mm$^3$",
        xy=(0, 1.17), xycoords="axes fraction", fontsize=11.5, fontweight="bold")

fig.suptitle("Strain and stress vs volumetric charge density, with the CV - every sample "
             "with measured current   (2.5 mV/s, +1 <-> -1 V)",
             fontweight="bold", fontsize=13, y=0.895)
fig.savefig("cv_all_samples_vs_charge_density.png", bbox_inches="tight", dpi=110)
plt.close(fig)
print("saved cv_all_samples_vs_charge_density.png")

# ---------------------------------------------------- figure 2: the summary ---
shorts = [s["short"] for s in SAMPLES.values()]
cmap = plt.get_cmap("tab20")
fits = []
fig, axes = plt.subplots(1, 2, figsize=(16.5, 8.2), gridspec_kw=dict(wspace=0.22))
for ax, tag in zip(axes, ("LENGTH", "FORCE")):
    for _, row in res[res["run"] == tag].iterrows():
        k = shorts.index(row["sample"])
        film = "FILM" in row["sample"]
        ax.scatter(row["Q_red_C_per_cm3"], row["swing"], s=190 if film else 85,
                   marker="*" if film else "os^DPXv"[k % 7], color=cmap(k % 20),
                   ec="k", lw=0.8, zorder=4, label=f"{row['sample']} (c{row['cycle']})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    # baseline slopes: least-squares line through the origin for each group of samples
    sub = res[res["run"] == tag]
    unit = sub["unit"].iloc[0]
    xs = np.array([sub["Q_red_C_per_cm3"].min() / 3, sub["Q_red_C_per_cm3"].max() * 3])
    for g, style in GROUP_STYLE.items():
        gx, gy = sub.loc[sub["group"] == g, ["Q_red_C_per_cm3", "swing"]].values.T
        k = (gx * gy).sum() / (gx ** 2).sum()
        fits.append(dict(run=tag, group=g, n=len(gx), slope=k, unit=f"{unit} per C/cm3",
                         min_ratio=(gy / gx).min(), max_ratio=(gy / gx).max()))
        ax.plot(xs, k * xs, lw=1.6, zorder=2, **style,
                label=f"{g} slope (n={len(gx)}): {k:.2g} {unit} per C/cm$^3$")
    ax.set_xlabel("Q$_{red}$ / gauge volume, quoted cycle (C/cm$^3$)")
    ax.grid(alpha=0.3, which="both")
    if tag == "LENGTH":
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        xs = np.array([xlim[0] / 3, xlim[1] * 3])
        ax.fill_between(xs, REF_SLOPE[0] * xs, REF_SLOPE[1] * xs, color="#2ca02c",
                        alpha=0.35, label="literature slope, 0.7-0.8 % per C/cm$^3$")
        ax.set_xlim(xlim[0] / 3, xlim[1] * 3)
        ax.set_ylim(ylim[0] / 2, max(ylim[1] * 2, REF_SLOPE[1] * xlim[1] * 3))
        ax.set_ylabel("strain swing, quoted cycle (%)")
        ax.set_title("Strain vs charge density", fontweight="bold")
    else:
        ax.set_ylabel("stress swing, quoted cycle (kPa)")
        ax.set_title("Stress vs charge density", fontweight="bold")
    ax.legend(fontsize=7, loc="upper left", ncol=2)
fig.suptitle("Quoted-cycle swing vs charge density - every sample with measured current",
             fontweight="bold", fontsize=12)
fig.savefig("cv_all_samples_vs_charge_density_summary.png", bbox_inches="tight", dpi=140)
fits = pd.DataFrame(fits)
fits.to_csv("cv_all_samples_charge_density_slopes.csv", index=False)
print(fits.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
plt.close(fig)
print("saved cv_all_samples_vs_charge_density_summary.png")
