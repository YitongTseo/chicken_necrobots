"""
Does the post-protocol tail of the 2026-09-29 logs measure the creep?

Both scope logs were left running past the end of the 2-cycle CV (3200 s): FORCE to
3317 s, LENGTH to 3281 s. If the tail were pure creep, its slope would match the
per-cycle creep slope that the loop closure removes, and it could replace it.

It does not. On both channels the trace turns round within ~10 s of 3200 s and then
runs at 5x (LENGTH) to 16x (FORCE) the creep slope, in the direction the START of a
cathodic sweep moves it. The tail is the construct responding to the potentiostat
letting go of +1 V, not mechanical creep, so it cannot be used as a creep slope.
What the tail does give:
  * the kink lands at 3190 s (FORCE) / 3198 s (LENGTH), so the sweep really did end at
    3200 s - an independent check on t0 = 0 and 1600 s/cycle with no potentiostat export;
  * data either side of 3200 s, so the cycle-2 end point can be smoothed with a centred
    window instead of a one-sided one.

Creep slopes compared for cycle 2 (all from one continuous Savitzky-Golay smooth):
  endpoint        +1 V at 1600 s -> +1 V at 3200 s   (what the pipeline does)
  trough          -1 V at  800 s -> -1 V at 2400 s
  phase-matched   median of cycle 2 minus cycle 1 at equal phase, phases 850-1600 s
                  (earlier phases are left out: FORCE cycle 1 sheds 31 mN there)
  tail            linear fit from 3205 s to the end of the log

Top row: the last 250 s of each log with the two-line fit. Bottom row: cycle 2 against
synthesized potential under each slope.
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

ANALYSIS_DIR = "../8.17.26_no_fix_decell_tissue_experiments"
sys.path.insert(0, ANALYSIS_DIR)
import cv_nofix_force_length_analysis as cva

SAMPLE = cva.SAMPLES["20260929_squished_dried"]
SCAN_S, END_S = 1600.0, 3200.0
COLOURS = {"endpoint": "#d62728", "trough": "#1f77b4", "phase-matched": "#2ca02c",
           "tail": "0.45"}


def load(tag):
    cfg = cva.CHANNELS[tag]
    d = pd.read_csv(os.path.basename(SAMPLE["runs"][tag]["scope"])).rename(
        columns={"elapsed_s": "t"})
    d = d[~cva.mark_outliers(d["ch2_MEAN_V"].values)]
    t, y = d["t"].values, d["ch2_MEAN_V"].values * cfg["gain"]
    return cfg, t, y, savgol_filter(y, cva.SMOOTH_WINDOW, cva.SAVGOL_POLY)


def kink(t, y, t_from=3050.0):
    """Breakpoint of the best continuous two-line fit to the end of the log."""
    m = t > t_from
    tt, yy = t[m], y[m]
    best = None
    for bp in np.arange(t_from + 70, tt.max() - 30, 1.0):
        X = np.c_[np.ones_like(tt), tt - bp, np.clip(tt - bp, 0, None)]
        coef = np.linalg.lstsq(X, yy, rcond=None)[0]
        res = ((X @ coef - yy) ** 2).sum()
        if best is None or res < best[0]:
            best = (res, bp, coef)
    _, bp, coef = best
    return bp, coef[1], coef[1] + coef[2], coef[0]


plt.rcParams.update({"figure.dpi": 130, "font.size": 10})
fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5),
                         gridspec_kw=dict(hspace=0.34, wspace=0.26))
rows = []
for j, tag in enumerate(("FORCE", "LENGTH")):
    cfg, t, y, ys = load(tag)
    unit = cfg["unit"]
    f = lambda x: np.interp(x, t, ys)
    norm = ((lambda s: s / (SAMPLE["W"] * SAMPLE["T"])) if tag == "FORCE"
            else (lambda s: s / SAMPLE["L0"] * 100.0))

    ph = np.arange(850.0, SCAN_S, 10.0)
    slopes = {
        "endpoint": (f(END_S) - f(SCAN_S)) / SCAN_S,
        "trough": (f(2400.0) - f(800.0)) / SCAN_S,
        "phase-matched": np.median((f(ph + SCAN_S) - f(ph)) / SCAN_S),
        "tail": np.polyfit(t[t > END_S + 5], y[t > END_S + 5], 1)[0],
    }
    bp, s_before, s_after, y_bp = kink(t, y)
    print(f"\n=== {tag}: log ends {t.max():.0f} s, kink at {bp:.0f} s, "
          f"slope {s_before*1e3:+.3f} -> {s_after*1e3:+.3f} {unit}/ks")

    # --- top: the tail ---------------------------------------------------------
    ax = axes[0, j]
    m = t > 3050
    ax.plot(t[m], y[m] - f(END_S), lw=0.6, color="0.7", label="raw")
    ax.plot(t[m], ys[m] - f(END_S), lw=1.8, color="k", label="smoothed")
    tl = np.array([3050.0, bp, t.max()])
    ax.plot(tl, y_bp + np.where(tl < bp, s_before, s_after) * (tl - bp) - f(END_S),
            color="#d69e2e", lw=1.6, ls="--",
            label=f"two-line fit: {s_before*1e3:+.3g} -> {s_after*1e3:+.3g} {unit}/ks")
    tc = np.array([END_S, t.max()])
    ax.plot(tc, slopes["endpoint"] * (tc - END_S), color=COLOURS["endpoint"], lw=1.6,
            label=f"creep slope (cycle-2 closure): {slopes['endpoint']*1e3:+.3g} {unit}/ks")
    ax.axvline(END_S, color="k", ls=":", lw=1.0)
    ax.axvspan(END_S, t.max(), color="0.9", alpha=0.6, zorder=0)
    ax.text(END_S + 3, 0.04, "after the\nlast cycle", transform=ax.get_xaxis_transform(),
            fontsize=8, color="0.35")
    ax.set(xlabel="elapsed time (s)",
           ylabel=f"$\\Delta$ {cfg['label'].lower()} from t = 3200 s ({unit})")
    ax.set_title(f"{cfg['label']} - tail turns at {bp:.0f} s and runs at "
                 f"{slopes['tail']/slopes['endpoint']:.0f}x the creep slope", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    # --- bottom: cycle 2 under each slope ---------------------------------------
    ax = axes[1, j]
    c2 = (t >= SCAN_S) & (t <= END_S)
    tcy, ycy = t[c2], ys[c2]
    phase = (tcy - SCAN_S) / SCAN_S
    v = np.where(phase < 0.5, 1.0 - 4.0 * phase, -3.0 + 4.0 * phase)
    for name, sl in slopes.items():
        z = ycy - sl * (tcy - SCAN_S)
        z = z - z[0]
        swing = z.max() - z.min()
        rows.append(dict(run=tag, method=name, slope_per_ks=sl * 1e3, unit=unit,
                         c2_swing=swing, normalised=norm(swing),
                         norm_unit=cfg["norm_unit"], end_gap=z[-1]))
        print(f"  {name:14s} slope {sl*1e3:+9.4f} {unit}/ks   swing {swing:.4f} {unit} = "
              f"{norm(swing):.3f} {cfg['norm_unit']}   end gap {z[-1]:+.4f}")
        ax.plot(v, z, color=COLOURS[name], lw=2.0 if name == "endpoint" else 1.3,
                ls=":" if name == "tail" else "-",
                label=f"{name}: {norm(swing):.3g} {cfg['norm_unit']}")
    ax.axhline(0, color="k", lw=0.5, alpha=0.5)
    ax.invert_xaxis()
    ax.set(xlabel="Synthesized potential (V)",
           ylabel=f"$\\Delta$ {cfg['label'].lower()} from +1 V start ({unit})")
    ax.set_title(f"{cfg['label']} cycle 2 under each creep slope", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best", title="creep slope -> swing")

fig.suptitle("2026-09-29 squished, dried - is the post-protocol tail the creep?\n"
             "No: it is ~5-16x steeper and starts when the sweep stops, so the loop "
             "closure keeps its own per-cycle slope", fontweight="bold", fontsize=12)
fig.savefig("cv_20260929_tail_creep_check.png", bbox_inches="tight")
pd.DataFrame(rows).round(5).to_csv("cv_20260929_tail_creep_check.csv", index=False)
print("\nsaved cv_20260929_tail_creep_check.png and cv_20260929_tail_creep_check.csv")
