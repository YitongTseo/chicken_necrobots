"""
Talk figure (dark, same style as cold_pyrrole_in_tissue_experiments_5.22.26/
square_wave_20260615_talk_figure.py) for the 2026-07-29 endurance run on the 1000 um ALONG
decell chicken + PPy sample: +1 V / -1 V, 10 s per step, 5 h (893 cycles on the scope).

Shows the FIRST N_CYC cycles only. Over that window the 0.672 % scope-vs-potentiostat clock
mismatch (see endurance_20260729_waveform_zoom.py) amounts to < 1.5 s, so the drawn voltage
is in phase with the force. Later windows are NOT shown: after hours the residual phase
drift makes the voltage overlay unreliable.

Force: CH2 x 56.7 mN/V, Savitzky-Golay 21/3, then the slow drift removed by subtracting a
one-period (20.13 s) centred moving average, so the trace is the actuation ripple only.
Shown as stress over the measured area 5.0 x 0.223 mm = 1.115 mm^2, labelled "Force (kPa)"
as requested for the talk.
A second figure (_points) plots every logged sample as a dot with NO smoothing (raw force
minus the same one-period moving average), so viewers can see the data are not drawn on.
Each logged sample is itself the scope's MEAN measurement, read about every 0.49 s. Voltage is the reconstructed +-1 V square wave with the period
fitted on the scope clock (20.1345 s), aligned so +1 V starts at t = 0.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

SCOPE = "1Vto-1V_FORCE_10sec_each_phase_scope_log_20260729_182740.csv"
GAIN = 56.7
AREA = 5.0 * 0.223
PERIOD = 20.1345                 # s, scope clock (endurance_20260729_waveform_zoom.py)
N_CYC = 10
C = dict(bg="#1a1a19", ink="#f0efec", ink2="#c3c2b7", grid="#3a3a37", line="#ff8a57",
         volt="#c3c2b7", band="#ff8a57")

d = pd.read_csv(SCOPE)
t = d["elapsed_s"].values
f = savgol_filter(d["ch2_MEAN_V"].values * GAIN, 21, 3)
dt = np.median(np.diff(t))
w = int(round(PERIOD / dt)) | 1
base = pd.Series(f).rolling(w, center=True, min_periods=w // 2).mean().values
ripple = (f - base) / AREA                                   # kPa
raw = d["ch2_MEAN_V"].values * GAIN
base_raw = pd.Series(raw).rolling(w, center=True, min_periods=w // 2).mean().values
ripple_raw = (raw - base_raw) / AREA                          # kPa, unsmoothed
m = (t >= 0) & (t <= N_CYC * PERIOD)
tt, yy, yr = t[m], ripple[m], ripple_raw[m]
print(f"{m.sum()} logged samples in the window")
print(f"dt {dt:.3f} s, baseline window {w} pts; window pk-pk {np.nanmax(yy)-np.nanmin(yy):.2f} kPa "
      f"({(np.nanmax(yy)-np.nanmin(yy))*AREA:.2f} mN)")


def volts(x):
    return np.where((x % PERIOD) < PERIOD / 2, 1.0, -1.0)


def make(points):
    plt.rcParams.update({"font.size": 15, "font.family": "DejaVu Sans"})
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7.2), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1, 2.1], hspace=0.12))
    fig.patch.set_facecolor(C["bg"])
    xg = np.linspace(0, N_CYC * PERIOD, 4000)
    for ax in (a1, a2):
        ax.set_facecolor(C["bg"])
        for k in range(N_CYC):
            ax.axvspan(k * PERIOD, k * PERIOD + PERIOD / 2, color=C["band"], alpha=0.07, lw=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(C["ink2"])
        ax.tick_params(colors=C["ink2"], labelsize=13)
        ax.grid(axis="y", color=C["grid"], lw=0.8)
        ax.set_axisbelow(True)
    a1.plot(xg, volts(xg), color=C["volt"], lw=2.5, drawstyle="steps-post")
    a1.set_ylim(-1.5, 1.5)
    a1.set_yticks([-1, 1], ["-1 V", "+1 V"])
    a1.set_ylabel("Voltage Control", color=C["ink"], fontsize=15)
    if points:
        a2.plot(tt, yr, color=C["line"], lw=0.8, alpha=0.35)
        a2.plot(tt, yr, "o", color=C["line"], ms=4.5, mec=C["bg"], mew=0.6)
    else:
        a2.plot(tt, yy, color=C["line"], lw=3)
    a2.axhline(0, color=C["ink2"], lw=0.8)
    a2.set_ylabel("Force (kPa)", color=C["ink"], fontsize=15)
    a2.set_xlabel("seconds", color=C["ink"], fontsize=15)
    a2.set_xlim(0, N_CYC * PERIOD)
    fig.suptitle("Every time the voltage flips, the tissue answers.", color=C["ink"], fontsize=19,
                 fontweight="bold", x=0.08, ha="left", y=0.98)
    fig.text(0.08, 0.915, "polypyrrole-infused chicken muscle, 10 s steps - it kept this up for 5 hours",
             color=C["ink2"], fontsize=14, ha="left")
    out = "endurance_20260729_talk_dark_points.png" if points else "endurance_20260729_talk_dark.png"
    fig.savefig(out, bbox_inches="tight", dpi=200, facecolor=C["bg"])
    plt.close(fig)
    print("saved", out)


make(points=False)
make(points=True)
