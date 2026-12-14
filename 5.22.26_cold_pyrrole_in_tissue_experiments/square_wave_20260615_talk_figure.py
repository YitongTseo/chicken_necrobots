"""
Talk figure: "voltage in -> tissue pulls" for the 2026-06-15 square-wave run on the 2-day
formalin-fixed decell chicken + PPy construct. Two panels, nothing else:
  top    - applied voltage, +1 V / -1 V, 1500 s (25 min) per step
  bottom - change in stress (kPa), creep-corrected, from the scope force log (CH2)

Processing is identical to square_wave_20260615_force_current_potential.ipynb (MAD outlier
filter, Savitzky-Golay 101/3, linear creep removed between the two -1 V -> +1 V reversals at
3000 s and 6000 s), EXCEPT the area and the window: the plot starts at 2400 s, 10 min
before the first -1 V -> +1 V switch, so it reads rest -> pull -> release -> pull. The
dropped part (0-2400 s) is the setup hold and the first, still-settling release. Area:
the notebook used 2.5 x 0.45 mm; the measured table 6.16.26_.../sizes.csv has the 2-day
sample at 2.8 x 0.45 mm = 1.26 mm^2, which is what the cross-sample figures use, so that
is used here. Stress is shown as the change from the -1 V level (anchor = force at 3000 s).

Writes a light and a dark (projector) version, plus a raw/uncorrected backup slide, and a
"_full_" pair starting at the first reversal (1500 s): release, pull, release, pull (82 min).
The whole run is 6420 s (107 min); 0-1500 s is the initial +1 V hold with nothing to compare.
Y labels per the talk: "Voltage Control" / "Force (kPa)" (kPa is really stress, force/area).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

SCOPE = "scope_log_20260615_151214_2day_decell_tissue_1500sec_square_wave_potential_1v_then_neg1V.csv"
GAIN = 56.7                     # mN/V, Aurora Force Out, 1x
AREA = 2.8 * 0.45               # mm^2, sizes.csv (2_DAY)
HALF = 1500.0                   # s per step
T0, T1, START = 3000.0, 6000.0, 2400.0   # plot from 10 min before the first -1 -> +1 V switch

THEMES = {
    "light": dict(bg="#fcfcfb", ink="#0b0b0b", ink2="#52514e", grid="#e4e3df", line="#eb6834",
                  volt="#52514e", band="#eb6834"),
    "dark":  dict(bg="#1a1a19", ink="#f0efec", ink2="#c3c2b7", grid="#3a3a37", line="#ff8a57",
                  volt="#c3c2b7", band="#ff8a57"),
}


def mark_outliers(x, window=41, k=5.0):
    s = pd.Series(x)
    med = s.rolling(window, center=True, min_periods=1).median()
    ad = (s - med).abs()
    mad = ad.rolling(window, center=True, min_periods=1).median()
    mad = mad.clip(lower=max(np.nanstd(x) * 1e-3, 1e-9))
    return (ad > k * mad).values


d = pd.read_csv(SCOPE)
d = d.loc[~mark_outliers(d["ch2_MEAN_V"].values)].copy()
t = d["elapsed_s"].values
f = d["ch2_MEAN_V"].values * GAIN
fs = savgol_filter(f, 101, 3)
F0, F1 = np.interp(T0, t, fs), np.interp(T1, t, fs)
slope = (F1 - F0) / (T1 - T0)
corr = fs - slope * (t - T0)                       # creep removed, anchored at 3000 s
m = t >= START
tm = (t[m] - START) / 60.0                         # minutes from the first switch
dstress = (corr[m] - F0) / AREA                    # kPa change from the -1 V level
raw_stress = (fs[m] - fs[m][0]) / AREA             # uncorrected backup
t_end = tm[-1]


def volts(tt_min):
    k = np.floor((tt_min * 60 + START) / HALF + 1e-9).astype(int)
    return np.where(k % 2 == 0, 1.0, -1.0)


# step-level summary for the speaker notes
plateaus = []
for a in np.arange(START, t[-1], HALF):
    w = (t >= a + HALF - 300) & (t < min(a + HALF, t[-1]))
    if w.sum() > 10:
        plateaus.append((a, volts(np.array([(a - START) / 60 + 1]))[0], (corr[w].mean() - F0) / AREA))
for a, v, s in plateaus:
    print(f"step from {a:.0f} s at {v:+.0f} V: last-5-min stress change {s:+.1f} kPa")
print(f"creep removed {slope*1000:+.2f} mN/1000 s; area {AREA:.3f} mm^2")


def figure(theme, y, ylabel, title, out):
    c = THEMES[theme]
    plt.rcParams.update({"font.size": 15, "font.family": "DejaVu Sans"})
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7.2), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1, 2.1], hspace=0.12))
    fig.patch.set_facecolor(c["bg"])
    tg = np.linspace(0, t_end, 3000)
    vg = volts(tg)
    for ax in (a1, a2):
        ax.set_facecolor(c["bg"])
        for a in np.arange(0, t_end, 0.5):               # shade the +1 V steps
            if volts(np.array([a + 0.25]))[0] > 0:
                ax.axvspan(a, min(a + 0.5, t_end), color=c["band"], alpha=0.07, lw=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(c["ink2"])
        ax.tick_params(colors=c["ink2"], labelsize=13)
        ax.grid(axis="y", color=c["grid"], lw=0.8)
        ax.set_axisbelow(True)
    a1.plot(tg, vg, color=c["volt"], lw=2.5, drawstyle="steps-post")
    a1.set_ylim(-1.5, 1.5)
    a1.set_yticks([-1, 1], ["-1 V", "+1 V"])
    a1.set_ylabel("Voltage Control", color=c["ink"], fontsize=15)
    a2.plot(tm, y, color=c["line"], lw=3)
    a2.axhline(0, color=c["ink2"], lw=0.8)
    a2.set_ylabel(ylabel, color=c["ink"], fontsize=15)
    a2.set_xlabel("minutes", color=c["ink"], fontsize=15)
    a2.set_xlim(0, t_end)
    a2.set_xticks(np.arange(0, t_end + 1, 10))
    fig.suptitle(title, color=c["ink"], fontsize=19, fontweight="bold", x=0.08, ha="left", y=0.98)
    fig.text(0.08, 0.915, "polypyrrole-infused chicken muscle, held at fixed length",
             color=c["ink2"], fontsize=14, ha="left")
    fig.savefig(out, bbox_inches="tight", dpi=200, facecolor=c["bg"])
    plt.close(fig)
    print("saved", out)


for th in THEMES:
    figure(th, dstress, "Force (kPa)",
           "Flip the voltage and the tissue pulls. Flip it back and it lets go.",
           f"square_wave_20260615_talk_{th}.png")
# --- longer version: from the first reversal at 1500 s (adds the first release) --------
START = 1500.0
m = t >= START
tm = (t[m] - START) / 60.0
dstress = (corr[m] - F0) / AREA
t_end = tm[-1]
for th in THEMES:
    figure(th, dstress, "Force (kPa)",
           "Flip the voltage and the tissue pulls. Flip it back and it lets go.",
           f"square_wave_20260615_talk_full_{th}.png")
START = 2400.0
m = t >= START
tm = (t[m] - START) / 60.0
t_end = tm[-1]
figure("light", raw_stress, "Force (kPa), NOT creep-corrected",
       "Same run, raw signal (slow creep left in)",
       "square_wave_20260615_talk_raw_backup.png")
