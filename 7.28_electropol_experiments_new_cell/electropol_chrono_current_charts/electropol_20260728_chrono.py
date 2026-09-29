"""
Galvanostatic electropolymerisation run of 2026-07-28 (new electropol cell).

07-28-26_Electropol.csv is a PalmSens/PSTrace UTF-16 export of a single
chronopotentiometry block (CP, E vs t): 40001 points at 1 s, i.e. 11.1 h of
deposition starting 2026-07-28 18:29:45. The applied current is NOT in the
export, so no charge / thickness is computed here - only the potential history.

Four panels:
  (a) the whole 11.1 h trace - nucleation spike, trough, then the slow climb
  (b) the first 10 min on a log time axis - where the film nucleates
  (c) the growth rate dE/dt (mV/h), boxcar-smoothed
  (d) the ~32 min periodic ripple that rides on the entire run (detrended),
      which is an environmental cycle, not electrochemistry
"""

import numpy as np
import matplotlib.pyplot as plt

CSV = "07-28-26_Electropol.csv"
OUT = "electropol_20260728_chrono.png"

C_TRACE = "#2b6cb0"   # potential
C_RATE = "#b7791f"    # dE/dt
C_RIPPLE = "#2f855a"  # detrended ripple
C_INK = "#1a202c"
C_MUTED = "#718096"

ZOOM_S = 600            # panel (b) window
RATE_WINDOW_S = 601     # boxcar for dE/dt, odd
BASE_WINDOW_S = 3601    # boxcar defining the slow baseline for panel (d), odd
RIPPLE_VIEW_H = (5.0, 7.0)
SETTLED_S = 7200        # ripple statistics ignore the nucleation transient


def load(path):
    """PSTrace UTF-16 export -> (t seconds, E volts). Header is 6 lines."""
    text = open(path, "rb").read().decode("utf-16")
    rows = []
    for line in text.splitlines()[6:]:
        line = line.strip().lstrip("﻿")
        if not line:
            continue
        a, b = line.split(",")[:2]
        rows.append((float(a), float(b)))
    d = np.array(rows)
    return d[:, 0], d[:, 1]


def smooth(y, n):
    """Centred boxcar, edge-padded so the output keeps its length."""
    pad = n // 2
    return np.convolve(np.pad(y, pad, mode="edge"), np.ones(n) / n, mode="valid")


t, v = load(CSV)
h = t / 3600.0
mv = v * 1e3

v_s = smooth(v, RATE_WINDOW_S)
dedt = np.gradient(v_s, t) * 1e3 * 3600.0                  # mV per hour

ripple = (v - smooth(v, BASE_WINDOW_S)) * 1e3              # mV about the baseline
settled = t >= SETTLED_S
r = ripple[settled]
freq = np.fft.rfftfreq(r.size, d=1.0)
power = np.abs(np.fft.rfft((r - r.mean()) * np.hanning(r.size))) ** 2
period_min = 1.0 / freq[1 + int(np.argmax(power[1:]))] / 60.0
ripple_p2p = np.percentile(r, 99) - np.percentile(r, 1)

early = t <= 2 * 3600
i_spike = int(np.argmax(v[early]))                         # nucleation overshoot
i_trough = i_spike + int(np.argmin(v[early][i_spike:]))    # dip that follows it
i_peak = int(np.argmax(v_s))

fig = plt.figure(figsize=(13, 8.4))
gs = fig.add_gridspec(2, 3, height_ratios=[1.3, 1.0], hspace=0.36, wspace=0.28)
ax_full = fig.add_subplot(gs[0, :])
ax_zoom = fig.add_subplot(gs[1, 0])
ax_rate = fig.add_subplot(gs[1, 1])
ax_rip = fig.add_subplot(gs[1, 2])

for ax in (ax_full, ax_zoom, ax_rate, ax_rip):
    ax.grid(alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

# (a) full run -------------------------------------------------------------
ax_full.plot(h, mv, lw=0.9, color=C_TRACE)
ax_full.set_xlabel("Time (h)")
ax_full.set_ylabel("Potential (mV vs ref)")
ax_full.set_title("(a)  Galvanostatic electropolymerisation, full 11.1 h run",
                  loc="left", fontsize=11, color=C_INK)
ax_full.set_xlim(0, h.max())
ax_full.set_ylim(mv.min() - 4, mv.max() + 9)

notes = [
    (h[0], mv[0], f"start {mv[0]:.0f} mV", (0.55, -20)),
    (h[i_spike], mv[i_spike], f"nucleation spike {mv[i_spike]:.0f} mV "
                              f"@ {t[i_spike] / 60:.0f} min", (0.55, 12)),
    (h[i_trough], mv[i_trough], f"trough {mv[i_trough]:.0f} mV "
                                f"@ {h[i_trough]:.1f} h", (0.55, -14)),
    (h[i_peak], v_s[i_peak] * 1e3, f"plateau {v_s[i_peak] * 1e3:.0f} mV "
                                   f"@ {h[i_peak]:.1f} h", (-2.9, 7)),
]
for x, y, label, (dx, dy) in notes:
    ax_full.annotate(label, xy=(x, y), xytext=(x + dx, y + dy), fontsize=8.5,
                     color=C_MUTED, va="center",
                     arrowprops=dict(arrowstyle="-", lw=0.7, color=C_MUTED))

ax_full.axvspan(0, ZOOM_S / 3600.0, color=C_TRACE, alpha=0.10, lw=0)
ax_full.text(ZOOM_S / 3600.0 + 0.1, mv.min() - 1.5, "(b)", fontsize=8,
             color=C_MUTED)
ax_full.axvspan(*RIPPLE_VIEW_H, color=C_RIPPLE, alpha=0.10, lw=0)
ax_full.text(RIPPLE_VIEW_H[1] + 0.1, mv.min() - 1.5, "(d)", fontsize=8,
             color=C_MUTED)

# (b) nucleation transient --------------------------------------------------
m = t <= ZOOM_S
ax_zoom.plot(t[m], mv[m], lw=1.2, color=C_TRACE)
ax_zoom.set_xscale("symlog", linthresh=1)
ax_zoom.set_xlabel("Time (s, log)")
ax_zoom.set_ylabel("Potential (mV vs ref)")
ax_zoom.set_title(f"(b)  Nucleation, first {ZOOM_S // 60} min", loc="left",
                  fontsize=11, color=C_INK)
rise = mv[np.searchsorted(t, 60)] - mv[0]
ax_zoom.text(0.97, 0.06, f"+{rise:.0f} mV in the first 60 s",
             transform=ax_zoom.transAxes, ha="right", fontsize=8.5, color=C_MUTED)

# (c) growth rate -----------------------------------------------------------
ax_rate.axhline(0, lw=0.8, color=C_MUTED)
ax_rate.plot(h, dedt, lw=1.0, color=C_RATE)
ax_rate.set_xlabel("Time (h)")
ax_rate.set_ylabel("dE/dt (mV h$^{-1}$)")
ax_rate.set_title(f"(c)  Drift rate ({RATE_WINDOW_S} s smoothing)", loc="left",
                  fontsize=11, color=C_INK)
ax_rate.set_xlim(0, h.max())
lo, hi = np.percentile(dedt[t > 300], [0.5, 99.5])
ax_rate.set_ylim(lo - 2, hi + 2)
ax_rate.text(0.97, 0.06, "swings are the same ripple as (d)",
             transform=ax_rate.transAxes, ha="right", fontsize=8.5, color=C_MUTED)

# (d) the periodic ripple ---------------------------------------------------
w = (h >= RIPPLE_VIEW_H[0]) & (h <= RIPPLE_VIEW_H[1])
ax_rip.axhline(0, lw=0.8, color=C_MUTED)
ax_rip.plot(h[w], ripple[w], lw=1.1, color=C_RIPPLE)
ax_rip.set_xlabel("Time (h)")
ax_rip.set_ylabel("E - baseline (mV)")
ax_rip.set_title("(d)  Ripple, baseline removed", loc="left", fontsize=11,
                 color=C_INK)
ax_rip.set_xlim(*RIPPLE_VIEW_H)
r_lo, r_hi = ripple[w].min(), ripple[w].max()
ax_rip.set_ylim(r_lo - 1.3, r_hi + 0.9)
y0 = r_lo - 0.75
x0 = RIPPLE_VIEW_H[0] + 0.12
ax_rip.annotate("", xy=(x0, y0), xytext=(x0 + period_min / 60.0, y0),
                arrowprops=dict(arrowstyle="<->", lw=0.9, color=C_MUTED))
ax_rip.text(x0 + period_min / 120.0, y0 + 0.1, f"{period_min:.0f} min",
            ha="center", va="bottom", fontsize=8.5, color=C_MUTED)
ax_rip.text(0.97, 0.04, f"{ripple_p2p:.1f} mV p-p", transform=ax_rip.transAxes,
            ha="right", va="bottom", fontsize=8.5, color=C_MUTED)

fig.suptitle("2026-07-28 electropolymerisation, new cell - chronopotentiometry",
             fontsize=13, color=C_INK, x=0.045, ha="left", y=0.985)
fig.text(0.045, 0.945,
         f"{len(t):,} pts @ 1 s   |   {h.max():.2f} h   |   "
         f"E {mv.min():.0f}-{mv.max():.0f} mV   |   "
         "applied current not in the export",
         fontsize=9, color=C_MUTED)

fig.savefig(OUT, dpi=180, bbox_inches="tight", facecolor="white")
print(f"wrote {OUT}")
print(f"  duration          {h.max():.2f} h ({len(t):,} points)")
print(f"  E start/end       {mv[0]:.1f} -> {mv[-1]:.1f} mV")
print(f"  nucleation spike  {mv[i_spike]:.1f} mV @ {t[i_spike] / 60:.1f} min")
print(f"  trough            {mv[i_trough]:.1f} mV @ {h[i_trough]:.2f} h")
print(f"  plateau (smooth)  {v_s[i_peak] * 1e3:.1f} mV @ {h[i_peak]:.2f} h")
print(f"  ripple            {period_min:.1f} min period, {ripple_p2p:.2f} mV p-p")
