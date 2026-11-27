"""
10.14.26 along-decell + PPy sample 1 - FOURTH_STEP scan-rate series (PalmSens),
+1 V -> -1 V -> +1 V at 2.5, 5, 10, 20, 50, 100 mV/s (run in that order, 14:34 -> 15:49,
all on the same sample, so rate and elapsed time are confounded).

The LAST complete scan of each file is used (2.5 and 5 mV/s have one scan, 10/20/50 two,
100 three).

Goal was a diffusion coefficient. The standard routes need a scan-rate dependence that
these data do not have:
  * Randles-Sevcik (i_p ~ v^0.5) needs redox peaks. There are none above 5 mV/s; the
    only feature is a broad cathodic shoulder near -0.65 V at 2.5 / 5 mV/s, and its
    current FALLS from 2.5 to 5 mV/s (-674 -> -591 uA), the opposite of diffusion control.
  * The current is mostly a straight resistive line (~650-1200 ohm), the same on both
    sweeps. Splitting each loop at fixed E into
        i_sym  = (i_anodic + i_cathodic)/2   - rate-independent, leak/ohmic part
        i_half = (i_anodic - i_cathodic)/2   - the loop's half-width, the "stored" part
    the half-width is ~170-240 uA at EVERY rate: power-law exponent b ~ 0
    (b = 1 capacitive, b = 0.5 diffusion-limited). The charge in the loop therefore
    scales as 1/v, i.e. a near-constant current flows for as long as the sweep lasts.
    That is a leak / side reaction with hysteresis, not charging of the film.
  * EIS on the same sample (eis_20261014_randles_fit.py) agrees: phase < 15 deg at every
    frequency, |Z| 290-1240 ohm - the cell is dominated by resistance. With Rs ~ 290-470
    ohm and 1-2 mA flowing, iR drop eats 0.5 V+ of the window at the vertices, and more at
    higher rates.

Geometry (exposed, given 2026-10-15): L 4.0 x W 3.2 x T 0.1960 mm.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RATES = [2.5, 5, 10, 20, 50, 100]                  # mV/s
FILE = "10.14.26-along-decell-ppy-1-FOURTH_STEP-CV-{:g}mVpersec.csv"
L, W, T = 0.40, 0.32, 0.0196                       # cm
VOL = L * W * T                                    # cm^3
CMAP = plt.get_cmap("viridis")
COL = {r: CMAP(k / (len(RATES) - 1) * 0.9) for k, r in enumerate(RATES)}


def last_scan(rate):
    path = FILE.format(rate)
    with open(path, encoding="utf-16") as fh:
        t_meas = fh.read().splitlines()[4].split(",")[1]
    d = pd.read_csv(path, encoding="utf-16", skiprows=5)
    n = d.shape[1] // 2
    v = pd.to_numeric(d.iloc[:, 2 * (n - 1)], errors="coerce")
    i = pd.to_numeric(d.iloc[:, 2 * (n - 1) + 1], errors="coerce")
    m = v.notna() & i.notna()
    return v[m].values, i[m].values, n, t_meas


E = np.linspace(-0.95, 0.95, 381)
rows, curves = [], {}
for r in RATES:
    v, i, n, t_meas = last_scan(r)
    j = int(np.argmin(v))                          # turning point at -1 V
    ic = np.interp(E, v[:j + 1][::-1], i[:j + 1][::-1])   # cathodic leg, +1 -> -1
    ia = np.interp(E, v[j:], i[j:])                        # anodic leg, -1 -> +1
    half, sym = (ia - ic) / 2, (ia + ic) / 2
    slope, icpt = np.polyfit(E, sym, 1)
    q_half = np.trapezoid(half, E) / (r / 1000) / 1000     # mC per sweep
    q_red = np.trapezoid(np.clip(i[:j + 1], None, 0), v[:j + 1]) / (r / 1000) / 1000
    curves[r] = dict(v=v, i=i, half=half, sym=sym)
    rows.append(dict(rate_mV_s=r, scan_used=f"{n} of {n}", started=t_meas,
                     i_max_uA=i.max(), i_min_uA=i.min(),
                     E_at_i_min=v[int(np.argmin(i))],
                     half_width_uA_at_0V=half[np.argmin(np.abs(E))],
                     half_width_uA_mean=half.mean(),
                     R_sym_ohm=1e6 / slope, sym_offset_uA=icpt,
                     Q_loop_mC_per_sweep=q_half, Q_cathodic_mC=q_red,
                     Q_cathodic_C_cm3=q_red / 1000 / VOL))
df = pd.DataFrame(rows)
lr = np.log(df["rate_mV_s"])
b_half = np.polyfit(lr, np.log(df["half_width_uA_mean"]), 1)[0]
b_imax = np.polyfit(lr, np.log(df["i_max_uA"]), 1)[0]
b_imin = np.polyfit(lr, np.log(-df["i_min_uA"]), 1)[0]

plt.rcParams.update({"figure.dpi": 130, "font.size": 10})
fig, axs = plt.subplots(2, 3, figsize=(18, 10.5))

# 1 - raw overlay, last cycle each ---------------------------------------------------
ax = axs[0, 0]
for r in RATES:
    c = curves[r]
    ax.plot(c["v"], c["i"] / 1000, color=COL[r], lw=1.6, label=f"{r:g} mV/s")
ax.set(xlabel="potential (V)", ylabel="current (mA)",
       title="last scan at each rate - all overlaid")
ax.legend(fontsize=8, title="scan rate")

# 2 - current / scan rate (= apparent capacitance) ------------------------------------
ax = axs[0, 1]
for r in RATES:
    c = curves[r]
    ax.plot(c["v"], c["i"] / (r / 1000) / 1e6, color=COL[r], lw=1.4, label=f"{r:g} mV/s")
ax.set(xlabel="potential (V)", ylabel="i / v  (F)",
       title="current / scan rate - a capacitor would collapse onto ONE loop")
ax.legend(fontsize=8)

# 3 - decomposition --------------------------------------------------------------------
ax = axs[0, 2]
for r in RATES:
    c = curves[r]
    ax.plot(E, c["sym"] / 1000, color=COL[r], lw=1.4, label=f"{r:g}: leak R {1e6/np.polyfit(E, c['sym'], 1)[0]:.0f} ohm")
    ax.plot(E, c["half"] / 1000, color=COL[r], lw=1.4, ls="--")
ax.set(xlabel="potential (V)", ylabel="current (mA)",
       title="solid: (i_a + i_c)/2  = leak, same on both sweeps\n"
             "dashed: (i_a - i_c)/2  = loop half-width")
ax.legend(fontsize=7.5)

# 4 - power-law b-value ---------------------------------------------------------------
ax = axs[1, 0]
rr = np.array(RATES, float)
ax.loglog(rr, df["half_width_uA_mean"], "o-", color="#c05621", label=f"loop half-width (b = {b_half:.2f})")
ax.loglog(rr, df["i_max_uA"], "s-", color="#2b6cb0", label=f"max anodic current (b = {b_imax:.2f})")
ax.loglog(rr, -df["i_min_uA"], "^-", color="#2f855a", label=f"max cathodic |current| (b = {b_imin:.2f})")
ref = df["half_width_uA_mean"].iloc[0]
ax.loglog(rr, ref * (rr / rr[0]) ** 0.5, "k--", lw=1, label="b = 0.5 (diffusion)")
ax.loglog(rr, ref * (rr / rr[0]) ** 1.0, "k:", lw=1, label="b = 1 (capacitive)")
ax.set_ylim(80, 6000)
ax.set(xlabel="scan rate (mV/s)", ylabel="current (uA)",
       title="i = a v^b : both references start at the 2.5 mV/s point")
ax.legend(fontsize=8)

# 5 - charge per sweep -------------------------------------------------------------------
ax = axs[1, 1]
ax.loglog(rr, df["Q_loop_mC_per_sweep"], "o-", color="#c05621", label="loop charge (from half-width)")
ax.loglog(rr, df["Q_cathodic_mC"], "s-", color="#7d5ba6", label="all cathodic charge (incl. leak)")
ax.loglog(rr, df["Q_loop_mC_per_sweep"].iloc[0] * (rr / rr[0]) ** -1, "k:", lw=1,
          label="Q ~ 1/v (constant current, no saturation)")
ax.set(xlabel="scan rate (mV/s)", ylabel="charge per sweep (mC)",
       title="charge never saturates at slow rates -> no finite film capacity seen")
ax.legend(fontsize=8)

# 6 - Randles-Sevcik attempt ------------------------------------------------------------
ax = axs[1, 2]
ax.plot(np.sqrt(rr), df["i_max_uA"] / 1000, "s-", color="#2b6cb0", label="max anodic (at +1 V vertex)")
ax.plot(np.sqrt(rr), -df["i_min_uA"] / 1000, "^-", color="#2f855a", label="max cathodic |i|")
for x, y, e in zip(np.sqrt(rr), -df["i_min_uA"] / 1000, df["E_at_i_min"]):
    ax.annotate(f"{e:+.2f} V", (x, y), textcoords="offset points", xytext=(4, -10), fontsize=7)
ax.set(xlabel="sqrt(scan rate)  (mV/s)$^{1/2}$", ylabel="|current| (mA)",
       title="Randles-Sevcik plot: not linear through 0, and the 'peaks'\n"
             "are the vertex currents (E labelled) -> no D from this")
ax.legend(fontsize=8)
ax.set_xlim(0, None); ax.set_ylim(0, None)

for a in axs.flat:
    a.grid(alpha=0.3, which="both")
fig.suptitle("10.14.26 along-decell + PPy #1 - CV scan-rate series (FOURTH_STEP), last scan of each file, "
             "+1 -> -1 -> +1 V\nexposed 4.0 x 3.2 x 0.196 mm; rates run slow -> fast "
             "(14:34 -> 15:49) on one sample", fontweight="bold")
fig.tight_layout()
fig.savefig("cv_20261014_scan_rate_series.png", bbox_inches="tight")
df.round(4).to_csv("cv_20261014_scan_rate_series.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 20)
print(df.round(3).to_string(index=False))
print(f"b: half-width {b_half:.3f}, anodic max {b_imax:.3f}, cathodic max {b_imin:.3f}")
