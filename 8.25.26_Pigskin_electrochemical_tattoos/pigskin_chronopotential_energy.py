"""
Energy delivered during the 2026-08-27 pigskin chronopotentiometry run.

File: 8.27.26-pigskin-chronopotential.csv - PalmSens "Mixed Mode" export, UTF-16,
5 header rows, then side-by-side (s, V) and (s, uA) columns on the same 0.5 s time base.
The last row is empty. Current is held at -300.05 uA for the whole run (4.32 h). The
potential floats from -3.2 V up to about -2.0 V over the first hour, then falls to about
-3.9 V after about 1.6 h.

    energy  E = integral( V(t) * I(t) dt )      (trapezoid rule)
    charge  Q = integral( I(t) dt )

V and I are both negative, so V*I > 0 throughout: the instrument is putting energy in.

CAVEAT - what "V" is. The PalmSens reports the working-electrode potential against
whatever the reference lead is on. In a 2-electrode setup (RE shorted to CE) that is the
full cell voltage, so E is the total electrical energy driven through the skin plus both
electrode interfaces. In a 3-electrode setup it is only WE vs RE, so E undercounts the
total - the drop between RE and CE is not measured.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

F = "8.27.26-pigskin-chronopotential.csv"

d = pd.read_csv(F, encoding="utf-16", skiprows=5).apply(pd.to_numeric, errors="coerce")
d = d.dropna()
d.columns = ["t_s", "V", "t_s_i", "i_uA"]
assert np.allclose(d["t_s"], d["t_s_i"]), "E and i time bases differ"

t = d["t_s"].values
v = d["V"].values
i = d["i_uA"].values * 1e-6                       # A
p = v * i                                          # W, > 0 = delivered

step_E = np.concatenate([[0], 0.5 * (p[1:] + p[:-1]) * np.diff(t)])
step_Q = np.concatenate([[0], 0.5 * (i[1:] + i[:-1]) * np.diff(t)])
E_cum = np.cumsum(step_E)                          # J
Q_cum = np.cumsum(step_Q)                          # C

E, Q = E_cum[-1], Q_cum[-1]
print(f"duration        : {t[-1]:.1f} s = {t[-1] / 3600:.3f} h  ({len(t)} pts, dt 0.5 s)")
print(f"current         : {i.mean() * 1e6:.2f} uA (min {i.min() * 1e6:.2f}, max {i.max() * 1e6:.2f})")
print(f"potential       : mean {v.mean():.3f} V, range {v.min():.3f} to {v.max():.3f} V")
print(f"charge          : {abs(Q):.3f} C = {abs(Q) / 3.6:.3f} mAh")
print(f"ENERGY          : {E:.2f} J = {E / 3600 * 1000:.3f} mWh")
print(f"mean power      : {E / t[-1] * 1000:.3f} mW   (peak {p.max() * 1000:.3f} mW)")
print("per hour:")
for h in range(int(np.ceil(t[-1] / 3600))):
    s = (t >= h * 3600) & (t < (h + 1) * 3600)
    print(f"  hour {h + 1}: {step_E[s].sum():6.2f} J  (mean V {v[s].mean():.3f}, "
          f"{(t[s][-1] - t[s][0]) / 60:.0f} min)")

fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
h = t / 3600
ax[0].plot(h, v, color="#2b6cb0", lw=1)
ax[0].set_ylabel("potential (V)")
ax[0].set_title(f"held at {i.mean() * 1e6:.1f} $\\mu$A for {t[-1] / 3600:.2f} h", fontsize=10)
ax[1].plot(h, p * 1000, color="#c05621", lw=1)
ax[1].axhline(E / t[-1] * 1000, color="k", ls=":", lw=1,
              label=f"mean {E / t[-1] * 1000:.2f} mW")
ax[1].set_ylabel("power V$\\cdot$I (mW)")
ax[1].legend(fontsize=9)
ax[2].plot(h, E_cum, color="#2f855a", lw=1.8, label="energy (J)")
ax[2].set_ylabel("cumulative energy (J)")
ax2 = ax[2].twinx()
ax2.plot(h, np.abs(Q_cum), color="0.5", lw=1.2, ls="--", label="charge (C)")
ax2.set_ylabel("cumulative |charge| (C)", color="0.4")
ax[2].annotate(f"{E:.1f} J = {E / 3600 * 1000:.2f} mWh\n{abs(Q):.2f} C = {abs(Q) / 3.6:.2f} mAh",
               xy=(0.02, 0.95), xycoords="axes fraction", ha="left", va="top",
               fontsize=10, fontweight="bold")
ax[2].set_xlabel("elapsed time (h)")
for a in ax:
    a.grid(alpha=0.3)
fig.suptitle("2026-08-27 pigskin chronopotentiometry - energy delivered",
             fontweight="bold")
fig.tight_layout()
fig.savefig("pigskin_chronopotential_energy.png", dpi=130)
print("saved pigskin_chronopotential_energy.png")
