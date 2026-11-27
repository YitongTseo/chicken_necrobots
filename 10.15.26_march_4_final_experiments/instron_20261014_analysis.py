"""
Instron cyclic loading + pull-to-failure, 2026-10-14, electropolymerised decell chicken
construct #1, UNACTUATED.  Specimen label in the file: decell_chicken_construct_1_electropol_10.14

Source: 10.14.26_electropol_sample1_unactuated_mechanical.id_tcyclic (Bluehill raw data).
The .is_tcyclic next to it is UTF-16 XML (method + specimen settings, no data points);
the .pdf is the force-displacement report.

--- .id_tcyclic binary layout (reverse-engineered 2026-10-15, checked against the PDF) ---
  file magic  da 7a ac 9d, then per specimen a header that starts "~Www" (7e 57 77 77),
  carries the specimen number and the point count, and ends with a "~WUU" record.
  Data are fixed 32-byte little-endian records:
      int32  step type   (3 = loading, 6 = unloading, 4 = transition, 5 = pull to failure)
      f32    displacement (mm)
      f32    force (kN)                      -> x 1e6 = mN
      f32    time (s, from specimen start)
      f32    cycle count   (0, 0.5, 1, ...   - +0.5 at every turn; reset in the failure step)
      f32    unused / 0
      f32    total cycle count (same counter, not reset)
      f32    unused / 0
  Specimen 1: 66,227 points (the last record is file footer, dropped), 124 s.
  Specimen 2: 560,488 points, 1103 s.  Sampling ~1 kHz.
  Channel identity confirmed against the PDF: 300 mN cycle tops, ~500 mN peak, 6.8 mm end.

--- what was run ---
  Both "specimens" are the SAME piece run back to back (same label; specimen 2 starts at
  0.414 mm, where specimen 1 stopped, 15 s later), so they are stitched into one history:
    * specimen 1: 3 cycles + a 4th loading that was stopped at ~200 mN
    * specimen 2: 20 cycles, then a displacement ramp to 6.8 mm (failure)
  Each cycle loads to a 300 mN force limit, then unloads to 0 mm displacement.
  Cycles 1 and 5 start mid-load (0.178 mm / 44 mN and 0.414 mm / 160 mN - the start of
  each specimen), so their loading branches are partial and they are flagged incomplete.

--- geometry ---
  User-given exposed region: L0 4.0 mm, W 3.2 mm, T 0.1960 mm (area 0.627 mm^2).
  The Bluehill file still holds the method DEFAULTS (W 10, T 0.1, L 6 mm, fixture
  separation 6 mm) - those were never set, so they are NOT used here. Strain uses
  L0 = 4 mm, which assumes the grip-to-grip free length is the 4 mm exposed region.

Caveats:
  * Force goes NEGATIVE (to about -45 mN) at the bottom of every cycle. A thin wet sheet
    cannot carry 45 mN of compression, so this is most likely a load-cell zero offset
    (balanced with something on the cell) and/or the 0 mm return point being shorter
    than the slack length. Force is reported RAW (no re-zeroing); energies and moduli
    use differences and are unaffected by a constant offset, but absolute stresses
    (peak, UTS) would shift by up to ~45 mN / 0.627 mm^2 = ~70 kPa if the offset is real.
  * Displacement is crosshead displacement (includes any grip slip / compliance).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "10.14.26_electropol_sample1_unactuated_mechanical.id_tcyclic")
L0_MM, W_MM, T_MM = 4.0, 3.2, 0.1960
AREA = W_MM * T_MM                          # mm^2;  mN / mm^2 = kPa


# ------------------------------------------------------------------ decode ---
def decode(path):
    b = open(path, "rb").read()
    blocks = []
    pos = 0
    while True:
        h = b.find(b"~Www", pos)
        if h < 0:
            break
        spec = int.from_bytes(b[h + 4:h + 8], "little")
        n = int.from_bytes(b[h + 12:h + 16], "little")
        start = b.find(b"~WUU", h) + 32          # first data record after "~WUU"
        n = min(n, (len(b) - start) // 32)
        rec = np.frombuffer(b[start:start + 32 * n], dtype="<f4").reshape(n, 8)
        typ = np.frombuffer(b[start:start + 32 * n], dtype="<i4").reshape(n, 8)[:, 0]
        # the last record of a block is file footer (type 3 but garbage values)
        ok = np.isin(typ, (3, 4, 5, 6)) & (np.abs(rec[:, 1]) < 1e3) & (rec[:, 3] > 1e-4)
        blocks.append(pd.DataFrame(dict(
            specimen=spec, step=typ[ok], t_s=rec[ok, 3], ext_mm=rec[ok, 1],
            load_mN=rec[ok, 2] * 1e6, cycle_count=rec[ok, 4], total_cycles=rec[ok, 6])))
        pos = start + 32 * (n - 1)              # last "record" overlaps the next header
    return blocks


s1, s2 = decode(RAW)
s2 = s2.assign(t_s=s2["t_s"] + s1["t_s"].iloc[-1] + 15.0)   # 15 s gap between runs
d = pd.concat([s1, s2], ignore_index=True)
d["strain_pct"] = d["ext_mm"] / L0_MM * 100
d["stress_kPa"] = d["load_mN"] / AREA

# global cycle number: every contiguous run of loading (step 3) opens a new cycle and the
# unloading run after it belongs to it. (The cycle counter in the file ticks over a few
# points before the step type changes, so it is not used to split cycles.)
# specimen 1 -> cycles 1-4 (4 = loading stopped at ~200 mN), specimen 2 -> cycles 5-24
d["cycle"] = 0                                                # 0 = transition / failure ramp
offset = 0
for sp in (1, 2):
    m = (d.specimen == sp).values
    st = d.loc[m, "step"].values
    new_load = (st == 3) & np.r_[True, st[:-1] != 3]
    c = np.cumsum(new_load) + offset
    d.loc[m, "cycle"] = np.where(np.isin(st, (3, 6)), c, 0)
    offset = c.max()
d["branch"] = d["step"].map({3: "load", 6: "unload", 4: "transition", 5: "failure"})

print(f"decoded {len(s1)} + {len(s2)} points; cycles: "
      f"{sorted(d.loc[d.cycle > 0, 'cycle'].unique())}")
# tidy export, thinned to ~100 Hz (full 1 kHz is reproducible from this script)
d.iloc[::10].round(6).to_csv(
    os.path.join(HERE, "instron_20261014_tidy_100Hz.csv"), index=False)


# ---------------------------------------------------------- per-cycle stats ---
def energy_uJ(x_mm, f_mN):                       # mN * mm = uJ
    return np.trapezoid(f_mN, x_mm)


rows = []
for c in sorted(d.loc[d.cycle > 0, "cycle"].unique()):
    ld = d[(d.cycle == c) & (d.branch == "load")]
    ul = d[(d.cycle == c) & (d.branch == "unload")]
    if len(ld) < 50:
        continue
    ip = ld["load_mN"].values.argmax()
    peak = ld["load_mN"].values[ip]
    # cycles 1 and 5 start mid-load (0.18 / 0.41 mm), cycle 4 was stopped at ~200 mN
    complete = (peak > 290) and len(ul) > 50 and ld["ext_mm"].iloc[0] < 0.05
    x, f = ld["ext_mm"].values, ld["load_mN"].values
    # extension where the loading branch crosses 0 mN (slack / residual set marker)
    above = np.where(f > 0)[0]
    x0 = x[above[0]] if len(above) else np.nan
    # tangent modulus: linear fit over the top half of the loading branch (150-300 mN)
    m = (f >= 0.5 * peak) & (np.arange(len(f)) <= ip)
    k = np.polyfit(x[m], f[m], 1)[0] if m.sum() > 10 else np.nan    # mN/mm
    e_tan = k / AREA * L0_MM / 1000                                  # MPa
    e_sec = (peak / AREA) / ((x[ip] - x0) / L0_MM) / 1000 if np.isfinite(x0) else np.nan
    w_load = energy_uJ(x[:ip + 1], f[:ip + 1])
    w_unl = -energy_uJ(ul["ext_mm"].values, ul["load_mN"].values) if len(ul) > 50 else np.nan
    rows.append(dict(
        cycle=c, specimen=int(ld.specimen.iloc[0]), complete=complete,
        peak_load_mN=peak, peak_stress_kPa=peak / AREA,
        ext_at_peak_mm=x[ip], strain_at_peak_pct=x[ip] / L0_MM * 100,
        min_load_mN=(ul["load_mN"].min() if len(ul) else np.nan),
        zero_load_ext_mm=x0, zero_load_strain_pct=x0 / L0_MM * 100,
        tangent_modulus_MPa=e_tan, secant_modulus_MPa=e_sec,
        loading_energy_uJ=w_load, unloading_energy_uJ=w_unl,
        hysteresis_uJ=w_load - w_unl,
        loss_ratio=(w_load - w_unl) / w_load if w_load > 0 else np.nan,
        hysteresis_kJ_per_m3=(w_load - w_unl) / (AREA * L0_MM) * 1e3 / 1e3))
pc = pd.DataFrame(rows)
pc.round(5).to_csv(os.path.join(HERE, "instron_20261014_per_cycle.csv"), index=False)
pd.set_option("display.width", 240, "display.max_columns", 30)
print(pc.round(3).to_string(index=False))

# --------------------------------------------------------------- failure ---
fr = d[d.branch == "failure"].reset_index(drop=True)
ff, fx = fr["load_mN"].values, fr["ext_mm"].values
ipk = ff.argmax()
uts = ff[ipk] / AREA                                       # kPa
# pre-peak flank only (force passes the same band again after the peak)
pre = np.arange(len(ff)) <= ipk
band = pre & (ff >= 0.25 * ff[ipk]) & (ff <= 0.75 * ff[ipk])
kf = np.polyfit(fx[band], ff[band], 1)
E_fail = kf[0] / AREA * L0_MM / 1000                        # MPa
x0f = fx[np.where(ff > 0)[0][0]]                            # 0-load crossing
# "failure" = last point the force is still above 10 % of peak
ifail = np.where(ff > 0.10 * ff[ipk])[0][-1]
pos_from = np.where(ff > 0)[0][0]
tough_peak = np.trapezoid(ff[pos_from:ipk + 1], fx[pos_from:ipk + 1]) / (AREA * L0_MM)
tough_fail = np.trapezoid(ff[pos_from:ifail + 1], fx[pos_from:ifail + 1]) / (AREA * L0_MM)
rate = np.polyfit(fr["t_s"], fx, 1)[0]
fail = dict(
    peak_load_mN=ff[ipk], UTS_kPa=uts,
    ext_at_peak_mm=fx[ipk], strain_at_UTS_pct=fx[ipk] / L0_MM * 100,
    strain_at_UTS_from_zero_load_pct=(fx[ipk] - x0f) / L0_MM * 100,
    ext_at_failure_mm=fx[ifail], strain_at_failure_pct=fx[ifail] / L0_MM * 100,
    linear_modulus_MPa=E_fail, zero_load_ext_mm=x0f,
    toughness_to_UTS_kJ_per_m3=tough_peak * 1e3 / 1e3,      # mN*mm/mm^3 = kJ/m^3
    toughness_to_failure_kJ_per_m3=tough_fail,
    pull_rate_mm_per_s=rate)
pd.Series(fail).round(4).to_csv(os.path.join(HERE, "instron_20261014_failure.csv"),
                                header=["value"])
print("\n=== pull to failure ===")
for k, v in fail.items():
    print(f"  {k:34s} {v:10.4f}")
cyc_rate = np.polyfit(*d[(d.cycle == 6) & (d.branch == "unload")][["t_s", "ext_mm"]].values.T, 1)[0]
print(f"  cycle unload rate {cyc_rate:.4f} mm/s")

# ---------------------------------------------------------------- figure ---
plt.rcParams.update({"figure.dpi": 130, "font.size": 9.5})
fig = plt.figure(figsize=(18, 15))
gs = fig.add_gridspec(3, 3, hspace=0.38, wspace=0.32)
cm = plt.cm.viridis
cyc_list = pc["cycle"].tolist()
col = {c: cm(i / max(len(cyc_list) - 1, 1)) for i, c in enumerate(cyc_list)}

ax = fig.add_subplot(gs[0, :])
thin = d.iloc[::5]
ax.plot(thin["t_s"], thin["load_mN"], lw=0.6, color="k")
ax2 = ax.twinx()
ax2.plot(thin["t_s"], thin["ext_mm"], lw=0.8, color="#d53f8c", alpha=0.7)
ax2.set_ylabel("displacement (mm)", color="#d53f8c")
ax.axvline(s2["t_s"].iloc[0], color="0.5", ls=":")
ax.text(s2["t_s"].iloc[0] + 5, 470, "specimen 2 starts\n(same piece)", fontsize=8, color="0.4",
        va="top")
ax.axvspan(fr["t_s"].iloc[0], fr["t_s"].iloc[-1], color="#fed7d7", alpha=0.5, zorder=0)
ax.text(fr["t_s"].iloc[0] + 5, -40, "pull to failure", fontsize=8.5, color="#c53030")
ax.axhline(0, color="k", lw=0.5, alpha=0.5)
ax.set(xlabel="time (s, stitched)", ylabel="force (mN, raw)",
       title="Force & displacement vs time - 23 cycles to 300 mN, then pull to failure")
sec = ax.secondary_yaxis(-0.07, functions=(lambda f: f / AREA, lambda s: s * AREA))
sec.set_ylabel("stress (kPa)")
ax.grid(alpha=0.3)

ax = fig.add_subplot(gs[1, 0])
for c in cyc_list:
    s = d[d.cycle == c].iloc[::5]
    ax.plot(s["strain_pct"], s["stress_kPa"], lw=0.8, color=col[c])
sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(min(cyc_list), max(cyc_list)))
fig.colorbar(sm, ax=ax, label="cycle")
ax.axhline(0, color="k", lw=0.5, alpha=0.5)
ax.set(xlabel="strain (%, L0 = 4 mm)", ylabel="stress (kPa)",
       title="Cyclic loops, coloured by cycle")
ax.grid(alpha=0.3)

ax = fig.add_subplot(gs[1, 1])
for c in cyc_list:
    s = d[d.cycle == c].iloc[::5]
    ax.plot(s["strain_pct"], s["stress_kPa"], lw=0.5, color="0.75")
ax.plot(fr["strain_pct"].iloc[::5], fr["stress_kPa"].iloc[::5], color="#c53030", lw=1.2,
        label="pull to failure")
ax.scatter(fail["strain_at_UTS_pct"], fail["UTS_kPa"], color="k", zorder=5,
           label=f"UTS {fail['UTS_kPa']:.0f} kPa @ {fail['strain_at_UTS_pct']:.1f} %")
xs = np.array([fx[band].min(), fx[band].max()])
ax.plot(xs / L0_MM * 100, np.polyval(kf, xs) / AREA, color="#2b6cb0", lw=2.2,
        label=f"linear fit 25-75 % of peak: E = {E_fail:.2f} MPa")
ax.axvline(fail["strain_at_failure_pct"], color="0.4", ls="--", lw=0.8,
           label=f"failure (F < 10 % peak) @ {fail['strain_at_failure_pct']:.0f} %")
ax.axhline(0, color="k", lw=0.5, alpha=0.5)
ax.set(xlabel="strain (%, L0 = 4 mm)", ylabel="stress (kPa)",
       title="Stress-strain: failure run over the cyclic loops")
ax.legend(fontsize=7.5)
ax.grid(alpha=0.3)

ax = fig.add_subplot(gs[1, 2])
s = fr[fr.index <= ifail]
ax.plot(s["strain_pct"], s["stress_kPa"], color="#c53030")
ax.fill_between(s["strain_pct"], 0, s["stress_kPa"].clip(lower=0), color="#c53030", alpha=0.15)
ax.set(xlabel="strain (%)", ylabel="stress (kPa)",
       title=f"Toughness: {fail['toughness_to_UTS_kJ_per_m3']:.0f} kJ/m$^3$ to UTS, "
             f"{fail['toughness_to_failure_kJ_per_m3']:.0f} to failure")
ax.grid(alpha=0.3)

full = pc[pc.complete]
ax = fig.add_subplot(gs[2, 0])
ax.plot(full["cycle"], full["tangent_modulus_MPa"], "o-", label="tangent (top half of loading)")
ax.plot(full["cycle"], full["secant_modulus_MPa"], "s-", label="secant (0 mN -> peak)")
ax.axhline(E_fail, color="#c53030", ls="--", label=f"failure-run linear E ({E_fail:.2f})")
ax.set(xlabel="cycle", ylabel="modulus (MPa)",
       title="Modulus per complete cycle (1, 4, 5 partial - left out)")
ax.legend(fontsize=7.5)
ax.grid(alpha=0.3)

ax = fig.add_subplot(gs[2, 1])
ax.plot(full["cycle"], full["loading_energy_uJ"], "o-", label="loading work")
ax.plot(full["cycle"], full["hysteresis_uJ"], "s-", label="hysteresis (dissipated)")
ax.set(xlabel="cycle", ylabel="energy ($\\mu$J)", title="Hysteresis per complete cycle")
ax3 = ax.twinx()
ax3.plot(full["cycle"], full["loss_ratio"] * 100, "^-", color="#c05621", label="loss ratio")
ax3.set_ylabel("loss ratio (%)", color="#c05621")
ax3.set_ylim(0, 100)
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax3.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="center right")
ax.grid(alpha=0.3)

ax = fig.add_subplot(gs[2, 2])
ax.plot(full["cycle"], full["zero_load_strain_pct"], "o-", label="strain where loading crosses 0 mN")
ax.plot(full["cycle"], full["strain_at_peak_pct"], "s-", label="strain at 300 mN peak")
ax.set(xlabel="cycle", ylabel="strain (%)", title="Residual-strain drift (ratcheting)")
ax4 = ax.twinx()
ax4.plot(full["cycle"], full["min_load_mN"], "v-", color="0.5", label="min force at 0 mm")
ax4.set_ylabel("min force at 0 mm (mN)", color="0.4")
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax4.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="center right")
ax.grid(alpha=0.3)

fig.suptitle("10.14.26 decell chicken + PPy construct #1 (electropolymerised, unactuated) - "
             "Instron cyclic + pull to failure\n"
             f"L0 {L0_MM} mm, {W_MM} x {T_MM} mm (area {AREA:.3f} mm$^2$, user geometry - "
             "file holds Bluehill defaults); force RAW (bottoms at about -45 mN: likely zero "
             "offset)", fontweight="bold", fontsize=12)
out = os.path.join(HERE, "instron_20261014_analysis.png")
fig.savefig(out, bbox_inches="tight")
print(f"\nsaved {out}")
