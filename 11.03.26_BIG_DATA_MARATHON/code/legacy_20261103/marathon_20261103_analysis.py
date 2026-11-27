"""
11.03.26 BIG DATA MARATHON - pure PPy film, LENGTH (isotonic) mode on scope CH2,
one scripted PalmSens-4 run (12:04 -> 14:36) + one scope log (12:04:00.5 -> 14:40:00).

Run with /opt/miniconda3/bin/python marathon_20261103_analysis.py

What the potentiostat export actually contains (19 blocks, verified from the
block start stamps, the gaps between them and the displacement period on the scope):

  blk  type              nominal       verified                 scans
  0    CV conditioning   5 mV/s        802 s gap = 800 s        1
  1    CV                2.5 mV/s      1601 s                   1
  2    CV                5 mV/s        802 s                    1
  3    CV                10 mV/s       401 s                    1
  4,5  CV                20 mV/s       401 s = 2 x 200 s        2
  6,7  CV                50 mV/s       161 s = 2 x 80 s         2
  8,9  CV "100 mV/s"     ** 50 mV/s ** 161 s = 2 x 80 s, and the displacement
                                       period on the scope is 80 s, not 40 s.
                                       There is NO 100 mV/s scan in this file.
  10,11 CV               200 mV/s      41 s = 2 x 20 s          2
  12   MultiStep 0.1 Hz    5 s half-steps, 5 cycles (50 s)
  13   MultiStep 0.05 Hz  10 s half-steps, 3 cycles (60 s)
  14   MultiStep 0.025 Hz 20 s half-steps, 3 cycles (120 s)
  15   MultiStep 0.01 Hz  50 s half-steps, **3** cycles (300 s)
  16   MultiStep 0.005 Hz 100 s half-steps, 2 cycles (400 s)
  17   MultiStep 0.0025 Hz 200 s half-steps, **2** cycles (800 s)
  18   MultiStep 1/3000 Hz 1500 s half-steps, 1 cycle (3000 s)  <- not in the protocol
                                                                   description, ends 14:35:57

Every MultiStep block starts at +1 V and ends at -1 V (step potentials are not in the
export; they are inferred from the sign of the current, as in the 10.08 quail-wing file).

Timing / sync: the PalmSens "Date and time measurement" stamps put the first CV 8.5 s
after the scope t0, but cross-correlating d(displacement)/dt with the square-wave sign
in blocks 12-15 puts every block 9.5-10.5 s EARLIER than its stamp. So the two
instruments were in fact started together (CV 0 begins at scope t = -1.2 +/- 1 s) and the
PalmSens stamps are ~10 s late relative to the scope PC clock. POT_DELTA_S below is that
correction. It is a clock offset, not a measurement delay: block-to-block gaps are 1-2 s.

An orphan 67-row, 7-column table (50 kHz -> 10 mHz; |Z| = 174 ohm at 50 kHz, 373 ohm at
10 mHz) is appended to the bottom of the first 7 columns. It is an EIS result with no
header - saved to marathon_20261103_orphan_eis.csv and otherwise ignored.

Displacement: LENGTH_GAIN_MM_PER_V = -0.4130 (1x gain, utils/calibration_parameters.json,
same as every other LENGTH analysis in this repo). Under that convention CH2 rising =
sample getting SHORTER. Sample dimensions were not available on 2026-11-03, so results
are in um, not strain.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter

POT = "11.03.26-strain_potentials.csv"
SCOPE = "11.03.26_pure_ppy_strain_scope_log_20261103_120400.csv"
OUT = "marathon_20261103_"
LENGTH_GAIN_UM_PER_V = -413.0
POT_DELTA_S = -9.75                 # add to stamp-based potentiostat time (see docstring)
CV_RATE = {0: 5, 1: 2.5, 2: 5, 3: 10, 4: 20, 5: 20, 6: 50, 7: 50, 8: 50, 9: 50, 10: 200, 11: 200}
CV_LABEL = {0: "5 mV/s (cond.)", 1: "2.5 mV/s", 2: "5 mV/s", 3: "10 mV/s", 4: "20 mV/s s1",
            5: "20 mV/s s2", 6: "50 mV/s s1", 7: "50 mV/s s2", 8: "50 mV/s (b) s1",
            9: "50 mV/s (b) s2", 10: "200 mV/s s1", 11: "200 mV/s s2"}
MA_LABEL = {12: "0.1 Hz (5 s)", 13: "0.05 Hz (10 s)", 14: "0.025 Hz (20 s)", 15: "0.01 Hz (50 s)",
            16: "0.005 Hz (100 s)", 17: "0.0025 Hz (200 s)", 18: "1/3000 Hz (1500 s)"}
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7b5cd6"]
INK, INK2, GRID = "#1a1a19", "#6b6a63", "#e1e0d9"
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.edgecolor": "#c3c2b7",
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False})


# --------------------------------------------------------------------------- loading
def load_pot():
    lines = open(POT, encoding="utf-16").read().splitlines()
    stamps = lines[4].split(",")
    raw = pd.read_csv(POT, encoding="utf-16", skiprows=6, header=None, low_memory=False)
    blocks = []
    for k in range(raw.shape[1] // 2):
        x = pd.to_numeric(raw.iloc[:, 2 * k], errors="coerce").values
        y = pd.to_numeric(raw.iloc[:, 2 * k + 1], errors="coerce").values
        m = np.isfinite(x) & np.isfinite(y)
        x, y = x[m], y[m]
        if k < 12:                                   # cut the orphan EIS rows (|E| jumps to 5e4)
            jump = np.where(np.abs(np.diff(x)) > 0.05)[0]
            if len(jump):
                x, y = x[:jump[0] + 1], y[:jump[0] + 1]
        blocks.append(dict(k=k, stamp=pd.Timestamp(stamps[2 * k + 1]), x=x, i_uA=y))
    orphan = raw.iloc[-67:, :7].apply(pd.to_numeric, errors="coerce")
    orphan.columns = ["freq_Hz", "col1", "col2", "Zabs_ohm", "Zre_ohm", "negZim_ohm", "col6"]
    return blocks, orphan


def load_scope():
    s = pd.read_csv(SCOPE)
    ts0 = pd.Timestamp(s["timestamp"].iloc[0]) - pd.to_timedelta(s["elapsed_s"].iloc[0], unit="s")
    return s["elapsed_s"].values, s["ch2_MEAN_V"].values, ts0


blocks, orphan = load_pot()
orphan.to_csv(OUT + "orphan_eis.csv", index=False)
t_sc, v_sc, T0 = load_scope()
disp_um = LENGTH_GAIN_UM_PER_V * (v_sc - v_sc[0])     # um relative to the first scope sample

# absolute (scope-referenced) time axis for every block
for b in blocks:
    b["t0"] = (b["stamp"] - T0).total_seconds() + POT_DELTA_S
    k = b["k"]
    if k < 12:
        rate = CV_RATE[k] / 1000.0
        dur = 4.0 / rate
        scan = 1 if k in (5, 7, 9, 11) else 0
        tt = np.r_[0.0, np.cumsum(np.abs(np.diff(b["x"])))] / rate
        b["t"] = b["t0"] + scan * dur + tt
        b["E"] = b["x"]
        b["rate"] = CV_RATE[k]
        b["T_s"] = dur
    else:
        b["t"] = b["t0"] + b["x"]
        ch = np.where(np.diff(np.sign(b["i_uA"])) != 0)[0]
        b["edges"] = np.r_[0.0, b["x"][ch + 1]]                       # relative step times
        b["sign"] = np.r_[1.0, np.sign(b["i_uA"][ch + 1])]
        idx = np.searchsorted(b["edges"], b["x"], side="right") - 1
        b["E"] = b["sign"][idx]
        b["half_s"] = float(np.median(np.diff(b["edges"]))) if len(b["edges"]) > 1 else b["x"][-1]
        b["T_s"] = 2 * b["half_s"]


def scope_window(t1, t2):
    m = (t_sc >= t1) & (t_sc <= t2)
    return t_sc[m], disp_um[m]


def smooth(y, w=9):
    w = min(w, len(y) - (1 - len(y) % 2))
    return savgol_filter(y, w, 2) if w >= 5 else y


# --------------------------------------------------------------------------- sync check
def sync_scan(b, deltas=np.arange(-30, 30.01, 0.25)):
    base = b["t0"] - POT_DELTA_S
    m = (t_sc > base - 35) & (t_sc < base + b["x"][-1] + 35)
    t, dv = t_sc[m], np.gradient(smooth(v_sc[m], 7), t_sc[m])
    out = []
    for dl in deltas:
        te = base + dl + b["edges"]
        idx = np.searchsorted(te, t, side="right") - 1
        ok = (idx >= 0) & (t < base + dl + b["x"][-1])
        sq = b["sign"][np.clip(idx, 0, len(b["sign"]) - 1)]
        out.append(np.corrcoef(dv[ok], sq[ok])[0, 1])
    return deltas, np.array(out)


sync_rows = []
for b in blocks[12:17]:
    dl, c = sync_scan(b)
    sync_rows.append(dict(block=b["k"], label=MA_LABEL[b["k"]], best_delta_s=dl[np.argmax(c)],
                          corr_best=c.max(), corr_at_stamp=c[np.argmin(np.abs(dl))]))
sync = pd.DataFrame(sync_rows)
sync.to_csv(OUT + "sync_check.csv", index=False)

# --------------------------------------------------------------------------- CV analysis
EG = np.linspace(-0.95, 0.95, 381)
cv_rows, cv_curves = [], {}
for b in blocks[:12]:
    k, E, i, t = b["k"], b["E"], b["i_uA"], b["t"]
    j = int(np.argmin(E))                                      # -1 V vertex
    ic = np.interp(EG, E[:j + 1][::-1], i[:j + 1][::-1])        # +1 -> -1 leg
    ia = np.interp(EG, E[j:], i[j:])                            # -1 -> +1 leg
    half, sym = (ia - ic) / 2, (ia + ic) / 2
    slope, icpt = np.polyfit(EG, sym, 1)
    rate = b["rate"] / 1000
    q_loop = np.trapezoid(half, EG) / rate / 1000               # mC
    q_cath = np.trapezoid(np.clip(i[:j + 1], None, 0), E[:j + 1]) / rate / 1000
    q_anod = np.trapezoid(np.clip(i[j:], 0, None), E[j:]) / rate / 1000
    # displacement over this scan: linear drift removed
    ts_, ds_ = scope_window(t[0], t[-1])
    Es = np.interp(ts_, t, E)
    p = np.polyfit(ts_, ds_, 1)
    dsm = smooth(ds_ - np.polyval(p, ts_), 15)
    swing = dsm.max() - dsm.min()
    t_vertex = t[j]
    # where in the cycle the (drift-removed) displacement is largest / smallest
    jmax, jmin = int(np.argmax(dsm)), int(np.argmin(dsm))
    leg = lambda jj: "cathodic (+1 -> -1)" if ts_[jj] <= t_vertex else "anodic (-1 -> +1)"
    cv_curves[k] = dict(EG=EG, half=half, sym=sym, E=E, i=i, t=t, ts=ts_, disp=dsm, Es=Es, jmax=jmax, jmin=jmin)
    cv_rows.append(dict(block=k, label=CV_LABEL[k], rate_mV_s=b["rate"], start_scope_s=t[0],
                        i_max_uA=i.max(), i_min_uA=i.min(), R_sym_ohm=1e6 / slope,
                        sym_offset_uA=icpt, half_width_uA_mean=half.mean(),
                        half_width_uA_at_0V=half[np.argmin(np.abs(EG))],
                        Q_loop_mC=q_loop, Q_cathodic_mC=abs(q_cath), Q_anodic_mC=abs(q_anod),
                        disp_swing_um=swing, disp_swing_per_Qcath_um_per_mC=swing / abs(q_cath),
                        drift_um_per_s=p[0],
                        E_at_disp_max_V=Es[jmax], leg_at_disp_max=leg(jmax),
                        E_at_disp_min_V=Es[jmin], leg_at_disp_min=leg(jmin),
                        t_disp_max_minus_vertex_s=ts_[jmax] - t_vertex))
cv = pd.DataFrame(cv_rows)
cv.to_csv(OUT + "cv_scan_rate.csv", index=False)
last = cv[cv.block.isin([1, 2, 3, 5, 7, 9, 11])]             # last scan of each distinct rate
b_half = np.polyfit(np.log(last.rate_mV_s), np.log(last.half_width_uA_mean), 1)[0]
b_disp = np.polyfit(np.log(last.rate_mV_s), np.log(last.disp_swing_um), 1)[0]
b_qc = np.polyfit(np.log(last.rate_mV_s), np.log(last.Q_cathodic_mC), 1)[0]


# --------------------------------------------------------------------------- square-wave analysis
def slab(t, k):
    """Fickian uptake fraction for a slab, k = D / L^2 (L = full thickness, both faces exposed)."""
    n = np.arange(0, 40)[:, None]
    return 1 - np.sum(8 / ((2 * n + 1) ** 2 * np.pi ** 2) * np.exp(-(2 * n + 1) ** 2 * np.pi ** 2 * k * t), axis=0)


def disp_model(t, d0, s, A, k):
    return d0 + s * t + A * slab(t, k)


step_rows, step_fits = [], {}
for b in blocks[12:]:
    k, x, i, t = b["k"], b["x"], b["i_uA"], b["t"]
    edges = np.r_[b["edges"], x[-1]]
    for n in range(len(edges) - 1):
        a, z = edges[n], edges[n + 1]
        m = (x >= a) & (x < z)
        xs, ys = x[m] - a, i[m]
        hold = z - a
        sgn = float(b["sign"][n])
        tail = ys[xs > 0.9 * hold]
        i_plateau = tail.mean()
        q = np.trapezoid(ys, xs) / 1000                                    # mC
        q_excess = np.trapezoid(ys - i_plateau, xs) / 1000                 # above the plateau
        sel = (xs > 0.5) & (xs < 0.5 * hold) & (np.abs(ys - i_plateau) > 1)
        n_exp = -np.polyfit(np.log(xs[sel]), np.log(np.abs(ys[sel] - i_plateau)), 1)[0] if sel.sum() > 10 else np.nan
        ts_, ds_ = scope_window(t[0] + a, t[0] + z)
        tt = ts_ - ts_[0]
        d_change = ds_[-3:].mean() - ds_[:3].mean()
        hold_slope = np.polyfit(tt, ds_, 1)[0]
        # fast expansion after a step to -1 V: peak within the first 60 s minus the value at the step
        amp_fast = np.nan
        if sgn < 0:
            w = tt <= min(60, hold)
            amp_fast = ds_[w].max() - ds_[:2].mean()
        # late-hold slope (second half of the hold) = drift + any slow actuation still going
        late = tt > hold / 2
        late_slope = np.polyfit(tt[late], ds_[late], 1)[0] if late.sum() > 5 else np.nan
        fit = None
        if sgn < 0 and 50 <= hold <= 200 and len(ts_) > 40:   # 1500 s hold: drift is not linear
            try:
                p0 = [ds_[0], late_slope, amp_fast, 5e-3]
                popt, _ = curve_fit(disp_model, tt, ds_, p0=p0, maxfev=20000,
                                    bounds=([-np.inf, -np.inf, 0, 1e-5], [np.inf, np.inf, np.inf, 1]))
                res = ds_ - disp_model(tt, *popt)
                fit = dict(t=tt, d=ds_, p=popt, r2=1 - res.var() / ds_.var())
                step_fits[(k, n)] = fit
            except RuntimeError:
                pass
        prev_hold = edges[n] - edges[n - 1] if n > 0 else np.nan
        step_rows.append(dict(block=k, label=MA_LABEL[k], step=n, E_V=sgn, hold_s=hold,
                              preceding_hold_s=prev_hold, start_scope_s=t[0] + a,
                              i_peak_uA=ys[np.argmax(np.abs(ys))], i_plateau_uA=i_plateau,
                              Q_step_mC=q, Q_excess_mC=q_excess, excess_fraction=q_excess / q,
                              decay_exponent=n_exp, disp_change_um=d_change,
                              hold_slope_um_per_s=hold_slope, late_slope_um_per_s=late_slope,
                              fast_expansion_um=amp_fast,
                              fit_amp_um=fit["p"][2] if fit else np.nan,
                              fit_D_over_L2_per_s=fit["p"][3] if fit else np.nan,
                              fit_tau_s=1 / (np.pi ** 2 * fit["p"][3]) if fit else np.nan,
                              fit_drift_um_per_s=fit["p"][1] if fit else np.nan,
                              fit_r2=fit["r2"] if fit else np.nan))
steps = pd.DataFrame(step_rows)
steps.to_csv(OUT + "square_wave_steps.csv", index=False)

drift_rows = []
for b in blocks:
    ts_, ds_ = scope_window(b["t"][0], b["t"][-1])
    p = np.polyfit(ts_, ds_, 1)
    drift_rows.append(dict(block=b["k"], label=CV_LABEL.get(b["k"], MA_LABEL.get(b["k"])),
                           start_s=b["t"][0], end_s=b["t"][-1], ch2_start_V=np.interp(b["t"][0], t_sc, v_sc),
                           ch2_end_V=np.interp(b["t"][-1], t_sc, v_sc), drift_um_per_s=p[0],
                           drift_um_total=p[0] * (b["t"][-1] - b["t"][0])))
drift = pd.DataFrame(drift_rows)
drift.to_csv(OUT + "drift_per_block.csv", index=False)
# post-protocol tail of the scope log (after the last step ends)
t_end = blocks[18]["t"][-1]
m_tail = t_sc > t_end
tail_slope = np.polyfit(t_sc[m_tail], disp_um[m_tail], 1)[0]


# --------------------------------------------------------------------------- figures
def label_blocks(ax, size=6):
    for b in blocks:
        if b["k"] in (5, 7, 9, 11):
            continue
        ax.axvline(b["t0"], color="#c3c2b7", lw=0.6)
        lab = CV_LABEL.get(b["k"], MA_LABEL.get(b["k"]))
        ax.text(b["t0"] + 5, ax.get_ylim()[1], lab.replace(" s1", ""), fontsize=size, rotation=90,
                va="top", ha="left", color=INK2)


# ---- Figure 1: timeline
fig, ax = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
for b in blocks:
    ax[0].plot(b["t"], b["E"], color=SERIES[0], lw=0.6)
ax[0].set_ylabel("applied E (V)")
ax[0].set_title(f"11.03.26 marathon, whole run (scope t0 = {T0.strftime('%H:%M:%S.%f')[:-4]}; "
                f"potentiostat stamps shifted {POT_DELTA_S:+.2f} s so that CV 0 starts at t = {blocks[0]['t0']:.1f} s)")
ax[1].plot(t_sc, disp_um, color=INK, lw=0.6)
ax[1].set_ylabel("displacement (um)\n-413 um/V x (CH2 - CH2[0])")
ax[1].set_ylim(disp_um.min() - 20, disp_um.max() + 20)
ax[1].text(0.01, 0.05, f"CH2 {v_sc[0]:.3f} -> {v_sc[-1]:.3f} V over {t_sc[-1]/3600:.2f} h = {disp_um[-1]:.0f} um net "
           f"(positive = longer under the repo's LENGTH convention); actuation swings are 2-67 um",
           transform=ax[1].transAxes, va="bottom", fontsize=8, color=INK2)
for b in blocks:
    ax[2].plot(b["t"], b["i_uA"], color=SERIES[1], lw=0.5)
ax[2].set_yscale("symlog", linthresh=100)
ax[2].set_ylabel("current (uA, symlog)")
ax[2].set_xlabel("scope time (s)")
for a in ax:
    label_blocks(a)
fig.tight_layout()
fig.savefig(OUT + "timeline.png")
plt.close(fig)

# ---- Figure 2: CV scan-rate series
show = [1, 2, 3, 5, 7, 9, 11]
fig = plt.figure(figsize=(16, 12))
gs = fig.add_gridspec(3, 4)
axI = fig.add_subplot(gs[0, :2]); axH = fig.add_subplot(gs[0, 2]); axS = fig.add_subplot(gs[0, 3])
for n, k in enumerate(show):
    c = cv_curves[k]
    axI.plot(c["E"], c["i"], color=SERIES[n], lw=1, label=CV_LABEL[k].replace(" s2", ""))
    axH.plot(c["EG"], c["half"], color=SERIES[n], lw=1)
    axS.plot(c["EG"], c["sym"], color=SERIES[n], lw=1)
c0 = cv_curves[0]
axI.plot(c0["E"], c0["i"], color=INK2, lw=0.8, ls="--", label="5 mV/s conditioning (first scan)")
axI.set_title("i vs E, last scan of each rate (-1 V at left)")
axI.set_xlabel("E (V)"); axI.set_ylabel("i (uA)"); axI.legend(fontsize=7, ncol=2)
axH.set_title(f"loop half-width (i_a - i_c)/2\nb = {b_half:.2f} (1 capacitive, 0.5 diffusion, 0 constant)", fontsize=9)
axH.set_xlabel("E (V)"); axH.set_ylabel("uA")
axS.set_title("symmetric part (i_a + i_c)/2\n= steady leak, same on both legs", fontsize=9)
axS.set_xlabel("E (V)"); axS.set_ylabel("uA")
for a in (axI, axH, axS):
    a.axhline(0, color="#c3c2b7", lw=0.6)
for n, k in enumerate(show):
    c = cv_curves[k]
    a = fig.add_subplot(gs[1, n]) if n < 4 else fig.add_subplot(gs[2, n - 4])
    a.plot(c["Es"], c["disp"], color=SERIES[n], lw=0.9)
    a.invert_xaxis()
    r = cv[cv.block == k].iloc[0]
    a.plot([r.E_at_disp_min_V], [c["disp"].min()], "v", color=INK, ms=6)
    a.plot([r.E_at_disp_max_V], [c["disp"].max()], "^", color=INK, ms=6)
    a.set_title(f"{CV_LABEL[k]}: swing {r.disp_swing_um:.1f} um; shortest at {r.E_at_disp_min_V:+.2f} V ({r.leg_at_disp_min.split(' ')[0]}), "
                f"longest at {r.E_at_disp_max_V:+.2f} V ({r.leg_at_disp_max.split(' ')[0]})\nlongest point is {r.t_disp_max_minus_vertex_s:+.0f} s from the -1 V vertex", fontsize=7.5)
    a.set_xlabel("E (V)  (+1 V at left; triangles = extremes)"); a.set_ylabel("displacement, drift removed (um)")
a = fig.add_subplot(gs[2, 3])
a.loglog(last.rate_mV_s, last.disp_swing_um, "o-", color=INK, ms=5, label=f"disp swing (um), slope {b_disp:.2f}")
a.loglog(last.rate_mV_s, -last.Q_cathodic_mC, "D-", color=SERIES[0], ms=5, label=f"cathodic charge (mC), slope {b_qc:.2f}")
a.loglog(last.rate_mV_s, last.half_width_uA_mean, "s-", color=SERIES[1], ms=5, label=f"loop half-width (uA), b = {b_half:.2f}")
a.loglog(last.rate_mV_s, last.disp_swing_per_Qcath_um_per_mC, "^-", color=SERIES[2], ms=5, label="swing / cathodic charge (um/mC)")
a.set_xlabel("scan rate (mV/s)"); a.legend(fontsize=7); a.set_title("vs scan rate (last scan of each rate)")
fig.suptitle("CV scan-rate series: current and LENGTH displacement", y=1.0)
fig.tight_layout()
fig.savefig(OUT + "cv_scan_rate.png")
plt.close(fig)

# ---- Figure 3: square waves, time traces
fig, ax = plt.subplots(7, 2, figsize=(16, 20))
for r, b in enumerate(blocks[12:]):
    k = b["k"]
    ax[r, 0].plot(b["x"], b["i_uA"], color=SERIES[1], lw=0.6)
    ax[r, 0].set_yscale("symlog", linthresh=100)
    ax[r, 0].set_ylabel("i (uA, symlog)")
    ax[r, 0].set_title(f"{MA_LABEL[k]}: current  (starts {b['stamp'].strftime('%H:%M:%S')} stamp, scope t = {b['t0']:.0f} s)", fontsize=8)
    ts_, ds_ = scope_window(b["t"][0], b["t"][-1])
    ax[r, 1].plot(ts_ - b["t0"], ds_, color=INK, lw=0.7)
    for e, sgn in zip(b["edges"], b["sign"]):
        ax[r, 1].axvline(e, color=SERIES[0] if sgn > 0 else SERIES[1], lw=0.7, ls="--")
    for (kk, n), f in step_fits.items():
        if kk == k:
            a0 = b["edges"][n]
            ax[r, 1].plot(a0 + f["t"], disp_model(f["t"], *f["p"]), color=SERIES[2], lw=1.2)
    ax[r, 1].set_ylabel("displacement (um)")
    ax[r, 1].set_title(f"{MA_LABEL[k]}: displacement (blue dash = step to +1 V, orange = to -1 V, "
                       f"green = drift + slab-diffusion fit of the -1 V steps)", fontsize=8)
    ax[r, 1].set_xlim(ax[r, 0].get_xlim())
ax[-1, 0].set_xlabel("time in block (s)"); ax[-1, 1].set_xlabel("time in block (s)")
fig.tight_layout()
fig.savefig(OUT + "square_wave_traces.png")
plt.close(fig)

# ---- Figure 4: square-wave summaries + diffusion
fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
st = steps[steps.step > 0]
for sgn, col, lab in [(1, SERIES[0], "+1 V"), (-1, SERIES[1], "-1 V")]:
    s_ = st[st.E_V == sgn]
    ax[0, 0].loglog(s_.hold_s, s_.Q_step_mC.abs(), "o", color=col, ms=5, label=f"total |Q| at {lab}")
    ax[0, 0].loglog(s_.hold_s, s_.Q_excess_mC.abs(), "s", mfc="none", color=col, ms=5, label=f"|Q| above plateau at {lab}")
    ax[0, 1].semilogx(s_.hold_s, s_.i_plateau_uA.abs(), "o", color=col, ms=5, label=f"|i| plateau at {lab}")
hh = np.array([5, 1500.])
ax[0, 0].loglog(hh, hh * 0.9, ":", color=INK2, lw=1, label="0.9 mA x hold (pure leak)")
ax[0, 0].set_xlabel("hold time (s)"); ax[0, 0].set_ylabel("charge per step (mC)"); ax[0, 0].legend(fontsize=7)
ax[0, 0].set_title("charge per step: ~90 % of it is the plateau (leak) current")
ax[0, 1].set_xlabel("hold time (s)"); ax[0, 1].set_ylabel("uA"); ax[0, 1].legend(fontsize=7)
ax[0, 1].set_title("plateau current (last 10 % of each hold) keeps falling for 1500 s")
neg = steps[(steps.E_V < 0)]
ax[0, 2].semilogx(neg.preceding_hold_s, neg.fast_expansion_um, "o", color=SERIES[1], ms=6, label="peak within 60 s of the -1 V step")
ok = neg.fit_amp_um.notna()
ax[0, 2].semilogx(neg.preceding_hold_s[ok], neg.fit_amp_um[ok], "s", mfc="none", color=SERIES[2], ms=7, label="slab-fit amplitude")
ax[0, 2].set_xlabel("length of the preceding +1 V hold (s)"); ax[0, 2].set_ylabel("expansion on stepping to -1 V (um)")
ax[0, 2].legend(fontsize=7); ax[0, 2].set_title("expansion at -1 V grows with how long the film sat at +1 V")
for n, (k, stp) in enumerate([(15, 1), (16, 1), (17, 1), (18, 1), (16, 2), (17, 2), (18, 0)]):
    b = blocks[k]
    edges = np.r_[b["edges"], b["x"][-1]]
    a_, z_ = edges[stp], edges[stp + 1]
    m = (b["x"] >= a_) & (b["x"] < z_)
    xs, ys = b["x"][m] - a_, np.abs(b["i_uA"][m])
    ax[1, 0].loglog(xs[xs > 0.05], ys[xs > 0.05], color=SERIES[n], lw=0.9,
                    label=f"{MA_LABEL[k].split(' ')[0]} step {stp} ({'+' if b['sign'][stp] > 0 else '-'}1 V)")
tt_ = np.logspace(-1, 3, 50)
ax[1, 0].loglog(tt_, 1500 * tt_ ** -0.5, ":", color=INK2, label="t^-1/2 (Cottrell)")
ax[1, 0].set_xlabel("time after step (s)"); ax[1, 0].set_ylabel("|i| (uA)"); ax[1, 0].legend(fontsize=7)
ax[1, 0].set_title("current after a step: nothing like Cottrell, a slowly sagging plateau")
for n, ((k, stp), f) in enumerate(sorted(step_fits.items())):
    d0, s, A, kk = f["p"]
    yn = (f["d"] - d0 - s * f["t"]) / A
    ax[1, 1].plot(f["t"] * kk, yn, color=SERIES[n % 7], lw=0.8, alpha=0.85,
                  label=f"{MA_LABEL[k].split(' ')[0]} step {stp}: D/L2 = {kk*1e3:.1f}e-3 /s (tau {1/(np.pi**2*kk):.0f} s), amp {A:.0f} um, R2 {f['r2']:.2f}")
tn = np.linspace(0, 3, 200)
ax[1, 1].plot(tn, slab(tn, 1.0), color=INK, lw=1.5, label="slab Fickian uptake")
ax[1, 1].set_xlabel("t x D/L^2 (dimensionless)"); ax[1, 1].set_ylabel("(disp - drift) / amplitude")
ax[1, 1].set_xlim(0, 2.5); ax[1, 1].set_ylim(-0.2, 1.3); ax[1, 1].legend(fontsize=6)
ax[1, 1].set_title("-1 V step responses, drift removed, vs slab diffusion")
ax[1, 2].plot(drift.start_s, drift.drift_um_per_s, "o-", color=INK, ms=5, label="linear drift per block")
ax[1, 2].plot([t_end, t_sc[-1]], [tail_slope, tail_slope], "s-", color=SERIES[1], ms=5, label="after the protocol ended")
ax[1, 2].axhline(0, color="#c3c2b7", lw=0.8)
ax[1, 2].set_xlabel("scope time (s)"); ax[1, 2].set_ylabel("drift (um/s, + = longer)")
ax[1, 2].set_title("background drift per block: reverses sign ~5000 s and accelerates")
ax[1, 2].legend(fontsize=7)
label_blocks(ax[1, 2])
fig.tight_layout()
fig.savefig(OUT + "square_wave_summary.png")
plt.close(fig)

# --------------------------------------------------------------------------- report
pd.set_option("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.3f}".format)
print("SYNC (delta to add to PalmSens stamp time, s):\n", sync.to_string(index=False))
print("\nCV:\n", cv[["label", "rate_mV_s", "i_max_uA", "i_min_uA", "R_sym_ohm", "half_width_uA_mean", "Q_loop_mC",
                       "Q_cathodic_mC", "disp_swing_um", "disp_swing_per_Qcath_um_per_mC", "drift_um_per_s",
                       "E_at_disp_max_V", "leg_at_disp_max", "E_at_disp_min_V", "leg_at_disp_min", "t_disp_max_minus_vertex_s"]].to_string(index=False))
print(f"\nb (half-width vs rate) = {b_half:.2f}; cathodic charge vs rate slope = {b_qc:.2f}; disp swing vs rate slope = {b_disp:.2f}")
print("\nSQUARE-WAVE STEPS:\n", steps[["label", "step", "E_V", "hold_s", "preceding_hold_s", "i_peak_uA", "i_plateau_uA", "Q_step_mC",
                                        "excess_fraction", "decay_exponent", "hold_slope_um_per_s", "late_slope_um_per_s",
                                        "fast_expansion_um", "fit_amp_um", "fit_D_over_L2_per_s", "fit_tau_s", "fit_drift_um_per_s", "fit_r2"]].to_string(index=False))
print("\nDRIFT PER BLOCK:\n", drift.to_string(index=False))
print(f"post-protocol tail ({t_end:.0f}-{t_sc[-1]:.0f} s): {tail_slope:+.3f} um/s")
print("\nORPHAN EIS TABLE: Rs (50 kHz) = %.0f ohm, |Z| at 10 mHz = %.0f ohm, -Z'' at 10 mHz = %.0f ohm" %
      (orphan.Zabs_ohm.iloc[0], orphan.Zabs_ohm.iloc[-1], orphan.negZim_ohm.iloc[-1]))
