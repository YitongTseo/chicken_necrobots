"""Series-resistor (RC) test on pure PPy film #6, 2026-12-08 (same lever mount, LENGTH mode, between its FORCE and LENGTH marathons).

Protocol (RESISTANCE_CHECKS.psscript): +/-1 V square wave, 200 s holds, 3 cycles (M05f-200sec_waves) -> OCP 300 s -> EIS, with a resistor
between the potentiostat and the working electrode.  Run order (PalmSens stamp + 170 s = scope clock, every log starts 3-5 s after):
    100 ohm  MA[7]  14:17:54   scope ..._100ohm_..._142046.csv
    330 ohm  MA[8]  15:02:03   scope ..._330ohm_..._150456.csv
   1000 ohm  MA[9]  16:43:27   scope ..._1000Ohm_..._164620.csv
   3300 ohm  MA[11] 17:51:47   scope ..._3300ohm_..._175441.csv   (MA[10] 17:50:24 = 38 s false start, not used)
      0 ohm  MA[14] 20:27:03   scope ..._ADoozy!_..._202956.csv  (MA[12]/[13] 20:26 = false starts; this log then carries the LENGTH marathon)
      0 ohm  MA[20] 22:43:22   the LENGTH marathon's own 200 s block (also 3 cycles), same log: a second no-resistor point, 2.3 h later
All blocks are in 12.09.26_PURE_PPY_RCEXPERIMENTS_0OHMS_AND_LENGTH_EXPERIMENT.csv; the EIS after each run in the same file (and in ..._ALL_RESISTANCES_...csv).

THE TRAP: the cell's own series resistance drifted up through the afternoon, so the nominal resistor is NOT the x variable.  The '0 ohm' run, done last,
has a larger total series resistance (~0.8 kohm) than the 100 ohm run (~0.64 kohm).  Two in-run measures of the total series resistance:
    R_step = 2 V / (current jump across the +1 -> -1 V switch: last sample before vs the SECOND sample after; the first one after the switch is a
             transition sample (about half way); 0.2 s sampling -> slight overestimate)
    R_eis  = Z' at 50 kHz of the EIS run right after (includes the resistor; first sweep after a -1 V end, see README on after-sweeps)
Everything is plotted against R_step (R_eis shown as a check).

Per cycle (cycles 1-3; cycle 1 starts from the OCP state and is reported but not averaged):
    swing      strain max - min inside the cycle after the per-cycle chord (as marathon_pipeline / square_waves.py)
    Q_neg      |charge| of the -1 V hold (mC)
    tau_i      i(t) = i_inf + A exp(-t/tau) on the -1 V hold (from the second sample after the switch)
               (+1 V holds are not used: the current sits on the 625 uA range ceiling for the first seconds of every +1 V step, and never plateaus)
    tau_s      strain(t) = s_inf + A exp(-t/tau) on the -1 V hold
Sync: lever trace cross-correlated with the step sign (d strain/dt vs sign), +/-15 s around stamp + 170 s; runs whose best correlation is < 0.5
(3300 ohm: swing ~0.06 %, at the noise) take the median offset of the others.
Outputs: results/rc_series_resistor/{rc_per_cycle.csv, rc_summary.csv, rc_eis.csv, rc_traces.npz, rc_overview.png}
Run: /opt/miniconda3/bin/python code/rc_series_resistor.py"""
import sys, numpy as np, pandas as pd, matplotlib
from pathlib import Path
from scipy.optimize import curve_fit
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from marathon_pipeline import load_pot
from samples import POT, SCOPE, RESULTS, CLOCK3, SAMPLES
import importlib.util
OUT = RESULTS / "rc_series_resistor"; OUT.mkdir(parents=True, exist_ok=True)
EXPORT = POT / "12.09.26_PURE_PPY_RCEXPERIMENTS_0OHMS_AND_LENGTH_EXPERIMENT.csv"
LOG0 = "12.08.26_ADoozy!_RCExperiments_0Ohm_resistor_PurePPY_thenmoves_straightinto_OCP_then_EIS_thentheCV_curves_and_square_wave_experiments_withEIS_at_the_end_for_DISTANCEscope_log_20261208_202956.csv"
RUNS = [  # label, nominal added ohm, MA meas, scope log, EIS stamp right after
    ("100 Ω", 100, 7, "12.08.26_RCexperiments_100ohm_resistor_PURE_PPY_LENGTH_scope_log_20261208_142046.csv", "2026-12-08 14:42:58"),
    ("330 Ω", 330, 8, "12.08.26_RCexperiment_330ohm_resistor_PUREPPY_LENGTH_scope_log_20261208_150456.csv", "2026-12-08 15:27:07"),
    ("1000 Ω", 1000, 9, "12.08.26_RCexperiments_1000Ohm_resistor_PURE_PPY_LENGTH_scope_log_20261208_164620.csv", "2026-12-08 17:08:31"),
    ("3300 Ω", 3300, 11, "12.08.26_RCexperiments_3300ohm_resistor_LENGTH_scope_log_20261208_175441.csv", "2026-12-08 18:16:51"),
    ("0 Ω", 0, 14, LOG0, "2026-12-08 20:52:07"),
    ("0 Ω (marathon)", 0, 20, LOG0, "2026-12-08 23:58:28"),
]
S = SAMPLES["pure_ppy_6"]; L0_um = S["L0_mm"] * 1000; GAIN = 536.9; SIGN = +1          # LENGTH gain and sign as the pipeline (auto -> +1 for this mount)
H = 200.0
spec = importlib.util.spec_from_file_location("eba_src", str(Path(__file__).resolve().parent / "eis_before_after.py"))
src = open(spec.origin).read(); ns = {"__file__": spec.origin}; exec(src[:src.index("# (sample, stage")], ns); EIS = ns["eis_sections"](EXPORT)

blocks = {b["meas"]: b for b in load_pot(EXPORT) if b["kind"] == "MA"}
expf = lambda t, a, A, k: a + A * np.exp(-t / k)


def scope(fname):
    sc = pd.read_csv(SCOPE / fname); T0 = pd.Timestamp(sc.timestamp.iloc[0]) - pd.to_timedelta(sc.elapsed_s.iloc[0], unit="s")
    t = (pd.to_datetime(sc.timestamp, format="ISO8601") - T0).dt.total_seconds().values; v = sc.ch2_MEAN_V.values
    med = pd.Series(v).rolling(21, center=True, min_periods=1).median().values; v = np.where(np.abs(v - med) > 0.02, med, v)   # despike (11 pt at 0.5 s)
    m = len(t) // 2 * 2; return T0, t[:m].reshape(-1, 2).mean(1), v[:m].reshape(-1, 2).mean(1)     # 0.25 -> 0.5 s, as resample_dt


def sync(b, t, y, t0):
    x, i = b["x"], b["i_uA"]; ch = np.where(np.diff(np.sign(i)) != 0)[0]; edges = np.r_[0.0, x[ch + 1]]; sign = np.r_[np.sign(i[:5].mean()), np.sign(i[ch + 1])]
    out = []
    for d in np.arange(-15, 15.01, 0.25):
        m = (t >= t0 + d) & (t <= t0 + d + x[-1]); tt = t[m] - t0 - d
        sq = sign[np.clip(np.searchsorted(edges, tt, side="right") - 1, 0, 5)]; out.append((d, np.corrcoef(np.gradient(y[m], t[m]), sq)[0, 1]))
    return max(out, key=lambda r: r[1])
SY = {}
for lab, Rn, meas, log, eis_stamp in RUNS:
    T0, t, v = scope(log); SY[lab] = sync(blocks[meas], t, SIGN * v, (blocks[meas]["stamp"] + pd.Timedelta(seconds=CLOCK3) - T0).total_seconds())
D_MED = float(np.median([d for d, c in SY.values() if c >= 0.5]))
rows, summ, traces = [], [], {}
for lab, Rn, meas, log, eis_stamp in RUNS:
    b = blocks[meas]; x, i = b["x"], b["i_uA"]
    ch = np.where(np.diff(np.sign(i)) != 0)[0]; edges = np.r_[0.0, x[ch + 1]]; sign = np.r_[np.sign(i[:5].mean()), np.sign(i[ch + 1])]
    assert len(edges) == 6 and np.allclose(np.diff(edges), H, atol=0.5), (lab, edges)
    T0, t, v = scope(log); t0 = (b["stamp"] + pd.Timedelta(seconds=CLOCK3) - T0).total_seconds()
    y = SIGN * GAIN * v / L0_um * 100                                                       # strain %, + = longer
    best = SY[lab] if SY[lab][1] >= 0.5 else (D_MED, np.nan)                               # weak response: median offset of the others
    d = best[0]; m = (t >= t0 + d - 50) & (t <= t0 + d + x[-1] + 50); tb, yb = t[m] - t0 - d, y[m]
    # per-cycle chord through the +1 V step starts (and the block end), then zero at each cycle start
    anchors = [e for e, s_ in zip(edges, sign) if s_ > 0] + [x[-1]]
    near = lambda a: (tb >= a - 1) & (tb <= a + 1) if ((tb >= a - 1) & (tb <= a + 1)).any() else (tb >= a) & (tb <= a + 3)   # log may start just after t = 0
    ya = [np.median(yb[near(a)]) for a in anchors]
    yc = yb - np.interp(tb, anchors, ya)
    # series resistance from the current jump at each +1 -> -1 switch
    Rst = []
    for e, s_ in zip(edges, sign):
        if s_ < 0:
            k = np.searchsorted(x, e); Rst.append(2.0 / ((i[k - 1] - i[k + 1]) * 1e-6))
    eis = EIS[eis_stamp]; R_eis = float(eis.Zre_ohm.iloc[0])
    for c in range(3):
        a, e_neg, z = edges[2 * c], edges[2 * c + 1], edges[2 * c] + 2 * H
        mc = (tb >= a) & (tb <= z); sw = np.ptp(yc[mc])
        mi = (x >= e_neg) & (x < z); tn, inn = x[mi] - e_neg, i[mi]; Q = abs(np.trapezoid(inn, tn)) / 1000
        tn, inn = tn[1:], inn[1:]                                                          # drop the transition sample
        pi, _ = curve_fit(expf, tn, inn, p0=(inn[-1], inn[0] - inn[-1], 30), bounds=([-5e3, -1e4, 0.5], [5e3, 1e4, 1e3]), maxfev=20000)
        ri2 = 1 - np.sum((inn - expf(tn, *pi)) ** 2) / np.sum((inn - inn.mean()) ** 2)
        ms = (tb >= e_neg) & (tb < z); ts, ss = tb[ms] - e_neg, yb[ms]
        ps, _ = curve_fit(expf, ts, ss, p0=(ss[-1], ss[0] - ss[-1], 20), bounds=([-50, -50, 0.5], [50, 50, 1e3]), maxfev=20000)
        rs2 = 1 - np.sum((ss - expf(ts, *ps)) ** 2) / np.sum((ss - ss.mean()) ** 2)
        rows.append(dict(run=lab, R_added_ohm=Rn, meas=meas, cycle=c + 1, swing_pct=sw, Q_neg_mC=Q, i_peak_uA=inn[0], i_end_uA=inn[-1],
                         tau_i_s=pi[2], tau_i_R2=ri2, A_i_uA=pi[1], tau_s_s=ps[2], tau_s_R2=rs2, A_s_pct=ps[1], R_step_ohm=Rst[c]))
    # strain tau on the AVERAGE of the cycle 2-3 -1 V holds (each zeroed at the switch): used where single cycles are too noisy (3300 ohm)
    g = np.linspace(0, H - 1, 400); hold = []
    for e_neg in edges[3::2]:
        ms = (tb >= e_neg) & (tb < e_neg + H); hold.append(np.interp(g, tb[ms] - e_neg, yb[ms] - yb[ms][0]))
    Ya = np.mean(hold, 0); pa, _ = curve_fit(expf, g, Ya, p0=(Ya[-1], -Ya[-1], 30), bounds=([-50, -50, 0.5], [50, 50, 1e3]), maxfev=20000)
    ra2 = 1 - np.sum((Ya - expf(g, *pa)) ** 2) / np.sum((Ya - Ya.mean()) ** 2)
    for row in rows[-3:]: row.update(tau_s_avg23_s=pa[2], tau_s_avg23_R2=ra2)
    traces[lab] = dict(t=tb, y=yc, x=x, i=i, edges=edges, sign=sign, f=eis.f_Hz.values, zr=eis.Zre_ohm.values, zi=eis.Zim_ohm.values)
    summ.append(dict(run=lab, R_added_ohm=Rn, start=str(b["stamp"] + pd.Timedelta(seconds=CLOCK3))[:19], sync_s=d, sync_corr=best[1],
                     R_eis_ohm=R_eis, eis_stamp=eis_stamp))
P = pd.DataFrame(rows); P.round(5).to_csv(OUT / "rc_per_cycle.csv", index=False)
A = P[P.cycle > 1].groupby("run", sort=False).agg(R_step_ohm=("R_step_ohm", "mean"), swing_pct=("swing_pct", "mean"), Q_neg_mC=("Q_neg_mC", "mean"),
                                                   tau_i_s=("tau_i_s", "mean"), tau_s_s=("tau_s_s", "mean"), i_end_uA=("i_end_uA", "mean"))
Sm = pd.DataFrame(summ).merge(A, left_on="run", right_index=True)
Sm["C_eff_mF"] = Sm.tau_i_s / Sm.R_step_ohm * 1e3                                       # tau = R C
Sm["iR_end_V"] = Sm.i_end_uA.abs() * 1e-6 * Sm.R_step_ohm                                # steady leak x series R: potential lost at the end of a -1 V hold
Sm.round(4).to_csv(OUT / "rc_summary.csv", index=False)
pd.concat([pd.DataFrame(dict(run=k, f_Hz=v["f"], Zre_ohm=v["zr"], Zim_ohm=v["zi"])) for k, v in traces.items()]).to_csv(OUT / "rc_eis.csv", index=False)
np.savez(OUT / "rc_traces.npz", **{f"{k}|{q}": v[q] for k, v in traces.items() for q in ("t", "y", "x", "i", "edges", "sign")})
pd.set_option("display.width", 250); print(Sm.round(3).to_string(index=False)); print(P.round(3).to_string(index=False))

fig, ax = plt.subplots(2, 3, figsize=(15, 8))
for lab, v in traces.items():
    ax[0, 0].plot(v["t"], v["y"], label=lab); ax[0, 1].plot(v["x"], v["i"], label=lab); ax[0, 2].plot(v["zr"], -v["zi"], ".-", ms=2, label=lab)
ax[0, 0].set(xlabel="t (s)", ylabel="strain (%, chord)"); ax[0, 1].set(xlabel="t (s)", ylabel="i (uA)"); ax[0, 2].set(xlabel="Z' (ohm)", ylabel="-Z''"); ax[0, 0].legend()
for q, a in zip(("tau_i_s", "swing_pct", "Q_neg_mC"), ax[1]):
    a.plot(P.R_step_ohm, P[q], "o", mfc="none"); a.plot(Sm.R_step_ohm, Sm[q], "s")
    for _, r in Sm.iterrows(): a.annotate(r.run, (r.R_step_ohm, r[q]), fontsize=7)
    a.set(xlabel="R_step (ohm)", ylabel=q)
plt.tight_layout(); plt.savefig(OUT / "rc_overview.png", dpi=110)
