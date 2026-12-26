"""
Instron tensile tests, unactuated vs actuated piece, for the four marathon samples.

Bluehill method (same for all): 20 cycles to a 300 mN force limit / back to 0 mm at 1.5 mm/min, then a ramp to
failure at 1.5 mm/min.  Raw data come from the .id_tcyclic binaries (32-byte records, decoder reverse-engineered in
10.15.26_march_4_final_experiments/instron_20261014_analysis.py); the Bluehill CSV "results tables" were exported empty.
Geometry: Yitong's measured grip-to-grip length L0, width W, thickness T (2026-11-09; the ALONG actuated file name
says 0.0965 mm, the measured 0.0845 mm is used).  Stress = load / (W T) in kPa, strain = crosshead ext / L0.
Load is reported RAW: the cyclic minima go negative (-10 .. -180 mN at 0 mm), i.e. the piece is slack/buckled at
0 mm and/or the load cell zero is off; moduli and energies use differences and are unaffected.
Metrics:
  cyclic: per cycle - peak strain at 300 mN, loading stiffness -> E_cyc (secant 100..300 mN), hysteresis loss ratio
          (1 - unload energy / load energy), strain at 20 mN on loading (ratcheting)
  pull:   UTS (max stress) and strain at UTS, only if the load then drops by > 50 % (= real failure); otherwise the
          test ended at a load/extension limit and the max is a lower bound; E_pull = steepest 15 %-of-UTS secant
          in the rising part; toughness to UTS (area under stress-strain, kJ/m3)
Outputs: results/instron/instron_table.csv, instron_cycles.csv, instron_pull_curves.png, instron_cycles.png, instron_summary.png
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, ORDER, ORDER2, ORDER4, RESULTS, ROOT, EXCLUDE_INSTRON

RAW = ROOT / "instron_readings"; OUT = RESULTS / "instron"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.color": "#e1e0d9", "axes.spines.top": False, "axes.spines.right": False})
TESTS = {  # (sample, state): file stem, L0, W, T  (mm)
    ("pure_ppy", "unactuated"): ("20211103_213738_unactuated_pure_ppy", 2.8, 4.0, 0.0215),
    ("pure_ppy", "actuated"): ("20211103_220128-ACTUATED-PPY", 3.0, 4.0, 0.021),
    ("along", "unactuated"): ("20211107_211912-ALONG-unactuated-5mmwide-3mmlong-0.0995mmthick", 3.0, 5.0, 0.0995),
    ("along", "actuated"): ("20211107_213136_ALONG_actuated-4mmwide-4mmlong-0.0965mmthick", 4.0, 4.0, 0.0845),
    ("against", "unactuated"): ("20211105_20205-AGAINST-unactuated", 4.0, 4.0, 0.11),
    ("against", "actuated"): ("20211105_21507-actuated-AGAINST-3mmwide-4mmlong-0.12mmthick", 3.0, 4.0, 0.11),
    ("decell", "unactuated"): ("11.05.26-unactuated-raw-decell-5mmwide-3mmlong-0.038mmthick", 3.0, 5.0, 0.038),
    ("decell", "actuated"): ("20211106_220335_ACTUATED_RAWDECELL_4MMWIDE-3MMLONG-0.024MMTHICK", 3.0, 4.0, 0.024),
    # ---- round 2 (binaries arrived 2026-11-16; Instron PC clock still says 2021). unactuated_b = a second unactuated piece.
    ("pure_ppy_2", "unactuated"): ("20211110_213658-pure_ppy_unactuated_3.2mmwide-3mmlong-0.027mmthick", 3.0, 3.2, 0.027),
    ("pure_ppy_2", "unactuated_b"): ("20211110_212246_pureppy_notactuated-2.5mmwide-3mmlong-0.029mmthick", 3.0, 2.5, 0.029),
    ("pure_ppy_2", "actuated"): ("20211110_220754-ACTUATED-pureppy_3mmwide-3mmlength-0.0235mmthick", 3.0, 3.0, 0.0235),
    ("along_2", "actuated"): ("20211111_203859-ALONG-actuated-5cmwide-3cmtall-0.13mmthick", 3.0, 5.0, 0.13),   # "5cm x 3cm" read as 5 x 3 mm; no unactuated test (5 empty attempts 20:13-20:37)
    ("against_2", "unactuated"): ("20211112_204326_UNACTUATED_AGAINST_5.8mmwide_3mmlong_0.163mmthick", 3.0, 5.8, 0.163),
    ("against_2", "actuated"): ("20211112_211351_AGAINST_ACTUATED_6mmwide_3mmlong_0.158mmthici", 3.0, 6.0, 0.158),
    # ---- binaries of 2026-11-17: dimensions from the file names (grip length 3 mm)
    ("along_3", "unactuated"): ("20211114_203544_ALONG_unactuated_4.6mmwide_3mmthick_0.1415mmthick", 3.0, 4.6, 0.1415),
    ("along_3", "actuated"): ("20211115_170044_FAILED_ALONG_actuated_4mmthick_3mmlong_0.097mmthick", 3.0, 4.0, 0.097),     # named FAILED: single ramp, broke before any cycle
    ("along_4", "unactuated"): ("20211116_214759_ALONG_4mmwide-3mmlong-0.0945mmthick", 3.0, 4.0, 0.0945),                   # state NOT in the file name: assumed unactuated (its partner of 11.17 says actuated)
    ("along_4", "actuated"): ("20211117_190116_ALONG_actuated_4mmwide_3mmlong_0.095mmthick", 3.0, 4.0, 0.095),
    ("against_3", "actuated"): ("20211117_213654_AGAINST_actuated_7mmwide_3mmlong_0.14mmthick", 3.0, 7.0, 0.14),            # single ramp, broke before any cycle; no unactuated test
    # ---- 11.24 / 11.25 films (added 2026-12-01), dimensions from the file names
    ("pure_ppy_3", "unactuated"): ("20211124_231717_unactuated_PUREPPY_5.3mmwide_3mmlong_0.0535mmthick", 3.0, 5.3, 0.0535),
    ("pure_ppy_3", "actuated"): ("20211124_230628_actuated_PURE_PPY_5.3mmwide_3mmlong_0.0575mmthik", 3.0, 5.3, 0.0575),
    ("pure_ppy_4", "unactuated"): ("20211125_20350_unactuated_PPY_pure_5mmwide_3mmlong_0.035mmthick", 3.0, 5.0, 0.035),
    ("pure_ppy_4", "actuated"): ("20211125_204831_actuated_ppy_5mmwide_3mmlong_0.031mmthick", 3.0, 5.0, 0.031),
    # ---- round 4 (copied 2026-12-10), dimensions from the file names. No unactuated strip of either piece was pulled.
    ("pure_ppy_5", "actuated"): ("20211203_193958_actuated_PUREPPY_4.4mmwide_3mmlong_0.0485mmthick", 3.0, 4.4, 0.0485),
    ("against_4", "actuated"): ("20211204_211024_actuated_AGaINST_3.8mmwide_3mmlng_0.065mmthick", 3.0, 3.8, 0.065),          # single ramp, broke before any cycle; thickness = the piece's 0.065 mm
    # ---- 12.16 (copied 2026-12-16 from USB LAST_INSTRON/): two unactuated AGAINST strips, dims from the file names. Source piece not in the
    #      file names -> own labels (12.16a / 12.16b), unpaired. Both broke on the first loading ramp (no cycles).
    ("against_1216a", "unactuated"): ("20211216_175320_AGAINST_UNACTUATED_4mmwide-3mmlong-0.25mmthick", 3.0, 4.0, 0.25),
    ("against_1216b", "unactuated"): ("20211216_175826_AGAINST_unactuated_3.2mmwide_3mmlong_0.14mmthick", 3.0, 3.2, 0.14),
    # NOT registered (2026-12-10, pending Yitong): 20211204_210643_actuated_AGAINST_3.4mmwide_3mmlong_0.184mmthickness (2nd 12.04 AGAINST strip, 0.184 mm vs the piece's 0.065 mm);
    #   20211201_174824_unactuated_ALONG_2.5mmwide_3mmlong_notagreatsample (no thickness, "not a great sample", 6 cycles); 20211204_210103 / _210403 (unnamed, 3-4 cycles, ~0.05 mm extension).
}
for s_, t_ in (("against_1216a", "0.25 mm"), ("against_1216b", "0.14 mm")):      # unpaired 12.16 strips: labels for this script only (not lever samples)
    SAMPLES.setdefault(s_, dict(label=f"AGAINST 12.16 unactuated strip ({t_})", short=f"AGAINST 12.16{s_[-1]}", base="against"))
STATES = (("unactuated", "-", "o", ""), ("unactuated_b", ":", "^", ".."), ("actuated", "--", "s", "//"))
PANELS = [s_ for s_ in ORDER + ORDER2 + ORDER4 if any(k[0] == s_ for k in TESTS) and s_ not in EXCLUDE_INSTRON]


def decode(path):
    b = open(path, "rb").read(); blocks = []; pos = 0
    while True:
        h = b.find(b"~Www", pos)
        if h < 0: break
        spec = int.from_bytes(b[h + 4:h + 8], "little"); n = int.from_bytes(b[h + 12:h + 16], "little")
        start = b.find(b"~WUU", h) + 32; n = min(n, (len(b) - start) // 32)
        rec = np.frombuffer(b[start:start + 32 * n], dtype="<f4").reshape(n, 8); typ = np.frombuffer(b[start:start + 32 * n], dtype="<i4").reshape(n, 8)[:, 0]
        ok = np.isin(typ, (2, 3, 4, 5, 6)) & (np.abs(rec[:, 1]) < 1e3) & (rec[:, 3] > 1e-4)
        blocks.append(pd.DataFrame(dict(specimen=spec, step=typ[ok], t_s=rec[ok, 3], ext_mm=rec[ok, 1], load_mN=rec[ok, 2] * 1e6, cycle=rec[ok, 4], total_cycles=rec[ok, 6])))
        pos = start + 32 * n
    return pd.concat(blocks).reset_index(drop=True)


def secant(x, y, lo, hi):
    m = (y >= lo) & (y <= hi)
    return np.polyfit(x[m], y[m], 1)[0] if m.sum() > 5 else np.nan


rows, cyc_rows, curves = [], [], {}
for (s, state), (stem, L0, W, T) in TESTS.items():
    d = decode(RAW / f"{stem}.id_tcyclic"); A = W * T
    d["stress_kPa"] = d.load_mN / A; d["strain"] = d.ext_mm / L0
    # Bluehill step codes differ between methods (round 1: cycles = 3/6, hold = 4, pull = 5; the 11.11-11.12 tissue tests:
    # cycles = 5, hold = 3, pull = 4), so phases are classified by behaviour: the pull is the last step, the cycles are
    # everything before it while the cycle counter is still rising (the 10 s hold at the end sits at the final count).
    pull_step = int(d.step.iloc[-1]); pull = d[d.step == pull_step]; t_pull = pull.t_s.min()
    cyc = d[(d.t_s < t_pull) & (d.total_cycles < d.total_cycles.max())]
    if cyc.empty: cyc = d[(d.t_s < t_pull)]
    row = dict(sample=s, state=state, file=stem, L0_mm=L0, W_mm=W, T_mm=T, area_mm2=A, n_points=len(d), duration_s=d.t_s.max(),
               n_cycles=int(np.floor(cyc.total_cycles.max())) if len(cyc) else 0, load_min_mN=d.load_mN.min(), load_max_mN=d.load_mN.max())
    # ---- cyclic: legs from the load trace itself (peaks at the 300 mN target, troughs between), independent of Bluehill's counters
    from scipy.signal import find_peaks
    if len(cyc) > 100:
        tcy, lcy, ecy = cyc.t_s.values, cyc.load_mN.values, cyc.ext_mm.values
        fs_c = len(tcy) / max(tcy[-1] - tcy[0], 1e-3)
        pk, _ = find_peaks(lcy, prominence=0.5 * (lcy.max() - lcy.min()), distance=max(int(0.3 * fs_c), 5))
        tr, _ = find_peaks(-lcy, prominence=0.5 * (lcy.max() - lcy.min()), distance=max(int(0.3 * fs_c), 5))
        row["n_cycles"] = int(len(pk))
        for n, ip in enumerate(pk):
            prev = tr[tr < ip]; nxt = tr[tr > ip]
            i0 = prev[-1] if len(prev) else 0; i1 = nxt[0] if len(nxt) else len(lcy) - 1
            load_leg = cyc.iloc[i0:ip + 1]; unload_leg = cyc.iloc[ip:i1 + 1]
            if len(load_leg) < 20 or len(unload_leg) < 20: continue
            k = secant(load_leg.ext_mm.values, load_leg.load_mN.values, 100, 300)          # mN/mm
            if not np.isfinite(k):   # the 11.11-11.12 tissue tests have ~2 s logging gaps on the loading legs: use the whole cycle
                both = pd.concat([load_leg, unload_leg]); k = secant(both.ext_mm.values, both.load_mN.values, 100, 300); row["note"] = row.get("note", "") + " E_cyc from load+unload legs (logging gaps);"
            e_load = np.trapezoid(load_leg.load_mN, load_leg.ext_mm); e_unload = -np.trapezoid(unload_leg.load_mN, unload_leg.ext_mm)
            j20 = np.searchsorted(load_leg.load_mN.values, 20)
            cyc_rows.append(dict(sample=s, state=state, cycle=n + 1, peak_strain_pct=load_leg.ext_mm.max() / L0 * 100, E_cyc_MPa=k * L0 / A / 1e3,
                                 loss_ratio=1 - e_unload / e_load if e_load > 0 else np.nan, strain_at_20mN_pct=load_leg.ext_mm.values[min(j20, len(load_leg) - 1)] / L0 * 100,
                                 load_min_mN=unload_leg.load_mN.min()))
        c = pd.DataFrame([r for r in cyc_rows if r["sample"] == s and r["state"] == state])
        if c.empty:
            row["note"] = f"cycles recorded but legs too short to analyse ({len(cyc)} pts);"
        else:
          row.update(E_cyc_first_MPa=c.E_cyc_MPa.iloc[0], E_cyc_last_MPa=c.E_cyc_MPa.iloc[-1], peak_strain_first_pct=c.peak_strain_pct.iloc[0], peak_strain_last_pct=c.peak_strain_pct.iloc[-1],
                   loss_ratio_first=c.loss_ratio.iloc[0], loss_ratio_last=c.loss_ratio.iloc[-1], ratchet_pct=c.strain_at_20mN_pct.iloc[-1] - c.strain_at_20mN_pct.iloc[0])
    # ---- pull to failure (or, for the truncated AGAINST tests, the only loading ramp)
    if row["n_cycles"] == 0:
        row["note"] = "NO cycles: broke during the first loading ramp at %.0f mN;" % pull.load_mN.max()
    # zero offset: load at ext ~ 0 at the start of the pull (negative = cell zero / slack), only if the pull starts at 0 mm
    # (2026-11-17, Yitong) every pull starts at zero load: the first reading is taken as the zero, also for the round-1 AGAINST
    # ramps, which start at 0.139 mm / ~48 mN because neither channel was zeroed before the test.
    z = float(np.median(pull.load_mN.values[:20])); e0 = float(pull.ext_mm.iloc[0])
    row["zero_offset_mN"] = z; row["ext_at_pull_start_mm"] = e0
    yc = (pull.load_mN.values - z) / A; y = yc; x = (pull.ext_mm.values - e0) / L0          # peak search on the zero-corrected stress; x is re-zeroed for slack below
    # peak = FIRST peak followed by a drop below 50 % of the running max (a piece fails once). ALONG-unactuated has a
    # 2.5 s rise to 11 N when the crosshead stopped at 2.62 mm, long after the real failure; this ignores it.
    fs = len(pull) / max(pull.t_s.values[-1] - pull.t_s.values[0], 1e-3); win = max(int(fs), 5)
    ysm = pd.Series(y).rolling(win, center=True, min_periods=1).median().values
    gmax = ysm[:-3 * win].max() if len(ysm) > 4 * win else ysm.max()
    rm = np.maximum.accumulate(ysm); drop = np.where((ysm < 0.5 * rm) & (rm > 0.2 * gmax))[0]
    if len(drop):
        j = int(np.argmax(y[:drop[0]]))
    else:
        j = int(np.argmax(ysm)); lo_, hi_ = max(0, j - win // 2), min(len(y), j + win // 2 + 1); j = lo_ + int(np.argmax(y[lo_:hi_]))
    # slack: the piece is taut where the stress last rises through 2 % of its maximum; strain is counted from there, over the
    # taut length (grip length + slack taken up).  Readings before that point are dropped from the curve.
    below = np.where(ysm[:j + 1] < 0.02 * y[j])[0]; i0 = int(below[-1]) + 1 if len(below) else 0
    slack_mm = float(pull.ext_mm.values[i0] - e0); L_taut = L0 + slack_mm
    x = (pull.ext_mm.values - pull.ext_mm.values[i0]) / L_taut
    row.update(slack_mm=slack_mm, slack_pct_of_L0=slack_mm / L0 * 100, L_taut_mm=L_taut)
    # end of the curve: where the stress comes back down to zero after the maximum, or (ALONG-unactuated) where the crosshead-stop spike starts
    stop = np.where((np.arange(len(y)) > j) & (ysm <= 0))[0]; i1 = int(stop[0]) if len(stop) else len(y)
    if y[-3 * win:].max() > 1.5 * y[j]: i1 = min(i1, len(y) - 3 * win)                      # crosshead-stop spike
    # ... and no long flat tail: after the last time the stress is above 20 % of its maximum the piece is broken, so stop there
    live = np.where(ysm[j:i1] >= 0.2 * y[j])[0]; i1 = min(i1, j + int(live[-1]) + 2) if len(live) else i1
    uts = y[j]; after = ysm[j:]
    ext_after = pull.ext_mm.values[-1] - pull.ext_mm.values[j]
    failed = bool(len(drop) > 0 or after[-1] < 0.75 * uts or (ext_after < 0.1 and y[-1] < 0.9 * uts))   # clear break, test ended after a >25 % drop, or Bluehill break-detection stop right after the peak
    end_spike = bool(y[-3 * win:].max() > 1.5 * uts)
    row.update(UTS_kPa=uts if failed else np.nan, UTS_corr_kPa=yc[j] if failed else np.nan, stress_max_kPa=uts, stress_max_corr_kPa=yc[j],
               strain_at_max_pct=x[j] * 100, failed=failed, ext_end_mm=pull.ext_mm.max(),
               note=row.get("note", "") + ("" if failed else " no failure: max is a lower bound") + (" | end spike to %.0f mN ignored (crosshead stop)" % pull.load_mN.max() if end_spike else ""))
    # modulus: steepest secant over a 15 %-of-max stress window in the rising part, and the conventional 10-40 % secant
    xr, yr = x[i0:j + 1], yc[i0:j + 1]; best = np.nan; utc = yc[j]; line = None
    for lo in np.linspace(0.05, 0.85, 17):
        m = (yr >= lo * utc) & (yr <= (lo + 0.15) * utc)
        if m.sum() > 5:
            k, b0 = np.polyfit(xr[m], yr[m], 1)
            if not np.isfinite(best) or k > best: best = k; line = (k, b0, int(np.where(m)[0][-1]))
    # yield point = end of the Hookean part: the first point, after the steepest (linear) window, where the smoothed stress has
    # fallen 10 % below the straight line through that window.  If the curve never bends that much before its maximum, the
    # piece was linear up to failure and the yield point is the maximum.
    jy = j
    if line is not None:
        k, b0, iw = line; ys_ = ysm[i0:j + 1]; dev = np.where((np.arange(len(xr)) > iw) & (ys_ < 0.9 * (k * xr + b0)))[0]
        if len(dev): jy = i0 + int(dev[0])
    row.update(proplimit_stress_kPa=yc[jy], proplimit_strain_pct=x[jy] * 100)             # kept for reference (10 %-below-the-line rule)
    # knee (Yitong, 2026-11-17): the sharpest downward bend on the way from zero to the maximum stress = most negative
    # d2(stress)/d(strain)2.  The rising part is resampled on 400 even strain steps and smoothed with a Savitzky-Golay cubic over
    # 15 % of its span (the raw second derivative is all noise); the first and last 5 % and everything up to the end of the
    # steepest (linear) window are not eligible, otherwise small kinks at the foot of the curve win.
    from scipy.signal import savgol_filter
    jk = j
    if j - i0 > 50 and x[j] > x[i0]:
        order = np.argsort(xr); xu = np.linspace(xr.min(), xr.max(), 400); yu = np.interp(xu, xr[order], yr[order])
        d2 = savgol_filter(yu, 61, 3, deriv=2, delta=xu[1] - xu[0]); d2[:20] = np.inf; d2[-20:] = np.inf
        if line is not None and (xu > xr[line[2]]).sum() > 25: d2[xu <= xr[line[2]]] = np.inf      # the bend has to come after the straight (steepest) part, not at the foot of the curve
        jk = i0 + int(np.argmin(np.abs(xr - xu[int(np.argmin(d2))]))); row["knee_method"] = "second derivative"
        # a "knee" below half the maximum stress is a kink low on a curve that rolls over gradually (PPy #2 unactuated, AGAINST #3,
        # PPy actuated): there the knee is taken as the point furthest above the straight chord from the start to the maximum.
        if yc[jk] < 0.5 * yc[j]:
            jk = i0 + int(np.argmin(np.abs(xr - xu[int(np.argmax(yu / yu.max() - (xu - xu[0]) / (xu[-1] - xu[0])))]))); row["knee_method"] = "chord distance"
    row.update(yield_stress_kPa=yc[jk], yield_strain_pct=x[jk] * 100)
    m10 = (yr >= 0.1 * utc) & (yr <= 0.4 * utc)
    row.update(E_pull_steepest_MPa=best / 1e3, E_pull_10_40_MPa=np.polyfit(xr[m10], yr[m10], 1)[0] / 1e3 if m10.sum() > 5 else np.polyfit(xr, yr, 1)[0] / 1e3,
               toughness_to_max_kJ_m3=np.trapezoid(yr, xr), stress_at_pull_start_kPa=pull.load_mN.values[0] / A)
    pull = pull.assign(stress_corr_kPa=yc, strain=x).iloc[i0:i1]        # curve as plotted: from taut to the zero crossing
    curves[(s, state)] = dict(pull=pull, cyc=cyc, L0=L0, A=A)
    rows.append(row)
tab = pd.DataFrame(rows); tab.to_csv(OUT / "instron_table.csv", index=False)
import pickle; pickle.dump({k: dict(pull=v["pull"][["strain", "stress_corr_kPa", "load_mN", "ext_mm"]].iloc[::5]) for k, v in curves.items()}, open(OUT / "instron_curves.pkl", "wb"))
cycdf = pd.DataFrame(cyc_rows); cycdf.to_csv(OUT / "instron_cycles.csv", index=False)
pd.set_option("display.width", 260, "display.float_format", "{:.4g}".format, "display.max_columns", 40)
print(tab.drop(columns=["file"]).to_string(index=False))

# ---- figure 1: pull curves
fig, ax = plt.subplots(2, len(PANELS), figsize=(4.5 * len(PANELS), 8))
for n, s in enumerate(PANELS):
    S = SAMPLES[s]
    for state, ls, _, _ in STATES:
        if (s, state) not in curves: continue
        al = 1.0 if state == "unactuated" else 0.8
        c = curves[(s, state)]; p = c["pull"]; r = tab[(tab["sample"] == s) & (tab.state == state)].iloc[0]
        lab = f"{state}: max {r.stress_max_corr_kPa:.0f} kPa at {r.strain_at_max_pct:.0f} %, E {r.E_pull_steepest_MPa:.2f} MPa" + ("" if r.failed else " (no failure)") + f"; zero {r.zero_offset_mN:+.0f} mN"
        ax[0, n].plot(p.strain * 100, p.stress_corr_kPa, ls, color=S["color"], alpha=al, lw=1.1, label=lab)
        ax[1, n].plot(p.strain * 100, p.stress_corr_kPa, ls, color=S["color"], alpha=al, lw=1.1)
    ax[0, n].set_title(f"{S['label']}\npull to failure, 1.5 mm/min", fontsize=9); ax[0, n].set_xlabel("strain (%)"); ax[0, n].set_ylabel("stress (kPa)"); ax[0, n].legend(fontsize=6.5)
    xm = max(tab[tab["sample"] == s].strain_at_max_pct) * 1.6; ax[1, n].set_xlim(-1, xm); ax[1, n].set_xlabel("strain (%), zoom to the max"); ax[1, n].set_ylabel("stress (kPa)")
fig.suptitle("Instron pull-to-failure, zero-offset corrected: unactuated (solid; dotted = second unactuated piece) vs actuated (dashed). Round-1 AGAINST pieces broke during the first loading ramp (no cycles). ALONG-unactuated end spike removed.", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(OUT / "instron_pull_curves.png"); plt.close(fig)
# ---- figure 2: cyclic metrics
fig, ax = plt.subplots(1, 4, figsize=(18, 4.3))
for s in PANELS:
    S = SAMPLES[s]
    for state, ls, mk, _ in STATES:
        c = cycdf[(cycdf["sample"] == s) & (cycdf.state == state)]
        if c.empty: continue
        ax[0].plot(c.cycle, c.E_cyc_MPa, ls, marker=mk, ms=3, color=S["color"], lw=1, label=f"{S['short']} {state}")
        ax[1].plot(c.cycle, c.peak_strain_pct, ls, marker=mk, ms=3, color=S["color"], lw=1)
        ax[2].plot(c.cycle, c.loss_ratio, ls, marker=mk, ms=3, color=S["color"], lw=1)
        ax[3].plot(c.cycle, c.strain_at_20mN_pct, ls, marker=mk, ms=3, color=S["color"], lw=1)
ax[0].set_ylabel("E_cyc, secant 100-300 mN (MPa)"); ax[0].set_yscale("log"); ax[0].set_title("cyclic stiffness", fontsize=9.5); ax[0].legend(fontsize=5.5, ncol=3)
ax[1].set_ylabel("strain at 300 mN (%)"); ax[1].set_title("peak strain per cycle", fontsize=9.5)
ax[2].set_ylabel("hysteresis loss ratio"); ax[2].set_title("1 - unload / load energy", fontsize=9.5)
ax[3].set_ylabel("strain at 20 mN on loading (%)"); ax[3].set_title("ratcheting (slack build-up)", fontsize=9.5)
for a in ax: a.set_xlabel("cycle")
fig.suptitle("Instron cyclic preconditioning, 20 cycles to 300 mN at 1.5 mm/min (AGAINST: no cycles recorded)", y=1.0)
fig.tight_layout(); fig.savefig(OUT / "instron_cycles.png", bbox_inches="tight"); plt.close(fig)
# ---- figure 3: summary bars
fig, ax = plt.subplots(1, 4, figsize=(22, 4.6))
items = [("E_pull_steepest_MPa", "tensile modulus, steepest secant (MPa)", True), ("stress_max_corr_kPa", "UTS, zero-corrected (kPa); hollow = no failure", True),
         ("strain_at_max_pct", "strain at max stress (%)", False), ("E_cyc_last_MPa", "cyclic modulus, 20th cycle (MPa)", True)]
x = np.arange(len(PANELS)); w = 0.27
for a, (key, title, logy) in zip(ax, items):
    for j, (state, _, _, hatch) in enumerate(STATES):
        for n, s in enumerate(PANELS):
            rr = tab[(tab["sample"] == s) & (tab.state == state)]
            if rr.empty: continue
            r = rr.iloc[0]; v = r[key]
            hollow = key == "stress_max_corr_kPa" and not r.failed
            a.bar(x[n] + (j - 1) * w, v, w, color="none" if hollow else SAMPLES[s]["color"], edgecolor=SAMPLES[s]["color"], hatch=hatch, alpha=1 if j == 0 else 0.6, lw=1.2)
            if np.isfinite(v): a.text(x[n] + (j - 1) * w, v, f"{v:.3g}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    a.set_xticks(x); a.set_xticklabels([SAMPLES[s]["short"] for s in PANELS], fontsize=7); a.set_title(title, fontsize=9.5)
    if logy: a.set_yscale("log")
fig.suptitle("Instron summary: unactuated (solid; dotted hatch = second unactuated piece) vs actuated (//), n = 1 each; round-1 AGAINST values come from a truncated single ramp", y=1.02)
fig.tight_layout(); fig.savefig(OUT / "instron_summary.png", bbox_inches="tight"); plt.close(fig)
# =====================================================================================================================
# report figures (2026-11-17): paired stress-strain per piece, Young's modulus by material, cyclic loops
C_UN, C_AC = "#2a78d6", "#eb6834"            # unactuated = blue, actuated = orange in all three figures
ST_STYLE = {"unactuated": (C_UN, "-"), "unactuated_b": (C_UN, ":"), "actuated": (C_AC, "-")}
ST_NAME = {"unactuated": "unactuated", "unactuated_b": "unactuated (2nd piece)", "actuated": "actuated"}
EXCLUDE = {("along_3", "actuated")}          # file named FAILED by Yitong: drawn, but left out of the modulus statistics
MATERIAL = {"pure_ppy": "Pure PPy film", "along": "PPy-muscle, ALONG grain", "against": "PPy-muscle, AGAINST grain", "decell": "Raw decell ECM (no PPy)"}
base_of = lambda s_: SAMPLES[s_].get("base", s_)

# ---- figure 4: one panel per piece, pull-to-failure stress-strain, unactuated vs actuated
NCOL = (len(PANELS) + 1) // 2
fig, ax = plt.subplots(2, NCOL, figsize=(4.5 * NCOL, 8.6)); axf = ax.ravel()
for n, s in enumerate(PANELS):
    a = axf[n]; xm = 0
    for state in ("unactuated", "unactuated_b", "actuated"):
        if (s, state) not in curves: continue
        col, ls = ST_STYLE[state]; p_ = curves[(s, state)]["pull"]; r = tab[(tab["sample"] == s) & (tab.state == state)].iloc[0]
        x_, y_ = p_.strain.values * 100, p_.stress_corr_kPa.values / 1e3
        j = int(np.argmin(np.abs(x_ - r.yield_strain_pct)))                                                              # index of the yield point
        end = len(y_) - 1                                                                                                # stored curve already runs from taut to the zero crossing
        ramp_only = r.n_cycles == 0
        lab = f"{ST_NAME[state]}: E {r.E_pull_steepest_MPa:.3g} MPa, knee {r.yield_stress_kPa / 1e3:.3g} MPa at {r.yield_strain_pct:.1f} %, max {r.stress_max_corr_kPa / 1e3:.3g} MPa" + (f", {r.slack_pct_of_L0:.0f} % slack removed" if r.slack_pct_of_L0 >= 1 else "") + (" (broke on 1st ramp)" if ramp_only else "")
        a.plot(x_[:end + 1], y_[:end + 1], ls, color=col, lw=1.4, label=lab); a.plot(x_[j], y_[j], "o", color=col, ms=5, mfc="white" if ramp_only else col)
        xm = max(xm, x_[end])
    a.set_xlim(0, xm * 1.05); a.set_ylim(bottom=0); a.set_title(SAMPLES[s]["label"], fontsize=9.5); a.set_xlabel("strain (%)"); a.set_ylabel("stress (MPa)"); a.legend(fontsize=6.2, loc="upper left")
    a.set_ylim(top=a.get_ylim()[1] * 1.28)       # head-room for the legend
for a in axf[len(PANELS):]: a.set_visible(False)
fig.suptitle("Instron pull to failure at 1.5 mm/min (after 20 preconditioning cycles to 300 mN): unactuated (blue) vs actuated (orange) piece of each run; dot = knee, hollow dot = piece broke on the first ramp.\n"
             "Knee = sharpest downward bend between the straight part and the maximum stress (most negative second derivative of the smoothed curve; where that falls below half the maximum, the point furthest above the start-to-maximum chord).\n"
             " Every curve starts at zero: load zeroed at the first reading, slack removed (strain counted from where the stress passes 2 % of its maximum,\n"
             "over the taut length), curve ended where it returns to zero or stays below 20 % of its maximum. ALONG #4 'unactuated' is assumed (state not in its file name)", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(OUT / "instron_stress_strain_pairs.png", dpi=200); plt.close(fig)

# ---- figure 5: Young's modulus by material type, mean +- SD over pieces, every piece drawn
tab["material"] = tab["sample"].map(base_of); tab["state2"] = tab.state.replace({"unactuated_b": "unactuated"})
tab["in_stats"] = [(s_, st_) not in EXCLUDE for s_, st_ in zip(tab["sample"], tab.state)]
mods = []
fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw=dict(width_ratios=[1, 1]))
for a, logy in zip(ax, (False, True)):
    for i, m in enumerate(MATERIAL):
        for j, (st_, col) in enumerate((("unactuated", C_UN), ("actuated", C_AC))):
            g = tab[(tab.material == m) & (tab.state2 == st_)]; gi = g[g.in_stats]; x0 = i + (j - 0.5) * 0.38
            if gi.empty: continue
            v = gi.E_pull_steepest_MPa.values; mean = v.mean(); sd = v.std(ddof=1) if len(v) > 1 else np.nan
            if not logy: mods.append(dict(material=MATERIAL[m], state=st_, n=len(v), E_mean_MPa=mean, E_sd_MPa=sd, E_min_MPa=v.min(), E_max_MPa=v.max(), pieces="; ".join(f"{SAMPLES[s_]['short']} {e:.3g}" for s_, e in zip(gi["sample"], v))))
            a.bar(x0, mean, 0.34, color=col, alpha=0.55, edgecolor=col, lw=1.2, label=st_ if i == 0 else None)
            if len(v) > 1: a.errorbar(x0, mean, yerr=[[min(sd, mean * 0.999) if logy else sd], [sd]], color="0.15", capsize=5, lw=1.3, zorder=3)
            for k, (_, r) in enumerate(g.iterrows()):
                xx = x0 + (k - (len(g) - 1) / 2) * 0.07; excl = not r.in_stats
                a.plot(xx, r.E_pull_steepest_MPa, "x" if excl else "o", color="0.1", ms=6, mfc="white" if r.n_cycles == 0 else "0.1", mew=1.2, zorder=4)
            a.text(x0, max(mean + (sd if np.isfinite(sd) else 0), g.E_pull_steepest_MPa.max()) * (1.15 if logy else 1) + (0 if logy else 6), f"{mean:.3g}" + (f" ± {sd:.2g}" if np.isfinite(sd) else "") + f"\nn = {len(v)}", ha="center", va="bottom", fontsize=7.5)
    a.set_xticks(range(len(MATERIAL))); a.set_xticklabels([x.replace(", ", ",\n") for x in MATERIAL.values()], fontsize=8.5); a.set_ylabel("Young's modulus (MPa)")
    a.set_title("log axis (same data)" if logy else "linear axis", fontsize=9.5)
    if logy: a.set_yscale("log"); a.set_ylim(1, 600)
    else: a.set_ylim(0, a.get_ylim()[1] * 1.12)
h = [plt.Line2D([], [], marker="o", ls="", color="0.1", ms=6, label="one piece (20 cycles, then pull)"), plt.Line2D([], [], marker="o", ls="", color="0.1", mfc="white", ms=6, label="one piece that broke on the first ramp"),
     plt.Line2D([], [], marker="x", ls="", color="0.1", ms=6, label="test named FAILED (not in the mean)")]
hb, lb = ax[0].get_legend_handles_labels(); ax[0].legend(hb + h, lb + [x.get_label() for x in h], fontsize=7.5, loc="upper right")
fig.suptitle("Young's modulus by material: bar = mean, error bar = +- 1 SD across pieces (no bar where n = 1), points = individual pieces.\n"
             "Modulus = steepest slope of the pull-to-failure stress-strain curve (15 %-of-max stress window), dimensions from the Instron file names", y=1.0)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(OUT / "instron_youngs_modulus.png", dpi=200); plt.close(fig)
modtab = pd.DataFrame(mods); modtab.to_csv(OUT / "instron_youngs_modulus.csv", index=False); print(modtab.to_string(index=False))

# ---- figure 6: cyclic loops (stress-strain of selected cycles), one column per piece that completed its cycles
CYC = [s_ for s_ in PANELS if any((s_, st_) in curves and tab[(tab["sample"] == s_) & (tab.state == st_)].n_cycles.iloc[0] > 0 for st_ in ("unactuated", "actuated"))]
SHOW_CYC = (1, 2, 5, 10, 20)
fig, ax = plt.subplots(2, len(CYC), figsize=(3.7 * len(CYC), 7.6), squeeze=False)
for n, s in enumerate(CYC):
    for j, (state, cmap) in enumerate((("unactuated", plt.cm.Blues), ("actuated", plt.cm.Oranges))):
        a = ax[j, n]; a.set_title(f"{SAMPLES[s]['short']}, {state}", fontsize=9)
        if (s, state) not in curves or tab[(tab["sample"] == s) & (tab.state == state)].n_cycles.iloc[0] == 0:
            a.text(0.5, 0.5, "no cyclic data\n(not tested, or broke on the first ramp)", ha="center", va="center", transform=a.transAxes, fontsize=8, color="0.4"); a.set_xticks([]); a.set_yticks([]); continue
        c = curves[(s, state)]["cyc"]; l_ = c.load_mN.values; fs_c = len(c) / max(c.t_s.values[-1] - c.t_s.values[0], 1e-3)
        tr, _ = find_peaks(-l_, prominence=0.5 * (l_.max() - l_.min()), distance=max(int(0.3 * fs_c), 5)); edges = np.r_[0, tr, len(c) - 1]
        for k in SHOW_CYC:
            if k > len(edges) - 1: continue
            seg = c.iloc[edges[k - 1]:edges[k] + 1]
            a.plot(seg.strain * 100, seg.stress_kPa / 1e3, color=cmap(0.35 + 0.65 * (k - 1) / 19), lw=1.1, label=f"cycle {k}")
        r = tab[(tab["sample"] == s) & (tab.state == state)].iloc[0]
        a.text(0.03, 0.97, f"E_cyc {r.E_cyc_first_MPa:.3g} -> {r.E_cyc_last_MPa:.3g} MPa\nenergy lost per cycle {r.loss_ratio_first * 100:.0f} -> {r.loss_ratio_last * 100:.0f} %\nslack gained {r.ratchet_pct:+.2f} % strain", transform=a.transAxes, va="top", fontsize=7)
        a.set_xlabel("strain (%)"); a.legend(fontsize=6.5, loc="lower right")
        if n == 0: a.set_ylabel("stress (MPa), raw load / area")
fig.suptitle("Instron cyclic preconditioning: stress-strain loops of cycles 1, 2, 5, 10 and 20 (light -> dark), 0 mm <-> 300 mN at 1.5 mm/min. Top row unactuated, bottom row actuated.\n"
             "Loop area = energy lost per cycle; rightward drift of the loop foot = slack / permanent set; steeper loading leg = stiffening", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "instron_cyclic_loops.png", dpi=170); plt.close(fig)
print("wrote", OUT)
