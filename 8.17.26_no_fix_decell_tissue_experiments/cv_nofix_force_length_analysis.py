"""
CV force/length analysis for the 2026-08 samples, with measured potentiostat data.

Supersedes cv_20260818_nofix_force_length_analysis.py, which had to synthesize the
applied potential from the protocol because no PalmSens export existed yet. The exports
have since arrived for both samples, so potential AND current now come from the
instrument. The synthesized triangle turns out to have been exactly right: each scan is
4034 points, turning point at index 2016 (50.0%), 1.015 mV/point, total |dV| = 4.0001 V
per scan -> 1600.03 s/cycle at 2.5 mV/s, 4800.1 s for 3 cycles.

  SAMPLE A  2026-08-18  "no_fix_ALONG_500um"                  L0 2.2 mm, 4.0 x 0.1350 mm
  SAMPLE B  2026-08-21  "no_fix_ALONG_500um_0.1mA_electropol"  L0 2.3 mm, 4.0 x 0.1600 mm
  SAMPLE C  2026-08-25  freeze-dried, formalin-FIXED, ALONG    L0 3.0 mm, 4.5 x 0.2950 mm
            FORCE run only. Its potentiostat export lives one folder over, in
            ../8.21.26_misc_electro_readouts, so samples carry their own pot_dir.
            At 1.328 mm^2 it is by far the thickest cross-section of the three -
            2.5x sample A - and it is the only FIXED one, so it is not a like-for-like
            comparison with A and B, only the same measurement run the same way.
  SAMPLE D  2026-08-27  freeze-dried, NO fix, acetic acid, ALONG L0 3.2 mm, 3.5 x 0.2020 mm
            Electropolymerised 08.25-08.26 (the two "aceticacid" LSVs one folder over).
            NO potentiostat export exists for this date, so the applied potential is
            synthesized from the protocol (+1 -> -1 -> +1 V, 2.5 mV/s, 1600 s/cycle) -
            the same triangle the measured exports for A/B/C matched to <1%. The FORCE
            trace's own repeat (~1600 s) confirms the protocol. No current, so no i-vs-E.
            BOTH scope logs stop early: FORCE at 4236 s (cycle 3 is 65% done, reaching
            -1 V and back up to -0.41 V), LENGTH at 3453 s (cycle 3 is only 253 s). Cycle 2
            is therefore the last COMPLETE cycle on both channels. A partial cycle can't
            close its own loop, so it borrows the creep slope of the cycle before it.
            LENGTH OUT was wired to CH2 on this run (CH1 reads 0), not CH1 as usual.
            An earlier FORCE attempt (utils/scope_log_20260827_114407.csv, 11:44-12:00)
            lost ~40 mN of pretension in one step at ~800 s and was restarted; not used.
            Polymerised at -30 C.
  SAMPLE E  2026-09-12  SQUISHED formalin-fixed tissue, -30 C    L0 3.2 mm, 2.4 x 0.1080 mm
            Scope logs live in ../9.12.26_squished_tissue_experiments (samples carry a
            scope_dir; their figures are written there too). At 0.259 mm^2 it is the
            smallest tissue cross-section yet. Both channels on CH2. FORCE ran the full
            4808 s; LENGTH stops at 3385 s, so its last complete cycle is cycle 2.
            Its PalmSens exports turned up later (potentiostat_readings/
            9.12.26-formalinfixed_squished_{FORCE,LENGTH}.csv), so this sample now uses
            MEASURED potential and current; the swings are unchanged from the
            synthesized-triangle version, which the exports match point for point.
            The LENGTH export is itself cut short - scan 3 has 471 of 4034 points,
            i.e. it stops at 3386 s, 1 s after the LENGTH scope log. Potentiostat and
            scope were stopped together, which is a second confirmation of t0 = 0.
            An earlier FORCE attempt (utils/scope_log_20260912_141916.csv, 14:19-14:38)
            dropped from ~2.75 V to 2.0 V at ~700 s (a slip) and was restarted; not used.
  SAMPLE F  2026-09-17  SQUISHED tissue, -40 C, fresh from electropol   L0 3.8, 3.5 x 0.120 mm
  SAMPLE G  2026-09-17  the SAME construct after F's runs, squashed again in the press
                        L0 3.0, 2.8 x 0.100 mm
            Both ran only TWO CV cycles (3200 s), so samples carry n_cycles. MEASURED
            potentiostat exports exist for all four runs (in
            ../9.12.26_squished_tissue_experiments/potentiostat_readings/), and all four
            scope logs are on CH2. F's LENGTH log stops at 2276 s -> cycle 2 is partial
            (676 of 1600 s), so F's strain is cycle 1. G's FORCE log drops to ~1.03 V
            for ~12 s at 593-605 s (too long for the MAD filter, so it is cut out with a
            per-run `exclude` window) and comes back 15 mV (~0.9 mN) lower - a mechanical
            knock/slip that leaves a notch in G's FORCE cycle 1, so read G's cycle 2.
            Note the scope-log filenames: F is "..._ALONG_1000um_..." and G is
            "..._after_electropol_...", whereas the potentiostat exports call G
            "secondtime-afterelectropol". Header offsets 532-534 s (artifact, t0 = 0).
  SAMPLE H  2026-09-29  SQUISHED tissue, DRIED                 L0 4.0 mm, 1.8 x 0.1050 mm
            Thickness CORRECTED 2026-09-29 from the 0.0550 mm first entered; stress
            figures made with the old value were 1.91x too high.
            Scope logs live in ../9.29.26_squished_dried_tissues. At 0.189 mm^2 it is the
            smallest cross-section yet, 0.73x sample E. TWO CV cycles, both logs on CH2
            and both COMPLETE (FORCE 3317 s, LENGTH 3281 s of the 3200 s protocol).
            NO potentiostat export exists yet, so the potential is synthesized from the
            protocol, as for sample D; no current, so no i-vs-E.
            FORCE cycle 1 is not an actuation loop: the trace sheds 31 mN of pretension
            in one smooth sigmoid at 600-800 s (3.45 -> 2.90 V, on the way down to -1 V)
            and then steps UP 49 mV (2.8 mN) between two samples at 805.5 s, just past
            the turning point. Cycle 2 shows neither, so read cycle 2.
  SAMPLE I  2026-09-29  SQUISHED tissue, DRIED - TAKE 2        L0 4.0 mm, 2.7 x 0.1470 mm
            Same folder, same protocol as H: TWO cycles, both logs on CH2 and both
            COMPLETE (FORCE 3244 s in the folder copy, LENGTH 3548 s), potential
            synthesized. FORCE cycle 1 repeats H's artefact almost to the second: the
            trace falls 3.58 -> 2.88 V (~40 mN) at 600-800 s with a 50 mV step UP between
            two samples at 737.6 s. Read cycle 2. Seeing it twice, at the same point of
            the first cathodic sweep, makes a one-off grip slip an unlikely explanation.
  SAMPLE J  2026-09-30  SQUISHED tissue, -40 C, NOT dried, cycled in LiTFSI-PC
                        L0 3.6 mm, 3.1 x 0.1570 mm
  SAMPLE K  2026-10-01  SQUISHED tissue, -40 C, DRIED, cycled in LiTFSI-PC
                        L0 2.3 mm, 4.3 x 0.1085 mm
            The first two samples cycled in LiTFSI / propylene carbonate instead of the
            aqueous electrolyte. Same folder as H/I (../9.29.26_squished_dried_tissues),
            TWO cycles, all four logs on CH2 and all COMPLETE. NO potentiostat export
            exists yet, so the potential is synthesized (+1 -> -1 -> +1 V, 2.5 mV/s) -
            which ASSUMES the LiTFSI-PC runs used the same window as every aqueous run.
            The traces do repeat at 1600 s, which fixes the cycle length but not the
            voltage limits. No current, so no i-vs-E.
            Unlike every aqueous sample these traces have TWO extrema per half-cycle
            pair (a double hump per 1600 s), so the loops are figure-eights rather than
            single lobes and "swing" is the full max-min of that shape.
            K is wider than it is long (4.3 vs 2.3 mm) - entered as given.
            K's LENGTH log runs to 5322 s, 2122 s past the end of the protocol; the
            pipeline only uses 0-3200 s.

TIMEBASE - t0 = 0 for scope and potentiostat alike, the standing convention for this rig.
Every PalmSens header here reports its "Date and time measurement" ~510 s AFTER the scope
log's first timestamp (509 / 510 / 512 / 512 s across the four runs), mirroring the 493 s
offset seen on 2026-07-29, which was verified to be a metadata artifact. Two independent
checks confirm it is an artifact here too:
  * no run has a quiescent baseline in its first 510 s - all four traces are already
    moving from t ~ 0, which could not happen if the sweep started 8.5 min late;
  * cross-correlating scope displacement against integrated charge peaks at -65 s
    (sample B) and -105 s (sample A), i.e. essentially zero lag, and is ANTI-correlated
    at +510 s (r = -0.37 and -0.63).
The FORCE cross-correlation is not diagnostic - creep dominates those traces - so the
LENGTH result carries the alignment.

Sample C settles it a third way, by arithmetic alone: its scope log runs 13:37:07 to
14:57:13 (4807 s, just over the 4800 s the three scans need), while its PalmSens header
claims the sweep began at 13:45:42. Had that been true the sweep would have ended at
15:05:42 and the scope would have missed its last 8.5 minutes. The header offset here is
515 s, in line with the 509-512 s seen on samples A and B.

  FORCE  run -> CH2, 56.7 mN/V     (CH1 is 0 - lever FORCE OUT only)
  LENGTH run -> CH1, -0.4130 mm/V  (CH2 is 0 - lever LENGTH OUT only)
  LENGTH gain is the utils/calibration_parameters.json fit (R^2 = 0.9998), 1x gain.
  NO_LOAD_V = 1.25 V is the lever's zero-load FORCE OUT reading.

Every CV panel carries THREE y axes, all exact linear maps of one another:
  left        - the physical quantity   (mm / mN)
  right inner - the normalised quantity (strain % / stress kPa)
  right outer - the raw measured scope reading (delta V, straight off the CSV)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

SCAN_RATE_V_PER_S = 0.0025
N_CYCLES = 3
FORCE_GAIN_MN_PER_V = 56.7
LENGTH_GAIN_MM_PER_V = -0.4130
NO_LOAD_V = 1.25

WINDOW, K = 41, 5.0                # MAD outlier filter
SMOOTH_WINDOW, SAVGOL_POLY = 101, 3
PALETTE = ["#1f77b4", "#d62728", "#2ca02c"]
POT_DIR = "potentiostat_measurements/"

SAMPLES = {
    "20260818_nofix": dict(
        title="2026-08-18 no-fix decell chicken + PPy (ALONG)",
        short="08.18 NO-FIX",
        L0=2.2, W=4.0, T=0.1350,
        runs={
            "FORCE": dict(
                scope="no_fix_ALONG_500um_FORCEscope_log_20260818_151027.csv",
                pot="8.18.26-NO_FIX_FORCE_ALONG_500um.csv"),
            "LENGTH": dict(
                scope="no_fix_ALONG_500um_LENGTHscope_log_20260818_163441.csv",
                pot="8.18.26-NO_FIX_LENGTH_ALONG_500um.csv"),
        }),
    "20260821_nofix_electropol": dict(
        title="2026-08-21 no-fix decell chicken + PPy (ALONG, 0.1 mA electropol)",
        short="08.21 NO-FIX 0.1mA",
        L0=2.3, W=4.0, T=0.1600,
        runs={
            "FORCE": dict(
                scope="no_fix_ALONG_500um_0.1mA_electropol_FORCE_electropol_scope_log_20260821_121804.csv",
                pot="8.21.26-NO_FIX_0.1mA_electropol_FORCE_ALONG_500um.csv"),
            "LENGTH": dict(
                scope="no_fix_ALONG_500um_0.1mA_electropol_LENGTH_scope_log_20260821_134101.csv",
                pot="8.21.26-NO_FIX_0.1mA_electropol_LENGTH_ALONG_500um.csv"),
        }),
    "20260825_freezedried_fixed": dict(
        title="2026-08-25 freeze-dried, formalin-fixed chicken + PPy (ALONG)",
        short="08.25 F-D FIXED",
        L0=3.0, W=4.5, T=0.2950,
        pot_dir="../8.21.26_misc_electro_readouts/",
        runs={
            "FORCE": dict(
                scope="8.25.26_freeze_dried_yes_fix_500um_FORCE_scope_log_20260825_133706.csv",
                pot="8.25.26-CV-FORCE-freezedried_YES_FIXED_ALONG_500.csv"),
        }),
    "20260827_aceticacid_nofix": dict(
        title="2026-08-27 freeze-dried, no-fix, acetic acid chicken + PPy (ALONG, -30 C)",
        short="08.27 ACETIC NO-FIX",
        L0=3.2, W=3.5, T=0.2020,
        runs={
            "FORCE": dict(
                scope="8.27.26_Aceticacid_nofix_FORCE_scope_log_20260827_120119.csv",
                pot=None),
            "LENGTH": dict(
                scope="8.27.26_aceticacid-nofix-LENGTHscope_log_20260827_131930.csv",
                pot=None, channel="ch2_MEAN_V"),
        }),
    "20260912_squished_fixed": dict(
        title="2026-09-12 squished, formalin-fixed chicken + PPy (-30 C)",
        short="09.12 SQUISHED FIXED",
        L0=3.2, W=2.4, T=0.1080,
        scope_dir="../9.12.26_squished_tissue_experiments/",
        pot_dir="../9.12.26_squished_tissue_experiments/potentiostat_readings/",
        runs={
            "FORCE": dict(
                scope="9.12.26_formalin_fixed_FORCE_scope_log_20260912_143955.csv",
                pot="9.12.26-formalinfixed_squished_FORCE.csv", channel="ch2_MEAN_V"),
            "LENGTH": dict(
                scope="9.12.26_formalin_fixed_LENGTH_scope_log_20260912_160418.csv",
                pot="9.12.26-formalinfixed_squished_LENGTH.csv", channel="ch2_MEAN_V"),
        }),
    "20260917_neg40C_squished": dict(
        title="2026-09-17 squished chicken + PPy (-40 C, fresh from electropol)",
        short="09.17 -40C SQUISHED",
        L0=3.8, W=3.5, T=0.1200, n_cycles=2,
        scope_dir="../9.12.26_squished_tissue_experiments/",
        pot_dir="../9.12.26_squished_tissue_experiments/potentiostat_readings/",
        runs={
            "FORCE": dict(
                scope="9.17.26_neg40C_squished_ALONG_1000um_FORCE_scope_log_20260917_121428.csv",
                pot="9.17.26-neg40C-squished-1000um-ALONG-FORCE.csv",
                channel="ch2_MEAN_V"),
            "LENGTH": dict(
                scope="9.17.26_neg40C_squished_ALONG_1000um_LENGTHscope_log_20260917_131014.csv",
                pot="9.17.26-neg40C-squished-1000um-ALONG-LENGTH.csv",
                channel="ch2_MEAN_V"),
        }),
    "20260917_neg40C_resquished": dict(
        title="2026-09-17 same -40 C construct, squashed a second time after its first runs",
        short="09.17 -40C RE-SQUISHED",
        L0=3.0, W=2.8, T=0.1000, n_cycles=2,
        scope_dir="../9.12.26_squished_tissue_experiments/",
        pot_dir="../9.12.26_squished_tissue_experiments/potentiostat_readings/",
        runs={
            "FORCE": dict(
                scope="9.17.26_neg40C_squished_after_electropol_FORCE_scope_log_20260917_145552.csv",
                pot="9.17.26-neg40C-squished-secondtime-afterelectropol-1000um-ALONG-FORCE.csv",
                channel="ch2_MEAN_V", exclude=[(592.0, 606.0)]),
            "LENGTH": dict(
                scope="9.17.26_neg40C_squished_after_electropol_LENGTH_scope_log_20260917_155153.csv",
                pot="9.17.26-neg40C-squished-secondtime-afterelectropol-1000um-ALONG-LENGTH.csv",
                channel="ch2_MEAN_V"),
        }),
    "20260929_squished_dried": dict(
        title="2026-09-29 squished, dried chicken + PPy",
        short="09.29 SQUISHED DRIED",
        L0=4.0, W=1.8, T=0.1050, n_cycles=2,
        scope_dir="../9.29.26_squished_dried_tissues/",
        runs={
            "FORCE": dict(
                scope="9.29.26_dried_chicken_tissue_FORCE_scope_log_20260929_133513.csv",
                pot=None, channel="ch2_MEAN_V"),
            "LENGTH": dict(
                scope="9.29.26_dried_chicken_tissue_LENGTH_scope_log_20260929_143517.csv",
                pot=None, channel="ch2_MEAN_V"),
        }),
    "20260929_squished_dried_take2": dict(
        title="2026-09-29 squished, dried chicken + PPy - take 2",
        short="09.29 SQUISHED DRIED TAKE 2",
        L0=4.0, W=2.7, T=0.1470, n_cycles=2,
        scope_dir="../9.29.26_squished_dried_tissues/",
        runs={
            "FORCE": dict(
                scope="9.29.26_dried_chicken_tissue_take2_FORCE_scope_log_20260929_164552.csv",
                pot=None, channel="ch2_MEAN_V"),
            "LENGTH": dict(
                scope="9.29.26_dried_chicken_tissue_take2_LENGTH_scope_log_20260929_174155.csv",
                pot=None, channel="ch2_MEAN_V"),
        }),
    "20260930_LiTFSI_PC_nodry": dict(
        title="2026-09-30 squished chicken + PPy, -40 C, NOT dried, in LiTFSI-PC",
        short="09.30 LiTFSI-PC NO-DRY",
        L0=3.6, W=3.1, T=0.1570, n_cycles=2,
        scope_dir="../9.29.26_squished_dried_tissues/",
        runs={
            "FORCE": dict(
                scope="9.30.26_LiTFSI-PC_neg40C_nodry_chicken_FORCE_scope_log_20260930_151244.csv",
                pot=None, channel="ch2_MEAN_V"),
            "LENGTH": dict(
                scope="9.30.26_LiTFSI-PC_neg40C_nodry_chicken_LENGTH_scope_log_20260930_160826.csv",
                pot=None, channel="ch2_MEAN_V"),
        }),
    "20261001_LiTFSI_PC_dried": dict(
        title="2026-10-01 squished chicken + PPy, -40 C, DRIED, in LiTFSI-PC",
        short="10.01 LiTFSI-PC DRIED",
        L0=2.3, W=4.3, T=0.1085, n_cycles=2,
        scope_dir="../9.29.26_squished_dried_tissues/",
        runs={
            "FORCE": dict(
                scope="10.01.26_LiTFSI-PC_neg40C_dried_chicken_FORCE_scope_log_20261001_124452.csv",
                pot=None, channel="ch2_MEAN_V"),
            "LENGTH": dict(
                scope="10.01.26_LiTFSI-PC_neg40C_dried_chicken_LENGTH_scope_log_20261001_134041.csv",
                pot=None, channel="ch2_MEAN_V"),
        }),
}

CHANNELS = {
    "FORCE": dict(channel="ch2_MEAN_V", gain=FORCE_GAIN_MN_PER_V, unit="mN",
                  label="Force", norm_unit="kPa", norm_name="stress",
                  zero_v=NO_LOAD_V, absolute=True),
    "LENGTH": dict(channel="ch1_MEAN_V", gain=LENGTH_GAIN_MM_PER_V, unit="mm",
                   label="Displacement", norm_unit="%", norm_name="strain",
                   zero_v=None, absolute=False),
}


# ------------------------------------------------------------- potentiostat ---
def load_potentiostat(path, pot_dir=None, n_cycles=N_CYCLES):
    """PalmSens CV export: UTF-16, 5 header rows, then side-by-side (V, uA) per scan.

    Returns a tidy frame with a real time axis. The file carries no timestamps per
    point, so time is reconstructed from the scan rate: total |dV| over a scan divided
    by 2.5 mV/s gives the scan duration, which sets the per-point dt.

    The last scan can be cut short if the run was stopped mid-cycle, so the timebase
    is taken from a full-length scan and every scan then keeps its own length.
    """
    d = pd.read_csv((pot_dir or POT_DIR) + path, encoding="utf-16", skiprows=5)
    scans = []
    for k in range(n_cycles):
        v = pd.to_numeric(d.iloc[:, 2 * k], errors="coerce").values
        i = pd.to_numeric(d.iloc[:, 2 * k + 1], errors="coerce").values
        m = ~(np.isnan(v) | np.isnan(i))
        scans.append((v[m], i[m]))
    n_full = max(len(v) for v, _ in scans)
    full = next(v for v, _ in scans if len(v) == n_full)

    span = np.abs(np.diff(full)).sum()                 # volts travelled in one scan
    scan_s = span / SCAN_RATE_V_PER_S
    dt = scan_s / (n_full - 1)

    out = []
    for c, (v, i) in enumerate(scans):
        out.append(pd.DataFrame(dict(
            t=c * scan_s + np.arange(len(v)) * dt, v=v, i_uA=i, cycle=c)))
    p = pd.concat(out, ignore_index=True)
    p.attrs["scan_s"] = scan_s
    p.attrs["dt"] = dt
    p.attrs["total_s"] = n_cycles * scan_s
    p.attrs["n_cycles"] = n_cycles
    return p


def synth_potentiostat(scan_s=1600.0, dt=0.39674, n_cycles=N_CYCLES):
    """Protocol triangle for runs with no PalmSens export: +1 V -> -1 V -> +1 V.

    Same frame shape as load_potentiostat, with current left as NaN."""
    t = np.arange(0, n_cycles * scan_s + dt / 2, dt)
    phase = (t % scan_s) / scan_s
    v = np.where(phase < 0.5, 1.0 - 4.0 * phase, -3.0 + 4.0 * phase)
    p = pd.DataFrame(dict(t=t, v=v, i_uA=np.nan,
                          cycle=np.clip((t // scan_s).astype(int), 0, n_cycles - 1)))
    p.attrs.update(scan_s=scan_s, dt=dt, total_s=n_cycles * scan_s, n_cycles=n_cycles,
                   synthesized=True)
    return p


# --------------------------------------------------------------- scope prep ---
def mark_outliers(x, window=WINDOW, k=K):
    s = pd.Series(x)
    med = s.rolling(window, center=True, min_periods=1).median()
    ad = (s - med).abs()
    mad = ad.rolling(window, center=True, min_periods=1).median()
    mad = mad.clip(lower=max(np.nanstd(x) * 1e-3, 1e-9))
    return (ad > k * mad).values


def savgol_per_cycle(df, col, window=SMOOTH_WINDOW, poly=SAVGOL_POLY):
    out = pd.Series(np.nan, index=df.index)
    for _, sub in df.groupby("cycle"):
        sub = sub.sort_values("t")
        y = sub[col].values
        if len(y) < 3:
            out.loc[sub.index] = y
            continue
        w = min(window, len(y))
        w -= (w % 2 == 0)
        out.loc[sub.index] = savgol_filter(y, w, poly) if w > poly else y
    return out


def close_loop_per_cycle(df, col, scol, complete=None):
    """Remove per-cycle linear-in-time creep so each cycle ends where it began.

    A truncated cycle has no matching end point, so it reuses the slope of the last
    complete cycle before it instead of forcing its partial trace to close."""
    out = df[col].astype(float).copy()
    slope = 0.0
    for c, sub in df.groupby("cycle"):
        sub = sub.sort_values("t")
        t, y = sub["t"].values, sub[scol].values
        if len(sub) < 2 or t[-1] == t[0]:
            continue
        if complete is None or complete.get(c, True):
            slope = (y[-1] - y[0]) / (t[-1] - t[0])
        out.loc[sub.index] = df.loc[sub.index, col].values - slope * (t - t[0])
    return out


def load_run(sample, tag):
    cfg = CHANNELS[tag]
    spec = sample["runs"][tag]
    n_cyc = sample.get("n_cycles", N_CYCLES)
    pot = (load_potentiostat(spec["pot"], sample.get("pot_dir"), n_cyc) if spec["pot"]
           else synth_potentiostat(n_cycles=n_cyc))
    total_s = pot.attrs["total_s"]
    scan_s = pot.attrs["scan_s"]
    cfg = dict(cfg, channel=spec.get("channel", cfg["channel"]))

    d = pd.read_csv(sample.get("scope_dir", "") + spec["scope"]).rename(
        columns={"elapsed_s": "t"})
    n_raw = len(d)
    d = d[(d["t"] >= 0) & (d["t"] <= total_s)].copy()
    for t_a, t_b in spec.get("exclude", []):     # known mechanical dropouts
        d = d[(d["t"] < t_a) | (d["t"] > t_b)]
    dropped = n_raw - len(d)
    # a cycle counts as complete only if the scope log reaches its end (5 s slack)
    t_end = d["t"].max()
    complete = {c: t_end >= (c + 1) * scan_s - 5 for c in range(n_cyc)}
    cfg["complete"] = complete
    cfg["t_end"] = t_end

    mask = mark_outliers(d[cfg["channel"]].values)
    d = d.loc[~mask].copy()

    # measured potential and current, interpolated onto the scope's own time base
    d["v_applied"] = np.interp(d["t"], pot["t"], pot["v"])
    d["i_uA"] = np.interp(d["t"], pot["t"], pot["i_uA"])
    d["cycle"] = np.clip((d["t"].values // pot.attrs["scan_s"]).astype(int),
                         0, n_cyc - 1)
    # reduction on the way down to -1 V, oxidation on the way back up
    d["leg"] = np.where(np.gradient(d["v_applied"].values) < 0, "cathodic", "anodic")

    d["v_meas"] = d[cfg["channel"]]
    zero = cfg["zero_v"] if cfg["zero_v"] is not None else d["v_meas"].iloc[0]
    d["signal_abs"] = (d["v_meas"] - zero) * cfg["gain"]
    d["signal"] = d["v_meas"] * cfg["gain"]
    d["smooth"] = savgol_per_cycle(d, "signal")
    d["closed"] = close_loop_per_cycle(d, "signal", "smooth", complete)
    d["smooth_closed"] = savgol_per_cycle(d, "closed")

    print(f"  {cfg['label']:12s}: {n_raw} raw pts, {dropped} past {total_s:.0f}s/excluded dropped, "
          f"{int(mask.sum())} outliers removed, {len(d)} kept"
          + ("" if all(complete.values()) else
             f"  [log ends {t_end:.0f}s: cycles complete = "
             f"{[c + 1 for c, ok in complete.items() if ok]}]")
          + ("  [potential SYNTHESIZED]" if pot.attrs.get("synthesized") else ""))
    d.attrs["synth"] = pot.attrs.get("synthesized", False)
    return d, pot, cfg


# ------------------------------------------------------------------ plotting ---
def norm_fns(sample, cfg):
    """Physical <-> normalised, as an exact linear pair."""
    if cfg["unit"] == "mN":
        area = sample["W"] * sample["T"]
        return (lambda y: y / area), (lambda s: s * area)          # mN <-> kPa
    L0 = sample["L0"]
    return (lambda y: y / L0 * 100.0), (lambda s: s * L0 / 100.0)  # mm <-> %


def add_triple_axes(ax, sample, cfg, show_labels=True):
    """Hang the normalised axis and the raw-volts axis off the right spine.

    All three scales describe one measurement, so these are exact rescalings of the
    left axis - nothing is re-fitted and no independent data is introduced.
    """
    fwd, inv = norm_fns(sample, cfg)
    sec = ax.secondary_yaxis("right", functions=(fwd, inv))
    sec.tick_params(labelsize=8, colors="#7a4fa3")
    if show_labels:
        sec.set_ylabel(f"{cfg['norm_name']} ({cfg['norm_unit']})",
                       color="#7a4fa3", fontsize=9)

    g = cfg["gain"]
    volts = ax.secondary_yaxis(1.22, functions=(lambda y: y / g, lambda v: v * g))
    volts.tick_params(labelsize=8, colors="#0b7a6b")
    if show_labels:
        volts.set_ylabel("measured scope reading, $\\Delta$ (V)",
                         color="#0b7a6b", fontsize=9)
    return sec, volts


def plot_run(key, sample, tag, d, pot, cfg):
    unit, lab = cfg["unit"], cfg["label"]
    fwd, _ = norm_fns(sample, cfg)
    scan_s, total_s = pot.attrs["scan_s"], pot.attrs["total_s"]

    n_cyc = pot.attrs["n_cycles"]
    fig = plt.figure(figsize=(17.5, 13.6))
    gs = fig.add_gridspec(3, n_cyc, height_ratios=[1, 1.15, 1.0],
                          hspace=0.42, wspace=0.72)

    # --- row 1: actuation vs time, measured potential overlaid ---------------
    ax = fig.add_subplot(gs[0, :])
    shift = d["signal_abs"].values - d["signal"].values
    ax.plot(d["t"], d["signal_abs"], lw=0.5, color="0.7", label=f"raw {lab.lower()}")
    for c in range(n_cyc):
        s = d[d["cycle"] == c].sort_values("t")
        ax.plot(s["t"], s["smooth"] + shift[0], lw=1.8, color=PALETTE[c],
                label=f"cycle {c+1}")
    for b in np.arange(0, total_s + 1, scan_s / 2):
        ax.axvline(b, color="k", ls=":", alpha=0.35, lw=0.9)
    ax.set_xlabel("elapsed time (s)")
    ax.set_ylabel(f"{lab} ({unit})" if cfg["absolute"]
                  else f"$\\Delta$ {lab.lower()} from t=0 ({unit})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=5, loc="best")
    note = (f"absolute force, no-load {NO_LOAD_V} V removed" if cfg["absolute"]
            else "referenced to t = 0 (no absolute zero)")
    tp = "protocol" if pot.attrs.get("synthesized") else "measured sweep"
    ax.set_title(f"{lab} vs time - {note}   "
                 f"(dotted = {tp} turning points every {scan_s/2:.0f} s)",
                 fontsize=10)
    synth = pot.attrs.get("synthesized", False)
    vword = "synthesized" if synth else "measured"
    axv = ax.twinx()
    axv.plot(pot["t"], pot["v"], color="k", lw=1.0, alpha=0.35)
    if cfg["t_end"] < total_s - 5:
        ax.axvspan(cfg["t_end"], total_s, color="0.85", alpha=0.5, zorder=0)
        ax.text(cfg["t_end"] + 20, 0.95, "scope log\nstopped", transform=ax.get_xaxis_transform(),
                va="top", fontsize=8, color="0.35")
    axv.set_ylabel(f"{vword} potential (V)", color="0.35")
    axv.tick_params(axis="y", colors="0.35")

    # --- row 2: actuation CV loop per cycle, triple y axis -------------------
    for c in range(n_cyc):
        axc = fig.add_subplot(gs[1, c])
        s = d[d["cycle"] == c].sort_values("t")
        if len(s) < 2:
            continue
        d_open = s["smooth"].values - s["smooth"].values[0]
        d_closed = s["smooth_closed"].values - s["smooth_closed"].values[0]
        swing = d_closed.max() - d_closed.min()

        axc.plot(s["v_applied"], d_open, color=PALETTE[c], lw=1.1, ls=":",
                 alpha=0.55, label="original (open)")
        axc.plot(s["v_applied"], d_closed, color=PALETTE[c], lw=2.0,
                 label="creep-corrected")
        axc.scatter([s["v_applied"].values[0], s["v_applied"].values[-1]],
                    [d_closed[0], d_closed[-1]], color=PALETTE[c], s=45,
                    ec="k", lw=0.5, zorder=5)
        axc.axhline(0, color="k", lw=0.5, alpha=0.5)
        axc.invert_xaxis()  # sweep runs +1 V -> -1 V, so read left-to-right
        axc.set_xlabel(f"{vword.capitalize()} potential (V)")
        axc.set_ylabel(f"$\\Delta$ {lab.lower()} from +1 V start ({unit})")
        axc.grid(alpha=0.3)
        axc.legend(fontsize=7, loc="best")
        part = ("" if cfg["complete"][c] else
                f"\nPARTIAL - {s['t'].max() - c * scan_s:.0f} of {scan_s:.0f} s, "
                f"prev-cycle creep slope")
        axc.set_title(f"cycle {c+1}   (swing {swing:.3g} {unit} = "
                      f"{fwd(swing):.3g} {cfg['norm_unit']}){part}", fontsize=9.5,
                      color="k" if cfg["complete"][c] else "#b7791f")
        add_triple_axes(axc, sample, cfg)

    # --- row 3: the electrochemical CV, i vs E, per cycle --------------------
    for c in range(n_cyc):
        axi = fig.add_subplot(gs[2, c])
        p = pot[pot["cycle"] == c]
        if synth:
            axi.text(0.5, 0.5, "no potentiostat export for this run\n"
                     "(potential synthesized from protocol,\nno current logged)",
                     ha="center", va="center", transform=axi.transAxes,
                     fontsize=9, color="0.4")
            axi.set_axis_off()
            continue
        axi.plot(p["v"], p["i_uA"], color=PALETTE[c], lw=1.2)
        axi.axhline(0, color="k", lw=0.5, alpha=0.5)
        # CV convention: -1 V on the left, +1 V on the right, the other way round
        # from the actuation loops above (the sweep itself starts at +1 V)
        axi.set_xlabel("Measured potential (V)")
        axi.set_ylabel("current ($\\mu$A)")
        axi.grid(alpha=0.3)
        q_anod = np.trapezoid(np.clip(p["i_uA"], 0, None), p["t"]) / 1000.0
        q_cath = -np.trapezoid(np.clip(p["i_uA"], None, 0), p["t"]) / 1000.0
        axi.set_title(f"cycle {c+1} potentiostat   "
                      f"(Q$_{{ox}}$ {q_anod:.1f} mC, Q$_{{red}}$ {q_cath:.1f} mC)",
                      fontsize=9.5)

    area = sample["W"] * sample["T"]
    src = ("SYNTHESIZED potential, no current" if synth
           else "measured potential & current")
    fig.suptitle(f"{sample['title']} - {lab} CV, 2.5 mV/s "
                 f"(+1 V -> -1 V -> +1 V, {n_cyc} cycles, {src})\n"
                 f"L0 {sample['L0']} mm, {sample['W']} x {sample['T']} mm "
                 f"(area {area:.3f} mm$^2$)", fontweight="bold", fontsize=12)
    out = sample.get("scope_dir", "") + f"cv_{key}_{tag.lower()}_cv.png"
    fig.savefig(out, bbox_inches="tight", dpi=130)
    plt.close(fig)
    print(f"    saved {out}")


def overlay(key, sample, tag, d, cfg):
    unit, lab = cfg["unit"], cfg["label"]
    fig, ax = plt.subplots(figsize=(8.4, 6.0))
    for c in range(len(cfg["complete"])):
        s = d[d["cycle"] == c].sort_values("t")
        if len(s) < 2:
            continue
        y = s["smooth_closed"].values - s["smooth_closed"].values[0]
        done = cfg["complete"][c]
        ax.plot(s["v_applied"], y, color=PALETTE[c], lw=1.9 if done else 1.2,
                ls="-" if done else "--",
                label=f"cycle {c+1}" + ("" if done else " (partial)"))
    ax.axhline(0, color="k", lw=0.5, alpha=0.5)
    ax.invert_xaxis()
    ax.set_xlabel("Synthesized potential (V)" if d.attrs.get("synth")
                  else "Measured potential (V)")
    ax.set_ylabel(f"$\\Delta$ {lab.lower()} from +1 V start ({unit})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    ax.set_title(f"{lab} CV - all cycles overlaid\n{sample['short']}, "
                 f"creep-corrected, 2.5 mV/s"
                 + (", synthesized potential" if d.attrs.get("synth") else ""),
                 fontsize=11, fontweight="bold")
    add_triple_axes(ax, sample, cfg)
    out = sample.get("scope_dir", "") + f"cv_{key}_{tag.lower()}_overlay.png"
    fig.savefig(out, bbox_inches="tight", dpi=130)
    plt.close(fig)
    print(f"    saved {out}")


# ---------------------------------------------------------------------- run ---
if __name__ == "__main__":   # importable for the per-sample overlay scripts
    plt.rcParams.update({"figure.dpi": 120, "font.size": 10})
    summary = []
    for key, sample in SAMPLES.items():
        area = sample["W"] * sample["T"]
        print(f"\n=== {sample['title']}  (L0 {sample['L0']} mm, area {area:.3f} mm^2) ===")
        for tag in [t for t in ("FORCE", "LENGTH") if t in sample["runs"]]:
            d, pot, cfg = load_run(sample, tag)
            fwd, _ = norm_fns(sample, cfg)
            plot_run(key, sample, tag, d, pot, cfg)
            overlay(key, sample, tag, d, cfg)
            for c in range(pot.attrs["n_cycles"]):
                s = d[d["cycle"] == c].sort_values("t")
                p = pot[pot["cycle"] == c]
                y = s["smooth_closed"].values - s["smooth_closed"].values[0]
                swing = y.max() - y.min()
                summary.append(dict(
                    sample=sample["short"], run=tag, cycle=c + 1,
                    complete=cfg["complete"][c],
                    potential="synthesized" if pot.attrs.get("synthesized") else "measured",
                    swing=swing, unit=cfg["unit"], swing_V=swing / cfg["gain"],
                    normalised=fwd(swing), norm_unit=cfg["norm_unit"],
                    Q_ox_mC=np.trapezoid(np.clip(p["i_uA"], 0, None), p["t"]) / 1000.0,
                    Q_red_mC=-np.trapezoid(np.clip(p["i_uA"], None, 0), p["t"]) / 1000.0,
                    i_peak_uA=p["i_uA"].abs().max(),
                    v_at_max=s["v_applied"].values[int(np.argmax(y))],
                    v_at_min=s["v_applied"].values[int(np.argmin(y))]))
            # absolute-force bookkeeping: how much pretension the run bled off
            if tag == "FORCE":
                f0, f1 = d["signal_abs"].iloc[0], d["signal_abs"].iloc[-1]
                print(f"    pretension {f0:.1f} -> {f1:.1f} mN "
                      f"({(f1-f0)/f0*100:+.1f}% over the run)")

    sdf = pd.DataFrame(summary)
    sdf.to_csv("cv_force_length_per_cycle.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 25)
    print("\n=== per-cycle actuation swing (creep-corrected), all 2026-08 samples ===")
    print(sdf.round(4).to_string(index=False))
    print("\nsaved cv_force_length_per_cycle.csv")
