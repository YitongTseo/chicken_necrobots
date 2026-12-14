"""
marathon_pipeline v2 (2026-11-09) - analysis of one scripted PalmSens-4 "marathon" run (OCP, CV scan-rate
series, square-wave MultiStep blocks, OCP) paired with a GW Instek scope log of the Aurora lever output.

    from marathon_pipeline import Config, run
    res = run(Config(pot=..., scope=..., mode="LENGTH"|"FORCE", out="results/along/LENGTH_", L0_mm=.., W_mm=.., T_mm=..))

Changes vs v1 (code/legacy_20261103/marathon_pipeline_v1.py):
  * blocks are kept only if their PSTrace stamp falls inside the scope-log window: the exports made after
    2026-11-04 carry a stray "Cyclic Voltammetry [1]" stamped 2026-11-04 12:35:17 (an aborted AGAINST run that
    stayed in the PSTrace session) and, for the decell files, the morning conditioning scans + an aborted CP.
  * OCP blocks are read (kind "OCP") and used as unpowered creep references (start and end of each run).
  * dimensions -> normalised signal: LENGTH um -> strain %, FORCE mN -> stress kPa (mN/mm^2); volume -> C/cm^3.
  * LENGTH sign: Config.length_sign = +1 / -1 / "auto". "auto" takes the sign from the -1 V step response,
    assuming the film CONTRACTS at -1 V (what every FORCE run shows: force rises at -1 V). The lever dial
    calibration does not fix the direction; a slack test at each mount is the only direct check.
  * square waves: three swing estimates per block - raw (no baseline), one line per block through the cycle
    anchors (v1 "closed"), and piecewise-linear per cycle (chord between consecutive anchors). The spread
    between them is the baseline-method sensitivity.
  * strain/stress rate after the -1 V step (max |dy/dt| in the first 60 s) and D = (D/L^2)_fit x h^2 with
    h = T/2 (both faces in electrolyte), reported in cm^2/s.

Export layout (UTF-16, names row 4, "Date and time measurement" row 5, units row 6, data from row 7): pairs of
columns; "CE potential" pairs interleaved with the current pairs; orphan EIS tables (67 rows each, freq from
50 kHz) appended under the first block's columns -> cut CV columns at the first |dE| > 0.05 V jump.
Scan rates are inferred from stamp gaps (4 V per scan). MultiStep potentials are not exported; the sign of the
current gives +-1 V.
Sync: PalmSens stamps are ~10 s LATE vs the scope PC; cross-correlation of d(signal)/dt with the step sign
(blocks with 20-100 s half steps) gives the shift. Config.pot_delta_s overrides (needed for the no-PPy decell).
"""
from dataclasses import dataclass, field
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7b5cd6", "#777777"]
INK, INK2, GRID = "#1a1a19", "#6b6a63", "#e1e0d9"
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False})
NOMINAL_RATES = np.array([1, 2, 2.5, 5, 10, 20, 50, 100, 200, 500])


@dataclass
class Config:
    pot: str
    scope: object                   # path, or a list of paths (logs restarted mid-run) merged on absolute timestamps
    mode: str                      # "LENGTH" or "FORCE"
    out: str                       # output prefix, e.g. "results/along/LENGTH_"
    title: str = ""
    sample: str = ""
    L0_mm: float = np.nan
    W_mm: float = np.nan
    T_mm: float = np.nan
    channel: str = "ch2_MEAN_V"
    length_gain_um_per_V: float = 536.9      # magnitude; 1.3 x 413.0 since 2026-11-17 evening (Yitong: "1.3x more strain is what we expect"), exact recalibration pending
    length_sign: object = "auto"             # +1, -1 or "auto"
    force_gain_mN_per_V: float = 113.4           # 2 x 56.7: Yitong (2026-11-17) says the setup changed and the force should read about double; exact recalibration pending
    force_noload_V: float = 1.25
    pot_delta_s: float | None = None
    delta_search: tuple = (-30.0, 30.0)
    sync_half_s: tuple = (20.0, 100.0)
    cv_rates: dict = field(default_factory=dict)
    stamp_pad_s: float = 60.0
    exclude_meas: list = field(default_factory=list)   # [(kind, meas)] blocks to drop, e.g. an aborted and redone step block
    pot_stamp_shift_s: float = 0.0           # added to every PSTrace stamp (used when the schedule is BORROWED from another run of the same protocol)
    pot_borrowed: bool = False               # True: `pot` is another run's export used only for the block schedule / step signs; all current and charge outputs are set to NaN
    trim_after_ocp_s: float = 10.0
    despike_V: float = 0.02                  # scope dropouts: 0.02 V = 8 um or 1.1 mN; vs an 11-point rolling median
    start_meas: tuple | None = None          # (kind, meas): first block of the protocol proper. Earlier blocks (conditioning CVs, OCP, EIS lead-in, 11.23-11.30 FORCE logs)
                                             # are dropped and the scope log is cut and re-zeroed at that block. lever_jumps windows stay in ORIGINAL scope time.
    lever_dips: tuple = ()                   # (t_a, t_b) ORIGINAL scope-time windows of a brief bump that returns to the trend: bridged by a straight line, NO offset removed afterwards
    resample_dt: float | None = None         # if the log is sampled >= 1.5x faster than this, average consecutive samples down to ~resample_dt (11.23+ logs: 0.25 s -> 0.5 s), so filters match older logs
    lever_jumps: tuple = ()                  # (t_a, t_b) scope-time windows in which the instrument was touched: the signal inside is held at its
                                             # pre-window level and the net offset across the window is removed from everything after it
    smooth_frac: float = 0.15                # denoise: Savitzky-Golay window = smooth_frac x half step (steps) or 0.02 x scan time (CVs), after a 5-pt median
    smooth_max: int = 61                     # ... capped at this many samples (~30 s)


# ----------------------------------------------------------------------------- loading
def load_pot(path):
    lines = open(path, encoding="utf-16").read().splitlines()
    names, stamps, units = lines[3].split(","), lines[4].split(","), lines[5].split(",")
    raw = pd.read_csv(path, encoding="utf-16", skiprows=6, header=None, low_memory=False)
    pairs = []
    for c in range(0, raw.shape[1] - 1, 2):
        nm = names[c] if c < len(names) else ""
        if not nm:
            continue
        x = pd.to_numeric(raw.iloc[:, c], errors="coerce").values
        y = pd.to_numeric(raw.iloc[:, c + 1], errors="coerce").values
        m = np.isfinite(x) & np.isfinite(y)
        x, y = x[m], y[m]
        meas = int(re.search(r"\[(\d+)\]", nm).group(1)) if re.search(r"\[(\d+)\]", nm) else 0
        scan = int(re.search(r"Scan (\d+)", nm).group(1)) - 1 if re.search(r"Scan (\d+)", nm) else 0
        kind = ("CV" if nm.startswith("Cyclic") else "MA" if nm.startswith("MultiStep")
                else "OCP" if nm.startswith("Open Circuit") else "other")
        role = "CE" if "CE potential" in nm else "current"
        if kind == "CV" and role == "current":
            jump = np.where(np.abs(np.diff(x)) > 0.05)[0]
            if len(jump):
                x, y = x[:jump[0] + 1], y[:jump[0] + 1]
        if kind == "OCP":
            back = np.where(np.diff(x) < 0)[0]
            if len(back):
                x, y = x[:back[0] + 1], y[:back[0] + 1]
        pairs.append(dict(col=c, name=nm, stamp=pd.Timestamp(stamps[c + 1]), unit_x=units[c], unit_y=units[c + 1],
                          meas=meas, scan=scan, kind=kind, role=role, x=x, y=y))
    cur = [p for p in pairs if p["role"] == "current" and p["kind"] in ("CV", "MA", "OCP")]
    ce = {(p["kind"], p["meas"], p["scan"]): p for p in pairs if p["role"] == "CE"}
    keys = sorted({(p["kind"], p["meas"]) for p in cur}, key=lambda k: min(p["stamp"] for p in cur if (p["kind"], p["meas"]) == k))
    blocks = []
    for key in keys:
        ps = sorted([p for p in cur if (p["kind"], p["meas"]) == key], key=lambda p: p["scan"])
        for p in ps:
            c = ce.get((p["kind"], p["meas"], p["scan"]))
            if c is not None and len(c["x"]) > len(p["x"]):
                c = dict(c, x=c["x"][:len(p["x"])], y=c["y"][:len(p["x"])])
            blocks.append(dict(kind=p["kind"], meas=p["meas"], scan=p["scan"], nscans=len(ps), stamp=p["stamp"],
                               name=p["name"], x=p["x"], i_uA=p["y"], ce=c))
    return blocks


def infer_rates(blocks, override):
    """mV/s per CV block from the stamp gap to the next measurement (any kind), snapped to nominal values."""
    meas = sorted({(b["kind"], b["meas"], b["stamp"]) for b in blocks}, key=lambda k: k[2])
    for b in blocks:
        if b["kind"] != "CV":
            continue
        if b["meas"] in override:
            b["rate"] = override[b["meas"]]; b["rate_raw"] = np.nan; continue
        j = [k[:2] for k in meas].index((b["kind"], b["meas"]))
        if j + 1 < len(meas):
            gap = (meas[j + 1][2] - b["stamp"]).total_seconds()
            raw = 4000.0 * b["nscans"] / max(gap - 1.0, 1.0)
            b["rate"] = float(NOMINAL_RATES[np.argmin(np.abs(np.log(NOMINAL_RATES / raw)))]); b["rate_raw"] = raw
        else:
            b["rate"] = np.nan; b["rate_raw"] = np.nan


def smooth(y, w=9):
    w = min(w, len(y) - (1 - len(y) % 2))
    return savgol_filter(y, w, 2) if w >= 5 else y


def denoise(y, half_s, dt, frac, wmax):
    """5-point running median (kills single-sample spikes) then Savitzky-Golay (order 2) with a window scaled to the
    block period; for the fastest blocks the window falls below 5 samples and only the median is applied."""
    from scipy.signal import medfilt
    ym = medfilt(y, 5) if len(y) >= 5 else y
    w = int(half_s * frac / dt); w = min(w, wmax); w = w if w % 2 else w + 1
    return smooth(ym, w) if w >= 5 else ym


def slab(t, k):
    n = np.arange(0, 40)[:, None]
    return 1 - np.sum(8 / ((2 * n + 1) ** 2 * np.pi ** 2) * np.exp(-(2 * n + 1) ** 2 * np.pi ** 2 * k * t), axis=0)


def step_model(t, d0, s, A, k):
    return d0 + s * t + A * slab(t, k)


# ----------------------------------------------------------------------------- main
def run(cfg: Config):
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.float_format", "{:.4g}".format)
    rep = []
    def say(*a):
        s = " ".join(str(x) for x in a); print(s); rep.append(s)

    # ---- scope
    paths = cfg.scope if isinstance(cfg.scope, (list, tuple)) else [cfg.scope]
    parts = [pd.read_csv(str(pth)) for pth in paths]
    T0 = pd.Timestamp(parts[0]["timestamp"].iloc[0]) - pd.to_timedelta(parts[0]["elapsed_s"].iloc[0], unit="s")
    sc = pd.concat([pp.assign(elapsed_s=(pd.to_datetime(pp["timestamp"], format="ISO8601") - T0).dt.total_seconds()) for pp in parts]).sort_values("elapsed_s").reset_index(drop=True)
    t_sc = sc["elapsed_s"].values; v_sc = sc[cfg.channel].values
    T_end = T0 + pd.to_timedelta(t_sc[-1], unit="s")
    n_full = len(t_sc)
    # despike: single-sample dropouts of the scope (|v - rolling median(5)| > despike_V) are replaced by the median
    kres = max(1, int(round(cfg.resample_dt / np.median(np.diff(t_sc))))) if cfg.resample_dt else 1
    med = pd.Series(v_sc).rolling(10 * kres + 1, center=True, min_periods=1).median().values     # 11 points: dropouts up to ~5 samples (2.5 s)
    spikes = np.abs(v_sc - med) > cfg.despike_V
    n_spikes = int(spikes.sum()); v_sc = np.where(spikes, med, v_sc)
    jump_notes = []
    for ta, tb in (cfg.lever_jumps or ()):
        pre = float(np.median(v_sc[(t_sc >= ta - 5) & (t_sc < ta)])); post = float(np.median(v_sc[(t_sc >= tb) & (t_sc < tb + 5)]))
        v_sc = np.where((t_sc >= ta) & (t_sc < tb), pre, np.where(t_sc >= tb, v_sc - (post - pre), v_sc))
        jump_notes.append((ta, tb, post - pre))
    dip_notes = []
    for ta, tb in (cfg.lever_dips or ()):
        pre = float(np.median(v_sc[(t_sc >= ta - 2) & (t_sc < ta)])); post = float(np.median(v_sc[(t_sc >= tb) & (t_sc < tb + 2)])); m_ = (t_sc >= ta) & (t_sc < tb)
        dip_notes.append((ta, tb, float(np.abs(v_sc[m_] - (pre + post) / 2).max()))); v_sc = np.where(m_, np.interp(t_sc, [ta, tb], [pre, post]), v_sc)
    if kres > 1:
        m_ = len(t_sc) // kres * kres; t_sc = t_sc[:m_].reshape(-1, kres).mean(axis=1); v_sc = v_sc[:m_].reshape(-1, kres).mean(axis=1)
    vol_cm3 = cfg.L0_mm * cfg.W_mm * cfg.T_mm * 1e-3
    if cfg.mode == "LENGTH":
        U, UN = "um", "%"; norm = 100.0 / (cfg.L0_mm * 1000.0)
    else:
        U, UN = "mN", "kPa"; norm = 1.0 / (cfg.W_mm * cfg.T_mm)

    # ---- potentiostat blocks inside the scope window
    allb = load_pot(cfg.pot)
    for b in allb:
        b["stamp"] = b["stamp"] + pd.Timedelta(seconds=cfg.pot_stamp_shift_s)
    if cfg.pot_borrowed:
        say(f"NOTE: no potentiostat export exists for this run; the block schedule (and step signs) are BORROWED from {cfg.pot.split('/')[-1]} shifted by {cfg.pot_stamp_shift_s:+.1f} s, then synced on the scope signal. Current/charge columns (i, Q, j, CE) are NaN.")
    t_lead, v_lead, lead_blocks, T0_raw = t_sc, v_sc, [], T0
    if cfg.start_meas is not None:
        sb = [b for b in allb if (b["kind"], b["meas"]) == tuple(cfg.start_meas)]
        assert len(sb) >= 1, f"start_meas {cfg.start_meas} not in the export"
        t_cut = (sb[0]["stamp"] - T0).total_seconds() + (cfg.pot_delta_s or 0.0)
        lead_blocks = [b for b in allb if T0 - pd.Timedelta(seconds=cfg.stamp_pad_s) <= b["stamp"] < sb[0]["stamp"]]
        keep = t_sc >= t_cut; t_sc, v_sc = t_sc[keep] - t_cut, v_sc[keep]; T0 = T0 + pd.Timedelta(seconds=t_cut)
        jump_notes = [(ta - t_cut, tb - t_cut, dv) for ta, tb, dv in jump_notes]
        say(f"LEAD-IN: log starts at {T0_raw}; protocol starts with {cfg.start_meas} at log t = {t_cut:.1f} s -> the first {t_cut:.0f} s ({len(lead_blocks)} curves: {', '.join(b['name'][:40] for b in lead_blocks)}) are cut and drawn in lead_in.png only; all times below are from the protocol start")
    for ta, tb, dv in dip_notes:
        say(f"LEVER DIP (found in the trace 2026-11-30): log t {ta:.1f}-{tb:.1f} s, excursion {dv:.3f} V, bridged linearly, nothing removed after it")
    blocks, dropped = [], []
    for b in allb:
        inside = (T0 - pd.Timedelta(seconds=0 if cfg.start_meas else cfg.stamp_pad_s)) <= b["stamp"] + pd.Timedelta(seconds=0.5 + (cfg.pot_delta_s or 0.0) if cfg.start_meas else 0) and b["stamp"] <= T_end and (b["kind"], b["meas"]) not in [tuple(x) for x in cfg.exclude_meas]
        (blocks if inside else dropped).append(b)
    for k, b in enumerate(blocks):
        b["k"] = k
    # if the protocol ends with an OCP block, drop scope samples more than trim_after_ocp_s after it (unclamping etc.)
    if blocks and blocks[-1]["kind"] == "OCP":
        t_ocp_end = (blocks[-1]["stamp"] - T0).total_seconds() + blocks[-1]["x"][-1] + cfg.trim_after_ocp_s
        keep = t_sc <= t_ocp_end
        if keep.sum() < len(t_sc):
            t_sc, v_sc = t_sc[keep], v_sc[keep]
    infer_rates(blocks, cfg.cv_rates)
    cvs = [b for b in blocks if b["kind"] == "CV"]; mas = [b for b in blocks if b["kind"] == "MA"]; ocps = [b for b in blocks if b["kind"] == "OCP"]
    say(f"=== {cfg.title or cfg.out}  mode={cfg.mode}  sample={cfg.sample}  L0 {cfg.L0_mm} x W {cfg.W_mm} x T {cfg.T_mm} mm  V = {vol_cm3*1e3:.3g} mm^3")
    say(f"scope {' + '.join(str(pth).split('/')[-1] for pth in paths)}: {T0} -> {T_end.strftime('%H:%M:%S')} ({t_sc[-1]/3600:.2f} h); pot {cfg.pot.split('/')[-1]}: {len(allb)} blocks, {len(blocks)} inside the scope window; scope samples kept {len(t_sc)}/{n_full}, {n_spikes} spikes > {cfg.despike_V} V replaced")
    for b in dropped:
        say(f"   dropped (outside scope window or excluded): {b['name'][:55]:55s} {b['stamp']}")

    for b in blocks:
        b["t0_stamp"] = (b["stamp"] - T0).total_seconds()
        if b["kind"] == "CV":
            same = [c for c in cvs if c["rate"] == b["rate"] and c["meas"] != b["meas"]]
            tag = "" if not same else (" (a)" if b["meas"] < min(c["meas"] for c in same) else " (b)")
            if b["meas"] == cvs[0]["meas"]:
                tag = " (cond.)"
            sc_tag = f" s{b['scan']+1}" if b["nscans"] > 1 else ""
            b["label"] = f"{b['rate']:g} mV/s{tag}{sc_tag}"
        elif b["kind"] == "MA":
            ch = np.where(np.diff(np.sign(b["i_uA"])) != 0)[0]
            b["edges"] = np.r_[0.0, b["x"][ch + 1]]
            b["sign"] = np.r_[np.sign(b["i_uA"][:5].mean()), np.sign(b["i_uA"][ch + 1])]
            idx = np.searchsorted(b["edges"], b["x"], side="right") - 1
            b["E"] = b["sign"][idx]
            b["half_s"] = float(np.median(np.diff(np.r_[b["edges"], b["x"][-1]])))
            b["f_Hz"] = 1 / (2 * b["half_s"]); b["ncycles"] = len(b["edges"]) / 2
            b["label"] = f"{b['f_Hz']:.4g} Hz ({b['half_s']:g} s)"
        else:
            b["label"] = "OCP " + ("start" if b is ocps[0] else "end"); b["E"] = b["i_uA"]  # OCP: y column is E

    # ---- sync on the RAW channel (sign-free) ----------------------------------------------------------
    def sync_scan(b, deltas):
        base = b["t0_stamp"]
        m = (t_sc > base - 35) & (t_sc < base + b["x"][-1] + 35)
        t, dv = t_sc[m], np.gradient(smooth(v_sc[m], 7), t_sc[m])
        out = []
        for dl in deltas:
            te = base + dl + b["edges"]
            idx = np.searchsorted(te, t, side="right") - 1
            ok = (idx >= 0) & (t < base + dl + b["x"][-1])
            sq = b["sign"][np.clip(idx, 0, len(b["sign"]) - 1)]
            out.append(np.corrcoef(dv[ok], sq[ok])[0, 1])
        return np.array(out)
    deltas = np.arange(cfg.delta_search[0], cfg.delta_search[1] + 0.01, 0.25)
    sync_rows, joint = [], np.zeros_like(deltas)
    for b in mas:
        if not (cfg.sync_half_s[0] <= b["half_s"] <= cfg.sync_half_s[1]):
            continue
        c = sync_scan(b, deltas); joint += np.abs(c); j = np.argmax(np.abs(c))
        sync_rows.append(dict(block=b["k"], label=b["label"], best_delta_s=deltas[j], corr_best=c[j], corr_at_stamp=c[np.argmin(np.abs(deltas))]))
    sync = pd.DataFrame(sync_rows); sync.to_csv(cfg.out + "sync_check.csv", index=False)
    joint_delta = float(deltas[np.argmax(joint)])
    delta = cfg.pot_delta_s if cfg.pot_delta_s is not None else joint_delta
    # sign of the raw-channel response at -1 V, evaluated at the delta actually used
    sgn_rows = [sync_scan(b, np.array([delta]))[0] for b in mas if cfg.sync_half_s[0] <= b["half_s"] <= cfg.sync_half_s[1]]
    # corr(dCH/dt, step sign) > 0 means CH rises while +1 V is applied; flip so that ch_corr_m1V > 0 means CH RISES at -1 V
    ch_corr_m1V = -float(np.mean(sgn_rows)) if sgn_rows else np.nan
    say("SYNC on raw CH (delta to add to the PalmSens stamp, s; corr>0 means CH RISES while +1 V is applied):\n" + sync.to_string(index=False))
    say(f"-> joint estimate {joint_delta:+.2f} s; using POT_DELTA_S = {delta:+.2f} s ({'given' if cfg.pot_delta_s is not None else 'joint'}); -corr at that delta = {ch_corr_m1V:+.2f} (>0: CH rises at -1 V)")

    # ---- signal with sign ------------------------------------------------------------------------------
    if cfg.mode == "LENGTH":
        if cfg.length_sign == "auto":
            if not np.isfinite(ch_corr_m1V) or abs(ch_corr_m1V) < 0.15:
                sign = +1; say("LENGTH sign: auto requested but the -1 V response is too weak to decide -> using +1 (CH up = longer), UNVERIFIED")
            else:
                sign = -1 if ch_corr_m1V > 0 else +1
                say(f"LENGTH sign: auto -> {sign:+d} (CH {'rises' if ch_corr_m1V > 0 else 'falls'} at -1 V; assuming the film contracts at -1 V as in every FORCE run) -> gain {sign*cfg.length_gain_um_per_V:+.0f} um/V")
        else:
            sign = int(cfg.length_sign); say(f"LENGTH sign: given {sign:+d} -> gain {sign*cfg.length_gain_um_per_V:+.0f} um/V; raw CH {'rises' if ch_corr_m1V > 0 else 'falls'} at -1 V (corr {ch_corr_m1V:+.2f}) -> film {'LENGTHENS' if sign*ch_corr_m1V > 0 else 'shortens'} at -1 V")
        gain = sign * cfg.length_gain_um_per_V
        y_sc = gain * (v_sc - v_sc[0]); YLAB = "displacement (um), + = longer"
    else:
        gain = cfg.force_gain_mN_per_V
        y_sc = gain * (v_sc - cfg.force_noload_V); YLAB = "force (mN), + = tension = contracting"
        say(f"FORCE check: force {'RISES' if ch_corr_m1V > 0 else 'FALLS'} at -1 V (corr {ch_corr_m1V:+.2f}); expected RISES (contraction on reduction)")
    yn_sc = y_sc * norm
    for ta, tb, dv in jump_notes:
        say(f"LEVER JUMP (instrument touched, per Yitong): scope t {ta:.0f}-{tb:.0f} s held flat and an offset of {dv:+.4f} V = {dv*abs(gain):+.1f} {U} = {dv*abs(gain)*norm:+.3g} {UN} removed from everything after it; "
            f"the block containing it ({max((b for b in blocks if b['t0_stamp'] <= ta), key=lambda b: b['t0_stamp'], default={'label': '?'})['label']}) keeps a distorted swing")

    for b in blocks:
        b["t0"] = b["t0_stamp"] + delta
        if b["kind"] == "CV":
            r = b["rate"] / 1000; dur = 4.0 / r
            b["t"] = b["t0"] + b["scan"] * dur + np.r_[0.0, np.cumsum(np.abs(np.diff(b["x"])))] / r
            b["E"] = b["x"]
        else:
            b["t"] = b["t0"] + b["x"]
    say("\nBLOCK TABLE:")
    for b in blocks:
        extra = (f"rate {b['rate']:g} mV/s (raw {b.get('rate_raw', np.nan):.1f})" if b["kind"] == "CV"
                 else f"{b['ncycles']:g} cycles x {b['half_s']:g} s" if b["kind"] == "MA" else f"E {b['E'][0]:+.3f} -> {b['E'][-1]:+.3f} V")
        ce = f"  CE {b['ce']['y'].min():+.2f}..{b['ce']['y'].max():+.2f} V" if b.get("ce") is not None else ""
        say(f"  {b['k']:2d} {b['label']:22s} {b['stamp'].strftime('%H:%M:%S')}  scope t {b['t0']:7.1f}..{b['t'][-1]:7.1f} s  {extra}{ce}")

    def win(t1, t2):
        m = (t_sc >= t1) & (t_sc <= t2); return t_sc[m], y_sc[m]
    ysm = savgol_filter(y_sc, 7, 2)
    def yval(t): return np.interp(t, t_sc, ysm)

    # ---- CV analysis ------------------------------------------------------------------------------------
    EG = np.linspace(-0.95, 0.95, 381); cv_rows, cv_curves = [], {}
    for b in cvs:
        k, E, i, t = b["k"], b["E"], b["i_uA"], b["t"]
        j = int(np.argmin(E))
        ic = np.interp(EG, E[:j + 1][::-1], i[:j + 1][::-1]); ia = np.interp(EG, E[j:], i[j:])
        half, sym = (ia - ic) / 2, (ia + ic) / 2
        slope, icpt = np.polyfit(EG, sym, 1); r = b["rate"] / 1000
        q_loop = np.trapezoid(half, EG) / r / 1000
        q_cath = abs(np.trapezoid(np.clip(i[:j + 1], None, 0), E[:j + 1]) / r / 1000)
        q_anod = abs(np.trapezoid(np.clip(i[j:], 0, None), E[j:]) / r / 1000)
        ts_, ys_raw = win(t[0], t[-1]); Es = np.interp(ts_, t, E)
        dt = float(np.median(np.diff(ts_))) if len(ts_) > 2 else 0.5
        ys_ = denoise(ys_raw, (t[-1] - t[0]) * 0.02 / cfg.smooth_frac, dt, cfg.smooth_frac, cfg.smooth_max)   # window = 2 % of the scan time
        line_slope = (yval(t[-1]) - yval(t[0])) / (t[-1] - t[0])
        yc = ys_ - yval(t[0]) - line_slope * (ts_ - t[0])
        yraw = ys_ - yval(t[0]); yc_u = ys_raw - yval(t[0]) - line_slope * (ts_ - t[0])
        jmax, jmin = int(np.argmax(yc)), int(np.argmin(yc))
        leg = lambda jj: "cathodic" if ts_[jj] <= t[j] else "anodic"
        cv_curves[k] = dict(EG=EG, half=half, sym=sym, E=E, i=i, Es=Es, y=yc, jmax=jmax, jmin=jmin, t=ts_)
        sw = yc.max() - yc.min()
        cv_rows.append(dict(block=k, label=b["label"], rate_mV_s=b["rate"], i_max_uA=i.max(), i_min_uA=i.min(),
                            R_sym_ohm=1e6 / slope, half_width_uA_mean=half.mean(), Q_loop_mC=q_loop, Q_cathodic_mC=q_cath, Q_anodic_mC=q_anod,
                            Q_cath_C_per_cm3=q_cath / 1000 / vol_cm3, i_peak_A_per_cm3=np.abs(i).max() * 1e-6 / vol_cm3,
                            swing=sw, swing_raw=yraw.max() - yraw.min(), swing_norm=sw * norm, swing_unsmoothed_norm=(yc_u.max() - yc_u.min()) * norm,
                            swing_per_Qcath=sw / q_cath, swing_norm_per_QV=sw * norm / (q_cath / 1000 / vol_cm3),
                            creep_removed_per_s=line_slope, E_at_max_V=Es[jmax], leg_at_max=leg(jmax), E_at_min_V=Es[jmin], leg_at_min=leg(jmin)))
    cv = pd.DataFrame(cv_rows)
    if cfg.pot_borrowed:
        cv[[c for c in cv.columns if re.search(r"(^i_|_uA|Q_|ohm|per_Qcath|per_QV|half_width)", c)]] = np.nan
    cv.to_csv(cfg.out + "cv_scan_rate.csv", index=False)
    rates = sorted(set(b["rate"] for b in cvs if b["meas"] != cvs[0]["meas"]))
    lastk = [max(b["k"] for b in cvs if b["rate"] == r_ and b["meas"] != cvs[0]["meas"]) for r_ in rates]
    last = cv[cv.block.isin(lastk)].sort_values("rate_mV_s")
    b_sw = np.polyfit(np.log(last.rate_mV_s), np.log(last.swing.clip(1e-9)), 1)[0]
    if cfg.pot_borrowed:
        b_half = b_qc = np.nan
    else:
        b_half = np.polyfit(np.log(last.rate_mV_s), np.log(last.half_width_uA_mean), 1)[0]
        b_qc = np.polyfit(np.log(last.rate_mV_s), np.log(last.Q_cathodic_mC), 1)[0]
    say(f"\nCV ({U}; swing_norm in {UN}):\n" + cv.to_string(index=False))
    say(f"b (half-width vs rate) = {b_half:.2f}; Q_cathodic vs rate = {b_qc:.2f}; swing vs rate = {b_sw:.2f}")

    # ---- square waves -----------------------------------------------------------------------------------
    step_rows, fits, closed = [], {}, {}
    for b in mas:
        k, x, i, t = b["k"], b["x"], b["i_uA"], b["t"]
        edges = np.r_[b["edges"], x[-1]]
        anchors = np.r_[t[0] + b["edges"][b["sign"] > 0], t[-1]]
        p_line = np.polyfit(anchors, yval(anchors), 1)
        resid = yval(anchors) - np.polyval(p_line, anchors)
        ts_, ys_raw = win(t[0] - 2, t[-1] + 2)
        dt = float(np.median(np.diff(ts_))) if len(ts_) > 2 else 0.5
        ys_ = denoise(ys_raw, b["half_s"], dt, cfg.smooth_frac, cfg.smooth_max)
        yc_all = ys_ - np.polyval(p_line, ts_)
        # piecewise-linear per cycle: chord between consecutive anchors
        ypw = ys_ - np.interp(ts_, anchors, yval(anchors)); ypw_u = ys_raw - np.interp(ts_, anchors, yval(anchors))
        closed[k] = dict(t=ts_ - t[0], y=yc_all, ypw=ypw, ypw_u=ypw_u, yraw=ys_ - yval(anchors[0]), anchors=anchors - t[0], ares=resid, slope=p_line[0], line=p_line,
                         smooth_window=int(min(b["half_s"] * cfg.smooth_frac / dt, cfg.smooth_max)))
        for n in range(len(edges) - 1):
            a, z = edges[n], edges[n + 1]; hold = z - a; sgn = float(b["sign"][n])
            m = (x >= a) & (x < z); xs, ys = x[m] - a, i[m]
            plateau = ys[xs > 0.9 * hold].mean()
            q = np.trapezoid(ys, xs) / 1000; q_ex = np.trapezoid(ys - plateau, xs) / 1000
            mm = (ts_ >= t[0] + a) & (ts_ < t[0] + z); tt = ts_[mm] - (t[0] + a); yy = ys_[mm]; ycl = yc_all[mm]
            if len(tt) < 4:
                continue
            w = tt <= min(60, hold)
            jf = np.argmax(np.abs(ycl[w] - ycl[:2].mean())); fast = ycl[w][jf] - ycl[:2].mean()
            dydt = np.gradient(smooth(yy, 9), tt) if len(tt) >= 9 else np.gradient(yy, tt)
            vmax = dydt[w][np.argmax(np.abs(dydt[w]))]
            fit = None
            if sgn < 0 and len(tt) >= 8:                          # slab fit on EVERY -1 V step (Yitong 2026-11-17); holds < 50 s: creep slope fixed at 0 (3 parameters)
                try:
                    if hold >= 50:
                        popt, _ = curve_fit(step_model, tt, yy, p0=[yy[0], 0.0, fast, 5e-3], maxfev=20000,
                                            bounds=([-np.inf, -np.inf, -np.inf, 1e-5], [np.inf, np.inf, np.inf, 1]))
                    else:                                           # tau is bounded to <= 2 x hold: a shorter hold cannot see a longer tau (A and D/L^2 are degenerate on the sqrt(t) rise)
                        kmin = 1 / (np.pi ** 2 * 2 * hold)
                        p3, _ = curve_fit(lambda t_, d0, A, kk: step_model(t_, d0, 0.0, A, kk), tt, yy, p0=[yy[0], fast, max(2e-2, 2 * kmin)], maxfev=20000,
                                          bounds=([-np.inf, -np.inf, kmin], [np.inf, np.inf, 1])); popt = np.array([p3[0], 0.0, p3[1], p3[2]])
                    res = yy - step_model(tt, *popt); r2 = 1 - res.var() / yy.var(); tau = 1 / (np.pi ** 2 * popt[3])
                    fit = dict(t=tt, y=yy, p=popt, r2=r2, hold=hold, ok=bool(r2 >= 0.8 and tau <= hold)); fits[(k, n)] = fit   # ok: the hold is long enough to constrain tau
                except RuntimeError:
                    pass
            kfit = fit["p"][3] if fit else np.nan
            step_rows.append(dict(block=k, label=b["label"], f_Hz=b["f_Hz"], step=n, E_V=sgn, hold_s=hold,
                                  preceding_hold_s=edges[n] - edges[n - 1] if n > 0 else np.nan, start_scope_s=t[0] + a,
                                  i_peak_uA=ys[np.argmax(np.abs(ys))], i_plateau_uA=plateau, Q_step_mC=q, Q_step_C_per_cm3=q / 1000 / vol_cm3,
                                  excess_fraction=q_ex / q,
                                  change_closed=ycl[-3:].mean() - ycl[:3].mean(), extreme_closed=ycl.max() if fast > 0 else ycl.min(),
                                  fast_response_60s=fast, fast_response_60s_norm=fast * norm, rate_max_norm_per_s=vmax * norm,
                                  hold_slope_raw=np.polyfit(tt, yy, 1)[0],
                                  fit_amp=fit["p"][2] if fit else np.nan, fit_amp_norm=fit["p"][2] * norm if fit else np.nan,
                                  fit_D_over_L2_per_s=kfit, fit_tau_s=1 / (np.pi ** 2 * kfit) if fit else np.nan,
                                  fit_D_cm2_s=kfit * (cfg.T_mm / 20.0) ** 2 if fit else np.nan, fit_r2=fit["r2"] if fit else np.nan, fit_ok=fit["ok"] if fit else False))
    steps = pd.DataFrame(step_rows)
    if cfg.pot_borrowed:
        steps[[c for c in steps.columns if re.search(r"(^i_|_uA|Q_|excess)", c)]] = np.nan
    steps.to_csv(cfg.out + "square_wave_steps.csv", index=False)
    sw_rows = []
    for b in mas:
        k = b["k"]; s_ = steps[steps.block == k].reset_index(drop=True); c = closed[k]
        qn = [abs(s_.Q_step_mC[j + 1]) for j in range(0, len(s_) - 1, 2)]
        an = c["anchors"]; per = {"block": [], "cycle": [], "raw": [], "unsmoothed": []}; ends = []; waves = []
        half = b["half_s"]; tgrid = np.arange(0, 2 * half, 0.5)
        for j in range(len(an) - 1):
            m = (c["t"] >= an[j]) & (c["t"] < an[j + 1])
            if m.sum() < 4:
                continue
            for key, arr in (("block", c["y"]), ("cycle", c["ypw"]), ("raw", c["yraw"]), ("unsmoothed", c["ypw_u"])):
                per[key].append(arr[m].max() - arr[m].min())
            tt, yy = c["t"][m] - an[j], c["ypw"][m]
            waves.append(np.interp(tgrid, tt, yy, left=np.nan, right=np.nan))
            # end-of-hold difference on the chord-detrended signal: last 20 % of the +1 V hold vs last 20 % of the -1 V hold
            e1 = yy[(tt > 0.8 * half) & (tt <= half)]; e2 = yy[(tt > 1.8 * half) & (tt <= 2 * half)]
            if len(e1) and len(e2):
                ends.append(abs(e2.mean() - e1.mean()))
        wave = np.nanmean(np.vstack(waves), axis=0) if waves else np.array([np.nan])
        wave_s = smooth(wave[np.isfinite(wave)], 9) if np.isfinite(wave).sum() >= 9 else wave[np.isfinite(wave)]
        sw_wave = (wave_s.max() - wave_s.min()) if len(wave_s) else np.nan
        qv = np.mean(qn) / 1000 / vol_cm3
        sw = np.mean(per["cycle"])
        sw_rows.append(dict(block=k, label=b["label"], f_Hz=b["f_Hz"], half_s=half, n_cycles=len(per["cycle"]),
                            swing_cycle=sw, swing_cycle_sd=np.std(per["cycle"]), swing_cycle_c2on=np.mean(per["cycle"][1:]) if len(per["cycle"]) > 1 else np.nan,
                            swing_block=np.mean(per["block"]), swing_raw=np.mean(per["raw"]), swing_wave=sw_wave, swing_ends=np.mean(ends) if ends else np.nan,
                            swing_cycle_norm=sw * norm, swing_block_norm=np.mean(per["block"]) * norm, swing_raw_norm=np.mean(per["raw"]) * norm,
                            swing_unsmoothed_norm=np.mean(per["unsmoothed"]) * norm, smooth_window_samples=c["smooth_window"],
                            swing_wave_norm=sw_wave * norm, swing_ends_norm=(np.mean(ends) if ends else np.nan) * norm,
                            Q_neg_step_mC=np.mean(qn), Q_neg_C_per_cm3=qv, swing_per_mC=sw / np.mean(qn), swing_norm_per_QV=sw * norm / qv,
                            creep_removed_per_s=c["slope"], creep_removed_norm_per_h=c["slope"] * norm * 3600, residual_nonclosure=np.abs(c["ares"]).max(),
                            residual_nonclosure_norm=np.abs(c["ares"]).max() * norm))
        closed[k]["wave_t"] = tgrid; closed[k]["wave"] = wave
    swdf = pd.DataFrame(sw_rows)
    if cfg.pot_borrowed:
        swdf[[c for c in swdf.columns if re.search(r"(Q_|per_mC|per_QV)", c)]] = np.nan
    swdf.to_csv(cfg.out + "square_wave_swing.csv", index=False)
    say(f"\nSQUARE-WAVE STEPS ({U}; *_norm in {UN}):\n" + steps.drop(columns=["start_scope_s"], errors="ignore").to_string(index=False))
    say(f"\nSQUARE-WAVE SWING ({U}; *_norm in {UN}): signal denoised (5-pt median + Savitzky-Golay, window {cfg.smooth_frac:g} x half step, max {cfg.smooth_max} pts); unsmoothed = same chord metric on the raw signal. cycle = max-min per cycle after a chord through the cycle anchors (PRIMARY); block = same after one line per block; raw = no baseline; wave = max-min of the cycle-averaged, smoothed waveform; ends = |last 20 % of -1 V hold - last 20 % of +1 V hold|\n" + swdf.to_string(index=False))

    # ---- creep / drift ----------------------------------------------------------------------------------
    creep_rows = []
    def creep_row(label, kind, t1, t2):
        ts_, ys_ = win(t1, t2)
        if len(ts_) < 10:
            return
        p = np.polyfit(ts_, ys_, 1)
        creep_rows.append(dict(label=label, kind=kind, start_s=t1, end_s=t2, y_start=ys_[0], y_end=ys_[-1], slope_per_s=p[0],
                               slope_norm_per_h=p[0] * norm * 3600, total=ys_[-1] - ys_[0], total_norm=(ys_[-1] - ys_[0]) * norm))
    first_powered = min(b["t0"] for b in blocks if b["kind"] in ("CV", "MA"))
    last_powered = max(b["t"][-1] for b in blocks if b["kind"] in ("CV", "MA"))
    creep_row("pre-protocol (unpowered, incl. start OCP)", "unpowered", t_sc[0], first_powered)
    for b in blocks:
        if b["kind"] in ("CV", "MA"):
            creep_row(b["label"], b["kind"], b["t"][0], b["t"][-1])
    for b in ocps:
        creep_row(b["label"] + " (300 s, cell off)", "unpowered", b["t"][0], b["t"][-1])
    creep_row("tail after last powered block (cell off)", "unpowered", last_powered + 2, t_sc[-1])
    creep = pd.DataFrame(creep_rows); creep.to_csv(cfg.out + "creep_per_block.csv", index=False)
    say(f"\nCREEP / DRIFT (linear fit per segment, {U}/s and {UN}/h):\n" + creep.to_string(index=False))
    y_first = float(np.median(y_sc[t_sc <= t_sc[0] + 20])); y_last = float(np.median(y_sc[t_sc >= t_sc[-1] - 20]))   # medians of the first/last 20 s (end glitches)
    say(f"net change over the whole log (median first 20 s -> median last 20 s): {y_last - y_first:+.1f} {U} = {(y_last-y_first)*norm:+.3g} {UN} in {t_sc[-1]/3600:.2f} h; raw CH {v_sc[0]:.3f} -> {v_sc[-1]:.3f} V")

    # ================================================================= figures
    YN = "strain (%), + = longer" if cfg.mode == "LENGTH" else "stress (kPa), + = tension"
    def label_blocks(ax, size=6):
        for b in blocks:
            if b["kind"] == "CV" and b["scan"] > 0:
                continue
            ax.axvline(b["t0"], color="#c3c2b7", lw=0.6)
            ax.text(b["t0"] + 5, ax.get_ylim()[1], b["label"].replace(" s1", ""), fontsize=size, rotation=90, va="top", ha="left", color=INK2)
    # 1 timeline
    fig, ax = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
    for b in blocks:
        ax[0].plot(b["t"], b["E"], color=SERIES[0], lw=0.6)
    ax[0].set_ylabel("applied E (V)"); ax[0].set_title(f"{cfg.title}: whole run (stamps shifted {delta:+.2f} s)")
    ax[1].plot(t_sc, yn_sc, color=INK, lw=0.6); ax[1].set_ylabel(YN)
    for ta, tb, dv in jump_notes:
        ax[1].axvline(ta, color="#d62728", ls="--", lw=0.8); ax[1].text(ta + 20, ax[1].get_ylim()[1], f"instrument touched {ta:.0f}-{tb:.0f} s:\n{dv*abs(gain)*norm:+.2g} {UN} offset removed", fontsize=6, color="#d62728", va="top")
    for b in blocks:
        if b["kind"] != "OCP":
            ax[2].plot(b["t"], b["i_uA"], color=SERIES[1], lw=0.5)
    ax[2].set_yscale("symlog", linthresh=100); ax[2].set_ylabel("current (uA, symlog)"); ax[2].set_xlabel("scope time (s)")
    for a in ax: label_blocks(a)
    fig.tight_layout(); fig.savefig(cfg.out + "timeline.png"); plt.close(fig)
    if cfg.start_meas is not None:            # 1b lead-in: conditioning CVs / OCP / EIS recorded before the protocol proper
        m = t_lead <= t_cut + 900; fig, a = plt.subplots(figsize=(14, 4.5)); g_ = cfg.force_gain_mN_per_V
        a.plot(t_lead[m], (g_ * (v_lead[m] - cfg.force_noload_V) if cfg.mode == "FORCE" else gain * (v_lead[m] - v_lead[0])) * norm, color=INK, lw=0.7); a.set_ylabel(YN); a.set_xlabel("s since the scope log started")
        for b in lead_blocks + [x for x in blocks[:2]]:
            if b["scan"] > 0: continue
            tb = (b["stamp"] - T0_raw).total_seconds() + delta; a.axvline(tb, color="#c3c2b7", lw=0.8); a.text(tb + 8, a.get_ylim()[1], b["name"].split(":")[0], fontsize=7, rotation=90, va="top", color=INK2)
        a.axvspan(0, t_cut, color="0.5", alpha=0.07); a.set_title(f"{cfg.title}: lead-in (shaded, not analysed), then the protocol. The gap after the first OCP is the before-EIS sweep", fontsize=9)
        fig.tight_layout(); fig.savefig(cfg.out + "lead_in.png"); plt.close(fig)
    # 2 CV
    show = list(last.block)
    fig = plt.figure(figsize=(16, 12)); gs = fig.add_gridspec(3, 4)
    axI = fig.add_subplot(gs[0, :2]); axH = fig.add_subplot(gs[0, 2]); axS = fig.add_subplot(gs[0, 3])
    for n, k in enumerate(show):
        c = cv_curves[k]; lab = cv[cv.block == k].label.iloc[0]
        axI.plot(c["E"], c["i"], color=SERIES[n % 8], lw=1, label=lab); axH.plot(c["EG"], c["half"], color=SERIES[n % 8], lw=1); axS.plot(c["EG"], c["sym"], color=SERIES[n % 8], lw=1)
    c0 = cv_curves[cvs[0]["k"]]; axI.plot(c0["E"], c0["i"], color=INK2, lw=0.8, ls="--", label="conditioning scan")
    axI.set_title("i vs E, last scan of each rate (-1 V at left)"); axI.set_xlabel("E (V)"); axI.set_ylabel("i (uA)"); axI.legend(fontsize=7, ncol=2)
    axH.set_title(f"loop half-width (i_a - i_c)/2, b = {b_half:.2f}", fontsize=9); axS.set_title("symmetric part (i_a + i_c)/2 = leak", fontsize=9)
    for a in (axH, axS): a.set_xlabel("E (V)"); a.set_ylabel("uA")
    for n, k in enumerate(show[:7]):
        c = cv_curves[k]; r = cv[cv.block == k].iloc[0]
        a = fig.add_subplot(gs[1 + n // 4, n % 4])
        a.plot(c["Es"], c["y"] * norm, color=SERIES[n % 8], lw=0.9); a.invert_xaxis()
        a.plot([r.E_at_min_V], [c["y"].min() * norm], "v", color=INK, ms=6); a.plot([r.E_at_max_V], [c["y"].max() * norm], "^", color=INK, ms=6)
        a.set_title(f"{r.label}: swing {r.swing:.1f} {U} = {r.swing_norm:.3g} {UN}; min {r.E_at_min_V:+.2f} V ({r.leg_at_min}), max {r.E_at_max_V:+.2f} V ({r.leg_at_max})", fontsize=7)
        a.set_xlabel("E (V)  (+1 V at left)"); a.set_ylabel(f"{YN.split(',')[0]}, ends stitched")
    a = fig.add_subplot(gs[2, 3])
    a.loglog(last.rate_mV_s, last.swing_norm, "o-", color=INK, ms=5, label=f"swing ({UN}), slope {b_sw:.2f}")
    a.loglog(last.rate_mV_s, last.Q_cath_C_per_cm3, "D-", color=SERIES[0], ms=5, label=f"cathodic charge (C/cm3), slope {b_qc:.2f}")
    a.loglog(last.rate_mV_s, last.half_width_uA_mean, "s-", color=SERIES[1], ms=5, label=f"half-width (uA), b = {b_half:.2f}")
    a.set_xlabel("scan rate (mV/s)"); a.legend(fontsize=7); a.set_title("vs scan rate")
    fig.suptitle(f"{cfg.title}: CV scan-rate series ({cfg.mode})", y=1.0); fig.tight_layout(); fig.savefig(cfg.out + "cv_scan_rate.png"); plt.close(fig)
    if len(mas):                                   # a CV-only run (PPy #2's abandoned FORCE try) has no square-wave figures
        # 3 square-wave traces
        fig, ax = plt.subplots(len(mas), 2, figsize=(16, 2.9 * len(mas)), gridspec_kw=dict(width_ratios=[3, 1.2]))
        for r_, b in enumerate(mas):
            k = b["k"]; c = closed[k]; a = ax[r_, 0]
            # raw lever signal after the per-cycle chord baseline only (Yitong 2026-11-17: no smoothing, no slab fits on this figure; fits live in square_wave_slab.png)
            a.plot(c["t"], c["ypw_u"] * norm, color=SERIES[0], lw=0.7, label="chord per cycle, raw (unsmoothed)")
            a.plot(c["anchors"], c["ares"] * norm, "o", color=SERIES[1], ms=4, label="cycle anchors")
            for e, sgn in zip(b["edges"], b["sign"]):
                a.axvspan(e, e + b["half_s"], color=SERIES[3] if sgn > 0 else SERIES[2], alpha=0.08)
            swr = swdf[swdf.block == k].iloc[0]
            a.set_title(f"{b['label']}: swing cycle {swr.swing_cycle_norm:.3g} (unsmoothed {swr.swing_unsmoothed_norm:.3g}) / block {swr.swing_block_norm:.3g} / raw {swr.swing_raw_norm:.3g} / wave {swr.swing_wave_norm:.3g} / ends {swr.swing_ends_norm:.3g} {UN}; SG window {swr.smooth_window_samples} pts; line removed {swr.creep_removed_norm_per_h:+.3g} {UN}/h; non-closure {swr.residual_nonclosure_norm:.3g} {UN}", fontsize=8)
            a.set_ylabel(UN)
            if r_ == 0: a.legend(fontsize=6, loc="lower right")
            a2 = ax[r_, 1]; a2.plot(b["x"], b["i_uA"], color=SERIES[1], lw=0.6); a2.set_yscale("symlog", linthresh=100); a2.set_title("current (uA, symlog)", fontsize=8)
        ax[-1, 0].set_xlabel("time in block (s)"); ax[-1, 1].set_xlabel("time in block (s)")
        fig.suptitle(f"{cfg.title}: square waves, raw lever signal after the per-cycle chord (yellow +1 V, green -1 V)", y=0.995); fig.tight_layout(rect=(0, 0, 1, 0.985)); fig.savefig(cfg.out + "square_wave_traces.png"); plt.close(fig)
        # 4 summary
        fig, ax = plt.subplots(2, 3, figsize=(17, 10.5))
        st = steps[steps.step > 0]
        for sgn, col, lab in [(1, SERIES[0], "+1 V"), (-1, SERIES[1], "-1 V")]:       # signed, so the +1 V and -1 V holds sit on either side of zero (Yitong 2026-11-17)
            s_ = st[st.E_V == sgn]
            ax[0, 0].plot(s_.hold_s, s_.Q_step_mC, "o", color=col, ms=5, label=f"Q at {lab}")
            ax[0, 1].plot(s_.hold_s, s_.i_plateau_uA, "o", color=col, ms=5, label=f"plateau i at {lab}")
        for a_ in (ax[0, 0], ax[0, 1]): a_.set_xscale("log"); a_.axhline(0, color="k", lw=0.6)
        ax[0, 0].set_yscale("symlog", linthresh=10); ax[0, 0].set_xlabel("hold (s)"); ax[0, 0].set_ylabel("mC per step (signed, symlog)"); ax[0, 0].legend(fontsize=7); ax[0, 0].set_title("charge per step", fontsize=10)
        ax[0, 1].set_xlabel("hold (s)"); ax[0, 1].set_ylabel("uA (signed)"); ax[0, 1].legend(fontsize=7); ax[0, 1].set_title("plateau current, last 10 % of each hold", fontsize=10)
        neg = steps[steps.E_V < 0]
        ax[0, 2].semilogx(neg.preceding_hold_s, neg.fast_response_60s_norm, "o", color=SERIES[1], ms=6, label="response within 60 s of the -1 V step")
        ax[0, 2].axhline(0, color="#c3c2b7"); ax[0, 2].set_xlabel("preceding +1 V hold (s)"); ax[0, 2].set_ylabel(UN); ax[0, 2].legend(fontsize=7); ax[0, 2].set_title("fast response at -1 V vs preceding hold", fontsize=10)
        ax[1, 0].errorbar(swdf.f_Hz, swdf.swing_cycle_norm, yerr=swdf.swing_cycle_sd * norm, fmt="s", color=SERIES[0], capsize=3, label="square waves, chord per cycle (primary)")
        ax[1, 0].plot(swdf.f_Hz, swdf.swing_block_norm, "x", color=SERIES[2], ms=7, label="square waves, line per block")
        ax[1, 0].plot(swdf.f_Hz, swdf.swing_raw_norm, "+", color="#999", ms=7, label="square waves, raw")
        ax[1, 0].plot(swdf.f_Hz, swdf.swing_wave_norm, "d", mfc="none", color=INK, ms=6, label="cycle-averaged waveform")
        ax[1, 0].plot(swdf.f_Hz, swdf.swing_ends_norm, "v", mfc="none", color=SERIES[4], ms=6, label="end-of-hold difference")
        ax[1, 0].set_xscale("log"); ax[1, 0].set_yscale("log"); ax[1, 0].set_xlabel("f (Hz)"); ax[1, 0].set_ylabel(f"swing ({UN})"); ax[1, 0].legend(fontsize=7); ax[1, 0].set_title("square-wave swing vs frequency", fontsize=10)
        qb = steps[steps.E_V < 0].groupby("block").Q_step_C_per_cm3.apply(lambda q: q.abs().mean())      # cathodic charge per volume per block
        spq = swdf.set_index("block").join(qb.rename("Q")); spq = spq[spq.Q > 0]
        ax[1, 1].loglog(spq.f_Hz, spq.swing_cycle_norm / spq.Q, "s-", color=SERIES[0], ms=5, label="swing per cathodic charge per volume")
        ax[1, 1].set_xlabel("f (Hz)"); ax[1, 1].set_ylabel(f"{UN} per C/cm3"); ax[1, 1].legend(fontsize=7); ax[1, 1].set_title("swing per unit charge vs frequency", fontsize=10)
        cb = creep
        cols = [SERIES[0] if kd == "CV" else SERIES[1] if kd == "MA" else INK for kd in cb.kind]
        ax[1, 2].bar(range(len(cb)), cb.slope_norm_per_h, color=cols)
        ax[1, 2].set_xticks(range(len(cb))); ax[1, 2].set_xticklabels(list(cb.label.str.slice(0, 22)), rotation=75, fontsize=6); ax[1, 2].axhline(0, color="k", lw=0.8)
        ax[1, 2].set_ylabel(f"{UN}/h"); ax[1, 2].set_title("linear drift per segment (CV blue, steps orange, unpowered black)", fontsize=10)
        fig.tight_layout(h_pad=3.0, w_pad=2.5); fig.savefig(cfg.out + "square_wave_summary.png"); plt.close(fig)
        # 5 slab-diffusion fits of the -1 V steps, on their own (Yitong 2026-11-17)
        fig, ax = plt.subplots(1, 3, figsize=(17, 5))
        blocks_seen = {}; bad_lab = False
        for n, ((k, stp), f) in enumerate(sorted(fits.items())):
            d0, s, A, kk = f["p"]; lab = steps[(steps.block == k)].label.iloc[0].split(" ")[0]; first = k not in blocks_seen; col = blocks_seen.setdefault(k, SERIES[len(blocks_seen) % 8])
            if not f["ok"]:                                           # hold too short for its tau, or poor fit: measured only, faint; tau shown hollow so every hold appears
                ax[0].plot(f["t"], (f["y"] - d0 - s * f["t"]) * norm, color=col, lw=0.6, alpha=0.35, label=None if bad_lab else "unconstrained fits (tau > hold or R2 < 0.8): measured only"); bad_lab = True
                ax[2].plot([f["hold"]], [1 / (np.pi ** 2 * kk)], "o", color=col, ms=7, mfc="none", alpha=0.45); continue
            ax[0].plot(f["t"], (f["y"] - d0 - s * f["t"]) * norm, color=col, lw=0.8, alpha=0.8, label=f"{lab} Hz hold: measured (chord removed)" if first else None)
            ax[0].plot(f["t"], A * slab(f["t"], kk) * norm, color=col, lw=1.4, ls="--", label=f"fit: tau {1/(np.pi**2*kk):.0f} s, R2 {f['r2']:.2f}" if first else None)
            ax[1].plot(f["t"] * kk, (f["y"] - d0 - s * f["t"]) / A, color=col, lw=0.8, alpha=0.85, label=f"{lab} Hz: D/L2 {kk*1e3:.1f}e-3 /s, tau {1/(np.pi**2*kk):.0f} s" if first else None)
            ax[2].plot([f["hold"]], [1 / (np.pi ** 2 * kk)], "o", color=col, ms=7)
        xmax = max([float((f["t"] * f["p"][3]).max()) for f in fits.values() if f["ok"]] + [0.3]); tn = np.linspace(0, 3, 300)
        ax[1].plot(tn, slab(tn, 1.0), color="0.45", lw=1.1, ls="--", alpha=0.8, label="slab Fickian uptake 1 - (8/pi^2) sum exp(-(2n+1)^2 pi^2 t D/L^2)/(2n+1)^2")
        ax[0].set_xlabel("time after the -1 V step (s)"); ax[0].set_ylabel(UN); ax[0].set_title("-1 V step responses and their slab fits (d0 + s t + A x slab(t; D/L^2))", fontsize=9); ax[0].legend(fontsize=6)
        ax[1].set_xlim(0, min(1.05 * xmax, 1.0)); ax[1].set_ylim(-0.1, 1.15); ax[1].legend(fontsize=6); ax[1].set_xlabel("t x D/L^2"); ax[1].set_ylabel("fraction of the fitted amplitude"); ax[1].set_title("same responses on the diffusion time scale: collapse onto the slab curve if diffusion-limited", fontsize=9)
        hh = np.array([f["hold"] for f in fits.values() if f["ok"]]); tt_ = np.array([1 / (np.pi ** 2 * f["p"][3]) for f in fits.values() if f["ok"]])
        if len(hh) >= 3:
            b_, a_ = np.polyfit(np.log(hh), np.log(tt_), 1); hx = np.array([hh.min(), hh.max()]); ax[2].plot(hx, np.exp(a_) * hx ** b_, "--", color="0.4", lw=1, label=f"power law: tau ~ hold^{b_:.2f} (a single-D slab would give a flat line)")
            ax[2].legend(fontsize=7)
        ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_xlabel("hold (s)"); ax[2].set_ylabel("fitted tau = L^2 / (pi^2 D) (s)"); ax[2].set_title("tau vs hold: filled = constrained (R2 >= 0.8, tau <= hold), hollow = not (short holds: tau at its 2 x hold bound)", fontsize=9)
        fig.suptitle(f"{cfg.title}: slab-diffusion (Fickian) fits of the -1 V steps", y=1.0); fig.tight_layout(); fig.savefig(cfg.out + "square_wave_slab.png"); plt.close(fig)

    open(cfg.out + "summary.txt", "w").write("\n".join(rep))
    meta = dict(sample=cfg.sample, mode=cfg.mode, unit=U, unit_norm=UN, norm=norm, vol_cm3=vol_cm3, delta_s=delta, gain=gain, pot_borrowed=cfg.pot_borrowed,
                ch_corr_m1V=ch_corr_m1V, b_half=b_half, b_sw=b_sw, b_qc=b_qc, T0=str(T0), hours=t_sc[-1] / 3600,
                net_change=y_last - y_first, net_change_norm=(y_last - y_first) * norm)
    pd.Series(meta).to_csv(cfg.out + "meta.csv", header=False)
    return dict(blocks=blocks, cv=cv, last=last, steps=steps, swing=swdf, creep=creep, sync=sync, closed=closed, fits=fits, cv_curves=cv_curves,
                t_sc=t_sc, y_sc=y_sc, yn_sc=yn_sc, unit=U, unit_norm=UN, norm=norm, delta=delta, meta=meta)
