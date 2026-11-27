"""
Reusable analysis for the scripted PalmSens-4 "marathon" runs (CV scan-rate series followed by
square-wave MultiStep blocks) paired with a GW Instek scope log of the Aurora lever output.

    from marathon_pipeline import Config, run
    run(Config(pot="...potentials.csv", scope="...scope_log.csv", mode="LENGTH", out="prefix_"))

Handles both PSTrace export layouts seen on 2026-11-03:
  * pairs of (E, i) / (t, i) columns only                        (strain file)
  * "CE potential" pairs interleaved with the "i vs E"/"i vs t" pairs (stress file)
UTF-16, names on row 4, "Date and time measurement" on row 5, units row 6, data from row 7.
Orphan EIS rows appended under the first CV columns are cut at the first |dE| > 0.05 V jump.

Scan rates are inferred from the stamp gap between consecutive measurements (4 V per scan),
snapped to the nominal list, and printed - override with Config.cv_rates if needed.
MultiStep step potentials are not exported; +-1 V is inferred from the sign of the current.

Sync: PalmSens stamps are cross-correlated against d(signal)/dt (square-wave blocks with half
steps >= 20 s). Config.pot_delta_s=None -> use the median of those; a number -> use it.

Signal conventions (Config.mode):
  LENGTH: y = gain_um_per_V * (CH - CH[0]).  gain = +413 um/V after Yitong's 2026-11-03
          loosening test (slack film -> CH2 goes UP -> CH2 up = LONGER).  The repo's older
          -0.4130 mm/V came from the lever's mm dial and was never a physical direction test.
  FORCE : y = 56.7 mN/V * (CH - 1.25 V) (1x gain, 1.25 V = no-load).  Force UP = more tension
          = film CONTRACTING (isometric).  This sign is physical and unambiguous.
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
    scope: str
    mode: str                      # "LENGTH" or "FORCE"
    out: str
    channel: str = "ch2_MEAN_V"
    length_gain_um_per_V: float = 413.0
    force_gain_mN_per_V: float = 56.7
    force_noload_V: float = 1.25
    pot_delta_s: float | None = None
    cv_rates: dict = field(default_factory=dict)      # optional override {measurement_index: mV/s}
    title: str = ""


# ----------------------------------------------------------------------------- loading
def load_pot(path):
    lines = open(path, encoding="utf-16").read().splitlines()
    names, stamps, units = lines[3].split(","), lines[4].split(","), lines[5].split(",")
    raw = pd.read_csv(path, encoding="utf-16", skiprows=6, header=None, low_memory=False)
    pairs = []
    for c in range(0, raw.shape[1] - 1, 2):
        nm = names[c] if c < len(names) else ""
        x = pd.to_numeric(raw.iloc[:, c], errors="coerce").values
        y = pd.to_numeric(raw.iloc[:, c + 1], errors="coerce").values
        m = np.isfinite(x) & np.isfinite(y)
        x, y = x[m], y[m]
        meas = int(re.search(r"\[(\d+)\]", nm).group(1)) if re.search(r"\[(\d+)\]", nm) else 0
        scan = int(re.search(r"Scan (\d+)", nm).group(1)) - 1 if re.search(r"Scan (\d+)", nm) else 0
        kind = "CV" if nm.startswith("Cyclic") else "MA" if nm.startswith("MultiStep") else "other"
        role = "CE" if "CE potential" in nm else "current"
        if kind == "CV" and role == "current":
            jump = np.where(np.abs(np.diff(x)) > 0.05)[0]
            if len(jump):
                x, y = x[:jump[0] + 1], y[:jump[0] + 1]
        pairs.append(dict(col=c, name=nm, stamp=pd.Timestamp(stamps[c + 1]), unit_x=units[c], unit_y=units[c + 1],
                          meas=meas, scan=scan, kind=kind, role=role, x=x, y=y))
    cur = [p for p in pairs if p["role"] == "current" and p["kind"] in ("CV", "MA")]
    ce = {(p["kind"], p["meas"], p["scan"]): p for p in pairs if p["role"] == "CE"}
    # measurement order = order of first appearance
    order, seen = [], set()
    for p in cur:
        key = (p["kind"], p["meas"])
        if key not in seen:
            seen.add(key); order.append(key)
    blocks = []
    for key in order:
        ps = sorted([p for p in cur if (p["kind"], p["meas"]) == key], key=lambda p: p["scan"])
        for p in ps:
            k = len(blocks)
            c = ce.get((p["kind"], p["meas"], p["scan"]))
            if c is not None and len(c["x"]) > len(p["x"]):
                # the CE columns carry the same orphan EIS rows as the current columns: cut to the trimmed length
                c = dict(c, x=c["x"][:len(p["x"])], y=c["y"][:len(p["x"])])
            blocks.append(dict(k=k, kind=p["kind"], meas=p["meas"], scan=p["scan"], nscans=len(ps), stamp=p["stamp"],
                               x=p["x"], i_uA=p["y"], ce=c))
    return blocks


def infer_rates(blocks, override):
    """mV/s per CV block from the stamp gap to the next measurement, snapped to nominal values."""
    meas_stamps = {}
    for b in blocks:
        meas_stamps.setdefault((b["kind"], b["meas"]), b["stamp"])
    keys = list(meas_stamps.keys())
    for b in blocks:
        if b["kind"] != "CV":
            continue
        if b["meas"] in override:
            b["rate"] = override[b["meas"]]; continue
        key = (b["kind"], b["meas"]); j = keys.index(key)
        if j + 1 < len(keys):
            gap = (meas_stamps[keys[j + 1]] - meas_stamps[key]).total_seconds()
            raw = 4000.0 * b["nscans"] / max(gap - 1.0, 1.0)
            b["rate"] = float(NOMINAL_RATES[np.argmin(np.abs(np.log(NOMINAL_RATES / raw)))])
            b["rate_raw"] = raw
        else:
            b["rate"] = np.nan


def smooth(y, w=9):
    w = min(w, len(y) - (1 - len(y) % 2))
    return savgol_filter(y, w, 2) if w >= 5 else y


def slab(t, k):
    n = np.arange(0, 40)[:, None]
    return 1 - np.sum(8 / ((2 * n + 1) ** 2 * np.pi ** 2) * np.exp(-(2 * n + 1) ** 2 * np.pi ** 2 * k * t), axis=0)


def step_model(t, d0, s, A, k):
    return d0 + s * t + A * slab(t, k)


# ----------------------------------------------------------------------------- main
def run(cfg: Config):
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.3f}".format)
    rep = []
    def say(*a):
        s = " ".join(str(x) for x in a); print(s); rep.append(s)

    sc = pd.read_csv(cfg.scope)
    t_sc = sc["elapsed_s"].values; v_sc = sc[cfg.channel].values
    T0 = pd.Timestamp(sc["timestamp"].iloc[0]) - pd.to_timedelta(t_sc[0], unit="s")
    if cfg.mode == "LENGTH":
        y_sc = cfg.length_gain_um_per_V * (v_sc - v_sc[0]); U = "um"; YLAB = "displacement (um), + = longer"
        fast_word = "contraction" if cfg.length_gain_um_per_V > 0 else "response"
    else:
        y_sc = cfg.force_gain_mN_per_V * (v_sc - cfg.force_noload_V); U = "mN"; YLAB = "force (mN), + = more tension = contracting"
    blocks = load_pot(cfg.pot)
    infer_rates(blocks, cfg.cv_rates)
    cvs = [b for b in blocks if b["kind"] == "CV"]; mas = [b for b in blocks if b["kind"] == "MA"]

    # labels and timing
    for b in blocks:
        b["t0_stamp"] = (b["stamp"] - T0).total_seconds()
        if b["kind"] == "CV":
            same = [c for c in cvs if c["rate"] == b["rate"] and c["meas"] != b["meas"]]
            tag = "" if not same else (" (a)" if b["meas"] < min(c["meas"] for c in same) else " (b)")
            if b["meas"] == cvs[0]["meas"]:
                tag = " (cond.)"
            sc_tag = f" s{b['scan']+1}" if b["nscans"] > 1 else ""
            b["label"] = f"{b['rate']:g} mV/s{tag}{sc_tag}"
        else:
            ch = np.where(np.diff(np.sign(b["i_uA"])) != 0)[0]
            b["edges"] = np.r_[0.0, b["x"][ch + 1]]
            b["sign"] = np.r_[np.sign(b["i_uA"][:5].mean()), np.sign(b["i_uA"][ch + 1])]
            idx = np.searchsorted(b["edges"], b["x"], side="right") - 1
            b["E"] = b["sign"][idx]
            b["half_s"] = float(np.median(np.diff(np.r_[b["edges"], b["x"][-1]])))
            b["f_Hz"] = 1 / (2 * b["half_s"]); b["ncycles"] = len(b["edges"]) / 2
            b["label"] = f"{b['f_Hz']:.4g} Hz ({b['half_s']:g} s)"

    # ---- sync
    def sync_scan(b, deltas=np.arange(-30, 30.01, 0.25)):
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
        return deltas, np.array(out)
    sync_rows, joint = [], None
    for b in mas:
        if b["half_s"] < 10 or b["half_s"] > 100:
            continue
        dl, c = sync_scan(b)
        joint = np.abs(c) if joint is None else joint + np.abs(c)
        j = np.argmax(np.abs(c))
        sync_rows.append(dict(block=b["k"], label=b["label"], best_delta_s=dl[j], corr_best=c[j], corr_at_stamp=c[np.argmin(np.abs(dl))]))
    sync = pd.DataFrame(sync_rows); sync.to_csv(cfg.out + "sync_check.csv", index=False)
    joint_delta = float(dl[np.argmax(joint)])
    delta = cfg.pot_delta_s if cfg.pot_delta_s is not None else joint_delta
    say(f"=== {cfg.title or cfg.out}  mode={cfg.mode}  scope t0 = {T0}")
    say("SYNC (delta to add to PalmSens stamp time, s; sign of corr = sign of d(y)/dt at -1 V):\n" + sync.to_string(index=False))
    say(f"-> joint estimate (argmax of summed |corr| over the blocks above, half steps 10-100 s) = {joint_delta:+.2f} s; using POT_DELTA_S = {delta:+.2f} s ({'given' if cfg.pot_delta_s is not None else 'joint'})")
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
                 else f"{b['ncycles']:g} cycles x {b['half_s']:g} s")
        ce = f"  CE {b['ce']['y'].min():+.2f}..{b['ce']['y'].max():+.2f} V" if b["ce"] is not None else ""
        say(f"  {b['k']:2d} {b['label']:22s} {b['stamp'].strftime('%H:%M:%S')}  scope t {b['t0']:7.1f}..{b['t'][-1]:7.1f} s  {extra}{ce}")

    def win(t1, t2):
        m = (t_sc >= t1) & (t_sc <= t2); return t_sc[m], y_sc[m]
    ysm = savgol_filter(y_sc, 7, 2)
    def yval(t): return np.interp(t, t_sc, ysm)

    # ---- CV analysis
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
        ts_, ys_ = win(t[0], t[-1]); Es = np.interp(ts_, t, E)
        line_slope = (yval(t[-1]) - yval(t[0])) / (t[-1] - t[0])          # stitch the ends
        yc = smooth(ys_ - yval(t[0]) - line_slope * (ts_ - t[0]), 15)
        jmax, jmin = int(np.argmax(yc)), int(np.argmin(yc))
        leg = lambda jj: "cathodic" if ts_[jj] <= t[j] else "anodic"
        cv_curves[k] = dict(EG=EG, half=half, sym=sym, E=E, i=i, Es=Es, y=yc, jmax=jmax, jmin=jmin)
        cv_rows.append(dict(block=k, label=b["label"], rate_mV_s=b["rate"], i_max_uA=i.max(), i_min_uA=i.min(),
                            R_sym_ohm=1e6 / slope, half_width_uA_mean=half.mean(), Q_loop_mC=q_loop, Q_cathodic_mC=q_cath, Q_anodic_mC=q_anod,
                            swing=yc.max() - yc.min(), swing_per_Qcath=(yc.max() - yc.min()) / q_cath, creep_removed_per_s=line_slope,
                            E_at_max_V=Es[jmax], leg_at_max=leg(jmax), E_at_min_V=Es[jmin], leg_at_min=leg(jmin)))
    cv = pd.DataFrame(cv_rows); cv.to_csv(cfg.out + "cv_scan_rate.csv", index=False)
    lastk = [max(b["k"] for b in cvs if b["rate"] == r_ and b["meas"] != cvs[0]["meas"]) for r_ in sorted(set(b["rate"] for b in cvs))]
    last = cv[cv.block.isin(lastk)].sort_values("rate_mV_s")
    b_half = np.polyfit(np.log(last.rate_mV_s), np.log(last.half_width_uA_mean), 1)[0]
    b_sw = np.polyfit(np.log(last.rate_mV_s), np.log(last.swing), 1)[0]
    b_qc = np.polyfit(np.log(last.rate_mV_s), np.log(last.Q_cathodic_mC), 1)[0]
    say(f"\nCV ({U}):\n" + cv.to_string(index=False))
    say(f"b (half-width vs rate) = {b_half:.2f}; Q_cathodic vs rate = {b_qc:.2f}; swing vs rate = {b_sw:.2f}")

    # ---- square waves: per-block line through cycle ends ("closed"), per-step metrics
    step_rows, fits, closed = [], {}, {}
    for b in mas:
        k, x, i, t = b["k"], b["x"], b["i_uA"], b["t"]
        edges = np.r_[b["edges"], x[-1]]
        anchors = np.r_[t[0] + b["edges"][b["sign"] > 0], t[-1]]
        p_line = np.polyfit(anchors, yval(anchors), 1)
        resid = yval(anchors) - np.polyval(p_line, anchors)
        ts_, ys_ = win(t[0] - 2, t[-1] + 2); yc_all = ys_ - np.polyval(p_line, ts_)
        closed[k] = dict(t=ts_ - t[0], y=yc_all, anchors=anchors - t[0], ares=resid, slope=p_line[0], line=p_line)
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
            fit = None
            if sgn < 0 and 50 <= hold <= 200 and len(tt) > 40:
                try:
                    popt, _ = curve_fit(step_model, tt, yy, p0=[yy[0], 0.0, fast, 5e-3], maxfev=20000,
                                        bounds=([-np.inf, -np.inf, -np.inf, 1e-5], [np.inf, np.inf, np.inf, 1]))
                    res = yy - step_model(tt, *popt); fit = dict(t=tt, y=yy, p=popt, r2=1 - res.var() / yy.var()); fits[(k, n)] = fit
                except RuntimeError:
                    pass
            step_rows.append(dict(block=k, label=b["label"], f_Hz=b["f_Hz"], step=n, E_V=sgn, hold_s=hold,
                                  preceding_hold_s=edges[n] - edges[n - 1] if n > 0 else np.nan, start_scope_s=t[0] + a,
                                  i_peak_uA=ys[np.argmax(np.abs(ys))], i_plateau_uA=plateau, Q_step_mC=q, excess_fraction=q_ex / q,
                                  change_closed=ycl[-3:].mean() - ycl[:3].mean(), extreme_closed=ycl.max() if fast > 0 else ycl.min(),
                                  fast_response_60s=fast, hold_slope_raw=np.polyfit(tt, yy, 1)[0],
                                  fit_amp=fit["p"][2] if fit else np.nan, fit_D_over_L2_per_s=fit["p"][3] if fit else np.nan,
                                  fit_tau_s=1 / (np.pi ** 2 * fit["p"][3]) if fit else np.nan, fit_r2=fit["r2"] if fit else np.nan))
    steps = pd.DataFrame(step_rows); steps.to_csv(cfg.out + "square_wave_steps.csv", index=False)
    sw_rows = []
    for b in mas:
        s_ = steps[steps.block == b["k"]].reset_index(drop=True)
        sw = [abs(s_.extreme_closed[j + 1] - s_.extreme_closed[j]) for j in range(0, len(s_) - 1, 2)]
        qn = [abs(s_.Q_step_mC[j + 1]) for j in range(0, len(s_) - 1, 2)]
        sw_rows.append(dict(block=b["k"], label=b["label"], f_Hz=b["f_Hz"], n_cycles=len(sw), swing_mean=np.mean(sw), swing_sd=np.std(sw),
                            swing_cycles2on=np.mean(sw[1:]) if len(sw) > 1 else np.nan, Q_neg_step_mC=np.mean(qn), swing_per_mC=np.mean(sw) / np.mean(qn),
                            creep_removed_per_s=closed[b["k"]]["slope"], residual_nonclosure=np.abs(closed[b["k"]]["ares"]).max()))
    swdf = pd.DataFrame(sw_rows); swdf.to_csv(cfg.out + "square_wave_swing.csv", index=False)
    say(f"\nSQUARE-WAVE STEPS ({U}):\n" + steps.drop(columns=["start_scope_s"]).to_string(index=False))
    say(f"\nSQUARE-WAVE SWING PER CYCLE, closed ({U}):\n" + swdf.to_string(index=False))

    # ---- creep per block + tail
    creep_rows = []
    for b in blocks:
        ts_, ys_ = win(b["t"][0], b["t"][-1]); p = np.polyfit(ts_, ys_, 1)
        creep_rows.append(dict(block=b["k"], label=b["label"], kind=b["kind"], start_s=b["t"][0], end_s=b["t"][-1], y_start=ys_[0], y_end=ys_[-1],
                               slope_per_s=p[0], total=p[0] * (b["t"][-1] - b["t"][0])))
    t_end = blocks[-1]["t"][-1]; m_tail = t_sc > t_end + 2
    tail_slope = np.polyfit(t_sc[m_tail], y_sc[m_tail], 1)[0] if m_tail.sum() > 10 else np.nan
    creep_rows.append(dict(block=-1, label="tail after last block (+1 V held, unlogged)", kind="tail", start_s=t_end, end_s=t_sc[-1],
                           y_start=y_sc[m_tail][0], y_end=y_sc[-1], slope_per_s=tail_slope, total=y_sc[-1] - y_sc[m_tail][0]))
    m_pre = t_sc < blocks[0]["t0"]
    pre_slope = np.polyfit(t_sc[m_pre], y_sc[m_pre], 1)[0] if m_pre.sum() > 10 else np.nan
    creep = pd.DataFrame(creep_rows); creep.to_csv(cfg.out + "creep_per_block.csv", index=False)
    say(f"\nCREEP / DRIFT PER BLOCK (linear fit, {U}/s):\n" + creep.to_string(index=False))
    say(f"pre-protocol scope samples: {m_pre.sum()} ({t_sc[m_pre][-1] if m_pre.sum() else 0:.1f} s), slope {pre_slope:+.3f} {U}/s")
    say(f"net change over the whole log: {y_sc[-1] - y_sc[0]:+.1f} {U} in {t_sc[-1]/3600:.2f} h; raw CH {v_sc[0]:.3f} -> {v_sc[-1]:.3f} V")

    # ================================================================= figures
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
    ax[1].plot(t_sc, y_sc, color=INK, lw=0.6); ax[1].set_ylabel(YLAB)
    for b in blocks:
        ax[2].plot(b["t"], b["i_uA"], color=SERIES[1], lw=0.5)
    ax[2].set_yscale("symlog", linthresh=100); ax[2].set_ylabel("current (uA, symlog)"); ax[2].set_xlabel("scope time (s)")
    for a in ax: label_blocks(a)
    fig.tight_layout(); fig.savefig(cfg.out + "timeline.png"); plt.close(fig)
    # 2 CV
    show = list(last.block); n_show = len(show)
    fig = plt.figure(figsize=(16, 12)); gs = fig.add_gridspec(3, 4)
    axI = fig.add_subplot(gs[0, :2]); axH = fig.add_subplot(gs[0, 2]); axS = fig.add_subplot(gs[0, 3])
    for n, k in enumerate(show):
        c = cv_curves[k]; lab = cv[cv.block == k].label.iloc[0]
        axI.plot(c["E"], c["i"], color=SERIES[n % 8], lw=1, label=lab); axH.plot(c["EG"], c["half"], color=SERIES[n % 8], lw=1); axS.plot(c["EG"], c["sym"], color=SERIES[n % 8], lw=1)
    c0 = cv_curves[cvs[0]["k"]]; axI.plot(c0["E"], c0["i"], color=INK2, lw=0.8, ls="--", label="conditioning scan")
    axI.set_title("i vs E, last scan of each rate (-1 V at left)"); axI.set_xlabel("E (V)"); axI.set_ylabel("i (uA)"); axI.legend(fontsize=7, ncol=2)
    axH.set_title(f"loop half-width (i_a - i_c)/2, b = {b_half:.2f}", fontsize=9); axS.set_title("symmetric part (i_a + i_c)/2 = leak", fontsize=9)
    for a in (axH, axS): a.set_xlabel("E (V)"); a.set_ylabel("uA")
    for n, k in enumerate(show[:8]):
        c = cv_curves[k]; r = cv[cv.block == k].iloc[0]
        a = fig.add_subplot(gs[1 + n // 4, n % 4]) if n < 7 else None
        if a is None: break
        a.plot(c["Es"], c["y"], color=SERIES[n % 8], lw=0.9); a.invert_xaxis()
        a.plot([r.E_at_min_V], [c["y"].min()], "v", color=INK, ms=6); a.plot([r.E_at_max_V], [c["y"].max()], "^", color=INK, ms=6)
        a.set_title(f"{r.label}: swing {r.swing:.1f} {U}; min at {r.E_at_min_V:+.2f} V ({r.leg_at_min}), max at {r.E_at_max_V:+.2f} V ({r.leg_at_max})", fontsize=7.5)
        a.set_xlabel("E (V)  (+1 V at left)"); a.set_ylabel(f"{YLAB.split(',')[0]}, ends stitched")
    a = fig.add_subplot(gs[2, 3])
    a.loglog(last.rate_mV_s, last.swing, "o-", color=INK, ms=5, label=f"swing ({U}), slope {b_sw:.2f}")
    a.loglog(last.rate_mV_s, last.Q_cathodic_mC, "D-", color=SERIES[0], ms=5, label=f"cathodic charge (mC), slope {b_qc:.2f}")
    a.loglog(last.rate_mV_s, last.half_width_uA_mean, "s-", color=SERIES[1], ms=5, label=f"half-width (uA), b = {b_half:.2f}")
    a.loglog(last.rate_mV_s, last.swing_per_Qcath, "^-", color=SERIES[2], ms=5, label=f"swing / Q_cath ({U}/mC)")
    a.set_xlabel("scan rate (mV/s)"); a.legend(fontsize=7); a.set_title("vs scan rate")
    fig.suptitle(f"{cfg.title}: CV scan-rate series ({cfg.mode})", y=1.0); fig.tight_layout(); fig.savefig(cfg.out + "cv_scan_rate.png"); plt.close(fig)
    # 3 square-wave traces (closed) + current
    fig, ax = plt.subplots(len(mas), 2, figsize=(16, 2.9 * len(mas)), gridspec_kw=dict(width_ratios=[3, 1.2]))
    for r_, b in enumerate(mas):
        k = b["k"]; c = closed[k]; a = ax[r_, 0]
        a.plot(c["t"], c["y"], color=INK, lw=0.8)
        a.plot(c["anchors"], c["ares"], "o", color=SERIES[1], ms=4)
        for e, sgn in zip(b["edges"], b["sign"]):
            a.axvspan(e, e + b["half_s"], color=SERIES[3] if sgn > 0 else SERIES[2], alpha=0.08)
        for (kk, n), f in fits.items():
            if kk == k:
                ta = b["t"][0] + b["edges"][n] + f["t"]
                a.plot(b["edges"][n] + f["t"], step_model(f["t"], *f["p"]) - np.polyval(c["line"], ta), color=SERIES[2], lw=1.2)
        swr = swdf[swdf.block == k].iloc[0]
        a.set_title(f"{b['label']}: line removed {c['slope']:+.3f} {U}/s, residual non-closure {swr.residual_nonclosure:.1f} {U}, swing {swr.swing_mean:.1f} {U} (yellow +1 V, green -1 V, green line = slab fit)", fontsize=8)
        a.set_ylabel(f"{U}, closed")
        a2 = ax[r_, 1]; a2.plot(b["x"], b["i_uA"], color=SERIES[1], lw=0.6); a2.set_yscale("symlog", linthresh=100); a2.set_title("current (uA, symlog)", fontsize=8)
    ax[-1, 0].set_xlabel("time in block (s)"); ax[-1, 1].set_xlabel("time in block (s)")
    fig.suptitle(f"{cfg.title}: square waves, one line per block removed through the cycle ends", y=0.995); fig.tight_layout(rect=(0, 0, 1, 0.985)); fig.savefig(cfg.out + "square_wave_traces.png"); plt.close(fig)
    # 4 summary
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
    st = steps[steps.step > 0]
    for sgn, col, lab in [(1, SERIES[0], "+1 V"), (-1, SERIES[1], "-1 V")]:
        s_ = st[st.E_V == sgn]
        ax[0, 0].loglog(s_.hold_s, s_.Q_step_mC.abs(), "o", color=col, ms=5, label=f"|Q| at {lab}")
        ax[0, 1].semilogx(s_.hold_s, s_.i_plateau_uA.abs(), "o", color=col, ms=5, label=f"|i| plateau at {lab}")
    ax[0, 0].set_xlabel("hold (s)"); ax[0, 0].set_ylabel("mC"); ax[0, 0].legend(fontsize=7); ax[0, 0].set_title("charge per step")
    ax[0, 1].set_xlabel("hold (s)"); ax[0, 1].set_ylabel("uA"); ax[0, 1].legend(fontsize=7); ax[0, 1].set_title("plateau current (last 10 % of hold)")
    neg = steps[steps.E_V < 0]
    ax[0, 2].semilogx(neg.preceding_hold_s, neg.fast_response_60s, "o", color=SERIES[1], ms=6, label="response within 60 s of the -1 V step")
    ok = neg.fit_amp.notna(); ax[0, 2].semilogx(neg.preceding_hold_s[ok], neg.fit_amp[ok], "s", mfc="none", color=SERIES[2], ms=7, label="slab-fit amplitude")
    ax[0, 2].axhline(0, color="#c3c2b7"); ax[0, 2].set_xlabel("preceding +1 V hold (s)"); ax[0, 2].set_ylabel(f"{U}"); ax[0, 2].legend(fontsize=7); ax[0, 2].set_title("fast response at -1 V vs preceding hold")
    ax[1, 0].errorbar(swdf.f_Hz, swdf.swing_mean, yerr=swdf.swing_sd, fmt="s", color=SERIES[0], capsize=3, label="square waves (closed)")
    ax[1, 0].plot(last.rate_mV_s / 4000, last.swing, "o", color=SERIES[1], label="CV scans (f = v / 4 V)")
    ax[1, 0].set_xscale("log"); ax[1, 0].set_yscale("log"); ax[1, 0].set_xlabel("f (Hz)"); ax[1, 0].set_ylabel(f"swing ({U})"); ax[1, 0].legend(fontsize=7); ax[1, 0].set_title("swing vs frequency")
    for n, ((k, stp), f) in enumerate(sorted(fits.items())):
        d0, s, A, kk = f["p"]
        ax[1, 1].plot(f["t"] * kk, (f["y"] - d0 - s * f["t"]) / A, color=SERIES[n % 8], lw=0.8, alpha=0.85,
                      label=f"{steps[(steps.block==k)].label.iloc[0].split(' ')[0]} step {stp}: D/L2 {kk*1e3:.1f}e-3 /s, tau {1/(np.pi**2*kk):.0f} s, amp {A:+.0f} {U}, R2 {f['r2']:.2f}")
    tn = np.linspace(0, 3, 200); ax[1, 1].plot(tn, slab(tn, 1.0), color=INK, lw=1.5, label="slab Fickian uptake")
    ax[1, 1].set_xlim(0, 2.5); ax[1, 1].set_ylim(-0.2, 1.3); ax[1, 1].legend(fontsize=6); ax[1, 1].set_xlabel("t x D/L^2"); ax[1, 1].set_title("-1 V step responses vs slab diffusion")
    cb = creep[creep.block >= 0]
    ax[1, 2].bar(range(len(cb)), cb.slope_per_s, color=[SERIES[0] if kd == "CV" else SERIES[1] for kd in cb.kind])
    ax[1, 2].bar([len(cb)], [tail_slope], color=INK)
    ax[1, 2].set_xticks(range(len(cb) + 1)); ax[1, 2].set_xticklabels(list(cb.label) + ["tail"], rotation=75, fontsize=6); ax[1, 2].axhline(0, color="k", lw=0.8)
    ax[1, 2].set_ylabel(f"{U}/s"); ax[1, 2].set_title("linear drift per block (CV blue, steps orange, tail black)")
    fig.tight_layout(); fig.savefig(cfg.out + "square_wave_summary.png"); plt.close(fig)

    open(cfg.out + "summary.txt", "w").write("\n".join(rep))
    return dict(blocks=blocks, cv=cv, steps=steps, swing=swdf, creep=creep, sync=sync, closed=closed, fits=fits, t_sc=t_sc, y_sc=y_sc, unit=U, delta=delta)
