"""Overlay two (or more) runs of the same orientation on the per-sample figure layouts: timeline, CV scan-rate series,
square-wave traces, square-wave summary; plus side-by-side tables. One folder per group:
  results/along_comparisons/    ALONG #2 (11.11), #3 (11.14), #4 (11.16)        [add the next ALONG piece to GROUPS]
  results/against_comparisons/  AGAINST #2 (11.12) vs AGAINST #3 (11.17)         [AGAINST #1 left out: round-1 recipe]
  results/along_vs_against/     all round-2 pieces: ALONG blue, AGAINST orange; pieces of one orientation solid / dashed / dotted in date order
  results/all_pieces/           PPy #2, decell, ALONG #2-#4, AGAINST #2-#3 on one graph, one colour each
  results/tissue_vs_decell/     the same without the film: decell, ALONG #2-#4, AGAINST #2-#3
  results/tissue_vs_decell_raw_data/  the same in raw lever units: displacement in mm, force in mN (no strain / stress normalisation)
Needs the per-sample pickles from run_all_samples.py (with the slim "blocks" traces).
Usage: /opt/miniconda3/bin/python code/compare_pairs.py [group ...]"""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS
from eis_models import MODEL_FOR
from marathon_pipeline import slab, step_model, INK, INK2

BLUE, ORANGE, GREEN, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#7b5cd6"
GROUPS = {   # ids, one colour per run, one line style per run
    "along_comparisons": dict(ids=["along_2", "along_3", "along_4"], colors=[BLUE, ORANGE, GREEN, PURPLE], ls=["-", "-", "-", "-"]),
    # AGAINST #1 (11.04) is left out: polymerised with the round-1 recipe (-40 C, 0.1 mA/cm2, not -30 C / 0.15) and its lever log is spiky (Yitong 2026-11-16)
    "against_comparisons": dict(ids=["against_2", "against_3"], colors=[BLUE, ORANGE], ls=["-", "-"]),
    "along_vs_against": dict(ids=["along_2", "along_3", "along_4", "against_2", "against_3"], colors=[BLUE, BLUE, BLUE, ORANGE, ORANGE], ls=["-", "--", ":", "-", "--"]),
    # added 2026-11-30: the films together and the raw-decell controls together, one colour per piece
    "pure_ppy_comparisons": dict(ids=["pure_ppy_2", "pure_ppy_3", "pure_ppy_4"], colors=[BLUE, ORANGE, GREEN], ls=["-"] * 3),
    "decell_comparisons": dict(ids=["decell_2", "decell_3", "decell_4"], colors=[BLUE, ORANGE, GREEN], ls=["-"] * 3),
    # everything on one graph (Yitong 2026-11-17): PPy #2 (not PPy #1, round-1 film), the decell control, the round-2 ALONG and AGAINST pieces; one colour each
    # by_type (Yitong 2026-11-17): one colour per TYPE (all ALONG blue, all AGAINST orange, decell green, PPy black); the CV figure drops the
    # i-vs-E and half-width panels and shows swing / charge vs scan rate as one point per type with error bars (sd across pieces)
    "all_pieces": dict(ids=["pure_ppy_2", "pure_ppy_3", "pure_ppy_4", "decell_2", "decell_3", "decell_4", "along_2", "along_3", "along_4", "against_2", "against_3"], by_type=True),
    "tissue_vs_decell": dict(ids=["decell_2", "decell_3", "decell_4", "along_2", "along_3", "along_4", "against_2", "against_3"], by_type=True),
    # the same in raw lever units (displacement mm, force mN) instead of strain / stress (Yitong 2026-11-17)
    "tissue_vs_decell_raw_data": dict(ids=["decell_2", "decell_3", "decell_4", "along_2", "along_3", "along_4", "against_2", "against_3"], by_type=True, raw=True),
}
TYPE_COL = {"pure_ppy": "#1a1a19", "decell": GREEN, "along": BLUE, "against": ORANGE}
TYPE_NAME = {"pure_ppy": "pure PPy", "decell": "decell (no PPy)", "along": "ALONG", "against": "AGAINST"}
BY_TYPE = False
PAIR = [BLUE, ORANGE, GREEN, PURPLE, BLUE]; LS = ["-"] * 5          # set per group in group()
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def ylab(runs, mode):
    UN = runs[0]["unit_norm"]
    if runs[0].get("raw"): return f"displacement ({UN})" if mode == "LENGTH" else f"force ({UN})"
    return f"strain ({UN})" if mode == "LENGTH" else f"stress ({UN})"


def to_raw(R, mode):
    """Re-express a loaded run in raw lever units (Yitong 2026-11-17): displacement in mm instead of strain %, force in mN instead of
    stress kPa. Every *_norm column of the swing / CV / step / creep tables and the normalised scope trace are rescaled by
    new_norm / old_norm; the raw columns (um, mN) are untouched."""
    new = 1e-3 if mode == "LENGTH" else 1.0; f = new / R["norm"]
    for key in ("swing", "last", "steps", "creep"):
        d = R[key]
        for c in d.columns:
            if c.endswith("_norm") or "_norm_" in c: d[c] = d[c] * f
    R["yn_sc"] = R["yn_sc"] * f; R["norm"] = new; R["unit_norm"] = "mm" if mode == "LENGTH" else "mN"; R["raw"] = True
    return R


def load(s, m):
    p = RESULTS / s / f"{m}_res.pkl"
    if not p.exists():
        return None
    R = pickle.load(open(p, "rb")); R["norm"] = float(R["meta"]["norm"]); R["unit"], R["unit_norm"] = R["meta"]["unit"], R["meta"]["unit_norm"]; R["S"] = SAMPLES[s]; R["id"] = s
    if len(R["swing"]) == 0: return None                   # CV-only run (PPy #2's abandoned FORCE try): nothing to overlay
    R["name"] = f"{SAMPLES[s]['short']} ({SAMPLES[s]['date'][5:]})"
    R["mas"] = [b for b in R["blocks"] if b["kind"] == "MA"]
    return R


def dims(s):
    S = SAMPLES[s]; return f"{S['L0_mm']} x {S['W_mm']} x {S['T_mm']} mm"


def timeline(runs, mode, out, title):
    YN = ylab(runs, mode) + (", + = longer" if mode == "LENGTH" else ", + = tension")
    fig, ax = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
    for n, R in enumerate(runs):
        c = PAIR[n]; t0 = min(b["t0"] for b in R["blocks"] if b["kind"] in ("CV", "MA"))      # re-zero every run at its first powered block
        for b in R["blocks"]:
            ax[0].plot(b["t"] - t0, b["E"], color=c, lw=0.6, alpha=0.8, ls=LS[n], label=R["name"] if b is R["blocks"][0] else None)
            if b["kind"] != "OCP":
                ax[2].plot(b["t"] - t0, b["i_uA"], color=c, lw=0.5, alpha=0.8, ls=LS[n])
        ax[1].plot(R["t_sc"] - t0, R["yn_sc"], color=c, lw=0.6, alpha=0.85, ls=LS[n], label=f"{R['name']}, {dims(R['id'])}, stamp shift {R['meta']['delta_s']:+.1f} s")
        if n == 0:
            for b in R["blocks"]:
                if b["kind"] == "CV" and b["scan"] > 0:
                    continue
                for a in ax:
                    a.axvline(b["t0"] - t0, color="#c3c2b7", lw=0.5)
                ax[0].text(b["t0"] - t0 + 5, 1.0, b["label"].replace(" s1", ""), fontsize=6, rotation=90, va="top", ha="left", color=INK2)
    ax[0].set_ylabel("applied E (V)"); ax[0].set_title(f"{title}: whole run, {mode}, each run re-zeroed at its first powered block (block labels from {runs[0]['name']})"); ax[0].legend(fontsize=8, loc="lower right")
    allv = np.concatenate([R["yn_sc"] for R in runs]); lo, hi = np.percentile(allv, [0.2, 99.8]); pad = 0.15 * (hi - lo)
    ax[1].set_ylim(lo - pad, hi + pad); ax[1].set_ylabel(YN); ax[1].legend(fontsize=8)
    ax[2].set_yscale("symlog", linthresh=100); ax[2].set_ylabel("current (uA, symlog)"); ax[2].set_xlabel("s since the first powered block")
    fig.tight_layout(); fig.savefig(out / f"{mode}_timeline.png", bbox_inches="tight"); plt.close(fig)


def swing_per_charge(R):
    """per square-wave block: swing (normalised) divided by the cathodic charge per volume of its -1 V steps"""
    st = R["steps"]; qcol = "Q_step_mC" if R.get("raw") else "Q_step_C_per_cm3"       # raw groups: per mC, not per C/cm3
    qb = st[st.E_V < 0].groupby("block")[qcol].apply(lambda q: q.abs().mean())
    d = R["swing"].set_index("block").join(qb.rename("Q")); d = d[d.Q > 0]
    return pd.DataFrame({"f_Hz": d.f_Hz.values, "spq": (d.swing_cycle_norm / d.Q).values})


def slab_fig(runs, mode, out, title):
    """Slab-diffusion (Fickian) fits of every -1 V step, on their own. Top left: responses on the diffusion time scale t D/L^2 against
    the slab curve (fits with R2 >= 0.8). Top right: fitted tau vs hold with a power-law line per type (a single-D slab would be flat).
    Below: the measured responses themselves (chord removed) with their fits dashed, one panel per hold. Colours = group colours."""
    UN = runs[0]["unit_norm"]; YN = ylab(runs, mode)
    ok_runs = [(n, R) for n, R in enumerate(runs) if R["S"].get("has_ppy", True)]        # the decell has no response to fit
    if not ok_runs: return                                           # decell-only group: no PPy, nothing to fit
    holds = sorted({round(float(f["hold"])) for _, R in ok_runs for f in R["fits"].values()})
    nh = len(holds); nrow_h = int(np.ceil(nh / 4))
    fig = plt.figure(figsize=(17, 5.2 + 3.6 * nrow_h)); gs = fig.add_gridspec(1 + nrow_h, 4, height_ratios=[1.3] + [1] * nrow_h)
    aC, aT = fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]); seen = set(); xmax = 0.3; tau_by = {}
    for n, R in ok_runs:
        c = PAIR[n]; key = c if BY_TYPE else n; name = TYPE_NAME[R["S"]["base"]] if BY_TYPE else R["name"]
        for (k, stp), f in sorted(R["fits"].items()):
            if not f.get("ok", f["r2"] >= 0.8):                       # unconstrained (hold too short for its tau, or R2 < 0.8): hollow marker so every hold still appears
                aT.plot([f["hold"]], [1 / (np.pi ** 2 * f["p"][3])], "o", color=c, ms=5, mfc="none", alpha=0.45); continue
            d0, s_, A, kk = f["p"]; xmax = max(xmax, float((f["t"] * kk).max()))
            aC.plot(f["t"] * kk, (f["y"] - d0 - s_ * f["t"]) / A, color=c, lw=0.7, alpha=0.6, ls=LS[n], label=name if key not in seen else None); seen.add(key)
            aT.plot([f["hold"]], [1 / (np.pi ** 2 * kk)], "o", color=c, ms=5, alpha=0.8); tau_by.setdefault(key, (c, name, [], []))[2].append(f["hold"]); tau_by[key][3].append(1 / (np.pi ** 2 * kk))
    tn = np.linspace(0, 3, 300); aC.plot(tn, slab(tn, 1.0), color="0.45", lw=1.1, ls="--", alpha=0.8, label="slab Fickian uptake")
    aC.set_xlim(0, min(1.05 * xmax, 1.0)); aC.set_ylim(-0.1, 1.15); aC.legend(fontsize=7); aC.set_xlabel("t x D/L^2"); aC.set_ylabel("fraction of the fitted amplitude")
    aC.set_title("-1 V step responses on the diffusion time scale vs the slab curve\n(every hold; constrained fits only: R2 >= 0.8 and tau <= hold)", fontsize=9)
    for key, (c, name, hh, tt) in tau_by.items():
        hh, tt = np.array(hh, float), np.array(tt, float)
        if len(hh) >= 3 and len(set(hh)) >= 2:
            b_, a_ = np.polyfit(np.log(hh), np.log(tt), 1); hx = np.array([hh.min(), hh.max()]); aT.plot(hx, np.exp(a_) * hx ** b_, "--", color=c, lw=1.2, label=f"{name}: tau ~ hold^{b_:.2f}")
    aT.set_xscale("log"); aT.set_yscale("log"); aT.set_xlabel("hold (s)"); aT.set_ylabel("fitted tau = L^2 / (pi^2 D) (s)"); aT.legend(fontsize=7)
    aT.set_title("tau vs hold: filled = constrained fits (R2 >= 0.8, tau <= hold); hollow = unconstrained, at the 2 x hold bound;\ndashed = power law through the filled points", fontsize=8.5)
    for j, hold in enumerate(holds):
        a = fig.add_subplot(gs[1 + j // 4, j % 4]); seen = set()
        for n, R in ok_runs:
            c = PAIR[n]; key = c if BY_TYPE else n; name = TYPE_NAME[R["S"]["base"]] if BY_TYPE else R["name"]
            for (k, stp), f in sorted(R["fits"].items()):
                if round(float(f["hold"])) != hold: continue
                d0, s_, A, kk = f["p"]
                a.plot(f["t"], (f["y"] - d0 - s_ * f["t"]) * R["norm"], color=c, lw=0.8, alpha=0.75, label=name if key not in seen else None); seen.add(key)
                a.plot(f["t"], A * slab(f["t"], kk) * R["norm"], color=c, lw=0.9, ls="--", alpha=0.6)
        a.set_title(f"{hold:g} s hold: measured (solid, chord removed) and slab fit (dashed)", fontsize=8); a.set_xlabel("s after the -1 V step"); a.set_ylabel(YN)
        if j == 0: a.legend(fontsize=7)
    fig.suptitle(f"{title}: slab-diffusion fits of the -1 V steps ({mode})", y=1.0); fig.tight_layout(h_pad=2.5); fig.savefig(out / f"{mode}_slab_fits.png"); plt.close(fig)


def slab_fig_50s(runs, mode, out, title, W=50.0):
    """Same layout as slab_fig, but every -1 V step of hold >= W is refitted on its FIRST W seconds only, and that fit is drawn
    extrapolated over the whole hold. The fit window is then the same at every hold, so tau no longer grows with the hold; what the
    measured curve does beyond W s, relative to the dashed extrapolation, is the slow component the single-slab model misses."""
    from scipy.optimize import curve_fit
    UN = runs[0]["unit_norm"]; YN = ylab(runs, mode)
    ok_runs = [(n, R) for n, R in enumerate(runs) if R["S"].get("has_ppy", True)]
    if not ok_runs: return
    refits = []                                                     # (n, R, hold, t_full, y_full, p, r2)
    for n, R in ok_runs:
        for (k, stp), f in sorted(R["fits"].items()):
            if f["hold"] < W: continue
            m = f["t"] <= W; tt, yy = f["t"][m], f["y"][m]; kmin = 1 / (np.pi ** 2 * 2 * W)
            try:                                                  # the same 4-parameter model as the whole-hold fit (the slope term stands in for the slow tail over the window); tau <= 2 W
                p_, _ = curve_fit(step_model, tt, yy, p0=[yy[0], 0.0, yy[-1] - yy[0], max(5e-3, 2 * kmin)], bounds=([-np.inf] * 3 + [kmin], [np.inf] * 3 + [1]), maxfev=20000)
            except RuntimeError:
                continue
            res = yy - step_model(tt, *p_); r2 = 1 - res.var() / yy.var(); tau = 1 / (np.pi ** 2 * p_[3])
            slab_share = abs(p_[2] * slab(np.array([W]), p_[3])[0]) / max(abs(yy[-1] - yy[0]), 1e-12)     # the slab term must carry most of the change in the window (else the slope absorbed it)
            if r2 >= 0.8 and tau <= W and slab_share >= 0.3: refits.append((n, R, f["hold"], f["t"], f["y"], p_, r2))   # 1500 s steps fail this: their first 50 s is nearly linear (rate-limited, not diffusion-like)
    holds = sorted({round(float(h)) for _, _, h, *_ in refits}); nh = len(holds); nrow_h = int(np.ceil(nh / 4))
    fig = plt.figure(figsize=(17, 5.2 + 3.6 * nrow_h)); gs = fig.add_gridspec(1 + nrow_h, 4, height_ratios=[1.3] + [1] * nrow_h)
    aC, aT = fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]); seen = set(); xmax = 0.3; tau_by = {}
    for n, R, hold, t_full, y_full, p_, r2 in refits:
        c = PAIR[n]; key = c if BY_TYPE else n; name = TYPE_NAME[R["S"]["base"]] if BY_TYPE else R["name"]; d0, s_, A, kk = p_
        m = t_full <= W; xmax = max(xmax, float((t_full[m] * kk).max()))
        aC.plot(t_full[m] * kk, (y_full[m] - d0 - s_ * t_full[m]) / A, color=c, lw=0.7, alpha=0.6, ls=LS[n], label=name if key not in seen else None); seen.add(key)
        aT.plot([hold], [1 / (np.pi ** 2 * kk)], "o", color=c, ms=5, alpha=0.8); tau_by.setdefault(key, (c, name, [], []))[2].append(hold); tau_by[key][3].append(1 / (np.pi ** 2 * kk))
    tn = np.linspace(0, 3, 300); aC.plot(tn, slab(tn, 1.0), color="0.45", lw=1.1, ls="--", alpha=0.8, label="slab Fickian uptake")
    aC.set_xlim(0, min(1.05 * xmax, 1.0)); aC.set_ylim(-0.1, 1.15); aC.legend(fontsize=7); aC.set_xlabel("t x D/L^2"); aC.set_ylabel("fraction of the fitted amplitude")
    aC.set_title(f"first {W:g} s of every -1 V step (holds >= {W:g} s) on the diffusion time scale of its {W:g} s fit (R2 >= 0.8, tau <= {W:g} s)", fontsize=9)
    for key, (c, name, hh, tt) in tau_by.items():
        hh, tt = np.array(hh, float), np.array(tt, float)
        if len(hh) >= 3 and len(set(hh)) >= 2:
            b_, a_ = np.polyfit(np.log(hh), np.log(tt), 1); hx = np.array([hh.min(), hh.max()]); aT.plot(hx, np.exp(a_) * hx ** b_, "--", color=c, lw=1.2, label=f"{name}: tau ~ hold^{b_:.2f}")
    aT.set_xscale("log"); aT.set_yscale("log"); aT.set_xlabel("hold (s)"); aT.set_ylabel("tau from the first 50 s (s)"); aT.legend(fontsize=7)
    aT.set_title(f"tau fitted on the first {W:g} s only, vs hold: the same window at every hold (compare the whole-hold fits in the previous figure)", fontsize=8.5)
    for j, hold in enumerate(holds):
        a = fig.add_subplot(gs[1 + j // 4, j % 4]); seen = set()
        for n, R, h, t_full, y_full, p_, r2 in refits:
            if round(float(h)) != hold: continue
            c = PAIR[n]; key = c if BY_TYPE else n; name = TYPE_NAME[R["S"]["base"]] if BY_TYPE else R["name"]; d0, s_, A, kk = p_
            mx = t_full <= 4 * W                                  # show at most 4 windows (200 s) of each hold: beyond that the linear slope term means nothing
            a.plot(t_full[mx], (y_full[mx] - d0) * R["norm"], color=c, lw=0.8, alpha=0.75, label=name if key not in seen else None); seen.add(key)
            a.plot(t_full[mx], (s_ * t_full[mx] + A * slab(t_full[mx], kk)) * R["norm"], color=c, lw=0.9, ls="--", alpha=0.6)
        a.axvline(W, color="0.5", lw=0.8, ls=":"); a.set_title(f"{hold:g} s hold, first {min(hold, 4 * W):g} s: measured (solid) vs the {W:g} s-window fit extrapolated (dashed)", fontsize=8); a.set_xlabel("s after the -1 V step"); a.set_ylabel(YN)
        if j == 0: a.legend(fontsize=7)
    fig.suptitle(f"{title}: slab fits on the first {W:g} s of each -1 V step ({mode}); the gap between solid and dashed beyond the dotted line is the slow component", y=1.0)
    fig.tight_layout(h_pad=2.5); fig.savefig(out / f"{mode}_slab_fits_first50s.png"); plt.close(fig)


def types_of(runs):
    """ordered list of (type, [run indices]) for the by_type groups"""
    out = {}
    for n, R in enumerate(runs): out.setdefault(R["S"]["base"], []).append(n)
    return list(out.items())


def agg(series_by_run, xkey, ykey, xround=4):
    """mean / sd / n of y at each x across runs (x matched after rounding); returns a DataFrame x, mean, sd, n"""
    d = pd.concat([pd.DataFrame({"x": np.round(t[xkey].values.astype(float), xround), "y": t[ykey].values.astype(float)}) for t in series_by_run if t is not None and len(t)], ignore_index=True)
    d = d.dropna().sort_values("x").reset_index(drop=True)
    if len(d):      # the real hold wanders by < 1 % between runs (9.995 vs 10 s): x within 2 % is the same protocol step, otherwise its mean splits in two
        grp = (d.x / d.x.shift() > 1.02).cumsum(); d["x"] = d.groupby(grp).x.transform("median")
    g = d.groupby("x").y; return pd.DataFrame({"mean": g.mean(), "sd": g.std(ddof=1), "n": g.size()}).reset_index()


def type_label(typ, idx, runs):
    return f"{TYPE_NAME[typ]} (n = {len(idx)}: " + ", ".join(runs[n]["S"]["short"] for n in idx) + ")" if len(idx) > 1 else f"{TYPE_NAME[typ]} ({runs[idx[0]]['S']['short']})"


def cv_fig_by_type(runs, mode, out, title):
    """CV scan-rate figure for the by_type groups: swing and cathodic charge vs scan rate, one point per TYPE with sd error bars
    (faint markers = the individual pieces), then the mechanical loop per rate with every piece drawn in its type colour."""
    UN = runs[0]["unit_norm"]; YN = ylab(runs, mode)
    rates_all = sorted(set(np.round(r, 2) for R in runs for r in R["last"].rate_mV_s))[:8]
    # layout (Yitong 2026-11-17): row 1 = swing vs scan rate alone (the charge-vs-rate panel was dropped the same evening); rows 2-3 = the loops, four per row
    nloop_rows = int(np.ceil(len(rates_all) / 4)); fig = plt.figure(figsize=(16, 4.6 + 4 * nloop_rows))
    gs = fig.add_gridspec(1 + nloop_rows, 4, height_ratios=[0.95] + [1] * nloop_rows); slot = [0]
    def nxt():
        a = fig.add_subplot(gs[1 + slot[0] // 4, slot[0] % 4]); slot[0] += 1; return a
    aS = fig.add_subplot(gs[0, 1:3])
    for typ, idx in types_of(runs):
        c = TYPE_COL[typ]; lab = type_label(typ, idx, runs)
        for n in idx:
            L = runs[n]["last"]; aS.loglog(L.rate_mV_s, L.swing_norm, "o", color=c, ms=3, alpha=0.3)
        A = agg([runs[n]["last"] for n in idx], "rate_mV_s", "swing_norm")
        aS.errorbar(A.x, A["mean"], yerr=A.sd.fillna(0), fmt="s-", color=c, ms=6, capsize=3, lw=1.2, label=lab)
    aS.set_xlim(min(rates_all) / 1.5, max(rates_all) * 1.5); aS.margins(y=0.08)
    aS.set_xscale("log"); aS.set_yscale("log"); aS.set_xlabel("scan rate (mV/s)"); aS.set_ylabel(f"swing ({UN}), last scan of each rate"); aS.set_title("swing vs scan rate: mean per type, error bars = sd across pieces", fontsize=9); aS.legend(fontsize=7)
    for j, rate in enumerate(rates_all):
        a = nxt(); seen = set()
        for typ, idx in types_of(runs):
            for n in idx:
                R = runs[n]; L = R["last"]; m = np.isclose(L.rate_mV_s, rate)
                if not m.any(): continue
                r = L[m].iloc[0]; c = R["cv_curves"][int(r.block)]
                a.plot(c["Es"], c["y"] * R["norm"], color=TYPE_COL[typ], lw=0.9, alpha=0.85, label=TYPE_NAME[typ] if typ not in seen else None); seen.add(typ)
        a.invert_xaxis(); a.set_title(f"{rate:g} mV/s: {YN} vs E, every piece in its type colour", fontsize=7.5); a.set_xlabel("E (V)  (+1 V at left)"); a.set_ylabel(f"{YN}, ends stitched")
        if j == 0: a.legend(fontsize=7)
    fig.suptitle(f"{title}: CV scan-rate series ({mode}); colours by type", y=1.0)
    fig.tight_layout(); fig.savefig(out / f"{mode}_cv_scan_rate.png", bbox_inches="tight"); plt.close(fig)


def sw_summary_by_type(runs, mode, out, title):
    """square-wave summary for the by_type groups: every panel one point per TYPE with sd error bars (faint = pieces)."""
    UN = runs[0]["unit_norm"]
    fig, ax = plt.subplots(2, 3, figsize=(17, 10.5))
    for typ, idx in types_of(runs):
        c = TYPE_COL[typ]; lab = type_label(typ, idx, runs); R0 = runs[idx[0]]
        sts = [runs[n]["steps"][runs[n]["steps"].step > 0] for n in idx]
        for sgn, mk, lab2 in [(1, "o", "+1 V"), (-1, "s", "-1 V")]:       # signed charge (mC) and current: +1 V above zero, -1 V below
            s_ = [t[t.E_V == sgn] for t in sts]
            A = agg(s_, "hold_s", "Q_step_mC")
            if len(A): ax[0, 0].errorbar(A.x, A["mean"], yerr=A.sd.fillna(0), fmt=mk, color=c, ms=6, mfc=c if sgn > 0 else "none", capsize=3, label=f"{lab} Q at {lab2}")
            A = agg(s_, "hold_s", "i_plateau_uA")
            if len(A): ax[0, 1].errorbar(A.x, A["mean"], yerr=A.sd.fillna(0), fmt=mk, color=c, ms=6, mfc=c if sgn > 0 else "none", capsize=3, label=f"{lab} plateau i at {lab2}")
        neg = [t[t.E_V < 0] for t in sts]
        A = agg(neg, "preceding_hold_s", "fast_response_60s_norm"); ax[0, 2].errorbar(A.x, A["mean"], yerr=A.sd.fillna(0), fmt="o", color=c, ms=6, capsize=3, label=f"{lab}: response within 60 s of the -1 V step")
        A = agg([swing_per_charge(runs[n]) for n in idx], "f_Hz", "spq", 6)
        if len(A): ax[1, 1].errorbar(A.x, A["mean"], yerr=A.sd.fillna(0), fmt="s-", color=c, ms=6, capsize=3, label=lab)
        sws = [runs[n]["swing"] for n in idx]; A = agg(sws, "f_Hz", "swing_cycle_norm", 6)
        for n in idx: ax[1, 0].plot(runs[n]["swing"].f_Hz, runs[n]["swing"].swing_cycle_norm, "s", color=c, ms=3, alpha=0.3)
        ax[1, 0].errorbar(A.x, A["mean"], yerr=A.sd.fillna(0), fmt="s-", color=c, ms=6, capsize=3, label=f"{lab} square waves")
    for a_ in (ax[0, 0], ax[0, 1]): a_.set_xscale("log"); a_.axhline(0, color="k", lw=0.6)
    ax[0, 0].set_yscale("symlog", linthresh=10); ax[0, 0].set_xlabel("hold (s)"); ax[0, 0].set_ylabel("mC per step (signed, symlog)"); ax[0, 0].legend(fontsize=6); ax[0, 0].set_title("charge per step (filled +1 V, open -1 V); mean per type +- sd", fontsize=10)
    ax[0, 1].set_xlabel("hold (s)"); ax[0, 1].set_ylabel("uA (signed)"); ax[0, 1].legend(fontsize=6); ax[0, 1].set_title("plateau current, last 10 % of each hold; mean per type +- sd", fontsize=10)
    ax[0, 2].set_xscale("log"); ax[0, 2].axhline(0, color="#c3c2b7"); ax[0, 2].set_xlabel("preceding +1 V hold (s)"); ax[0, 2].set_ylabel(UN); ax[0, 2].legend(fontsize=6); ax[0, 2].set_title("fast response at -1 V vs preceding hold; mean per type +- sd", fontsize=10)
    ax[1, 0].set_xscale("log"); ax[1, 0].set_yscale("log"); ax[1, 0].set_xlabel("f (Hz)"); ax[1, 0].set_ylabel(f"swing ({UN})"); ax[1, 0].legend(fontsize=6); ax[1, 0].set_title("square-wave swing vs frequency; mean per type +- sd (faint = pieces)", fontsize=10)
    ax[1, 1].set_xscale("log"); ax[1, 1].set_yscale("log"); ax[1, 1].set_xlabel("f (Hz)"); ax[1, 1].set_ylabel(f"{UN} per " + ("mC" if runs[0].get("raw") else "C/cm3")); ax[1, 1].legend(fontsize=6); ax[1, 1].set_title("swing per cathodic charge" + ("" if runs[0].get("raw") else " per volume") + " vs frequency; mean per type +- sd", fontsize=10)
    labs = list(runs[0]["creep"].label)
    for R in runs[1:]: labs += [l for l in R["creep"].label if l not in labs]
    T = types_of(runs); w = 0.8 / len(T)
    for ti, (typ, idx) in enumerate(T):
        crs = [runs[n]["creep"].drop_duplicates("label", keep="last").set_index("label") for n in idx]
        vals = np.array([[cr.slope_norm_per_h.get(l, np.nan) for l in labs] for cr in crs], dtype=float)
        mean = np.nanmean(vals, axis=0); sd = np.nanstd(vals, axis=0, ddof=1) if len(idx) > 1 else np.zeros(len(labs))
        ax[1, 2].bar([i + (ti - (len(T) - 1) / 2) * w for i in range(len(labs))], mean, yerr=np.nan_to_num(sd), width=w, color=TYPE_COL[typ], edgecolor="white", capsize=2, error_kw=dict(lw=0.6), label=type_label(typ, idx, runs))
    ax[1, 2].set_xticks(range(len(labs))); ax[1, 2].set_xticklabels([l[:22] for l in labs], rotation=75, fontsize=6); ax[1, 2].axhline(0, color="k", lw=0.8)
    ax[1, 2].set_ylabel(f"{UN}/h"); ax[1, 2].set_title("linear drift per segment; mean per type +- sd", fontsize=10); ax[1, 2].legend(fontsize=7)
    fig.suptitle(f"{title}\nsquare-wave summary ({mode}); one point per type, error bars = sd across pieces", y=1.0)
    fig.tight_layout(h_pad=3.0, w_pad=2.5); fig.savefig(out / f"{mode}_square_wave_summary.png", bbox_inches="tight"); plt.close(fig)


def cv_fig(runs, mode, out, title):
    if BY_TYPE: return cv_fig_by_type(runs, mode, out, title)
    U, UN = runs[0]["unit"], runs[0]["unit_norm"]; YN = ylab(runs, mode)
    rates_all = sorted(set(np.round(r, 2) for R in runs for r in R["last"].rate_mV_s))
    nslots = len(runs) + 2 + len(rates_all[:8]); nrows = int(np.ceil(nslots / 4))
    fig = plt.figure(figsize=(16, 4 * nrows)); gs = fig.add_gridspec(nrows, 4); slot = [0]
    def nxt():
        a = fig.add_subplot(gs[slot[0] // 4, slot[0] % 4]); slot[0] += 1; return a
    ramp = plt.cm.viridis(np.linspace(0.05, 0.95, len(rates_all)))
    lims = [0, 0]; axes_iv = []
    for n, R in enumerate(runs):
        a = nxt(); axes_iv.append(a)
        for k in R["last"].block:
            c = R["cv_curves"][k]; r = R["last"][R["last"].block == k].iloc[0]; j = rates_all.index(round(r.rate_mV_s, 2))
            a.plot(c["E"], c["i"], color=ramp[j], lw=0.9, label=f"{r.rate_mV_s:g} mV/s"); lims = [min(lims[0], c["i"].min()), max(lims[1], c["i"].max())]
        a.set_title(f"{R['name']}: i vs E, last scan of each rate (-1 V at left)", fontsize=9); a.set_xlabel("E (V)"); a.set_ylabel("i (uA)"); a.legend(fontsize=6, ncol=2)
    for a in axes_iv:
        a.set_ylim(lims[0] * 1.05, lims[1] * 1.05)
    aH = nxt(); aS = nxt()
    for n, R in enumerate(runs):
        for k in R["last"].block:
            c = R["cv_curves"][k]; r = R["last"][R["last"].block == k].iloc[0]
            aH.plot(c["EG"], c["half"], color=PAIR[n], lw=0.8, ls=LS[n], alpha=0.3 + 0.7 * (1 - rates_all.index(round(r.rate_mV_s, 2)) / len(rates_all)), label=R["name"] if r.rate_mV_s == R["last"].rate_mV_s.min() else None)
        L = R["last"].sort_values("rate_mV_s")
        aS.loglog(L.rate_mV_s, L.swing_norm, "o", ls=LS[n], color=PAIR[n], ms=5, label=f"{R['name']} swing ({UN}), slope {R['meta']['b_sw']:.2f}")
        if np.isfinite(L.Q_cath_C_per_cm3).any():
            aS.loglog(L.rate_mV_s, L.Q_cath_C_per_cm3, "D--", color=PAIR[n], ms=4, mfc="none", label=f"cathodic charge (C/cm3), slope {R['meta']['b_qc']:.2f}")
            aS.loglog(L.rate_mV_s, L.half_width_uA_mean, "s:", color=PAIR[n], ms=4, mfc="none", label=f"half-width (uA), b = {R['meta']['b_half']:.2f}")
    aH.set_title("loop half-width (i_a - i_c)/2, darker = slower scan", fontsize=9); aH.set_xlabel("E (V)"); aH.set_ylabel("uA"); aH.legend(fontsize=7)
    aS.set_title("vs scan rate (solid swing, dashed charge, dotted half-width)", fontsize=9); aS.set_xlabel("scan rate (mV/s)"); aS.legend(fontsize=6)
    # rows 1-2: mechanical loop per rate, runs overlaid
    for j, rate in enumerate(rates_all[:8]):
        a = nxt(); ttl = []
        for n, R in enumerate(runs):
            L = R["last"]; m = np.isclose(L.rate_mV_s, rate)
            if not m.any():
                continue
            r = L[m].iloc[0]; c = R["cv_curves"][int(r.block)]
            a.plot(c["Es"], c["y"] * R["norm"], color=PAIR[n], lw=0.9, ls=LS[n], label=R["name"])
            a.plot([r.E_at_min_V], [c["y"].min() * R["norm"]], "v", color=PAIR[n], ms=5); a.plot([r.E_at_max_V], [c["y"].max() * R["norm"]], "^", color=PAIR[n], ms=5)
            ttl.append(f"{R['S']['short']} {r.swing_norm:.3g} {UN}")
        a.invert_xaxis(); a.set_title(f"{rate:g} mV/s: swing " + " | ".join(ttl) if len(runs) <= 2 else f"{rate:g} mV/s\n" + " | ".join(ttl), fontsize=7 if len(runs) <= 2 else 6.5); a.set_xlabel("E (V)  (+1 V at left)"); a.set_ylabel(f"{YN}, ends stitched")
        if j == 0: a.legend(fontsize=7)
    fig.suptitle(f"{title}: CV scan-rate series ({mode})" + ("; " + "; ".join(f"{R['name']} {dims(R['id'])}" for R in runs) if len(runs) <= 2 else ""), y=1.0)
    fig.tight_layout(); fig.savefig(out / f"{mode}_cv_scan_rate.png", bbox_inches="tight"); plt.close(fig)


def sw_traces(runs, mode, out, title):
    UN = runs[0]["unit_norm"]
    fs = []                                                     # one row per frequency, matched with a 2 % tolerance (0.05 vs 0.0500001 Hz used to give two rows)
    for f in sorted((float(f) for R in runs for f in R["swing"].f_Hz), reverse=True):
        if not any(abs(f - g) <= 0.02 * g for g in fs): fs.append(f)
    fig, ax = plt.subplots(len(fs), 2, figsize=(16, 2.9 * len(fs)), gridspec_kw=dict(width_ratios=[3, 1.2]))
    for r_, f in enumerate(fs):
        a, a2 = ax[r_, 0], ax[r_, 1]; ttl = []; shaded = False
        for n, R in enumerate(runs):
            sw = R["swing"][np.isclose(R["swing"].f_Hz, f, rtol=1e-2)]
            if not len(sw):
                continue
            k = int(sw.block.iloc[0]); c = R["closed"][k]; b = [x for x in R["mas"] if x["k"] == k][0]; swr = sw.iloc[0]
            a.plot(c["t"], c["ypw_u"] * R["norm"], color=PAIR[n], lw=0.8, alpha=0.9, ls=LS[n], label=f"{R['name']}: chord per cycle, raw (unsmoothed)")
            if not shaded:
                for e, sgn in zip(b["edges"], b["sign"]):
                    a.axvspan(e, e + b["half_s"], color="#eda100" if sgn > 0 else "#1baf7a", alpha=0.08)
                shaded = True
            a2.plot(b["x"], b["i_uA"], color=PAIR[n], lw=0.6, alpha=0.85, ls=LS[n])
            ttl.append(f"{R['S']['short']} swing {swr.swing_cycle_norm:.3g} {UN} (wave {swr.swing_wave_norm:.3g}, ends {swr.swing_ends_norm:.3g}), line removed {swr.creep_removed_norm_per_h:+.3g} {UN}/h" if len(runs) <= 2
                       else f"{R['S']['short']} {swr.swing_cycle_norm:.3g} {UN}")
        a.set_title(f"{sw.label.iloc[0] if len(sw) else str(f)} :: " + "  |  ".join(ttl), fontsize=7.5); a.set_ylabel(UN)
        if r_ == 0: a.legend(fontsize=6, loc="lower right")
        a2.set_yscale("symlog", linthresh=100); a2.set_title("current (uA, symlog)", fontsize=8)
    ax[-1, 0].set_xlabel("time in block (s)"); ax[-1, 1].set_xlabel("time in block (s)")
    fig.suptitle(f"{title}: square waves, {mode}, raw lever signal after the per-cycle chord (yellow +1 V, green -1 V)", y=0.995); fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out / f"{mode}_square_wave_traces.png", bbox_inches="tight"); plt.close(fig)


def sw_summary(runs, mode, out, title):
    if BY_TYPE: return sw_summary_by_type(runs, mode, out, title)
    UN = runs[0]["unit_norm"]
    fig, ax = plt.subplots(2, 3, figsize=(17, 10.5))
    for n, R in enumerate(runs):
        c = PAIR[n]; st = R["steps"][R["steps"].step > 0]; sw = R["swing"].sort_values("f_Hz"); L = R["last"].sort_values("rate_mV_s")
        for sgn, mk, lab in [(1, "o", "+1 V"), (-1, "s", "-1 V")]:       # signed charge (mC) and current: +1 V above zero, -1 V below
            s_ = st[st.E_V == sgn]
            ax[0, 0].plot(s_.hold_s, s_.Q_step_mC, mk, color=c, ms=5, mfc=c if sgn > 0 else "none", label=f"{R['name']} Q at {lab}")
            ax[0, 1].plot(s_.hold_s, s_.i_plateau_uA, mk, color=c, ms=5, mfc=c if sgn > 0 else "none", label=f"{R['name']} plateau i at {lab}")
        neg = st[st.E_V < 0]
        ax[0, 2].semilogx(neg.preceding_hold_s, neg.fast_response_60s_norm, "o", color=c, ms=6, label=f"{R['name']}: response within 60 s of the -1 V step")
        ax[1, 0].errorbar(sw.f_Hz, sw.swing_cycle_norm, yerr=sw.swing_cycle_sd * R["norm"], fmt="s", ls=LS[n], color=c, capsize=3, label=f"{R['name']} square waves (chord per cycle)")
        ax[1, 0].plot(sw.f_Hz, sw.swing_wave_norm, "d", mfc="none", color=c, ms=6, label=f"{R['S']['short']} cycle-averaged waveform")
        spq = swing_per_charge(R); ax[1, 1].loglog(spq.f_Hz, spq.spq, "s", ls=LS[n], color=c, ms=5, label=R["name"])
    for a_ in (ax[0, 0], ax[0, 1]): a_.set_xscale("log"); a_.axhline(0, color="k", lw=0.6)
    ax[0, 0].set_yscale("symlog", linthresh=10); ax[0, 0].set_xlabel("hold (s)"); ax[0, 0].set_ylabel("mC per step (signed, symlog)"); ax[0, 0].legend(fontsize=6); ax[0, 0].set_title("charge per step (filled +1 V, open -1 V)", fontsize=10)
    ax[0, 1].set_xlabel("hold (s)"); ax[0, 1].set_ylabel("uA (signed)"); ax[0, 1].legend(fontsize=6); ax[0, 1].set_title("plateau current, last 10 % of each hold", fontsize=10)
    ax[0, 2].axhline(0, color="#c3c2b7"); ax[0, 2].set_xlabel("preceding +1 V hold (s)"); ax[0, 2].set_ylabel(UN); ax[0, 2].legend(fontsize=6); ax[0, 2].set_title("fast response at -1 V vs preceding hold")
    ax[1, 0].set_xscale("log"); ax[1, 0].set_yscale("log"); ax[1, 0].set_xlabel("f (Hz)"); ax[1, 0].set_ylabel(f"swing ({UN})"); ax[1, 0].legend(fontsize=6); ax[1, 0].set_title("square-wave swing vs frequency", fontsize=10)
    ax[1, 1].set_xlabel("f (Hz)"); ax[1, 1].set_ylabel(f"{UN} per " + ("mC" if runs[0].get("raw") else "C/cm3")); ax[1, 1].legend(fontsize=6); ax[1, 1].set_title("swing per cathodic charge" + ("" if runs[0].get("raw") else " per volume") + " vs frequency", fontsize=10)
    # drift bars: segments matched by label, one bar per run
    labs = list(runs[0]["creep"].label)
    for R in runs[1:]:
        labs += [l for l in R["creep"].label if l not in labs]
    w = 0.8 / len(runs)
    for n, R in enumerate(runs):
        cr = R["creep"].drop_duplicates("label", keep="last").set_index("label")     # a label can repeat (AGAINST #3 LENGTH: two OCP segments at the start)
        ax[1, 2].bar([i + (n - (len(runs) - 1) / 2) * w for i in range(len(labs))], [cr.slope_norm_per_h.get(l, np.nan) for l in labs], width=w, color=PAIR[n], hatch={"--": "//", ":": ".."}.get(LS[n]), edgecolor="white", label=R["name"])
    ax[1, 2].set_xticks(range(len(labs))); ax[1, 2].set_xticklabels([l[:22] for l in labs], rotation=75, fontsize=6); ax[1, 2].axhline(0, color="k", lw=0.8)
    ax[1, 2].set_ylabel(f"{UN}/h"); ax[1, 2].set_title("linear drift per segment", fontsize=10); ax[1, 2].legend(fontsize=7)
    fig.suptitle(f"{title}: square-wave summary ({mode})" + ("; " + "; ".join(f"{R['name']} {dims(R['id'])}" for R in runs) if len(runs) <= 2 else ""), y=1.0)
    fig.tight_layout(h_pad=3.0, w_pad=2.5); fig.savefig(out / f"{mode}_square_wave_summary.png", bbox_inches="tight"); plt.close(fig)


EIS = pd.read_csv(RESULTS / "eis" / "eis_spectra.csv") if (RESULTS / "eis" / "eis_spectra.csv").exists() else None
EFIT = pd.read_csv(RESULTS / "eis" / "eis_fits.csv") if (RESULTS / "eis" / "eis_fits.csv").exists() else None


def wetted_area_cm2(sid):
    """Whole piece wetted (Yitong 2026-11-16): both faces plus the four edges, from the registered L0 x W x T."""
    S = SAMPLES[sid]; L, W, T = S["L0_mm"], S["W_mm"], S["T_mm"]
    return (2 * L * W + 2 * T * (L + W)) * 1e-2


def eis_fig(ids, out, title, area_norm=False):
    """Raw Nyquist and Bode, before vs after the actuation day, for every piece in the group. Colour = piece (group colours);
    before = solid line, filled marker; after = dashed, open marker. Only the before and after spectra are drawn."""
    if EIS is None:
        return []
    e = EIS[EIS["sample"].isin(ids) & EIS.stage.isin(["before", "after", "after (2nd sweep)"])].copy()
    if e.empty:
        return ["EIS: no spectra for this group"]
    if area_norm:
        e["A_cm2"] = e["sample"].map(wetted_area_cm2)
        for c in ("Z_ohm", "Zre_ohm", "Zim_ohm"):
            e[c] = e[c] * e["A_cm2"]
        e.to_csv(out / "EIS_spectra_area_normalised.csv", index=False); U = "ohm cm2"; suffix = "_area_normalised"
    else:
        e.to_csv(out / "EIS_spectra.csv", index=False); U = "ohm"; suffix = ""
    fig, ax = plt.subplots(2, 2, figsize=(15, 11)); aN, aZ, aB, aP = ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]
    rows = []; mk = ["o", "s", "D", "^"]
    for n, sid in enumerate(ids):
        S = SAMPLES[sid]; name = f"{S['short']} ({S['date'][5:]})"; col = PAIR[n]
        same_col = [m for m in range(len(ids)) if PAIR[m] == col]; m_ = mk[same_col.index(n)] if len(same_col) > 1 else "o"
        for st in ("before", "after", "after (2nd sweep)"):   # the extra 'before (no bottom clamp)' spectrum of AGAINST #1 is left out; the 2nd after sweep (ALONG #4, AGAINST #3) is dotted
            t = e[(e["sample"] == sid) & (e.stage == st)].sort_values("f_Hz", ascending=False)
            if t.empty:
                continue
            ls_, mfc = ("-", col) if st == "before" else ("--", "white") if st == "after" else (":", "none")
            lab = f"{name} {st}"
            kw = dict(color=col, ls=ls_, marker=m_, ms=3.5, mfc=mfc, mec=col, lw=1.1, label=lab)
            fitrow = EFIT[(EFIT["sample"] == sid) & (EFIT.stage == st) & (EFIT.model == MODEL_FOR(st))] if EFIT is not None else None
            fmin_ok = float(fitrow.f_min_Hz.iloc[0]) if fitrow is not None and len(fitrow) else 0.0
            ok = t.f_Hz >= fmin_ok; tb = t[~ok]
            aN.plot(t.Zre_ohm[ok], t.Zim_ohm[ok], **kw); aZ.plot(t.Zre_ohm[ok], t.Zim_ohm[ok], **kw)
            aB.loglog(t.f_Hz[ok], t.Z_ohm[ok], **kw); aP.semilogx(t.f_Hz[ok], t.negphase_deg[ok], **kw)
            if len(tb):                                                    # drifted low-frequency points: faint, no line
                kx = dict(color=col, ls="none", marker="x", ms=3, alpha=0.35, label=f"{name} {st}: drifted points (f < {fmin_ok:g} Hz), not fitted")
                aN.plot(tb.Zre_ohm, tb.Zim_ohm, **kx); aB.loglog(tb.f_Hz, tb.Z_ohm, **kx); aP.semilogx(tb.f_Hz, tb.negphase_deg, **kx)
            hf, lf = t.iloc[0], t.iloc[-1]
            fit = EFIT[(EFIT["sample"] == sid) & (EFIT.stage == st) & (EFIT.model == MODEL_FOR(st))] if EFIT is not None else None
            rows.append(dict(piece=name, stage=st, **({"A_cm2": round(wetted_area_cm2(sid), 3)} if area_norm else {}), f_min_used_Hz=fmin_ok, Zre_50kHz_ohm=hf.Zre_ohm, Zre_min_ohm=t.Zre_ohm.min(), Zre_10mHz_ohm=lf.Zre_ohm, negZim_10mHz_ohm=lf.Zim_ohm, Z_10mHz_ohm=lf.Z_ohm,
                             phase_10mHz_deg=lf.negphase_deg, Rs_fit_ohm=(fit.Rs.iloc[0] + (fit.R1.iloc[0] if MODEL_FOR(st) == "HF+R-Wo" else 0) if fit is not None and len(fit) else np.nan), Rct_fit_ohm=(fit.Rct.iloc[0] if fit is not None and len(fit) else np.nan)))
    for a in (aN, aZ):
        a.set_xlabel(f"Z' ({U})"); a.set_ylabel(f"-Z'' ({U})")
    aN.set_title(("Nyquist, raw" if not area_norm else "Nyquist, Z x wetted area (both faces + edges)") + ", 50 kHz -> 10 mHz (before solid/filled, after dashed/open, 2nd after sweep dotted)", fontsize=9); aN.axis("equal"); aN.legend(fontsize=7)
    r = pd.DataFrame(rows); x0 = r.Zre_min_ohm.min(); span = (r.Zre_10mHz_ohm.max() - x0) * 0.4; aZ.set_xlim(x0 - 0.05 * span, x0 + span); aZ.set_ylim(-0.03 * span, 0.75 * span)
    aZ.set_title(f"high-frequency end, same data (first {span:.0f} {U} of Z')", fontsize=9)
    aB.set_xlabel("f (Hz)"); aB.set_ylabel(f"|Z| ({U})"); aB.set_title("Bode magnitude", fontsize=9); aB.legend(fontsize=7)
    aP.set_xlabel("f (Hz)"); aP.set_ylabel("-phase (deg)"); aP.set_title("Bode phase", fontsize=9)
    for a in ax.flat: a.grid(alpha=0.3)
    fig.suptitle(f"{title}: EIS before and after the actuation day (10 mV amplitude, 67 points)" + (", multiplied by each piece's wetted area 2LW + 2T(L+W)" if area_norm else ""), fontsize=11)
    fig.tight_layout(); fig.savefig(out / f"EIS_before_after{suffix}.png"); plt.close(fig)
    if area_norm:
        r = r.drop(columns=["Rs_fit_ohm", "Rct_fit_ohm"]).rename(columns=lambda c: c.replace("_ohm", "_ohm_cm2"))
        r["C_10mHz_F_per_cm3"] = [1 / (2 * np.pi * 0.01 * (row.negZim_10mHz_ohm_cm2 / row.A_cm2)) / (SAMPLES[ids[[f"{SAMPLES[i]['short']} ({SAMPLES[i]['date'][5:]})" for i in ids].index(row.piece)]]["L0_mm"] * SAMPLES[ids[[f"{SAMPLES[i]['short']} ({SAMPLES[i]['date'][5:]})" for i in ids].index(row.piece)]]["W_mm"] * SAMPLES[ids[[f"{SAMPLES[i]['short']} ({SAMPLES[i]['date'][5:]})" for i in ids].index(row.piece)]]["T_mm"] * 1e-3) for row in r.itertuples()]
        r.to_csv(out / "EIS_table_area_normalised.csv", index=False)
        return ["EIS x wetted area (ohm cm2; A = 2LW + 2T(L+W) from the registered dims); C at 10 mHz from -Z'' per volume (F/cm3)", r.round(2).to_string(index=False), ""]
    r.to_csv(out / "EIS_table.csv", index=False)
    return ["EIS (raw): Z' at 50 kHz = series resistance Rs; Z' and -Z'' at 10 mHz; fit Rs (one arc before; Rs + R1 two arcs after) / Rct from results/eis/eis_fits.csv", r.round(1).to_string(index=False), ""]


def tables(runs, mode, out):
    UN = runs[0]["unit_norm"]
    sw = pd.concat([R["swing"].assign(run=R["name"])[["run", "label", "f_Hz", "half_s", "n_cycles", "swing_cycle_norm", "swing_wave_norm", "swing_ends_norm", "Q_neg_C_per_cm3", "swing_norm_per_QV", "creep_removed_norm_per_h"]] for R in runs])
    sw.to_csv(out / f"{mode}_square_wave_swing.csv", index=False)
    cv = pd.concat([R["last"].assign(run=R["name"])[["run", "label", "rate_mV_s", "swing_norm", "Q_cath_C_per_cm3", "half_width_uA_mean", "i_peak_A_per_cm3", "E_at_max_V", "E_at_min_V"]] for R in runs])
    cv.to_csv(out / f"{mode}_cv_scan_rate.csv", index=False)
    names = [R["name"] for R in runs]
    piv = sw.pivot(index="label", columns="run", values="swing_cycle_norm").reindex(runs[0]["swing"].label)[names]
    pq = sw.pivot(index="label", columns="run", values="Q_neg_C_per_cm3").reindex(runs[0]["swing"].label)[names]
    pc = cv.pivot(index="rate_mV_s", columns="run", values="swing_norm")[names]
    lines = [f"{mode}: swing per square-wave block ({UN}), chord per cycle", piv.round(4).to_string(), "", f"{mode}: cathodic charge per -1 V step (C/cm3)", pq.round(1).to_string(), "",
             f"{mode}: CV swing ({UN}) by scan rate (last scan)", pc.round(4).to_string(), ""]
    if len(runs) == 2 and np.isfinite(piv.iloc[:, 1]).any():
        lines.append(f"ratio {runs[1]['name']} / {runs[0]['name']}: swing " + ", ".join(f"{l}: {v:.2f}" for l, v in (piv.iloc[:, 1] / piv.iloc[:, 0]).items()))
        lines.append(f"ratio of cathodic charge: " + ", ".join(f"{l}: {v:.2f}" for l, v in (pq.iloc[:, 1] / pq.iloc[:, 0]).items()))
    return lines


def group(name, spec):
    global PAIR, LS, BY_TYPE
    ids = spec["ids"]; BY_TYPE = spec.get("by_type", False)
    COL_ID = dict(zip(ids, [TYPE_COL[SAMPLES[s]["base"]] for s in ids] if BY_TYPE else spec["colors"])); LS_ID = dict(zip(ids, ["-"] * len(ids) if BY_TYPE else spec["ls"]))
    PAIR = [COL_ID[s] for s in ids]; LS = [LS_ID[s] for s in ids]
    out = RESULTS / name; out.mkdir(exist_ok=True); rep = [f"{name}: " + " vs ".join(f"{SAMPLES[s]['label']} [{s}] {dims(s)}" for s in ids), ""]
    title = " vs ".join(f"{SAMPLES[s]['short']} ({SAMPLES[s]['date']})" for s in ids) if len(ids) <= 5 else f"{name.replace('_', ' ')}: " + ", ".join(SAMPLES[s]["short"] for s in ids)
    title0 = title
    for mode in ("FORCE", "LENGTH"):
        runs = [r for r in (load(s, mode) for s in ids) if r is not None]
        if spec.get("raw"): runs = [to_raw(R, mode) for R in runs]
        if len(runs) < 2:
            rep.append(f"{mode}: only {len(runs)} run(s) available, skipped"); continue
        gone = [s for s in ids if s not in [R["id"] for R in runs]]; title = title0      # a title must not list a piece that is not drawn
        if gone:
            here = [R["S"]["short"] for R in runs]; title = (f"{name.replace('_', ' ')}: " + ", ".join(here) if len(ids) > 5 else " vs ".join(f"{R['S']['short']} ({R['S']['date']})" for R in runs)) + f"\n[no usable {mode} run: " + ", ".join(SAMPLES[s]["short"] for s in gone) + "]"
            rep.append(f"NOTE: no usable {mode} run for " + ", ".join(SAMPLES[s]["short"] for s in gone) + " (PPy #2: LENGTH only; its FORCE try lost all pretension in the first two CVs)")
        PAIR = [COL_ID[R["id"]] for R in runs]; LS = [LS_ID[R["id"]] for R in runs]   # colours follow the runs actually loaded (a missing run, e.g. PPy #2 FORCE, must not shift them)
        timeline(runs, mode, out, title); cv_fig(runs, mode, out, title); sw_traces(runs, mode, out, title); sw_summary(runs, mode, out, title); slab_fig(runs, mode, out, title); slab_fig_50s(runs, mode, out, title)
        rep += tables(runs, mode, out) + [""]
        for R in runs:
            if R["meta"].get("pot_borrowed"):
                rep.append(f"NOTE: {R['name']} {mode} has no potentiostat export; its schedule is borrowed from its FORCE run, so E/i traces shown are the FORCE run's and charge is NaN.")
    title = title0; PAIR = [COL_ID[s] for s in ids]; LS = [LS_ID[s] for s in ids]
    rep += eis_fig(ids, out, title) + eis_fig(ids, out, title, area_norm=True)
    (out / "summary.txt").write_text("\n".join(rep)); print("\n".join(rep)); print("wrote", out)


if __name__ == "__main__":
    for g in (sys.argv[1:] or GROUPS):
        group(g, GROUPS[g])
