"""
Randles-circuit fits of the nine recovered EIS spectra (results/eis/eis_spectra.csv from eis_before_after.py).

Circuit (all spectra):  Rs + [ CPE_dl  ||  ( Rct + Z_W ) ]          (Randles with a CPE double layer)
  R-W  : Z_W = sigma (1 - j) / sqrt(w)                                  semi-infinite Warburg
  R-Wo : Z_W = R_W coth( sqrt(j w tau) ) / sqrt(j w tau)                finite-length REFLECTIVE Warburg (thin film on a
         current collector; -> R_W/3 + 1/(j w C_W) at low f, C_W = tau / R_W).  tau = L^2 / D with L = half thickness
         (both faces in electrolyte) -> apparent D_app = (T/2)^2 / tau.
  R-Wo-n : as R-Wo but with the Warburg exponent free (0.3..0.5; 0.5 = ideal), to absorb pore-size dispersion.
  HF+R-Wo: Rs + (R1 || CPE1) + [CPE_dl || (Rct + Z_Wo)] - a small HIGH-FREQUENCY arc in series (contact / porous-film
         resistance) ahead of the Randles branch; this is the "lead-in" at the left end of every Nyquist plot that a
         single Randles cannot produce. With it, Rs is allowed down to 0.3 x Z'(50 kHz) (the HF arc need not be complete).
The AGAINST "before (no bottom clamp)" spectrum is excluded from fits and figures (Yitong, 2026-11-09).
FREQUENCY WINDOW (Yitong, 2026-11-09): the highest-frequency points (low Z', phase turning up: cable/inductive artefact)
and the lowest-frequency points (high Z', long single-period acquisitions, scatter) are of poorer quality. Points outside
F_WINDOW (default 0.02 Hz .. 20 kHz, per-spectrum overrides in F_OVERRIDE) are EXCLUDED from the fit and drawn hollow.
PRIMARY model for the figures: R-Wo (Randles + finite reflective Warburg); HF+R-Wo kept in the CSV for comparison.
Weighted complex least squares (|Z| weighting), log-parameters, 24 restarts.  Constraints: Rs in 0.7..1.05 x Z'(50 kHz),
CPE exponent n_dl in 0.2..1 for R-Wo (0.5..1 for the other models; the 0.5 floor pinned 19 of 22 fits and missed the after-spectrum phase, 2026-11-18).  Cdl_eff = (Q Rct^(1-n))^(1/n) (Hsu-Mansfeld).
Outputs: results/eis/eis_fits.csv, eis_fits_nyquist.png (full + high-f zoom), eis_fits_bode.png, eis_fits_residuals.png,
         eis_fit_params.png
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, ORDER, ORDER2, RESULTS
PANELS = ORDER + ORDER2

OUT = RESULTS / "eis"
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.color": "#e1e0d9", "axes.spines.top": False, "axes.spines.right": False})
sp = pd.read_csv(OUT / "eis_spectra.csv"); sp = sp[~sp.stage.str.contains("clamp")].copy(); sp["Z"] = sp.Zre_ohm - 1j * sp.Zim_ohm


F_WINDOW = (0.02, 2e4)                                   # Hz, inclusive; points outside are not fitted
F_OVERRIDE = {                                           # (sample, stage): (f_min, f_max)
    ("along_2", "before"): (0.1, 2e4),                   # Idc wandered +-9 uA below 0.1 Hz on 11.11: those points scatter
}
DRIFT_DROP = 0.01                                        # stationarity cutoff (2026-11-16): the rest potential keeps moving during a sweep
                                                         # (Idc grows from ~0 to tens of uA), so at the slow end Z' TURNS BACK instead of
                                                         # rising. The first point where Z' falls > 1 % below its running maximum (going
                                                         # down in f) and everything slower is excluded; f_min = max(window, that point).


def drift_cutoff(g, f_slow=1.0):
    """g sorted high -> low f. Only the slow end (f <= f_slow) is tested, where a point takes long enough for the rest potential to
    move. Returns the frequency of the first point where Z' drops DRIFT_DROP below its running max AND the next point is also
    below (a sustained turn-back, not one noisy point), else nan."""
    zr = g.Zre_ohm.values; f = g.f_Hz.values; rm = np.maximum.accumulate(zr); below = zr < (1 - DRIFT_DROP) * rm
    cand = [i for i in range(len(zr) - 1) if f[i] <= f_slow and below[i] and below[i + 1]]
    return float(f[cand[0]]) if cand else np.nan


def z_rw(p, w):
    Rs, Rct, Q, n, sig = p
    zw = sig * (1 - 1j) / np.sqrt(w)
    return Rs + 1 / (Q * (1j * w) ** n + 1 / (Rct + zw))


def z_rwo(p, w, nw=0.5):
    Rs, Rct, Q, n, RW, tau = p[:6]
    if len(p) > 6: nw = p[6]
    s = (1j * w * tau) ** nw
    zw = RW / np.tanh(s) / s
    return Rs + 1 / (Q * (1j * w) ** n + 1 / (Rct + zw))


def z_hf_rwo(p, w):
    Rs, R1, Q1, n1 = p[:4]
    return Rs + R1 / (1 + R1 * Q1 * (1j * w) ** n1) + z_rwo(np.r_[0.0, p[4:]], w)


NL = np.log10
MODELS = {"HF+R-Wo": (z_hf_rwo, ["Rs", "R1", "Q1", "n1", "Rct", "Q", "n", "R_W", "tau"],
                      ["lo", (0, 4), (-9, -3), (NL(0.5), 0), (0, 5), (-7, -1), (NL(0.5), 0), (0, 6), (-3, 4)]),
          "R-W": (z_rw, ["Rs", "Rct", "Q", "n", "sigma"], [None, (0, 5), (-7, -1), (NL(0.5), 0), (-1, 5)]),
          "R-Wo": (z_rwo, ["Rs", "Rct", "Q", "n", "R_W", "tau"], [None, (0, 5), (-7, -1), (NL(0.2), 0), (0, 6), (-3, 4)]),   # n >= 0.2 since 2026-11-18 (was 0.5: 19 of 22 fits sat on that bound and the after-spectrum phase was missed)
          "R-Wo-n": (z_rwo, ["Rs", "Rct", "Q", "n", "R_W", "tau", "n_W"], [None, (0, 5), (-7, -1), (NL(0.5), 0), (0, 6), (-3, 4), (NL(0.3), NL(0.5))])}


def fit(zfun, w, Z, bounds, seed=0, order_pen=False):
    """order_pen: for the HF+Randles model, penalise solutions where the Randles arc (Rct || CPE_dl) sits at a HIGHER
    characteristic frequency than the HF arc (R1 || CPE1) - otherwise the fitter swaps the roles of the two arcs."""
    rng = np.random.default_rng(seed); lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    def resid(lp):
        r = (zfun(10 ** lp, w) - Z) / np.abs(Z); out = np.r_[r.real, r.imag]
        if order_pen:
            Rs, R1, Q1, n1, Rct, Q, n = 10 ** lp[:7]
            f1 = 1 / (2 * np.pi * (Q1 * R1) ** (1 / n1)); fct = 1 / (2 * np.pi * (Q * Rct) ** (1 / n))
            out = np.r_[out, 0.5 * max(0.0, np.log10(fct / f1))]
        return out
    best = None
    for k in range(40):
        x0 = lo + (hi - lo) * rng.uniform(0.05, 0.95, len(lo))
        if k == 0:
            x0[0] = NL(0.98 * Z.real[0]); x0[1] = NL(max(Z.real[-1] - Z.real[0], 2) / 3); x0[3] = NL(0.85)
        try:
            r = least_squares(resid, x0, bounds=(lo, hi), max_nfev=6000)
        except ValueError:
            continue
        if np.isfinite(r.cost) and (best is None or r.cost < best.cost):
            best = r
    r = resid(best.x)[:2 * len(w)]
    return 10 ** best.x, float(np.sqrt(np.mean(r ** 2)) * 100), r


rows, curves, resids = [], {}, {}
fgrid = np.logspace(NL(5e4), -2, 400)
win_used = {}
for (s, st), g in sp.groupby(["sample", "stage"], sort=False):
    g = g.sort_values("f_Hz", ascending=False); T = SAMPLES[s]["T_mm"]
    fmin, fmax = F_OVERRIDE.get((s, st), F_WINDOW); f_drift = drift_cutoff(g)
    if np.isfinite(f_drift) and f_drift > fmin:
        fmin = float(g.f_Hz.values[g.f_Hz.values > f_drift].min())        # keep only the points faster than the turn-back point
    keep = (g.f_Hz.values >= fmin) & (g.f_Hz.values <= fmax); win_used[(s, st)] = (fmin, fmax, int((~keep).sum()))
    w = 2 * np.pi * g.f_Hz.values[keep]; Z = g.Z.values[keep]
    for mname, (zfun, names, bounds) in MODELS.items():
        b = [(NL(0.7 * Z.real[0]), NL(1.05 * Z.real[0])) if x is None else (NL(0.3 * Z.real[0]), NL(1.05 * Z.real[0])) if x == "lo" else x for x in bounds]
        p, rms, res = fit(zfun, w, Z, b, order_pen=mname.startswith("HF"))
        row = dict(sample=s, stage=st, model=mname, rms_rel_pct=rms, n_par=len(p), f_min_Hz=fmin, f_max_Hz=fmax, f_drift_Hz=f_drift, n_excluded=int((~keep).sum()), **dict(zip(names, p)))
        d = dict(zip(names, p))
        row["Cdl_eff_uF"] = (d["Q"] * d["Rct"] ** (1 - d["n"])) ** (1 / d["n"]) * 1e6
        if "R1" in d:
            row["C1_eff_nF"] = (d["Q1"] * d["R1"] ** (1 - d["n1"])) ** (1 / d["n1"]) * 1e9; row["f1_Hz"] = 1 / (2 * np.pi * d["R1"] * row["C1_eff_nF"] * 1e-9)
        row["f_ct_Hz"] = 1 / (2 * np.pi * d["Rct"] * row["Cdl_eff_uF"] * 1e-6)
        if "tau" in d:
            row["C_W_mF"] = d["tau"] / d["R_W"] * 1e3; row["D_app_cm2_s"] = (T / 20.0) ** 2 / d["tau"]      # (T/2 in cm)^2 / tau
        rows.append(row); curves[(s, st, mname)] = zfun(p, 2 * np.pi * fgrid); resids[(s, st, mname)] = (g.f_Hz.values[keep], res[:len(w)], res[len(w):])
fits = pd.DataFrame(rows); fits.to_csv(OUT / "eis_fits.csv", index=False)
pd.set_option("display.width", 260, "display.float_format", "{:.4g}".format, "display.max_columns", 30)
print(fits.to_string(index=False))
best_model = fits.loc[fits.groupby(["sample", "stage"]).rms_rel_pct.idxmin()][["sample", "stage", "model", "rms_rel_pct"]]
print("\nbest model per spectrum:\n" + best_model.to_string(index=False))

stages = [("before", "-", "o", 1.0), ("after", "--", "s", 1.0), ("after (2nd sweep)", ":", "^", 0.8)]   # 2nd sweep exists for ALONG #4 and AGAINST #3
SHOW = "R-Wo"
# ---- Nyquist: full (top) and high-frequency zoom (bottom), model R-Wo and R-W
fig, ax = plt.subplots(2, len(PANELS), figsize=(4.5 * len(PANELS), 9))
for n, s in enumerate(PANELS):
    S = SAMPLES[s]
    for st, ls, mk, al in stages:
        g = sp[(sp["sample"] == s) & (sp.stage == st)].sort_values("f_Hz", ascending=False)
        if g.empty: continue
        col = S["color"] if "clamp" not in st else "#999"
        fmin, fmax, nex = win_used[(s, st)]; inw = (g.f_Hz >= fmin) & (g.f_Hz <= fmax)
        for a in ax[:, n]:
            a.plot(g.Zre_ohm[inw], g.Zim_ohm[inw], mk, color=col, ms=3.5, alpha=al, label=f"data {st} (fitted)" if a is ax[0, n] else None)
            a.plot(g.Zre_ohm[~inw], g.Zim_ohm[~inw], mk, color=col, ms=4, mfc="none", alpha=al, label=f"excluded (f < {fmin:g} or > {fmax:g} Hz)" if a is ax[0, n] else None)
        for mname, lsm, lw in (("R-Wo", ls, 1.3), ("HF+R-Wo", (0, (1, 1)), 0.9)):
            zc = curves[(s, st, mname)]; f = fits[(fits["sample"] == s) & (fits.stage == st) & (fits.model == mname)].iloc[0]
            lab = f"{mname} {st}: Rs {f.Rs:.0f}" + (f", R1 {f.R1:.0f}" if mname.startswith("HF") else "") + f", Rct {f.Rct:.0f}, R_W {f.R_W:.0f} ohm, tau {f.tau:.3g} s, rms {f.rms_rel_pct:.1f} %"
            for a in ax[:, n]:
                a.plot(zc.real, -zc.imag, ls=lsm, color=col, alpha=al, lw=lw, label=lab if a is ax[0, n] else None)
    gall = sp[sp["sample"] == s]
    ax[0, n].set_title(f"{S['label']}", fontsize=9); ax[0, n].legend(fontsize=5.5)
    zoom = gall[gall.f_Hz >= 1]; x0, x1 = zoom.Zre_ohm.min(), zoom.Zre_ohm.max(); pad = 0.1 * (x1 - x0)
    ax[1, n].set_xlim(x0 - pad, x1 + pad); ax[1, n].set_ylim(-pad, (zoom.Zim_ohm.max() + pad)); ax[1, n].set_title("zoom: f >= 1 Hz (arc region)", fontsize=9)
    for a in ax[:, n]: a.set_xlabel("Z' (ohm)"); a.set_ylabel("-Z'' (ohm)")
    ax[0, n].set_aspect("equal", adjustable="datalim")
fig.suptitle(f"Randles + finite reflective Warburg (solid/dashed), fitted to {F_WINDOW[0]:g} Hz - {F_WINDOW[1]:g} Hz; hollow markers excluded; dotted = with an extra HF arc. 50 kHz at left -> 10 mHz at right", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.975)); fig.savefig(OUT / "eis_fits_nyquist.png"); plt.close(fig)
# ---- Bode with R-Wo
fig, ax = plt.subplots(2, len(PANELS), figsize=(4.5 * len(PANELS), 8))
for n, s in enumerate(PANELS):
    S = SAMPLES[s]
    for st, ls, mk, al in stages:
        g = sp[(sp["sample"] == s) & (sp.stage == st)]
        if g.empty: continue
        col = S["color"] if "clamp" not in st else "#999"; zc = curves[(s, st, SHOW)]
        ax[0, n].loglog(g.f_Hz, g.Z_ohm, mk, color=col, ms=3.5, alpha=al, label=f"|Z| data {st}"); ax[0, n].loglog(fgrid, np.abs(zc), ls, color=col, alpha=al, lw=1.2, label=f"{SHOW} fit {st}")
        ax[1, n].semilogx(g.f_Hz, g.negphase_deg, mk, color=col, ms=3.5, alpha=al); ax[1, n].semilogx(fgrid, -np.degrees(np.angle(zc)), ls, color=col, alpha=al, lw=1.2)
    ax[0, n].set_title(f"{S['short']}: Bode, Randles + finite Warburg (window {F_WINDOW[0]:g}-{F_WINDOW[1]:g} Hz)", fontsize=9); ax[0, n].set_ylabel("|Z| (ohm)"); ax[1, n].set_ylabel("-phase (deg)"); ax[1, n].set_xlabel("f (Hz)"); ax[0, n].legend(fontsize=6)
fig.tight_layout(); fig.savefig(OUT / "eis_fits_bode.png"); plt.close(fig)
# ---- residuals
fig, ax = plt.subplots(2, len(PANELS), figsize=(4.5 * len(PANELS), 7), sharey=True)
for n, s in enumerate(PANELS):
    S = SAMPLES[s]
    for r_, mname in enumerate(("R-W", "R-Wo")):
        a = ax[r_, n]
        for st, ls, mk, al in stages:
            if (s, st, mname) not in resids: continue
            f, rr, ri = resids[(s, st, mname)]; col = S["color"] if "clamp" not in st else "#999"
            a.semilogx(f, rr * 100, ls, color=col, alpha=al, lw=1, label=f"Re {st}"); a.semilogx(f, ri * 100, ls, color=col, alpha=0.4 * al, lw=1, label=f"Im {st}")
        a.axhline(0, color="k", lw=0.6); a.set_title(f"{S['short']} {mname}: residual / |Z|", fontsize=9); a.set_ylabel("%"); a.set_xlabel("f (Hz)")
        if n == 0: a.legend(fontsize=6)
ax[0, 0].set_ylim(-8, 8)
fig.suptitle("Fit residuals over the fitted window (real part solid, imaginary part faint): semi-infinite Warburg (top) vs finite reflective Warburg (bottom)", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(OUT / "eis_fits_residuals.png"); plt.close(fig)
# ---- parameter bars (R-Wo)
fb = fits[(fits.model == SHOW) & (fits.stage.isin(["before", "after"]))]
BARS = PANELS
items = [("Rs", "Rs (ohm)", True), ("Rct", "Rct (ohm)", True), ("Cdl_eff_uF", "C_dl effective (uF)", True), ("R_W", "R_W, Warburg resistance (ohm)", True),
         ("tau", "tau_W = L^2/D (s)", True), ("D_app_cm2_s", "D_app = (T/2)^2 / tau (cm2/s)", True)]
fig, ax = plt.subplots(2, 3, figsize=(17, 8))
for a, (key, title, logy) in zip(ax.ravel(), items):
    x = np.arange(len(BARS)); w = 0.38
    for j, (stg, hatch) in enumerate((("before", ""), ("after", "//"))):
        vals = [(fb[(fb["sample"] == s) & (fb.stage == stg)][key].iloc[0] if len(fb[(fb["sample"] == s) & (fb.stage == stg)]) else np.nan) for s in BARS]
        a.bar(x + (j - 0.5) * w, vals, w, color=[SAMPLES[s]["color"] for s in BARS], alpha=1 if j == 0 else 0.55, hatch=hatch, edgecolor="white", label=stg)
        for xi, v in zip(x + (j - 0.5) * w, vals):
            if np.isfinite(v): a.text(xi, v, f"{v:.3g}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    a.set_xticks(x); a.set_xticklabels([SAMPLES[s]["short"] for s in BARS], fontsize=7.5, rotation=20); a.set_title(title, fontsize=9)
    if logy: a.set_yscale("log")
    a.legend(fontsize=7, loc="upper left")
fig.suptitle(f"Randles + finite reflective Warburg parameters (window {F_WINDOW[0]:g}-{F_WINDOW[1]:g} Hz), before (solid) vs after (hatched). Caveat: after-spectra at negative Idc.", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(OUT / "eis_fit_params.png"); plt.close(fig)
print("wrote", OUT)
