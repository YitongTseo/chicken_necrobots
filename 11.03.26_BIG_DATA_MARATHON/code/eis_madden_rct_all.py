"""Madden + Rct circuit, Rs + [CPE_DL || (Rct + Z_d)], fitted to EVERY before-actuation EIS spectrum (15 pieces + round-4 AGAINST 4, PPy 5, PPy 6, incl. round-1 pieces,
decell 1 and PPy 3 that the comparison figures leave out), twice: on the 0.02 Hz - 20 kHz window and on ALL 67 points (50 kHz - 10 mHz).
|Z|-weighted complex least squares, log parameters, 30 restarts.  Outputs results/eis_madden/:
  all_before_fits.png (Nyquist + |Z| + phase per piece; black = nested all-points, orange dashed = series (Albery & Mount) all-points, grey = nested windowed)
  all_before_params.csv, all_before_key_params.png (the parameters worth reporting, all-points fit)
Run: /opt/miniconda3/bin/python code/eis_madden_rct_all.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import least_squares
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS, volume_cm3
OUT = RESULTS / "eis_madden"
PIECES = {"ALONG": ["along", "along_2", "along_3", "along_4"], "AGAINST": ["against", "against_2", "against_3"],
          "PPy film": ["pure_ppy", "pure_ppy_2", "pure_ppy_3", "pure_ppy_4"], "Decell": ["decell", "decell_2", "decell_3", "decell_4"]}
GC = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "PPy film": "#3b3b3b", "Decell": "#16a07a"}
ROUND1 = {"along", "against", "pure_ppy", "decell"}; SET_ASIDE = {"pure_ppy_3"}          # round-1 recipe; PPy 3 = poor actuation run
sp = pd.read_csv(RESULTS / "eis/eis_spectra.csv"); sp = sp[sp.stage == "before"]
def zd(w, RD, tau): s = np.sqrt(1j * w * tau); return RD / (s * np.tanh(s))
def model(p, w): Rs, Q, n, Rct, RD, tau = p; return Rs + 1 / (Q * (1j * w) ** n + 1 / (Rct + zd(w, RD, tau)))
def model_series(p, w): Rs, Q, n, Rct, RD, tau = p; return Rs + 1 / (Q * (1j * w) ** n + 1 / Rct) + zd(w, RD, tau)   # Albery & Mount 1994, R1 -> 0
LOGM = np.array([False, True, False, True, True, True]); rng = np.random.default_rng(1)
def fit(f, Z, m, z50, mdl=None):
    mdl = mdl or model
    lo = np.array([0.3 * z50, 1e-7, 0.2, 1, 1, 0.05]); hi = np.array([1.05 * z50, 1.0, 1.0, 1e6, 1e6, 1e4])
    L, Hh = np.where(LOGM, np.log10(lo), lo), np.where(LOGM, np.log10(hi), hi); w = 2 * np.pi * f[m]
    def to(x): q = x.copy(); q[LOGM] = 10 ** q[LOGM]; return q
    def res(x): r = (mdl(to(x), w) - Z[m]) / np.abs(Z[m]); return np.r_[r.real, r.imag]
    best = None
    for _ in range(30):
        r = least_squares(res, L + rng.random(6) * (Hh - L), bounds=(L, Hh), max_nfev=5000)
        if best is None or r.cost < best.cost: best = r
    at = np.isclose(best.x, L, rtol=1e-3, atol=1e-4) | np.isclose(best.x, Hh, rtol=1e-3, atol=1e-4)
    return to(best.x), np.sqrt(np.mean(best.fun ** 2)) * 100, at
rows, FITS = [], {}
# round 4 (added 2026-12-10) fitted AFTER the original 15 so the shared random stream - and so every earlier piece's fit - is unchanged
R4 = [("AGAINST", "against_4"), ("PPy film", "pure_ppy_5"), ("PPy film", "pure_ppy_6")]
for g, s in [(g, s) for g, ss in PIECES.items() for s in ss] + R4:
        if s not in PIECES[g]: PIECES[g].append(s)
        d = sp[sp["sample"] == s].sort_values("f_Hz"); f = d.f_Hz.values; Z = d.Zre_ohm.values - 1j * d.Zim_ohm.values; z50 = d.Zre_ohm.values[np.argmax(f)]
        for tag, m, mdl in (("window", (f >= 0.02) & (f <= 2e4), model), ("all", np.ones(len(f), bool), model), ("series_all", np.ones(len(f), bool), model_series)):
            p, rms, at = fit(f, Z, m, z50, mdl); FITS[(s, tag)] = (f, Z, m, p)
            # error of this fit evaluated on ALL points (how the window fit extrapolates)
            r_all = (mdl(p, 2 * np.pi * f) - Z) / np.abs(Z); rms_all = np.sqrt(np.mean(np.r_[r_all.real, r_all.imag] ** 2)) * 100
            T = SAMPLES[s]["T_mm"]; V = volume_cm3(SAMPLES[s])
            rows.append(dict(group=g, piece=s, short=SAMPLES[s]["short"], fit_on=tag, n_points=int(m.sum()), rms_fit_pct=rms, rms_all_points_pct=rms_all,
                             round1=s in ROUND1, set_aside=s in SET_ASIDE, any_bound=bool(at.any()), bound_params=",".join(n for n, b in zip(["Rs", "Q", "n", "Rct", "RD", "tau"], at) if b),
                             Rs_ohm=p[0], Rct_ohm=p[3], R_D_ohm=p[4], tau_D_s=p[5], C_bulk_mF=p[5] / p[4] * 1e3, C_bulk_F_cm3=p[5] / p[4] / V, n_cpe=p[2], Q_cpe=p[1], T_mm=T,
                             D_app_cm2_s=(T / 20) ** 2 / p[5]))
F = pd.DataFrame(rows); F.to_csv(OUT / "all_before_params.csv", index=False, float_format="%.4g")
pd.set_option("display.width", 250)
print(F.pivot_table(index="piece", columns="fit_on", values=["rms_fit_pct", "rms_all_points_pct"], sort=False).round(2).to_string())
print(F[F.fit_on == "all"][["piece", "any_bound", "bound_params", "Rs_ohm", "Rct_ohm", "R_D_ohm", "tau_D_s", "C_bulk_mF", "n_cpe"]].to_string(float_format=lambda v: f"{v:.3g}"))

# ---- fit figure
order = [s for ss in PIECES.values() for s in ss]; gof = {s: g for g, ss in PIECES.items() for s in ss}
fig, ax = plt.subplots(len(order), 3, figsize=(12, 2.2 * len(order)))
for r_, s in enumerate(order):
    c = GC[gof[s]]; f, Z, m, _ = FITS[(s, "window")]
    for msk, mfc in ((m, c), (~m, "white")):
        ax[r_, 0].plot(Z.real[msk], -Z.imag[msk], "o", ms=3, mfc=mfc, mec=c, mew=0.6); ax[r_, 1].loglog(f[msk], np.abs(Z[msk]), "o", ms=3, mfc=mfc, mec=c, mew=0.6)
        ax[r_, 2].semilogx(f[msk], -np.degrees(np.angle(Z[msk])), "o", ms=3, mfc=mfc, mec=c, mew=0.6)
    LBL = {"window": "nested, fit 0.02 Hz–20 kHz", "all": "nested Rs+[CPE||(Rct+Z_d)], all points", "series_all": "series Rs+(Rct||CPE)+Z_d, all points"}
    for tag, cl, ls, lw in (("window", "0.6", "-", 0.7), ("all", "k", "-", 1.0), ("series_all", "#d35400", "--", 1.0)):
        p = FITS[(s, tag)][3]; ff = np.logspace(-2, np.log10(5e4), 300); Zf = (model_series if tag == "series_all" else model)(p, 2 * np.pi * ff); row = F[(F.piece == s) & (F.fit_on == tag)].iloc[0]
        ax[r_, 0].plot(Zf.real, -Zf.imag, color=cl, ls=ls, lw=lw, label=f"{LBL[tag]}: {row.rms_all_points_pct:.1f} %")
        ax[r_, 1].loglog(ff, np.abs(Zf), color=cl, ls=ls, lw=lw); ax[r_, 2].semilogx(ff, -np.degrees(np.angle(Zf)), color=cl, ls=ls, lw=lw)
    lab = SAMPLES[s]["short"] + (" (round 1)" if s in ROUND1 else "") + (" (set aside)" if s in SET_ASIDE else "")
    ax[r_, 0].set_ylabel(f"{lab}\n−Z'' (Ω)"); ax[r_, 0].legend(fontsize=6.5, loc="upper left"); ax[r_, 0].set_aspect("equal", adjustable="datalim")
    ax[r_, 1].set_ylabel("|Z| (Ω)"); ax[r_, 2].set_ylabel("−phase (°)")
for a, l in zip(ax[-1], ("Z' (Ω)", "f (Hz)", "f (Hz)")): a.set_xlabel(l)
fig.suptitle("All before-actuation EIS. Black: nested Rs+[CPE||(Rct+Z_d)]; orange dashed: series Rs+(Rct||CPE)+Z_d (Albery & Mount 1994); grey: nested fitted on 0.02 Hz–20 kHz only.\nFilled = inside 0.02 Hz–20 kHz, hollow = outside. Legend: rms error of each fit over all 67 points.", y=1.0)
fig.tight_layout(); fig.savefig(OUT / "all_before_fits.png", dpi=120); plt.close(fig)

# ---- key-parameter figure (all-points fit)
A = F[F.fit_on == "all"].copy(); A["main"] = ~A.round1 & ~A.set_aside   # key-parameter figure uses the nested form; the series form gives the same values for tissue
KEY = [("Rs_ohm", "R$_s$: electrolyte + contacts (Ω)"), ("Rct_ohm", "R$_{ct}$: interface (Ω)"), ("C_bulk_mF", "C$_{bulk}$: charge storage (mF)"), ("tau_D_s", "τ$_D$: ion transport time (s)")]
DEP = {"Rs_ohm": {"Rs"}, "Rct_ohm": {"Rct"}, "C_bulk_mF": {"RD", "tau"}, "tau_D_s": {"tau"}}      # a value is flagged only if IT (or what it is built from) hit a bound
bad = lambda r, col: bool(set(str(r.bound_params).split(",")) & DEP[col])
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6)); groups = list(PIECES)
for a, (col, lab) in zip(ax, KEY):
    for j, g in enumerate(groups):
        w = A[A.group == g]; ok = w[w.main & ~w.apply(lambda r: bad(r, col), axis=1)]
        if len(ok): a.bar(j, ok[col].mean(), 0.6, color=GC[g], alpha=0.25, edgecolor=GC[g])
        if len(ok) > 1: a.errorbar(j, ok[col].mean(), ok[col].std(ddof=1), color=GC[g], capsize=4)
        for _, r in w.iterrows():
            mk = "x" if bad(r, col) else ("s" if not r.main else "o"); a.plot(j + (0.18 if not r.main else 0), r[col], mk, mfc="white" if mk != "x" else GC[g], mec=GC[g], color=GC[g], ms=6, mew=1)
    a.set_yscale("log"); a.set_xticks(range(len(groups))); a.set_xticklabels(groups, fontsize=9); a.set_title(lab, fontsize=10.5)
fig.text(0.5, -0.03, "All-points fit.  Bars = mean ± SD of the main pieces (round 2-3, circles).  Squares = round-1 pieces and PPy 3 (shown, not averaged).  × = this value (or what it is computed from) ran to a fit bound; not averaged.", ha="center", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "all_before_key_params.png", dpi=150, bbox_inches="tight"); plt.close(fig)
