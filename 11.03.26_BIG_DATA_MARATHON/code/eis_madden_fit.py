"""Fit the BEFORE-actuation EIS spectra with Madden's conducting-polymer circuit (Madden, MIT thesis 2000 / IEEE JOE 2004):

    Z = Rs + [ C_DL  ||  Z_d ],     Z_d = R_D * coth(sqrt(j w tau_D)) / sqrt(j w tau_D)

Z_d = ions diffusing into a film of finite thickness that is closed at the back (both faces exposed -> diffusion length = half thickness).
At low frequency Z_d -> R_D/3 + 1/(j w C_bulk) with C_bulk = tau_D / R_D: the BULK (volumetric) capacitance whose charging makes the
polymer swell.  C_DL: the surface double layer.  Two variants: 'Madden' (ideal C_DL, 4 parameters, exactly the published circuit) and
'Madden-CPE' (C_DL as a constant-phase element Q, n; 5 parameters) because real double layers are rarely ideal.
Apparent D = (T/2)^2 / tau_D.  Data: results/eis/eis_spectra.csv, stage 'before', fit window 0.02 Hz - 20 kHz (as eis_fits.py),
|Z|-weighted complex least squares, log-parameters, 30 restarts.
Outputs: results/eis_madden/{madden_fits.csv, madden_fits.png}
Run: /opt/miniconda3/bin/python code/eis_madden_fit.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import least_squares
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS
OUT = RESULTS / "eis_madden"; OUT.mkdir(exist_ok=True)
GROUPS = {"ALONG": ["along_2", "along_3", "along_4"], "AGAINST": ["against_2", "against_3"], "PPy film": ["pure_ppy_2", "pure_ppy_4"], "Decell": ["decell_2", "decell_3", "decell_4"]}
GC = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "PPy film": "#3b3b3b", "Decell": "#16a07a"}
FMIN, FMAX = 0.02, 2e4
sp = pd.read_csv(RESULTS / "eis/eis_spectra.csv"); sp = sp[sp.stage == "before"]
def zd(w, RD, tau):
    s = np.sqrt(1j * w * tau); return RD / (s * np.tanh(s))
def model(p, w, cpe):
    if cpe == "rct": Rs, Q, n, Rct, RD, tau = p; return Rs + 1 / (Q * (1j * w) ** n + 1 / (Rct + zd(w, RD, tau)))   # Madden + a resistance in series with Z_d
    if cpe: Rs, Q, n, RD, tau = p; Ydl = Q * (1j * w) ** n
    else: Rs, C, RD, tau = p; Ydl = 1j * w * C
    return Rs + 1 / (Ydl + 1 / zd(w, RD, tau))
rows, FITS = [], {}
rng = np.random.default_rng(1)
for g, ss in GROUPS.items():
    for s in ss:
        d = sp[sp["sample"] == s].sort_values("f_Hz"); f = d.f_Hz.values; Z = d.Zre_ohm.values - 1j * d.Zim_ohm.values; m = (f >= FMIN) & (f <= FMAX); w = 2 * np.pi * f
        z50 = d.Zre_ohm.values[np.argmax(f)]
        for name, cpe in (("Madden", False), ("Madden-CPE", True), ("Madden+Rct", "rct")):
            if cpe == "rct": lo = np.array([0.3 * z50, 1e-7, 0.2, 1, 1, 0.05]); hi = np.array([1.05 * z50, 1.0, 1.0, 1e6, 1e6, 1e4])
            elif cpe: lo = np.array([0.5 * z50, 1e-7, 0.4, 1, 0.05]); hi = np.array([1.05 * z50, 1.0, 1.0, 1e6, 1e4])
            else: lo = np.array([0.5 * z50, 1e-7, 1, 0.05]); hi = np.array([1.05 * z50, 1.0, 1e6, 1e4])
            logm = np.array([False, True, False, True, True, True]) if cpe == "rct" else np.array([False, True, False, True, True]) if cpe else np.array([False, True, True, True])
            def to(x): q = x.copy(); q[logm] = 10 ** q[logm]; return q
            def res(x):
                r = (model(to(x), w[m], cpe) - Z[m]) / np.abs(Z[m]); return np.r_[r.real, r.imag]
            L = np.where(logm, np.log10(lo), lo); Hh = np.where(logm, np.log10(hi), hi); best = None
            for _ in range(30):
                x0 = L + rng.random(len(L)) * (Hh - L)
                try: r = least_squares(res, x0, bounds=(L, Hh), max_nfev=5000)
                except Exception: continue
                if best is None or r.cost < best.cost: best = r
            p = to(best.x); rms = np.sqrt(np.mean(best.fun ** 2)) * 100
            row = dict(group=g, piece=s, model=name, Rs_ohm=p[0], R_D_ohm=p[-2], tau_D_s=p[-1], C_bulk_mF=p[-1] / p[-2] * 1e3, rms_pct=rms,
                       T_mm=SAMPLES[s]["T_mm"], D_app_cm2_s=(SAMPLES[s]["T_mm"] / 20) ** 2 / p[-1], at_bound=bool(np.any(np.isclose(best.x, L, rtol=1e-3, atol=1e-6) | np.isclose(best.x, Hh, rtol=1e-3, atol=1e-6))))
            if cpe == "rct": row.update(Q_dl=p[1], n_dl=p[2], Rct_ohm=p[3])
            elif cpe: row.update(Q_dl=p[1], n_dl=p[2])
            else: row.update(C_DL_mF=p[1] * 1e3)
            rows.append(row); FITS[(s, name)] = (f, Z, m, p, cpe)
F = pd.DataFrame(rows)
# add CV capacitance and step tau for comparison
cv = pd.read_csv(RESULTS / "all_pieces/cv_capacitance.csv"); cvC = cv[cv.rate_mV_s == 5].groupby("sample").C_Q_mF.mean()
tv = pd.read_csv(RESULTS / "explainer_diffusion/tau_vs_thickness.csv").set_index("piece").tau_s
F["C_CV_5mVs_mF"] = F.piece.map(cvC); F["tau_step_s"] = F.piece.map(tv)
F.to_csv(OUT / "madden_fits.csv", index=False, float_format="%.4g")
pd.set_option("display.width", 250)
print(F[["piece", "model", "rms_pct", "Rs_ohm", "C_DL_mF", "n_dl", "Rct_ohm", "R_D_ohm", "tau_D_s", "C_bulk_mF", "C_CV_5mVs_mF", "tau_step_s", "D_app_cm2_s", "at_bound"]].round(3).to_string())

# figure 1: Nyquist + |Z| + phase per piece, Madden fit (solid) and Madden-CPE (dashed)
pieces = [s for ss in GROUPS.values() for s in ss]; gof = {s: g for g, ss in GROUPS.items() for s in ss}
fig, ax = plt.subplots(len(pieces), 3, figsize=(12, 2.3 * len(pieces)))
for r_, s in enumerate(pieces):
    c = GC[gof[s]]
    for name, ls in (("Madden+Rct", "-"), ("Madden", ":")):
        f, Z, m, p, cpe = FITS[(s, name)]; ff = np.logspace(np.log10(f.min()), np.log10(f.max()), 300); Zf = model(p, 2 * np.pi * ff, cpe)
        if name == "Madden+Rct":
            for msk, mfc in ((m, c), (~m, "white")):
                ax[r_, 0].plot(Z.real[msk], -Z.imag[msk], "o", ms=3, mfc=mfc, mec=c, mew=0.6); ax[r_, 1].loglog(f[msk], np.abs(Z[msk]), "o", ms=3, mfc=mfc, mec=c, mew=0.6)
                ax[r_, 2].semilogx(f[msk], -np.degrees(np.angle(Z[msk])), "o", ms=3, mfc=mfc, mec=c, mew=0.6)
        rms = F[(F.piece == s) & (F.model == name)].rms_pct.iloc[0]
        ax[r_, 0].plot(Zf.real, -Zf.imag, color="k" if name == "Madden+Rct" else "#c0392b", ls=ls, lw=0.9, label=f"{name} ({rms:.1f} % rms)"); cl = "k" if name == "Madden+Rct" else "#c0392b"; ax[r_, 1].loglog(ff, np.abs(Zf), color=cl, ls=ls, lw=0.9); ax[r_, 2].semilogx(ff, -np.degrees(np.angle(Zf)), color=cl, ls=ls, lw=0.9)
    ax[r_, 0].set_ylabel(f"{s.replace('_', ' ').replace('pure ppy', 'PPy').upper() if 'ppy' not in s else 'PPy ' + s[-1]}\n−Z'' (Ω)"); ax[r_, 0].legend(fontsize=7, loc="upper left")
    ax[r_, 0].set_aspect("equal", adjustable="datalim"); ax[r_, 1].set_ylabel("|Z| (Ω)"); ax[r_, 2].set_ylabel("−phase (°)")
for a, l in zip(ax[-1], ("Z' (Ω)", "f (Hz)", "f (Hz)")): a.set_xlabel(l)
fig.suptitle("Before-actuation EIS fitted with Madden's circuit Rs + [C_DL || Z_d]; black = Madden + series R (Rs + [CPE_DL || (Rct + Z_d)]), red dotted = Madden as published; hollow points outside the 0.02 Hz–20 kHz fit window", y=1.0)
fig.tight_layout(); fig.savefig(OUT / "madden_fits.png", dpi=130); plt.close(fig)

# RESULT (2026-12-03): the published circuit misses the mid-frequency arc in every spectrum (4-31 % rms); C_DL runs to its lower bound and the
# CPE variant is degenerate (R_D, tau_D, n at bounds), so no parameter figure is drawn.  Adding a resistance in series with Z_d (= the R-Wo
# model in eis_fits.py) fits to 1-2 % rms, but tau_D and C_bulk are poorly constrained: tau ~ 20 s puts the diffusion knee near
# 1/(2 pi tau) ~ 0.008 Hz, below the 0.02 Hz fit window (the sweeps stop at 0.01 Hz).
