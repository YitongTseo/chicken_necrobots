"""Ion path through the film: R_D (ionic resistance of Z_d) and the effective ionic conductivity / diffusion coefficient, PPy film vs
PPy-infused tissue.  Two fits of Rs + [CPE || (Rct + Z_d)] on all 67 points of each before-actuation spectrum:
  free     : R_D and tau_D both fitted (C_bulk = tau_D / R_D)                       -> often ill-determined (knee below 0.01 Hz)
  C-fixed  : C_bulk fixed to the CV capacitance at 2.5 mV/s (slowest, closest to full charging), tau_D = R_D * C_bulk; only R_D fitted
95 % CIs from the Jacobian (log-parameters).  Geometry: two faces exposed, A = 2 L0 W, diffusion length l = T/2.
  kappa_ion = l / (R_D A)  (S/cm),  D_eff = l^2 / tau_D  (cm^2/s)
Main pieces: ALONG 2-4, AGAINST 2-3, PPy 2 & 4 (decell has no PPy).  Outputs results/eis_madden/ion_path.{csv,png}"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import least_squares
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS
OUT = RESULTS / "eis_madden"
GROUPS = {"ALONG": ["along_2", "along_3", "along_4"], "AGAINST": ["against_2", "against_3"], "PPy film": ["pure_ppy_4"]}   # PPy 2 removed (Yitong 2026-12-03): free fit degenerate (tau and R_D at bounds)
GC = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "PPy film": "#3b3b3b"}
sp = pd.read_csv(RESULTS / "eis/eis_spectra.csv"); sp = sp[sp.stage == "before"]
cv = pd.read_csv(RESULTS / "all_pieces/cv_capacitance.csv"); C25 = cv[cv.rate_mV_s == 2.5].groupby("sample").C_Q_mF.mean() / 1000   # F
def zd(w, RD, tau): s = np.sqrt(1j * w * tau); return RD / (s * np.tanh(s))
def model(Rs, Q, n, Rct, RD, tau, w): return Rs + 1 / (Q * (1j * w) ** n + 1 / (Rct + zd(w, RD, tau)))
rng = np.random.default_rng(7); rows = []; FT = {}
for g, ss in GROUPS.items():
    for s in ss:
        d = sp[sp["sample"] == s].sort_values("f_Hz"); f = d.f_Hz.values; w = 2 * np.pi * f; Z = d.Zre_ohm.values - 1j * d.Zim_ohm.values; z50 = d.Zre_ohm.values[-1]
        S = SAMPLES[s]; A = 2 * S["L0_mm"] * S["W_mm"] / 100; l = S["T_mm"] / 20; C = C25[s]          # cm2, cm, F
        for mode in ("free", "C-fixed"):
            # x = [Rs, logQ, n, logRct, logRD (, logtau)]
            lo = [0.3 * z50, -7, 0.2, 0, 0] + ([np.log10(0.05)] if mode == "free" else []); hi = [1.05 * z50, 0, 1, 6, 6] + ([4] if mode == "free" else [])
            def unpack(x): tau = 10 ** x[5] if mode == "free" else 10 ** x[4] * C; return x[0], 10 ** x[1], x[2], 10 ** x[3], 10 ** x[4], tau
            def res(x): r = (model(*unpack(x), w) - Z) / np.abs(Z); return np.r_[r.real, r.imag]
            best = min((least_squares(res, np.array(lo) + rng.random(len(lo)) * (np.array(hi) - np.array(lo)), bounds=(lo, hi), max_nfev=8000) for _ in range(30)), key=lambda r: r.cost)
            J = best.jac; dof = len(best.fun) - len(best.x); s2 = 2 * best.cost / dof
            try: cov = np.linalg.inv(J.T @ J) * s2; se = np.sqrt(np.clip(np.diag(cov), 0, None))
            except np.linalg.LinAlgError: se = np.full(len(best.x), np.inf)
            Rs, Q, n, Rct, RD, tau = unpack(best.x); seRD = se[4]
            if mode == "free":
                C_fit = tau / RD; se_tau = se[5]
            else:
                C_fit = C; se_tau = seRD                                   # tau = RD*C, C fixed
            k = 10 ** (1.96 * seRD); kt = 10 ** (1.96 * se_tau)
            row = dict(group=g, piece=s, mode=mode, rms_pct=np.sqrt(np.mean(best.fun ** 2)) * 100, Rs=Rs, Rct=Rct, R_D=RD, R_D_lo=RD / k, R_D_hi=RD * k,
                       tau_D=tau, tau_lo=tau / kt, tau_hi=tau * kt, C_bulk_mF=C_fit * 1e3, C_CV25_mF=C * 1e3, T_mm=S["T_mm"], A_cm2=A,
                       kappa_S_cm=l / (RD * A), kappa_lo=l / (RD * k * A), kappa_hi=l / (RD / k * A), D_cm2_s=l ** 2 / tau, D_lo=l ** 2 / (tau * kt), D_hi=l ** 2 / (tau / kt),
                       R_D_ci_factor=k, tau_ci_factor=kt)
            rows.append(row); FT[(s, mode)] = (f, Z, unpack(best.x))
F = pd.DataFrame(rows); F.to_csv(OUT / "ion_path.csv", index=False, float_format="%.4g"); pd.set_option("display.width", 250)
print(F[["piece", "mode", "rms_pct", "R_D", "R_D_ci_factor", "tau_D", "tau_ci_factor", "C_bulk_mF", "C_CV25_mF", "kappa_S_cm", "D_cm2_s"]].to_string(float_format=lambda v: f"{v:.3g}"))
# figure: R_D, kappa, D with 95 % CI, C-fixed fit (filled) vs free fit (open)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8)); KEYS = [("R_D", "R_D_lo", "R_D_hi", "R$_D$: ionic resistance of the film (Ω)"), ("kappa_S_cm", "kappa_lo", "kappa_hi", "Effective ionic conductivity κ (S cm$^{-1}$)"), ("D_cm2_s", "D_lo", "D_hi", "Effective D = (T/2)²/τ$_D$ (cm² s$^{-1}$)")]
order = [s for ss in GROUPS.values() for s in ss]; gof = {s: g for g, ss in GROUPS.items() for s in ss}
for a, (c, l_, h_, lab) in zip(ax, KEYS):
    for i, s in enumerate(order):
        for mode, dx in (("free", -0.15), ("C-fixed", 0.15)):
            r = F[(F.piece == s) & (F["mode"] == mode)].iloc[0]; lo_, hi_ = max(r[l_], 1e-30), min(r[h_], 1e30)
            ok = r.tau_ci_factor <= 2.5                                          # free fit counts as determined if tau is known to within 2.5x (95 %)
            col = GC[gof[s]] if (mode == "free" and ok) else "0.6"; mfc = col if mode == "free" else "white"
            a.errorbar(i + dx, r[c], yerr=[[r[c] - lo_], [hi_ - r[c]]], fmt="o" if mode == "free" else "s", ms=5, mfc=mfc, mec=col, color=col, capsize=2, lw=0.8)
    a.set_yscale("log"); a.set_xticks(range(len(order))); a.set_xticklabels([SAMPLES[s]["short"].replace("#", "") for s in order], rotation=35, ha="right", fontsize=8); a.set_title(lab, fontsize=10)
    ylo, yhi = a.get_ylim(); a.set_ylim(max(ylo, F[c].min() / 300), min(yhi, F[c].max() * 300))
fig.text(0.5, -0.06, "Circles: free fit, all 67 points (coloured = τ$_D$ determined within 2.5×; grey = not determined).  Grey squares: sensitivity check with C$_{bulk}$ fixed to the CV value (2.5 mV/s).  Bars: 95 % CI.  Slab geometry, both faces open.", ha="center", fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT / "ion_path.png", dpi=150, bbox_inches="tight")
