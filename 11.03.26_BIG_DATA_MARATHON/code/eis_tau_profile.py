"""Why only some pieces have a determined diffusion time: PROFILE of the fit quality vs tau_D.
For each piece, tau_D is fixed at 30 values (0.3-3000 s) and everything else (Rs, Q, n, Rct, R_D) is refitted on all 67 points.
A determined tau gives a sharp dip; an undetermined one gives a flat floor that runs off to long tau.
Also: where the diffusion 'knee' f = 1/(2 pi tau) falls relative to the measured range (>= 0.01 Hz), and D_eff vs thickness.
Outputs results/eis_madden/{tau_profile.png, tau_profile.csv, D_vs_thickness.png}"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import least_squares
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS
OUT = RESULTS / "eis_madden"
R1 = "--round1" in sys.argv; R4 = "--round4" in sys.argv          # --round4 (2026-12-10): AGAINST 4, PPy 5, PPy 6 -> tau_profile_round4.*
PIECES = {"against_4": "AGAINST", "pure_ppy_5": "PPy film", "pure_ppy_6": "PPy film"} if R4 else {"along": "ALONG", "against": "AGAINST", "pure_ppy": "PPy film"} if R1 else {"along_2": "ALONG", "along_3": "ALONG", "along_4": "ALONG", "against_2": "AGAINST", "against_3": "AGAINST", "pure_ppy_2": "PPy film", "pure_ppy_4": "PPy film"}
GC = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "PPy film": "#3b3b3b"}
sp = pd.read_csv(RESULTS / "eis/eis_spectra.csv"); sp = sp[sp.stage == "before"]; rng = np.random.default_rng(11)
def zd(w, RD, tau): s = np.sqrt(1j * w * tau); return RD / (s * np.tanh(s))
def model(Rs, Q, n, Rct, RD, tau, w): return Rs + 1 / (Q * (1j * w) ** n + 1 / (Rct + zd(w, RD, tau)))
TAUS = np.logspace(np.log10(0.3), np.log10(3000), 30); rows = []; BEST = {}
for s in PIECES:
    d = sp[sp["sample"] == s].sort_values("f_Hz"); f = d.f_Hz.values; w = 2 * np.pi * f; Z = d.Zre_ohm.values - 1j * d.Zim_ohm.values; z50 = d.Zre_ohm.values[-1]
    lo, hi = [0.3 * z50, -7, 0.2, 0, 0], [1.05 * z50, 0, 1, 6, 6]; prev = None
    for tau in TAUS:
        def res(x): r = (model(x[0], 10 ** x[1], x[2], 10 ** x[3], 10 ** x[4], tau, w) - Z) / np.abs(Z); return np.r_[r.real, r.imag]
        starts = [np.array(lo) + rng.random(5) * (np.array(hi) - np.array(lo)) for _ in range(10)] + ([prev] if prev is not None else [])
        b = min((least_squares(res, x0, bounds=(lo, hi), max_nfev=4000) for x0 in starts), key=lambda r: r.cost); prev = b.x
        rows.append(dict(piece=s, tau=tau, rms=np.sqrt(np.mean(b.fun ** 2)) * 100, RD=10 ** b.x[4], x=b.x))
P = pd.DataFrame(rows); P.drop(columns="x").to_csv(OUT / f"tau_profile{'_round1' if R1 else '_round4' if R4 else ''}.csv", index=False, float_format="%.4g")
fig, ax = plt.subplots(2, len(PIECES), figsize=(2.6 * len(PIECES), 6.2), sharey="row")
for j, s in enumerate(PIECES):
    q = P[P.piece == s]; c = GC[PIECES[s]]; rmin = q.rms.min(); tb = q.tau[q.rms.idxmin()]
    a = ax[0, j]; a.semilogx(q.tau, q.rms / rmin, "o-", color=c, ms=3, lw=1); a.axhline(1.1, color="0.6", ls=":", lw=0.8)
    a.set_title(SAMPLES[s]["short"].replace("#", "") + (" (round 1)" if R1 else ""), fontsize=10); a.set_xlabel("τ$_D$ fixed at (s)"); a.set_ylim(0.95, 2.0)
    ok = q[q.rms / rmin <= 1.1].tau; det = ok.max() / ok.min() < 10 and ok.max() < TAUS[-1] * 0.9 and ok.min() > TAUS[0] * 1.1
    a.text(0.5, 0.92, ("determined" if det else "NOT determined") + f"\n{ok.min():.2g}–{ok.max():.3g} s within 10 %", transform=a.transAxes, ha="center", va="top", fontsize=8, color=c if det else "#c0392b")
    a.axvspan(TAUS[0], 1 / (2 * np.pi * 0.01), color="#eef3f7", lw=0, zorder=0)
    # bottom: phase data + model at best tau and at tau x 10
    d = sp[sp["sample"] == s].sort_values("f_Hz"); f = d.f_Hz.values; a = ax[1, j]
    a.semilogx(f, d.negphase_deg, "o", ms=2.5, mfc="white", mec=c)
    ff = np.logspace(-4, np.log10(5e4), 400)
    for mult, ls, lab in ((1, "-", "best τ"), (10, "--", "τ × 10")):
        tt = TAUS[np.argmin(abs(np.log(TAUS / (tb * mult))))]; x = q[np.isclose(q.tau, tt)].x.iloc[0]
        Zf = model(x[0], 10 ** x[1], x[2], 10 ** x[3], 10 ** x[4], tt, 2 * np.pi * ff); a.semilogx(ff, -np.degrees(np.angle(Zf)), color=c if mult == 1 else "0.5", ls=ls, lw=1, label=f"{lab} ({tt:.3g} s)")
    a.axvspan(1e-4, 0.01, color="#f3e3e3", lw=0); a.axvline(1 / (2 * np.pi * tb), color=c, ls=":", lw=1); a.set_xlim(1e-4, 5e4); a.set_xlabel("f (Hz)"); a.legend(fontsize=7, loc="upper right")
ax[0, 0].set_ylabel("rms error / best rms"); ax[1, 0].set_ylabel("−phase (°)")
fig.suptitle("Top: fit error when τ$_D$ is forced to each value (all other parameters refitted). A sharp dip = τ$_D$ determined; a flat floor = not.  Blue band: τ$_D$ whose knee f = 1/(2πτ) lies inside the data (≥ 0.01 Hz).\nBottom: phase data with the best fit and a fit forced to 10× longer τ$_D$; pink = below the lowest measured frequency; dotted line = knee of the best fit.", y=1.03, fontsize=9.5)
fig.tight_layout(); fig.savefig(OUT / f"tau_profile{'_round1' if R1 else '_round4' if R4 else ''}.png", dpi=140, bbox_inches="tight"); plt.close(fig)

# D_eff vs thickness from the PROFILE (not the Jacobian CIs of eis_ion_path.py, which were overconfident): tau range = all taus whose fit
# is within 10 % of the best rms; a range touching the scanned edge (0.3 or 3000 s) is only a bound -> drawn as an arrow
fig, a = plt.subplots(figsize=(5.4, 4.2)); T = np.logspace(np.log10(0.015), np.log10(0.25), 50)
for tau in (1, 10, 100, 1000):
    a.loglog(T * 1000, (T / 20) ** 2 / tau, color="0.85", lw=0.8); a.text(26, (0.026 / 20) ** 2 / tau, f"τ = {tau} s", fontsize=7, color="0.5", va="bottom", rotation=17)
SUM = []
for s, g in PIECES.items():
    if s == "pure_ppy_2": continue                                            # degenerate, removed (Yitong)
    q = P[P.piece == s]; rmin = q.rms.min(); ok = q[q.rms / rmin <= 1.1].tau; t0, t1, tb = ok.min(), ok.max(), q.tau[q.rms.idxmin()]
    lo_edge, hi_edge = t0 <= TAUS[0] * 1.01, t1 >= TAUS[-1] * 0.99; l2 = (SAMPLES[s]["T_mm"] / 20) ** 2; Tum = SAMPLES[s]["T_mm"] * 1000; c = GC[g]
    Dhi, Dlo = l2 / t0, l2 / t1
    if not lo_edge and not hi_edge: a.errorbar(Tum, l2 / tb, yerr=[[l2 / tb - Dlo], [Dhi - l2 / tb]], fmt="o", ms=7, color=c, capsize=3); kind = "determined"
    elif hi_edge: a.annotate("", xy=(Tum, Dhi / 6), xytext=(Tum, Dhi), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2)); a.plot(Tum, Dhi, "_", color=c, ms=12, mew=2); kind = "upper bound on D"
    else: a.annotate("", xy=(Tum, Dlo * 6), xytext=(Tum, Dlo), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2)); a.plot(Tum, Dlo, "_", color=c, ms=12, mew=2); kind = "lower bound on D"
    a.annotate(SAMPLES[s]["short"].replace("#", ""), (Tum, l2 / tb if kind == "determined" else (Dhi if hi_edge else Dlo)), xytext=(7, -10 if s == "against_3" else 3), textcoords="offset points", fontsize=7.5, color=c)
    SUM.append(dict(piece=s, T_um=Tum, tau_best=tb, tau_lo=t0, tau_hi=t1, kind=kind, D_lo=Dlo, D_hi=Dhi))
pd.DataFrame(SUM).to_csv(OUT / f"D_vs_thickness{'_round1' if R1 else '_round4' if R4 else ''}.csv", index=False, float_format="%.3g"); print(pd.DataFrame(SUM).to_string(float_format=lambda v: f"{v:.3g}"))
a.set_xlim(20, 400); a.set_ylim(1e-9, 3e-5); a.set_xlabel("Piece thickness (µm)"); a.set_ylabel("Effective D = (T/2)²/τ$_D$ (cm² s$^{-1}$)")
a.set_title("From the τ$_D$ profile (fits within 10 % of the best).\nDots = determined; bar + arrow = only a bound. Grey lines: equal charging time τ$_D$.", fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT / f"D_vs_thickness{'_round1' if R1 else '_round4' if R4 else ''}.png", dpi=160); plt.close(fig)
for s in PIECES:
    q = P[P.piece == s]; rmin = q.rms.min(); ok = q[q.rms / rmin <= 1.1].tau; print(s, "best tau", round(q.tau[q.rms.idxmin()], 2), "tau within 10 % of best rms:", round(ok.min(), 2), "-", round(ok.max(), 1))
