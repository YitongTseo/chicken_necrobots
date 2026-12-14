"""Clean tau-profile figure for the pieces used in tau_vs_thickness: PPy 1 (round 1), PPy 4, ALONG 2-4, AGAINST 2-3.
Top: fit error (relative to the best) when tau_D is fixed at each value and everything else refitted (from tau_profile*.csv).
Bottom: phase data with the fit at the best tau_D (solid) and at 10x that tau_D (dashed); the two separate only where the data can tell them apart.
No shading, no annotations.  Output results/eis_madden/tau_profile_selected.{png,pdf}"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import least_squares
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS
OUT = RESULTS / "eis_madden"
PIECES = ["pure_ppy", "pure_ppy_4", "along_2", "along_3", "along_4", "against_2", "against_3"]
NAME = {"pure_ppy": "PPy 1", "pure_ppy_4": "PPy 4", "along_2": "ALONG 2", "along_3": "ALONG 3", "along_4": "ALONG 4", "against_2": "AGAINST 2", "against_3": "AGAINST 3"}
GC = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "PPy": "#3b3b3b"}; GRP = lambda s: "ALONG" if s.startswith("along") else "AGAINST" if s.startswith("against") else "PPy"
P = pd.concat([pd.read_csv(OUT / "tau_profile.csv"), pd.read_csv(OUT / "tau_profile_round1.csv")])
sp = pd.read_csv(RESULTS / "eis/eis_spectra.csv"); sp = sp[sp.stage == "before"]; rng = np.random.default_rng(5)
def zd(w, RD, tau): s = np.sqrt(1j * w * tau); return RD / (s * np.tanh(s))
def model(Rs, Q, n, Rct, RD, tau, w): return Rs + 1 / (Q * (1j * w) ** n + 1 / (Rct + zd(w, RD, tau)))
def fit_at(f, Z, tau, z50):
    w = 2 * np.pi * f; lo, hi = [0.3 * z50, -7, 0.2, 0, 0], [1.05 * z50, 0, 1, 6, 6]
    res = lambda x: np.r_[((model(x[0], 10 ** x[1], x[2], 10 ** x[3], 10 ** x[4], tau, w) - Z) / np.abs(Z)).real, ((model(x[0], 10 ** x[1], x[2], 10 ** x[3], 10 ** x[4], tau, w) - Z) / np.abs(Z)).imag]
    b = min((least_squares(res, np.array(lo) + rng.random(5) * (np.array(hi) - np.array(lo)), bounds=(lo, hi), max_nfev=4000) for _ in range(15)), key=lambda r: r.cost); return b.x
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(2, len(PIECES), figsize=(2.3 * len(PIECES), 5.2), sharey="row")
for j, s in enumerate(PIECES):
    q = P[P.piece == s]; c = GC[GRP(s)]; rmin = q.rms.min(); tb = q.tau[q.rms.idxmin()]
    a = ax[0, j]; a.semilogx(q.tau, q.rms / rmin, "o-", color=c, ms=2.5, lw=1); a.axhline(1.05, color="0.6", ls=":", lw=0.8)
    a.set_title(NAME[s], fontsize=9); a.set_xlabel("τ$_D$ fixed at (s)"); a.set_ylim(0.95, 2.0)
    d = sp[sp["sample"] == s].sort_values("f_Hz"); f = d.f_Hz.values; Z = d.Zre_ohm.values - 1j * d.Zim_ohm.values; z50 = d.Zre_ohm.values[-1]
    a = ax[1, j]; a.semilogx(f, d.negphase_deg, "o", ms=2.2, mfc="white", mec=c, mew=0.6); ff = np.logspace(-4, np.log10(5e4), 400)
    for mult, ls, col in ((1, "-", c), (10, "--", "0.5")):
        x = fit_at(f, Z, tb * mult, z50); Zf = model(x[0], 10 ** x[1], x[2], 10 ** x[3], 10 ** x[4], tb * mult, 2 * np.pi * ff)
        a.semilogx(ff, -np.degrees(np.angle(Zf)), color=col, ls=ls, lw=1, label=f"τ$_D$ = {tb * mult:.3g} s")
    a.axvline(0.01, color="0.75", lw=0.6); a.set_xlim(1e-4, 5e4); a.set_xlabel("f (Hz)"); a.legend(fontsize=6.5, loc="upper right", frameon=False)
ax[0, 0].set_ylabel("Fit error / best fit error"); ax[1, 0].set_ylabel("−phase (°)")
fig.tight_layout(); [fig.savefig(OUT / f"tau_profile_selected.{e}", dpi=160) for e in ("png", "pdf")]
