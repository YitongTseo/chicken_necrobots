"""Compare two arrangements of the same elements on all 15 before-EIS spectra (all 67 points):
 nested  (fitted so far):        Rs + [ CPE || (Rct + Z_d) ]
 series  (Albery & Mount 1994, eqn 28-29 with R1 -> 0, i.e. electrons much more mobile than ions; Rct at the electrode/polymer contact):
                                 Rs + (Rct || CPE) + Z_d
Z_d = finite reflective diffusion R_D coth(sqrt(j w tau))/sqrt(j w tau).  Same weighting / restarts as eis_madden_rct_all.py.
Output: results/eis_madden/albery_compare.csv, albery_compare.png"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import least_squares
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS
OUT = RESULTS / "eis_madden"
PIECES = ["along", "along_2", "along_3", "along_4", "against", "against_2", "against_3", "pure_ppy", "pure_ppy_2", "pure_ppy_3", "pure_ppy_4", "decell", "decell_2", "decell_3", "decell_4"]
sp = pd.read_csv(RESULTS / "eis/eis_spectra.csv"); sp = sp[sp.stage == "before"]
def zd(w, RD, tau): s = np.sqrt(1j * w * tau); return RD / (s * np.tanh(s))
def nested(p, w): Rs, Q, n, Rct, RD, tau = p; return Rs + 1 / (Q * (1j * w) ** n + 1 / (Rct + zd(w, RD, tau)))
def series(p, w): Rs, Q, n, Rct, RD, tau = p; return Rs + 1 / (Q * (1j * w) ** n + 1 / Rct) + zd(w, RD, tau)
LOGM = np.array([False, True, False, True, True, True]); rng = np.random.default_rng(1)
def fit(model, f, Z, z50):
    lo = np.array([0.3 * z50, 1e-7, 0.2, 1, 1, 0.05]); hi = np.array([1.05 * z50, 1.0, 1.0, 1e6, 1e6, 1e4]); L, Hh = np.where(LOGM, np.log10(lo), lo), np.where(LOGM, np.log10(hi), hi); w = 2 * np.pi * f
    def to(x): q = x.copy(); q[LOGM] = 10 ** q[LOGM]; return q
    def res(x): r = (model(to(x), w) - Z) / np.abs(Z); return np.r_[r.real, r.imag]
    best = min((least_squares(res, L + rng.random(6) * (Hh - L), bounds=(L, Hh), max_nfev=5000) for _ in range(30)), key=lambda r: r.cost)
    at = np.isclose(best.x, L, rtol=1e-3, atol=1e-4) | np.isclose(best.x, Hh, rtol=1e-3, atol=1e-4)
    return to(best.x), np.sqrt(np.mean(best.fun ** 2)) * 100, ",".join(k for k, b in zip(["Rs", "Q", "n", "Rct", "RD", "tau"], at) if b)
rows, FT = [], {}
for s in PIECES:
    d = sp[sp["sample"] == s].sort_values("f_Hz"); f = d.f_Hz.values; Z = d.Zre_ohm.values - 1j * d.Zim_ohm.values; z50 = d.Zre_ohm.values[np.argmax(f)]
    for name, mdl in (("nested", nested), ("series", series)):
        p, rms, b = fit(mdl, f, Z, z50); FT[(s, name)] = (f, Z, p, mdl)
        rows.append(dict(piece=s, model=name, rms_pct=rms, bounds=b, Rs=p[0], n=p[2], Rct=p[3], R_D=p[4], tau_D=p[5], C_bulk_mF=p[5] / p[4] * 1e3))
F = pd.DataFrame(rows); F.to_csv(OUT / "albery_compare.csv", index=False, float_format="%.4g")
pd.set_option("display.width", 220); print(F.pivot(index="piece", columns="model", values="rms_pct").loc[PIECES].round(2).to_string())
print(F[F.model == "series"].to_string(float_format=lambda v: f"{v:.3g}"))
fig, ax = plt.subplots(5, 3, figsize=(12, 13)); ax = ax.flat
for a, s in zip(ax, PIECES):
    f, Z, *_ = FT[(s, "nested")]; a.loglog(f, np.abs(Z), "o", ms=2.5, mfc="white", mec="0.3")
    for name, cl, ls in (("nested", "#2a6fbb", "-"), ("series", "#c0392b", "--")):
        _, _, p, mdl = FT[(s, name)]; ff = np.logspace(-2, np.log10(5e4), 300); r = F[(F.piece == s) & (F.model == name)].rms_pct.iloc[0]
        a.loglog(ff, np.abs(mdl(p, 2 * np.pi * ff)), color=cl, ls=ls, lw=1, label=f"{name}: {r:.1f} %")
    a.set_title(SAMPLES[s]["short"] + (" (round 1)" if s in ("along", "against", "pure_ppy", "decell") else ""), fontsize=9); a.legend(fontsize=7)
fig.suptitle("|Z|: nested Rs+[CPE||(Rct+Z_d)] (blue) vs series Rs+(Rct||CPE)+Z_d (red, Albery & Mount R1→0 limit)", y=1.0); fig.tight_layout(); fig.savefig(OUT / "albery_compare.png", dpi=120)
