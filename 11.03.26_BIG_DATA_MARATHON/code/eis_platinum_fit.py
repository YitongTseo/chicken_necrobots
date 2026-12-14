"""Fit the bare-platinum EIS of 11.25 (same solution and day as PPy #4; before 10:00:41, after 17:11:05) - the cell's own baseline.
 M1  Rs + (CPE || Rp)                       blocking metal with a leak (no polymer)
 M2  Rs + (R1 || CPE1) + (CPE || Rp)        + a small high-frequency arc (cell / reference / contact)
Effective double-layer C from the CPE: C = (Q Rp^(1-n))^(1/n) (Hsu-Mansfeld).  All 67 points, |Z|-weighted, 40 restarts.
Compared with PPy #4 (same solution, same day) from results/eis_madden/all_before_params.csv.
Outputs results/eis/platinum_fits.png, platinum_fits.csv.   Run: /opt/miniconda3/bin/python code/eis_platinum_fit.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import least_squares
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import RESULTS
OUT = RESULTS / "eis"; sp = pd.read_csv(OUT / "platinum_spectra.csv"); rng = np.random.default_rng(3)
cpe = lambda Q, n, w: Q * (1j * w) ** n
def m1(p, w): Rs, Q, n, Rp = p; return Rs + 1 / (cpe(Q, n, w) + 1 / Rp)
def m2(p, w): Rs, R1, Q1, n1, Q, n, Rp = p; return Rs + 1 / (cpe(Q1, n1, w) + 1 / R1) + 1 / (cpe(Q, n, w) + 1 / Rp)
SPEC = {"M1": (m1, ["Rs", "Q", "n", "Rp"], [False, True, False, True], lambda z: ([0.5 * z, 1e-9, 0.3, 10], [1.05 * z, 1, 1, 1e8])),
        "M2": (m2, ["Rs", "R1", "Q1", "n1", "Q", "n", "Rp"], [False, True, True, False, True, False, True], lambda z: ([0.3 * z, 1, 1e-10, 0.3, 1e-9, 0.3, 10], [1.05 * z, 1e4, 1e-1, 1, 1, 1, 1e8]))}
rows, FT = [], {}
for st, d in sp.groupby("stage", sort=False):
    d = d.sort_values("f_Hz"); f = d.f_Hz.values; Z = d.Zre_ohm.values - 1j * d.Zim_ohm.values; w = 2 * np.pi * f; z50 = d.Zre_ohm.values[-1]
    for name, (mdl, names, logm, bnd) in SPEC.items():
        logm = np.array(logm); lo, hi = map(np.array, bnd(z50)); L, Hh = np.where(logm, np.log10(lo), lo), np.where(logm, np.log10(hi), hi)
        to = lambda x: np.where(logm, 10 ** x, x)
        res = lambda x: np.r_[((mdl(to(x), w) - Z) / np.abs(Z)).real, ((mdl(to(x), w) - Z) / np.abs(Z)).imag]
        best = min((least_squares(res, L + rng.random(len(L)) * (Hh - L), bounds=(L, Hh), max_nfev=8000) for _ in range(40)), key=lambda r: r.cost)
        p = to(best.x); at = np.isclose(best.x, L, rtol=1e-3, atol=1e-4) | np.isclose(best.x, Hh, rtol=1e-3, atol=1e-4)
        row = dict(stage=st, model=name, rms_pct=np.sqrt(np.mean(best.fun ** 2)) * 100, bounds=",".join(n for n, b in zip(names, at) if b), **dict(zip(names, p)))
        row["C_dl_uF"] = (row["Q"] * row["Rp"] ** (1 - row["n"])) ** (1 / row["n"]) * 1e6; rows.append(row); FT[(st, name)] = (f, Z, p, mdl)
F = pd.DataFrame(rows); F.to_csv(OUT / "platinum_fits.csv", index=False, float_format="%.4g"); pd.set_option("display.width", 220); print(F.to_string(float_format=lambda v: f"{v:.4g}"))
P = pd.read_csv(RESULTS / "eis_madden/all_before_params.csv"); P = P[(P.piece == "pure_ppy_4") & (P.fit_on == "all")].iloc[0]
print(f"PPy #4 same day: Rs {P.Rs_ohm:.1f}, Rct {P.Rct_ohm:.1f} ohm, C_bulk {P.C_bulk_mF:.1f} mF")
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2)); C = {"before": "#2a78d6", "after": "#eb6834"}
for (st, name), (f, Z, p, mdl) in FT.items():
    ff = np.logspace(-2, np.log10(5e4), 300); Zf = mdl(p, 2 * np.pi * ff); r = F[(F.stage == st) & (F.model == name)].rms_pct.iloc[0]; ls = "-" if name == "M2" else ":"
    if name == "M1":
        ax[0].plot(Z.real, -Z.imag, "o", ms=3, mfc="white", mec=C[st]); ax[1].loglog(f, np.abs(Z), "o", ms=3, mfc="white", mec=C[st]); ax[2].semilogx(f, -np.degrees(np.angle(Z)), "o", ms=3, mfc="white", mec=C[st])
    ax[0].plot(Zf.real, -Zf.imag, color=C[st], ls=ls, lw=1, label=f"{st}, {name}: {r:.1f} %"); ax[1].loglog(ff, np.abs(Zf), color=C[st], ls=ls, lw=1); ax[2].semilogx(ff, -np.degrees(np.angle(Zf)), color=C[st], ls=ls, lw=1)
ax[0].set_aspect("equal", adjustable="datalim"); ax[0].legend(fontsize=8)
for a, (x, y) in zip(ax, (("Z' (Ω)", "−Z'' (Ω)"), ("f (Hz)", "|Z| (Ω)"), ("f (Hz)", "−phase (°)"))): a.set_xlabel(x); a.set_ylabel(y); a.grid(alpha=.3)
ins = ax[0].inset_axes([0.55, 0.08, 0.42, 0.42])
for (st, name), (f, Z, p, mdl) in FT.items():
    ff = np.logspace(0, np.log10(5e4), 200); Zf = mdl(p, 2 * np.pi * ff)
    if name == "M1": ins.plot(Z.real[f > 1], -Z.imag[f > 1], "o", ms=2, mfc="white", mec=C[st])
    ins.plot(Zf.real, -Zf.imag, color=C[st], ls="-" if name == "M2" else ":", lw=0.8)
ins.set_xlim(170, 320); ins.set_ylim(0, 150); ins.set_title("high frequency", fontsize=7); ins.tick_params(labelsize=6)
fig.suptitle("Bare platinum, 11.25 (same solution as PPy #4).  Dotted M1: Rs + (CPE||Rp);  solid M2: + a high-frequency (R1||CPE1) arc", y=1.02)
fig.tight_layout(); fig.savefig(OUT / "platinum_fits.png", dpi=150, bbox_inches="tight")
