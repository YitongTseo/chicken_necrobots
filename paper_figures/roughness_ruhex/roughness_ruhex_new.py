"""NEW-PAIR version of roughness_ruhex.py (Yitong 2026-12-16): PPy #2 (12.15, meas 9-16) and ALONG #2 (12.16, meas 1-8), window 0..-0.45 V,
rates 100/50/10/5/2/1/0.5/0.25 mV/s from the session methods; areas (Yitong 2026-12-16, two-sided): PPy #2 2 x 89.5 mm2 = 1.79 cm2, ALONG #2 2 x 36.8 mm2 = 0.736 cm2.
FIXES 2026-12-16: (1) the 5 mV/s block of the new runs is sampled at 0.08 mV, not 1 mV -> subsample to ~1 mV and take dt from the ACTUAL step (the old code
assumed 1 mV everywhere, i.e. simulated 5 mV/s ~13x too slow); (2) Butler-Volmer kinetics (k0, alpha 0.5) instead of Nernstian: dEp grows 78 -> 174 mV with rate.  Same model and fit as below.
Original description:
Surface roughness from [Ru(NH3)6]Cl3 CVs (5 mM, 12.05.26): pure PPy film (A_geo 0.27 cm2, both faces) and an ALONG PPy-tissue piece (0.22 cm2).
Data: 12.05.26_roughness_RuHex/data/12.05.26-CV_curves_roughness_experiments_ALONG_tissue_finished_beforethat_purePPY_same_surface_area.csv
      CV[1]-[9] = PPy (17:11-18:37), CV[10] = ALONG 20 x 10 mV/s conditioning, CV[11]-[20] = ALONG (20:49-23:09); CV[0] 16:25 = test, not used.
      Window 0 -> -0.4 -> 0 V.  Scan rates are not in the export; the stamp gaps fit 61 s + n_scans x 0.8 V / v exactly for
      v = 100, 50, 20, 10, 5, 2, 1, 0.5 (+0.25 for ALONG) mV/s (100/50 mV/s: 4 scans, 20-1 mV/s: 2, slower: 1).  The last block of each piece has no
      following stamp (rate unknown) and is not used.
WHY NOT RANDLES-SEVCIK DIRECTLY: no peak is resolved.  The direction-averaged current rises almost linearly with E across the window and the
      half-difference (capacitive) current of the PPy film hardly changes with rate: the wave is throttled by uncompensated resistance R_u ~ 1 kohm
      (100 uA x 1 kohm = 0.1 V of a 0.4 V window), so the electrode never sees the whole wave and peak heights do not measure area.
MODEL (fitted jointly to 5, 10, 20, 50, 100 mV/s, last scan of each block; every scan of the block simulated from 0 V):
      E_true = E_app - R_u (i_F + i_C + i_bg);  i_C = C dE_true/dt;  i_bg = G (E_true - E_l)  (PPy's own redox / leak as a linear background)
      i_F: reversible 1-e reduction, planar semi-infinite diffusion (semi-integral, G1 weights): I(t) = -F A sqrt(D) c* / (1 + exp(f (E_true - E0)))
      D = 8.4e-6 cm2/s, c* = 5 mM, T = 295 K.  A = electroactive area seen by diffusion on the CV time scale (diffusion layer sqrt(D t) ~ 20-60 um).
      Roughness factor RF = A / A_geo.  A scales as D^-1/2: D = 5.5e-6 -> A x 1.24; 9.1e-6 -> x 0.96.  The ALONG/PPy ratio does not depend on D.
      Slow scans (<= 2 mV/s) are not fitted: they reach a steady state (natural convection), not semi-infinite diffusion.
      Profile: A fixed on a grid, the other five parameters refitted -> range where the cost rises <= 10 % (shown as the bar).
Outputs: roughness_ruhex.{png,pdf,svg}, roughness_ruhex_new_fit.csv, roughness_ruhex_new_profile.csv, roughness_ruhex_current_vs_rate.csv
      Last blocks (PPy CV[9], ALONG CV[20]) have no following stamp; rate inferred from the capacitive half-gap vs the local trend of the known rates:
      PPy 0.2-0.3 (shown as 0.25), ALONG ~0.09 (shown as 0.1, matches Yitong's recollection of 0.1 mV/s). Plotted, not fitted.
Run: /opt/miniconda3/bin/python paper_figures/roughness_ruhex/roughness_ruhex.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib, numba
from scipy.optimize import least_squares
from scipy.special import gammaln
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "11.03.26_BIG_DATA_MARATHON/code")); from marathon_pipeline import load_pot
sys.path.insert(0, str(OUT.parent)); from piece_set import GCOL
NEW = ROOT / "12.15.26_roughness_RuHex/data"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 5.5, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "lines.linewidth": 0.7, "axes.grid": False, "axes.spines.top": True, "axes.spines.right": True, "axes.edgecolor": "black", "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
R8 = [100, 50, 10, 5, 2, 1, 0.5, 0.25]
PIECES = {"PPy": dict(meas=dict(zip(range(9, 17), R8)), Ageo=1.79, label="PPy film", file=NEW / "12.16.26-pure-ppy-roughness-cv-honestlylooksgreat.csv"),
          "ALONG": dict(meas=dict(zip(range(1, 9), R8)), Ageo=0.736, label="ALONG", file=NEW / "12.16-along-tissue-roughness-cv-taketwo.csv")}
INFERRED = set()   # last block of each run: no following stamp; rate from the loop half-gap vs the local trend of the known rates (PPy 0.2-0.3, ALONG ~0.09)
FIT_RATES = (100, 50, 10, 5)
F = 96485.0; fR = F / (8.314 * 295); D = 8.4e-6; CS = 5e-6; SUB = 4          # mol cm-3; 4 mV steps in the simulation
BLS = {k: load_pot(str(P["file"])) for k, P in PIECES.items()}; BL = None


@numba.njit(cache=True)
def _ifar(Et, E0, fR, Ilim, sq, H, kA):
    """faradaic current (negative = reduction) at E_true: Butler-Volmer, alpha 0.5, semi-integral surface concentrations; kA = F A k0 c*"""
    x = min(max(fR * (Et - E0), -60.0), 60.0); Kf = kA * np.exp(-0.5 * x); Kb = kA * np.exp(0.5 * x)
    xr = (Kf + (Kf + Kb) * sq * H / Ilim) / (1.0 + (Kf + Kb) * sq / Ilim)
    return -xr


@numba.njit(cache=True)
def _simk(E_app, dt, Ilim, Ru, C, E0, G, El, fR, w, kA):
    n = len(E_app); iF = np.zeros(n); itot = np.zeros(n); Ep = E_app[0]; Et = E_app[0]; sq = np.sqrt(dt)
    for k in range(n):
        H = 0.0
        for j in range(1, k + 1): H += w[j] * iF[k - j]
        Hn = H                                                            # history term as in _sim (sum of past iF, negative = reduction); reversible limit checked
        for it in range(80):
            f0 = _ifar(Et, E0, fR, Ilim, sq, Hn, kA); g = Et - (E_app[k] - Ru * (f0 + C * (Et - Ep) / dt + G * (Et - El)))
            f1 = _ifar(Et + 1e-6, E0, fR, Ilim, sq, Hn, kA); dg = 1.0 + Ru * ((f1 - f0) / 1e-6 + C / dt + G)
            step = g / dg; step = min(max(step, -0.05), 0.05); Et -= step
            if abs(step) < 1e-8: break
        ifk = _ifar(Et, E0, fR, Ilim, sq, Hn, kA); iF[k] = ifk; itot[k] = ifk + C * (Et - Ep) / dt + G * (Et - El); Ep = Et
    return itot


@numba.njit(cache=True)
def _sim(E_app, dt, Ilim, Ru, C, E0, G, El, fR, w):
    n = len(E_app); iF = np.zeros(n); itot = np.zeros(n); Ep = E_app[0]; Et = E_app[0]; sq = np.sqrt(dt)
    for k in range(n):
        H = 0.0
        for j in range(1, k + 1): H += w[j] * iF[k - j]
        for it in range(60):                                             # Newton on E_true (residual is monotonic in E_true)
            x = min(max(fR * (Et - E0), -60.0), 60.0); S = 1.0 / (1.0 + np.exp(x))
            ifk = -(Ilim * S / sq) - H; g = Et - (E_app[k] - Ru * (ifk + C * (Et - Ep) / dt + G * (Et - El)))
            step = g / (1.0 + Ru * (Ilim / sq * fR * S * (1 - S) + C / dt + G)); step = min(max(step, -0.05), 0.05); Et -= step
            if abs(step) < 1e-7: break
        x = min(max(fR * (Et - E0), -60.0), 60.0); S = 1.0 / (1.0 + np.exp(x)); ifk = -(Ilim * S / sq) - H
        iF[k] = ifk; itot[k] = ifk + C * (Et - Ep) / dt + G * (Et - El); Ep = Et
    return itot


def simulate(E_app, v, A, Ru, C, E0, G, El, k0, dE):
    n = len(E_app); w = np.exp(gammaln(np.arange(n) + 0.5) - gammaln(0.5) - gammaln(np.arange(n) + 1))
    return _simk(E_app, dE / v, F * A * np.sqrt(D) * CS, Ru, C, E0, G, El, fR, w, F * A * k0 * CS)


def block(m, rate, name):
    sc = sorted([b for b in BLS[name] if b["meas"] == m], key=lambda b: b["scan"])
    st = np.median(np.abs(np.diff(sc[0]["x"]))); sub = max(1, int(round(SUB * 1e-3 / st)))     # ~4 mV steps whatever the recorded step
    E = np.concatenate([b["x"] for b in sc])[::sub]
    return dict(v=rate / 1000, dE=st * sub, E=E, i=np.concatenate([b["i_uA"] for b in sc])[::sub] * 1e-6, nl=len(sc[-1]["x"][::sub]),
                Ef=sc[-1]["x"], if_=sc[-1]["i_uA"] * 1e-6, nscan=len(sc))
unpack = lambda p: (np.exp(p[0]), np.exp(p[1]), np.exp(p[2]), p[3], p[4] * 1e-4, p[5], np.exp(p[6]))   # ..., k0 (cm/s)


def resid(p, B):
    A, Ru, C, E0, G, El, k0 = unpack(p)
    return np.concatenate([(simulate(b["E"], b["v"], A, Ru, C, E0, G, El, k0, b["dE"]) - b["i"])[-b["nl"]:] / np.ptp(b["i"][-b["nl"]:]) for b in B])


FIT, PROF, SIM = [], [], {}
for name, P in PIECES.items():
    B = [block(m, r, name) for m, r in P["meas"].items() if r in FIT_RATES]; best = None
    for A0 in (0.5, 1, 3):
        for R0 in (30, 300, 1000):
            r = least_squares(resid, [np.log(A0 * P["Ageo"]), np.log(R0), np.log(5e-3), -0.18, 0.0, -0.2, np.log(1e-2)], args=(B,), max_nfev=300, x_scale=[1, 1, 1, 0.05, 1, 0.05, 1])
            if best is None or r.cost < best.cost: best = r
    p = best.x; A, Ru, C, E0, G, El, k0 = unpack(p); rms = np.sqrt(np.mean(best.fun ** 2))
    for lnA in np.log(A) + np.linspace(-1.0, 1.0, 17):                   # profile over A (x 0.37 .. x 2.7)
        r = least_squares(lambda q: resid(np.r_[lnA, q], B), p[1:], max_nfev=200, x_scale=[1, 1, 0.05, 1, 0.05, 1])
        PROF.append(dict(piece=name, A_cm2=np.exp(lnA), RF=np.exp(lnA) / P["Ageo"], cost=r.cost, cost_rel=r.cost / best.cost))
    pr = pd.DataFrame([q for q in PROF if q["piece"] == name]); ok = pr[pr.cost_rel <= 1.10]
    FIT.append(dict(piece=name, A_geo_cm2=P["Ageo"], A_cm2=A, RF=A / P["Ageo"], RF_lo=ok.RF.min(), RF_hi=ok.RF.max(), Ru_ohm=Ru, C_mF=C * 1e3, E0_V=E0,
                    G_mS=G * 1e3, E_l_V=El, k0_cm_s=k0, rms_frac_of_loop=rms, D_cm2_s=D, c_mM=CS * 1e6))
    SIM[name] = {r_: (b["E"][-b["nl"]:], simulate(b["E"], b["v"], A, Ru, C, E0, G, El, k0, b["dE"])[-b["nl"]:]) for r_, b in zip([r for r in P["meas"].values() if r in FIT_RATES], B)}
FIT = pd.DataFrame(FIT); FIT.round(5).to_csv(OUT / "roughness_ruhex_new_fit.csv", index=False); pd.DataFrame(PROF).round(5).to_csv(OUT / "roughness_ruhex_new_profile.csv", index=False)
print(FIT.round(3).to_string(index=False))


# ---- figure (as roughness_ruhex, Yitong's screenshot layout): CVs PPy | ALONG + rate colour bar | RF bar | fit-cost profile
RATES = sorted({r for P in PIECES.values() for r in P["meas"].values()})
CM = plt.get_cmap("viridis"); RN = matplotlib.colors.LogNorm(min(RATES), 100); col = lambda r: CM(0.92 * RN(r)); PR = pd.DataFrame(PROF)
fig = plt.figure(figsize=(6.9, 2.0)); W, H = fig.get_size_inches()
ax = [fig.add_axes([(0.5 + 1.42 * k) / W, 0.36 / H, 1.3 / W, 1.42 / H]) for k in range(2)]
for a, (name, P) in zip(ax, PIECES.items()):
    for m, r in sorted(P["meas"].items(), key=lambda kv: -kv[1]):
        b = block(m, r, name); a.plot(b["Ef"], b["if_"] * 1e3 / P["Ageo"], color=col(r), lw=0.6, zorder=2)
        if r in SIM[name]: E_, s_ = SIM[name][r]; a.plot(E_, s_ * 1e3 / P["Ageo"], color="0.1", lw=0.45, dashes=(2.5, 1.5), zorder=3)
    a.set_xlim(-0.47, 0.02); a.set_xticks([-0.4, -0.2, 0]); a.set_xticklabels(["−0.4", "−0.2", "0"]); a.set_xlabel("E (V vs Ag/AgCl)")
    a.set_title(P["label"], pad=3, color=GCOL[name])
ax[0].set_ylabel("j (mA cm$^{-2}$)"); yl = (min(a.get_ylim()[0] for a in ax), max(a.get_ylim()[1] for a in ax)); [a.set_ylim(*yl) for a in ax]
plt.setp(ax[1].get_yticklabels(), visible=False)
ca = fig.add_axes([3.27 / W, 0.5 / H, 0.05 / W, 1.15 / H])
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=matplotlib.colors.ListedColormap([col(r) for r in RATES])), cax=ca, ticks=(np.arange(len(RATES)) + 0.5) / len(RATES))
cb.ax.set_yticklabels([f"{r:g}" for r in RATES], fontsize=5); cb.ax.set_title("mV s$^{-1}$", fontsize=5, pad=3, loc="left"); cb.outline.set_linewidth(0.4); cb.ax.tick_params(size=0, pad=1.5)
a = fig.add_axes([4.25 / W, 0.36 / H, 0.75 / W, 1.42 / H])
for k, (_, r) in enumerate(FIT.iterrows()):
    a.bar(k, r.RF, width=0.62, color=GCOL[r.piece]); a.errorbar(k, r.RF, yerr=[[r.RF - r.RF_lo], [r.RF_hi - r.RF]], color="0.15", elinewidth=0.6, capsize=1.8, capthick=0.6)
a.axhline(1, color="0.5", lw=0.5, ls=":", zorder=0); a.set_xticks([0, 1]); a.set_xticklabels(["PPy", "ALONG"]); a.set_xlim(-0.6, 1.6); a.set_ylim(0, None)
a.set_ylabel("Roughness factor (A$_{ea}$ / A$_{geo}$)"); a.tick_params(axis="x", top=False, length=0)
a = fig.add_axes([5.6 / W, 0.36 / H, 1.2 / W, 1.42 / H])
for name in PIECES:
    d = PR[PR.piece == name]; a.plot(d.RF, d.cost_rel, "o-", color=GCOL[name], ms=2.2, lw=0.7, mec="white", mew=0.3)
a.axhline(1.10, color="0.5", lw=0.5, ls=":"); a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("Roughness factor (fixed)"); a.set_ylabel("Fit cost / best")
a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
a.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([1, 3, 10, 30, 100])); a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator()); a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
for x_, l_ in ((0.05, "a"), (4.0, "b"), (5.25, "c")): fig.text(x_ / W, 1.93 / H, l_, fontsize=8, fontweight="bold")
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"roughness_ruhex_new.{e}", bbox_inches="tight")

fig, axs = plt.subplots(2, 4, figsize=(8, 3.6)); 
for row, (name, P) in enumerate(PIECES.items()):
    for c_, r in enumerate(FIT_RATES):
        m = [m for m, rr in P["meas"].items() if rr == r][0]; b = block(m, r, name); a = axs[row, c_]
        a.plot(b["E"][-b["nl"]:], b["i"][-b["nl"]:] * 1e3 / P["Ageo"], color=GCOL[name], lw=0.8); E_, s_ = SIM[name][r]; a.plot(E_, s_ * 1e3 / P["Ageo"], "k--", lw=0.6)
        a.set_title(f"{P['label']} {r:g} mV/s", fontsize=6)
fig.tight_layout(); fig.savefig(OUT / "roughness_ruhex_new_fit_check.png", dpi=200)
