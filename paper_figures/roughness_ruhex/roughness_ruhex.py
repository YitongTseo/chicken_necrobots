"""Surface roughness from [Ru(NH3)6]Cl3 CVs (5 mM, 12.05.26): pure PPy film (A_geo 0.27 cm2, both faces) and an ALONG PPy-tissue piece (0.22 cm2).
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
Outputs: roughness_ruhex.{png,pdf,svg}, roughness_ruhex_fit.csv, roughness_ruhex_profile.csv, roughness_ruhex_current_vs_rate.csv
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
DATA = ROOT / "12.05.26_roughness_RuHex/data/12.05.26-CV_curves_roughness_experiments_ALONG_tissue_finished_beforethat_purePPY_same_surface_area.csv"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 5.5, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "lines.linewidth": 0.7, "axes.grid": False, "axes.spines.top": True, "axes.spines.right": True, "axes.edgecolor": "black", "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
PIECES = {"PPy": dict(meas={1: 100, 2: 50, 3: 20, 4: 10, 5: 5, 6: 2, 7: 1, 8: 0.5, 9: 0.25}, Ageo=0.27, label="PPy film"),
          "ALONG": dict(meas={11: 100, 12: 50, 13: 20, 14: 10, 15: 5, 16: 2, 17: 1, 18: 0.5, 19: 0.25, 20: 0.1}, Ageo=0.22, label="ALONG tissue")}
INFERRED = {9, 20}   # last block of each run: no following stamp; rate from the loop half-gap vs the local trend of the known rates (PPy 0.2-0.3, ALONG ~0.09)
FIT_RATES = (100, 50, 20, 10, 5)
F = 96485.0; fR = F / (8.314 * 295); D = 8.4e-6; CS = 5e-6; SUB = 4          # mol cm-3; 4 mV steps in the simulation
BL = load_pot(str(DATA))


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


def simulate(E_app, v, A, Ru, C, E0, G, El):
    n = len(E_app); w = np.exp(gammaln(np.arange(n) + 0.5) - gammaln(0.5) - gammaln(np.arange(n) + 1))
    return _sim(E_app, SUB * 1e-3 / v, F * A * np.sqrt(D) * CS, Ru, C, E0, G, El, fR, w)


def block(m, rate):
    sc = sorted([b for b in BL if b["meas"] == m], key=lambda b: b["scan"])
    return dict(v=rate / 1000, E=np.concatenate([b["x"] for b in sc])[::SUB], i=np.concatenate([b["i_uA"] for b in sc])[::SUB] * 1e-6, nl=len(sc[-1]["x"][::SUB]),
                Ef=sc[-1]["x"], if_=sc[-1]["i_uA"] * 1e-6, nscan=len(sc))
unpack = lambda p: (np.exp(p[0]), np.exp(p[1]), np.exp(p[2]), p[3], p[4] * 1e-4, p[5])


def resid(p, B):
    A, Ru, C, E0, G, El = unpack(p)
    return np.concatenate([(simulate(b["E"], b["v"], A, Ru, C, E0, G, El) - b["i"])[-b["nl"]:] / np.ptp(b["i"][-b["nl"]:]) for b in B])


FIT, PROF, SIM = [], [], {}
for name, P in PIECES.items():
    B = [block(m, r) for m, r in P["meas"].items() if r in FIT_RATES]; best = None
    for A0 in (0.5, 1, 3):
        for R0 in (300, 1000, 2500):
            r = least_squares(resid, [np.log(A0 * P["Ageo"]), np.log(R0), np.log(5e-3), -0.18, 0.0, -0.2], args=(B,), max_nfev=300, x_scale=[1, 1, 1, 0.05, 1, 0.05])
            if best is None or r.cost < best.cost: best = r
    p = best.x; A, Ru, C, E0, G, El = unpack(p); rms = np.sqrt(np.mean(best.fun ** 2))
    for lnA in np.log(A) + np.linspace(-1.0, 1.0, 17):                   # profile over A (x 0.37 .. x 2.7)
        r = least_squares(lambda q: resid(np.r_[lnA, q], B), p[1:], max_nfev=200, x_scale=[1, 1, 0.05, 1, 0.05])
        PROF.append(dict(piece=name, A_cm2=np.exp(lnA), RF=np.exp(lnA) / P["Ageo"], cost=r.cost, cost_rel=r.cost / best.cost))
    pr = pd.DataFrame([q for q in PROF if q["piece"] == name]); ok = pr[pr.cost_rel <= 1.10]
    FIT.append(dict(piece=name, A_geo_cm2=P["Ageo"], A_cm2=A, RF=A / P["Ageo"], RF_lo=ok.RF.min(), RF_hi=ok.RF.max(), Ru_ohm=Ru, C_mF=C * 1e3, E0_V=E0,
                    G_mS=G * 1e3, E_l_V=El, rms_frac_of_loop=rms, D_cm2_s=D, c_mM=CS * 1e6))
    SIM[name] = {r_: (b["E"][-b["nl"]:], simulate(b["E"], b["v"], A, Ru, C, E0, G, El)[-b["nl"]:]) for r_, b in zip([r for r in P["meas"].values() if r in FIT_RATES], B)}
FIT = pd.DataFrame(FIT); FIT.round(5).to_csv(OUT / "roughness_ruhex_fit.csv", index=False); pd.DataFrame(PROF).round(5).to_csv(OUT / "roughness_ruhex_profile.csv", index=False)
print(FIT.round(3).to_string(index=False))

# ---- figure: CVs per geometric area (data solid, fit dashed) | current vs scan rate | roughness factor
def jparts(m, Ageo):
    """|direction-averaged j| at -0.38..-0.36 V (faradaic + background) and capacitive half-gap at -0.35..-0.05 V, per geometric area, last scan."""
    b = [b for b in BL if b["meas"] == m][-1]; x, i = b["x"], b["i_uA"] * 1e-3 / Ageo; k = np.argmin(x)
    fw = lambda g: np.interp(g, x[:k][::-1], i[:k][::-1]); rv = lambda g: np.interp(g, x[k:], i[k:])
    g1 = np.linspace(-0.38, -0.36, 5); g2 = np.linspace(-0.35, -0.05, 31)
    return -np.mean((fw(g1) + rv(g1)) / 2), np.mean(rv(g2) - fw(g2)) / 2
RATES = sorted({r for P in PIECES.values() for r in P["meas"].values()})
CM = plt.get_cmap("viridis"); RN = matplotlib.colors.LogNorm(min(RATES), 100); col = lambda r: CM(0.92 * RN(r))
fig = plt.figure(figsize=(6.6, 2.3)); W, H = fig.get_size_inches()
ax = [fig.add_axes([(0.5 + 1.45 * k) / W, 0.36 / H, 1.3 / W, 1.5 / H]) for k in range(2)] + [fig.add_axes([4.15 / W, 0.36 / H, 1.25 / W, 1.5 / H]),
                                                                                         fig.add_axes([5.85 / W, 0.36 / H, 0.6 / W, 1.5 / H])]
for a, (name, P) in zip(ax, PIECES.items()):
    for m, r in sorted(P["meas"].items(), key=lambda kv: -kv[1]):
        b = block(m, r); a.plot(b["Ef"], b["if_"] * 1e3 / P["Ageo"], color=col(r), lw=0.6, zorder=2)
        if r in SIM[name]: E_, s_ = SIM[name][r]; a.plot(E_, s_ * 1e3 / P["Ageo"], "--", color="0.15", lw=0.45, dashes=(2.5, 1.5), zorder=3)
    rs = [r for m, r in P["meas"].items()]; slow = min(rs); dag = "$^{\\dagger}$" if any(m in INFERRED for m in P["meas"]) else ""
    a.set_xlim(-0.42, 0.02); a.set_xticks([-0.4, -0.2, 0]); a.set_xlabel("E (V)")
    a.set_title(f"{P['label']}\n{max(rs):g} → {slow:g}{dag} mV s$^{{-1}}$ ({len(rs)} rates)", pad=2, color=GCOL[name], linespacing=1.1)
ax[0].set_ylabel("j (mA cm$^{-2}$, geometric)"); yl = (min(ax[0].get_ylim()[0], ax[1].get_ylim()[0]), max(ax[0].get_ylim()[1], ax[1].get_ylim()[1])); [a.set_ylim(*yl) for a in ax[:2]]
plt.setp(ax[1].get_yticklabels(), visible=False)
ax[1].plot([], [], "--", color="0.15", lw=0.45, dashes=(2.5, 1.5), label="fit (5–100 mV s$^{-1}$)"); ax[1].legend(frameon=False, loc="upper left", handlelength=2)
ca = fig.add_axes([3.4 / W, 0.5 / H, 0.05 / W, 1.2 / H])
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=matplotlib.colors.ListedColormap([col(r) for r in RATES])), cax=ca, ticks=(np.arange(len(RATES)) + 0.5) / len(RATES))
cb.ax.set_yticklabels([f"{r:g}" + ("$^{\\dagger}$" if r in (0.1,) else "") for r in RATES], fontsize=5); cb.ax.set_title("mV s$^{-1}$", fontsize=5, pad=2, loc="left"); cb.outline.set_linewidth(0.4); cb.ax.tick_params(size=0)
fig.text(0.5 / W, 0.02, "$^{\\dagger}$ slowest rate not in the export; inferred from the loop width (PPy 0.2–0.3, ALONG ≈ 0.1 mV s$^{-1}$)", fontsize=5, color="0.35")
a = ax[2]; a.axvspan(5, 100, color="#f0f0f0", lw=0, zorder=0); a.text(22, 0.93, "fitted", transform=a.get_xaxis_transform(), ha="center", fontsize=5, color="0.4")
JP = []
for name, P in PIECES.items():
    d = pd.DataFrame([dict(piece=name, v_mV_s=r, inferred=m in INFERRED, **dict(zip(("j_avg_mA_cm2", "j_cap_mA_cm2"), jparts(m, P["Ageo"])))) for m, r in P["meas"].items()]).sort_values("v_mV_s"); JP.append(d)
    a.plot(d.v_mV_s, d.j_avg_mA_cm2, "o-", color=GCOL[name], ms=2.2, lw=0.7, mec="white", mew=0.3)
    a.plot(d.v_mV_s, d.j_cap_mA_cm2, "s--", color=GCOL[name], ms=2.0, lw=0.5, mfc="white", mew=0.6, dashes=(2.5, 1.5))
pd.concat(JP).round(5).to_csv(OUT / "roughness_ruhex_current_vs_rate.csv", index=False)
a.plot([], [], "o-", color="0.3", ms=2.2, lw=0.7, label="mean of sweeps at −0.37 V"); a.plot([], [], "s--", color="0.3", ms=2, lw=0.5, mfc="white", dashes=(2.5, 1.5), label="half-gap (capacitive)")
a.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), handlelength=2.2, labelspacing=0.15, fontsize=5)
a.set_xscale("log"); a.set_yscale("log"); a.minorticks_off(); a.set_xticks([0.1, 1, 10, 100]); a.set_xticklabels(["0.1", "1", "10", "100"])
a.set_yticks([0.01, 0.1, 1]); a.set_yticklabels(["0.01", "0.1", "1"]); a.set_xlabel("Scan rate (mV s$^{-1}$)"); a.set_ylabel("|j| (mA cm$^{-2}$, geometric)")
a = ax[3]
for k, (_, r) in enumerate(FIT.iterrows()):
    a.bar(k, r.RF, width=0.6, color=GCOL[r.piece], alpha=0.85); a.errorbar(k, r.RF, yerr=[[r.RF - r.RF_lo], [r.RF_hi - r.RF]], color="0.2", elinewidth=0.6, capsize=1.5, capthick=0.6)
a.axhline(1, color="0.5", lw=0.5, ls=":"); a.set_xticks([0, 1]); a.set_xticklabels(["PPy", "ALONG"]); a.set_xlim(-0.6, 1.6); a.set_ylabel("Roughness factor\n(fit, 5–100 mV s$^{-1}$)", linespacing=1.1); a.tick_params(axis="x", top=False)
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"roughness_ruhex.{e}")

# ---- publication version (Yitong 2026-12-16): CVs PPy | ALONG (shared y, rate colour bar) | roughness factor bar; no in-plot text (caption carries
#      the fit line, the inferred slowest rate and the profile bar); panel letters a-c
fig = plt.figure(figsize=(5.2, 2.0)); W, H = fig.get_size_inches()
ax = [fig.add_axes([(0.5 + 1.42 * k) / W, 0.36 / H, 1.3 / W, 1.42 / H]) for k in range(2)]
for a, (name, P) in zip(ax, PIECES.items()):
    for m, r in sorted(P["meas"].items(), key=lambda kv: -kv[1]):
        b = block(m, r); a.plot(b["Ef"], b["if_"] * 1e3 / P["Ageo"], color=col(r), lw=0.6, zorder=2)
        if r in SIM[name]: E_, s_ = SIM[name][r]; a.plot(E_, s_ * 1e3 / P["Ageo"], color="0.1", lw=0.45, dashes=(2.5, 1.5), zorder=3)
    a.set_xlim(-0.42, 0.02); a.set_xticks([-0.4, -0.2, 0]); a.set_xticklabels(["−0.4", "−0.2", "0"]); a.set_xlabel("E (V vs Ag/AgCl)")
    a.set_title({"PPy": "PPy film", "ALONG": "ALONG"}[name], pad=3, color=GCOL[name])
ax[0].set_ylabel("j (mA cm$^{-2}$)"); yl = (min(a.get_ylim()[0] for a in ax), max(a.get_ylim()[1] for a in ax)); [a.set_ylim(*yl) for a in ax]
plt.setp(ax[1].get_yticklabels(), visible=False)
ca = fig.add_axes([3.27 / W, 0.5 / H, 0.05 / W, 1.15 / H])
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=matplotlib.colors.ListedColormap([col(r) for r in RATES])), cax=ca, ticks=(np.arange(len(RATES)) + 0.5) / len(RATES))
cb.ax.set_yticklabels([f"{r:g}" + ("$^{\\dagger}$" if r in (0.1, 0.25) else "") for r in RATES], fontsize=5); cb.ax.set_title("mV s$^{-1}$", fontsize=5, pad=3, loc="left")
cb.outline.set_linewidth(0.4); cb.ax.tick_params(size=0, pad=1.5)
a = fig.add_axes([4.25 / W, 0.36 / H, 0.75 / W, 1.42 / H])
for k, (_, r) in enumerate(FIT.iterrows()):
    a.bar(k, r.RF, width=0.62, color=GCOL[r.piece]); a.errorbar(k, r.RF, yerr=[[r.RF - r.RF_lo], [r.RF_hi - r.RF]], color="0.15", elinewidth=0.6, capsize=1.8, capthick=0.6)
a.axhline(1, color="0.5", lw=0.5, ls=":", zorder=0); a.set_xticks([0, 1]); a.set_xticklabels(["PPy", "ALONG"]); a.set_xlim(-0.6, 1.6); a.set_ylim(0, 6.6)
a.set_ylabel("Roughness factor (A$_{ea}$ / A$_{geo}$)"); a.tick_params(axis="x", top=False, length=0)
for x_, l_ in ((0.05, "a"), (4.0, "b")): fig.text(x_ / W, 1.93 / H, l_, fontsize=8, fontweight="bold")
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"roughness_ruhex_pub.{e}", bbox_inches="tight")
