"""
The equivalent circuit against the measured CVs for every piece: prediction from the impedance fit, and a fit to the CVs.

For each piece, the apparent capacitance (half the CV gap / scan rate) at the seven scan rates is compared with
  (a) the circuit simulated with the values of the piece's "before" impedance fit,
  (b) the same with the "after" impedance fit   (both: nothing adjusted to the CVs; circuit_simulation.py), and
  (c) the circuit FITTED to the measured capacitance-vs-scan-rate points of the piece (all its runs together).
The fit has three free values: R_series (= Rs + Rct; the CV cannot tell the two apart), R_W and C_W.  Cdl is fixed at 10 uF
(invisible at CV speeds).  Least squares on log(capacitance), started from the "before" impedance values.
C_W of the fit is the capacitance the piece would show at an infinitely slow scan, i.e. the full storage capacitance, which the
2.5 mV/s value only approaches from below.  ECSA_fit = C_W / C_S (assumed 40 uF/cm2).
Outputs: results/ecsa/circuit_all_pieces.png, circuit_all_pieces.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, ORDER, ORDER2, EXCLUDE_COMPARE, RESULTS
from circuit_simulation import simulate, gap_capacitance

OUT = RESULTS / "ecsa"; RATES = [2.5, 5, 10, 20, 50, 100, 200]; C_S_UF_CM2 = 40.0
C_BEF, C_AFT, C_FIT, C_MEAS = "#2a78d6", "#eb6834", "#1baf7a", "#1a1a19"
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.color": "#e1e0d9", "axes.spines.top": False, "axes.spines.right": False})
fits = pd.read_csv(RESULTS / "eis" / "eis_fits.csv"); fits = fits[fits.model == "R-Wo"]


def curve(p, rates=RATES, fast=False):
    kw = dict(n_cyc=2, n_step=2500, n_seg=30) if fast else {}
    return np.array([gap_capacitance(*simulate(p, rt, **kw), rt) for rt in rates])


rows = []; panels = {}
for s in [x for x in ORDER + ORDER2 if x not in EXCLUDE_COMPARE]:
    meas = {}
    for mode in ("FORCE", "LENGTH"):
        f = RESULTS / s / f"{mode}_cv_scan_rate.csv"
        if not f.exists(): continue
        d = pd.read_csv(f); d = d[~d.label.str.contains("cond") & d.half_width_uA_mean.notna()]
        if d.empty: continue
        g = d.groupby("rate_mV_s").half_width_uA_mean.mean(); meas[mode] = (g.index.values.astype(float), g.values / g.index.values)
    if not meas: continue
    eis = {st: fits[(fits["sample"] == s) & (fits.stage == st)].iloc[0] for st in ("before", "after") if len(fits[(fits["sample"] == s) & (fits.stage == st)])}
    sim = {st: curve(p) for st, p in eis.items()}
    xr = np.concatenate([v[0] for v in meas.values()]); yr = np.concatenate([v[1] for v in meas.values()]); ur = np.unique(xr)
    p0 = eis["before"]; x0 = np.log([p0.Rs + p0.Rct, p0.R_W, max(p0.C_W_mF, yr.max())])
    lo_, hi_ = np.log([1, 1, yr.max() * 0.8]), np.log([5e4, 5e4, yr.max() * 30]); x0 = np.clip(x0, lo_ + 1e-6, hi_ - 1e-6)      # decell #2-#4: the EIS start value can lie outside the bounds
    def model(lp, rates=ur, fast=True):
        R, RW, CW = np.exp(lp); return curve(dict(Rs=R, Rct=0.0, R_W=RW, C_W_mF=CW, Cdl_eff_uF=10.0), rates, fast)
    def resid(lp):
        m = dict(zip(ur, model(lp))); return np.log(np.clip([m[x] for x in xr], 1e-6, None)) - np.log(yr)
    cand = [x0, np.log([1e4, 2e4, yr.max()])] if SAMPLES[s].get("base", s) == "decell" else [x0]; x0 = min((np.clip(c, lo_ + 1e-6, hi_ - 1e-6) for c in cand), key=lambda c: float(np.sum(resid(c) ** 2)))   # decell EIS does not constrain R_W / C_W
    fit = least_squares(resid, x0, bounds=(np.log([1, 1, yr.max() * 0.8]), np.log([5e4, 5e4, yr.max() * 30])), diff_step=0.02, max_nfev=60)
    R, RW, CW = np.exp(fit.x); cfit = model(fit.x, RATES, fast=False); rms = float(np.sqrt(np.mean(fit.fun ** 2)))
    c25 = float(np.mean([v[1][v[0] == 2.5][0] for v in meas.values() if (v[0] == 2.5).any()]))
    rows.append(dict(sample=s, piece=SAMPLES[s]["short"], material=SAMPLES[s].get("base", s), n_runs=len(meas), C_2p5mVs_mF=c25,
                     fit_R_series_ohm=R, fit_R_W_ohm=RW, fit_C_W_mF=CW, fit_rms_log=rms, fit_tau_s=RW * CW * 1e-3, ECSA_2p5_cm2=c25 * 1e-3 / (C_S_UF_CM2 * 1e-6), ECSA_fit_cm2=CW * 1e-3 / (C_S_UF_CM2 * 1e-6),
                     eis_before_Rs_plus_Rct_ohm=p0.Rs + p0.Rct, eis_before_R_W_ohm=p0.R_W, eis_before_C_W_mF=p0.C_W_mF,
                     eis_after_C_W_mF=eis["after"].C_W_mF if "after" in eis else np.nan, C_ratio_fit_over_2p5=CW / c25))
    panels[s] = (meas, sim, cfit, rows[-1]); print(f"{SAMPLES[s]['short']:11s} fit: R_series {R:7.0f} ohm, R_W {RW:7.0f} ohm, C_W {CW:7.1f} mF (2.5 mV/s value {c25:6.1f}), rms {rms:.3f}", flush=True)
tab = pd.DataFrame(rows); tab.to_csv(OUT / "circuit_all_pieces.csv", index=False)

fig, ax = plt.subplots(4, 4, figsize=(19, 16.5)); axf = ax.ravel()
for n, (s, (meas, sim, cfit, r)) in enumerate(panels.items()):
    a = axf[n]
    for st, col in (("before", C_BEF), ("after", C_AFT)):
        if st in sim: a.loglog(RATES, sim[st], "-", color=col, lw=1.5, label=f"circuit, {st}-actuation impedance values")
    a.loglog(RATES, cfit, "--", color=C_FIT, lw=2, label="circuit fitted to these CVs")
    for m, mk in (("FORCE", "o"), ("LENGTH", "s")):
        if m in meas: a.loglog(*meas[m], mk, color=C_MEAS, ms=5.5, mfc=C_MEAS if m == "FORCE" else "white", label=f"measured, {m} run")
    a.set_xticks(RATES); a.set_xticklabels([f"{x:g}" for x in RATES]); a.minorticks_off(); a.set_xlabel("scan rate (mV/s)"); a.set_ylabel("apparent capacitance (mF)")
    a.set_title(f"{SAMPLES[s]['short']}: fitted C_W {r['fit_C_W_mF']:.0f} mF (2.5 mV/s value {r['C_2p5mVs_mF']:.0f} mF)\nR_series {r['fit_R_series_ohm']:.0f} ohm, R_W {r['fit_R_W_ohm']:.0f} ohm", fontsize=8.8)
    if n == 0: a.legend(fontsize=7.5, loc="lower left")
for a in axf[len(panels):-1]: a.set_visible(False)
a = axf[-1]; x = np.arange(len(tab)); w = 0.27
a.bar(x - w, tab.eis_before_C_W_mF, w, color=C_BEF, alpha=0.75, label="impedance fit, before actuation"); a.bar(x, tab.C_2p5mVs_mF, w, color=C_MEAS, alpha=0.75, label="CV at 2.5 mV/s"); a.bar(x + w, tab.fit_C_W_mF, w, color=C_FIT, alpha=0.85, label="circuit fitted to the CVs")
a.set_xticks(x); a.set_xticklabels(tab.piece, rotation=55, ha="right", fontsize=7.5); a.set_yscale("log"); a.set_ylabel("storage capacitance (mF)"); a.set_title("three estimates of each piece's capacitance", fontsize=9.5); a.legend(fontsize=7.5)
fig.suptitle("Equivalent circuit against the measured CVs, every piece. Solid lines: circuit with the impedance-fit values (nothing adjusted). Dashed green: the same circuit with R_series, R_W and C_W fitted to the piece's CV points", y=0.995, fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(OUT / "circuit_all_pieces.png", dpi=170); plt.close(fig)
pd.set_option("display.width", 250); print(tab[["piece", "n_runs", "C_2p5mVs_mF", "fit_C_W_mF", "C_ratio_fit_over_2p5", "fit_R_series_ohm", "fit_R_W_ohm", "fit_tau_s", "fit_rms_log", "eis_before_C_W_mF", "eis_after_C_W_mF", "eis_before_Rs_plus_Rct_ohm", "eis_before_R_W_ohm"]].round(2).to_string(index=False))
print("wrote", OUT / "circuit_all_pieces.png")
