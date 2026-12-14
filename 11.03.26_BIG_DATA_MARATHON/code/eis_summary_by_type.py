"""Two summary figures of the EIS results, grouped by sample TYPE with error bars (sd across the pieces of that type):
 1. eis_params_by_type.png   - series resistance (raw Z' at 50 kHz AND fitted Rs), Rct, R_W, tau_W, CPE exponent n, low-frequency capacitance per volume
                               (the Hsu-Mansfeld Cdl is meaningless once n < 0.5 and is left out), Warburg storage capacitance C_W = tau_W / R_W and the
                               low-frequency capacitance from -Z'' at 10 mHz, each before (blue) vs after (orange) the actuation day. Model per stage from eis_models.py: R-Wo before, HF+R-Wo after;
                               the contact-arc R1 panel uses the HF+R-Wo fit on both stages so it is comparable.
 2. capacitance_eis_vs_cv.png - charge storage per volt as a function of frequency: from EIS the series capacitance
                               C(f) = -1 / (2 pi f Z''(f)) over the whole spectrum (before / after), from the CVs the apparent
                               capacitance = loop half-width / scan rate at the equivalent frequency f = v / 4 V (one +-1 V triangle
                               sweeps 4 V per cycle), FORCE and LENGTH runs. Small-signal (10 mV about OCP) vs large-signal (+-1 V).
Types: PPy = PPy #1 + #2, decell, ALONG = #2 #3 #4 (round 2), AGAINST = #2 #3 (round 2). Outputs in results/eis/."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS
from eis_models import load_fits
OUT = RESULTS / "eis"
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.color": "#e1e0d9", "axes.spines.top": False, "axes.spines.right": False})
TYPES = {"PPy film": ["pure_ppy", "pure_ppy_2", "pure_ppy_3", "pure_ppy_4"], "decell (no PPy)": ["decell_2", "decell_3", "decell_4"], "ALONG": ["along_2", "along_3", "along_4"], "AGAINST": ["against_2", "against_3"]}
TCOL = {"PPy film": "#1a1a19", "decell (no PPy)": "#1baf7a", "ALONG": "#2a78d6", "AGAINST": "#eb6834"}
C_BEF, C_AFT = "#2a78d6", "#eb6834"
tab = pd.read_csv(OUT / "eis_table.csv"); fits = load_fits(OUT / "eis_fits.csv").reset_index()
hf = pd.read_csv(OUT / "eis_fits.csv"); hf = hf[hf.model == "HF+R-Wo"][["sample", "stage", "R1", "f1_Hz"]].rename(columns={"R1": "R1_2arc", "f1_Hz": "f1_2arc"})   # contact arc from the two-arc fit on BOTH stages
m = tab.merge(fits[["sample", "stage", "model", "Rs", "Rs_series", "Rct", "Q", "n", "R_W", "tau", "C_W_mF", "rms_rel_pct"]], on=["sample", "stage"], how="left").merge(hf, on=["sample", "stage"], how="left")
m = m[m.stage.isin(["before", "after"])]
m["type"] = m["sample"].map({s: t for t, ss in TYPES.items() for s in ss}); m = m.dropna(subset=["type"])
PARAMS = [("Rs_ohm", "series resistance, raw Z' at 50 kHz (ohm)", True), ("Rs_series", "series resistance, fitted: Rs (one arc, before) / Rs + R1 (two arcs, after) (ohm)", True), ("Rct", "charge-transfer resistance Rct (ohm)", True), ("R_W", "Warburg resistance R_W (ohm)", True),
          ("tau", "Warburg time constant tau_W = L^2/D (s)", True), ("R1_2arc", "contact arc R1 from the two-arc fit, both stages (ohm)", True), ("C_lf_per_vol_F_cm3", "low-frequency capacitance per volume, -Z'' at 10 mHz (F/cm3)", True),
          ("C_W_mF", "Warburg storage capacitance C_W = tau_W / R_W (mF)", True), ("C_lf_10mHz_mF", "low-frequency capacitance from -Z'' at 10 mHz (mF)", True)]
fig, axes = plt.subplots(3, 3, figsize=(16, 12.5)); rows = []
for a, (col, lab, logy) in zip(axes.flat, PARAMS):
    x = np.arange(len(TYPES))
    for k, (st, c, dx) in enumerate((("before", C_BEF, -0.18), ("after", C_AFT, 0.18))):
        means, sds, ns = [], [], []
        for t, ss in TYPES.items():
            v = m[(m.type == t) & (m.stage == st)][col].astype(float).values; v = v[np.isfinite(v)]
            means.append(v.mean() if len(v) else np.nan); sds.append(v.std(ddof=1) if len(v) > 1 else 0.0); ns.append(len(v))
            for vi in v: a.plot(x[list(TYPES).index(t)] + dx, vi, "o", color=c, ms=3, alpha=0.45)     # the individual pieces
            rows.append(dict(parameter=col, type=t, stage=st, mean=means[-1], sd=sds[-1], n=len(v)))
        a.bar(x + dx, means, 0.34, yerr=sds, color=c, alpha=0.85, capsize=3, error_kw=dict(lw=0.8), label=st)
    a.set_xticks(x); a.set_xticklabels([f"{t}\n(n = {len(ss)})" for t, ss in TYPES.items()], fontsize=8); a.set_title(lab, fontsize=9)
    if logy: a.set_yscale("log")
    if col == "Rs_ohm": a.legend(fontsize=8)
pd.DataFrame(rows).to_csv(OUT / "eis_params_by_type.csv", index=False)
fig.suptitle("EIS parameters by sample type, before (blue) and after (orange) the actuation day; bars = mean, error bars = sd across pieces, dots = pieces. One-arc R-Wo fit before, two-arc HF+R-Wo fit after (eis_models.py).", fontsize=10)
fig.tight_layout(h_pad=2.5); fig.savefig(OUT / "eis_params_by_type.png", dpi=150); plt.close(fig); print("wrote", OUT / "eis_params_by_type.png")

# ---- 2. capacitance vs frequency: EIS series C(f) vs CV apparent capacitance
sp = pd.read_csv(OUT / "eis_spectra.csv")
fig, axes = plt.subplots(1, 4, figsize=(19, 5), sharey=True); rows = []
for a, (t, ss) in zip(axes, TYPES.items()):
    for st, c, ls in (("before", C_BEF, "-"), ("after", C_AFT, "-")):
        curves = []
        for s in ss:
            g = sp[(sp["sample"] == s) & (sp.stage == st)].sort_values("f_Hz"); g = g[g.Zim_ohm > 0]
            if g.empty: continue
            Cs = 1 / (2 * np.pi * g.f_Hz.values * g.Zim_ohm.values) * 1e3; a.plot(g.f_Hz, Cs, ls, color=c, lw=0.7, alpha=0.35); curves.append(pd.Series(Cs, index=np.round(np.log10(g.f_Hz.values), 3)))
        if curves:
            d = pd.concat(curves, axis=1); mu = d.mean(axis=1); sd = d.std(axis=1, ddof=1).fillna(0) if d.shape[1] > 1 else d.iloc[:, 0] * 0
            fx = 10 ** mu.index.values; a.plot(fx, mu.values, ls, color=c, lw=1.6, label=f"EIS, series C = -1/(2 pi f Z''), {st}"); a.fill_between(fx, (mu - sd).clip(lower=1e-6).values, (mu + sd).values, color=c, alpha=0.12)
    for mode, mk in (("LENGTH", "s"), ("FORCE", "D")):
        pts = []
        for s in ss:
            f = RESULTS / s / f"{mode}_cv_scan_rate.csv"
            if not f.exists() or f.stat().st_size < 10: continue
            cv = pd.read_csv(f); cv = cv[~cv.label.str.contains("cond")]; last = cv.loc[cv.groupby("rate_mV_s").block.idxmax()]
            for _, r in last.iterrows(): pts.append((r.rate_mV_s / 4000.0, r.half_width_uA_mean / r.rate_mV_s)); rows.append(dict(type=t, sample=s, run=mode, rate_mV_s=r.rate_mV_s, f_eq_Hz=r.rate_mV_s / 4000.0, C_cv_mF=r.half_width_uA_mean / r.rate_mV_s))
        if pts:
            p = pd.DataFrame(pts, columns=["f", "C"]); gm = p.groupby("f").C.agg(["mean", "std", "size"]).reset_index()
            a.errorbar(gm.f, gm["mean"], yerr=gm["std"].fillna(0), fmt=mk, color="0.25", mfc="white" if mode == "FORCE" else "0.25", ms=6, capsize=3, label=f"CV, half-width / scan rate, {mode} run (f = v / 4 V)")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("f (Hz)   |   CV: equivalent f = scan rate / 4 V"); a.set_title(f"{t} (n = {len(ss)})", fontsize=10); a.legend(fontsize=6.5, loc="lower left")
axes[0].set_ylabel("capacitance (mF)")
pd.DataFrame(rows).to_csv(OUT / "capacitance_cv.csv", index=False)
fig.suptitle("Charge storage per volt vs frequency: EIS series capacitance (10 mV about the rest potential, before blue / after orange, band = sd across pieces) and CV apparent capacitance (+-1 V triangles, grey, error bars = sd across pieces)", fontsize=9.5)
fig.tight_layout(); fig.savefig(OUT / "capacitance_eis_vs_cv.png", dpi=150); plt.close(fig); print("wrote", OUT / "capacitance_eis_vs_cv.png")
