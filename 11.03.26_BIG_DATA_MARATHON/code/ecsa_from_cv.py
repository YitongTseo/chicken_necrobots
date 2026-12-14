"""
Electrochemically accessible surface area (ECSA) estimate from the CV scan-rate series of every marathon piece.

Method (the standard capacitance route):
  1. charging current i_c = half the gap between the anodic and cathodic branch of the CV, averaged over the window
     (-0.95 .. +0.95 V).  This is `half_width_uA_mean` of marathon_pipeline.py; the symmetric (leak) part is already removed.
  2. capacitance C = i_c / scan rate.  For an ideal capacitor i_c is proportional to the scan rate and C is one number
     (the usual recipe takes the slope of i_c against scan rate).  Here i_c is NOT proportional to scan rate (the pieces are
     resistance / transport limited above ~5 mV/s), so C falls with scan rate and the slope recipe would give ~0.  The
     slowest scan (2.5 mV/s) is used: it is the closest to full access and is a LOWER BOUND (C is still rising 15-30 %
     between 5 and 2.5 mV/s).
  3. ECSA = C / C_s, with C_s the capacitance of 1 cm2 of smooth surface.  C_S = 40 uF/cm2 is ASSUMED (literature range
     20-60 uF/cm2); every area scales inversely with it.
  4. roughness factor = ECSA / geometric footprint (L0 x W, one face).
Caveat: PPy stores charge by doping through its volume (pseudocapacitance), not only in a double layer, so for the PPy
pieces this is an "equivalent area" (how much smooth surface would store the same charge), not a literal surface.
The volumetric capacitance (F/cm3) is written to the table as the assumption-free number.

Per piece: mean of its FORCE and LENGTH runs.  Per material: mean +- SD across pieces (pure PPy 2, ALONG 4, AGAINST 3,
raw decell 1).  Rounds 1 and 2 used different polymerisation protocols, so the SD includes that.
Outputs: results/ecsa/ecsa_by_piece.csv, ecsa_by_material.csv, ecsa_from_cv.png
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, ORDER, ORDER2, EXCLUDE_COMPARE, RESULTS, volume_cm3

OUT = RESULTS / "ecsa"; OUT.mkdir(parents=True, exist_ok=True)
C_S_UF_CM2 = 40.0          # assumed specific capacitance of a smooth surface
RATE_REF = 2.5             # mV/s, the slowest scan
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.color": "#e1e0d9", "axes.spines.top": False, "axes.spines.right": False})
MATERIAL = {"pure_ppy": "Pure PPy film", "along": "PPy-muscle,\nALONG grain", "against": "PPy-muscle,\nAGAINST grain", "decell": "Raw decell ECM\n(no PPy)"}
COL = {m: SAMPLES[m]["color"] for m in MATERIAL}

rows = []
for s in [x for x in ORDER + ORDER2 if x not in EXCLUDE_COMPARE]:
    for mode in ("FORCE", "LENGTH"):
        f = RESULTS / s / f"{mode}_cv_scan_rate.csv"
        if not f.exists(): continue
        d = pd.read_csv(f); d = d[~d.label.str.contains("cond") & d.half_width_uA_mean.notna()]      # conditioning scan and borrowed-potentiostat runs out
        for rate, g in d.groupby("rate_mV_s"):
            rows.append(dict(sample=s, material=SAMPLES[s]["base"], mode=mode, rate_mV_s=rate, i_c_uA=g.half_width_uA_mean.mean(), C_mF=g.half_width_uA_mean.mean() / rate))
runs = pd.DataFrame(rows)
piece_rate = runs.groupby(["sample", "material", "rate_mV_s"], as_index=False).agg(i_c_uA=("i_c_uA", "mean"), C_mF=("C_mF", "mean"), n_runs=("mode", "nunique"))

ref = runs[runs.rate_mV_s == RATE_REF]
pieces = []
for s, g in ref.groupby("sample", sort=False):
    S = SAMPLES[s]; A = S["L0_mm"] * S["W_mm"] / 100; C = g.C_mF.mean()
    c5 = piece_rate[(piece_rate["sample"] == s) & (piece_rate.rate_mV_s == 5)].C_mF
    pieces.append(dict(sample=s, piece=S["short"], material=S["base"], n_runs=len(g), runs=", ".join(g["mode"]), C_mF=C, C_run_min_mF=g.C_mF.min(), C_run_max_mF=g.C_mF.max(),
                       ECSA_cm2=C * 1e-3 / (C_S_UF_CM2 * 1e-6), footprint_cm2=A, roughness_factor=C * 1e-3 / (C_S_UF_CM2 * 1e-6) / A,
                       C_vol_F_cm3=C * 1e-3 / volume_cm3(S), C_area_mF_cm2=C / A, C_gain_5_to_2p5_pct=(C / c5.iloc[0] - 1) * 100 if len(c5) else np.nan))
pieces = pd.DataFrame(pieces); pieces.to_csv(OUT / "ecsa_by_piece.csv", index=False)
agg = lambda k: pieces.groupby("material", sort=False)[k].agg(["mean", "std", "count"])
mat = pd.concat({k: agg(k) for k in ("C_mF", "ECSA_cm2", "roughness_factor", "C_vol_F_cm3")}, axis=1).loc[list(MATERIAL)]
mat.columns = [f"{a}_{b}" for a, b in mat.columns]; mat.to_csv(OUT / "ecsa_by_material.csv")
pd.set_option("display.width", 250, "display.float_format", "{:.4g}".format)
print(pieces.drop(columns=["sample", "runs"]).to_string(index=False)); print(mat.to_string())

fig, ax = plt.subplots(2, 2, figsize=(13.5, 10))
# (a) charging current vs scan rate: an ideal capacitor would follow slope 1
a = ax[0, 0]
for s, g in piece_rate.groupby("sample", sort=False):
    a.loglog(g.rate_mV_s, g.i_c_uA, "o-", color=COL[SAMPLES[s]["base"]], ms=3.5, lw=1, alpha=0.85, label=SAMPLES[s]["short"])
xr = np.array([2.5, 200]); a.loglog(xr, 4 * xr / 2.5, "--", color="0.55", lw=0.9, label="slope 1 (ideal capacitor)")
a.set_xlabel("scan rate (mV/s)"); a.set_ylabel("charging current i_c (uA)"); a.set_title("(a) charging current vs scan rate: flat, not proportional to rate", fontsize=9.5); a.legend(fontsize=6.5, ncol=2)
# (b) apparent capacitance vs scan rate
a = ax[0, 1]
for s, g in piece_rate.groupby("sample", sort=False):
    a.loglog(g.rate_mV_s, g.C_mF, "o-", color=COL[SAMPLES[s]["base"]], ms=3.5, lw=1, alpha=0.85)
a.axvline(RATE_REF, color="0.55", ls=":", lw=1); a.text(RATE_REF * 1.06, a.get_ylim()[0] * 1.3, "used for ECSA", fontsize=7.5, color="0.35")
a.set_xlabel("scan rate (mV/s)"); a.set_ylabel("apparent capacitance C = i_c / scan rate (mF)"); a.set_title("(b) capacitance keeps rising towards slow scans (value at 2.5 mV/s = lower bound)", fontsize=9.5)
# (c), (d) bars: mean +- SD across pieces
for a, key, ylab, title in ((ax[1, 0], "ECSA_cm2", "ECSA (cm2)", f"(c) ECSA = C / {C_S_UF_CM2:g} uF/cm2"), (ax[1, 1], "roughness_factor", "ECSA / geometric footprint (cm2 per cm2)", "(d) roughness factor (per cm2 of piece, one face)")):
    for i, m in enumerate(MATERIAL):
        g = pieces[pieces.material == m]; v = g[key].values; mean = v.mean(); sd = v.std(ddof=1) if len(v) > 1 else np.nan
        a.bar(i, mean, 0.6, color=COL[m], alpha=0.5, edgecolor=COL[m], lw=1.2)
        if len(v) > 1: a.errorbar(i, mean, yerr=sd, color="0.15", capsize=6, lw=1.3, zorder=3)
        for k, (_, r) in enumerate(g.iterrows()):
            xx = i + (k - (len(g) - 1) / 2) * 0.13; a.plot(xx, r[key], "o", color="0.1", ms=5.5, zorder=4)
            a.annotate(r.piece.replace("AGAINST", "AG").replace("ALONG", "AL"), (xx, r[key]), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=6, color="0.3")
        top = max(mean + (sd if np.isfinite(sd) else 0), v.max())
        a.text(i, top * 1.09 + 0.035 * a.get_ylim()[1], f"{mean:.3g}" + (f" ± {sd:.2g}" if np.isfinite(sd) else "") + f"\nn = {len(v)} piece" + ("s" if len(v) > 1 else ""), ha="center", va="bottom", fontsize=8)
    a.set_xticks(range(len(MATERIAL))); a.set_xticklabels(MATERIAL.values(), fontsize=8.5); a.set_ylabel(ylab); a.set_title(title, fontsize=9.5); a.set_ylim(0, a.get_ylim()[1] * 1.2)
fig.suptitle(f"ECSA estimate from the CV scan-rate series (-1..+1 V): capacitance at {RATE_REF:g} mV/s divided by an assumed {C_S_UF_CM2:g} uF/cm2.\n"
             "Bars = mean, error bars = +- 1 SD across pieces, dots = pieces (each the mean of its FORCE and LENGTH runs).\n"
             "For PPy this is an equivalent area: the charge is stored through the film volume, not only at a surface", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(OUT / "ecsa_from_cv.png", dpi=200); plt.close(fig)
print("wrote", OUT)
