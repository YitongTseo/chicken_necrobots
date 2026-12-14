"""Mass change relative to the decellularised (dry) weight: decell -> chem-pol -> electropol (projected).

Bar 1  Decell       0 % by definition.
Bar 2  Chem-pol     07.23.26 4-dunk chem-pol dataset, 1000 um slices, ALONG + AGAINST pooled.
                    Decell dry weights (and chem-pol dry weights where not measured) are ESTIMATED from wet weights with the origin-forced wet->dry fits of
                    7.15.26_thin_ppy_chicken_experiments/wet_dry_weight_analysis_v3.py (same 10x decimal-slip
                    corrections). Both slopes: 07.23 fixed pieces only (decell n = 14, chem-pol n = 4). The 1000 um
                    pieces are used except the +152 % Tukey outlier (Yitong, 2026-11-30: decell 35.2 mg -> chem-pol
                    0.345 g read as 34.5 mg: barely any wet loss, dry weight never measured). EXCLUDE_TUKEY_CHEMPOL =
                    False keeps it; POOL_NOFIX_CHEMPOL = True pools the 8.17 no-fix pairs into the chem-pol slope.
Bar 3  Electropol   MEASURED. November 2026 pieces (11.03.26_Sample_area_pictures sheet): weight after
                    electropol (or after actuation when that is the only later weight; split pieces summed) as a %
                    of the pre-electropol (chem-pol'd) weight; negative changes dropped (same rule as chem-pol);
                    lost/unmeasured pieces skipped; 11.12 AGAINST actuated excluded as a bad sample
                    (+172 %, above its own charge ceiling). Compounded onto the mean chem-pol change:
                    (1 + cp) * (1 + ep) - 1.  Different samples at each stage.
Dashed line         Charge-based CEILING for the same pieces (100 % faradaic efficiency):
                    Q = 0.15 mA/cm2 x area x 60,000 s, mass = Q x 0.74 mg/C (the sheet's own factor, ~ PPy/DBS),
                    compounded the same way.

Run:  python paper_figures/mass_gain_decell_chempol_electropol.py
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
CHEMPOL_CSV = ROOT / "7.15.26_thin_ppy_chicken_experiments/07.23-.26_pyyrole chickenbots weights - dunking_chem_pol_method.csv"
EP_CSV = ROOT / "11.03.26_Sample_area_pictures/electropol weights (before and after) - Sheet1.csv"

J = 0.15e-3        # A/cm2
T_RUN = 60_000     # s
MG_PER_C = 0.74    # mg PPy per coulomb (from the electropol weights sheet)
RED = "#d62728"
NOFIX_TSV = ROOT / "8.17.26_no_fix_decell_tissue_experiments/no_fix_chicken_dry_wet_weights.tsv"
POOL_NOFIX_CHEMPOL = False      # True = add the 8.17 no-fix pairs to the chem-pol slope (n = 9)
EXCLUDE_TUKEY_CHEMPOL = True
DROP_NEGATIVE_CHEMPOL = True    # original rule; no chem-pol piece is negative with the fixed-only fit


def nofix_chempol_pairs():
    """wet, dry (g) of the 8.17 no-fix 4-dunk pieces that were dried."""
    n = pd.read_csv(NOFIX_TSV, sep="\t").apply(pd.to_numeric, errors="coerce").dropna(subset=["4 Dunks - Chem Pol (dry weight)"])
    return n["4 Dunks - Chem Pol (wet weight)"].to_numpy(), n["4 Dunks - Chem Pol (dry weight)"].to_numpy()


def chempol_changes():
    df = pd.read_csv(CHEMPOL_CSV)
    df.columns = ["type", "decell_wet", "decell_dry", "cp_wet", "cp_dry"]
    for c in df.columns[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # identical decimal-slip handling to wet_dry_weight_analysis_v3.py
    m = df["cp_wet"] > df["decell_wet"]; df.loc[m, "cp_wet"] /= 10
    m = df["decell_wet"] > 4 * df["cp_wet"]; df.loc[m, "decell_wet"] /= 10
    df.loc[df["cp_dry"] > df["cp_wet"], "cp_dry"] = np.nan
    slope = lambda x, y: float(np.sum(x * y) / np.sum(x * x))        # dry = slope * wet, through origin
    d = df.dropna(subset=["decell_wet", "decell_dry"]); k_dec = slope(d["decell_wet"], d["decell_dry"])
    c = df.dropna(subset=["cp_wet", "cp_dry"]);         k_cp = slope(c["cp_wet"], c["cp_dry"])
    if POOL_NOFIX_CHEMPOL:
        w, y = nofix_chempol_pairs(); k_cp = slope(np.r_[c["cp_wet"], w], np.r_[c["cp_dry"], y])
    s = df[df["cp_wet"].notna() & df["type"].str.contains("1000um")].copy()
    cp_dry = s["cp_dry"].fillna(k_cp * s["cp_wet"])                   # measured chem-pol dry weight when it exists (as v3)
    s["pct"] = 100 * (cp_dry / (k_dec * s["decell_wet"]) - 1)
    if DROP_NEGATIVE_CHEMPOL:
        s = s[s["pct"] >= 0]
    q1, q3 = s["pct"].quantile([0.25, 0.75])
    out = (s["pct"] < q1 - 1.5 * (q3 - q1)) | (s["pct"] > q3 + 1.5 * (q3 - q1))
    print("Tukey-flagged (%):", s.loc[out, "pct"].round(1).tolist(), "excluded" if EXCLUDE_TUKEY_CHEMPOL else "kept")
    if not EXCLUDE_TUKEY_CHEMPOL:
        out[:] = False
    print(f"wet->dry fractions: decell {k_dec:.4f}, chem-pol {k_cp:.4f}")
    print("chem-pol 1000 um (%):", s["pct"].round(1).tolist(), "| Tukey-excluded:", s.loc[out, "pct"].round(1).tolist())
    return s.loc[~out, "pct"].to_numpy()


def to_mg(v):
    """'6.4 + 5.2(actuated)' -> 11.6 ; '' / '-- lost' -> NaN."""
    if not isinstance(v, str):
        return v
    parts = [re.sub(r"[^0-9.]", "", p) for p in v.split("+")]
    try:
        return sum(float(p) for p in parts)
    except ValueError:
        return np.nan


def electropol_changes():
    ep = pd.read_csv(EP_CSV)
    ep = ep.rename(columns={ep.columns[0]: "date", ep.columns[2]: "state", "surface area (cm^2)": "area",
                            "before electropol (mg)": "before", "after electropol (mg)": "after_ep",
                            "after actuation (mg)": "after_act"})
    ep = ep.dropna(subset=["area", "before"])
    ep["after"] = ep["after_ep"].map(to_mg).fillna(ep["after_act"].map(to_mg))
    ep["meas_pct"] = 100 * (ep["after"] / ep["before"] - 1)
    ep["proj_pct"] = 100 * J * ep["area"] * T_RUN * MG_PER_C / ep["before"]
    print(ep[["date", "type", "state", "area", "before", "after", "meas_pct", "proj_pct"]].round(1).to_string(index=False))
    ep = ep.dropna(subset=["after"])
    # Excluded as a bad sample (Yitong, 2026-11-27): 11.12 AGAINST actuated went 5.7 -> 15.5 mg (+172 %),
    # above its own charge ceiling (+90 %); the sheet's "total gain" for it (10.7 mg) also disagrees.
    bad = (ep["date"] == "11.12.26") & (ep["state"] == "actuated")
    print("excluded (bad sample):", ep.loc[bad, ["date", "type", "state", "meas_pct"]].round(1).values.tolist())
    ep = ep[~bad]
    dropped = ep[ep["meas_pct"] < 0]
    if len(dropped):
        print("dropped (negative):", dropped[["date", "state", "meas_pct"]].round(1).values.tolist())
    ep = ep[ep["meas_pct"] >= 0]
    return ep["meas_pct"].to_numpy(), ep["proj_pct"].to_numpy()


plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "ytick.right": True,
    "xtick.major.size": 0, "ytick.major.size": 2.5, "ytick.minor.size": 1.3,
    "ytick.major.width": 0.6, "ytick.minor.width": 0.5, "xtick.major.pad": 3, "ytick.major.pad": 2,
    "axes.labelpad": 2, "hatch.linewidth": 0.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600,
})


def compound(cp_m, step):
    return 100 * ((1 + cp_m / 100) * (1 + np.asarray(step) / 100) - 1)


def main():
    cp = chempol_changes()
    ep_meas, ep_proj = electropol_changes()
    cp_m, cp_sd = cp.mean(), cp.std(ddof=1)
    pts = compound(cp_m, ep_meas)
    ep_m = pts.mean()
    ep_sd = np.hypot(pts.std(ddof=1), cp_sd * (1 + ep_meas.mean() / 100))   # pieces + chem-pol step, in quadrature
    ceiling = compound(cp_m, ep_proj).mean()
    print(f"\nchem-pol  {cp_m:.1f} +/- {cp_sd:.1f} %  (n={len(cp)})")
    print(f"electropol measured, vs decell  {ep_m:.1f} +/- {ep_sd:.1f} %  (n={len(pts)}); "
          f"step alone {ep_meas.mean():.1f} +/- {ep_meas.std(ddof=1):.1f} % (median {np.median(ep_meas):.1f})")
    print(f"charge ceiling, same pieces, vs decell  {ceiling:.1f} %  (step alone {ep_proj.mean():.1f} %)")
    print(f"apparent efficiency (mean measured step / mean projected step)  {ep_meas.mean() / ep_proj.mean():.2f}")

    fig = plt.figure(figsize=(1.5, 1.5))
    ax = fig.add_axes([0.27, 0.22, 0.68, 0.73])
    x = np.arange(3); w = 0.62
    ekw = dict(lw=0.6, capsize=1.8, capthick=0.6, ecolor="black")
    ax.hlines(0, -0.5 * w, 0.5 * w, color="black", lw=1.2)                   # decell = 0 %
    ax.bar(1, cp_m, w, color="0.55", edgecolor="black", lw=0.6, yerr=cp_sd, error_kw=ekw)
    ax.bar(2, ep_m, w, color=RED, edgecolor="black", lw=0.6, yerr=ep_sd, error_kw=ekw)
    ax.hlines(ceiling, 2 - 0.5 * w - 0.08, 2 + 0.5 * w + 0.08, color="black", lw=0.7, ls=(0, (2.5, 1.5)))
    rng = np.random.default_rng(0)
    ax.scatter(1 + rng.uniform(-0.15, 0.15, len(cp)), cp, s=3, color="black", lw=0, zorder=3)
    ax.scatter(2 + rng.uniform(-0.15, 0.15, len(pts)), pts, s=3, facecolor="white", edgecolor="black",
               lw=0.4, zorder=3)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlim(-0.6, 2.6)
    top = 50 * np.ceil(max(pts.max(), ceiling, ep_m + ep_sd) * 1.05 / 50)
    low = min(0, 25 * np.floor(min(cp.min(), pts.min()) / 25))       # room below zero if a piece lost mass
    ax.set_ylim(low, top); ax.set_yticks(np.arange(0, top + 1, 50)); ax.set_yticks(np.arange(low, top + 1, 25), minor=True)
    ax.set_xticks(x, ["Decell", "Chem-\npol", "Electro-\npol"])
    ax.set_ylabel("Mass change (%)")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"mass_gain_decell_chempol_electropol.{ext}")


if __name__ == "__main__":
    main()
