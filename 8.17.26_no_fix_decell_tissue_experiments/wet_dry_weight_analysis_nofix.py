"""
Wet -> dry weight modeling for the NO-FIX decellularized chicken constructs
(08.17.26 dataset).

Two stages, same shape as the 07.23.26 "dunking" analysis in
7.15.26_thin_ppy_chicken_experiments/wet_dry_weight_analysis_v3.py:

  1. Decellularized:       8 sacrificial wet/dry pairs (rows 2-9 of the sheet)
  2. 4 Dunks - Chem Pol:   5 run samples that also had a dry weight taken

Both fits are forced through the origin (dry = m * wet, no intercept): a sample
with zero wet mass must have zero dry mass, so the intercept is not a free
parameter.

The fits are then applied to every chem-pol'd sample to get its decellularized
dry weight and its chem-pol dry weight on the same footing, and the two are
plotted against each other.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

TSV = "no_fix_chicken_dry_wet_weights.tsv"
print(f"reading {TSV}")
df = pd.read_csv(TSV, sep="\t")
df.columns = ["type", "decell_wet", "decell_dry", "cp_wet", "cp_dry"]
df.insert(0, "row", df.index + 2)  # spreadsheet row number, for traceability
for c in ["decell_wet", "decell_dry", "cp_wet", "cp_dry"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# ---- outlier screening -----------------------------------------------------
# Only one physical check is safe on this dataset: an exact 10x decimal slip.
# NOTE: unlike the 07.23 fixed-tissue sheet, here the chem-pol dunk does NOT
# reliably reduce wet mass (a few samples come back slightly heavier), so the
# "cp_wet > decell_wet is impossible" rule from v3 is deliberately NOT applied
# -- it would wrongly divide real ~+3% samples by 10. The >4x rule still cleanly
# separates true decimal slips from real biological spread.
print("\nDecimal-slip screening (10x entry errors):")
slip = df["decell_wet"] > 4 * df["cp_wet"]
for idx in df.index[slip]:
    old = df.at[idx, "decell_wet"]
    print(f"  CORRECTED sheet row {df.at[idx, 'row']}: decell_wet {old:g} -> {old/10:g}"
          f"   (was >4x its chem-pol wet weight)")
    df.at[idx, "decell_wet"] = old / 10.0
if not slip.any():
    print("  none found")

bad_dry = (df["cp_dry"] > df["cp_wet"]) | (df["decell_dry"] > df["decell_wet"])
if bad_dry.any():
    print("  DROPPED (dry > wet, unrecoverable):")
    print(df.loc[bad_dry].to_string())
    df.loc[bad_dry, ["decell_dry", "cp_dry"]] = np.nan

# ---- calibration pairs -----------------------------------------------------
decell_cal = df.dropna(subset=["decell_wet", "decell_dry"])
cp_cal = df.dropna(subset=["cp_wet", "cp_dry"])


class OriginFit:
    """Least-squares fit of dry = slope * wet, constrained through (0,0)."""

    def __init__(self, x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        self.x, self.y, self.n = x, y, len(x)
        self.slope = np.sum(x * y) / np.sum(x * x)
        resid = y - self.slope * x
        self.ss_res = np.sum(resid**2)
        self.s_err = np.sqrt(self.ss_res / (self.n - 1))     # residual SD, 1 param
        self.stderr = self.s_err / np.sqrt(np.sum(x * x))    # SE of the slope
        self.r2 = 1 - self.ss_res / np.sum((y - y.mean()) ** 2)
        tval = stats.t.ppf(0.975, self.n - 1)
        self.ci = (self.slope - tval * self.stderr, self.slope + tval * self.stderr)

    def predict(self, x):
        return self.slope * np.asarray(x, float)

    def band(self, xs):
        """95% CI on the fitted line (not a prediction interval)."""
        tval = stats.t.ppf(0.975, self.n - 1)
        se = self.s_err * np.abs(xs) / np.sqrt(np.sum(self.x**2))
        return self.predict(xs) - tval * se, self.predict(xs) + tval * se


FITS = {
    "Decellularized": OriginFit(decell_cal["decell_wet"], decell_cal["decell_dry"]),
    "4 Dunks - Chem Pol": OriginFit(cp_cal["cp_wet"], cp_cal["cp_dry"]),
}

print("\n" + "=" * 64)
print("WET -> DRY FITS (forced through origin)")
print("=" * 64)
for name, f in FITS.items():
    print(f"\n{name}:  n = {f.n}")
    print(f"  dry = {f.slope:.4f} * wet")
    print(f"  dry fraction = {f.slope*100:.2f}%  (95% CI {f.ci[0]*100:.2f}-{f.ci[1]*100:.2f}%)")
    print(f"  R^2 (vs mean) = {f.r2:.4f}   residual SD = {f.s_err*1000:.3f} mg")

# ---- apply the models to every chem-pol'd sample ---------------------------
samples = df[df["cp_wet"].notna()].copy()


def norm_group(t):
    t = str(t).upper()
    if "AGAINST/ALONG" in t or "ALONG/AGAINST" in t:
        grain = "AGAINST/ALONG"
    elif "AGAINST" in t:
        grain = "AGAINST"
    elif "ALONG" in t:
        grain = "ALONG"
    else:
        grain = "?"
    thick = "1000um" if "1000" in t else ("500um" if "500" in t else "?")
    return f"{grain} {thick}"


samples["group"] = samples["type"].apply(norm_group)

# decellularized dry weight is never measured on a run sample (it would have to
# be sacrificed before chem-pol), so it is always the model estimate
samples["decell_dry_est"] = FITS["Decellularized"].predict(samples["decell_wet"])
# chem-pol dry: use the measurement where it exists, else the model
samples["cp_dry_measured"] = samples["cp_dry"]
samples["cp_dry_est"] = samples["cp_dry"].fillna(
    pd.Series(FITS["4 Dunks - Chem Pol"].predict(samples["cp_wet"]), index=samples.index)
)
samples["cp_dry_source"] = np.where(samples["cp_dry"].notna(), "measured", "modeled")

samples["wet_change_pct"] = 100 * (samples["cp_wet"] - samples["decell_wet"]) / samples["decell_wet"]
samples["dry_change_pct"] = 100 * (samples["cp_dry_est"] - samples["decell_dry_est"]) / samples["decell_dry_est"]

out_cols = [
    "row", "type", "group", "decell_wet", "decell_dry_est",
    "cp_wet", "cp_dry_measured", "cp_dry_est", "cp_dry_source",
    "wet_change_pct", "dry_change_pct",
]
samples[out_cols].round(5).to_csv("weight_change_results_nofix.csv", index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 25)
print("\n=== Per-sample results (weights in g) ===")
print(samples[out_cols].round(4).to_string(index=False))

print("\n=== Group means (% change from decellularized) ===")
print(
    samples.groupby("group")[["wet_change_pct", "dry_change_pct"]]
    .agg(["mean", "std", "count"]).round(1).to_string()
)

# ============================ VISUALS =======================================
plt.rcParams.update({"figure.dpi": 130, "font.size": 10})

# --- 1. the two calibration fits --------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
panels = [
    ("Decellularized", decell_cal, "decell_wet", "decell_dry"),
    ("4 Dunks - Chem Pol", cp_cal, "cp_wet", "cp_dry"),
]
for ax, (name, cal, wcol, dcol) in zip(axes, panels):
    f = FITS[name]
    ax.scatter(cal[wcol] * 1000, cal[dcol] * 1000, s=60, color="#2b6cb0", zorder=3,
               edgecolor="white", linewidth=0.6, label="measured wet/dry pairs")
    xs = np.linspace(0, cal[wcol].max() * 1.08, 100)
    lo, hi = f.band(xs)
    ax.fill_between(xs * 1000, lo * 1000, hi * 1000, color="#e53e3e", alpha=0.15,
                    label="95% CI on fit")
    ax.plot(xs * 1000, f.predict(xs) * 1000, color="#e53e3e", lw=2,
            label=f"dry = {f.slope:.3f}·wet")
    ax.set_xlabel(f"{name} wet weight (mg)")
    ax.set_ylabel(f"{name} dry weight (mg)")
    ax.set_title(f"{name}\ndry fraction = {f.slope*100:.1f}%,  R² = {f.r2:.3f},  n = {f.n}")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_xlim(0)
    ax.set_ylim(0)
    ax.grid(alpha=0.3)
fig.suptitle("No-fix decell chicken — wet → dry calibration, forced through origin",
             fontweight="bold")
fig.tight_layout()
fig.savefig("wet_dry_fits_nofix.png", bbox_inches="tight")
print("\nsaved wet_dry_fits_nofix.png")

# --- 2. decell dry  ->  chem-pol dry ----------------------------------------
# Left: each sample as a point (x = decell dry, y = chem-pol dry) against the
# unity line, so anything below the line lost dry mass in the dunks.
# Right: the same samples as paired before/after trajectories.
ORDER = sorted(samples["group"].unique())
colors = dict(zip(ORDER, plt.cm.viridis(np.linspace(0.15, 0.8, len(ORDER)))))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.6))

x = samples["decell_dry_est"] * 1000
y = samples["cp_dry_est"] * 1000
lim = max(x.max(), y.max()) * 1.12

# origin-forced fit of the dry->dry relationship itself. Its slope lands almost
# exactly on unity, so the dashed y=x line is drawn ON TOP of the red fit --
# they really do coincide, that overlap is the result.
dd = OriginFit(samples["decell_dry_est"], samples["cp_dry_est"])
xs = np.linspace(0, lim / 1000, 100)
ax1.plot(xs * 1000, dd.predict(xs) * 1000, color="#e53e3e", lw=2.6, zorder=2,
         label=f"fit: chem-pol dry = {dd.slope:.3f}·decell dry")
ax1.plot([0, lim], [0, lim], "k--", lw=1.3, alpha=0.85, zorder=5,
         label="no change (y = x)")

for g in ORDER:
    for src, marker, face in [("measured", "o", None), ("modeled", "^", "none")]:
        sub = samples[(samples["group"] == g) & (samples["cp_dry_source"] == src)]
        if sub.empty:
            continue
        ax1.scatter(sub["decell_dry_est"] * 1000, sub["cp_dry_est"] * 1000,
                    s=85, marker=marker, zorder=4, linewidth=1.2,
                    color=colors[g] if face is None else "none",
                    edgecolor=colors[g] if face == "none" else "white")

# legend: colour = group, marker = measured vs modeled
for g in ORDER:
    ax1.scatter([], [], s=85, color=colors[g], edgecolor="white", label=g)
ax1.scatter([], [], s=85, marker="o", color="0.35", edgecolor="white",
            label="chem-pol dry measured")
ax1.scatter([], [], s=85, marker="^", color="none", edgecolor="0.35",
            linewidth=1.2, label="chem-pol dry modeled")
ax1.set_xlim(0, lim)
ax1.set_ylim(0, lim)
ax1.set_aspect("equal")
ax1.set_xlabel("Decellularized dry weight (mg, modeled)")
ax1.set_ylabel("4 Dunks — Chem Pol dry weight (mg)")
ax1.set_title(f"Dry weight, decell → chem-pol   (n = {len(samples)})")
ax1.legend(fontsize=8, loc="upper left")
ax1.grid(alpha=0.3)

# paired trajectories
STAGES = ["Decell\n(dry)", "4 Dunks Chem Pol\n(dry)"]
xs2 = np.arange(2)
rng = np.random.default_rng(0)
for _, r in samples.iterrows():
    dx = rng.uniform(-0.04, 0.04)
    ax2.plot(xs2 + dx, [r["decell_dry_est"] * 1000, r["cp_dry_est"] * 1000],
             "-o", color=colors[r["group"]], alpha=0.55, lw=1.4, ms=6,
             markeredgecolor="white", markeredgewidth=0.5, zorder=3)
means = [samples["decell_dry_est"].mean() * 1000, samples["cp_dry_est"].mean() * 1000]
sds = [samples["decell_dry_est"].std() * 1000, samples["cp_dry_est"].std() * 1000]
ax2.errorbar(xs2, means, yerr=sds, fmt="-o", color="k", lw=2.5, ms=10, capsize=5,
             elinewidth=1.5, zorder=5, label=f"mean ± 1 SD (n={len(samples)})")
for g in ORDER:
    ax2.plot([], [], "-o", color=colors[g], label=g)
ax2.annotate(f"{samples['dry_change_pct'].mean():+.1f}% mean dry change",
             (xs2[1], means[1]), textcoords="offset points", xytext=(-14, 18),
             ha="right", fontsize=10, fontweight="bold")
ax2.set_xticks(xs2)
ax2.set_xticklabels(STAGES)
ax2.set_xlim(-0.4, 1.4)
ax2.set_ylim(0)
ax2.set_ylabel("Dry weight (mg)")
ax2.set_title("Paired per-sample dry weight change")
ax2.legend(fontsize=8)
ax2.grid(alpha=0.3)

fig.suptitle("No-fix decell chicken — dry weight across the 4-dunk chem-pol step",
             fontweight="bold")
fig.tight_layout()
fig.savefig("dry_decell_vs_chempol_nofix.png", bbox_inches="tight")
print("saved dry_decell_vs_chempol_nofix.png")

print("\n=== Dry-weight summary (all chem-pol'd samples) ===")
print(f"  n = {len(samples)}  ({(samples['cp_dry_source'] == 'measured').sum()} with a "
      f"measured chem-pol dry weight, {(samples['cp_dry_source'] == 'modeled').sum()} modeled)")
print(f"  Decell dry (mg):   {samples['decell_dry_est'].mean()*1000:.2f} ± "
      f"{samples['decell_dry_est'].std()*1000:.2f}")
print(f"  Chem-pol dry (mg): {samples['cp_dry_est'].mean()*1000:.2f} ± "
      f"{samples['cp_dry_est'].std()*1000:.2f}")
print(f"  Mean dry change:   {samples['dry_change_pct'].mean():+.1f}% ± "
      f"{samples['dry_change_pct'].std():.1f}%")

# --- 3. how much of that dry change is REAL vs calibration uncertainty? ------
# The dry change is not measured on any sample: it compares one model estimate
# (decell dry, from 8 sacrificial pieces that are DIFFERENT physical samples)
# against another. Both slopes carry real uncertainty, and the decell slope's is
# large (+/-21% relative). Propagate both by Monte Carlo over the fitted slope
# distributions so the quoted change comes with an honest interval.
N_MC = 20000
rng_mc = np.random.default_rng(1)
fd, fc = FITS["Decellularized"], FITS["4 Dunks - Chem Pol"]
dw = samples["decell_wet"].to_numpy()
cw = samples["cp_wet"].to_numpy()
cd_meas = samples["cp_dry"].to_numpy()

md = fd.slope + fd.stderr * rng_mc.standard_t(fd.n - 1, N_MC)[:, None]
mc = fc.slope + fc.stderr * rng_mc.standard_t(fc.n - 1, N_MC)[:, None]
decell_dry_mc = md * dw
cp_dry_mc = np.where(np.isnan(cd_meas), mc * cw, cd_meas)
mean_change_mc = np.mean(100 * (cp_dry_mc - decell_dry_mc) / decell_dry_mc, axis=1)
lo_mc, hi_mc = np.percentile(mean_change_mc, [2.5, 97.5])

# what decell dry fraction would put the mean change exactly at zero?
wet_ratio = np.mean(np.where(np.isnan(cd_meas), fc.slope * cw, cd_meas) / dw)
slope_null = wet_ratio

print("\n=== Is the dry loss real? (Monte Carlo over both fitted slopes) ===")
print(f"  Mean dry change: {samples['dry_change_pct'].mean():+.1f}%   "
      f"95% CI [{lo_mc:+.1f}%, {hi_mc:+.1f}%]")
print(f"  P(true mean dry change < 0) = {np.mean(mean_change_mc < 0):.2f}")
print(f"  A decell dry fraction of {slope_null*100:.2f}% would give exactly 0% change;")
print(f"  the fit gives {fd.slope*100:.2f}% with 95% CI "
      f"{fd.ci[0]*100:.2f}-{fd.ci[1]*100:.2f}%  -> the null sits INSIDE the CI"
      if fd.ci[0] < slope_null < fd.ci[1] else "  -> the null sits OUTSIDE the CI")
print(f"  Mean measured WET retention through the dunks: "
      f"{100*np.mean(cw/dw):.1f}% (this part IS directly measured)")

# --- 4. normalized view: decell = 0%, every sample's dry change after pol ----
samples_sorted = samples.sort_values("dry_change_pct")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.6),
                               gridspec_kw={"width_ratios": [1.25, 1]})

# left: per-sample % change, sorted, hatched where the chem-pol dry was modeled
ypos = np.arange(len(samples_sorted))
bar_colors = [colors[g] for g in samples_sorted["group"]]
bars = ax1.barh(ypos, samples_sorted["dry_change_pct"], color=bar_colors,
                edgecolor="k", linewidth=0.6, zorder=3)
for b, src in zip(bars, samples_sorted["cp_dry_source"]):
    if src == "modeled":
        b.set_hatch("///")
        b.set_alpha(0.75)
mean_change = samples["dry_change_pct"].mean()
ax1.axvline(0, color="k", lw=1.4, zorder=4)
ax1.axvspan(lo_mc, hi_mc, color="#e53e3e", alpha=0.10, zorder=1,
            label=f"95% CI on the mean [{lo_mc:+.0f}%, {hi_mc:+.0f}%]")
for edge in (lo_mc, hi_mc):  # the bars sit on top of the span, so mark its edges
    ax1.axvline(edge, color="#e53e3e", lw=1.0, ls=":", alpha=0.8, zorder=5)
ax1.axvline(mean_change, color="#e53e3e", lw=2, ls="--", zorder=4,
            label=f"mean {mean_change:+.1f}%")
for y, v, src in zip(ypos, samples_sorted["dry_change_pct"],
                     samples_sorted["cp_dry_source"]):
    ax1.text(v + (1.2 if v >= 0 else -1.2), y, f"{v:+.0f}%", va="center",
             ha="left" if v >= 0 else "right", fontsize=8.5)
ax1.set_yticks(ypos)
ax1.set_yticklabels([f"row {int(r)}  {g}" for r, g in
                     zip(samples_sorted["row"], samples_sorted["group"])], fontsize=8)
ax1.set_xlabel("Dry weight change from decellularized (%)")
ax1.set_title("Per-sample dry weight change\n(decell = 0%; hatched = chem-pol dry modeled)")
ax1.legend(fontsize=8, loc="lower right")
ax1.grid(alpha=0.3, axis="x")
ax1.set_xlim(min(samples["dry_change_pct"].min(), lo_mc) * 1.35,
             max(samples["dry_change_pct"].max(), hi_mc) * 1.35)

# right: normalized trajectories, everything pinned to 0% at decell
xs3 = np.arange(2)
rng3 = np.random.default_rng(0)
for g in ORDER:
    sub = samples[samples["group"] == g]
    for _, r in sub.iterrows():
        dx = rng3.uniform(-0.035, 0.035)
        ax2.plot(xs3 + dx, [0, r["dry_change_pct"]], "-o", color=colors[g],
                 alpha=0.6, lw=1.5, ms=6, markeredgecolor="white",
                 markeredgewidth=0.5, zorder=3)
for g in ORDER:
    sub = samples[samples["group"] == g]
    ax2.plot([], [], "-o", color=colors[g],
             label=f"{g}  ({sub['dry_change_pct'].mean():+.1f}%, n={len(sub)})")
ax2.errorbar(xs3, [0, mean_change], yerr=[0, samples["dry_change_pct"].std()],
             fmt="-o", color="k", lw=2.6, ms=11, capsize=6, elinewidth=1.6,
             zorder=6, label=f"mean ± 1 SD (n={len(samples)})")
ax2.fill_between(xs3, [0, lo_mc], [0, hi_mc], color="#e53e3e", alpha=0.13,
                 zorder=2, label="95% CI on the mean")
ax2.axhline(0, color="k", lw=1.2, zorder=4)
ax2.annotate(f"{mean_change:+.1f}%", (xs3[1], mean_change),
             textcoords="offset points", xytext=(14, -4), fontsize=12,
             fontweight="bold", zorder=7)
ax2.set_xticks(xs3)
ax2.set_xticklabels(["Decell\n(reference, 0%)", "4 Dunks Chem Pol"])
ax2.set_xlim(-0.35, 1.45)
ax2.set_ylabel("Dry weight change from decellularized (%)")
ax2.set_title("Normalized dry weight trajectories")
ax2.legend(fontsize=8, loc="upper left")
ax2.grid(alpha=0.3)

fig.suptitle("No-fix decell chicken — dry weight change after 4-dunk chem-pol, "
             "normalized to decellularized = 0%", fontweight="bold")
fig.tight_layout()
fig.savefig("dry_change_normalized_nofix.png", bbox_inches="tight")
print("\nsaved dry_change_normalized_nofix.png")

# --- 5. ALONG vs AGAINST, separately ----------------------------------------
# Key point: both groups are scaled by the SAME two fitted slopes, so the slope
# uncertainty is common-mode -- it moves both group means together and largely
# cancels in their DIFFERENCE. So the ALONG-vs-AGAINST contrast is far better
# determined than either absolute dry change, even though both share the same
# shaky decell calibration. The MC below carries that through: it reuses one
# slope draw for both groups rather than drawing independently.
# The single AGAINST/ALONG piece (sheet row 14) is pooled into AGAINST for this
# comparison, so the split is ALONG n=7 vs AGAINST n=5.
GRAIN = {"ALONG 500um": "ALONG", "AGAINST 500um": "AGAINST",
         "AGAINST/ALONG 500um": "AGAINST"}
samples["grain"] = samples["group"].map(GRAIN)
grain_idx = {g: (samples["grain"] == g).to_numpy() for g in samples["grain"].unique()}

per_sample_change_mc = 100 * (cp_dry_mc - decell_dry_mc) / decell_dry_mc  # (N_MC, n)

print("\n" + "=" * 64)
print("ALONG vs AGAINST — delta changes by grain direction")
print("=" * 64)
grain_stats = {}
for g in ["ALONG", "AGAINST", "AGAINST/ALONG"]:
    if g not in grain_idx:
        continue
    m = grain_idx[g]
    n = int(m.sum())
    wet = samples.loc[m, "wet_change_pct"]
    # slope draw AND a bootstrap over which samples are in the group (see the
    # note at the contrast below -- with n as small as 4, sampling error is not
    # optional)
    idx_g = np.flatnonzero(m)
    boot = rng_mc.choice(idx_g, size=(N_MC, n), replace=True)
    dry_mc_g = per_sample_change_mc[np.arange(N_MC)[:, None], boot].mean(axis=1)
    lo_g, hi_g = np.percentile(dry_mc_g, [2.5, 97.5])
    grain_stats[g] = dict(n=n, wet_mean=wet.mean(), wet_sd=wet.std(),
                          dry_mean=samples.loc[m, "dry_change_pct"].mean(),
                          dry_sd=samples.loc[m, "dry_change_pct"].std(),
                          lo=lo_g, hi=hi_g, p_loss=float(np.mean(dry_mc_g < 0)))
    s = grain_stats[g]
    print(f"\n{g}  (n = {n})")
    print(f"  WET change (measured): {s['wet_mean']:+.1f}% ± {s['wet_sd']:.1f}%")
    print(f"  DRY change (modeled):  {s['dry_mean']:+.1f}% ± {s['dry_sd']:.1f}%"
          f"   95% CI [{s['lo']:+.1f}%, {s['hi']:+.1f}%]   P(loss) = {s['p_loss']:.2f}")

# the contrast, where the common-mode slope error cancels
if "ALONG" in grain_idx and "AGAINST" in grain_idx:
    a_m, g_m = grain_idx["ALONG"], grain_idx["AGAINST"]
    # Two independent sources of error, and BOTH have to be in here:
    #   (a) the fitted slopes -- common-mode, cancels in the difference
    #   (b) which samples happened to land in each group -- does NOT cancel, and
    #       with n=4 vs n=7 this dominates. Bootstrapping the samples within each
    #       group alongside the slope draw is what keeps the interval honest;
    #       slope-only propagation would report a spuriously certain result.
    ia = np.flatnonzero(a_m)
    ig = np.flatnonzero(g_m)
    boot_a = rng_mc.choice(ia, size=(N_MC, len(ia)), replace=True)
    boot_g = rng_mc.choice(ig, size=(N_MC, len(ig)), replace=True)
    rows = np.arange(N_MC)[:, None]
    diff_mc = (per_sample_change_mc[rows, boot_g].mean(axis=1)
               - per_sample_change_mc[rows, boot_a].mean(axis=1))
    d_lo, d_hi = np.percentile(diff_mc, [2.5, 97.5])
    wet_a = samples.loc[a_m, "wet_change_pct"]
    wet_g = samples.loc[g_m, "wet_change_pct"]
    t_w, p_w = stats.ttest_ind(wet_g, wet_a, equal_var=False)
    u_w, p_u = stats.mannwhitneyu(wet_g, wet_a, alternative="two-sided")

    print("\n" + "-" * 64)
    print("CONTRAST: AGAINST minus ALONG")
    print("-" * 64)
    print(f"  DRY change difference: {diff_mc.mean():+.1f} pp"
          f"   95% CI [{d_lo:+.1f}, {d_hi:+.1f}] pp")
    print(f"  P(AGAINST > ALONG) = {np.mean(diff_mc > 0):.3f}")
    p_drop = (1 - 1 / len(ig)) ** len(ig)
    print("  CAVEAT: the slope error does cancel here, but a percentile bootstrap")
    print(f"  on n={len(ig)} is anti-conservative -- {p_drop*100:.0f}% of resamples drop any")
    print("  given AGAINST sample, including the ones that behave like ALONG, which")
    print("  inflates the difference. Trust the Welch/Mann-Whitney p-values on the")
    print("  MEASURED wet change instead.")
    print(f"\n  WET change difference (directly measured): "
          f"{wet_g.mean()-wet_a.mean():+.1f} pp")
    print(f"    Welch t-test:   t = {t_w:.2f}, p = {p_w:.3f}")
    print(f"    Mann-Whitney U: U = {u_w:.0f}, p = {p_u:.3f}")
    print(f"\n  AGAINST individual wet changes: "
          f"{', '.join(f'{v:+.1f}%' for v in sorted(wet_g))}")
    print(f"  ALONG   individual wet changes: "
          f"{', '.join(f'{v:+.1f}%' for v in sorted(wet_a))}")

# figure: the two grains side by side, wet (measured) and dry (modeled)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.4))
GORDER = [g for g in ["ALONG", "AGAINST", "AGAINST/ALONG"] if g in grain_stats]
gcolors = {"ALONG": "#68a357", "AGAINST": "#4c3b8f", "AGAINST/ALONG": "#2c8fa3"}
xg = np.arange(len(GORDER))
rng4 = np.random.default_rng(3)

for ax, col, title, show_ci in [
    (ax1, "wet_change_pct", "WET weight change (directly measured)", False),
    (ax2, "dry_change_pct", "DRY weight change (model-propagated)", True),
]:
    for xi, g in zip(xg, GORDER):
        m = grain_idx[g]
        vals = samples.loc[m, col].to_numpy()
        jit = rng4.uniform(-0.09, 0.09, len(vals))
        ax.scatter(np.full(len(vals), xi) + jit, vals, s=70, color=gcolors[g],
                   alpha=0.55, edgecolor="white", linewidth=0.8, zorder=3)
        mu, sd = vals.mean(), vals.std()
        ax.errorbar(xi, mu, yerr=sd, fmt="o", color=gcolors[g], ms=13, capsize=7,
                    elinewidth=2, markeredgecolor="k", markeredgewidth=1.2, zorder=5)
        if show_ci:
            s = grain_stats[g]
            ax.vlines(xi + 0.22, s["lo"], s["hi"], color=gcolors[g], lw=3,
                      alpha=0.45, zorder=4)
        # leftmost group labels to the right, else the text runs into the y-axis
        off, ha = ((18, 12), "left") if xi == 0 else ((-16, 12), "right")
        ax.annotate(f"{mu:+.1f}%", (xi, mu), textcoords="offset points",
                    xytext=off, fontsize=11, fontweight="bold",
                    color=gcolors[g], ha=ha, zorder=6)
    ax.axhline(0, color="k", lw=1.3)
    ax.set_xticks(xg)
    ax.set_xticklabels([f"{g}\n(n={grain_stats[g]['n']})" for g in GORDER])
    ax.set_ylabel("Change from decellularized (%)")
    ax.set_title(title)
    ax.grid(alpha=0.3, axis="y")

ax2.plot([], [], lw=3, color="0.5", alpha=0.45, label="95% CI on the group mean")
ax2.legend(fontsize=8, loc="lower left")
ax1.set_title(ax1.get_title() + f"\nAGAINST − ALONG = "
              f"{wet_g.mean()-wet_a.mean():+.1f} pp,  p = {p_w:.2f} (Welch)")
ax2.set_title(ax2.get_title() + f"\nAGAINST − ALONG = {diff_mc.mean():+.1f} pp"
              f"  95% CI [{d_lo:+.0f}, {d_hi:+.0f}]")

fig.suptitle("No-fix decell chicken — 4-dunk chem-pol effect by grain direction",
             fontweight="bold")
fig.tight_layout()
fig.savefig("grain_change_comparison_nofix.png", bbox_inches="tight")
print("\nsaved grain_change_comparison_nofix.png")
print(f"  Pooled dry retention (origin fit): {dd.slope:.3f}  "
      f"({dd.slope*100:.1f}% of decell dry mass)")
