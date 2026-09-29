"""
What 4 chem-pol dunks do to DRY mass - 2026-08-24 freeze-dried set.

Source: "pyyrole chickenbots weights - dunking_chem_pol_freeze_dry_8.24.26.csv"
Eight samples, each weighed dry twice: once decellularized, once after 4 dunks of
chemical polymerisation, both after freeze-drying. Same sample both times, so every
comparison here is PAIRED - each sample is its own control, which is what makes n = 2
per cell survivable.

Three figures, as asked:
  1. everything pooled, all eight treated as one group
  2. split by acetic acid treatment
  3. split by formalin fixation

The two splits are orthogonal: the sheet is a balanced 2 x 2 (acid x fixed) with n = 2
in every cell, so figures 2 and 3 are two views of the same eight samples, not two
different subsets.

DECIMAL SLIP - row 9 of the sheet reads 0.022 g decellularized against 0.0021 g after
chem pol, a 10.5x drop where every other sample moves by <17%, and 0.022 g is 4x the
heaviest other sample. This is the same 10x entry error that
wet_dry_weight_analysis_nofix.py screens for with the "decell > 4x chem-pol" rule, so
the same rule is applied here and the value is read as 0.0022 g. The correction is
printed, the point is drawn hollow with a dashed leader in every figure, and the
summary is reported BOTH ways so the conclusion never rests on the repair.

WHAT THE DATA SAYS, up front: dry mass goes DOWN through the dunks - 7 of 8 samples
lose mass, one is unchanged, none gain. That is the opposite of what depositing PPy
onto the scaffold should do on its own, so the dunks are removing more tissue than the
polymer they add. Neither acetic acid nor fixation changes that, and the two group
means land within 1 percentage point of each other in both splits.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

CSV = "pyyrole chickenbots weights - dunking_chem_pol_freeze_dry_8.24.26.csv"
SLIP_RATIO = 4.0                       # decell > 4x chem-pol => 10x entry error

PALETTE = ["#2b6cb0", "#c0392b"]       # two groups; CVD-checked pair
POOLED = "#7d5ba6"
INK, MUTED = "#1a1a19", "#6b6b66"

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 150, "font.size": 10,
    "axes.edgecolor": "#c8c8c4", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": "#e6e6e2", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.facecolor": "white",
})

# ------------------------------------------------------------------- load ---
d = pd.read_csv(CSV)
d.columns = ["type", "decell_g", "chempol_g"]
d.insert(0, "row", d.index + 2)                       # spreadsheet row, traceable
d["acid"] = d["type"].str.contains("Acetic", case=False)
d["fixed"] = ~d["type"].str.contains("no fix", case=False)
d["sample"] = [f"S{i+1}" for i in range(len(d))]

print(f"read {CSV}: {len(d)} samples")
print(f"  design: {d.groupby(['acid', 'fixed']).size().to_dict()}  (acid, fixed) -> n")

# -------------------------------------------------- decimal-slip screening ---
d["slip"] = d["decell_g"] > SLIP_RATIO * d["chempol_g"]
for i in d.index[d["slip"]]:
    old = d.at[i, "decell_g"]
    print(f"\n  DECIMAL SLIP, sheet row {d.at[i,'row']} ({d.at[i,'type']}): "
          f"decell {old:g} -> {old/10:g} g  "
          f"(was {old/d.at[i,'chempol_g']:.1f}x its own chem-pol weight)")
    d.at[i, "decell_g"] = old / 10.0
if not d["slip"].any():
    print("  no decimal slips found")

d["decell_mg"] = d["decell_g"] * 1000
d["chempol_mg"] = d["chempol_g"] * 1000
d["delta_mg"] = d["chempol_mg"] - d["decell_mg"]
d["pct"] = d["delta_mg"] / d["decell_mg"] * 100.0
d["group_acid"] = np.where(d["acid"], "acetic acid", "no acetic acid")
d["group_fix"] = np.where(d["fixed"], "formalin-fixed", "no fixation")

clean = d[~d["slip"]]


def summarise(frame, name):
    lo, hi = frame["pct"].min(), frame["pct"].max()
    return (f"{name:16s} n={len(frame)}  mean {frame['pct'].mean():+6.2f}%  "
            f"median {frame['pct'].median():+6.2f}%  range {lo:+.1f}..{hi:+.1f}%  "
            f"({int((frame['pct'] < 0).sum())} lost, "
            f"{int((frame['pct'] == 0).sum())} unchanged, "
            f"{int((frame['pct'] > 0).sum())} gained)")


# The 08.17 no-fix analysis put dry retention at 0.997 with a 95% CI of
# [-20.5%, +23.7%] and said outright that the only way to resolve it was to dry-weigh
# the SAME sample before and after the dunks. This sheet does exactly that, so the
# paired tests below are the answer to that open question, not a fishing trip.
def paired_tests(frame):
    t = stats.ttest_rel(frame["chempol_mg"], frame["decell_mg"])
    nz = frame[frame["delta_mg"] != 0]
    w = stats.wilcoxon(nz["chempol_mg"], nz["decell_mg"])
    return (f"paired t(n={len(frame)}) = {t.statistic:+.2f}, p = {t.pvalue:.4f}   "
            f"Wilcoxon (n={len(nz)} non-tied) p = {w.pvalue:.4f}")


print("\n=== dry-mass change through 4 chem-pol dunks ===")
print("  " + summarise(d, "all 8"))
print("  " + summarise(clean, "7, slip dropped") + "   <- conclusion holds either way")
TESTS = paired_tests(d)
print(f"  all 8:           {TESTS}")
print(f"  slip dropped:    {paired_tests(clean)}")
for key, label in [("group_acid", "acetic acid"), ("group_fix", "fixation")]:
    print(f"  -- by {label} --")
    for g, sub in d.groupby(key):
        print("  " + summarise(sub, g))


# --------------------------------------------------------------- plotting ---
def spread(values, gap):
    """Push equal/near-equal label positions apart, keeping their order."""
    order = np.argsort(values)
    out = np.array(values, dtype=float)
    for k in range(1, len(order)):
        i, j = order[k - 1], order[k]
        if out[j] - out[i] < gap:
            out[j] = out[i] + gap
    return out


def panel_slope(ax, frame, colour_of, label_of):
    """Paired before/after lines - the whole dataset, one line per sample."""
    span = frame["decell_mg"].max() - frame["chempol_mg"].min()
    ytxt = spread(frame["chempol_mg"].values, span * 0.055)   # S3 and S6 land equal
    for (_, r), yt in zip(frame.iterrows(), ytxt):
        c = colour_of(r)
        ax.plot([0, 1], [r["decell_mg"], r["chempol_mg"]], color=c,
                lw=1.0 if r["slip"] else 1.8,
                ls="--" if r["slip"] else "-", alpha=0.55 if r["slip"] else 1.0,
                zorder=3, marker="o", ms=7,
                mfc="white" if r["slip"] else c, mec=c, mew=1.6)
        if abs(yt - r["chempol_mg"]) > span * 0.008:          # leader for moved labels
            ax.plot([1, 1.09], [r["chempol_mg"], yt], color=c, lw=0.7, alpha=0.55,
                    zorder=2)
        ax.annotate(f"{r['sample']}  {r['pct']:+.1f}%" + ("  (slip)" if r["slip"] else ""),
                    xy=(1.10, yt), xytext=(0, 0), textcoords="offset points",
                    va="center", fontsize=8, color=c if not r["slip"] else MUTED)
    ax.set_xlim(-0.25, 1.62)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["decellularized", "after 4 dunks\nchem pol"], fontsize=9)
    ax.set_ylabel("dry mass (mg)")
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.22)          # headroom so the legend clears the topmost label


def panel_pct(ax, frame, colour_of):
    """Per-sample percentage change, sorted - direction and size at a glance."""
    f = frame.sort_values("pct")
    y = np.arange(len(f))
    ax.barh(y, f["pct"], color=[colour_of(r) for _, r in f.iterrows()], height=0.62,
            alpha=0.9, edgecolor="white", linewidth=0.8,
            hatch=["//" if s else "" for s in f["slip"]])
    for k, (_, r) in enumerate(f.iterrows()):
        inside = r["pct"] < -3.0        # long enough to hold white text
        ax.annotate(f"{r['pct']:+.1f}%", xy=(r["pct"], k),
                    xytext=(6 if inside else -6, 0), textcoords="offset points",
                    ha="left" if inside else "right", va="center",
                    fontsize=8.5, color="white" if inside else INK,
                    fontweight="bold" if inside else "normal")
    ax.axvline(0, color=INK, lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(f["sample"], fontsize=9)
    ax.set_xlabel("change in dry mass (%)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(min(f["pct"].min() * 1.25, -2), 2)


def panel_groups(ax, frame, key, colours):
    """Group means with every individual point shown - n is 2-8, so show them all."""
    groups = list(dict.fromkeys(frame[key]))
    for gi, g in enumerate(groups):
        sub = frame[frame[key] == g]
        c = colours[gi % len(colours)]
        jit = np.linspace(-0.11, 0.11, len(sub))
        ax.scatter(np.full(len(sub), gi) + jit, sub["pct"], s=90, color=c,
                   ec="k", lw=0.6, zorder=5,
                   fc=["white" if s else c for s in sub["slip"]])
        m = sub["pct"].mean()
        ax.plot([gi - 0.26, gi + 0.26], [m, m], color=c, lw=3, zorder=4)
        ax.annotate(f"mean {m:+.1f}%\nn = {len(sub)}", xy=(gi, m), xytext=(0, 13),
                    textcoords="offset points", ha="center", fontsize=9, color=c)
    ax.axhline(0, color=INK, lw=1.0)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, fontsize=9.5)
    ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.set_ylabel("change in dry mass (%)")
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.28)


def figure(key, colours, title, subtitle, fname):
    """One figure = paired lines, per-sample change, group summary."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.6))
    if key is None:
        colour_of = lambda r: POOLED
        d["_pooled"] = "all 8 samples"
        gkey = "_pooled"
    else:
        order = list(dict.fromkeys(d[key]))
        colour_of = lambda r: colours[order.index(r[key]) % len(colours)]
        gkey = key

    panel_slope(axes[0], d, colour_of, None)
    axes[0].set_title("every sample, weighed dry twice\n"
                      "lines run downhill = mass lost through the dunks", fontsize=9.5)
    panel_pct(axes[1], d, colour_of)
    axes[1].set_title("change per sample, sorted\n"
                      "hatched = the repaired decimal-slip row", fontsize=9.5)
    panel_groups(axes[2], d, gkey, colours if key else [POOLED])
    axes[2].set_title("group mean, with every sample shown\n"
                      "hollow marker = repaired decimal-slip row", fontsize=9.5)
    if key is None:
        axes[2].annotate(TESTS.replace("   ", "\n") +
                         "\nn = 8 is small - the direction is the finding,\n"
                         "the exact percentage is not",
                         xy=(0.02, 0.97), xycoords="axes fraction", ha="left",
                         va="top", fontsize=8.5, color=MUTED)

    if key is not None:
        handles = [plt.Line2D([], [], color=colours[i % len(colours)], lw=8, label=g)
                   for i, g in enumerate(dict.fromkeys(d[key]))]
        axes[0].legend(handles=handles, fontsize=9, loc="upper right")

    fig.suptitle(f"{title}\n{subtitle}", fontweight="bold", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(fname, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {fname}")


HEAD = "Dry mass through 4 chem-pol dunks - 2026-08-24 freeze-dried set"
n_lost = int((d["pct"] < 0).sum())

figure(None, [POOLED], HEAD,
       f"all eight samples pooled - {n_lost} of {len(d)} lose dry mass, "
       f"mean {d['pct'].mean():+.1f}%, and none gain any",
       "chempol_dry_weight_all.png")

acid_m = d.groupby("group_acid")["pct"].mean()
figure("group_acid", PALETTE, HEAD,
       f"split by acetic acid treatment - {acid_m.get('acetic acid'):+.1f}% with acid vs "
       f"{acid_m.get('no acetic acid'):+.1f}% without: the acid makes no difference here",
       "chempol_dry_weight_by_acid.png")

fix_m = d.groupby("group_fix")["pct"].mean()
figure("group_fix", PALETTE, HEAD,
       f"split by formalin fixation - {fix_m.get('formalin-fixed'):+.1f}% fixed vs "
       f"{fix_m.get('no fixation'):+.1f}% unfixed: fixation makes no difference either, "
       "though fixed samples start ~1.6x heavier",
       "chempol_dry_weight_by_fixation.png")

out = d[["row", "sample", "type", "acid", "fixed", "decell_mg", "chempol_mg",
         "delta_mg", "pct", "slip"]]
out.round(4).to_csv("chempol_dry_weight_change_20260824.csv", index=False)
pd.set_option("display.width", 200, "display.max_columns", 20)
print("\n=== per-sample ===")
print(out.round(3).to_string(index=False))
print("\n=== starting dry mass by group (the one place the groups DO differ) ===")
for key in ("group_acid", "group_fix"):
    for g, sub in d.groupby(key):
        print(f"  {g:16s} decell {sub['decell_mg'].mean():.2f} mg "
              f"(range {sub['decell_mg'].min():.2f}-{sub['decell_mg'].max():.2f}), n={len(sub)}")
print("\nsaved chempol_dry_weight_change_20260824.csv")
