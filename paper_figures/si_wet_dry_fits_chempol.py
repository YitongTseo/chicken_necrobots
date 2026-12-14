"""Supplement to mass_gain_decell_chempol_electropol: the wet->dry fits behind its chem-pol bar.

Panel 1 decell: 14 sacrificial pieces.  Panel 2 chem-pol (4 dunks): the 4 fixed
(07.23) run pieces that were also dried (mass_gain POOL_NOFIX_CHEMPOL = True would add the 5 no-fix pieces).
dry = k * wet through the origin (least squares); band = 95 % CI of the fit (t, n-1 df).  Same data handling as
mass_gain_decell_chempol_electropol.py; pieces of both thicknesses and grain directions are pooled, as there.
One chem-pol wet weight is corrected for a 10x decimal slip (0.429 -> 0.0429 g; confirmed by Yitong 2026-11-30).
R2 = 1 - SSres / SStot about the mean.
Panel 3 paired: 8 pieces (500 um, ALONG) dried, weighed, dunked 4x, dried and weighed again, 8.24.26 sheet; no wet weights, no
model.  Filled/solid = formalin fixed, open/dashed = not fixed; acid and no-acid pieces pooled.  S8 decell 0.022 g read as 0.0022 g
(10x slip); statistics are printed with and without it.
Run:  /opt/miniconda3/bin/python paper_figures/si_wet_dry_fits_chempol.py
"""
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mass_gain_decell_chempol_electropol as mg        # rcParams, paths, and the bar values for the cross-check

plt.rcParams.update({"xtick.top": True, "xtick.major.size": 2.5, "xtick.minor.size": 1.3, "xtick.major.width": 0.6,
                     "xtick.minor.width": 0.5, "xtick.major.pad": 2, "axes.titlesize": 7, "lines.linewidth": 0.9})


PAIRED_CSV = mg.ROOT / "8.17.26_no_fix_decell_tissue_experiments/pyyrole chickenbots weights - dunking_chem_pol_freeze_dry_8.24.26.csv"


def paired_panel(ax):
    p = pd.read_csv(PAIRED_CSV); p.columns = ["type", "a", "b"]; p[["a", "b"]] *= 1000
    slip = p.a > 4 * p.b; p.loc[slip, "a"] /= 10
    fixed = ~p.type.str.contains("no fix")
    for a, b, fx in zip(p.a, p.b, fixed):
        ax.plot([0, 1], [a, b], color="0.55", lw=0.7, ls="-" if fx else (0, (2.5, 1.5)), zorder=2)
        ax.scatter([0, 1], [a, b], s=8, facecolor="black" if fx else "white", edgecolor="black", lw=0.6, zorder=3)
    ax.set_xlim(-0.4, 1.4); ax.set_ylim(0, 10); ax.set_xticks([0, 1], ["Decell", "Chem-pol"])
    ax.yaxis.set_major_locator(plt.MultipleLocator(5)); ax.yaxis.set_minor_locator(plt.MultipleLocator(2.5))
    ax.set_ylabel("Dry weight (mg)"); ax.set_title("Paired", pad=3)
    pct = 100 * (p.b / p.a - 1)
    for nm, m in (("all", pct.notna()), ("without slip", ~slip), ("fixed", fixed), ("not fixed", ~fixed)):
        print(f"paired {nm}: n {m.sum()} mean {pct[m].mean():.1f} +/- {pct[m].std():.1f} %  t-test on mg p {stats.ttest_rel(p.a[m], p.b[m]).pvalue:.4f}  on pct p {stats.ttest_1samp(pct[m], 0).pvalue:.4f}")
    ax.text(0.05, 0.95, f"{pct.mean():.1f} ± {pct.std():.1f}%".replace("-", "\u2212", 1) + f"\n$n$ = {len(p)}", transform=ax.transAxes, va="top", fontsize=5.5)


def load():
    df = pd.read_csv(mg.CHEMPOL_CSV)
    df.columns = ["type", "dw", "dd", "cw", "cd"]
    for c in df.columns[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce") * 1000     # mg
    df["fix_c"] = df.cw > df.dw; df.loc[df.fix_c, "cw"] /= 10
    df["fix_d"] = df.dw > 4 * df.cw; df.loc[df.fix_d, "dw"] /= 10
    df.loc[df.cd > df.cw, "cd"] = np.nan
    return df


def fit(x, y):
    n = len(x); k = (x * y).sum() / (x * x).sum(); r = y - k * x
    se = np.sqrt((r ** 2).sum() / (n - 1) / (x * x).sum()); t = stats.t.ppf(0.975, n - 1)
    return dict(n=n, k=k, se=se, t=t, r2=1 - (r ** 2).sum() / ((y - y.mean()) ** 2).sum(), free=stats.linregress(x, y))


def main():
    df = load()
    dec = df.dropna(subset=["dw", "dd"]); cp = df.dropna(subset=["cw", "cd"])
    panels = [("Decell", dec.dw.to_numpy(), dec.dd.to_numpy(), dec.fix_d.to_numpy(), "0.55", (0, 80), (0, 10), 20, 5),
              ("Chem-pol", cp.cw.to_numpy(), cp.cd.to_numpy(), cp.fix_c.to_numpy(), mg.RED, (0, 50), (0, 20), 20, 5)]
    fig = plt.figure(figsize=(5.17, 1.6)); W, H = fig.get_size_inches(); fits = []
    for i, (name, x, y, fixed, col, xl, yl, dx, dy) in enumerate(panels):
        fx_x, fx_y = x, y
        if i == 1 and mg.POOL_NOFIX_CHEMPOL:
            nw, nd = mg.nofix_chempol_pairs(); x, y = np.r_[x, nw * 1000], np.r_[y, nd * 1000]
        f = fit(x, y); fits.append(f); fr = f["free"]
        ax = fig.add_axes([(0.36 + 1.72 * i) / W, 0.28 / H, 1.28 / W, 1.14 / H])
        xs = np.linspace(0, xl[1], 50)
        ax.fill_between(xs, (f["k"] - f["t"] * f["se"]) * xs, (f["k"] + f["t"] * f["se"]) * xs, color=col, alpha=0.2, lw=0)
        ax.plot(xs, f["k"] * xs, color=col, zorder=2)
        ax.scatter(fx_x, fx_y, s=8, color="black", lw=0, zorder=3, label="Fixed")
        if len(x) > len(fx_x):
            ax.scatter(x[len(fx_x):], y[len(fx_x):], s=8, facecolor="white", edgecolor="black", lw=0.6, zorder=3, label="Not fixed")
            ax.legend(frameon=False, fontsize=5.5, loc="lower right", handlelength=0.8, handletextpad=0.3, borderaxespad=0.2)
        ax.set_title(name, pad=3); ax.set_xlim(*xl); ax.set_ylim(*yl)
        assert x.max() < xl[1] and y.max() < yl[1]
        ax.xaxis.set_major_locator(plt.MultipleLocator(dx)); ax.xaxis.set_minor_locator(plt.MultipleLocator(dx / 2))
        ax.yaxis.set_major_locator(plt.MultipleLocator(dy)); ax.yaxis.set_minor_locator(plt.MultipleLocator(dy / 2))
        ax.set_xlabel("Wet weight (mg)"); ax.set_ylabel("Dry weight (mg)")
        ax.text(0.05, 0.95, f"$y$ = {f['k']:.3f}$x$\n$R^2$ = {f['r2']:.2f}, $n$ = {f['n']}", transform=ax.transAxes, va="top", fontsize=5.5)
        print(f"{name}: k {f['k']:.4f}  95% CI {f['k']-f['t']*f['se']:.4f}-{f['k']+f['t']*f['se']:.4f}  R2 {f['r2']:.3f}  n {f['n']}  | "
              f"free line: slope {fr.slope:.4f} intercept {fr.intercept:+.2f} +/- {fr.intercept_stderr:.2f} mg R2 {fr.rvalue**2:.3f}")
        print(pd.DataFrame(dict(wet=x, dry=y, dry_over_wet=y / x)).round(3).to_string(index=False))
    paired_panel(fig.add_axes([(0.36 + 1.72 * 2) / W, 0.28 / H, 1.28 / W, 1.14 / H]))
    for ext in ("pdf", "svg", "png"):
        fig.savefig(mg.OUT / f"si_wet_dry_fits_chempol.{ext}")

    # cross-check with the bar, and what the slope uncertainty / fit form does to it (same six pieces)
    s = df[df.cw.notna() & df.type.astype(str).str.contains("1000um")].copy()
    def bar(kd, kc): return (100 * (s.cd.fillna(kc * s.cw) / (kd * s.dw) - 1)).to_numpy()
    kd, kc = fits[0]["k"], fits[1]["k"]; keep = (s.cw / s.dw < 0.9).to_numpy() | (not mg.EXCLUDE_TUKEY_CHEMPOL)
    ref = mg.chempol_changes(); assert np.allclose(np.sort(bar(kd, kc)[keep]), np.sort(ref))
    rng = np.random.default_rng(0)
    draws = [bar(a, b)[keep].mean() for a, b in zip(kd + fits[0]["se"] * rng.standard_t(13, 20000), kc + fits[1]["se"] * rng.standard_t(fits[1]["n"] - 1, 20000))]
    print("bar %.1f %%; 95%% range of the mean from slope uncertainty alone: %.0f to %.0f %%" % (ref.mean(), *np.percentile(draws, [2.5, 97.5])))
    print("pieces:", ref.round(1))


if __name__ == "__main__":
    main()
