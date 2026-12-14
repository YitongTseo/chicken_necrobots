"""FINAL supplement to the mass-gain figure: fixed and unfixed fitted separately, on the same axes, plus the paired weights.

Circles/solid = fixed (07.23 sheet), diamonds/dashed = not fixed (8.17 sheet).  Origin fits, 95 % CI bands.  The main bar uses
the FIXED fits only.  Paired panel: 8.24 sheet.  See METHODS_NOTES.md for corrections and exclusions.
Run:  /opt/miniconda3/bin/python paper_figures/si_wet_dry_fits_final.py
"""
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import si_wet_dry_fits_chempol as S
mg = S.mg
C_FIX, C_NO = mg.RED, "#257de0"
SHOW_UNFIXED_DECELL = True

fx = S.load()
nf = pd.read_csv(mg.NOFIX_TSV, sep="\t"); nf.columns = ["type", "dw", "dd", "cw", "cd"]
nf[["dw", "dd", "cw", "cd"]] = nf[["dw", "dd", "cw", "cd"]].apply(pd.to_numeric, errors="coerce") * 1000
fig = plt.figure(figsize=(5.17, 1.6)); W, H = fig.get_size_inches()
add = lambda i: fig.add_axes([(0.36 + 1.72 * i) / W, 0.28 / H, 1.28 / W, 1.14 / H])
for i, (name, w, d, xl, yl) in enumerate((("Decell", "dw", "dd", 80, 15), ("Chem-pol", "cw", "cd", 50, 20))):
    ax = add(i); xs = np.linspace(0, xl, 50); ss1 = n = 0; allx, ally = [], []
    for k, (lab, df, col, mk, ls, s) in enumerate((("Fixed", fx, C_FIX, "o", "-", 8), ("Not fixed", nf, C_NO, "D", (0, (3, 1.5)), 7))):
        if k and i == 0 and not SHOW_UNFIXED_DECELL: continue
        q = df.dropna(subset=[w, d]); x, y = q[w].to_numpy(), q[d].to_numpy(); f = S.fit(x, y)
        assert x.max() < xl and y.max() < yl
        ax.fill_between(xs, (f["k"] - f["t"] * f["se"]) * xs, (f["k"] + f["t"] * f["se"]) * xs, color=col, alpha=0.15, lw=0)
        ax.plot(xs, f["k"] * xs, color=col, ls=ls)
        ax.scatter(x, y, s=s, marker=mk, color=col, edgecolor="white", lw=0.3, zorder=3 + k,
                   label=f"$y$ = {f['k']:.3f}$x$, $R^2$ = {f['r2']:.2f}, $n$ = {f['n']}")
        print(f"{name} {lab}: k {f['k']:.4f} +/- {f['t']*f['se']:.4f} R2 {f['r2']:.3f} n {f['n']}")
    ax.legend(frameon=False, fontsize=5, loc="upper left", handlelength=0.6, handletextpad=0.3, borderaxespad=0.25, labelspacing=0.3)
    ax.set_title(name, pad=3); ax.set_xlim(0, xl); ax.set_ylim(0, yl); ax.set_xlabel("Wet weight (mg)"); ax.set_ylabel("Dry weight (mg)")
    for axis, st in ((ax.xaxis, 20), (ax.yaxis, 5)):
        axis.set_major_locator(plt.MultipleLocator(st)); axis.set_minor_locator(plt.MultipleLocator(st / 2))

ax = add(2); p = pd.read_csv(S.PAIRED_CSV); p.columns = ["type", "a", "b"]; p[["a", "b"]] *= 1000
p.loc[p.a > 4 * p.b, "a"] /= 10; nofix = p.type.str.contains("no fix"); pct = 100 * (p.b / p.a - 1)
for k, (m, col, mk, ls, s, lab) in enumerate(((~nofix, C_FIX, "o", "-", 8, "Fixed"), (nofix, C_NO, "D", (0, (3, 1.5)), 7, "Not fixed"))):
    off = (-0.04, 0.04)[k]                                  # small sideways offset so equal weights stay visible
    for a, b in zip(p.a[m], p.b[m]):
        ax.plot([off, 1 + off], [a, b], color=col, lw=0.7, ls=ls); ax.scatter([off, 1 + off], [a, b], s=s, marker=mk, color=col, edgecolor="white", lw=0.3, zorder=3)
    ax.scatter([], [], s=s, marker=mk, color=col, lw=0, label=f"{lab}, $n$ = {m.sum()}")
ax.legend(frameon=False, fontsize=5, loc="upper left", handlelength=0.6, handletextpad=0.3, borderaxespad=0.25, labelspacing=0.3)
ax.set_xlim(-0.4, 1.4); ax.set_ylim(0, 10); ax.set_xticks([0, 1], ["Decell", "Chem-pol"]); ax.set_title("Paired", pad=3); ax.set_ylabel("Dry weight (mg)")
ax.yaxis.set_major_locator(plt.MultipleLocator(5)); ax.yaxis.set_minor_locator(plt.MultipleLocator(2.5))
for nm, m in (("all", pct.notna()), ("fixed", ~nofix), ("not fixed", nofix)):
    print(f"paired {nm}: {pct[m].mean():.1f} +/- {pct[m].std():.1f} p {stats.ttest_rel(p.a[m], p.b[m]).pvalue:.3f}")
for ext in ("pdf", "svg", "png"):
    fig.savefig(mg.OUT / f"si_wet_dry_fits_final.{ext}")
