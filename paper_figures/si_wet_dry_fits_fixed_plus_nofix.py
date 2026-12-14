"""Exploratory variant of si_wet_dry_fits_chempol.py: 07.23 (treated as formalin fixed) + 8.17 no-fix pieces, 4 dunks, pooled.
Filled = fixed, open = not fixed.  Solid line + 95 % CI band = pooled origin fit; thin dashed = fixed only, dotted = not fixed only.
No-fix run-piece rule: only the >4x decimal slip (0.385 g) is corrected (chem-pol can raise wet mass there).
Does not change the main bar.   Run:  /opt/miniconda3/bin/python paper_figures/si_wet_dry_fits_fixed_plus_nofix.py
"""
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import si_wet_dry_fits_chempol as S
mg = S.mg
NOFIX = mg.ROOT / "8.17.26_no_fix_decell_tissue_experiments/no_fix_chicken_dry_wet_weights.tsv"

fx = S.load()
nf = pd.read_csv(NOFIX, sep="\t"); nf.columns = ["type", "dw", "dd", "cw", "cd"]
nf[["dw", "dd", "cw", "cd"]] = nf[["dw", "dd", "cw", "cd"]].apply(pd.to_numeric, errors="coerce") * 1000
nf.loc[nf.dw > 4 * nf.cw, "dw"] /= 10
fig = plt.figure(figsize=(3.45, 1.6)); W, H = fig.get_size_inches(); F = {}
for i, (name, w, d, col, xl, yl) in enumerate((("Decell", "dw", "dd", "0.55", 80, 10), ("Chem-pol", "cw", "cd", mg.RED, 50, 20))):
    a, b = fx.dropna(subset=[w, d]), nf.dropna(subset=[w, d])
    xa, ya, xb, yb = (v.to_numpy() for v in (a[w], a[d], b[w], b[d]))
    f, fa, fb = S.fit(np.r_[xa, xb], np.r_[ya, yb]), S.fit(xa, ya), S.fit(xb, yb); F[name] = (f, fa, fb)
    ss = lambda x, y, k: ((y - k * x) ** 2).sum()
    s1 = ss(xa, ya, fa["k"]) + ss(xb, yb, fb["k"]); s0 = ss(np.r_[xa, xb], np.r_[ya, yb], f["k"]); df = len(xa) + len(xb) - 2
    for nm, q in (("pooled", f), ("fixed", fa), ("nofix", fb)):
        print(f"{name} {nm}: k {q['k']:.4f} +/- {q['t']*q['se']:.4f} R2 {q['r2']:.3f} n {q['n']}")
    print(f"  slopes differ? F p = {stats.f.sf((s0 - s1) / (s1 / df), 1, df):.3f}")
    ax = fig.add_axes([(0.36 + 1.72 * i) / W, 0.28 / H, 1.28 / W, 1.14 / H]); xs = np.linspace(0, xl, 50)
    ax.fill_between(xs, (f["k"] - f["t"] * f["se"]) * xs, (f["k"] + f["t"] * f["se"]) * xs, color=col, alpha=0.2, lw=0)
    ax.plot(xs, f["k"] * xs, color=col)
    ax.plot(xs, fa["k"] * xs, color="black", lw=0.5, ls=(0, (4, 2))); ax.plot(xs, fb["k"] * xs, color="black", lw=0.5, ls=(0, (1, 1.5)))
    ax.scatter(xa, ya, s=8, color="black", lw=0, zorder=3, label="Fixed"); ax.scatter(xb, yb, s=8, facecolor="white", edgecolor="black", lw=0.6, zorder=3, label="Not fixed")
    ax.set_title(name, pad=3); ax.set_xlim(0, xl); ax.set_ylim(0, yl); ax.set_xlabel("Wet weight (mg)"); ax.set_ylabel("Dry weight (mg)")
    for axis, st in ((ax.xaxis, 20), (ax.yaxis, 5)):
        axis.set_major_locator(plt.MultipleLocator(st)); axis.set_minor_locator(plt.MultipleLocator(st / 2))
    ax.text(0.05, 0.95, f"$y$ = {f['k']:.3f}$x$\n$R^2$ = {f['r2']:.2f}, $n$ = {f['n']}", transform=ax.transAxes, va="top", fontsize=5.5)
    if i: ax.legend(frameon=False, fontsize=5.5, loc="lower right", handlelength=0.8, handletextpad=0.3, borderaxespad=0.2)
for ext in ("pdf", "svg", "png"):
    fig.savefig(mg.OUT / f"si_wet_dry_fits_fixed_plus_nofix.{ext}")

sf = fx[fx.cw.notna() & fx.type.astype(str).str.contains("1000um")]; sf = sf[sf.cw / sf.dw < 0.9]     # the six bar pieces
sn = nf[nf.cw.notna()]; rng = np.random.default_rng(0)
def pct(s, kd, kc): return 100 * (s.cd.fillna(kc * s.cw) / (kd * s.dw) - 1)
for nm, s, j in (("six bar pieces, fixed-only fits", sf, 1), ("six bar pieces, pooled fits", sf, 0),
                 ("12 no-fix pieces, no-fix fits", sn, 2), ("12 no-fix pieces, pooled fits", sn, 0), ("all 18, pooled fits", pd.concat([sf, sn]), 0)):
    d, c = F["Decell"][j], F["Chem-pol"][j]; p = pct(s, d["k"], c["k"])
    dr = [pct(s, d["k"] + d["se"] * u, c["k"] + c["se"] * v).mean() for u, v in zip(rng.standard_t(d["n"] - 1, 4000), rng.standard_t(c["n"] - 1, 4000))]
    print(f"{nm}: n {len(p)} mean {p.mean():.1f} sd {p.std():.1f}  slope-only 95% {np.percentile(dr, 2.5):.0f} to {np.percentile(dr, 97.5):.0f}")
