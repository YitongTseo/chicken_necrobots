"""Final n = 3 figures of the 1000-cycle square-wave runs (ALONG #3 11.14, #4 11.16, #5 12.01).
Input: 11.03.26_BIG_DATA_MARATHON/results/along_<n>_1000cycle/ (longterm_1k_analysis.py).
Retention: each piece is normalised to its OWN cycles 2-26, averaged in 25-cycle bins, then mean +/- sample SD is taken ACROSS
THE THREE PIECES (n = 3), never across cycles.  #3 had its counter electrode at the +10 V limit from cycle 530 (drawn solid; state it in the caption).
Waveform and whole-run traces are % of each piece's length (3.0 / 3.8 / 3.2 mm).
Run: /opt/miniconda3/bin/python paper_figures/endurance_1000cycles.py"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.signal import medfilt, savgol_filter
from matplotlib.lines import Line2D
OUT = Path(__file__).resolve().parent; RES = OUT.parent / "11.03.26_BIG_DATA_MARATHON/results"
COL = {3: "#2a6fbb", 4: "#2a6fbb", 5: "#2a6fbb"}; LS = {3: "-", 4: (0, (4, 1.6)), 5: (0, (1, 1.2))}; MK = {3: "o", 4: "s", 5: "^"};   # all ALONG -> ALONG blue; runs told apart by line style / marker (Yitong 2026-12-16)
L0 = {3: 3.0, 4: 3.8, 5: 3.2}; BIN = 25; CLIP = 530
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 5.5, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.3, "ytick.minor.size": 1.3, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
M = {"swing_um": ("Swing (% of initial)", 1), "Q_minus_mC": ("Cathodic charge (% of initial)", -1), "swing_per_mC": ("Swing per charge (% of initial)", 1)}
D, Z = {}, {}
for n in COL:
    f = RES / f"along_{n}_1000cycle"; D[n] = pd.read_csv(f / f"along{n}_1000cycle_per_cycle.csv"); Z[n] = np.load(f / f"along{n}_1000cycle_scope.npz")
    assert len(D[n]) == 1000 and (D[n].cycle.values == np.arange(1, 1001)).all(), n
mid = None; BINNED = {}
for c, (_, sg) in M.items():
    cols = {}
    for n, d in D.items():
        x = d[d.cycle >= 2]; b = (x.cycle - 2) // BIN; keep = b < 39          # 39 full bins, cycles 2-976; the last bin below is cycles 976-1000
        y = sg * x[c]; ref = y[x.cycle <= 26].mean(); g = (y / ref * 100)[keep].groupby(b[keep]).mean()
        g.loc[39] = (y / ref * 100)[x.cycle > 975].mean(); cols[n] = g; m_ = x.cycle[keep].groupby(b[keep]).mean(); m_.loc[39] = 988.0; mid = m_
    BINNED[c] = pd.DataFrame(cols).set_axis(mid.values, axis=0)

def save(fig, name):
    for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"{name}.{e}")
    plt.close(fig)

# (1) swing and cathodic charge, % of initial: one smoothed curve per piece (local-linear Gaussian, sd SM cycles, on the per-cycle values;
#     display only, the numbers in the summary come from unsmoothed cycles).  ALONG 3 is drawn solid throughout (Yitong 2026-12-02): say in the caption that its counter electrode was at the limit from cycle 530.
SM = 40; LAB = {n: f"ALONG {n}" for n in COL}
def smooth(x, y, g):
    out = []
    for c in g:
        w = np.exp(-0.5 * ((x - c) / SM) ** 2); u = x - c; S0, S1, S2 = w.sum(), (w * u).sum(), (w * u * u).sum()
        out.append((S2 * (w * y).sum() - S1 * (w * u * y).sum()) / (S0 * S2 - S1 ** 2))
    return np.array(out)
def panels(n, wide=1.28, gap=1.6, sharey=False):
    fig = plt.figure(figsize=(0.45 + gap * n, 1.75)); W, H = fig.get_size_inches(); ax = []
    for i in range(n): ax.append(fig.add_axes([(0.36 + gap * i) / W, 0.28 / H, wide / W, 1.28 / H], sharey=ax[0] if sharey and ax else None))
    return fig, ax
grid = np.arange(2, 1001)
fig, axs = panels(2, 1.28, 1.75)
for a, c, lab in zip(axs, ("swing_um", "Q_minus_mC"), ("Swing (% of initial)", "Cathodic charge (% of initial)")):
    for n, d in D.items():
        x = d.cycle.values[1:].astype(float); y = np.abs(d[c].values[1:]); y = smooth(x, y / y[:25].mean() * 100, grid)
        a.plot(grid, y, color=COL[n], ls=LS[n], lw=0.9, label=LAB[n])
        assert 0 < y.min() and y.max() < 125; print(c, n, "smoothed start/min/max/end", y[0].round(0), y.min().round(0), y.max().round(0), y[-1].round(0))
    a.set_xlim(0, 1000); a.set_ylim(0, 125); a.xaxis.set_major_locator(plt.MultipleLocator(500)); a.xaxis.set_minor_locator(plt.MultipleLocator(250))
    a.yaxis.set_major_locator(plt.MultipleLocator(25)); a.set_xlabel("Cycle"); a.set_ylabel(lab)
# piece legend removed (Yitong 2026-12-03)
save(fig, "endurance_1000cycles_retention_lines")

# (1b) box plots over the run: ten 100-cycle blocks (the first starts at cycle 2).  Box = median and quartiles of the per-cycle values of
#      the three pieces pooled (about 300 cycles, equal weight), whiskers = 5th-95th percentile.  Colored dots = each piece's own median
#      (n = 3, the real replicates).  Cycles are NOT independent samples, so box widths are spread, not a confidence interval.
from scipy import stats
EDG = [(max(2, 100 * i + 1), 100 * i + 100) for i in range(10)]; CT = [50 + 100 * i for i in range(10)]; BOX, EDGE = "#ececec", "0.45"; YM = 160     # neutral boxes, one y range for all panels
fig, axs = panels(3, 1.28, 1.75); rows = []
for a, c, lab in zip(axs, ("swing_um", "Q_minus_mC", "swing_per_mC"), ("Swing (% of initial)", "Cathodic charge (% of initial)", "Strain per charge (% of initial)")):
    pct = {n: np.abs(d[c].values) / np.abs(d[c].values[1:26]).mean() * 100 for n, d in D.items()}
    for (lo, hi), x in zip(EDG, CT):
        per = [pct[n][lo - 1:hi] for n in COL]; pool = np.concatenate(per); q05, q1, md, q3, q95 = np.percentile(pool, [5, 25, 50, 75, 95])
        a.bar(x, q3 - q1, 62, q1, facecolor=BOX, edgecolor=EDGE, lw=0.5, zorder=2); a.plot([x - 31, x + 31], [md, md], color="0.2", lw=1.0, zorder=3)
        for u, v in ((q1, q05), (q3, q95)): a.plot([x, x], [u, v], color=EDGE, lw=0.5, zorder=1); a.plot([x - 15, x + 15], [v, v], color=EDGE, lw=0.5, zorder=1)
        med = np.array([np.median(v) for v in per]); [a.plot(x + dx, m_, MK[n], ms=2.6, mfc=COL[n], mec="white", mew=0.3, zorder=4, clip_on=False, label=LAB[n] if lo == 2 else None) for dx, n, m_ in zip((-19, 0, 19), COL, med)]
        rows.append(dict(metric=c, cycle_lo=lo, cycle_hi=hi, p05=q05, q1=q1, median=md, q3=q3, p95=q95, **{f"median_ALONG{n}": m for n, m in zip(COL, med)}, mean_of_medians=med.mean(), sd_of_medians=med.std(ddof=1)))
    a.axhline(100, color="0.6", lw=0.5, ls=(0, (2, 2)), zorder=0); a.set_xlim(0, 1000); a.set_ylim(0, YM)
    a.xaxis.set_major_locator(plt.MultipleLocator(500)); a.xaxis.set_minor_locator(plt.MultipleLocator(250)); a.yaxis.set_major_locator(plt.MultipleLocator(50)); a.yaxis.set_minor_locator(plt.MultipleLocator(25)); a.set_xlabel("Cycle"); a.set_ylabel(lab)
    f, l = np.array([np.median(pct[n][1:100]) for n in COL]), np.array([np.median(pct[n][900:1000]) for n in COL]); dd = l - f; ci = stats.t.ppf(0.975, 2) * dd.std(ddof=1) / 3 ** 0.5
    sl = [np.polyfit(np.arange(2, 1001) / 100, pct[n][1:], 1)[0] for n in COL]
    print(f"BOX {c}: piece medians first {f.round(1)} last {l.round(1)} change {dd.round(1)} mean {dd.mean():.1f} 95% CI +/-{ci:.1f}, paired t p={stats.ttest_rel(l, f).pvalue:.3f}; slope %/100 cycles {np.round(sl, 2)}")
BT = pd.DataFrame(rows); BT.round(1).to_csv(OUT / "endurance_1000cycles_boxstats.csv", index=False); print(BT.round(1).to_string())
assert BT.p95.max() < YM, BT.p95.max()
# piece legend removed (Yitong 2026-12-03)
save(fig, "endurance_1000cycles_retention")

# (2) five consecutive cycles at the start, middle and end; three pieces overlaid.  Each piece is cut at its own tracked edges and each
#     cycle is drawn at its programmed time from the start of the experiment, (cycle - 1) x 40 s (real periods differ by up to 1.3 %, so
#     the pieces would not overlap on their measured clocks); straight line through the window ends (creep) removed.
#     Shading: white = +0.7 V hold, grey = -0.7 V hold (20 s each, programmed timing).
fig, axs = panels(3, 1.46, 1.6, True)
for a, k1 in zip(axs, (2, 499, 996)):
    k2 = k1 + 4
    for n in COL:
        z = Z[n]; t, e = z["t"], z["edges"]; m = (t >= e[k1 - 1] - 10) & (t <= e[k2] + 10)
        y = savgol_filter(medfilt(z["y"][m], 5), 11, 2); tt = np.interp(t[m], e[k1 - 1:k2 + 1], (k1 - 1 + np.arange(6)) * 40.0, left=np.nan, right=np.nan); q = np.isfinite(tt); tt, y = tt[q], y[q]
        y = (y - np.interp(tt, [tt[0], tt[-1]], [y[0], y[-1]])) / (L0[n] * 10); a.plot(tt, y, color=COL[n], ls=LS[n], lw=0.8, label=LAB[n]); print(k1, n, "range %", y.min().round(3), y.max().round(3)); assert -0.02 < y.min() and y.max() < 0.11
    for k in range(k1, k2 + 1): a.axvspan((k - 1) * 40 + 20, k * 40, color="#ececec", lw=0, zorder=0)   # white = +0.7 V (first 20 s of each cycle), grey = -0.7 V, as in the square-wave figures
    t0 = (k1 - 1) * 40; VHI, VLO = 0.103, 0.089                       # applied potential drawn in the headroom: programmed +0.7 V first 20 s / -0.7 V last 20 s of each 40 s cycle
    xs, ys = [], []
    for j in range(10):                                              # ten 20 s plateaus; no closing vertical at the right edge (Yitong 2026-12-16)
        lv = VHI if j % 2 == 0 else VLO; xs += [t0 + 20 * j, t0 + 20 * (j + 1)]; ys += [lv, lv]
    a.plot(xs, ys, color="#c0392b", lw=0.8, zorder=4, solid_joinstyle="miter")
    if a is axs[0]:
        a.text(t0 + 1.5, VHI + 0.002, "+0.7 V", color="#c0392b", fontsize=5.5, ha="left", va="bottom")
        a.text(t0 + 21.5, VLO - 0.002, "−0.7 V", color="#c0392b", fontsize=5.5, ha="left", va="top")
    a.set_title(f"Cycles {k1}–{k2}", pad=3)
    a.set_xlim(t0, t0 + 200); a.set_xticks(t0 + np.array([0, 80, 160])); a.set_xticks(t0 + np.array([40, 120, 200]), minor=True); a.set_xlabel("Time (s)")
    if a is not axs[0]: plt.setp(a.get_yticklabels(), visible=False)
axs[0].set_ylim(-0.02, 0.115); axs[0].yaxis.set_major_locator(plt.MultipleLocator(0.04)); axs[0].yaxis.set_minor_locator(plt.MultipleLocator(0.02)); axs[0].set_ylabel("Strain (%)")
# piece legend removed (Yitong 2026-12-03)
save(fig, "endurance_1000cycles_waveform")
for n in COL: e = Z[n]["edges"]; print("measured start of cycles 2/499/996, s after cycle 1:", n, [round(float(e[k - 1] - e[0])) for k in (2, 499, 996)])

# (3) whole-run lever traces (um, own start = 0, powered part only)
fig, a = plt.subplots(figsize=(3.2, 1.8))
for i, n in enumerate(COL, 1):
    z = Z[n]; m = (z["t"] >= z["edges"][0]) & (z["t"] <= z["edges"][-1]); th = (z["t"][m] - z["edges"][0]) / 3600; ys = z["y"][m] / (L0[n] * 10)
    b = np.floor(th * 60).astype(int); tb = pd.Series(th).groupby(b).mean().values; yb = pd.Series(ys).groupby(b).median().values   # 1-min medians so the line style reads
    a.plot(tb, yb, color=COL[n], ls=LS[n], lw=0.8, label=LAB[n])
a.set_xlim(0, 11.5); a.set_xlabel("Time (h)"); a.set_ylabel("Strain (%)"); a.set_ylim(-2, 2); a.yaxis.set_major_locator(plt.MultipleLocator(1)); a.axhline(0, color="0.6", lw=0.5, ls=(0, (2, 2)), zorder=0)   # 0 centred, +/-2 % (Yitong 2026-12-16)
fig.tight_layout(); save(fig, "endurance_1000cycles_whole_run")

rows = []
for c, B in BINNED.items():
    f = B.loc[988.0]; pre = B[B.index < CLIP].iloc[-1]
    rows.append(dict(metric=c, **{f"ALONG{n}_final_pct": f[n] for n in COL}, mean_n3=f.mean(), sd_n3=f.std(ddof=1), mean_excl3=f[[4, 5]].mean(),
                     **{f"ALONG{n}_cycle~{pre.name:.0f}_pct": pre[n] for n in COL}, pre_mean=pre.mean(), pre_sd=pre.std(ddof=1)))
T = pd.DataFrame(rows).round(1); T.to_csv(OUT / "endurance_1000cycles_summary.csv", index=False); print(T.T.to_string())
for n, d in D.items(): print(n, "strain % early/late", (d.strain_pct[1:26].mean()).round(4), d.strain_pct[-25:].mean().round(4), "C/cm3 early", d.Q_minus_C_per_cm3[1:26].mean().round(2), "% per C/cm3 early/late", d.strain_per_QV[1:26].mean().round(5), d.strain_per_QV[-25:].mean().round(5), "swing um early/late", d.swing_um[1:26].mean().round(2), d.swing_um[-25:].mean().round(2), "|Q| total C", round(-d.Q_minus_mC.sum() / 1e3, 1))
