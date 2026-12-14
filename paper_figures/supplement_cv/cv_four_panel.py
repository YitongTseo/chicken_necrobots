"""Supplementary CV figures in the style of Harjo et al. 2020 Fig 3: strain, stress, current density j and charge density Q vs E,
scan rates 5-200 mV/s (viridis; the 2.5 mV/s scan is left out for readability, see loop_closure for it), arrowheads on each loop give the scan direction (all scans start at +1 V, go to -1 V, return).

Data: 11.03.26_BIG_DATA_MARATHON/results/<piece>/{LENGTH,FORCE}_res.pkl (marathon_pipeline).  Per rate the LAST non-conditioning scan.
  strain  = LENGTH run, lever trace with a straight line through the scan start and end removed (creep), zeroed at the start
  stress  = FORCE run, same treatment
  j, Q    = current of the LENGTH run / piece volume, the potentiostat start-up samples (fixed 62.5 / 625 uA range-switch values, plus one transition sample after a 625) dropped; Q = running integral of i dt from the
            scan start with the scan's net charge removed as a straight line in time (same as the strain/stress creep line); net charges in
            net_charge_per_scan.csv (large and anodic at slow rates: parasitic oxidation)
            AGAINST 2's LENGTH run has no export (borrowed schedule), so its j and Q come from its FORCE run.  PPy 2 has no FORCE run.
Outputs (paper_figures/supplement_cv/):
  piece_<id>.png/pdf/svg      2x2 panel per piece
  grid_{strain,stress,j,Q}.*  one y range per grid (all rows), rows = ALONG, AGAINST, PPy, decell; columns sorted by that quantity's max-min at 5 mV/s (smallest left)
  representative_ALONG.*      2x2 for the median ALONG piece (median strain max-min at 5 mV/s)
  representative_ALONG_best.* 2x2 for the ALONG piece with the largest strain max-min at 5 mV/s (label it as the best piece)
Run: /opt/miniconda3/bin/python paper_figures/supplement_cv/cv_four_panel.py [--with-2p5]
  --with-2p5: same figures with the 2.5 mV/s scan added, in supplement_cv/with_2p5mVs/ (sorting, median and best piece still from 5 mV/s so both sets match)"""
from pathlib import Path
import pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm
OUT = Path(__file__).resolve().parent; SRC = OUT.parents[1] / "11.03.26_BIG_DATA_MARATHON/results"
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[1])); from piece_set import GROUPS, uses   # shared piece set (2026-12-09): AGAINST 2-4, PPy strain 2/4/5, stress 4/5/6
NAME = {s: f"{g} {s.split('_')[-1]}" for g, ss in GROUPS.items() for s in ss}
WITH_2P5 = "--with-2p5" in __import__("sys").argv          # copy that keeps the 2.5 mV/s scan, written to with_2p5mVs/
RATES = ([2.5] if WITH_2P5 else []) + [5, 10, 20, 50, 100, 200]; REF = 5; CMAP = plt.get_cmap("viridis"); RNORM = LogNorm(RATES[0], 200)
if WITH_2P5: OUT = OUT / "with_2p5mVs"; OUT.mkdir(exist_ok=True)   # 2.5 mV/s left out of these figures (Yitong 2026-12-02); it stays in loop_closure
col = lambda r: CMAP(0.92 * RNORM(r))                          # stop before the palest yellow
J_FROM_FORCE = {"against_2"}; UNIT = dict(strain="%", stress="kPa", j="A cm$^{-3}$", Q="C cm$^{-3}$")
Q_ = dict(strain=("Strain (%)", "LENGTH"), stress=("Stress (kPa)", "FORCE"), j=("j (A cm$^{-3}$)", None), Q=("Q (C cm$^{-3}$)", None))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 5.5, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.3, "ytick.minor.size": 1.3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})

def load(s, mode):
    p = SRC / s / f"{mode}_res.pkl"
    if not p.exists() or not uses(s, mode): return None
    r = pickle.load(open(p, "rb")); cv = r["cv"]; cv = cv[~cv.label.str.contains("cond")]; last = cv.groupby("rate_mV_s").block.max()
    if not set(RATES) <= set(last.index): return None                     # PPy 2 FORCE: aborted after one CV
    return dict(c={rt: r["cv_curves"][int(last[rt])] for rt in RATES}, norm=float(r["meta"]["norm"]), vol=float(r["meta"]["vol_cm3"]))
def startup(i):
    """slow scans open with fixed range-switch samples (62.5 uA, then 625 uA if the current is larger) and one transition sample after a 625"""
    k = 0
    while k < 4 and np.isclose(i[k], 62.5, atol=0.5) or np.isclose(i[k], 625, atol=0.5): k += 1
    return k + (1 if k and np.isclose(i[k - 1], 625, atol=0.5) else 0)
D, NET = {}, []
for s in NAME:
    L, F = load(s, "LENGTH"), load(s, "FORCE"); E = F if s in J_FROM_FORCE else L; d = {}
    for rt in RATES:
        d[rt] = {}
        for q, run in (("strain", L), ("stress", F)):
            if run: c = run["c"][rt]; d[rt][q] = (c["Es"], c["y"] * run["norm"])
        if E is None: continue                                                              # PPy 6: stress only
        c = E["c"][rt]; k0 = startup(c["i"])
        i = c["i"][k0:] * 1e-6 / E["vol"]; Ee = c["E"][k0:]                                     # A/cm3
        tt = np.r_[0, np.cumsum(np.abs(np.diff(Ee)))] / (rt / 1000)                       # s, from the sweep at the nominal rate
        Qr = np.r_[0, np.cumsum(0.5 * (i[1:] + i[:-1]) * np.diff(tt))]
        NET.append(dict(piece=NAME[s], rate_mV_s=rt, samples_dropped=k0, net_Q_C_per_cm3=Qr[-1], loop_Q_after_line_C_per_cm3=np.ptp(Qr - Qr[-1] * tt / tt[-1])))
        d[rt]["j"] = (Ee, i); d[rt]["Q"] = (Ee, Qr - Qr[-1] * tt / tt[-1])                 # net charge of the scan removed as a straight line in time, as for strain
    D[s] = d
DELTA = {q: {s: np.ptp(D[s][REF][q][1]) if q in D[s][REF] else np.nan for s in NAME} for q in Q_}

BAD = []
def arrows(a, x, y, color, k=0, n=1):
    """one arrowhead per leg, ON the loop and pointing along the scan.  Positions are staggered by scan rate (k of n) so the heads of different
    rates do not pile up: the cathodic-leg head sits at E = +0.55 -> -0.25 and the anodic-leg head at E = -0.55 -> +0.25 as the rate rises.
    Direction = chord over ~10 display points, so lever noise does not twist the head."""
    x, y = np.asarray(x), np.asarray(y); j = int(np.argmin(x)); f = k / max(n - 1, 1)
    xd, yd = a.transData.transform(np.c_[x, y]).T; s_ = np.r_[0, np.cumsum(np.hypot(np.diff(xd), np.diff(yd)))]
    for lo, hi, Et in ((0, j, 0.55 - 0.8 * f), (j, len(x) - 1, -0.55 + 0.8 * f)):
        seg = np.arange(lo, hi + 1); m = int(seg[np.argmin(np.abs(x[seg] - Et))])
        i0 = max(int(np.searchsorted(s_, s_[m] - 9)), lo); i1 = min(int(np.searchsorted(s_, s_[m] + 9)), hi)     # chord stays on its own leg
        if i1 <= i0: continue
        BAD.append((x[i1] - x[i0]) * (1 if lo else -1) <= 0)                       # head must point along the sweep (left on the way down, right on the way back)
        a.annotate("", xy=(x[i1], y[i1]), xytext=(x[i0], y[i0]), zorder=4,
                   arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.24", color=color, lw=0, shrinkA=0, shrinkB=0, mutation_scale=7))

def draw(a, s, q, label=True):
    if q not in D[s][REF]:
        a.text(0.5, 0.5, "no FORCE run" if q == "stress" else "stress only", transform=a.transAxes, ha="center", va="center", color="0.5", fontsize=6); a.set_xticks([]); a.set_yticks([]); return
    for rt in RATES[::-1]:
        x, y = D[s][rt][q]; a.plot(x, y, color=col(rt), lw=0.7)
    a.figure.canvas.draw()
    for k, rt in enumerate(RATES): x, y = D[s][rt][q]; arrows(a, x, y, col(rt), k, len(RATES))
    a.set_xlim(-1.05, 1.05); a.set_xticks([-1, 0, 1]); a.set_xticks([-0.5, 0.5], minor=True)
    if label: a.set_xlabel("E (V)"); a.set_ylabel(Q_[q][0])

def cbar(fig, rect):
    ca = fig.add_axes(rect); sm = plt.cm.ScalarMappable(cmap=matplotlib.colors.ListedColormap([col(r) for r in RATES])); sm.set_array([])
    cb = fig.colorbar(sm, cax=ca, ticks=(np.arange(len(RATES)) + 0.5) / len(RATES)); cb.ax.set_yticklabels([f"{r:g}" for r in RATES]); cb.set_label("Scan rate (mV s$^{-1}$)", labelpad=2); cb.outline.set_linewidth(0.5); cb.ax.tick_params(size=0)

def four(s, name, title):
    fig = plt.figure(figsize=(3.9, 3.35)); W, H = fig.get_size_inches(); ax = []
    for i, q in enumerate(Q_):
        r, c = divmod(i, 2); ax.append(fig.add_axes([(0.42 + 1.62 * c) / W, (0.3 + 1.55 * (1 - r)) / H, 1.25 / W, 1.15 / H]))
        draw(ax[-1], s, q)
    fig.suptitle(title, y=0.995, fontsize=7.5); cbar(fig, [3.47 / W, 0.6 / H, 0.06 / W, 2.3 / H])
    for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"{name}.{e}")
    plt.close(fig)

for s in NAME: four(s, f"piece_{s}", NAME[s] + (" (j, Q from its FORCE run)" if s in J_FROM_FORCE else ""))
for q in Q_:
    fig = plt.figure(figsize=(6.0, 6.6)); W, H = fig.get_size_inches()
    ys = np.concatenate([D[s][rt][q][1] for s in NAME if q in D[s][REF] for rt in RATES]); pad = 0.04 * np.ptp(ys); YL = (ys.min() - pad, ys.max() + pad)   # ONE y range for the whole grid
    print(q, "shared y range", np.round(YL, 3))
    for r, (g, ss) in enumerate(GROUPS.items()):
        order = sorted([s for s in ss if q in D[s][REF]], key=lambda s: DELTA[q][s]); axs = []      # only pieces with this quantity (max 3 per row)
        for c, s in enumerate(order):
            a = fig.add_axes([(0.55 + 1.6 * c) / W, (0.42 + 1.55 * (3 - r)) / H, 1.3 / W, 1.18 / H]); axs.append(a)
            draw(a, s, q, label=False); a.set_title(NAME[s] + ("" if np.isnan(DELTA[q][s]) else f"  (Δ {DELTA[q][s]:.3g} {UNIT[q]})"), pad=2)
            if r == 3: a.set_xlabel("E (V)")
            if c == 0: a.set_ylabel(f"{g}\n{Q_[q][0]}")
            else: plt.setp(a.get_yticklabels(), visible=False)
            if q in D[s][REF]: a.set_ylim(*YL)
        print(q, g, [(NAME[s], round(DELTA[q][s], 4)) for s in order])
    cbar(fig, [(0.55 + 1.6 * 2 + 1.42) / W, (0.42 + 1.55 * 2 + 0.05) / H, 0.08 / W, 1.08 / H])   # right of the grid (every row has 3 pieces since AGAINST 4, 2026-12-09)
    for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"grid_{q}.{e}")
    plt.close(fig)
al = sorted(GROUPS["ALONG"], key=lambda s: DELTA["strain"][s]); med = al[1]; print("median ALONG by strain max-min at 5 mV/s:", [(NAME[s], round(DELTA['strain'][s], 3)) for s in al], "->", NAME[med])
four(med, "representative_ALONG", f"{NAME[med]}: median ALONG piece")
best = al[-1]; four(best, "representative_ALONG_best", f"{NAME[best]}: largest ALONG strain at 5 mV/s (best piece)")
print("arrowheads pointing against the sweep:", sum(BAD), "of", len(BAD))
pd.DataFrame(NET).round(3).to_csv(OUT / "net_charge_per_scan.csv", index=False)
pd.DataFrame(DELTA).rename(index=NAME).round(4).to_csv(OUT / "delta_at_5mVs.csv")
