"""Settled cyclic modulus and energy loss (last cycle), from fig_cyclic_modulus_loss_data.csv (cleaned set) - Yitong 2026-12-02: the per-cycle curves are flat, show bars.
fig_cyclic_bars: bars = mean +- SD, dots = pieces; film has its own modulus axis; pieces that broke are counted under the bar, not averaged.
fig_cyclic_map: modulus vs energy loss, one point per piece, arrows join before -> after strips of the same run.   Outputs results/instron/fig_cyclic_{bars,map}.png/.pdf"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = Path(__file__).resolve().parents[1] / "results" / "instron"; D = pd.read_csv(O / "fig_cyclic_modulus_loss_data.csv"); D["loss"] *= 100
F = D[D.piece != "200323"].sort_values("cycle").groupby(["category", "row", "piece"]).tail(1)
T = pd.read_csv(O / "cyclic_table.csv"); BR = T[T.status.str.contains("broke|tore")].groupby(["category", "row"]).size()
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a897f", "pdf.fonttype": 42, "xtick.color": "#0b0b0b", "ytick.color": "#52514e"})
C = {"before": "#2a78d6", "after": "#eb6834"}; N = {"PPy film": "PPy film", "PPy ALONG": "PPy + tissue\nALONG", "PPy AGAINST": "PPy + tissue\nAGAINST", "decell ALONG": "Decell\nALONG", "decell AGAINST": "Decell\nAGAINST"}; ALL = list(N)
def bars(a, cats, k, yl):
    for j, c in enumerate(cats):
        for dx, row in ((-.2, "before"), (.2, "after")):
            v = F[(F.category == c) & (F.row == row)][k].dropna().values; nv = len(v); v = v[:0] if c in EMPTY else v; b = int(BR.get((c, row), 0)); x = j + dx
            if len(v):
                a.bar(x, v.mean(), .36, color=C[row] if len(v) > 1 else "none", alpha=.45 if len(v) > 1 else 1, edgecolor=C[row], lw=1.2, ls="-" if len(v) > 1 else "--", zorder=2)
                if len(v) > 1: a.errorbar(x, v.mean(), v.std(ddof=1), color="#52514e", capsize=3, lw=1, zorder=3)
                a.plot(x + (np.arange(len(v)) - (len(v) - 1) / 2) * .07, np.sort(v), "o", color=C[row], mec="white", mew=.8, ms=6, zorder=4)
            if nv or b: a.text(x, -.02, f"n={nv}" + (f"\n{b} broke" if b else ""), transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=7.5, color="#52514e")
    a.set_xticks(range(len(cats))); a.set_xticklabels([N[c] for c in cats]); a.tick_params(axis="x", length=0, pad=26); a.set_xlim(-.55, len(cats) - .45); a.set_ylim(0, None); a.grid(axis="y", color="#e6e5df", lw=.6); a.set_axisbelow(True); a.set_title(yl, loc="left", fontsize=11, weight="bold")
fig, ax = plt.subplots(1, 3, figsize=(15, 5.4), gridspec_kw=dict(width_ratios=[1.15, 4, 5]))
BAR = ALL; EMPTY = {"PPy AGAINST"}      # Yitong 2026-12-03: PPy AGAINST shown as an empty placeholder column (counts only, like decell AGAINST); its values stay in fig_cyclic_map and the tables
bars(ax[0], ALL[:1], "E_MPa", "Modulus (MPa)"); bars(ax[1], BAR[1:], "E_MPa", "Modulus (MPa), tissue scale"); bars(ax[2], BAR, "loss", "Energy lost per cycle (%)")
fig.legend([plt.Rectangle((0, 0), 1, 1, fc=C["before"], alpha=.5), plt.Rectangle((0, 0), 1, 1, fc=C["after"], alpha=.5), plt.Line2D([], [], color="#52514e", marker="|", ms=9)], ["before actuation", "after actuation", "mean ± 1 SD (dots = pieces)"], ncol=3, frameon=False, loc="upper center"); fig.tight_layout(rect=(0, 0, 1, .93), w_pad=2)
for e in ("png", "pdf"): fig.savefig(O / f"fig_cyclic_bars.{e}", dpi=200)
G = {"PPy film": ("#1a1a19", "o"), "PPy ALONG": ("#2a78d6", "s"), "PPy AGAINST": ("#eb6834", "^"), "decell ALONG": ("#1baf7a", "D")}
fig, a = plt.subplots(figsize=(8.6, 6.4))
for c, (col, mk) in G.items():
    d = F[F.category == c].dropna(subset=["E_MPa", "loss"])
    for row, g in d.groupby("row"): a.plot(g.E_MPa, g.loss, mk, color=col, mfc="white" if row == "before" else col, ms=9, mew=1.8, zorder=4)
    if not c.startswith("decell"):
        for p, g in d.groupby("piece"):
            g = g.set_index("row")
            if {"before", "after"} <= set(g.index): a.annotate("", (g.E_MPa["after"], g.loss["after"]), (g.E_MPa["before"], g.loss["before"]), arrowprops=dict(arrowstyle="->", color=col, alpha=.55, lw=1.3, shrinkA=6, shrinkB=6), zorder=3)
    a.plot([], [], mk, color=col, ms=9, label=c.replace("PPy A", "PPy + tissue A").replace("decell", "Decell"))
a.plot([], [], "o", mfc="white", mec="#52514e", mew=1.8, ms=9, label="hollow = before"); a.plot([], [], "o", color="#52514e", ms=9, label="filled = after"); a.set_xscale("log"); a.set_xticks([5, 10, 20, 50, 100, 200]); a.set_xticklabels(["5", "10", "20", "50", "100", "200"]); a.minorticks_off(); a.set_ylim(0, 60)
a.set_xlabel("Cyclic modulus (MPa): stiffer →"); a.set_ylabel("Energy lost per cycle (%): ← more elastic"); a.grid(color="#e6e5df", lw=.6); a.set_axisbelow(True); a.legend(frameon=False, fontsize=9, loc="lower left"); fig.tight_layout()
for e in ("png", "pdf"): fig.savefig(O / f"fig_cyclic_map.{e}", dpi=200)
from scipy.stats import mannwhitneyu, spearmanr
v = F.dropna(subset=["E_MPa", "loss"]); print("Spearman E vs loss", spearmanr(v.E_MPa, v.loss), len(v)); v2 = v[v.category != "PPy film"]; print("tissue only", spearmanr(v2.E_MPa, v2.loss), len(v2))
print(BR); print(F.groupby(["category", "row"])[["E_MPa", "loss"]].agg(["mean", "std", "count"]).round(1))
a_, b_ = v[v.category == "PPy ALONG"], v[v.category == "decell ALONG"]; print("after: PPy ALONG vs decell ALONG loss", sorted(a_[a_.row == "after"].loss.round(1)), sorted(b_[b_.row == "after"].loss.round(1)), mannwhitneyu(a_[a_.row == "after"].loss, b_[b_.row == "after"].loss).pvalue)
