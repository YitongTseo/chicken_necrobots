"""Settled cyclic modulus and energy lost per cycle, before vs after actuation (bar version: mean +- SD, dots = strips; fonts/colours of eis_rs_before_after).
Instron: 20 cycles to 300 mN at 1.5 mm/min; values = last cycle; each cycle zeroed where its load crosses 0 (slack cut), strain over the taut length;
modulus = secant 100-300 mN on loading; energy lost = 1 - unloading / loading work above 0 N.  Source: marathon results/instron/fig_cyclic_modulus_loss_data.csv
(code/instron_cyclic_all.py + fig_cyclic_modulus_loss.py).  Comparison set as in the other paper figures: ALONG 2-4, PPy 2 (+ its 2nd unactuated strip 2b) & 4,
decell 2-4 (after) / the three GOOD unactuated decell ALONG strips (before; 222548 left out: not settled at cycle 20).  Before and after are different strips.  Not shown: AGAINST (Yitong 2026-12-03); ALONG 3 after (broke on the first loading ramp); PPy 3 (excluded from Instron).
Outputs cyclic_modulus_loss.{png,pdf,svg}, cyclic_modulus_loss_data.csv.  Run: /opt/miniconda3/bin/python paper_figures/cyclic_modulus_loss.py"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; RES = OUT.parent / "11.03.26_BIG_DATA_MARATHON/results/instron"
GC = {"ALONG": "#2a6fbb", "PPy": "#3b3b3b", "Decell": "#16a07a"}
SEL = {"ALONG": ("PPy ALONG", ["#2", "#3", "#4"]), "PPy": ("PPy film", ["#2", "#2b", "#4"]), "Decell": ("decell ALONG", ["214630", "220353", "#2 11.23", "#3 11.27", "#4 11.30"])}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 5.5, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
D = pd.read_csv(RES / "fig_cyclic_modulus_loss_data.csv"); D = D.sort_values("cycle").groupby(["category", "row", "piece"]).tail(1)
T = pd.concat([D[(D.category == c) & D.piece.isin(p)].assign(group=g) for g, (c, p) in SEL.items()]); T["loss_pct"] = T.loss * 100
T["run"] = T.piece.str.extract(r"^(#\d)")[0].where(T.group != "Decell")          # strips of the same run share a number (decell before/after are different pieces)
T[["group", "piece", "row", "cycle", "E_MPa", "loss_pct"]].round(3).to_csv(OUT / "cyclic_modulus_loss_data.csv", index=False)
fig, ax = plt.subplots(2, 3, figsize=(3.9, 3.3))
for i, (k, yl) in enumerate((("E_MPa", "Cyclic modulus (MPa)"), ("loss_pct", "Energy lost per cycle (%)"))):
    for a, g in zip(ax[i], GC):
        for x, st in enumerate(("before", "after")):      # bars = mean +- SD (Yitong 2026-12-03: bars, not boxes; no lines joining strips)
            v = T[(T.group == g) & (T.row == st)][k].values
            a.bar(x, v.mean(), 0.6, color=GC[g], alpha=0.25 if st == "before" else 0.55, edgecolor="none", zorder=1); a.bar(x, v.mean(), 0.6, facecolor="none", edgecolor=GC[g], lw=0.6, zorder=2)
            a.errorbar(x, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else None, color="black", lw=0.6, capsize=1.8, capthick=0.6, zorder=3)
            a.plot(x + (np.arange(len(v)) - (len(v) - 1) / 2) * 0.12, v, "o", ms=2.4, mfc="white", mec=GC[g], mew=0.6, zorder=4)
        a.set_xticks([0, 1]); a.set_xticklabels(["Before", "After"] if i else []); a.set_xlim(-0.6, 1.6); a.tick_params(axis="x", top=False); a.set_ylim(0, None); a.set_xlim(-0.6, 1.6)
        if i == 0: a.set_title(g, pad=3)
    ax[i, 0].set_ylabel(yl)
for a in ax[1]: a.set_ylim(0, 60)
fig.tight_layout(w_pad=0.8, h_pad=0.6)
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"cyclic_modulus_loss.{e}")
pd.set_option("display.width", 200); print(T[["group", "row", "piece", "E_MPa", "loss_pct"]].round(1).sort_values(["group", "row"]).to_string(index=False))
print(T.groupby(["group", "row"])[["E_MPa", "loss_pct"]].agg(["median", "mean", "count"]).round(1))
