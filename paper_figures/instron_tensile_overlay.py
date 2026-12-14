"""Instron pull-to-failure overlays of the November marathon pieces: ALONG and AGAINST, before and after actuation.

Data: 11.03.26_BIG_DATA_MARATHON/results/instron/instron_curves.pkl + instron_table.csv, written by
11.03.26_BIG_DATA_MARATHON/code/instron_analysis.py (rerun that first when new Instron files arrive).
Stress = load / (W T), load zeroed at the start of the pull; strain = crosshead extension / taut length, counted from
where the stress passes 2 % of its maximum; each curve stops once the stress stays below 20 % of its maximum.
Pull at 1.5 mm/min after 20 cycles to 300 mN.  DASHED = broke on the first loading ramp, so it never saw the cycles
(drawn as 0.5 % strain bin means; UTS and E come from the unbinned data).
One colour per run number, the same before and after.  "Before" and "after" are different strips of the same run.
ALONG 4 "before" is assumed (state missing from its file name).  Not drawn: 10.14.26 electropol sample 1 (not a
marathon piece).  y axes are shared inside a figure, x axes everywhere.

Adding PPy / decell: put them in GROUPS; a panel appears as soon as the curves exist.
Run:  /opt/miniconda3/bin/python paper_figures/instron_tensile_overlay.py
"""
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
SRC = ROOT / "11.03.26_BIG_DATA_MARATHON/results/instron"

GROUPS = {   # panel title: [(run number, sample key), ...]
    "ALONG": [(1, "along"), (2, "along_2"), (3, "along_3"), (4, "along_4")],
    "AGAINST": [(1, "against"), (2, "against_2"), (3, "against_3")],
    # "PPy": [(1, "pure_ppy"), (2, "pure_ppy_2")],
    # "Decell": [(1, "decell")],
}
FIGS = {"before": ("unactuated", "unactuated_b"), "after": ("actuated",)}
COLORS = {1: "black", 2: "#d62728", 3: "#257de0", 4: "#d28e05"}
XMAX = 50

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 5.5,
    "axes.linewidth": 0.6, "lines.linewidth": 0.9,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.3, "ytick.minor.size": 1.3,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600,
})

curves = pickle.load(open(SRC / "instron_curves.pkl", "rb"))
tab = pd.read_csv(SRC / "instron_table.csv").set_index(["sample", "state"])

for fig_name, states in FIGS.items():
    panels = {g: [(n, s, st) for n, s in members for st in states if (s, st) in curves] for g, members in GROUPS.items()}
    panels = {g: m for g, m in panels.items() if m}
    n = len(panels)
    fig = plt.figure(figsize=(0.45 + 1.6 * n, 1.75))
    W, H = fig.get_size_inches()
    axes = []
    for i, (g, members) in enumerate(panels.items()):
        ax = fig.add_axes([(0.36 + 1.6 * i) / W, 0.28 / H, 1.46 / W, 1.28 / H], sharey=axes[0] if axes else None)
        axes.append(ax)
        for num, s, st in members:
            p = curves[(s, st)]["pull"]; r = tab.loc[(s, st)]
            x, y = p.strain.to_numpy() * 100, p.stress_corr_kPa.to_numpy() / 1e3
            if r.n_cycles == 0:                              # low-force ramps: drawn as 0.5 % strain bin means so noise does not fill the dashes
                b = np.floor(x / 0.5); x, y = (pd.Series(v).groupby(b).mean().to_numpy() for v in (x, y))
            ax.plot(x, y, color=COLORS[num], ls=(0, (3, 1.5)) if r.n_cycles == 0 else "-", zorder=5 - num / 10, label=f"{g} {num}")
            print(f"{fig_name:6s} {g:8s} {num} {st:12s} UTS {r.stress_max_corr_kPa/1e3:6.3f} MPa  at {r.strain_at_max_pct:5.1f} %  "
                  f"E {r.E_pull_steepest_MPa:5.1f} MPa  cycles {int(r.n_cycles)}  xmax {x.max():.0f}  file {r.file}")
        ax.set_title(g, pad=3); ax.set_xlim(0, XMAX); ax.set_xlabel("Strain (%)")
        ax.xaxis.set_major_locator(plt.MultipleLocator(20)); ax.xaxis.set_minor_locator(plt.MultipleLocator(10))
        ax.legend(frameon=False, handlelength=1.6, borderaxespad=0.3, labelspacing=0.25, loc="upper right")
        if i: plt.setp(ax.get_yticklabels(), visible=False)
    top = 5.5 if fig_name == "before" else 14
    axes[0].set_ylim(0, top); axes[0].set_ylabel("Stress (MPa)")
    axes[0].yaxis.set_major_locator(plt.MultipleLocator(2 if top < 8 else 4)); axes[0].yaxis.set_minor_locator(plt.MultipleLocator(1 if top < 8 else 2))
    assert max(l.get_ydata().max() for a in axes for l in a.lines) < top
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"instron_tensile_{fig_name}_actuation.{ext}")
    plt.close(fig)
