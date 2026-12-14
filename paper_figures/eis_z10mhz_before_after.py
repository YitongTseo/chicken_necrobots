"""|Z| at 10 mHz (lowest frequency of the sweep), before vs after actuation, paired per piece, by group, + the two bare-Pt controls.

Pieces: n = 3 per type, as eis_by_type.py (ALONG 2-4, AGAINST 2-4, PPy film 2/4/5, decell 2-4).  After = the 1st after-sweep (as eis_by_type).
Pt controls: 11.25 (same day/solution as PPy 4) and 12.04 (same day/solution as AGAINST 4), results/eis/platinum_spectra_all.csv.
Style: one line per piece (filled = before, open = after), short bar = median; no boxes (n = 3 is too few for quartiles).
Log y axis: the decell values are ~20x the PPy-containing pieces.
Data: 11.03.26_BIG_DATA_MARATHON/results/eis/eis_spectra.csv (code/eis_before_after.py) and platinum_spectra_all.csv (code/eis_platinum.py).
Outputs: eis_z10mhz_before_after.{pdf,svg,png} + _data.csv
Run: /opt/miniconda3/bin/python paper_figures/eis_z10mhz_before_after.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
EIS = OUT.parent / "11.03.26_BIG_DATA_MARATHON/results/eis"
GROUPS = {"ALONG": ["along_2", "along_3", "along_4"], "AGAINST": ["against_2", "against_3", "against_4"],
          "PPy": ["pure_ppy_2", "pure_ppy_4", "pure_ppy_5"], "Decell": ["decell_2", "decell_3", "decell_4"]}
GC = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "PPy": "#3b3b3b", "Decell": "#16a07a", "Pt": "#8a6bb0"}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "ytick.right": True,
    "xtick.major.size": 0, "ytick.major.size": 2.5, "ytick.minor.size": 1.3, "ytick.major.width": 0.6, "ytick.minor.width": 0.5,
    "ytick.major.pad": 2, "axes.labelpad": 2, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600,
})

sp = pd.read_csv(EIS / "eis_spectra.csv"); pt = pd.read_csv(EIS / "platinum_spectra_all.csv")
def z10(t):
    t = t.sort_values("f_Hz"); assert len(t) == 67 and abs(t.f_Hz.iloc[0] - 0.01) < 1e-6; return t.Z_ohm.iloc[0]
rows = [dict(group=g, piece=s, before=z10(sp[(sp["sample"] == s) & (sp.stage == "before")]), after=z10(sp[(sp["sample"] == s) & (sp.stage == "after")]))
        for g, ss in GROUPS.items() for s in ss]
rows += [dict(group="Pt", piece=p, before=z10(g[g.stage == "before"]), after=z10(g[g.stage == "after"])) for p, g in pt.groupby("pt")]
T = pd.DataFrame(rows); T["ratio"] = T.after / T.before
T.to_csv(OUT / "eis_z10mhz_before_after_data.csv", index=False, float_format="%.4g")
print(T.round(2).to_string(index=False))

fig = plt.figure(figsize=(3.5, 1.9)); W, H = fig.get_size_inches()
a = fig.add_axes([0.5 / W, 0.32 / H, 2.9 / W, 1.45 / H])
GAP, DX = 1.0, 0.36
for j, g in enumerate(list(GROUPS) + ["Pt"]):
    x0 = j * GAP; c = GC[g]; d = T[T.group == g]
    for _, r in d.iterrows():
        a.plot([x0 - DX / 2, x0 + DX / 2], [r.before, r.after], "-", color=c, lw=0.6, zorder=2)
        a.plot([x0 - DX / 2], [r.before], "o", ms=2.6, color=c, mec=c, mew=0.5, zorder=3)
        a.plot([x0 + DX / 2], [r.after], "o", ms=2.6, mfc="white", mec=c, mew=0.6, zorder=3)
    if g != "Pt":                                                     # median bar (n = 3); Pt n = 2 gets none
        for xx, v in ((x0 - DX / 2, d.before), (x0 + DX / 2, d.after)):
            a.plot([xx - 0.11, xx + 0.11], [np.median(v)] * 2, color=c, lw=1.1, zorder=4, solid_capstyle="butt")
    if j == 4: a.axvline(x0 - GAP / 2, color="0.75", lw=0.5, ls=(0, (2, 2)))
a.set_yscale("log"); a.set_ylim(200, 3e4)
a.set_xticks(np.arange(5) * GAP); a.set_xticklabels([f"{g}\n(n = {len(GROUPS[g])})" for g in GROUPS] + ["Pt control\n(n = 2)"])
a.set_xlim(-0.5, 4.5); a.set_ylabel("|Z| at 10 mHz (Ω)")
a.legend([plt.Line2D([], [], ls="", marker="o", ms=2.6, color="0.3"), plt.Line2D([], [], ls="", marker="o", ms=2.6, mfc="white", mec="0.3")],
         ["Before", "After"], loc="upper left", frameon=False, handletextpad=0.2, borderaxespad=0.3, labelspacing=0.2)
for e in ("pdf", "svg", "png"): fig.savefig(OUT / f"eis_z10mhz_before_after.{e}")
