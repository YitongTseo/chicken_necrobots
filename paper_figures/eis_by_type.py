"""EIS of every marathon piece (11.03-12.08), overlaid by type (ALONG / AGAINST / PPy / Decell): before, and before + after actuation.

Data: 11.03.26_BIG_DATA_MARATHON/results/eis/eis_spectra.csv (written by code/eis_before_after.py), 50 kHz -> 10 mHz, every point drawn, no drift cutoff.
Rows: Nyquist (each type on its own range; equal scale in "before" except decell, -Z" stretched in "before_after"), |Z|, -phase.
Shared group colours, no per-piece labels (style rule 2026-12-03).  Filled/solid = before, open/dashed = after.  Raw ohm, no area normalisation, no fits.
Pieces (2026-12-10): n = 3 per type, ALONG 2-4, AGAINST 2-4, PPy film 2, 4, 5, Decell 2-4 (see GROUPS).
Not drawn: AGAINST 1 "no bottom clamp" (excluded 2026-11-09), AGAINST 4's first try (12.04 09:47, |Z| 6 kohm), the PPy 6 RC-test sweeps,
and the 2nd after-sweeps (every piece from ALONG 4 on has two; set SECOND_SWEEP = True to use them instead of the 1st).
PPy 6 "after" comes after FORCE + the series-resistor test + LENGTH (a longer history than the others).
Run:  /opt/miniconda3/bin/python paper_figures/eis_by_type.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent
SRC = OUT.parent / "11.03.26_BIG_DATA_MARATHON/results/eis/eis_spectra.csv"
# n = 3 per type (Yitong 2026-12-10) = the comparison set of piece_set.py; PPy = its strain set (2, 4, 5), which also keeps out PPy 6
# (its "after" follows the whole RC-test day). Round-1 pieces, PPy 3 and decell 1 are out, as in every comparison figure.
GROUPS = {"ALONG": ["along_2", "along_3", "along_4"],
          "AGAINST": ["against_2", "against_3", "against_4"],
          "PPy": ["pure_ppy_2", "pure_ppy_4", "pure_ppy_5"],
          "Decell": ["decell_2", "decell_3", "decell_4"]}
GC = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "PPy": "#3b3b3b", "Decell": "#16a07a"}
SECOND_SWEEP = False
YMAX = {"before": {"ALONG": 0.3, "AGAINST": 0.3, "PPy": 0.4, "Decell": 4}, "before_after": {"ALONG": 0.4, "AGAINST": 0.4, "PPy": 0.4, "Decell": 4}}
XMAX = {"before": {"ALONG": 0.6, "AGAINST": 0.6, "PPy": 0.8, "Decell": 18}, "before_after": {"ALONG": 2, "AGAINST": 2, "PPy": 3.5, "Decell": 18}}
STEPS = {0.6: 0.2, 0.8: 0.2, 2: 0.5, 3.5: 1, 18: 6, 0.3: 0.1, 0.4: 0.2, 4: 2}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 5.5,
    "axes.linewidth": 0.6, "lines.linewidth": 0.7,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.3, "ytick.minor.size": 1.3,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600,
})
d = pd.read_csv(SRC)


def get(sample, stage):
    if stage == "after" and SECOND_SWEEP and ((d["sample"] == sample) & (d.stage == "after (2nd sweep)")).any():
        stage = "after (2nd sweep)"
    return d[(d["sample"] == sample) & (d.stage == stage)]


for fig_name, stages in {"before": ("before",), "before_after": ("before", "after")}.items():
    fig = plt.figure(figsize=(7.0, 3.75)); W, H = fig.get_size_inches()
    for c, (g, members) in enumerate(GROUPS.items()):
        x0 = 0.42 + 1.68 * c
        an = fig.add_axes([x0 / W, 2.69 / H, 1.36 / W, 0.68 / H])
        az = fig.add_axes([x0 / W, 1.30 / H, 1.36 / W, 0.95 / H])
        ap = fig.add_axes([x0 / W, 0.28 / H, 1.36 / W, 0.95 / H])
        col = GC[g]
        for s in members:
            for st in stages:
                t = get(s, st); assert len(t) == 67, (s, st, len(t))
                kw = dict(color=col, ls="-" if st == "before" else (0, (3, 1.5)))
                mk = dict(marker="o", ms=1.4 if len(stages) == 1 else 1.1, mew=0.3, mfc=col if st == "before" else "white", mec=col)
                an.plot(t.Zre_ohm / 1e3, t.Zim_ohm / 1e3, lw=0.4, **kw, **mk)
                az.loglog(t.f_Hz, t.Z_ohm, **kw); ap.semilogx(t.f_Hz, t.negphase_deg, **kw)
                assert t.Zre_ohm.max() / 1e3 < XMAX[fig_name][g] and t.Zim_ohm.max() / 1e3 < YMAX[fig_name][g], (s, st)
                lim = t.iloc[-1]; print(f"{fig_name:12s} {s:11s} {st:6s} Z' 50 kHz {t.Zre_ohm.iloc[0]:7.0f}  |Z| 10 mHz {lim.Z_ohm:7.0f} ohm  min -Z'' {t.Zim_ohm.min():.0f}")
        xm = XMAX[fig_name][g]; step = STEPS[xm]
        an.set_xlim(0, xm); ym = YMAX[fig_name][g]; an.set_ylim(0, ym)
        ystep = STEPS[ym]
        for axis, sp in ((an.xaxis, step), (an.yaxis, ystep)):
            axis.set_major_locator(plt.MultipleLocator(sp)); axis.set_minor_locator(plt.MultipleLocator(sp / 2))
        an.set_title(f"{g} (n = {len(members)})", pad=3); an.set_xlabel("Z′ (kΩ)")
        az.set_ylim(*((2e3, 3e4) if g == "Decell" else (30, 5e3)))
        ap.set_ylim(0, 45); ap.yaxis.set_major_locator(plt.MultipleLocator(15)); ap.yaxis.set_minor_locator(plt.MultipleLocator(7.5))
        for a in (az, ap):
            a.set_xlim(5e-3, 1e5); a.set_xticks([1e-2, 1, 1e2, 1e4]); a.xaxis.set_minor_locator(plt.NullLocator())
        plt.setp(az.get_xticklabels(), visible=False); ap.set_xlabel("Frequency (Hz)")
        if len(stages) > 1 and c == 0:
            ap.legend(handles=[Line2D([], [], color="0.3", ls="-", label="Before"), Line2D([], [], color="0.3", ls=(0, (3, 1.5)), label="After")],
                      frameon=False, handlelength=1.8, borderaxespad=0.3, labelspacing=0.2, loc="upper right")
        if c == 0:
            an.set_ylabel("−Z″ (kΩ)"); az.set_ylabel("|Z| (Ω)"); ap.set_ylabel("−Phase (°)")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"eis_by_type_{fig_name}.{ext}")
    plt.close(fig)
