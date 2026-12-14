"""Three panels for the paper: Rs and Rct from the before-actuation EIS (Madden + Rct circuit, all-points fit, nested form; the series
form gives the same values) and the CV capacitance at 5 mV/s, by group.  Main pieces only, n = 3 per type (ALONG 2-4, AGAINST 2-4, PPy 2, 4, 5, decell 2-4),
one dot per piece, box = range/quartiles of the pieces, line = median.  Not normalised by size.
Data: 11.03.26_BIG_DATA_MARATHON/results/eis_madden/all_before_params.csv, results/all_pieces/cv_capacitance.csv
Run: /opt/miniconda3/bin/python paper_figures/eis_rs_rct_capacitance.py"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; RES = OUT.parent / "11.03.26_BIG_DATA_MARATHON/results"
GROUPS = {"ALONG": ["along_2", "along_3", "along_4"], "AGAINST": ["against_2", "against_3", "against_4"], "PPy": ["pure_ppy_2", "pure_ppy_4", "pure_ppy_5"], "Decell": ["decell_2", "decell_3", "decell_4"]}   # n = 3 per type (2026-12-10)
GCOL = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "PPy": "#3b3b3b", "Decell": "#16a07a"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6,
    "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "ytick.right": True, "xtick.major.size": 0, "ytick.major.size": 2.5, "ytick.major.width": 0.6,
    "ytick.major.pad": 2, "axes.labelpad": 2, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
E_ = pd.read_csv(RES / "eis_madden/all_before_params.csv"); E_ = E_[E_.fit_on == "all"].set_index("piece")
C = pd.read_csv(RES / "all_pieces/cv_capacitance.csv"); C = C[C.rate_mV_s == 5].groupby("sample").C_Q_mF.mean()
def c5(s):      # same rule as compare_rounds.py -> cv_capacitance.py (last non-conditioning 5 mV/s block, C = Q_cath / 2 V, mean of FORCE & LENGTH),
    v = []      # read from the piece's own tables: all_pieces/ has no round-4 pieces (2026-12-10)
    for mode in ("FORCE", "LENGTH"):
        f = RES / s / f"{mode}_cv_scan_rate.csv"
        if f.exists():
            d = pd.read_csv(f); d = d[~d.label.str.contains("cond") & (d.rate_mV_s == 5)]
            if len(d) and pd.notna(d.loc[d.block.idxmax(), "Q_cathodic_mC"]): v.append(d.loc[d.block.idxmax(), "Q_cathodic_mC"] / 2.0)   # NaN (no current) skipped, as pandas mean
    return np.mean(v)
for s_ in C.index: assert abs(c5(s_) - C[s_]) < 1e-6 * C[s_], s_          # the rule reproduces cv_capacitance.csv
for s_ in ("against_4", "pure_ppy_5"): C[s_] = c5(s_)
COLS = [("R$_s$ (Ω)", lambda s: E_.loc[s, "Rs_ohm"]), ("R$_{ct}$ (Ω)", lambda s: E_.loc[s, "Rct_ohm"]), ("Capacitance, 5 mV s$^{-1}$ (mF)", lambda s: C[s])]
rows = [dict(group=g, piece=s, Rs_ohm=E_.loc[s, "Rs_ohm"], Rct_ohm=E_.loc[s, "Rct_ohm"], C_mF=C[s]) for g, ss in GROUPS.items() for s in ss]
pd.DataFrame(rows).to_csv(OUT / "eis_rs_rct_capacitance_data.csv", index=False, float_format="%.4g")
f = plt.figure(figsize=(5.0, 1.75)); W, H = f.get_size_inches()
for i, (lab, get) in enumerate(COLS):
    a = f.add_axes([(0.45 + 1.62 * i) / W, 0.3 / H, 1.2 / W, 1.35 / H])
    for j, (g, ss) in enumerate(GROUPS.items()):
        v = np.array([get(s) for s in ss]); lo, q1, md, q3, hi = np.percentile(v, [0, 25, 50, 75, 100])
        a.add_patch(plt.Rectangle((j - 0.28, q1), 0.56, max(q3 - q1, 1e-12), facecolor=GCOL[g], alpha=0.25, edgecolor=GCOL[g], lw=0.5))
        a.plot([j - 0.28, j + 0.28], [md, md], color=GCOL[g], lw=1.0); a.plot([j, j], [lo, q1], color=GCOL[g], lw=0.5); a.plot([j, j], [q3, hi], color=GCOL[g], lw=0.5)
        a.plot([j] * len(v), v, "o", ms=2.2, mfc="white", mec=GCOL[g], mew=0.6, zorder=3)
    a.set_yscale("log"); a.minorticks_off(); a.set_xticks(range(len(GROUPS))); a.set_xticklabels(list(GROUPS), rotation=30, ha="right"); a.set_xlim(-0.6, len(GROUPS) - 0.4); a.set_title(lab, pad=3)
for e in ("png", "pdf", "svg"): f.savefig(OUT / f"eis_rs_rct_capacitance.{e}", bbox_inches="tight")
print(pd.DataFrame(rows).groupby("group")[["Rs_ohm", "Rct_ohm", "C_mF"]].agg(["mean", "std"]).round(1).to_string())
