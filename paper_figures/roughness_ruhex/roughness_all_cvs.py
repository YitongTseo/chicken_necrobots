"""Every RuHex CV of 12.05.26 (Yitong 2026-12-10: "plot every one of the CVs ... normalized enough so i can see their shapes").
One panel per measurement block, each panel on its OWN y-axis (current density per geometric area: PPy 0.27, ALONG 0.22 cm2).
Every scan of a block is drawn: earlier scans light, last scan in the full group colour. x runs -0.4 V left -> 0 V right.
Blocks: PPy CV[0] = test (16:25), CV[1]-[9]; ALONG CV[10] = 20 x 10 mV/s conditioning, CV[11]-[20]. Scan rates as in roughness_ruhex.py (inferred from stamp gaps;
the last block of each piece, marked †, has no following stamp: rate inferred from its loop height). CV[0]'s rate is not known.
Outputs roughness_all_cvs.{png,pdf,svg}.  Run: /opt/miniconda3/bin/python paper_figures/roughness_ruhex/roughness_all_cvs.py"""
import sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
OUT = Path(__file__).resolve().parent; ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "11.03.26_BIG_DATA_MARATHON/code")); from marathon_pipeline import load_pot
sys.path.insert(0, str(OUT.parent)); from piece_set import GCOL
DATA = ROOT / "12.05.26_roughness_RuHex/data/12.05.26-CV_curves_roughness_experiments_ALONG_tissue_finished_beforethat_purePPY_same_surface_area.csv"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "lines.linewidth": 0.7, "axes.grid": False, "axes.spines.top": True, "axes.spines.right": True, "axes.edgecolor": "black", "xtick.color": "black", "ytick.color": "black",
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
BL = load_pot(str(DATA))
PIECES = [("PPy film", GCOL["PPy"], 0.27, [(0, "test, rate unknown"), (1, "100"), (2, "50"), (3, "20"), (4, "10"), (5, "5"), (6, "2"), (7, "1"), (8, "0.5"), (9, "≈0.25†")]),
          ("ALONG tissue", GCOL["ALONG"], 0.22, [(10, "10 mV s$^{-1}$, conditioning"), (11, "100"), (12, "50"), (13, "20"), (14, "10"), (15, "5"), (16, "2"), (17, "1"), (18, "0.5"), (19, "0.25"), (20, "≈0.1†")])]
NC, PW, PH, DX, DY = 6, 0.95, 0.8, 1.25, 1.25
rows = sum(-(-len(p[3]) // NC) for p in PIECES); fig = plt.figure(figsize=(0.45 + DX * NC, 0.35 + DY * rows + 0.3 * len(PIECES))); W, H = fig.get_size_inches()
y0 = H - 0.25
for name, col, Ag, blocks in PIECES:
    y0 -= 0.32; fig.text(0.1 / W, (y0 + 0.08) / H, name, fontsize=8, fontweight="bold", color=col, va="bottom")
    for k, (m, lab) in enumerate(blocks):
        r, c = divmod(k, NC)
        if c == 0: y0 -= DY if r else 0.0
        a = fig.add_axes([(0.45 + DX * c) / W, (y0 - PH - 0.12) / H, PW / W, PH / H])
        sc = sorted([b for b in BL if b["meas"] == m], key=lambda b: b["scan"]); n = len(sc)
        for i, b in enumerate(sc):
            f = 1.0 if i == n - 1 else 0.25 + 0.5 * i / max(n - 1, 1); rgb = np.array(to_rgb(col)); cc = 1 - f * (1 - rgb)      # lighter = earlier scan
            a.plot(b["x"], b["i_uA"] * 1e-3 / Ag, color=cc, lw=0.8 if i == n - 1 else 0.5, zorder=2 + i)
        a.axhline(0, color="0.75", lw=0.4, zorder=0); a.set_xlim(-0.42, 0.02); a.set_xticks([-0.4, -0.2, 0]); a.locator_params(axis="y", nbins=4)
        a.set_title(lab + (" mV s$^{-1}$" if lab[0].isdigit() and "mV" not in lab or lab[0] == "≈" else "") + f"\nCV[{m}], {n} scan" + ("s" if n > 1 else ""), pad=2, fontsize=6, linespacing=1.1)
        if c == 0: a.set_ylabel("j (mA cm$^{-2}$)")
        if k >= len(blocks) - NC: a.set_xlabel("E (V vs Ag/AgCl)")
    y0 -= PH + 0.12 + 0.42
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"roughness_all_cvs.{e}", bbox_inches="tight")
