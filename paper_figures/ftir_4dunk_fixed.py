"""ATR-FTIR: bare decell (x2 spots) -> 4-dunk chem-pol (x2 spots) -> electropolymerised (x2 pieces). Decell and chem-pol are formalin-fixed tissue;
the two electropol traces are two separate experiments, one fixed and one NOT fixed (both 4-dunk chem-pol first), added 2026-12-02.

Data: 8.19.26_FTIR/*.dpt (Bruker export, tab-separated, wavenumber descending 1998 -> 798 cm-1, absorbance,
already edge-anchored baseline). The 7.17.26 bare-decell spectra are this run's baseline on Yitong's word
(2026-08-26); nothing in the files identifies the run.

ATR absorbance depends on crystal contact (maxima 0.0088-0.145 AU here), so each spectrum is scaled to its
own maximum and the groups are offset vertically; replicate spots of a group are overlaid in the same colour.
Raw (unsmoothed) data. Small (2.25 x 2.0 in incl. band labels) journal-style panel, no in-plot annotations.

Run:  python paper_figures/ftir_4dunk_fixed.py
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
D = ROOT / "8.19.26_FTIR"

GROUPS = [  # top -> bottom
    ("Decell",     "0.45",    ["7.17.26-bare-decell.0.dpt", "7.17.26-bare-decell-2.0.dpt"]),
    ("Chem-pol",   "black",   ["4_DUNK_FIXED.0.dpt", "4_DUNK_FIXED.1.dpt"]),
    ("Electropol", "#d62728", ["ELECTROPOLED_4_DUNK_FIXED.0.dpt", "ELECTROPOLED_4_DUNK_NO_FIXED.0.dpt"]),   # 2nd = UNFIXED tissue, separate experiment (Yitong 2026-12-02; noted in methods)
]
STEP = 1.15   # vertical offset between groups (normalised units)
# guide lines + labels from Yitong's FTIR slide (screenshot 2026-11-27 5.52.41 PM)
GUIDES = {
    1743: "C=O",               # ester C=O; less C=O -> little over-oxidation
    1396: "COO$^{-}$",         # amino-acid side-chain carboxylate
    1275: "C–N (str.)",     # PPy amine stretching
    1160: "C–N",          # PPy C-N / ring breathing (red line on the slide)
    1103: "C–H/C–N (i.p.)",  # PPy C-H and C-N in-plane deformation
    1027: "C–H (i.p.)",       # PPy C-H in-plane deformation
    960:  "C–C/C–H (o.o.p.)",          # PPy C-C/C-H out-of-plane ring deformation
    884:  "C–C/C–H (o.o.p.)",
}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "axes.linewidth": 0.6, "lines.linewidth": 0.6,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
    "xtick.major.size": 2.5, "xtick.minor.size": 1.3, "xtick.major.width": 0.6, "xtick.minor.width": 0.5,
    "xtick.major.pad": 2, "axes.labelpad": 2,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600,
})


def main():
    fig = plt.figure(figsize=(2.25, 2.0))
    ax = fig.add_axes([0.08, 0.162, 0.89, 0.55])
    for x, lab in GUIDES.items():
        ax.axvline(x, color="0.6", lw=0.5, ls=(0, (2.5, 1.5)), zorder=0)
        ax.text(x, 1.02, lab, transform=ax.get_xaxis_transform(), rotation=90, ha="center", va="bottom",
                fontsize=5, color="0.3")
    n = len(GROUPS)
    for g, (name, color, files) in enumerate(GROUPS):
        off = (n - 1 - g) * STEP
        for f in files:
            wn, a = np.loadtxt(D / f, unpack=True)
            ax.plot(wn, a / a.max() + off, color=color)
            print(f"{name:10s} {f:35s} max {a.max():.4f} AU at {wn[np.argmax(a)]:.0f} cm-1")
    ax.set_xlim(2000, 800)
    ax.set_xticks([2000, 1600, 1200, 800]); ax.set_xticks(np.arange(800, 2001, 200), minor=True)
    ax.set_ylim(-0.08, (n - 1) * STEP + 1.08)
    ax.set_yticks([])
    ax.set_xlabel("Wavenumber (cm$^{-1}$)")
    ax.set_ylabel("Absorbance (a.u.)")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"ftir_4dunk_fixed.{ext}")


if __name__ == "__main__":
    main()
