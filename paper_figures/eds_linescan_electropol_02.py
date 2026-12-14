"""EDS line scan down the FIB cross-section of sample electropol_02 (Zeiss Crossbeam 350, 2026-07-24).

Data: 7.24.26_FIB_SEM_EDS/electropol_02_Line.csv (AZtec export, 100 points, 0-8.41 um, Wt% of C, O, Pt, S, N).
The line sum spectrum also holds Cl 2.8, Ga 1.0, Na 0.4 wt% (not in the export).
Distance 0 = top of the Pt protective cap (Pt ~55-65 wt% there), increasing into the sample.
Distances as exported by AZtec, which are already tilt-corrected along the image y axis (x1.343; see
sem_electropol_02_linescan.py). The beam ran ~0.9 um below where AZtec draws the line (inferred offset, see that
script); on the corrected path the scan leaves the Pt-coated crust for the FIB-cut face at ~2.6 um, where Pt drops.

Faint lines = raw points; bold = 5-point centred moving average. The x-axis strip is black where the scan crosses the bright
top crust (0-2.6 um) and white where it crosses the dark FIB face, as on the SEM image. Panel a: all five elements.  Panel b: O, S, N zoomed.  Small journal-style figure.
Run:  python paper_figures/eds_linescan_electropol_02.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
SRC = ROOT / "7.24.26_FIB_SEM_EDS/electropol_02_Line.csv"

# colours matched to the AZtec element maps (electropol_04 maps: C #d74532, O #0000eb, S #ffff73, N #99f8fb);
# S and N keep the map hue but are darkened, since the map's pale yellow/cyan vanish as thin lines on white. Pt has no map -> grey.
COLORS = {"C": "#d74532", "Pt": "0.6", "O": "#0000eb", "S": "#c2b400", "N": "#00a9bd"}
WIN = 5
FACE_UM = 2.60   # crust -> FIB face along the (offset-corrected) scan path; see sem_electropol_02_linescan.py

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 5.5,
    "axes.linewidth": 0.6, "lines.linewidth": 0.9,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.3, "ytick.minor.size": 1.3,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600,
})


def main():
    df = pd.read_csv(SRC, encoding="utf-8-sig").dropna(axis=1, how="all")
    df.columns = ["x", "C", "O", "Pt", "S", "N"]
    sm = df.set_index("x").rolling(WIN, center=True, min_periods=1).mean().reset_index()
    i = np.argmax(sm["C"].to_numpy() >= 50)                  # first smoothed point at/above 50 wt% C
    x50 = np.interp(50, sm["C"].iloc[i - 1:i + 1], sm["x"].iloc[i - 1:i + 1])
    print(f"{len(df)} pts, 0-{df.x.max():.2f} um; smoothed C crosses 50 wt% at {x50:.2f} um")
    deep = sm[sm.x > x50 + 0.5]
    print("below interface (smoothed mean):", deep[["C", "O", "Pt", "S", "N"]].mean().round(2).to_dict())

    fig = plt.figure(figsize=(2.72, 2.6))   # 1.7x the earlier 1.6 in width
    axA = fig.add_axes([0.13, 0.465, 0.84, 0.505])
    axB = fig.add_axes([0.13, 0.12, 0.84, 0.32], sharex=axA)
    for ax, els in ((axA, ("C", "Pt", "O", "S", "N")), (axB, ("O", "S", "N"))):
        for el in els:
            ax.plot(df.x, df[el], color=COLORS[el], lw=0.4, alpha=0.35)
            ax.plot(sm.x, sm[el], color=COLORS[el], label=el)
    axA.set_ylim(0, 90); axA.set_yticks([0, 40, 80]); axA.set_yticks(np.arange(0, 91, 20), minor=True)
    axB.set_ylim(0, 13); axB.set_yticks([0, 5, 10]); axB.set_yticks(np.arange(0, 13.1, 2.5), minor=True)
    axB.set_xlim(0, df.x.max())
    axB.set_xticks([0, 2, 4, 6, 8]); axB.set_xticks(np.arange(0, 8.5, 1), minor=True)
    plt.setp(axA.get_xticklabels(), visible=False)
    axB.set_xlabel("Distance (µm)")
    # x-axis strip matching the line drawn on the SEM image (sem_electropol_02_linescan.py):
    # black over the bright top crust (0-FACE_UM), white with a thin black edge over the dark FIB face
    axB.spines["bottom"].set_visible(False)
    tr = blended_transform_factory(axB.transData, axB.transAxes)
    hgt = 0.035                                          # strip height, axes fraction (~2 pt)
    for x0, x1, fc in ((0, FACE_UM, "black"), (FACE_UM, df.x.max(), "white")):
        axB.add_patch(Rectangle((x0, -hgt / 2), x1 - x0, hgt, transform=tr, facecolor=fc, edgecolor="black",
                                lw=0.4, clip_on=False, zorder=5))
    fig.text(0.02, 0.545, "Composition (wt%)", rotation=90, ha="center", va="center", fontsize=7)
    kw = dict(frameon=False, handlelength=1.2, borderaxespad=0.3, columnspacing=0.8)
    axA.legend(loc="center right", ncol=1, **kw)          # one legend for both panels (same colours)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"eds_linescan_electropol_02.{ext}")


if __name__ == "__main__":
    main()
