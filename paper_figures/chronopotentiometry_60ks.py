"""Two ~60,000 s galvanostatic PPy electropolymerisations on decellularised chicken muscle.

A  08.24.26  formalin-fixed, ALONG 500 um, 0.7 mA (mixed-mode export: E and the applied i)
B  10.13.26  along-decell-ppy-1, current NOT in the export, ~2.4 V = cell voltage

Run:  python paper_figures/chronopotentiometry_60ks.py   (from the repo root or anywhere)
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
RUN_A = ROOT / "8.21.26_misc_electro_readouts/8.25.26-chronopotential-electropol=60Ksec-.7mA-ALONG-500um-fixed.csv"
RUN_B = ROOT / "10.15.26_march_4_final_experiments/10.14.26-along-decell-ppy-1-chronopotentio-nice.csv"

INK, INK2, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"
plt.rcParams.update({
    "font.family": "Helvetica Neue", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})


def read_blocks(path):
    """PSTrace UTF-16 export -> list of (name, stamp, t, y). Stops at the first non-numeric row."""
    lines = path.read_bytes().decode("utf-16").splitlines()
    hi = next(i for i, l in enumerate(lines[:12]) if " vs " in l)
    names, stamps = lines[hi].split(","), lines[hi + 1].split(",")
    ncol = len(lines[hi + 2].split(","))
    cols = [[] for _ in range(ncol)]
    for l in lines[hi + 3:]:
        parts = l.split(",")
        if not any(p.strip() for p in parts):
            break
        try:
            vals = [(c, float(p)) for c, p in enumerate(parts[:ncol]) if p.strip()]
        except ValueError:
            break
        for c, v in vals:
            cols[c].append(v)
    out = []
    for c in range(0, ncol - 1, 2):
        n = min(len(cols[c]), len(cols[c + 1]))
        out.append((names[c].strip(), stamps[c + 1].strip(), np.array(cols[c][:n]), np.array(cols[c + 1][:n])))
    return out


def style_time_axis(ax, tmax_h):
    ax.set_xlim(0, tmax_h)
    ax.set_xticks(np.arange(0, tmax_h + 0.1, 2))
    ax.set_xlabel("Time (h)")


def main():
    a = read_blocks(RUN_A)
    tA, EA = a[0][2], a[0][3]
    tiA, iA = a[1][2], a[1][3]                       # uA, applied current readback
    QA = np.concatenate([[0], np.cumsum(0.5 * (iA[1:] + iA[:-1]) * np.diff(tiA))]) * 1e-6  # C
    b = read_blocks(RUN_B)
    tB, EB = b[0][2], b[0][3]

    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1.3], hspace=0.12, wspace=0.32)
    axA = fig.add_subplot(gs[0, 0]); axQ = fig.add_subplot(gs[1, 0], sharex=axA)
    axB = fig.add_subplot(gs[:, 1])

    # --- A: 08.24 fixed tissue
    axA.plot(tA / 3600, EA, color=BLUE, lw=1.4)
    axA.set_ylabel("E (V)")
    axA.set_ylim(0.25, 0.82)
    axA.set_title("A   Formalin-fixed tissue, 0.7 mA", loc="left", fontsize=10, color=INK, fontweight="bold")
    plateau = EA[(tA > 8 * 3600) & (tA < 16 * 3600)].mean()
    axA.axhline(plateau, color=INK2, lw=0.6, ls=(0, (3, 3)))
    axA.annotate(f"plateau {plateau:.3f} V", (16.5, plateau), xytext=(0, -12), textcoords="offset points",
                 ha="right", color=INK2, fontsize=8)
    axA.text(0.03, 0.04, f"{tA.max():,.0f} s  ·  constant {iA.mean() / 1000:.2f} mA",
             transform=axA.transAxes, color=INK2, fontsize=8)
    plt.setp(axA.get_xticklabels(), visible=False)

    axQ.plot(tiA / 3600, QA, color=BLUE, lw=1.4)
    axQ.set_ylabel("Q (C)")
    axQ.set_ylim(0, 45); axQ.set_yticks([0, 20, 40])
    axQ.text(0.03, 0.78, f"{QA[-1]:.1f} C passed", transform=axQ.transAxes, color=INK, fontsize=8)
    style_time_axis(axQ, 16.7)

    # --- B: 10.13 along-decell-ppy-1
    axB.plot(tB / 3600, EB, color=BLUE, lw=1.4)
    axB.set_ylabel("Cell voltage (V)")
    axB.set_title("B   Decell tissue, along-decell-ppy-1", loc="left", fontsize=10, color=INK,
                  fontweight="bold")
    pk = np.argmax(EB)
    axB.annotate(f"nucleation peak {EB[pk]:.3f} V", (tB[pk] / 3600, EB[pk]), xytext=(8, 4),
                 textcoords="offset points", color=INK2, fontsize=8)
    plateauB = EB[(tB > 6 * 3600) & (tB < 14 * 3600)].mean()
    axB.axhline(plateauB, color=INK2, lw=0.6, ls=(0, (3, 3)))
    axB.annotate(f"plateau {plateauB:.3f} V", (16.5, plateauB), xytext=(0, -12), textcoords="offset points",
                 ha="right", color=INK2, fontsize=8)
    axB.text(0.03, 0.04, f"{tB.max():,.0f} s  ·  applied current not exported",
             transform=axB.transAxes, color=INK2, fontsize=8)
    style_time_axis(axB, 16.7)

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"chronopotentiometry_60ks.{ext}")
    print("A:", f"{tA.max():.0f} s, E0 {EA[0]:.3f}, plateau {plateau:.3f}, Q {QA[-1]:.2f} C")
    print("B:", f"{tB.max():.0f} s, E0 {EB[0]:.3f}, peak {EB[pk]:.3f} @ {tB[pk]/3600:.2f} h, plateau {plateauB:.3f}")


if __name__ == "__main__":
    main()
