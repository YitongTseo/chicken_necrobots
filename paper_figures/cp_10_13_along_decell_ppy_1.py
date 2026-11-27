"""Galvanostatic PPy electropolymerisation on decellularised chicken muscle (along-decell-ppy-1),
started 2026-10-13 14:57:53, 60,000 s at 1 s/pt. ~2.4 V = two-electrode cell voltage; the applied
current is not in the PSTrace export.

Small (1.5 x 1.5 in) journal-style panel, no in-plot annotations.
Run:  python paper_figures/cp_10_13_along_decell_ppy_1.py
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
SRC = ROOT / "10.15.26_march_4_final_experiments/10.14.26-along-decell-ppy-1-chronopotentio-nice.csv"


def read_cp(path):
    """Single-block PSTrace UTF-16 CP export -> t (s), E (V)."""
    lines = path.read_bytes().decode("utf-16").splitlines()
    hi = next(i for i, l in enumerate(lines[:12]) if " vs " in l)
    t, E = [], []
    for l in lines[hi + 3:]:
        p = [x for x in l.split(",") if x.strip()]
        if len(p) < 2:
            break
        try:
            t.append(float(p[0])); E.append(float(p[1]))
        except ValueError:
            break
    return np.array(t), np.array(E)


plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "axes.linewidth": 0.6, "lines.linewidth": 0.8,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.3, "ytick.minor.size": 1.3,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "savefig.dpi": 600,
})


def main():
    t, E = read_cp(SRC)
    fig = plt.figure(figsize=(1.5, 1.5))
    ax = fig.add_axes([0.25, 0.22, 0.70, 0.73])   # fixed axes box so the panel is exactly 1.5 in square
    ax.plot(t / 3600, E, color="#d62728")
    ax.set_xlim(0, 60000 / 3600)
    ax.set_ylim(0, 3)
    ax.set_xticks([0, 4, 8, 12, 16]); ax.set_xticks(np.arange(0, 17, 2), minor=True)
    ax.set_yticks([0, 1, 2, 3]); ax.set_yticks(np.arange(0, 3.01, 0.5), minor=True)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Cell voltage (V)")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"cp_10_13_along_decell_ppy_1.{ext}")
    print(f"{t.max():.0f} s, E {E.min():.3f}-{E.max():.3f} V")


if __name__ == "__main__":
    main()
