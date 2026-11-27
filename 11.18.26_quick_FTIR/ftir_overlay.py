"""
ATR-FTIR overlays, 11.18.26: actuated vs unactuated ALONG samples (washed), two spots each.

Bruker exports, two tab-separated columns: wavenumber (cm^-1) descending
3998 -> 399 at 1.929 cm^-1, and absorbance. Plotted over 1998 -> 798 only, the
window the 8.19.26 run was exported in. Only one of the four files carries
the .dpt extension; all four are the same format.

Writes two figures, deliberately free of peak labels / band shading:
  ftir_overlay_raw.png   absorbance as exported
  ftir_overlay_norm.png  each spectrum scaled to its own maximum in that window (ATR height
                         depends on contact pressure, so this is the one for
                         comparing shape)
Each has the actuated spectrum on top and the two unactuated overlaid below.

Also writes ftir_stacked_peaks.png: the same three spectra stacked, peak wavenumbers
marked, with labelled band lines. actuated_ALONG_washed_2 is left out of every figure
(weak, 0.010 AU, and not trusted as representative - Yitong, 2026-11-18).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent

GROUPS = [
    # actuated_ALONG_washed_2 is left out on purpose: ~4x weaker and a different shape
    # from the first spot, it only distracted from the comparison (Yitong, 2026-11-18).
    ("actuated ALONG, washed", ["actuated_ALONG_washed"]),
    ("unactuated ALONG, washed", ["unactuated_ALONG_washed.dpt", "unactuated_ALONG_washed_2"]),
]
COLORS = ["#1f4e9c", "#e07b39"]

# Same window as the 8.19.26 run's exports, so the two sets can be read side by side.
WN_HI, WN_LO = 1998.06, 798.45


def load(name):
    wn, a = np.loadtxt(HERE / name, unpack=True)
    keep = (wn <= WN_HI) & (wn >= WN_LO)
    return wn[keep], a[keep]


def figure(normalise, out):
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)
    for ax, (title, names) in zip(axes, GROUPS):
        for name, c in zip(names, COLORS):
            wn, a = load(name)
            if normalise:
                a = a / a.max()
            ax.plot(wn, a, color=c, lw=1.3, label=name.removesuffix(".dpt"))
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel("absorbance / own max" if normalise else "absorbance (AU)")
        ax.legend(frameon=False, fontsize=9, loc="upper left")
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlim(2000, 800)  # FTIR convention: high wavenumber on the left
    axes[-1].set_xlabel("wavenumber (cm$^{-1}$)")
    fig.tight_layout()
    fig.savefig(HERE / out, dpi=200)
    plt.close(fig)


# Band lines for the stacked figure: (wavenumber, label, colour). Assignments follow the
# annotated 8.19.26 figure. Positions are where the bands sit in THESE spectra.
BANDS = [
    (1743, "ester C=O\n(absent in all)", "#c0392b"),
    (1650, "amide I", "#555555"),
    (1518, "amide II /\nPPy ring", "#555555"),
    (1436, "1436", "#555555"),
    (1272, "PPy C-N\n('amine')", "#1f3fbf"),
    (1108, "PPy C-H / C-N\nin-plane (or ClO4-)", "#1f3fbf"),
    (997, "PPy C-H\nin-plane", "#4a7a2c"),
    (956, "PPy ring\nout-of-plane", "#4a7a2c"),
    (880, "PPy ring\nout-of-plane", "#4a7a2c"),
]
# Bands that appear in actuated_ALONG_washed and not in the unactuated pair. Candidate assignment, from
# band positions alone: an alkyl-aryl sulfonate (DBS-like) on top of the film.
EXTRA = {"actuated_ALONG_washed": [1155, 1122, 1030, 831]}

STACK = [
    ("actuated_ALONG_washed", "#7b5ea7"),
    ("unactuated_ALONG_washed.dpt", "#1f4e9c"),
    ("unactuated_ALONG_washed_2", "#e07b39"),
]


def stacked(out):
    """Stacked, each trace scaled to a common height, peak wavenumbers marked and band
    lines drawn through all of them - the same layout as the annotated 8.19.26 figure.
    Peaks are found on a Savitzky-Golay smooth and need a prominence of 5% of the
    trace's own maximum."""
    from scipy.signal import find_peaks, savgol_filter

    step = 1.3
    top = (len(STACK) - 1) * step + 1.25
    fig, ax = plt.subplots(figsize=(14, 7.5))
    for n, (x, label, c) in enumerate(BANDS):
        y = top + 0.05 + (0.38 if n % 2 else 0.0)  # two rows so neighbours do not collide
        ax.plot([x, x], [-0.3, y - 0.03], color=c, ls=":", lw=1.3, alpha=0.8, zorder=0)
        ax.text(x, y, label, color=c, fontsize=8.5, ha="center", va="bottom",
                linespacing=1.1)
    for k, (name, c) in enumerate(STACK):
        wn, a = load(name)
        s = savgol_filter(a, 11, 3)
        off = (len(STACK) - 1 - k) * step
        ax.plot(wn, s / s.max() + off, color=c, lw=1.5)
        pk, _ = find_peaks(s, prominence=0.05 * s.max())
        for i in pk:
            if wn[i] > 1700:  # diamond-ATR noise region, no real bands found there
                continue
            y = s[i] / s.max() + off
            ax.plot(wn[i], y, "v", color=c, ms=4)
            ax.text(wn[i], y + 0.05, f"{wn[i]:.0f}", color=c, ha="center", fontsize=8,
                    bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.8))
        for x in EXTRA.get(name, []):
            ax.plot([x, x], [off - 0.02, off - 0.14], color="#b8860b", lw=1.6)
        if name in EXTRA:
            ax.text(1215, off - 0.07, "ticks: not in unactuated (1155 / 1122 / 1030 / 831)\nsulfonate, DBS-like? - candidate",
                    color="#b8860b", fontsize=8.5, ha="right", va="top",
                    bbox=dict(fc="white", ec="none", pad=1.5))
        ax.text(795, off + 0.08, f"{name.removesuffix('.dpt')}\nmax {s.max():.3f} AU",
                fontsize=8.5, color=c, va="bottom")
    ax.set_xlim(2000, 800)
    ax.set_ylim(-0.3, top + 0.85)
    ax.set_yticks([])
    ax.set_xlabel("wavenumber (cm$^{-1}$)")
    ax.set_ylabel("absorbance, each trace scaled to a common height and offset")
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.subplots_adjust(right=0.84)
    fig.savefig(HERE / out, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    stacked("ftir_stacked_peaks.png")
    figure(False, "ftir_overlay_raw.png")
    figure(True, "ftir_overlay_norm.png")
    for _, names in GROUPS:
        for name in names:
            wn, a = load(name)
            print(f"{name:32s} max {a.max():.4f} AU at {wn[a.argmax()]:.0f} cm^-1, min {a.min():.4f}")
