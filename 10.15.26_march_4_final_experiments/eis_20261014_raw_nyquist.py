"""
10.14.26 along-decell + PPy #1 - RAW Nyquist plots of all three THIRD_STEP EIS files,
straight off the PalmSens exports (Z' vs -Z''), no fitting, no filtering.
Equal axis scaling on each panel so arc shapes are not distorted; a few frequencies are
labelled. Panels: all three at full scale (the chopped run's outliers set it), all three
zoomed to the range of the two usable runs (chopped points outside are clipped), then the
two usable runs each at their own scale.
"""

import pandas as pd
import matplotlib.pyplot as plt

FILES = [
    ("chopped (14:11)",
     "10.14.26-along-decell-ppy-1-THIRD_STEP-chopped_EIS.csv", "0.45"),
    ("gold clamp touching (16:16)",
     "10.14.26-along-decell-ppy-1-THIRD_STEP-actually_sane_EIS_gold_clamp_touching_palmsense4.csv", "#c05621"),
    ("without the clip (16:51)",
     "10.14.26-along-decell-ppy-1-THIRD_STEP-EIS_without_the_clip.csv", "#2b6cb0"),
]
LABEL_F = [50000, 100, 1, 0.01]          # Hz, nearest point gets a tag


def load(path):
    d = pd.read_csv(path, encoding="utf-16", skiprows=5).iloc[:, :6]
    d.columns = ["f", "neg_phase", "idc_uA", "Zmag", "Zre", "Zim_neg"]
    return d.apply(pd.to_numeric, errors="coerce").dropna()


def draw(ax, d, name, col, tags):
    ax.plot(d["Zre"], d["Zim_neg"], "o-", color=col, ms=3.5, lw=0.8, label=name)
    if tags:
        for fl in LABEL_F:
            r = d.iloc[(d["f"] - fl).abs().argmin()]
            ax.annotate(f"{r['f']:g} Hz", (r["Zre"], r["Zim_neg"]), textcoords="offset points",
                        xytext=(5, 6), fontsize=7.5, color=col)


plt.rcParams.update({"figure.dpi": 130, "font.size": 10})
fig, axs = plt.subplots(2, 2, figsize=(15, 11))
axs = axs.flat[:]
data = {name: load(p) for name, p, _ in FILES}
for name, _, col in FILES:
    draw(axs[0], data[name], name, col, tags=False)
axs[0].set_title("all three, full scale", fontweight="bold")
axs[0].legend(fontsize=8, loc="upper left")
for name, _, col in FILES:
    draw(axs[1], data[name], name, col, tags=False)
axs[1].set_title("all three, zoomed to the usable two", fontweight="bold")
axs[1].legend(fontsize=8, loc="upper left")
for ax, (name, _, col) in zip(axs[2:], FILES[1:]):
    draw(ax, data[name], name, col, tags=True)
    ax.set_title(name, fontweight="bold", color=col)
for ax in axs:
    ax.axhline(0, color="k", lw=0.5)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set(xlabel="Z' (ohm)", ylabel="-Z'' (ohm)")
    ax.grid(alpha=0.3)
axs[1].set_aspect("equal", adjustable="box")
axs[1].set(xlim=(150, 1300), ylim=(-60, 420))
fig.suptitle("10.14.26 along-decell + PPy #1 - raw EIS, Nyquist (PalmSens4, 50 kHz -> 10 mHz, 67 freqs)",
             fontweight="bold")
fig.tight_layout()
fig.savefig("eis_20261014_raw_nyquist.png", bbox_inches="tight")
print("saved eis_20261014_raw_nyquist.png")

# --- one standalone figure per file, each at its own scale --------------------------
SLUG = {"chopped (14:11)": "chopped",
        "gold clamp touching (16:16)": "clamp_touching",
        "without the clip (16:51)": "without_clip"}
for name, path, col in FILES:
    f1, ax = plt.subplots(figsize=(8, 6))
    draw(ax, data[name], name, col, tags=True)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set(xlabel="Z' (ohm)", ylabel="-Z'' (ohm)")
    ax.grid(alpha=0.3)
    ax.set_title(f"10.14.26 along-decell + PPy #1 - raw EIS, {name}\n"
                 f"{path.split('THIRD_STEP-')[1]}", fontsize=10, fontweight="bold", color=col)
    out = f"eis_20261014_raw_nyquist_{SLUG[name]}.png"
    f1.savefig(out, bbox_inches="tight")
    plt.close(f1)
    print(f"saved {out}")
