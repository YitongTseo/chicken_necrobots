"""
ATR-FTIR of decellularized chicken through chemical and electrochemical polymerisation.

Bruker .dpt exports, two columns each: wavenumber (cm^-1) descending 1998.1 -> 798.5 at
1.929 cm^-1, and absorbance. Four figures, grouped as asked:

  1. bare decell (x2) -> chem pol 2 rounds (x2) -> electropoled chem pol
  2. bare decell 7.17.26 (x2) -> 4-dunk FIXED (x2)  -> electropoled 4-dunk fixed
  3. bare decell 8.16.26 (x2) -> 4-dunk NO-FIX (x2) -> electropoled 4-dunk no-fix
  4. 8.25.26 freeze-dried electropoled fixed, on its own

BASELINE PROVENANCE, because it is an assumption and not a measurement: the 8.16.26
"nofix" pair is the no-fix run's own baseline, per its filename. The 7.17.26 pair is
placed on the FIXED figure on Yitong's word that it came from the fixed 4-dunk run
(2026-08-26); nothing in a bare-decell spectrum identifies which run it belongs to, so
if that provenance is wrong the figure is wrong with it. To move it, swap the two
lines marked BASELINE in GROUPS.

The folder also holds 7.7.26-bare-decell (x2), 7.20.26-electropoled-1000um and
7.30.26-electropoled_sample, which no figure here uses.

THE 8.25.26 FREEZE-DRIED SPECTRUM IS THE ODD ONE OUT, in two ways worth checking at the
bench before it goes anywhere:
  * it is the ONLY spectrum of the fourteen with NO amide I band at all. Amide II
    survives at 1533, but nothing sits at 1630-1650. Every other sample, electropoled
    ones included, shows amide I plainly.
  * its strongest band by far sits at 1780 cm^-1 (0.288 AU), well ABOVE the 1735-1750
    ester window. Anhydride, lactone and over-oxidised-PPy carbonyl all absorb up
    there; a plain lipid ester does not. It gets its own band in the table rather than
    being folded into the 1745 ester label.
Together those read as an ATR seeing essentially polymer and not tissue, but the 1780
assignment is not settled by this spectrum alone.

READ THE SPECTRA, NOT THE HEIGHTS. Two things constrain what these can say:

* This is the FINGERPRINT REGION ONLY. The export stops at 1998 cm^-1, so the whole
  3000-3600 region is absent - no amide A / N-H, no O-H, no aliphatic C-H. Every
  assignment here rests on 1998-798 alone.
* ATR peak HEIGHT is contact-dependent. How hard the sample was pressed onto the
  crystal changes absolute absorbance several-fold, and these spectra span 0.009 to
  0.091 AU peak height. So the top panel of each figure (raw, offset) is for reading
  peak POSITIONS, and the bottom panel (each spectrum scaled to its own maximum) is for
  comparing SHAPE. Never read "sample X has more PPy" off the raw heights.

Both ends of every trace sit at exactly 0.000000 absorbance, so the instrument applied a
baseline anchored at the range edges before export. Peak positions are unaffected;
absolute absorbance is already relative to that baseline, not to a true zero.

PEAKS are found on a Savitzky-Golay smooth (prominence >= 3% of each spectrum's own
maximum AND >= 3x its noise floor) and then matched against the assignment table below.
EVERY peak clearing both thresholds is labelled, on a two-row stagger so the labels do
not collide. An earlier version drew only each spectrum's six strongest and so hid real
bands - the 960 cm^-1 PPy ring deformation among them. Only bands that actually catch a
peak in a given figure are shaded on it. The assignments are the standard ones
for protein/collagen and polypyrrole; where a band is claimed by both - 1500-1580 is
amide II AND the PPy ring, 1140-1200 is PPy C-N AND sulfonate S=O - the label says so
rather than picking a winner. Two are genuinely ambiguous here and are flagged in the
label: 1060-1120 could be perchlorate from the LiClO4 electrolyte rather than polymer,
and 1010-1055 could be DBS sulfonate rather than the pyrrole ring.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, savgol_filter

PROMINENCE_FRAC = 0.03
NOISE_MULT = 3.0
SMOOTH_WIN, SMOOTH_POLY = 11, 3

PALETTE = ["#2b6cb0", "#c0392b", "#b8860b", "#00a0a8", "#7d5ba6"]
INK, MUTED = "#1a1a19", "#6b6b66"

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 150, "font.size": 10,
    "axes.edgecolor": "#c8c8c4", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": "#e6e6e2", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.facecolor": "white",
})

# (lo, hi, short label, what it is) - fingerprint region only
BANDS = [
    (1753, 1830, "1790", "C=O ABOVE the ester range - anhydride / lactone / "
                         "over-oxidised PPy carbonyl"),
    (1700, 1752, "1745", "ester C=O (lipid)"),
    (1600, 1700, "1650", "amide I, C=O stretch (protein backbone)"),
    (1500, 1580, "1545", "amide II (N-H + C-N)  /  PPy ring C=C-C-N"),
    (1430, 1490, "1455", "CH$_2$ scissor  /  PPy ring stretch"),
    (1370, 1425, "1400", "COO$^-$ symmetric  /  CH$_3$ bend"),
    (1301, 1370, "1330", "collagen CH$_2$ wag (proline)  /  PPy C-N stretch"),
    (1190, 1300, "1240", "amide III (C-N + N-H)  /  C-O, C-N stretch"),
    (1130, 1190, "1165", "PPy C-N / ring breathing  /  S=O asym (DBS dopant)"),
    (1060, 1125, "1095", "C-H in-plane  /  ClO$_4^-$ from LiClO$_4$ (ambiguous)"),
    (995, 1058, "1040", "PPy =C-H in-plane  /  S=O sym (DBS)  /  C-O (ambiguous)"),
    (935, 994, "965", "PPy ring out-of-plane deformation"),
    (855, 932, "900", "PPy C-H out-of-plane wag"),
    (798, 860, "820", "C-H out-of-plane / ring wag"),
]

GROUPS = [
    dict(key="chempol", title="Bare decell -> chemical polymerisation -> electropolymerised",
         note="two bare-decell spots, two chem-pol spots, one electropoled",
         files=[("BARE_DECELL.0.dpt", "bare decell, spot 1"),
                ("BARE_DECELL_2.0.dpt", "bare decell, spot 2"),
                ("CHEM_POL_2_ROUNDS.0.dpt", "chem pol 2 rounds, spot 1"),
                ("CHEM_POL_2_ROUNDS.1.dpt", "chem pol 2 rounds, spot 2"),
                ("ELECTROPOLED_CHEM_POL_2_ROUNDS.0.dpt",
                 "electropoled, chem pol 2 rounds")]),
    dict(key="4dunk_fixed",
         title="Bare decell -> 4-dunk FIXED -> electropolymerised",
         note="baseline, two dunked spots, then the electropoled one",
         files=[  # BASELINE - 7.17.26, per Yitong: from the FIXED 4-dunk run
                ("7.17.26-bare-decell.0.dpt", "bare decell 07.17, spot 1"),
                ("7.17.26-bare-decell-2.0.dpt", "bare decell 07.17, spot 2"),
                ("4_DUNK_FIXED.0.dpt", "4 dunk fixed, spot 1"),
                ("4_DUNK_FIXED.1.dpt", "4 dunk fixed, spot 2"),
                ("ELECTROPOLED_4_DUNK_FIXED.0.dpt", "electropoled, 4 dunk fixed")]),
    dict(key="4dunk_nofix",
         title="Bare decell -> 4-dunk NO-FIX -> electropolymerised",
         note="baseline, two dunked spots, then the electropoled one",
         files=[  # BASELINE - 8.16.26, named for the no-fix run
                ("8.16.26-bare-decell-nofix1.0.dpt", "bare decell 08.16 no-fix, spot 1"),
                ("8.16.26-bare-decell-nofix2.0.dpt", "bare decell 08.16 no-fix, spot 2"),
                ("4_DUNK_NO_FIXED.0.dpt", "4 dunk no fix, spot 1"),
                ("4_DUNK_NO_FIXED.1.dpt", "4 dunk no fix, spot 2"),
                ("ELECTROPOLED_4_DUNK_NO_FIXED.0.dpt", "electropoled, 4 dunk no fix")]),
    dict(key="freezedried", title="8.25.26 freeze-dried, electropolymerised, FIXED",
         note="on its own; lower panel is the same trace zoomed into 1300-798 cm$^{-1}$, "
              "where the polymer and dopant bands sit",
         zoom=(1300, 790),
         files=[("8.25.26-Freeze-dried-electropol-fixed-n.2.dpt",
                 "8.25.26 freeze-dried electropoled, fixed")]),
]


# ------------------------------------------------------------------ loading ---
def load(path):
    d = np.loadtxt(path)
    x, y = d[:, 0], d[:, 1]
    o = np.argsort(x)                      # ascending wavenumber internally
    return x[o], y[o]


def peaks_of(x, y):
    """Peak positions on a light smooth.

    Two thresholds, both needed. The fractional one (3% of the spectrum's own maximum)
    keeps weak spectra from being swamped by strong ones; the absolute one is 3x the
    noise measured on 1800-1998 cm^-1, a window with no real bands in it, which is what
    stops the weakest spectra from reporting their own noise as peaks. Nothing above
    1800 is reported for the same reason - the ester C=O at 1745 is the highest real
    band these samples have.
    """
    ys = savgol_filter(y, SMOOTH_WIN, SMOOTH_POLY)
    empty = ys[x > 1800]
    noise = float(np.std(empty - savgol_filter(empty, 31, 2))) if len(empty) > 33 else 0.0
    thresh = max(PROMINENCE_FRAC * ys.max(), NOISE_MULT * noise)
    idx, props = find_peaks(ys, prominence=thresh, distance=4)
    keep = x[idx] <= 1800
    return idx[keep], ys, props["prominences"][keep], noise, thresh


LABEL_SEP = 38.0          # cm^-1 a 4-digit label needs to itself, at this figure width


def stagger(idx, x, sep=LABEL_SEP, rows=3):
    """Assign each peak a label row so no two labels in a row are closer than `sep`."""
    last = [-1e9] * rows
    out = []
    for k in sorted(idx, key=lambda i: -x[i]):
        r = next((j for j in range(rows) if last[j] - x[k] > sep), rows - 1)
        last[r] = x[k]
        out.append((k, r))
    return out


def assign(wn):
    for lo, hi, short, what in BANDS:
        if lo <= wn <= hi:
            return short, what
    return "", "unassigned"


# ----------------------------------------------------------------- plotting ---
def make_figure(g):
    print(f"\n--- {g['title']} ---")
    spectra = []
    for i, (fn, label) in enumerate(g["files"]):
        x, y = load(fn)
        idx, ys, prom, noise, thresh = peaks_of(x, y)
        print(f"  {label:32s} max {y.max():.4f} AU, noise {noise:.5f}, "
              f"peak threshold {thresh:.5f}, {len(idx)} peaks")
        spectra.append(dict(file=fn, label=label, x=x, y=y, ys=ys, idx=idx,
                            prom=prom, colour=PALETTE[i % len(PALETTE)]))

    # only shade the bands this figure actually has peaks in
    hit = {b[2] for s in spectra for b in BANDS
           if any(b[0] <= s["x"][k] <= b[1] for k in s["idx"])}
    bands = [b for b in BANDS if b[2] in hit]

    fig, (axT, axB) = plt.subplots(2, 1, figsize=(15.0, 12.6),
                                   gridspec_kw=dict(height_ratios=[1.7, 1],
                                                    hspace=0.30))

    for ax in (axT, axB):
        for j, (lo, hi, short, _) in enumerate(bands):
            ax.axvspan(lo, hi, color="#f0eff5" if j % 2 == 0 else "#e9eef5",
                       zorder=0, lw=0)
        ax.set_xlim(2010, 790)                       # FTIR convention: high -> low
        ax.grid(axis="x", visible=False)
    axT.set_ylim(-0.12, (len(spectra) - 1) * 1.42 + 1.62)

    # ---- top: stacked, each trace scaled to a common height ----
    # Absorbance across one figure can differ 10-fold (0.0088 to 0.185 AU here) purely
    # from how hard the sample met the crystal, so a shared vertical scale flattens the
    # weak traces into straight lines. Each is scaled to the same height instead, with
    # its TRUE maximum and the factor applied printed beside it - heights on this panel
    # were never comparable to begin with, and now nothing is hidden.
    UNIT, GAP = 1.0, 0.42
    top_max = spectra[0]["y"].max()
    for i, s in enumerate(spectra):
        k = UNIT / s["y"].max()
        off = (len(spectra) - 1 - i) * (UNIT + GAP)
        s["scale"], s["off"] = k, off
        axT.plot(s["x"], s["y"] * k + off, color=s["colour"], lw=1.4, zorder=3)
        # names sit outside the axes on the right - inside, a long label always ends
        # up crossing whichever trace has a tall band under it
        axT.annotate(f"{s['label']}   (max {s['y'].max():.4f} AU"
                     + (f",  x{top_max / s['y'].max():.1f} vs top trace)" if i else ")"),
                     xy=(1.01, off), xycoords=("axes fraction", "data"),
                     fontsize=9, color=s["colour"], va="bottom", ha="left", zorder=4)
        # every peak gets a label; rows stagger upward when neighbours are too close
        for k, row in stagger(s["idx"], s["x"]):
            yk = s["ys"][k] * s["scale"] + off
            axT.annotate(f"{s['x'][k]:.0f}", xy=(s["x"][k], yk),
                         xytext=(0, 5 + row * 9.5), textcoords="offset points",
                         ha="center", fontsize=7.2, color=s["colour"], zorder=5)
            if row:                       # leader so a raised label keeps its peak
                axT.plot([s["x"][k]] * 2, [yk, yk + 0.035 * row],
                         color=s["colour"], lw=0.6, alpha=0.55, zorder=4)
            axT.plot([s["x"][k]], [yk], marker="v", ms=4, color=s["colour"], zorder=5)
    axT.set_ylabel("absorbance, each trace scaled to a common height and offset")
    axT.set_yticks([])
    axT.set_title("stacked spectra - read PEAK POSITIONS here, never heights\n"
                  "each trace is scaled to a common height (true maximum and factor "
                  "printed at right); ATR absorbance tracks crystal contact, not "
                  "composition", fontsize=10, pad=10)

    # ---- bottom: normalised overlay, or - for a lone spectrum, where scaling to its
    # own maximum would say nothing - the same trace zoomed into the polymer region ----
    zoom = g.get("zoom")
    if zoom:
        s = spectra[0]
        m = (s["x"] >= min(zoom)) & (s["x"] <= max(zoom))
        axB.plot(s["x"][m], s["y"][m], color=s["colour"], lw=1.8, label=s["label"],
                 zorder=3)
        for k, row in stagger(s["idx"][(s["x"][s["idx"]] >= min(zoom)) &
                                       (s["x"][s["idx"]] <= max(zoom))], s["x"]):
            axB.annotate(f"{s['x'][k]:.0f}", xy=(s["x"][k], s["ys"][k]),
                         xytext=(0, 6 + row * 10), textcoords="offset points",
                         ha="center", fontsize=8.5, color=s["colour"], zorder=5)
            axB.plot([s["x"][k]], [s["ys"][k]], marker="v", ms=5, color=s["colour"],
                     zorder=5)
        axB.set_xlim(max(zoom), min(zoom))
        axB.set_ylim(0, s["y"][m].max() * 1.22)
        axB.set_ylabel("absorbance (AU)")
        axB.set_title(f"zoom on {max(zoom):.0f}-{min(zoom):.0f} cm$^{{-1}}$ - "
                      "the polymer and dopant bands, at full scale", fontsize=10)
    else:
        for s in spectra:
            axB.plot(s["x"], s["y"] / s["y"].max(), color=s["colour"], lw=1.6,
                     label=s["label"], zorder=3)
        axB.set_ylim(-0.05, 1.45)
        axB.set_ylabel("absorbance / own maximum")
        axB.set_title("same spectra, each scaled to its own maximum - "
                      "this is the fair shape comparison", fontsize=10)
    axB.set_xlabel("wavenumber (cm$^{-1}$)")
    if len(spectra) > 1:
        axB.legend(fontsize=9, ncol=2, loc="upper left", borderaxespad=0.4)

    # band labels get their own axis rather than floating in the data area
    sec = axB.secondary_xaxis("top")
    sec.set_xticks([(lo + hi) / 2 for lo, hi, _, _ in bands])
    sec.set_xticklabels([b[2] for b in bands], fontsize=7.6, rotation=90)
    sec.tick_params(colors=MUTED, length=3)

    fig.suptitle(f"ATR-FTIR - {g['title']}\n{g['note']};  fingerprint region only "
                 "(1998-798 cm$^{-1}$), so no amide A / N-H / O-H",
                 fontweight="bold", fontsize=12)
    fig.subplots_adjust(top=0.905, bottom=0.085, left=0.075, right=0.985)

    # assignment key under the figure - the bands drawn, spelled out
    key = "   |   ".join(f"{s} {w}" for _, _, s, w in bands)
    fig.text(0.5, 0.018, key, ha="center", va="bottom", fontsize=7.4,
             color=MUTED, wrap=True)

    out = f"ftir_{g['key']}.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")

    rows = []
    for s in spectra:
        for k in s["idx"]:
            short, what = assign(s["x"][k])
            rows.append(dict(group=g["key"], file=s["file"], label=s["label"],
                             wavenumber_cm1=round(float(s["x"][k]), 1),
                             absorbance=round(float(s["y"][k]), 5),
                             prominence=round(float(s["prom"][list(s["idx"]).index(k)]), 5),
                             band=short, assignment=what))
    return rows


all_rows = []
for g in GROUPS:
    all_rows += make_figure(g)

pk = pd.DataFrame(all_rows).sort_values(["group", "label", "wavenumber_cm1"],
                                        ascending=[True, True, False])
pk.to_csv("ftir_peaks.csv", index=False)
pd.set_option("display.width", 220, "display.max_columns", 20, "display.max_rows", 400)
print("\n=== detected peaks and assignments ===")
print(pk.drop(columns=["file"]).to_string(index=False))
print("\nsaved ftir_peaks.csv")

print("\n=== which bands appear in which sample ===")
piv = (pk.assign(v="yes").pivot_table(index="band", columns="label", values="v",
                                      aggfunc="first").fillna("-"))
print(piv.to_string())
