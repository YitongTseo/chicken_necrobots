"""EIS of every good marathon piece, one column per group: one figure BEFORE actuation, one AFTER.

Pieces = the same set as the supplementary CV figures (supplement_cv/cv_four_panel.py): ALONG 2-4, AGAINST 2-4, PPy 2, 4 and 5, decell 2-4 (n = 3 per type, 2026-12-10).
Round-1 pieces, decell 1 and PPy 3 are left out, as everywhere else.
Data: 11.03.26_BIG_DATA_MARATHON/results/eis/eis_spectra.csv (code/eis_before_after.py), 50 kHz -> 10 mHz, 67 points, raw ohm, no fits.
"After" = the 2nd sweep after actuation where one exists (ALONG 4, AGAINST 3, PPy 4, decell 2-4; run back to back with the 1st, so more relaxed);
ALONG 2, ALONG 3, AGAINST 2 and PPy 2 have only one after sweep, which is used and marked "(1 sweep)". SECOND_SWEEP = False gives the 1st sweep for all.
Each sweep is at the rest potential after a 300 s open-circuit rest; after actuation that potential is still drifting, so low-frequency
"after" points (hooks) are partly drift.
One column per group (ALONG / AGAINST / PPy film / Decell), rows = Nyquist, |Z|, -phase; colour = piece within the group.
Every panel is autoscaled to its own data (Yitong 2026-12-02), so ranges differ between groups AND between the before and after figures.
Also writes eis_groups_paired.* : series resistance (Z' at 50 kHz) and low-frequency series capacitance (median of 1/(2 pi f Z'') at 10-20 mHz),
before -> after per piece, grouped by type.

--all : EVERY marathon spectrum, written to all_eis_data/: adds round-1 ALONG 1, AGAINST 1, PPy 1, decell 1 (-40 C, 0.1 mA/cm2 recipe; decell 1 is
        the 0.024 mm creep outlier), PPy 3 (poor actuation run).  AGAINST 1's "no bottom clamp" sweep is NOT
        included anywhere (different set-up, Yitong 2026-12-02).  Pieces outside the main set
        are drawn dashed with open markers.  Other folders' EIS (07.23, 10.14, quail wing, platinum control) are different set-ups and not included.
--least-messy : the 3 least messy pieces per group from ALL the data, as scored by eis_quality.py (lin-KK residual + jaggedness, worse of
        before/after), written to least_messy/.  Run eis_quality.py first.
Run:  /opt/miniconda3/bin/python paper_figures/eis_groups/eis_groups.py [--all | --least-messy]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent
MAR = OUT.parents[1] / "11.03.26_BIG_DATA_MARATHON"
sys.path.insert(0, str(MAR / "code"))
from samples import SAMPLES  # noqa: E402

GROUPS = {"ALONG": ["along_2", "along_3", "along_4"], "AGAINST": ["against_2", "against_3", "against_4"],       # n = 3 per type (2026-12-10)
          "PPy film": ["pure_ppy_2", "pure_ppy_4", "pure_ppy_5"], "Decell": ["decell_2", "decell_3", "decell_4"]}
MAIN = {x for v in GROUPS.values() for x in v}
ALL = "--all" in sys.argv
if ALL:
    GROUPS = {"ALONG": ["along", "along_2", "along_3", "along_4"], "AGAINST": ["against", "against_2", "against_3"],
              "PPy film": ["pure_ppy", "pure_ppy_2", "pure_ppy_3", "pure_ppy_4"], "Decell": ["decell", "decell_2", "decell_3", "decell_4"]}
    OUT = OUT / "all_eis_data"; OUT.mkdir(exist_ok=True)
LEAST = "--least-messy" in sys.argv
if LEAST:
    qp = pd.read_csv(OUT / "eis_quality_pieces.csv")
    GROUPS = {g: [s_ for s_ in sorted(qp[(qp.group == g) & qp.chosen]["sample"], key=lambda x: SAMPLES[x]["short"])] for g in GROUPS}
    OUT = OUT / "least_messy"; OUT.mkdir(exist_ok=True)
EXTRA_BEFORE = {}      # AGAINST 1 "no bottom clamp" sweep: different set-up, never drawn (Yitong 2026-12-02)
MARK = {"ALONG": "o", "AGAINST": "s", "PPy film": "^", "Decell": "D"}
SECOND_SWEEP = True        # Yitong 2026-12-02: use the 2nd after sweep wherever there is one (more relaxed); pieces with only one sweep keep it
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "lines.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})

d = pd.read_csv(MAR / "results/eis/eis_spectra.csv")


def spectrum(s, stage):
    if stage == "after" and SECOND_SWEEP and ((d["sample"] == s) & (d.stage == "after (2nd sweep)")).any():
        stage = "after (2nd sweep)"
    t = d[(d["sample"] == s) & (d.stage == stage)]
    assert len(t) == 67, (s, stage, len(t))
    return t


def has2(s):
    return ((d["sample"] == s) & (d.stage == "after (2nd sweep)")).any()


rows = []
PIECE_COL = {"1": "#9a6fb0", "2": "#1a1a19", "3": "#d62728", "4": "#257de0", "5": "#d28e05"}    # by piece number, so a piece keeps its colour with or without --all


def num(s):
    return SAMPLES[s]["short"].split("#")[-1] if "#" in SAMPLES[s]["short"] else "1"


def style(s, g, col):
    main = s in MAIN
    return dict(color=col, marker=MARK[g], ms=2.0, mew=0.4, mfc=col if main else "white", lw=0.7, ls="-" if main else (0, (3, 1.5)))


def lowC(t):
    lf = t[t.f_Hz <= 0.021]
    return float((1 / (2 * np.pi * lf.f_Hz * lf.Zim_ohm)).median())
for stage in ("before", "after"):
    fig, ax = plt.subplots(3, 4, figsize=(10, 6.6), gridspec_kw=dict(height_ratios=(1.15, 1, 1)))
    for c, (g, pieces) in enumerate(GROUPS.items()):
        an, am, ap = ax[:, c]
        for k, s in enumerate(pieces):
            t = spectrum(s, stage); col = PIECE_COL[num(s)]
            tag = (" (1 sweep)" if stage == "after" and SECOND_SWEEP and not has2(s) else "") + ("" if s in MAIN else "*")
            kw = dict(**style(s, g, col), label=f"{g} {num(s)}{tag}")
            an.plot(t.Zre_ohm / 1e3, t.Zim_ohm / 1e3, **kw)
            am.loglog(t.f_Hz, t.Z_ohm, **kw); ap.semilogx(t.f_Hz, t.negphase_deg, **kw)
            if stage == "before" and s in EXTRA_BEFORE:
                t2 = d[(d["sample"] == s) & (d.stage == EXTRA_BEFORE[s])]
                kw2 = dict(kw, ls=":", marker="x", label=f"{g} {num(s)} no bottom clamp*")
                an.plot(t2.Zre_ohm / 1e3, t2.Zim_ohm / 1e3, **kw2); am.loglog(t2.f_Hz, t2.Z_ohm, **kw2); ap.semilogx(t2.f_Hz, t2.negphase_deg, **kw2)
            rows.append(dict(stage=stage if not (stage == "after" and SECOND_SWEEP and has2(s)) else "after (2nd sweep)", group=g, piece=SAMPLES[s]["short"], Zre_50kHz_ohm=t.Zre_ohm.iloc[0],
                             Z_1Hz_ohm=t.iloc[(t.f_Hz - 1).abs().argmin()].Z_ohm, Z_10mHz_ohm=t.Z_ohm.iloc[-1], max_negphase_deg=t.negphase_deg.max(), C_lowf_mF=1e3 * lowC(t), in_main_set=s in MAIN))
        # every panel autoscaled on its own data (Yitong 2026-12-02); Nyquist x starts at 0 so the series resistance reads off the axis
        an.set_xlim(left=0); an.set(xlabel="Z′ (kΩ)", title=g)
        for a in (am, ap): a.set_xlim(5e-3, 1e5)
        ap.set_xlabel("Frequency (Hz)")
        for a in (an, am, ap):
            a.axhline(0, color="0.75", lw=0.5, zorder=0)
        an.legend(frameon=False, loc="upper left", handlelength=1.6, labelspacing=0.25, fontsize=6.5 if not ALL else 5.5)
        if c == 0:
            an.set_ylabel("−Z″ (kΩ)"); am.set_ylabel("|Z| (Ω)"); ap.set_ylabel("−Phase (°)")
    word = "BEFORE actuation" if stage == "before" else "AFTER actuation (1st sweep, 300 s open-circuit rest first)" if not SECOND_SWEEP else "AFTER actuation (2nd sweep where one exists, else the only sweep)"
    extra = ("\nALL marathon EIS: * dashed / open markers = pieces outside the main set (round 1, decell 1, PPy 3)" if ALL else
             "\n3 least messy pieces per group (Kramers-Kronig residual + jaggedness); * dashed / open = outside the main set (round 1, decell 1, PPy 3)" if LEAST else "")
    fig.suptitle(f"EIS {word}, 50 kHz → 10 mHz, raw Ω\n(every panel on its own axis range: compare shapes, read values off the axes){extra}", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92 if (ALL or LEAST) else 0.94))
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"eis_groups_{stage}.{ext}")
    plt.close(fig)

tab = pd.DataFrame(rows).round(2)

# paired before -> after, one line per piece
fig, ax = plt.subplots(1, 3, figsize=(9.5, 3.4))
gx = {g: k for k, g in enumerate(GROUPS)}
for g, pieces in GROUPS.items():
    for k, s in enumerate(pieces):
        b = tab[(tab.piece == SAMPLES[s]["short"]) & (tab.stage == "before")].iloc[0]; a_ = tab[(tab.piece == SAMPLES[s]["short"]) & (tab.stage != "before")].iloc[0]
        x0 = 3 * gx[g] + (k - (len(pieces) - 1) / 2) * 0.28
        st = style(s, g, PIECE_COL[num(s)]); st["ms"] = 3.5
        for a, v0, v1 in ((ax[0], b.Zre_50kHz_ohm, a_.Zre_50kHz_ohm), (ax[1], b.C_lowf_mF, a_.C_lowf_mF)):
            a.plot([x0, x0 + 1.2], [v0, v1], **st)
        ax[2].plot([x0 + 0.6], [a_.Zre_50kHz_ohm / b.Zre_50kHz_ohm], **dict(st, ls="none"))
        ax[2].plot([x0 + 0.6], [a_.C_lowf_mF / b.C_lowf_mF], **dict(st, ls="none", marker="x", mec=st["color"]))
for a, yl, t in ((ax[0], "Z′ at 50 kHz (Ω)", "Series resistance, before → after"), (ax[1], "C at 10-20 mHz (mF)", "Low-frequency capacitance, before → after"),
                 (ax[2], "after / before", "Ratio: R (marker) and C (×)")):
    a.set_yscale("log"); a.set(ylabel=yl, title=t); a.set_xticks([3 * k + 0.6 for k in range(len(GROUPS))], list(GROUPS), fontsize=7)
    a.tick_params(axis="x", top=False)
ax[2].axhline(1, color="0.6", lw=0.6)
for k in range(len(GROUPS)):
    for a in ax[:2]: a.text(3 * k, a.get_ylim()[0], "before", fontsize=5.5, color="0.5", ha="center", va="bottom"); a.text(3 * k + 1.2, a.get_ylim()[0], "after", fontsize=5.5, color="0.5", ha="center", va="bottom")
fig.suptitle("EIS before → after actuation, per piece (colour = piece number" + ("; dashed / open = outside the main set)" if (ALL or LEAST) else ")") + "; after = 2nd sweep where one exists", fontsize=8.5)
fig.tight_layout(rect=(0, 0, 1, 0.93))
for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"eis_groups_paired.{ext}")
plt.close(fig)

tab.to_csv(OUT / "eis_groups_summary.csv", index=False)
print(tab.to_string(index=False))
