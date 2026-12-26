"""EIS parameter summary for the paper: four panels, PPy / ALONG / AGAINST on linear axes, decell added in a log-scale inset (top right).
a  Rs before actuation = Z' at 50 kHz (model-free; the same number as eis_rs_before_after), dashed = mean of the two bare-Pt controls (11.25, 12.04).
b  Rs after actuation (1st after-sweep), same definition, dashed = Pt mean after.
c  Rct before actuation (Madden + Rct circuit, all-points fit).
d  sigma_W = R_D / sqrt(tau_D), Warburg coefficient (before; Madden + Rct fit).  Inset = text box: decell's diffusion element is not resolved (R_D, tau at the fit bounds).
n = 3: ALONG 2-4, AGAINST 2-4, decell 2-4, PPy 1/4/5 throughout (PPy 2's R_D/tau sit at the fit bounds, as in tau_vs_thickness; Yitong 2026-12-16).
Box = quartiles, line = median, whiskers = range, dots = pieces.
Run: /opt/miniconda3/bin/python paper_figures/eis_params_summary.py"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; RES = OUT.parent / "11.03.26_BIG_DATA_MARATHON/results"
G3 = {"PPy": ["pure_ppy", "pure_ppy_4", "pure_ppy_5"], "ALONG": ["along_2", "along_3", "along_4"], "AGAINST": ["against_2", "against_3", "against_4"]}
DEC = ["decell_2", "decell_3", "decell_4"]
GCOL = {"PPy": "#3b3b3b", "ALONG": "#2a6fbb", "AGAINST": "#d9622b", "Decell": "#16a07a"}; PTC = "#8a6bb0"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6,
    "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "ytick.right": True, "xtick.major.size": 0, "ytick.major.size": 2.5, "ytick.minor.size": 1.3,
    "ytick.major.width": 0.6, "ytick.major.pad": 2, "axes.labelpad": 2, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
SP = pd.read_csv(RES / "eis/eis_spectra.csv"); PA = pd.read_csv(RES / "eis/platinum_spectra_all.csv")
E = pd.read_csv(RES / "eis_madden/all_before_params.csv"); E = E[E.fit_on == "all"].set_index("piece")
SP["C_mF"] = 1e3 / (2 * np.pi * SP.f_Hz * SP.Zim_ohm.abs())
def c10(s): d = SP[(SP["sample"] == s) & (SP.stage == "before")].sort_values("f_Hz"); return np.median(d.C_mF.values[:2])   # 10 mHz point + its neighbour (3-pt median at the end of the sweep)
def z50(s, st): d = SP[(SP["sample"] == s) & (SP.stage == st)]; return d.loc[d.f_Hz.idxmax(), "Zre_ohm"]
PT = {st: np.mean([g[g.stage == st].sort_values("f_Hz").Zre_ohm.iloc[-1] for _, g in PA.groupby("pt")]) for st in ("before", "after")}
PAN = [("R$_s$ before (Ω)", lambda s: z50(s, "before"), PT["before"], True, G3),
       ("R$_s$ after (Ω)", lambda s: z50(s, "after"), PT["after"], True, G3),
       ("R$_{ct}$ (Ω)", lambda s: E.loc[s, "Rct_ohm"], None, True, G3),
       ("σ$_W$ = R$_D$/√τ$_D$ (Ω s$^{-1/2}$)", lambda s: E.loc[s, "R_D_ohm"] / np.sqrt(E.loc[s, "tau_D_s"]), None, False, G3)]
def box(a, j, v, c, w=0.56, ms=2.2):
    lo, q1, md, q3, hi = np.percentile(v, [0, 25, 50, 75, 100])
    a.add_patch(plt.Rectangle((j - w / 2, q1), w, max(q3 - q1, 1e-12), facecolor=c, alpha=0.22, edgecolor=c, lw=0.5)); a.plot([j - w / 2, j + w / 2], [md, md], color=c, lw=1.0)
    a.plot([j, j], [lo, q1], color=c, lw=0.5); a.plot([j, j], [q3, hi], color=c, lw=0.5); a.plot([j] * len(v), v, "o", ms=ms, mfc="white", mec=c, mew=0.6, zorder=3)
rows = []
f = plt.figure(figsize=(7.1, 1.9)); W, H = f.get_size_inches()
for i, (lab, get, pt, inset, groups) in enumerate(PAN):
    a = f.add_axes([(0.47 + 1.72 * i) / W, 0.32 / H, 1.18 / W, 1.35 / H]); vmax = 0
    for j, (g, ss) in enumerate(groups.items()):
        v = np.array([get(s) for s in ss]); box(a, j, v, GCOL[g]); vmax = max(vmax, v.max())
        rows += [dict(panel=lab, group=g, piece=s, value=x) for s, x in zip(ss, v)]
    if pt is not None: a.axhline(pt, color=PTC, lw=0.7, ls="--", zorder=1)
    top = (vmax if inset in (False, "all") else vmax / 0.52) * 1.08                      # head-room so the inset sits above the boxes
    if lab.startswith("R$_s$ after"): top = vmax * 1.1   # tighter range so the gap to the Pt line reads (Yitong 2026-12-16); the PPy whisker sits left of the inset
    a.set_ylim(0, top); a.set_xticks(range(len(groups))); a.set_xticklabels(list(groups), rotation=35, ha="right"); a.set_xlim(-0.6, len(groups) - 0.4); a.set_title(lab, pad=3)
    if pt is not None: a.text(-0.5, pt, "Pt", color=PTC, fontsize=5.5, va="bottom", ha="left")
    if inset is True:
        b = a.inset_axes([0.47, 0.55, 0.5, 0.42]); allg = {**groups, "Decell": DEC}
        for j, (g, ss) in enumerate(allg.items()):
            v = np.array([get(s) for s in ss]); box(b, j, v, GCOL[g], w=0.6, ms=1.6)
            if g == "Decell": rows += [dict(panel=lab, group=g, piece=s, value=x) for s, x in zip(ss, v)]
        if pt is not None: b.axhline(pt, color=PTC, lw=0.5, ls="--", zorder=1)
        b.set_yscale("log"); b.set_xlim(-0.6, 3.6); b.set_xticks([]); b.tick_params(labelsize=5, length=1.5, pad=1); b.minorticks_off()
        for sp in b.spines.values(): sp.set_linewidth(0.5)
        av = [get(x) for ss in allg.values() for x in ss] + ([pt] if pt is not None else [])
        b.set_ylim(min(av) / 2.2, max(av) * 1.6)
    elif inset is False:   # no decell Warburg element: say so in a matching inset box
        b = a.inset_axes([0.3, 0.66, 0.67, 0.31]); b.set_xticks([]); b.set_yticks([])
        for sp in b.spines.values(): sp.set_linewidth(0.5)
        b.text(0.5, 0.5, "No resolved\nWarburg element\nfor decell", color=GCOL["Decell"], fontsize=5.2, linespacing=1.15, ha="center", va="center", transform=b.transAxes)
        a.set_ylim(0, vmax / 0.62 * 1.05)
    f.text((0.08 + 1.72 * i) / W, 1.8 / H, "abcd"[i], fontsize=8, fontweight="bold")
for e in ("png", "pdf", "svg"): f.savefig(OUT / f"eis_params_summary.{e}", bbox_inches="tight")
R = pd.DataFrame(rows); R.to_csv(OUT / "eis_params_summary_data.csv", index=False, float_format="%.4g")
print(R.groupby(["panel", "group"], sort=False).value.agg(["median", "min", "max"]).round(1).to_string()); print("Pt", {k: round(v, 1) for k, v in PT.items()})
