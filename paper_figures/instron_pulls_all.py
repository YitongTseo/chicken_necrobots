"""Pull-to-failure stress-strain, every panel on the same x and y axes (Yitong 2026-12-03): PPy-infused ALONG and AGAINST before / after actuation, and
unactuated raw decell ALONG / AGAINST (no actuated AGAINST decell was tested; every actuated decell is ALONG and is not drawn here).
Group colours as in every paper figure (ALONG #2a6fbb, AGAINST #d9622b, Decell #16a07a); every piece in its group colour, NO per-piece labels or legends
(rule from Yitong).  Solid = completed the 20 cycles to 300 mN first; dashed = broke before (drawn as 0.5 % strain-bin means).
Pieces (2026-12-10): the mechanics piece set (mechanics_pieces.csv): ALONG before #0 (10.14) #1 #4, after #1 #2 #4; AGAINST before #1 + 12.16a/b (unpaired, 2026-12-16), after #1 #3 #4 (all first-ramp breaks, AGAINST 4 = 12.04);
decell ALONG = the three strips marked GOOD; decell AGAINST = 195103, 195944 (first ramp), 200323 (broke on its 4th load: final ramp drawn).
Reduction (marathon code/instron_analysis.py, instron_decell.py): stress = load / (W T), load zeroed at the pull start; strain = crosshead extension / taut length,
counted from 2 % of the maximum stress; each curve ends once the stress stays below 20 % of its maximum.
Layout: ALONG row (decell, before, after actuation) over AGAINST row (same).
Outputs instron_pulls_all.{png,pdf,svg}.  Run: /opt/miniconda3/bin/python paper_figures/instron_pulls_all.py"""
from pathlib import Path
import pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; SRC = OUT.parent / "11.03.26_BIG_DATA_MARATHON/results/instron"
GC = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "Decell": "#16a07a"}; XMAX, YMAX = 130, 11
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "axes.linewidth": 0.6, "lines.linewidth": 0.9, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.3, "ytick.minor.size": 1.3, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
C = pickle.load(open(SRC / "instron_curves.pkl", "rb")); T = pd.read_csv(SRC / "instron_table.csv").set_index(["sample", "state"])
DC = pickle.load(open(SRC / "decell_curves.pkl", "rb")); DT = pd.read_csv(SRC / "decell_table.csv").set_index(["sample", "state"])
DROP = {"along_3", "against_2"}      # mechanics piece set (mechanics_pieces.csv, Yitong 2026-12-03): ALONG 3 and AGAINST 2 out in both states
A0 = pickle.load(open(SRC / "along_0_1014.pkl", "rb"))     # ALONG #0 (10.14, before actuation, 20 cycles): in the piece set
def tissue(base, n, st):
    out = [(pd.DataFrame(dict(strain=A0["x"] / 100, stress_corr_kPa=A0["y"] * 1e3)), 20)] if (base, st) == ("along", "unactuated") else []
    for i in range(1, n + 1):
        s = base if i == 1 else f"{base}_{i}"
        if (s, st) in C and s not in DROP: out.append((C[(s, st)]["pull"], int(T.loc[(s, st)].n_cycles)))
    if (base, st) == ("against", "unactuated"):          # 2026-12-16: two unpaired 12.16 unactuated AGAINST strips (first-ramp breaks)
        out += [(C[(s, st)]["pull"], int(T.loc[(s, st)].n_cycles)) for s in ("against_1216a", "against_1216b") if (s, st) in C]
    return out
dec = lambda st: [(DC[(s, st_)], int(DT.loc[(s, st_)].n_cycles)) for (s, st_) in DT.index if st_ == st]
PANELS = [("Decell", "ALONG", "Decell ALONG", dec("unactuated ALONG")), ("ALONG", "ALONG", "ALONG, before actuation", tissue("along", 4, "unactuated")), ("ALONG", "ALONG", "ALONG, after actuation", tissue("along", 4, "actuated")),
          ("Decell", "AGAINST", "Decell AGAINST", dec("unactuated AGAINST")), ("AGAINST", "AGAINST", "AGAINST, before actuation", tissue("against", 4, "unactuated")), ("AGAINST", "AGAINST", "AGAINST, after actuation", tissue("against", 4, "actuated"))]
# layout (Yitong 2026-12-03): one row per orientation (ALONG top, AGAINST bottom), each row decell -> PPy-tissue before -> after actuation
fig = plt.figure(figsize=(0.45 + 1.6 * 3, 1.75 * 2 + 0.05)); W, H = fig.get_size_inches(); ax0 = None
for k, P in enumerate(PANELS):
    r, c = divmod(k, 3)
    if P is None: continue
    g, orient, title, curves = P
    a = fig.add_axes([(0.36 + 1.6 * c) / W, (0.28 + 1.75 * (1 - r)) / H, 1.46 / W, 1.28 / H], sharex=ax0, sharey=ax0); ax0 = ax0 or a
    for p, ncyc in curves:
        x, y = p.strain.to_numpy() * 100, p.stress_corr_kPa.to_numpy() / 1e3
        if ncyc < 20: b = np.floor(x / 0.5); x, y = (pd.Series(v).groupby(b).mean().to_numpy() for v in (x, y))
        a.plot(x, y, color=GC[g], ls=(0, (3, 1.5)) if ncyc < 20 else "-", alpha=0.9)
    a.set_title(title, pad=3)
    first = c == 0 or PANELS[k - 1] is None
    if first: a.set_ylabel("Stress (MPa)")
    else: plt.setp(a.get_yticklabels(), visible=False)
    if r == 1 or (k + 3 < len(PANELS) and PANELS[k + 3] is None): a.set_xlabel("Strain (%)")
    else: plt.setp(a.get_xticklabels(), visible=False)
    print(f"{title:28s} n = {len(curves)}")
ax0.set_xlim(0, XMAX); ax0.set_ylim(0, YMAX); ax0.xaxis.set_major_locator(plt.MultipleLocator(40)); ax0.xaxis.set_minor_locator(plt.MultipleLocator(20)); ax0.yaxis.set_major_locator(plt.MultipleLocator(2)); ax0.yaxis.set_minor_locator(plt.MultipleLocator(1))
for e in ("pdf", "svg", "png"): fig.savefig(OUT / f"instron_pulls_all.{e}")
