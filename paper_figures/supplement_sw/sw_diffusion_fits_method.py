"""Companion to sw_diffusion_fits: WHERE the fitted curves come from, walked through on one piece (default ALONG 2, LENGTH run).
  top     the whole square-wave sequence (5 -> 1500 s holds) after the CVs; the highlighted block is the one shown below
  middle  that block (100 s holds): potential and strain; every -1 V hold (grey) is fitted on its own with
          y(t) = d0 + s t + A * slab(t; tau)   (d0 offset, s t slow creep, A amplitude, slab = Fickian uptake, tau = L^2 / (pi^2 D))
  right   one hold zoomed: data, full fit, the creep baseline d0 + s t, the amplitude A and t = tau marked
  bottom  every constrained -1 V hold of this piece, (y - d0 - s t) / A against t / tau  (= main figure, left panel)
          and tau against hold time for this piece (= main figure, middle panel; group mean +- SD there)
Same fits as marathon_pipeline v2 (results/<piece>/<mode>_res.pkl "fits"), constrained = R2 >= 0.8 and tau <= hold.
Outputs sw_diffusion_fits_method.{png,pdf,svg}.  Run: /opt/miniconda3/bin/python paper_figures/supplement_sw/sw_diffusion_fits_method.py [piece] [LENGTH|FORCE]"""
from pathlib import Path
import sys, pickle, numpy as np, matplotlib, matplotlib.ticker as mt
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; ROOT = OUT.parents[1] / "11.03.26_BIG_DATA_MARATHON"; SRC = ROOT / "results"
sys.path.insert(0, str(ROOT / "code"))
from marathon_pipeline import slab
PIECE = sys.argv[1] if len(sys.argv) > 1 else "along_2"; MODE = sys.argv[2] if len(sys.argv) > 2 else "LENGTH"; SHOW_HOLD = 100
COL = {"along": "#2a6fbb", "against": "#d9622b", "pure_ppy": "#3b3b3b"}[PIECE.rsplit("_", 1)[0]]
NAME = {"along": "ALONG", "against": "AGAINST", "pure_ppy": "PPy"}[PIECE.rsplit("_", 1)[0]] + " " + PIECE.split("_")[-1]
HOLDS = [5, 10, 20, 50, 100, 200, 1500]; HC = plt.get_cmap("viridis")
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 5.5, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2, "lines.linewidth": 0.7, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600,
    "axes.grid": False, "axes.edgecolor": "k", "axes.spines.top": True, "axes.spines.right": True})
snap = lambda h: min(HOLDS, key=lambda x: abs(np.log(h / x)))
hcol = lambda h: HC(0.9 * HOLDS.index(h) / (len(HOLDS) - 1))

r = pickle.load(open(SRC / PIECE / f"{MODE}_res.pkl", "rb")); nm = float(r["meta"]["norm"]); UN = "Strain (%)" if MODE == "LENGTH" else "Stress (kPa)"
MA = [b for b in r["blocks"] if b["kind"] == "MA"]; B = [b for b in MA if abs(b["half_s"] - SHOW_HOLD) < 1][0]; k = B["k"]; c = r["closed"][k]

fig = plt.figure(figsize=(6.6, 5.85)); W, H = fig.get_size_inches()
ax_ = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])

# ---- top: whole square-wave sequence
t0, t1 = MA[0]["t"][0] - 20, MA[-1]["t"][-1] + 20          # block "t" is absolute potentiostat time, "x" is time in block
aE = ax_(0.55, 4.87, 5.85, 0.32); aY = ax_(0.55, 4.05, 5.85, 0.78)
for b in MA:
    aE.plot(b["t"], b["E"], color="k", lw=0.4)
    for a_ in (aE, aY): a_.axvspan(b["t"][0], b["t"][-1], color="#fff3c4" if b["k"] == k else "white", lw=0, zorder=0)
    if b["half_s"] >= 50: aE.text((b["t"][0] + b["t"][-1]) / 2, 1.45, f"{b['half_s']:g} s", ha="center", va="bottom", fontsize=5.5, color="k" if b["k"] == k else "0.4", fontweight="bold" if b["k"] == k else "normal")
fast = [b for b in MA if b["half_s"] < 50]; aE.text((fast[0]["t"][0] + fast[-1]["t"][-1]) / 2, 1.45, "5–20 s", ha="center", va="bottom", fontsize=5.5, color="0.4")
m = (r["t_sc"] >= t0) & (r["t_sc"] <= t1); ysc = r["y_sc"][m] * nm; aY.plot(r["t_sc"][m], ysc - np.nanmedian(ysc), color=COL, lw=0.4)
aE.set(xlim=(t0, t1), ylim=(-1.4, 1.4), yticks=[-1, 1], ylabel="E (V)"); plt.setp(aE.get_xticklabels(), visible=False)
aY.set(xlim=(t0, t1), xlabel="Time in run (s)", ylabel=UN.replace(" (", "\n("))
aE.text(0, 1.75, f"{NAME}: the square-wave part of the run (hold time per half period above each block; highlighted = block below)", transform=aE.transAxes, fontsize=6.5)

# ---- middle: one block, with the fits
aE2 = ax_(0.55, 3.27, 3.55, 0.3); aB = ax_(0.55, 2.25, 3.55, 0.99)
off = None
for e, sg in zip(B["edges"], B["sign"]):
    aB.axvspan(e, e + B["half_s"], color="white" if sg > 0 else "#e6e6e6", lw=0, zorder=0); aE2.axvspan(e, e + B["half_s"], color="white" if sg > 0 else "#e6e6e6", lw=0, zorder=0)
aE2.plot(B["x"], B["E"], color="k", lw=0.5); aE2.set(xlim=(0, c["t"][-1]), ylim=(-1.4, 1.4), yticks=[-1, 1], ylabel="E (V)"); plt.setp(aE2.get_xticklabels(), visible=False)
aB.plot(c["t"], c["yraw"] * nm, color=COL, lw=0.7, label="measured")
steps = sorted(n for (kk, n) in r["fits"] if kk == k)
for n in steps:
    f = r["fits"][(k, n)]; a0 = B["edges"][n]; o = f["y"][0] - np.interp(a0 + f["t"][0], c["t"], c["yraw"])          # fit is on the absolute signal; shift onto the plotted trace
    tt = np.linspace(0, f["t"][-1], 300); aB.plot(a0 + tt, (f["p"][0] + f["p"][1] * tt + f["p"][2] * slab(tt, f["p"][3]) - o) * nm, color="k", ls="--", lw=0.8, label="slab fit" if n == steps[0] else None)
    aB.text(a0 + B["half_s"] / 2, 0.04, f"τ = {1 / (np.pi ** 2 * f['p'][3]):.0f} s", transform=aB.get_xaxis_transform(), ha="center", fontsize=5.5)
aB.set(xlim=(0, c["t"][-1]), xlabel="Time in block (s)", ylabel=UN.replace(" (", "\n(")); aB.legend(frameon=False, loc="upper right", fontsize=5.5, handlelength=1.8)
aE2.text(0, 1.18, f"{SHOW_HOLD:g} s holds: each −1 V hold (grey) is fitted separately", transform=aE2.transAxes, fontsize=6.5)

# ---- right: one hold zoomed with the decomposition
n = steps[0]; f = r["fits"][(k, n)]; d0, s, A, kk = f["p"]; tau = 1 / (np.pi ** 2 * kk); tt = np.linspace(0, f["t"][-1], 400)
aZ = ax_(4.72, 2.25, 1.68, 1.32)
aZ.plot(f["t"], (f["y"] - d0) * nm, color=COL, lw=0.9, label="measured")
aZ.plot(tt, (s * tt + A * slab(tt, kk)) * nm, color="k", ls="--", lw=0.8, label="fit: d0 + s·t + A·slab(t; τ)")
aZ.plot(tt, s * tt * nm, color="0.5", ls=":", lw=0.8, label="creep baseline d0 + s·t")
yt = (s * tau + A * slab(np.array([tau]), kk)[0]) * nm; aZ.plot([tau, tau], [0, yt], color="0.3", lw=0.5); aZ.plot(tau, yt, "o", color="k", ms=2.5)
aZ.text(tau + 2, yt - 0.12 * A * nm, "t = τ\n(70 % of A)", fontsize=5.5, va="bottom")
xe = f["t"][-1] * 0.6; aZ.annotate("", xy=(xe, (s * xe + A) * nm), xytext=(xe, s * xe * nm), arrowprops=dict(arrowstyle="<->", lw=0.6, color="0.3", shrinkA=0, shrinkB=0))
aZ.text(xe * 1.03, (s * xe + A / 2) * nm, "A", ha="left", va="center", fontsize=6.5)
aZ.set(xlim=(0, f["t"][-1]), ylim=(1.3 * A * nm if A * nm < 0 else -0.25 * A * nm, -0.75 * A * nm if A * nm < 0 else 1.3 * A * nm), xlabel="Time after the −1 V step (s)", ylabel=f"Δ {UN[0].lower() + UN[1:]}"); aZ.legend(frameon=False, loc="upper right", fontsize=5, handlelength=1.8, borderaxespad=0.1)
aZ.text(0, 1.06, "One hold, zoomed", transform=aZ.transAxes, fontsize=6.5)

# ---- bottom: normalised collapse + tau vs hold, this piece only
aN = ax_(0.55, 0.62, 2.6, 1.0); aT = ax_(3.8, 0.62, 2.6, 1.0)
taus = {}
for (kk_, n_), f in r["fits"].items():
    if not f["ok"]: continue
    h = snap(f["hold"]); ta = 1 / (np.pi ** 2 * f["p"][3]); taus.setdefault(h, []).append(ta); x = f["t"] / ta; mk = x <= 4
    aN.plot(x[mk], ((f["y"] - f["p"][0] - f["p"][1] * f["t"]) / abs(f["p"][2]))[mk], color=hcol(h), lw=0.6, alpha=0.8)
SG = np.sign(np.median([f["p"][2] for f in r["fits"].values() if f["ok"]]))
xx = np.linspace(0, 4, 300); aN.plot(xx, SG * slab(xx, 1 / np.pi ** 2), color="k", ls="--", lw=0.9)
for h in taus: aN.plot([], [], color=hcol(h), lw=1, label=f"{h:g} s")
aN.legend(frameon=False, title="hold", title_fontsize=5.5, loc="lower right" if SG > 0 else "upper right", ncol=2, fontsize=5, handlelength=1.2, columnspacing=0.8, labelspacing=0.1, borderaxespad=0.1)
aN.set(xlim=(0, 4), ylim=(-0.2, 1.3) if SG > 0 else (-1.3, 0.2), xlabel="t / τ", ylabel="(y − d0 − s·t) / |A|")
aN.text(0, 1.06, "Remove creep, divide by |A|, rescale time by τ  → main figure, left", transform=aN.transAxes, fontsize=6.5)
hs = sorted(taus); aT.plot([20, 1500], [20, 1500], color="0.7", ls="--", lw=0.6)
for h in hs: aT.plot([h] * len(taus[h]), taus[h], "o", color=hcol(h), ms=2.8, mec="none", alpha=0.85)
aT.plot(hs, [np.median(taus[h]) for h in hs], color=COL, lw=0.8)
aT.set(xscale="log", yscale="log", xlim=(14, 2200), ylim=(5, 300), xlabel="Hold time (s)", ylabel="Fitted τ (s)")
for a in (aT.xaxis, aT.yaxis): a.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
aT.text(0, 1.06, "One τ per hold (dots), median per hold time  → main figure, middle", transform=aT.transAxes, fontsize=6.5)
aT.text(25, 30, "τ = hold", fontsize=5.5, color="0.5", rotation=24)
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"sw_diffusion_fits_method{'' if (PIECE, MODE) == ('along_2', 'LENGTH') else f'_{PIECE}_{MODE}'}.{e}", bbox_inches="tight")
print("ok", NAME, MODE, {h: np.round(v, 1) for h, v in taus.items()})
