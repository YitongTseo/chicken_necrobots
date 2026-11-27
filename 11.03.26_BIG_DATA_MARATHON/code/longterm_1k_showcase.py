"""One presentation figure for the two 1000-cycle endurance runs (ALONG #3 11.14 and ALONG #4 11.16, +0.7 / -0.7 V, 20 s per
phase, LENGTH), both runs in the ALONG blue of every other figure (ALONG #4 solid, ALONG #3 dashed / lighter) and overlaid:
  (a) the raw lever signal of both whole 11.2 h runs, % of L0 relative to each run's own first 20 s
  (b) retention of the two runs POOLED: swing as % of each run's initial (cycles 2-26 = 100 %), one line per 25-cycle bin =
      mean over the 50 cycles of both runs, error bar = sd of those 50 cycles
  (c)-(e) raw lever signal for ten consecutive cycles at the start, middle and end, both runs on the same axes, aligned at the
          +0.7 V edge, zeroed at the window start, % strain
Output: results/along_1000cycle_comparison/showcase.png (+ .pdf), showcase_pooled_retention.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS
BLUE = "#2a78d6"; RUNS = ["along_4", "along_3"]; LS = {"along_4": "-", "along_3": (0, (3, 1.6))}; AL = {"along_4": 1.0, "along_3": 0.6}
OUT = RESULTS / "along_1000cycle_comparison"; BIN = 25; REF = (2, 26); NCYC = 10
WINDOWS = [(2, f"start, cycles 2-{1 + NCYC}"), (496, f"middle, cycles 496-{495 + NCYC}"), (991, f"end, cycles 991-{990 + NCYC}")]
plt.rcParams.update({"figure.dpi": 130, "font.size": 9.5, "axes.grid": True, "grid.color": "#e6e5de", "axes.spines.top": False, "axes.spines.right": False})
D = {}
for sid in RUNS:
    S = SAMPLES[sid]; n = S["short"].split("#")[-1].strip(); folder = RESULTS / f"{sid}_1000cycle"
    d = pd.read_csv(folder / f"along{n}_1000cycle_per_cycle.csv"); z = np.load(folder / f"along{n}_1000cycle_scope.npz"); L = S["L0_mm"] * 1000
    d["strain"] = d.swing_um / L * 100; ref = d.strain[(d.cycle >= REF[0]) & (d.cycle <= REF[1])].mean(); d["pct"] = d.strain / ref * 100
    clip = d[d.ce_clip_frac > 0]; k_clip = int(clip.cycle.iloc[0]) if len(clip) else None
    D[sid] = dict(d=d, z=z, L=L, ref=ref, k_clip=k_clip, name=f"ALONG #{n} ({S['date'][5:]})", dims=f"{S['L0_mm']} x {S['W_mm']} x {S['T_mm']} mm", last=d.strain.iloc[-BIN:].mean() / ref * 100)
# pooled retention
P = pd.concat([R["d"][R["d"].cycle >= 2][["cycle", "pct"]].assign(run=R["name"]) for R in D.values()]); P["bin"] = (P.cycle - 2) // BIN
B = P.groupby("bin").agg(cycle_lo=("cycle", "min"), cycle_hi=("cycle", "max"), cycle_mid=("cycle", "mean"), n=("pct", "size"), pct_mean=("pct", "mean"), pct_sd=("pct", "std")).reset_index(drop=True)
B.to_csv(OUT / "showcase_pooled_retention.csv", index=False)
fig = plt.figure(figsize=(16, 14)); G = fig.add_gridspec(3, 3, height_ratios=[1.15, 1.0, 1.0], hspace=0.38, wspace=0.22)
aA = fig.add_subplot(G[0, :]); aB = fig.add_subplot(G[1, :]); aW = [fig.add_subplot(G[2, j]) for j in range(3)]
for sid, R in D.items():
    z = R["z"]; t, y = z["t"], z["y"]; m = t <= z["edges"][-1] + 40
    aA.plot(t[m] / 3600, y[m] / R["L"] * 100, lw=0.35, color=BLUE, alpha=0.9 if sid == "along_4" else 0.45, label=f"{R['name']}, {R['dims']}: initial swing {R['ref']:.3f} % of L0, final {R['last']:.0f} % of initial")
    if R["k_clip"]:
        tc = R["d"].t_mid_h.iloc[R["k_clip"] - 1]; aA.axvline(tc, color=BLUE, ls=":", lw=1); aA.text(tc + 0.08, 0.95, f"{R['name']}: counter electrode at its\n+10 V limit from cycle {R['k_clip']}", fontsize=8, color=BLUE, va="top")
        aB.axvline(R["k_clip"], color=BLUE, ls=":", lw=1); aB.text(R["k_clip"] + 8, 8, f"{R['name']}: CE at +10 V\nfrom cycle {R['k_clip']}", fontsize=8, color=BLUE, va="bottom")
aA.set_xlim(0, 11.5); aA.set_ylim(-0.5, 1.0); aA.set_xlabel("hours since the start (1000 cycles = 11.2 h)"); aA.set_ylabel("length, % of L0 (relative to each run's first 20 s)")
aA.set_title("(a) raw lever signal of both whole runs, nothing removed: the 40 s actuation ripple rides on each piece's slow creep (ALONG #4 darker, ALONG #3 lighter)", loc="left", fontsize=10.5); leg = aA.legend(fontsize=8.5, loc="upper left")
for l in leg.get_lines(): l.set_linewidth(2.5)
aB.errorbar(B.cycle_mid, B.pct_mean, B.pct_sd, color=BLUE, marker="o", ms=5, lw=1.8, capsize=3, elinewidth=1, label=f"both runs pooled: mean of the {2 * BIN} cycles in each {BIN}-cycle bin, error bar = their sd")
aB.axhline(100, color="k", lw=0.7); aB.set_ylim(0, 130); aB.set_xlim(0, 1000); aB.set_xlabel("cycle"); aB.set_ylabel("swing, % of initial\n(cycles 2-26 of each run = 100 %)")
aB.set_title(f"(b) retention, the two runs pooled: final bin {B.pct_mean.iloc[-1]:.0f} ± {B.pct_sd.iloc[-1]:.0f} % of initial", loc="left", fontsize=10.5); aB.legend(fontsize=8.5, loc="lower left")
for a, (k1, lab) in zip(aW, WINDOWS):
    for sid, R in D.items():
        z = R["z"]; ts, ys, ed = z["t"], z["y"], z["edges"]; a_, b_ = ed[k1 - 1], ed[k1 - 1 + NCYC]
        m = (ts >= a_) & (ts < b_); tt = ts[m] - a_; yy = ys[m] / R["L"] * 100; yy = yy - np.polyval(np.polyfit(tt, yy, 1), tt); yy -= yy[tt < 1.5].mean()   # linear creep over the window removed, zeroed at the start
        a.plot(tt, yy, color=BLUE, lw=1.1, ls=LS[sid], alpha=AL[sid], label=f"{R['name']}: {R['d'].strain.iloc[k1-1:k1-1+NCYC].mean():.3f} % swing")
    ed = D["along_4"]["z"]["edges"]; a_ = ed[k1 - 1]
    for k in range(k1 - 1, k1 - 1 + NCYC):
        e0, e1 = ed[k] - a_, ed[k + 1] - a_; a.axvspan(e0, (e0 + e1) / 2, color="#f6e7c8", alpha=0.55, lw=0); a.axvspan((e0 + e1) / 2, e1, color="#cfe9e2", alpha=0.55, lw=0)
    a.set_xlim(0, ed[k1 - 1 + NCYC] - a_); a.set_ylim(-0.03, 0.09); a.set_xlabel("s from the window start"); a.set_title(f"({'cde'[aW.index(a)]}) raw lever signal, {lab}", loc="left", fontsize=10.5); a.legend(fontsize=8, loc="upper right")
    if a is aW[0]: a.set_ylabel("length (% of L0, linear creep over the\nwindow removed, zeroed at the start)"); a.text(0.01, 0.03, "sand = +0.7 V, teal = -0.7 V, 20 s each", transform=a.transAxes, fontsize=8, color="0.35")
fig.suptitle("Two 1000-cycle endurance runs overlaid: ALONG #3 (11.14) and ALONG #4 (11.16), square wave ±0.7 V, 20 s per phase, 11.2 h each, length on the Aurora lever", fontsize=12, y=0.965)
fig.savefig(OUT / "showcase.png", dpi=160, bbox_inches="tight"); fig.savefig(OUT / "showcase.pdf", bbox_inches="tight"); print("wrote", OUT / "showcase.png"); print(B.round(1).to_string(index=False))
