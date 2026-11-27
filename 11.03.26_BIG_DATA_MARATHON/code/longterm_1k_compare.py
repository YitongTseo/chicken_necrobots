"""Side-by-side of the two 1000-cycle endurance runs: ALONG #3 (2026-11-14 19:15) and ALONG #4 (2026-11-16 18:12), same protocol
(+0.7 / -0.7 V, 20 s per phase, 0.025 Hz, LENGTH on the Aurora lever, straight after each piece's LENGTH marathon).
Inputs: results/<sid>_1000cycle/along<N>_1000cycle_{per_cycle.csv, scope.npz} from longterm_1k_analysis.py.
Retention is plotted as % of the initial swing, where initial = mean of cycles 2-26 (cycle 1, the first oxidation from rest, is
conditioning and is left out of every baseline). Points are 25-cycle bins, error bars = standard deviation of the cycles in the bin.
Outputs results/along_1000cycle_comparison/{retention.png, chunks.png, whole_run.png, per_cycle_binned.csv, summary.txt}
Usage: /opt/miniconda3/bin/python code/longterm_1k_compare.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS

RUNS = ["along_3", "along_4"]; COL = {"along_3": "#2a78d6", "along_4": "#eb6834"}; MK = {"along_3": "o", "along_4": "s"}
OUT = RESULTS / "along_1000cycle_comparison"; OUT.mkdir(exist_ok=True)
BIN = 25; REF = (2, 26); P_POT, HALF = 40.0, 20.0; INK = "#222"
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.color": "#e1e0d9", "axes.spines.top": False, "axes.spines.right": False})
rep = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); rep.append(s)

D = {}
for sid in RUNS:
    S = SAMPLES[sid]; n = S["short"].split("#")[-1].strip(); pfx = f"along{n}_1000cycle"; folder = RESULTS / f"{sid}_1000cycle"
    d = pd.read_csv(folder / f"{pfx}_per_cycle.csv"); z = np.load(folder / f"{pfx}_scope.npz")
    clip = d[d.ce_clip_frac > 0]; k_clip = int(clip.cycle.iloc[0]) if len(clip) else None
    D[sid] = dict(d=d, z=z, S=S, n=n, name=f"ALONG #{n} ({S['date'][5:]})", L0=S["L0_mm"], VOL=S["L0_mm"] * S["W_mm"] * S["T_mm"] * 1e-3, k_clip=k_clip,
                  start=S["longterm"]["pot"].name)
    say(f"{D[sid]['name']}: {len(d)} cycles, dims {S['L0_mm']} x {S['W_mm']} x {S['T_mm']} mm, CE compliance from cycle {k_clip}" if k_clip else
        f"{D[sid]['name']}: {len(d)} cycles, dims {S['L0_mm']} x {S['W_mm']} x {S['T_mm']} mm, CE never at compliance (max {d.ce_max_V.max():+.2f} V)")

# ------------------------------------------------------------------ binned, normalised metrics
METRICS = [("swing_um", "swing (max - min per cycle, chord baseline)", 1), ("Q_minus_mC", "|Q| at -0.7 V per cycle", -1), ("swing_per_mC", "swing per mC (efficiency)", 1)]
binned = []
for sid, R in D.items():
    d = R["d"]; d = d[d.cycle >= 2].copy(); d["bin"] = (d.cycle - 2) // BIN
    for col, _, sgn in METRICS:
        ref = (sgn * d[col][(d.cycle >= REF[0]) & (d.cycle <= REF[1])]).mean(); d[col + "_pct"] = sgn * d[col] / ref * 100
    d["strain_pct"] = d.swing_um / (R["L0"] * 1000) * 100; d["Qm_C_cm3"] = -d.Q_minus_mC / 1000 / R["VOL"]
    g = d.groupby("bin")
    b = g.agg(cycle_lo=("cycle", "min"), cycle_hi=("cycle", "max"), cycle_mid=("cycle", "mean"), t_mid_h=("t_mid_h", "mean"), n=("cycle", "size"),
              **{f"{c}_{st}": (c, st) for c in ["swing_um_pct", "Q_minus_mC_pct", "swing_per_mC_pct", "strain_pct", "Qm_C_cm3", "swing_um", "baseline_um"] for st in ("mean", "std")})
    b.insert(0, "run", R["name"]); binned.append(b.reset_index(drop=True)); R["b"] = b; R["dn"] = d
B = pd.concat(binned); B.to_csv(OUT / "per_cycle_binned.csv", index=False)

# ------------------------------------------------------------------ summary table
say(f"\nInitial = mean of cycles {REF[0]}-{REF[1]}; late = mean of the last {BIN}. Bins of {BIN} cycles, error bars = sd within the bin.")
rows = []
for sid, R in D.items():
    d = R["dn"]; e = d[(d.cycle >= REF[0]) & (d.cycle <= REF[1])]; l = d.iloc[-BIN:]
    rows.append(dict(run=R["name"], swing_early_um=e.swing_um.mean(), swing_late_um=l.swing_um.mean(), swing_retained_pct=l.swing_um.mean() / e.swing_um.mean() * 100,
                     strain_early_pct=e.strain_pct.mean(), strain_late_pct=l.strain_pct.mean(),
                     Qm_early_mC=-e.Q_minus_mC.mean(), Qm_late_mC=-l.Q_minus_mC.mean(), Qm_retained_pct=l.Q_minus_mC.mean() / e.Q_minus_mC.mean() * 100,
                     Qm_early_C_cm3=e.Qm_C_cm3.mean(), eff_early_um_mC=e.swing_per_mC.mean(), eff_late_um_mC=l.swing_per_mC.mean(), eff_retained_pct=l.swing_per_mC.mean() / e.swing_per_mC.mean() * 100,
                     cycle1_um=R["d"].swing_um.iloc[0], sd_within_bin_pct=(d.groupby("bin").swing_um.std() / d.groupby("bin").swing_um.mean()).mean() * 100,
                     creep_um=R["d"].baseline_um.iloc[-1] - R["d"].baseline_um.iloc[0], creep_pct_L0=(R["d"].baseline_um.iloc[-1] - R["d"].baseline_um.iloc[0]) / (R["L0"] * 1000) * 100,
                     ce_max_V=R["d"].ce_max_V.max(), ce_clip_from_cycle=R["k_clip"], total_Qm_C=-R["d"].Q_minus_mC.sum() / 1000))
T = pd.DataFrame(rows).set_index("run").T; pd.set_option("display.width", 200, "display.float_format", "{:.4g}".format); say(T.to_string())
r3, r4 = rows; say(f"\nALONG #4 / ALONG #3, initial: swing {r4['swing_early_um']/r3['swing_early_um']:.2f}x in um, {r4['strain_early_pct']/r3['strain_early_pct']:.2f}x in strain, "
                   f"charge {r4['Qm_early_mC']/r3['Qm_early_mC']:.2f}x in mC ({r4['Qm_early_C_cm3']/r3['Qm_early_C_cm3']:.2f}x per volume), efficiency {r4['eff_early_um_mC']/r3['eff_early_um_mC']:.2f}x")
# where does each run cross 90 / 80 / 70 % of its initial swing (25-cycle bin means)?
for sid, R in D.items():
    b = R["b"]; cross = {p: (int(b.cycle_lo[b.swing_um_pct_mean < p].iloc[0]) if (b.swing_um_pct_mean < p).any() else None) for p in (90, 80, 70, 60)}
    say(f"{R['name']}: first 25-cycle bin below 90/80/70/60 % of the initial swing starts at cycle " + " / ".join(str(v) for v in cross.values()) + f"; final bin {b.swing_um_pct_mean.iloc[-1]:.0f} %")

# ------------------------------------------------------------------ figure 1: retention, % of initial, with error bars
fig, ax = plt.subplots(2, 3, figsize=(19, 10))
for sid, R in D.items():
    b = R["b"]; c = COL[sid]; m = MK[sid]; kw = dict(color=c, marker=m, ms=4, lw=1.2, capsize=2, elinewidth=0.8, label=R["name"])
    ax[0, 0].errorbar(b.cycle_mid, b.swing_um_pct_mean, b.swing_um_pct_std, **kw)
    ax[0, 1].errorbar(b.cycle_mid, b.Q_minus_mC_pct_mean, b.Q_minus_mC_pct_std, **kw)
    ax[0, 2].errorbar(b.cycle_mid, b.swing_per_mC_pct_mean, b.swing_per_mC_pct_std, **kw)
    ax[1, 0].errorbar(b.cycle_mid, b.strain_pct_mean, b.strain_pct_std, **kw)
    ax[1, 1].errorbar(b.cycle_mid, b.Qm_C_cm3_mean, b.Qm_C_cm3_std, **kw)
    ax[1, 2].plot(R["d"].t_mid_h, R["d"].baseline_um / (R["L0"] * 1000) * 100, color=c, lw=1.2, label=R["name"])
    if R["k_clip"]:
        for a in (ax[0, 0], ax[0, 1], ax[0, 2], ax[1, 0], ax[1, 1]):
            a.axvline(R["k_clip"], color=c, ls=":", lw=1)
        ax[0, 0].annotate(f"{R['name']}: CE at +10 V\ncompliance from cycle {R['k_clip']}", (R["k_clip"], 15), fontsize=7.5, color=c, ha="left")
for a, t, yl in ((ax[0, 0], "swing, % of initial (cycles 2-26 = 100 %)", "% of initial swing"), (ax[0, 1], "cathodic charge per cycle, % of initial", "% of initial |Q-|"),
                 (ax[0, 2], "swing per unit charge, % of initial", "% of initial um/mC"), (ax[1, 0], "swing as strain", "% of L0 per cycle"), (ax[1, 1], "cathodic charge per volume", "C/cm3 per cycle"),
                 (ax[1, 2], "per-cycle mean length (creep), % of L0", "% of L0")):
    a.set_title(t); a.set_ylabel(yl); a.set_xlabel("cycle" if a is not ax[1, 2] else "h since the start"); a.legend(fontsize=8)
for a in (ax[0, 0], ax[0, 1], ax[0, 2]):
    a.axhline(100, color="k", lw=0.6); a.set_ylim(0, max(115, a.get_ylim()[1]))
for a in (ax[1, 0], ax[1, 1]): a.set_ylim(0, None)
fig.suptitle(f"ALONG #3 (11.14) vs ALONG #4 (11.16): 1000 cycles of +0.7 / -0.7 V, 20 s per phase, LENGTH. Points = {BIN}-cycle bins, error bars = sd of the cycles in the bin; cycle 1 excluded (conditioning)", fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "retention.png", dpi=150); plt.close(fig)

# ------------------------------------------------------------------ figure 2: raw close-ups, five cycles at nine points, one column per run, common y scale
CHUNKS = [1, 126, 251, 376, 501, 626, 751, 876, 996]
def chunk(R, k1):
    z = R["z"]; ts, ys, ed = z["t"], z["y"], z["edges"]; a_, b_ = ed[k1 - 1], ed[k1 + 4]
    mk = (ts >= a_ - 2) & (ts < b_ + 2); yy = ys[mk] - ys[(ts >= a_) & (ts < a_ + 1.5)].mean()
    return ts[mk] - a_, yy, a_, b_, ed
allv = np.concatenate([chunk(R, k1)[1] for R in D.values() for k1 in CHUNKS]); YL = (np.percentile(allv, 0.2) - 0.1 * np.ptp(allv), np.percentile(allv, 99.8) + 0.1 * np.ptp(allv))
IL = 1.1 * max(np.percentile(np.abs(R["z"]["i"]), 99.9) for R in D.values())
fig, ax = plt.subplots(len(CHUNKS), 2, figsize=(20, 2.1 * len(CHUNKS)), sharex=True, sharey=True)
for j, (sid, R) in enumerate(D.items()):
    z = R["z"]; tp, ip = z["tp"], z["i"]; byc = R["d"].set_index("cycle")
    for a, k1 in zip(ax[:, j], CHUNKS):
        tt, yy, a_, b_, ed = chunk(R, k1)
        for k in range(k1 - 1, k1 + 4):
            e0, e1 = ed[k], ed[k + 1]; a.axvspan(e0 - a_, (e0 + e1) / 2 - a_, color="#f6e7c8", alpha=0.5); a.axvspan((e0 + e1) / 2 - a_, e1 - a_, color="#cfe9e2", alpha=0.5)
        a.plot(tt, yy, color=COL[sid], lw=0.9)
        mp = (tp >= (k1 - 1) * P_POT) & (tp < (k1 + 4) * P_POT)
        a2 = a.twinx(); a2.plot((tp[mp] - (k1 - 1) * P_POT) * (b_ - a_) / (5 * P_POT), ip[mp], color="0.45", lw=0.5, alpha=0.6); a2.set_ylim(-IL, IL); a2.grid(False)
        a2.set_ylabel("mA", color="0.45", fontsize=8); a2.tick_params(axis="y", labelsize=7, colors="0.45")
        r = byc.loc[k1:k1 + 4]
        a.text(0.005, 0.95, f"{R['name']}  cycles {k1}-{k1+4} ({r.t_mid_h.mean():.1f} h)   swing {r.swing_um.mean():.2f} um = {r.swing_um.mean()/(R['L0']*10):.3f} % strain   |Q-| {-r.Q_minus_mC.mean():.1f} mC   CE max {r.ce_max_V.max():+.1f} V",
               transform=a.transAxes, fontsize=8.5, va="top")
        a.set_ylim(*YL); a.grid(alpha=0.3, axis="x")
        if j == 0: a.set_ylabel("um", fontsize=9)
for a in ax[-1]: a.set_xlabel("s from the start of the chunk (shading: +0.7 V then -0.7 V at the tracked edges; grey = current, potentiostat trace stretched to the scope clock)")
fig.suptitle("Raw lever signal, five consecutive cycles at nine points through each run, zeroed at the chunk start; ONE y scale for both runs (left ALONG #3, right ALONG #4)", fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "chunks.png", dpi=130); plt.close(fig)

# ------------------------------------------------------------------ figure 3: both whole runs, raw, on one strain axis
fig, ax = plt.subplots(2, 1, figsize=(18, 8), sharex=False)
for sid, R in D.items():
    z = R["z"]; c = COL[sid]; L = R["L0"] * 1000
    ax[0].plot(z["t"] / 3600, z["y"] / L * 100, lw=0.3, color=c, alpha=0.7, label=f"{R['name']}: raw length, % of L0 (L0 {R['L0']} mm)")
    ax[0].plot(R["d"].t_mid_h, R["d"].baseline_um / L * 100, lw=1.3, color=c)
    ax[1].plot(R["d"].cycle, R["d"].strain_pct if "strain_pct" in R["d"] else R["d"].swing_um / L * 100, ".", ms=2, color=c, alpha=0.35)
    ax[1].plot(R["d"].cycle, (R["d"].swing_um / L * 100).rolling(BIN, center=True).median(), lw=1.6, color=c, label=f"{R['name']}: swing per cycle, {BIN}-cycle rolling median")
    ax[0].axvline(z["edges"][-1] / 3600, color=c, lw=0.6, ls=":")
ax[0].set_ylabel("% of L0"); ax[0].set_title("whole 14 h logs (cell off after cycle 1000, dotted): raw length and per-cycle mean, each relative to its own first 20 s"); ax[0].legend(fontsize=8)
ax[1].set_ylabel("swing, % of L0"); ax[1].set_xlabel("cycle (lower panel) / h (upper panel: 1000 cycles = 11.2 h)"); ax[1].set_title("swing per cycle, as strain"); ax[1].legend(fontsize=8); ax[1].set_ylim(0, None)
fig.tight_layout(); fig.savefig(OUT / "whole_run.png", dpi=130); plt.close(fig)
(OUT / "summary.txt").write_text("\n".join(rep)); print("wrote", OUT)
