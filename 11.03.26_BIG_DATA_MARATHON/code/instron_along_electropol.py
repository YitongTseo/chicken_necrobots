"""Every Instron test of electropolymerised ALONG tissue collected so far, lined up (Yitong 2026-12-01: do we need more?).
Marathon pulls from results/instron (instron_analysis.py); 10.14 sample 1 from its own folder (tidy 100 Hz table), reduced the same way:
load zeroed at the pull start, strain from 2 % of the maximum over the taut length, curve cut once stress stays < 20 % of max.
Colour = piece, solid = completed 20 cycles then pull, dashed = broke on the first ramp.  Outputs results/instron/along_electropol_*.png/.csv"""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import RESULTS, ROOT
OUT = RESULTS / "instron"; C = pickle.load(open(OUT / "instron_curves.pkl", "rb")); T = pd.read_csv(OUT / "instron_table.csv").set_index(["sample", "state"])
NAME = {"along": ("#1 11.07 (-40 C, 0.1 mA/cm2)", "#1a1a19"), "along_2": ("#2 11.11", "#d62728"), "along_3": ("#3 11.14", "#2a78d6"), "along_4": ("#4 11.16", "#d28e05")}
cur = {}
for (s, st), c in C.items():
    if s in NAME and st in ("unactuated", "actuated"):
        r = T.loc[(s, st)]; cur[(NAME[s][0], st)] = dict(x=c["pull"].strain.values * 100, y=c["pull"].stress_corr_kPa.values / 1e3, col=NAME[s][1], E=r.E_pull_steepest_MPa, UTS=r.stress_max_corr_kPa / 1e3, eps=r.strain_at_max_pct, n=int(r.n_cycles), dims=f"{r.L0_mm:g} x {r.W_mm:g} x {r.T_mm:g}", Ec=r.get("E_cyc_last_MPa", np.nan), tough=r.toughness_to_max_kJ_m3, failed=bool(r.failed), T=r.T_mm)
d = pd.read_csv(ROOT.parent / "10.15.26_march_4_final_experiments" / "instron_20261014_tidy_100Hz.csv")

p = d[(d.specimen == 2) & (d.step == 5)]; W_, T_, L_ = 3.2, 0.196, 4.0                       # 10.14: dims from its own script
y = (p.load_mN.values - np.median(p.load_mN.values[:3])) / (W_ * T_) / 1e3; ys = pd.Series(y).rolling(25, center=True, min_periods=1).median().values; j = int(np.argmax(ys))
i0 = int(np.where(ys[:j + 1] < 0.02 * ys[j])[0][-1]) + 1; i1 = j + int(np.where(ys[j:] >= 0.2 * ys[j])[0][-1]); slack = p.ext_mm.values[i0] - p.ext_mm.values[0]
x = (p.ext_mm.values - p.ext_mm.values[i0]) / (L_ + slack); ks = []
for lo in np.linspace(0.05, 0.85, 17):
    m = (y[i0:j + 1] >= lo * ys[j]) & (y[i0:j + 1] <= (lo + 0.15) * ys[j])
    if m.sum() > 5: ks.append(np.polyfit(x[i0:j + 1][m], y[i0:j + 1][m], 1)[0])
cur[("#0 10.14 (pre-marathon)", "unactuated")] = dict(x=x[i0:i1] * 100, y=y[i0:i1], col="#9b59b6", E=max(ks), UTS=ys[j], eps=x[j] * 100, n=20, dims="4 x 3.2 x 0.196", T=T_, tough=np.trapezoid(y[i0:j + 1], x[i0:j + 1]) * 1e3, failed=True)
pickle.dump(cur[("#0 10.14 (pre-marathon)", "unactuated")], open(OUT / "along_0_1014.pkl", "wb"))
HIST = {("#3 11.14", "actuated"): ", marathon + 1000 cycles, FAILED on 1st ramp", ("#4 11.16", "actuated"): ", marathon + 1000 cycles"}
ORD = ["#0 10.14 (pre-marathon)", "#1 11.07 (-40 C, 0.1 mA/cm2)", "#2 11.11", "#3 11.14", "#4 11.16"]
fig = plt.figure(figsize=(17, 11.5)); gs = fig.add_gridspec(2, 12, height_ratios=[1.35, 1]); axs = [fig.add_subplot(gs[0, :6])]; axs.append(fig.add_subplot(gs[0, 6:], sharex=axs[0], sharey=axs[0])); rows = []
for a, st, ttl in zip(axs, ("unactuated", "actuated"), ("BEFORE actuation (unactuated strips)", "AFTER actuation")):
    for n in ORD:
        c = cur.get((n, st))
        if c is None: a.plot([], [], " ", label=f"{n}: no test"); continue
        a.plot(c["x"], c["y"], "-" if c["n"] else "--", color=c["col"], lw=1.7, label=f"{n}{HIST.get((n, st), '')}: {c['UTS']:.2f} MPa, E {c['E']:.0f} MPa, T {c['T']:g} mm"); a.plot(c["eps"], c["UTS"], "o", color=c["col"], ms=6)
        rows.append(dict(piece=n, state=st, dims_LxWxT_mm=c["dims"], E_MPa=c["E"], UTS_MPa=c["UTS"], strain_at_UTS_pct=c["eps"], toughness_kJ_m3=c["tough"], n_cycles=c["n"], valid=c["n"] > 0))
    a.set_title(f"{ttl}: {sum(1 for (k, s_) in cur if s_ == st)} tests", fontsize=12); a.set_xlabel("strain (%)"); a.set_ylabel("stress (MPa)"); a.legend(fontsize=8.5); a.grid(alpha=.3)
axs[0].set_xlim(0, 60); axs[0].set_ylim(0, 14)
R = pd.DataFrame(rows); R.to_csv(OUT / "along_electropol_table.csv", index=False)
for i, (k, t) in enumerate((("E_MPa", "modulus, steepest (MPa)"), ("UTS_MPa", "strength (MPa)"), ("strain_at_UTS_pct", "strain at max (%)"), ("toughness_kJ_m3", "toughness to max (kJ/m3)"))):
    a = fig.add_subplot(gs[1, 3 * i:3 * i + 3])
    for n in ORD:
        g = R[R.piece == n].set_index("state")[[k, "valid"]]; col = next(v["col"] for (q, _), v in cur.items() if q == n); xs = {"unactuated": 0, "actuated": 1}
        if len(g) == 2: a.plot([0, 1], [g.loc["unactuated", k], g.loc["actuated", k]], ":", color=col, lw=1.2)
        for st, r in g.iterrows(): a.plot(xs[st], r[k], "o", ms=9, color=col, mfc=col if r.valid else "white", mew=1.8)
    a.set_xticks([0, 1]); a.set_xticklabels(["before", "after"]); a.set_xlim(-.4, 1.4); a.set_yscale("log"); a.set_title(t, fontsize=10); a.grid(alpha=.3)
fig.suptitle("Electropolymerized ALONG tissue, every Instron pull so far (1.5 mm/min after 20 cycles to 300 mN).  Dashed / hollow = broke before any cycle.  Dotted lines join strips of the same run (different strips, not one strip tested twice).", fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.965)); fig.savefig(OUT / "along_electropol_pulls.png", dpi=110)
print(R.round(2).to_string(index=False)); v = R[R.valid]
for nm, g in (("all valid", v), ("round-2 recipe only (#2-#4)", v[v.piece.isin(ORD[2:])])): print(nm); print(g.groupby("state")[["E_MPa", "UTS_MPa", "strain_at_UTS_pct", "toughness_kJ_m3"]].agg(["mean", "std", "count"]).round(2).T.to_string())
