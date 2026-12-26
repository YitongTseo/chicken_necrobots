"""Baseline drift of the three 1000-cycle pieces with the power on and after it is switched off (the scope kept logging).
x = hours from power-off (end of cycle 1000, tracked edge).  Baseline = per-cycle mean while powered, 40 s means afterwards (so the
actuation ripple is averaged out); % of each piece's length.  (1) whole log, zeroed at the start of the run; (2) after power-off only,
zeroed there; (3) drift rate, slope in a 1 h sliding window that never crosses power-off.  No smoothing beyond the means.
Run: /opt/miniconda3/bin/python paper_figures/endurance_drift_power_off.py"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
OUT = Path(__file__).resolve().parent; RES = OUT.parent / "11.03.26_BIG_DATA_MARATHON/results"
COL = {3: "#2a6fbb", 4: "#2a6fbb", 5: "#2a6fbb"}; LS = {3: "-", 4: (0, (4, 1.6)), 5: (0, (1, 1.2))};   # all ALONG blue, runs by line style (2026-12-16)
L0 = {3: 3.0, 4: 3.8, 5: 3.2}
src = (OUT / "endurance_1000cycles.py").read_text(); exec(src[src.index("plt.rcParams.update"):src.index("M = {")])    # same style
R = {}
for n in COL:
    f = RES / f"along_{n}_1000cycle"; d = pd.read_csv(f / f"along{n}_1000cycle_per_cycle.csv"); z = np.load(f / f"along{n}_1000cycle_scope.npz")
    t, y, e = z["t"], z["y"], z["edges"]; off = e[-1]; k = 0.1 / L0[n]                         # um -> %
    q = t > off; b = ((t[q] - off) // 40).astype(int); g = pd.DataFrame(dict(b=b, t=t[q], y=y[q])).groupby("b").mean()
    y0 = d.baseline_um.iloc[0]
    R[n] = dict(tp=(d.t_mid_h.values * 3600 - off) / 3600, yp=(d.baseline_um.values - y0) * k, to=(g.t.values - off) / 3600, yo=(g.y.values - y0) * k, k=k, T_off=(t[-1] - off) / 3600, T_on=(off - e[0]) / 3600, maxstep=np.abs(np.diff(g.y.values)).max())
def rate(t, y, w=1.0):
    out = [];
    for c in np.arange(t[0] + w / 2, t[-1] - w / 2 + 1e-9, 0.1):
        m = np.abs(t - c) <= w / 2; out.append((c, np.polyfit(t[m], y[m], 1)[0])) if m.sum() > 30 else None
    return np.array(out).T
rows = []
for n, r in R.items():
    to, yo = r["to"], r["yo"]; m = to >= 1 / 6                                                # 10 min skipped: electrical relaxation after switch-off
    for tag, hi in (("common 2.5 h", 2.5), ("all", to[-1])):
        s = m & (to <= hi); T, Y = to[s], yo[s]; row = dict(piece=n, window=tag, hours_on=r["T_on"], hours_off=r["T_off"], slope_pct_per_h=np.polyfit(T, Y, 1)[0], slope_um_per_h=np.polyfit(T, Y, 1)[0] / r["k"])
        for name, fn, p0 in (("lin", lambda t, a, b: a + b * t, (0, .01)), ("log", lambda t, a, b, c: a + b * np.log1p(t / c), (0, .05, 1)), ("exp", lambda t, a, b, c: a + b * (1 - np.exp(-t / c)), (0, .1, 3))):
            try:
                p, _ = curve_fit(fn, T, Y, p0=p0, maxfev=20000, bounds=(-np.inf, np.inf) if name == "lin" else ([-9, -9, .02], [9, 9, 200])); sse = np.sum((Y - fn(T, *p)) ** 2); row[name + "_R2"] = 1 - sse / np.sum((Y - Y.mean()) ** 2); row[name + "_c"] = p[-1]
            except Exception: row[name + "_R2"] = np.nan
        rows.append(row)
    pre = (r["tp"] > -1); rows[-1]["last_powered_h_um_per_h"] = np.polyfit(r["tp"][pre], r["yp"][pre], 1)[0] / r["k"]; po = m & (to <= 1 + 1 / 6); rows[-1]["first_off_h_um_per_h"] = np.polyfit(to[po], yo[po], 1)[0] / r["k"]
    i2 = np.interp([1 / 6, 2.5], to, yo); print(n, f"on {r['T_on']:.2f} h, off {r['T_off']:.2f} h; jump at off (first 10 min) {(np.interp(1/6,to,yo)-r['yp'][-1])/r['k']:+.2f} um; 10 min->2.5 h {(i2[1]-i2[0])/r['k']:+.2f} um; last-off total {(yo[-1]-np.interp(0,to,yo))/r['k']:+.2f} um; max 40 s step {r['maxstep']:.2f} um")
T = pd.DataFrame(rows); T.round(4).to_csv(OUT / "endurance_drift_power_off_stats.csv", index=False); print(T.round(3).T.to_string())
fig = plt.figure(figsize=(6.2, 1.95)); W, H = fig.get_size_inches(); ax = [fig.add_axes([x / W, .32 / H, w / W, 1.38 / H]) for x, w in ((.42, 2.3), (3.18, 1.15), (4.8, 1.3))]
a = ax[0]
for n, r in R.items():
    a.plot(r["tp"], r["yp"], color=COL[n], ls=LS[n], lw=.9); a.plot(r["to"], r["yo"], color=COL[n], ls=LS[n], lw=.9)
a.set_xlim(-11.5, 9.2); a.set_xticks([-10, -5, 0, 5]); a.set_xlabel("Time from power off (h)"); a.set_ylabel("Baseline strain (%)"); a.set_ylim(-.6, 1.4)
a = ax[1]
for n, r in R.items(): a.plot(r["to"], r["yo"] - r["yp"][-1], color=COL[n], ls=LS[n], lw=.9)
a.set_xlim(0, 9); a.set_xticks([0, 3, 6, 9]); a.set_xlabel("Time from power off (h)"); a.set_ylabel("Strain since power off (%)"); a.set_ylim(-.03, .5)
a = ax[2]
for n, r in R.items():
    for t, y in ((r["tp"], r["yp"]), (r["to"][r["to"] >= 1 / 6], r["yo"][r["to"] >= 1 / 6])):
        c, v = rate(t, y); a.plot(c, v, color=COL[n], ls=LS[n], lw=.8)
a.axhline(0, color=".6", lw=.5); a.set_xlim(-11.5, 9.2); a.set_xticks([-10, -5, 0, 5]); a.set_ylim(-.28, .22); a.set_xlabel("Time from power off (h)"); a.set_ylabel("Drift rate (% h$^{-1}$)")
for a in (ax[0], ax[2]): a.axvline(0, color="k", lw=.8, ls=(0, (3, 2)), zorder=5)
ax[0].text(-.35, -.55, "power on", ha="right", va="bottom", fontsize=6); ax[0].text(.35, -.55, "power off", ha="left", va="bottom", fontsize=6)
for e_ in ("png", "pdf", "svg"): fig.savefig(OUT / f"endurance_drift_power_off.{e_}")
