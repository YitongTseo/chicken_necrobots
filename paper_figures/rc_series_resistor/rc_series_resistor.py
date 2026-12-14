"""Series-resistor (RC) test, pure PPy film 6 (12.08.26): +/-1 V, 200 s holds x 3 cycles with 100, 330, 1000, 3300 ohm and 0 ohm in series with the WE.
Analysis: 11.03.26_BIG_DATA_MARATHON/code/rc_series_resistor.py -> results/rc_series_resistor/ (read here).

x axis = TOTAL series resistance measured in the run, R = 2 V / current jump at the +1 -> -1 V switch (resistor + cell), not the nominal resistor:
the cell's own resistance rose through the afternoon, so the two 0 ohm runs (done last, 20:30 and 22:46) sit at 0.84-0.92 kohm, above the 100 ohm run (0.65).
Numbers next to the points = run order.  Values = mean of cycles 2 and 3 (bars = the two cycles); cycle 1 starts from open circuit.
  a  current through cycle 2 (+1 V white, -1 V grey); b  strain, per-cycle chord removed (as the square-wave supplement)
  c  EIS right after each run (Nyquist, high-frequency part): the arc shifts right by the resistor
  d  time constants of the -1 V hold: current i = i_inf + A exp(-t/tau), strain likewise; dashed = tau = tau0 + R C fitted to the current
  e  charge per -1 V hold;  f  strain swing per cycle
Outputs: rc_series_resistor.{png,pdf,svg}, rc_series_resistor_data.csv, rc_tau_vs_R.{png,pdf,svg} (panel d alone + zoom on the 0.6-1 kohm cluster, per-cycle points, every run labelled; 3300 ohm strain = cycle 1)
Run: /opt/miniconda3/bin/python paper_figures/rc_series_resistor/rc_series_resistor.py"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; SRC = OUT.parents[1] / "11.03.26_BIG_DATA_MARATHON/results/rc_series_resistor"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 5.5, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "lines.linewidth": 0.7, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
P = pd.read_csv(SRC / "rc_per_cycle.csv"); S = pd.read_csv(SRC / "rc_summary.csv"); Z = np.load(SRC / "rc_traces.npz"); E = pd.read_csv(SRC / "rc_eis.csv")
S["order"] = np.arange(1, len(S) + 1); S = S.sort_values("R_step_ohm").reset_index(drop=True)
CM = plt.get_cmap("viridis"); RN = matplotlib.colors.LogNorm(0.5e3, 5e3); col = lambda R: CM(0.9 * RN(R))
lab = lambda r: ("0 Ω" if r.R_added_ohm == 0 else f"+{r.R_added_ohm:g} Ω") + (", marathon" if "marathon" in r.run else "") + f" ({r.R_step_ohm / 1e3:.2f} kΩ)"
P2 = P[P.cycle > 1]
fig = plt.figure(figsize=(6.6, 4.6)); W, H = fig.get_size_inches()
ax = {k: fig.add_axes([(0.5 + 2.2 * c) / W, (0.38 + 2.05 * (1 - r)) / H, 1.65 / W, 1.5 / H]) for k, (r, c) in zip("abcdef", [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)])}
# a, b: traces
for _, r in S.iterrows():
    k = r.run; x, i, t, y, ed, sg = (Z[f"{k}|{q}"] for q in ("x", "i", "t", "y", "edges", "sign"))
    m = (x >= 400) & (x <= 800); ax["a"].plot(x[m] - 400, i[m] / 1e3, color=col(r.R_step_ohm), lw=0.7, label=lab(r))
    ax["b"].plot(t, y, color=col(r.R_step_ohm), lw=0.6)
for a_, (lo, hi) in ((ax["a"], (0, 400)), (ax["b"], (0, 1200))):
    for e in np.arange(200, hi, 400): a_.axvspan(e, e + 200, color="#ececec", lw=0, zorder=0)
    a_.set_xlim(lo, hi)
ax["a"].set(xlabel="Time in cycle 2 (s)", ylabel="Current (mA)"); ax["a"].set_xticks([0, 200, 400])
ax["b"].set(xlabel="Time in block (s)", ylabel="Strain (%)"); ax["b"].set_xticks([0, 400, 800, 1200])
fig.legend(*ax["a"].get_legend_handles_labels(), frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.2, columnspacing=1.2, labelspacing=0.15)
# c: Nyquist, HF part
for _, r in S.iterrows():
    e = E[E.run == r.run]; ax["c"].plot(e.Zre_ohm / 1e3, e.Zim_ohm / 1e3,     # PSTrace stores -Z'' (positive)
                   "o-", ms=1.4, lw=0.5, color=col(r.R_step_ohm), mew=0)
ax["c"].set(xlabel="Z' (kΩ)", ylabel="−Z'' (kΩ)", xlim=(0, 5), ylim=(0, 0.6))
# d-f: summary vs R
def pts(a_, q, mk="o", sc=1.0, fill=True):
    for _, r in S.iterrows():
        v = P2[P2.run == r.run][q] * sc; c = col(r.R_step_ohm)
        a_.errorbar(r.R_step_ohm / 1e3, v.mean(), yerr=[[v.mean() - v.min()], [v.max() - v.mean()]], fmt=mk, ms=3, mfc=c if fill else "white", mec=c, ecolor=c, elinewidth=0.5, capsize=0, mew=0.7, zorder=3)
    for _, r in S.iterrows():
        a_.annotate(str(r.order), (r.R_step_ohm / 1e3, P2[P2.run == r.run][q].mean() * sc), xytext=(3, 2), textcoords="offset points", fontsize=5, color="0.35")
fit = S[S.R_added_ohm >= 0]; b_, a0 = np.polyfit(fit.R_step_ohm, fit.tau_i_s, 1)
pts(ax["d"], "tau_i_s"); ok = P2.tau_s_R2 >= 0.9
for _, r in S.iterrows():
    v = P2[(P2.run == r.run) & ok].tau_s_s
    if len(v): ax["d"].plot(r.R_step_ohm / 1e3, v.mean(), "s", ms=3, mfc="white", mec=col(r.R_step_ohm), mew=0.7, zorder=3)
xx = np.linspace(0, 4.6, 50); ax["d"].plot(xx, a0 + b_ * xx * 1e3, "--", color="0.5", lw=0.6, zorder=1)
ax["d"].text(0.97, 0.05, f"τ$_i$ = {a0:.0f} s + R × {b_ * 1e3:.0f} mF", transform=ax["d"].transAxes, ha="right", fontsize=5.5, color="0.35")
ax["d"].plot([], [], "o", ms=3, color="0.3", label="current"); ax["d"].plot([], [], "s", ms=3, mfc="white", mec="0.3", label="strain")
ax["d"].legend(frameon=False, loc="upper left", handletextpad=0.2, labelspacing=0.2)
ax["d"].set(xlabel="Series resistance (kΩ)", ylabel="τ, −1 V hold (s)", xlim=(0, 4.6), ylim=(0, 100))
pts(ax["e"], "Q_neg_mC"); ax["e"].set(xlabel="Series resistance (kΩ)", ylabel="Charge per −1 V hold (mC)", xlim=(0, 4.6), ylim=(0, 140))
pts(ax["f"], "swing_pct"); ax["f"].set(xlabel="Series resistance (kΩ)", ylabel="Strain swing (%)", xlim=(0, 4.6), ylim=(0, 1.0))
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"rc_series_resistor.{e}")
S.assign(tau_fit_intercept_s=a0, tau_fit_C_mF=b_ * 1e3).round(4).to_csv(OUT / "rc_series_resistor_data.csv", index=False)
print(S.round(3).to_string(index=False)); print(f"tau_i = {a0:.1f} s + R x {b_*1e3:.1f} mF")

# ---- standalone: fitted tau vs TOTAL series resistance (rc_tau_vs_R.*). Left: full range; right: zoom on the 0.6-1.0 kohm cluster.
# Each dot = one cycle (2 and 3); colour = total R; label = resistor added. 3.3 kohm strain: cycles 2-3 swing ~0.05 % = baseline wander (no fit, R2 < 0.6),
# so its strain tau is from cycle 1 (R2 0.98; for every other R, cycle 1 tau is within ~3 s of cycles 2-3).
NM = lambda r: {100: "100 Ω", 330: "330 Ω", 1000: "1 kΩ", 3300: "3.3 kΩ"}.get(r.R_added_ohm, "0 Ω" + (" (marathon)" if "marathon" in r.run else ""))
ts = P2[ok & (P2.run != "3300 Ω")].tau_s_s.mean()
fig = plt.figure(figsize=(5.3, 2.4)); W, H = fig.get_size_inches()
A0 = fig.add_axes([0.5 / W, 0.38 / H, 2.25 / W, 1.6 / H]); A1 = fig.add_axes([3.25 / W, 0.38 / H, 1.85 / W, 1.6 / H])
ZX, ZY = (0.55, 1.09), (20, 46)
def lab_(ax_, xy0, txt, xy, c):
    ax_.annotate(txt, xy0, xytext=xy, textcoords="data", fontsize=5.5, color=c, ha="center", va="center", arrowprops=dict(arrowstyle="-", color=c, lw=0.4, shrinkA=1.5, shrinkB=2.5))
LAB = {0: {"1 kΩ": ((1.45, 70), (2.15, 22)), "3.3 kΩ": ((3.75, 92), (3.85, 22))},                                     # (current label, strain label)
       1: {"100 Ω": ((0.62, 23.2), (0.6, 39)), "0 Ω": ((0.74, 43.5), (0.76, 23.2)), "0 Ω (marathon)": ((0.88, 44.8), (0.93, 23.8)), "330 Ω": ((1.03, 38.3), (1.03, 33.2))}}
for k, ax_ in enumerate((A0, A1)):
    xx = np.linspace(0, 4.6, 50); ax_.plot(xx, a0 + b_ * xx * 1e3, "--", color="0.45", lw=0.7, zorder=1); ax_.axhline(ts, color="0.45", lw=0.6, ls=":", zorder=1)
    for _, r in S.iterrows():
        c = col(r.R_step_ohm); d = P2[P2.run == r.run]; nm = NM(r); L = LAB[k].get(nm)
        ax_.plot(d.R_step_ohm / 1e3, d.tau_i_s, "o", ms=3.2, color=c, mec="white", mew=0.3, zorder=3)
        if r.run == "3300 Ω":
            c1 = P[(P.run == r.run) & (P.cycle == 1)].iloc[0]; xs, ys = c1.R_step_ohm / 1e3, c1.tau_s_s
            ax_.plot(xs, ys, "D", ms=3.0, mfc="white", mec=c, mew=0.8, zorder=3)
        else:
            ds = d[d.tau_s_R2 >= 0.9]; xs, ys = ds.R_step_ohm.mean() / 1e3, ds.tau_s_s.mean()
            ax_.plot(ds.R_step_ohm / 1e3, ds.tau_s_s, "s", ms=3.2, mfc="white", mec=c, mew=0.8, zorder=3)
        if L:
            lab_(ax_, (d.R_step_ohm.mean() / 1e3, d.tau_i_s.mean()), nm, L[0], c)
            lab_(ax_, (xs, ys), nm + (" (cycle 1)" if r.run == "3300 Ω" else ""), L[1], c)
A0.add_patch(plt.Rectangle((ZX[0], ZY[0]), ZX[1] - ZX[0], ZY[1] - ZY[0], fill=False, ec="0.5", lw=0.5, ls=(0, (2, 1.5)), zorder=4))
A0.text(ZX[1] + 0.05, ZY[0] - 4, "zoom →", fontsize=5, color="0.45", va="top")
A0.text(2.15, 52, f"current: τ = {a0:.0f} s + R × {b_ * 1e3:.0f} mF", ha="left", va="top", fontsize=5.5, color="0.3")
A0.text(2.3, ts + 1.5, f"strain: τ ≈ {ts:.0f} s, flat", ha="left", va="bottom", fontsize=5.5, color="0.3")
A0.plot([], [], "o", ms=3.2, color="0.3", label="current, −1 V hold"); A0.plot([], [], "s", ms=3.2, mfc="white", mec="0.3", mew=0.8, label="strain")
A0.plot([], [], "D", ms=3.0, mfc="white", mec="0.3", mew=0.8, label="strain, cycle 1 only"); A0.legend(frameon=False, loc="upper left", handletextpad=0.3, labelspacing=0.25)
A0.set(xlabel="Total series resistance, resistor + cell (kΩ)", ylabel="Fitted τ (s)", xlim=(0, 4.6), ylim=(0, 100))
A1.set(xlabel="Total series resistance (kΩ)", xlim=ZX, ylim=ZY); A1.set_xticks([0.6, 0.8, 1.0])
for sp in A1.spines.values(): sp.set_linestyle((0, (2, 1.5))); sp.set_edgecolor("0.5")
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"rc_tau_vs_R.{e}")
