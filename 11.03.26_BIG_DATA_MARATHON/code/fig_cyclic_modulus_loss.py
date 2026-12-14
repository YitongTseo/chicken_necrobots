"""Cyclic modulus (top) and energy loss (bottom) vs cycle 1-20, one column per group, before / after actuation (Yitong 2026-12-02).
Thin lines + dots = pieces; heavy line + band = mean +- 1 SD of the pieces at that cycle (drawn only where EVERY cycled piece has a value, so it never jumps because a piece drops in or out; needs >= 2 pieces; SD, not a confidence interval).  x = broke: at the end of its line, or at cycle 1 if it
broke on the first ramp (modulus = steepest part of that ramp, loss drawn at 100 %: nothing was returned; never part of the band).
Pieces whose cycle 1 started at ~45 mN preload (#1 pieces, PPy film #2): cycle-1 modulus (100-300 mN) kept with the grip length, cycle-1 loss left out (the leg below 45 mN was not recorded).
Outliers of instron_outliers.py and 222548 (not settled) left out, except that a first-ramp break is always shown.  PPy ALONG #0 (10.14) is kept.
Outputs results/instron/fig_cyclic_modulus_loss.png/.pdf (shared log modulus axis), fig_cyclic_modulus_loss_own_axes.png/.pdf (linear, per group), _data.csv, _summary.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; G = {"__name__": "x", "__file__": str(H / "instron_cyclic_all.py")}; av, sys.argv = sys.argv, ["x"]
src = (H / "instron_cyclic_all.py").read_text().split("COLS = [")[0].replace('D.drop(columns="color").to_csv(O / "cyclic_per_cycle.csv", index=False)', "pass").replace('pd.DataFrame(rrows).to_csv(O / "cyclic_early_breaks.csv", index=False); print(pd.DataFrame(rrows).round(3).to_string())', "pass")
exec(src, G); sys.argv = av; D, O = G["D"], G["O"]; from scipy.signal import find_peaks
import matplotlib.pyplot as plt
plt.rcdefaults(); plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a897f", "axes.linewidth": .8, "pdf.fonttype": 42,
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.labelcolor": "#0b0b0b", "text.color": "#0b0b0b"})
D = D[["category", "row", "piece", "cycle", "E_MPa", "loss"]].copy(); D.loc[D.cycle.isna(), "loss"] = np.nan
add = []
for col, row, n, _, f, l0, w, t in G["L"]:                         # cycle-1 modulus of the pieces that started preloaded
    g = D[(D.category == col) & (D.row == row) & (D.piece == n)]
    if g.empty or g.cycle.min() == 1: continue
    d = G["decode"](G["RAW"] / f"{f}.id_tcyclic"); q = d[d.t_s < d[d.step == int(d.step.iloc[-1])].t_s.min()]; l, e = q.load_mN.values, q.ext_mm.values
    ip = find_peaks(l, height=270, prominence=150, distance=50)[0][0]; m = (l[:ip + 1] >= 100) & (l[:ip + 1] <= 300); add.append(dict(category=col, row=row, piece=n, cycle=1, E_MPa=np.polyfit(e[:ip + 1][m], l[:ip + 1][m], 1)[0] * l0 / (w * t) / 1e3, loss=np.nan))
D = pd.concat([D, pd.DataFrame(add)]).sort_values(["category", "row", "piece", "cycle"])
BAD = set(map(tuple, pd.read_csv(O / "outliers.csv").values)) | {("decell ALONG", "before", "222548")}
D = D[[(a, b, c) not in BAD for a, b, c in zip(D.category, D.row, D.piece)]]
T1, T2 = pd.read_csv(O / "instron_table.csv"), pd.read_csv(O / "decell_table.csv"); B = []
for col, row, n in G["none"]:
    sid = {"PPy ALONG": "along", "PPy AGAINST": "against"}.get(col, "") + ("" if n == "#1" else "_" + n[1:])
    r = T2[T2["sample"] == n].iloc[0] if col.startswith("decell") else T1[(T1["sample"] == sid) & (T1.state == ("unactuated" if row == "before" else "actuated"))].iloc[0]
    B.append(dict(category=col, row=row, piece=n, E=r.E_pull_steepest_MPa))
B = pd.DataFrame(B); D.to_csv(O / "fig_cyclic_modulus_loss_data.csv", index=False)
D["loss_pct"] = D.loss * 100; COLS = ["PPy film", "PPy ALONG", "PPy AGAINST", "decell ALONG", "decell AGAINST"]; C = {"before": "#2a78d6", "after": "#eb6834"}
TT = {"PPy film": "PPy film", "PPy ALONG": "PPy + tissue, ALONG", "PPy AGAINST": "PPy + tissue, AGAINST", "decell ALONG": "Decell, ALONG", "decell AGAINST": "Decell, AGAINST"}; S = []
def draw(name, own):
    fig, ax = plt.subplots(2, 5, figsize=(16, 6.6), sharex=True, sharey=False if own else "row")
    for j, col in enumerate(COLS):
        for i, (k, yl) in enumerate((("E_MPa", "Cyclic modulus (MPa)"), ("loss_pct", "Energy lost per cycle (%)"))):
            a = ax[i, j]
            for row, mk, z in (("before", "o", 3), ("after", "s", 4)):
                d = D[(D.category == col) & (D.row == row)].dropna(subset=[k]); c = C[row]
                for pc, g in d.groupby("piece"):
                    a.plot(g.cycle, g[k], "-", marker=mk, ms=2.6, mew=0, lw=.6, color=c, alpha=.38, zorder=z)
                    if pc == "200323": a.plot(g.cycle.iloc[-1], g[k].iloc[-1], "x", color=c, ms=8, mew=2, zorder=8)
                s = d.groupby("cycle")[k].agg(["mean", "std", "count"]); nfull = s["count"].max() if len(s) else 0; u = s[(s["count"] == nfull) & (nfull >= 2)]; lo = u["mean"] - u["std"]; floor = d[k].min() * .6 if len(d) else 0
                if len(u): a.fill_between(u.index, np.maximum(lo, floor) if k == "E_MPa" and not own else np.maximum(lo, 0), u["mean"] + u["std"], color=c, alpha=.17, lw=0, zorder=2); a.plot(u.index, u["mean"], "-", color=c, lw=2.2, zorder=6)
                elif len(s) and nfull == 1: a.plot(s.index, s["mean"], "-", color=c, lw=1.6, zorder=6)
                b = B[(B.category == col) & (B.row == row)]
                for q, r in enumerate(b.itertuples()): a.plot(1 + (.9 * int(((B.category == col) & (B.row == "before")).sum()) if row == "after" else 0) + .9 * q, r.E if i == 0 else 100, "x", color=c, ms=6, mew=1.6, zorder=8, clip_on=False)
                if own is False: S.extend(dict(category=col, row=row, metric=k, cycle=cy, mean=x["mean"], sd=x["std"], n=int(x["count"])) for cy, x in s.iterrows())
            if i == 0 and not own: a.set_yscale("log"); a.set_ylim(1.2, 400); a.set_yticks([2, 5, 10, 20, 50, 100, 200]); a.set_yticklabels(["2", "5", "10", "20", "50", "100", "200"]); a.minorticks_off()
            if i == 0 and own: a.set_ylim(0, None)
            if i == 1: a.set_ylim(0, 104); a.set_xlabel("Cycle"); a.set_yticks([0, 25, 50, 75, 100])
            a.set_xlim(.3, 20.7); a.set_xticks([1, 5, 10, 15, 20]); a.grid(axis="y", color="#e6e5df", lw=.6); a.set_axisbelow(True)
            if j == 0 or own: a.set_ylabel(yl if j == 0 else "")
            if i == 0:
                N = {r: (D[(D.category == col) & (D.row == r)].piece.nunique(), int(((B.category == col) & (B.row == r)).sum())) for r in C}; parts = [f"{r} n = {a_ + b_}" + (f" ({b_} broke on load 1)" if b_ else "") for r, (a_, b_) in N.items() if a_ + b_] or [""]
                a.set_title(TT[col], fontsize=11, weight="bold", pad=30, loc="left"); a.text(0, 1.03, "\n".join(parts) + ("\nno actuated pieces tested" if not sum(N["after"]) else ""), transform=a.transAxes, fontsize=8, color="#52514e", va="bottom")
    L_ = plt.Line2D; h = [L_([], [], color=C["before"], marker="o", lw=2.2, ms=5), L_([], [], color=C["after"], marker="s", lw=2.2, ms=5), plt.Rectangle((0, 0), 1, 1, fc="#8a897f", alpha=.25), L_([], [], color="#8a897f", marker="o", lw=.6, ms=3), L_([], [], color="#52514e", marker="x", ls="", ms=7, mew=1.8)]
    fig.legend(h, ["before actuation (mean)", "after actuation (mean)", "± 1 SD across pieces", "individual pieces", "piece broke"], ncol=5, frameon=False, loc="lower center", fontsize=9.5); fig.tight_layout(rect=(0, .05, 1, 1), w_pad=1.2, h_pad=1.5)
    for e in ("png", "pdf"): fig.savefig(O / f"{name}.{e}", dpi=200)
    plt.close(fig)
draw("fig_cyclic_modulus_loss", False); draw("fig_cyclic_modulus_loss_own_axes", True)
S = pd.DataFrame(S); S.to_csv(O / "fig_cyclic_modulus_loss_summary.csv", index=False); print(S[S.cycle.isin([1, 2, 20])].round(2).pivot_table(index=["metric", "category", "row"], columns="cycle", values=["mean", "sd", "n"]).to_string()); print(B.round(1))
