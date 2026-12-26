"""All Instron pulls, before (top) / after (bottom) actuation, one column per category, EVERY panel on the same axes (Yitong 2026-12-01).
Columns: PPy film, PPy ALONG, PPy AGAINST, decell ALONG, decell AGAINST (unactuated only: every actuated decell is ALONG).
Run after instron_analysis.py, instron_along_electropol.py, instron_decell.py.  decell #1 excluded; unactuated decell ALONG = GOOD files.
Outputs results/instron/all_before_after.png, _zoom.png, _summary.png, .csv"""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import RESULTS, EXCLUDE_INSTRON
O = RESULTS / "instron"; T = pd.read_csv(O / "instron_table.csv"); C = pickle.load(open(O / "instron_curves.pkl", "rb")); DT = pd.read_csv(O / "decell_table.csv"); DC = pickle.load(open(O / "decell_curves.pkl", "rb"))
PAL = ["#1a1a19", "#d62728", "#2a78d6", "#d28e05", "#7b5cd6", "#1baf7a"]
rows = []
def add(col, row, name, color, p, r):
    rows.append(dict(category=col, row=row, piece=name, color=color, x=p.strain.values * 100, y=p.stress_corr_kPa.values / 1e3, E_MPa=r.E_pull_steepest_MPa, UTS_MPa=r.stress_max_corr_kPa / 1e3, strain_pct=r.strain_at_max_pct, toughness=r.toughness_to_max_kJ_m3, cycles=int(r.n_cycles), dims=f"{r.L0_mm:g} x {r.W_mm:g} x {r.T_mm:g}"))
for col, base, n in (("PPy film", "pure_ppy", 5), ("PPy ALONG", "along", 4), ("PPy AGAINST", "against", 4)):
    for i in range(1, n + 1):
        s = base if i == 1 else f"{base}_{i}"
        if s in EXCLUDE_INSTRON: continue
        for st, row, suf in (("unactuated", "before", ""), ("unactuated_b", "before", "b"), ("actuated", "after", "")):
            if (s, st) in C: add(col, row, f"#{i}{suf}", PAL[4] if suf else PAL[i - 1], C[(s, st)]["pull"], T[(T["sample"] == s) & (T.state == st)].iloc[0])
for i, s in enumerate(("against_1216a", "against_1216b")):          # 12.16 unpaired unactuated AGAINST strips (source piece unknown)
    if (s, "unactuated") in C: add("PPy AGAINST", "before", s.replace("against_", ""), PAL[4 + i], C[(s, "unactuated")]["pull"], T[(T["sample"] == s) & (T.state == "unactuated")].iloc[0])
for g, col, row in (("unactuated ALONG", "decell ALONG", "before"), ("actuated ALONG", "decell ALONG", "after"), ("unactuated AGAINST", "decell AGAINST", "before")):
    for i, r in enumerate(DT[DT.state == g].itertuples()): add(col, row, r.sample.replace("decell ", ""), PAL[i + 1], DC[(r.sample, g)], r)
# 10.14 test #0 of PPy ALONG: curve from instron_along_electropol.py's reduction
along = pickle.load(open(O / "along_0_1014.pkl", "rb"))
rows.append(dict(category="PPy ALONG", row="before", piece="#0 (10.14)", color="#1baf7a", x=along["x"], y=along["y"], E_MPa=along["E"], UTS_MPa=along["UTS"], strain_pct=along["eps"], toughness=along["tough"], cycles=20, dims=along["dims"]))
CLEAN = "--clean" in sys.argv; BAD = set(map(tuple, pd.read_csv(O / "outliers.csv").values)) if CLEAN else set()      # instron_outliers.py
if CLEAN: O = O / "outliers_removed"; O.mkdir(exist_ok=True)
D = pd.DataFrame(rows); D = D[[(a, b, c) not in BAD for a, b, c in zip(D.category, D.row, D.piece)]].reset_index(drop=True); COLS = ["PPy film", "PPy ALONG", "PPy AGAINST", "decell ALONG", "decell AGAINST"]
def grid(ymax, xmax, name, ttl):
    fig, ax = plt.subplots(2, 5, figsize=(23, 10), sharex=True, sharey=True)
    for j, col in enumerate(COLS):
        for i, row in enumerate(("before", "after")):
            a = ax[i, j]; g = D[(D.category == col) & (D.row == row)].sort_values("piece")
            if g.empty: a.axis("off"); a.text(.5, .5, "not tested:\nall actuated decell is ALONG", ha="center", va="center", transform=a.transAxes, color="0.45", fontsize=11); ax[0, j].tick_params(labelbottom=True); ax[0, j].set_xlabel("strain (%)"); continue
            for r in g.itertuples():
                a.plot(r.x, r.y, "-" if r.cycles == 20 else "--", color=r.color, lw=1.5, label=f"{r.piece}: {r.UTS_MPa:.2f} MPa, E {r.E_MPa:.0f}"); a.plot(r.strain_pct, r.UTS_MPa, "o", color=r.color, ms=5)
            a.set_xlim(0, xmax); a.set_ylim(0, ymax); a.grid(alpha=.3); a.legend(fontsize=8, loc="upper right"); a.set_title(f"{col}\n{'before actuation' if row == 'before' else 'after actuation'} (n = {len(g)})", fontsize=11)
            if j == 0: a.set_ylabel("stress (MPa)")
            if i == 1: a.set_xlabel("strain (%)")
    fig.suptitle(ttl, fontsize=11); fig.tight_layout(rect=(0, 0, 1, .97)); fig.savefig(O / name, dpi=105); plt.close(fig)
grid(18, 60, "all_before_after.png", "Instron pulls before (top) and after (bottom) actuation, all panels on the same axes. Dot = maximum; dashed = broke before finishing the 20 cycles. Legend: strength, modulus E (MPa).")
grid(6, 60, "all_before_after_zoom.png", "Same figure, y axis cut at 6 MPa on every panel (PPy films run off the top)")
fig, ax = plt.subplots(1, 4, figsize=(21, 5.5))
for a, (k, t) in zip(ax, (("E_MPa", "modulus (MPa)"), ("UTS_MPa", "strength (MPa)"), ("strain_pct", "strain at max (%)"), ("toughness", "toughness to max (kJ/m3)"))):
    for j, col in enumerate(COLS):
        for dx, row, c in ((-.2, "before", "#2a78d6"), (.2, "after", "#eb6834")):
            g = D[(D.category == col) & (D.row == row)]
            if g.empty: continue
            a.bar(j + dx, g[k].mean(), .38, color=c, alpha=.5, label=row if j == 0 else None)
            for m, r in enumerate(g.itertuples()): a.plot(j + dx + (m - (len(g) - 1) / 2) * .06, getattr(r, k), "o", color="k", mfc="k" if r.cycles == 20 else "white", ms=5)
    a.set_xticks(range(5)); a.set_xticklabels([c.replace(" ", "\n") for c in COLS]); a.set_yscale("log"); a.set_title(t); a.grid(alpha=.3, axis="y")
ax[0].legend(); fig.suptitle("Before vs after actuation, bar = mean of all pieces (log axes); hollow = broke before finishing the 20 cycles"); fig.tight_layout(); fig.savefig(O / "all_before_after_summary.png", dpi=105)
D.drop(columns=["x", "y", "color"]).to_csv(O / "all_before_after.csv", index=False)
pd.set_option("display.width", 220); print(D.drop(columns=["x", "y", "color"]).sort_values(["category", "row", "piece"]).round(2).to_string(index=False)); print(D.groupby(["category", "row"])[["E_MPa", "UTS_MPa", "strain_pct", "toughness"]].agg(["mean", "std", "count"]).round(2).to_string())
