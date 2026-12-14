"""Per-piece table from the cyclic loading (0-force zeroing of instron_cyclic_all.py).  Rules applied to EVERY piece (Yitong left the call on 200323 / 222548, 2026-12-01):
  settled  = strain at 300 mN changes < the cutoff AND modulus < the cutoff between cycle 15 and the last cycle; a piece that is not settled stays in the table but out of the group means
  broke    = fewer than 15 cycles: no cyclic values in the means
Outputs results/instron/cyclic_table.csv, cyclic_table_groups.csv, cyclic_table.png, cyclic_modulus_compare.png"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; G0 = {"__name__": "x", "sys": sys, "__file__": str(H / "instron_cyclic_all.py")}
src = (H / "instron_cyclic_all.py").read_text().split("COLS = [")[0]
src = src.replace('D.drop(columns="color").to_csv(O / "cyclic_per_cycle.csv", index=False)', "pass").replace('pd.DataFrame(rrows).to_csv(O / "cyclic_early_breaks.csv", index=False); print(pd.DataFrame(rrows).round(3).to_string())', "pass")
ARGV, sys.argv = sys.argv, ["x"]; exec(src, G0); sys.argv = ARGV      # always build from ALL pieces; outliers are marked below
D, loops, O = G0["D"], G0["loops"], G0["O"]; A_OF = {(c, r, n): w * t for c, r, n, _, _, _, w, t in G0["L"]}; A_OF[("PPy ALONG", "before", "#0 (10.14)")] = 3.2 * .196
SETTLE = 15.0      # first set to 10 before looking, which also dropped 214630 (11.3 %) and left n = 1; the group means are written for 10 %, 15 % and no cutoff
def sec(x, y, lo, hi):
    m = (y >= lo) & (y <= hi); return np.polyfit(x[m] / 100, y[m], 1)[0] if m.sum() > 5 and np.ptp(x[m]) > 0 else np.nan
rows = []
for k, g in D.groupby(["category", "row", "piece"]):
    g = g.set_index("cycle"); last = g.index.max(); x, y, _ = loops[k][-1]; j = int(np.argmax(y)); A = A_OF[k]; s300 = .3 / A
    el = np.trapezoid(y[:j + 1], x[:j + 1] / 100) * 1e3; eu = -np.trapezoid(y[j:], x[j:] / 100) * 1e3; c15 = 15 if 15 in g.index else None
    de = 100 * (g.peak_strain_pct[last] / g.peak_strain_pct[c15] - 1) if c15 else np.nan; dE = 100 * (g.E_MPa[last] / g.E_MPa[c15] - 1) if c15 else np.nan
    E = g.E_MPa; st = E.index[(np.abs(E / E[last] - 1) < .05)]; 
    rows.append(dict(category=k[0], row=k[1], piece=k[2], cycles=last, area_mm2=A, stress_at_300mN_MPa=s300, E_300_MPa=E[last], E_common_MPa=sec(x[:j + 1], y[:j + 1], .1, .3), E_low_MPa=sec(x[:j + 1], y[:j + 1], .1 * s300, .35 * s300), E_high_MPa=sec(x[:j + 1], y[:j + 1], .7 * s300, s300),
        E_unload_MPa=sec(x[j:], y[j:], .7 * s300, .95 * s300), k_N_per_mm=E[last] * A / g.taut_mm[last], strain_300_pct=g.peak_strain_pct[last], loss_frac=g.loss[last], energy_in_kJ_m3=el, energy_lost_kJ_m3=el - eu, loss_c2=g.loss.get(2, np.nan), E_c2=E.get(2, np.nan), stiffen_c2_last_pct=100 * (E[last] / E.get(2, np.nan) - 1), cycles_to_5pct=int(st.min()),
        slack_growth_c2_last_pct=(g.zero_ext_mm[last] - g.zero_ext_mm.get(2, np.nan)) / (g.taut_mm[last] - g.zero_ext_mm[last]) * 100, dstrain_c15_pct=de, dE_c15_pct=dE, settled=bool(c15 and abs(de) < SETTLE and abs(dE) < SETTLE)))
R = pd.DataFrame(rows); R["strain_stiffening"] = R.E_high_MPa / R.E_low_MPa; R["status"] = np.where(R.cycles < 15, "broke while cycling", np.where(R.settled, "ok", "not settled"))
R.loc[R.area_mm2 * 300 < 60, "E_common_MPa"] = np.nan        # 0.3 MPa is < 60 mN there (thin films): toe of the curve, not a modulus
m = R.piece == "200323"; c2 = D[(D.piece == "200323") & (D.cycle == 2)].iloc[0]
for k_, v_ in dict(E_300_MPa=c2.E_MPa, loss_frac=c2.loss, strain_300_pct=c2.peak_strain_pct, cycles=2).items(): R.loc[m, k_] = v_     # last cycle before it started tearing
for k_ in ("E_common_MPa", "E_low_MPa", "E_high_MPa", "E_unload_MPa", "k_N_per_mm", "energy_in_kJ_m3", "energy_lost_kJ_m3", "stiffen_c2_last_pct", "slack_growth_c2_last_pct", "strain_stiffening", "cycles_to_5pct"): R.loc[m, k_] = np.nan
R.loc[m, "status"] = "tore on cycle 3 (cycle 2 shown)"
T1, T2 = pd.read_csv(O / "instron_table.csv"), pd.read_csv(O / "decell_table.csv"); sid = lambda col, n: {"PPy ALONG": "along", "PPy AGAINST": "against"}[col] + ("" if n == "#1" else "_" + n[1:])
B = []
for col, row, n in G0["none"]:
    r = T2[T2["sample"] == n].iloc[0] if col.startswith("decell") else T1[(T1["sample"] == sid(col, n)) & (T1.state == ("unactuated" if row == "before" else "actuated"))].iloc[0]
    B.append(dict(category=col, row=row, piece=n, cycles=0, area_mm2=r.area_mm2, E_ramp_MPa=r.E_pull_steepest_MPa, status="broke on 1st ramp"))
R = pd.concat([R, pd.DataFrame(B)], ignore_index=True).sort_values(["category", "row", "piece"], key=lambda c: c.map({"before": 0, "after": 1}) if c.name == "row" else c)
R.to_csv(O / "cyclic_table.csv", index=False)
K = {"E_300_MPa": "modulus 100-300 mN (MPa)", "E_common_MPa": "modulus 0.1-0.3 MPa (MPa)", "E_unload_MPa": "unloading modulus (MPa)", "loss_frac": "energy lost per cycle", "strain_300_pct": "strain at 300 mN (%)", "stiffen_c2_last_pct": "stiffening, cycle 2 to last (%)", "slack_growth_c2_last_pct": "permanent stretch, cycle 2 to last (%)"}
if "--clean" in sys.argv:
    BAD = set(map(tuple, pd.read_csv(O / "outliers.csv").values)); R.loc[[(a, b, c) in BAD for a, b, c in zip(R.category, R.row, R.piece)], "status"] = "OUTLIER (removed)"; O = O / "outliers_removed"; O.mkdir(exist_ok=True); R.to_csv(O / "cyclic_table.csv", index=False)
cut = {"no cutoff": (R.cycles >= 15) & ~R.status.str.contains("OUTLIER"), "15 % (headline)": R.status == "ok", "10 %": (R.status == "ok") & (R.dstrain_c15_pct.abs() < 10) & (R.dE_c15_pct.abs() < 10)}
out = []
for nm, mk in cut.items():
    for (c, r), g in R[mk].groupby(["category", "row"]):
        for k_, t in K.items(): v = g[k_].dropna(); out.append(dict(cutoff=nm, category=c, row=r, metric=t, mean=v.mean(), sd=v.std(ddof=1), n=len(v)))
GR = pd.DataFrame(out); GR.to_csv(O / "cyclic_table_groups.csv", index=False); pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
GR["s"] = [f"{a:.2f} +- {b:.2f} ({n})" for a, b, n in zip(GR["mean"], GR.sd, GR.n)]
print(GR[GR.cutoff == "15 % (headline)"].pivot(index=["category", "row"], columns="metric", values="s").to_string()); print(GR[(GR.category == "decell ALONG") & GR.metric.isin(list(K.values())[:2] + list(K.values())[3:5])].pivot(index=["row", "metric"], columns="cutoff", values="s").to_string())
import matplotlib.pyplot as plt
pp = []
for (c, n), g in R[R.status == "ok"].groupby(["category", "piece"]):
    g = g.set_index("row")
    if {"before", "after"} <= set(g.index) and not c.startswith("decell"): pp.append(dict(category=c, piece=n, **{f"{k_} after/before": g.loc["after", k_] / g.loc["before", k_] for k_ in ("E_300_MPa", "E_unload_MPa", "loss_frac", "strain_300_pct")}))
print(pd.DataFrame(pp).round(2).to_string()); pd.DataFrame(pp).to_csv(O / "cyclic_table_pairs.csv", index=False)
fm = lambda v, d=1: "" if pd.isna(v) else f"{v:.{d}f}"
TB = [[r.category, r.row, r.piece, "" if pd.isna(r.cycles) else int(r.cycles), fm(r.E_300_MPa), fm(r.E_common_MPa), fm(r.E_unload_MPa), fm(r.E_ramp_MPa), fm(r.k_N_per_mm, 2), fm(r.strain_300_pct), fm(100 * r.loss_frac, 0), fm(r.energy_lost_kJ_m3, 2), fm(r.stiffen_c2_last_pct, 0), fm(r.slack_growth_c2_last_pct, 2), fm(r.strain_stiffening, 2), r.status] for r in R.itertuples()]
fig, a = plt.subplots(figsize=(24, 11.5)); a.axis("off")
t = a.table(cellText=TB, colLabels=["category", "row", "piece", "cycles", "E, 100-300 mN\n(MPa)", "E, 0.1-0.3 MPa\n(MPa)", "E unloading\n(MPa)", "E first ramp\n(MPa)", "stiffness\n(N/mm)", "strain at\n300 mN (%)", "energy lost\n(%)", "energy lost\n(kJ/m3)", "stiffening\nc2-last (%)", "perm. stretch\nc2-last (%)", "E high / E low\nin cycle", "status"], loc="center", cellLoc="center", colWidths=[.085, .045, .065, .04] + [.06] * 11 + [.14])
t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 1.35); TC = {"PPy film": "#eeeeee", "PPy ALONG": "#dfeaf8", "PPy AGAINST": "#fbe6dc", "decell ALONG": "#d9f2e6", "decell AGAINST": "#eef8f2"}
for (i, j), cell in t.get_celld().items():
    cell.set_edgecolor("#cccccc")
    if i == 0: cell.set_height(cell.get_height() * 1.6); cell.set_text_props(weight="bold")
    else: cell.set_facecolor(TC[TB[i - 1][0]]); (cell.set_text_props(color="#999999") if TB[i - 1][-1] != "ok" else None)
a.set_title("Cyclic loading, last cycle, slack removed (zeroed at 0 force). Grey = not in the averages", fontsize=12); fig.tight_layout(); fig.savefig(O / "cyclic_table.png", dpi=100); plt.close(fig)
COLS = ["PPy film", "PPy ALONG", "PPy AGAINST", "decell ALONG", "decell AGAINST"]; P = list(K.items())[:6]
fig, ax = plt.subplots(2, 3, figsize=(21, 11))
for a, (k_, ttl) in zip(ax.flat, P):
    for j, c in enumerate(COLS):
        for dx, row, co in ((-.2, "before", "#2a78d6"), (.2, "after", "#eb6834")):
            g = R[(R.category == c) & (R.row == row)]; v = g[g.status == "ok"][k_].dropna()
            if len(v): a.bar(j + dx, v.mean(), .38, yerr=v.std(ddof=1) if len(v) > 1 else None, color=co, alpha=.45, capsize=3, label=row if j == 0 else None); a.text(j + dx, 0, f"n={len(v)}", ha="center", va="bottom", fontsize=7)
            for m_, r in enumerate(g.itertuples()):
                val = getattr(r, k_)
                if not pd.isna(val): a.plot(j + dx + (m_ - (len(g) - 1) / 2) * .05, val, "o", color="k", mfc="k" if r.status == "ok" else "white", ms=5)
    a.set_xticks(range(5)); a.set_xticklabels(COLS); a.set_title(ttl); a.grid(alpha=.3, axis="y")
ax[0, 0].legend(); fig.suptitle("Cyclic loading, last cycle, slack removed: bar = mean +- sd of settled pieces, hollow = shown but not averaged (222548 not settled, 200323 tore)"); fig.tight_layout(); fig.savefig(O / "cyclic_modulus_compare.png", dpi=95)
