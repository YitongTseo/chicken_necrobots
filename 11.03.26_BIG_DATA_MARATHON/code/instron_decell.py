"""Raw decell Instron pulls of 11.24-11.30, reduced by the SAME code as the marathon pieces (the loop of instron_analysis.py is executed on this test list).
Yitong 2026-12-01: grip length 3 mm unless noted; unactuated ALONG = only the files marked GOOD (213359 unmarked and 222028 MESSY are out; raw files kept).
decell #1 (11.05/11.06) is out of the comparisons.  Outputs results/instron/decell_pulls.png, decell_table.csv, decell_curves.pkl"""
import sys, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import samples
src = (Path(__file__).resolve().parent / "instron_analysis.py").read_text()
G = {"__name__": "reduction", "__file__": str(Path(__file__).resolve().parent / "instron_analysis.py")}
head, body = src.split("rows, cyc_rows, curves = [], [], {}", 1); body = body.split("tab = pd.DataFrame(rows)")[0]
exec(head, G)
D = "20211130_"
GROUPS = {"unactuated ALONG": [("214630", D + "214630_unactuated_DECELL_ALONG_7.5mmwide_0.051mmthick_3mmlong_GOOD_SAMPLE", 7.5, 0.051), ("220353", D + "220353_unactuated_DECELL_ALONG_7mmwide_3mmlong_0.095mmthick_GOOD", 7.0, 0.095),
                               ("222548", D + "222548_unactuated_DECELL+ALONG_6mmwide_3mmlong_0.093mmthick_GOOD", 6.0, 0.093)],
          "actuated ALONG": [("decell #2 11.23", "20211124_223736_DECELL_actuated_3.7mmwide_3mmlong_0.0825mmthic", 3.7, 0.0825), ("decell #3 11.27", "20211127_224033_4.5mmwide_3mmlong_0.064mmthick", 4.5, 0.064),
                       ("decell #4 11.30", D + "212053_actuated_DECELL_along_5mmwide_3mmlong_0.043mmthick", 5.0, 0.043)],
          "unactuated AGAINST": [("195103", D + "195103_uactuated_decell_AGAINST_7mmwide_3mmlong_0.061mmthick", 7.0, 0.061), ("195944", D + "195944_unactuated_DECELL_AGAINST_3.8mmwide_3mmlong_0.051mmthick", 3.8, 0.051),
                                 ("200323", D + "200323_unactuated_DECELL_AGAINST_8.5mmwide_3mm_long_0.076mmthick", 8.5, 0.076)]}
G["TESTS"] = {(n, g): (f, 3.0, w, t) for g, L in GROUPS.items() for n, f, w, t in L}
_dec = G["decode"]
def decode_last(path):                       # 200323 broke on the 4th load of its cycling (3 full cycles): its pull = the final ramp only
    d = _dec(path)
    if "200323" in str(path):
        last = np.where(d.step.values == 5)[0][-1]; d = d.iloc[last + 1:].reset_index(drop=True)
    return d
import numpy as np
G["decode"] = decode_last
exec("rows, cyc_rows, curves = [], [], {}" + body, G)
import numpy as np, pandas as pd, matplotlib.pyplot as plt
T = pd.DataFrame(G["rows"]); T.to_csv(G["OUT"] / "decell_table.csv", index=False)
pickle.dump({k: v["pull"][["strain", "stress_corr_kPa"]].iloc[::5] for k, v in G["curves"].items()}, open(G["OUT"] / "decell_curves.pkl", "wb"))
pd.DataFrame(G["cyc_rows"]).to_csv(G["OUT"] / "decell_cycles.csv", index=False)
pd.set_option("display.width", 250)
print(T[["sample", "state", "W_mm", "T_mm", "n_cycles", "load_max_mN", "zero_offset_mN", "slack_mm", "E_pull_steepest_MPa", "E_pull_10_40_MPa", "E_cyc_last_MPa", "stress_max_corr_kPa", "strain_at_max_pct", "toughness_to_max_kJ_m3", "failed", "note"]].round(2).to_string())
T.loc[T["sample"] == "200323", ["n_cycles", "note"]] = [3, "3 full cycles, broke on the 4th loading"]
T.to_csv(G["OUT"] / "decell_table.csv", index=False)
COL = ["#2a78d6", "#eb6834", "#1baf7a"]; fig = plt.figure(figsize=(18, 11)); gs = fig.add_gridspec(2, 12, height_ratios=[1.25, 1]); ax0 = None
for i, (g, L) in enumerate(GROUPS.items()):
    a = fig.add_subplot(gs[0, 4 * i:4 * i + 4], sharex=ax0, sharey=ax0); ax0 = ax0 or a
    for (n, *_), c in zip(L, COL):
        r = T[(T["sample"] == n) & (T.state == g)].iloc[0]; p = G["curves"][(n, g)]["pull"]
        a.plot(p.strain * 100, p.stress_corr_kPa / 1e3, "-" if r.n_cycles == 20 else "--", color=c, lw=1.6, label=f"{n}: {r.stress_max_corr_kPa/1e3:.2f} MPa, E {r.E_pull_steepest_MPa:.0f} MPa, {r.W_mm:g} x {r.T_mm:g} mm" + ("" if r.n_cycles == 20 else f", {int(r.n_cycles)} cycles"))
        a.plot(r.strain_at_max_pct, r.stress_max_corr_kPa / 1e3, "o", color=c)
    a.set_title(f"decell, {g}" + (" (GOOD only)" if i == 0 else "")); a.set_xlabel("strain (%)"); a.grid(alpha=.3); a.legend(fontsize=8.5, loc="upper right")
    if i == 0: a.set_ylabel("stress (MPa)")
ax0.set_xlim(0, 100); ax0.set_ylim(0, 5)
R = pd.read_csv(G["OUT"] / "along_electropol_table.csv"); R = R[R.valid]
sets = [("decell unact.\nALONG", T[T.state == "unactuated ALONG"], "#1baf7a"), ("decell act.\nALONG", T[T.state == "actuated ALONG"], "#0b7a52"), ("decell unact.\nAGAINST", T[T.state == "unactuated AGAINST"], "#a6d9c0"),
        ("PPy ALONG\nbefore", R[R.state == "unactuated"], "#2a78d6"), ("PPy ALONG\nafter", R[R.state == "actuated"], "#eb6834")]
out = []
for i, (k, rk, sc, t) in enumerate((("E_pull_steepest_MPa", "E_MPa", 1, "modulus, steepest (MPa)"), ("stress_max_corr_kPa", "UTS_MPa", 1e-3, "strength (MPa)"), ("strain_at_max_pct", "strain_at_UTS_pct", 1, "strain at max (%)"), ("toughness_to_max_kJ_m3", "toughness_kJ_m3", 1, "toughness to max (kJ/m3)"))):
    a = fig.add_subplot(gs[1, 3 * i:3 * i + 3])
    for x, (n, d, c) in enumerate(sets):
        v = d[k].values * sc if k in d else d[rk].values; a.bar(x, v.mean(), .65, yerr=v.std(ddof=1), color=c, alpha=.55, capsize=4); a.plot(x + np.linspace(-.15, .15, len(v)), v, "ko", ms=5)
        out.append(dict(group=n.replace("\n", " "), metric=t, mean=v.mean(), sd=v.std(ddof=1), n=len(v)))
    a.set_xticks(range(5)); a.set_xticklabels([n for n, *_ in sets], fontsize=7); a.set_title(t, fontsize=10); a.set_ylim(0)
fig.suptitle("Raw decell Instron pulls (11.24-11.30; 3 mm grip length). Dashed = broke before finishing 20 cycles. Decell #3 tore partway, then reloaded. Bars: mean +- sd; blue/orange = electropolymerized ALONG", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, .965)); fig.savefig(G["OUT"] / "decell_pulls.png", dpi=110)
O = pd.DataFrame(out); O.to_csv(G["OUT"] / "decell_summary.csv", index=False); print(O.round(2).to_string())
from scipy.stats import mannwhitneyu
for k in ("E_pull_steepest_MPa", "stress_max_corr_kPa", "strain_at_max_pct"): print(k, "AL vs AG p", mannwhitneyu(sets[0][1][k], sets[2][1][k]).pvalue, "unact vs act p", mannwhitneyu(sets[0][1][k], sets[1][1][k]).pvalue)
