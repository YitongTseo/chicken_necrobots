"""
Summary table of the Instron tensile tests: material x (unactuated / actuated), every cell mean +- SD (n pieces).

Reads results/instron/instron_table.csv (written by instron_analysis.py).
Pull to failure:   Young's modulus (steepest slope of the stress-strain curve), strain at break (= strain at the maximum
                   stress, slack removed), tensile strength (maximum stress), toughness (area under the curve up to the maximum).
Cyclic (20 cycles to 300 mN before the pull; only pieces that completed them):
                   cyclic stiffness at cycle 1 and cycle 20, hysteresis loss ratio = 1 - unload energy / load energy at
                   cycle 1 and cycle 20 (0 = perfectly elastic, 1 = all the work lost), slack gained over the 20 cycles.
SD is the sample SD (n - 1) across pieces; no SD where n = 1.  The test named FAILED (ALONG #3 actuated) is left out.
Two versions:  instron_summary_table.csv              every other test, including pieces that broke on the first ramp
               instron_summary_table_full_protocol.csv only pieces that completed the 20 cycles and then the pull
plus instron_summary_table.png (both versions drawn as tables).
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS, EXCLUDE_INSTRON

OUT = RESULTS / "instron"
MATERIAL = {"pure_ppy": "Pure PPy film", "along": "PPy-muscle, ALONG", "against": "PPy-muscle, AGAINST", "decell": "Raw decell ECM"}
EXCLUDE = {("along_3", "actuated")}
t = pd.read_csv(OUT / "instron_table.csv")
t = t[~t["sample"].isin(EXCLUDE_INSTRON)].copy()
t["material"] = t["sample"].map(lambda s: SAMPLES[s].get("base", s)); t["state2"] = t.state.replace({"unactuated_b": "unactuated"})
t = t[[(s, st) not in EXCLUDE for s, st in zip(t["sample"], t.state)]].copy()
t["E_MPa"] = t.E_pull_steepest_MPa; t["break_strain_pct"] = t.strain_at_max_pct; t["strength_MPa"] = t.stress_max_corr_kPa / 1e3; t["toughness_kJ_m3"] = t.toughness_to_max_kJ_m3
COLS = [("E_MPa", "Young's modulus (MPa)"), ("break_strain_pct", "Strain at break (%)"), ("strength_MPa", "Tensile strength (MPa)"), ("toughness_kJ_m3", "Toughness (kJ/m3)"),
        ("E_cyc_first_MPa", "Cyclic stiffness, cycle 1 (MPa)"), ("E_cyc_last_MPa", "Cyclic stiffness, cycle 20 (MPa)"),
        ("loss_ratio_first", "Hysteresis loss ratio, cycle 1"), ("loss_ratio_last", "Hysteresis loss ratio, cycle 20"), ("ratchet_pct", "Slack gained in 20 cycles (% strain)")]


def cell(v):
    v = v.dropna().values
    if len(v) == 0: return "-"
    f = lambda x: f"{x:.3g}" if abs(x) < 1000 else f"{x:,.0f}"
    return f(v.mean()) + (f" ± {f(v.std(ddof=1))}" if len(v) > 1 else "") + f" (n={len(v)})"


def build(d):
    rows = []
    for m, name in MATERIAL.items():
        for st in ("unactuated", "actuated"):
            g = d[(d.material == m) & (d.state2 == st)]
            if g.empty: continue
            rows.append({"Material": name, "Condition": st, "Pieces": ", ".join(SAMPLES[s]["short"] + ("*" if n == 0 else "") for s, n in zip(g["sample"], g.n_cycles)), **{lab: cell(g[k]) for k, lab in COLS}})
    return pd.DataFrame(rows)


allt = build(t); full = build(t[t.n_cycles > 0])
allt.to_csv(OUT / "instron_summary_table.csv", index=False); full.to_csv(OUT / "instron_summary_table_full_protocol.csv", index=False)
pd.set_option("display.width", 320, "display.max_columns", 30, "display.max_colwidth", 60)
print(allt.to_string(index=False)); print(); print(full.to_string(index=False))

fig, ax = plt.subplots(2, 1, figsize=(27, 8.6))
for a, d, title in ((ax[0], allt, "All tests (pieces marked * broke on the first ramp: no cyclic data, and their pull values are low)"), (ax[1], full, "Only pieces that completed 20 cycles and then the pull")):
    a.axis("off"); a.set_title(title, fontsize=11, loc="left", pad=6)
    hdr = [c.replace(" (", "\n(").replace(", cycle", ",\ncycle") for c in d.columns]
    tb = a.table(cellText=d.values, colLabels=hdr, loc="center", cellLoc="center"); tb.auto_set_font_size(False); tb.set_fontsize(8.5); tb.scale(1, 2.0)
    for (r, c), ce in tb.get_celld().items():
        ce.set_edgecolor("#c9c8c0")
        if r == 0: ce.set_facecolor("#ecebe5"); ce.set_text_props(weight="bold"); ce.set_height(ce.get_height() * 1.6)
        elif d.iloc[r - 1]["Condition"] == "actuated": ce.set_facecolor("#fbeee7")
    tb.auto_set_column_width(range(len(d.columns)))
fig.suptitle("Instron tensile tests: mean ± SD across pieces (n = number of pieces). Pull to failure at 1.5 mm/min after 20 cycles to 300 mN. Hysteresis loss ratio = 1 - unload energy / load energy (0 = perfectly elastic)", y=0.99, fontsize=11.5)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(OUT / "instron_summary_table.png", dpi=180); plt.close(fig)
print("wrote", OUT / "instron_summary_table.png")
