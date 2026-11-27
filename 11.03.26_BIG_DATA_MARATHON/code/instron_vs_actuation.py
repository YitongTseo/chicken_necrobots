"""Do the tensile properties of a piece (Instron, before = sibling piece, after = the actuated piece itself) line up with
its actuation performance?  Round-1 pieces only (the only ones with Instron data): pure PPy, ALONG, AGAINST; decell is the
no-PPy reference.  n = 3, so this is a look, not a statistic.
Outputs results/instron/instron_vs_actuation.png, blocked_stress_check.png, instron_vs_actuation_table.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS

ins = pd.read_csv(RESULTS / "instron" / "instron_table.csv")
act = pd.read_csv(RESULTS / "all_pieces" / "rounds_table.csv").set_index("sample")
PIECES = [s_ for s_ in ["pure_ppy", "along", "against", "pure_ppy_2", "along_2", "against_2"] if s_ in act.index and (ins["sample"] == s_).any()]
OUT = RESULTS / "instron"

def mech(s, state):
    rr = ins[(ins["sample"] == s) & (ins.state == state)]
    if rr.empty:
        return dict(E_MPa=np.nan, E_source="no test", UTS_kPa=np.nan, strain_at_break_pct=np.nan, cyclic_peak_strain_pct=np.nan, toughness_kJ_m3=np.nan)
    r = rr.iloc[0]
    E = r.E_cyc_last_MPa if np.isfinite(r.E_cyc_last_MPa) else r.E_pull_10_40_MPa
    return dict(E_MPa=E, E_source="cyclic 300 mN, last cycle" if np.isfinite(r.E_cyc_last_MPa) else "pull ramp 10-40 % of max (no cycles)",
                UTS_kPa=r.UTS_corr_kPa, strain_at_break_pct=r.strain_at_max_pct, cyclic_peak_strain_pct=r.peak_strain_last_pct,
                toughness_kJ_m3=r.toughness_to_max_kJ_m3)

rows = []
for s in PIECES:
    a = act.loc[s].copy()
    if s == "pure_ppy_2":   # no FORCE run for this piece: stress columns stay NaN
        pass
    for state in ("unactuated", "actuated"):
        m = mech(s, state)
        rows.append(dict(sample=s, short=SAMPLES[s]["short"], state=state, **m,
                         strain_100s_pct=a.LENGTH_step100_strain, strain_1500s_pct=a.LENGTH_step1500_strain,
                         stress_100s_kPa=a.FORCE_step100_stress, stress_1500s_kPa=a.FORCE_step1500_stress,
                         stress_per_QV=a.FORCE_step100_per_QV, strain_per_QV=a.LENGTH_step100_per_QV, tau_s=a.LENGTH_tau_s,
                         QV_100s=a.FORCE_step100_QV))
tab = pd.DataFrame(rows)
# blocked-stress check: an actuator that contracts freely by eps at zero load should push E*eps when fully blocked
for h in ("100s", "1500s"):
    tab[f"E_x_strain_{h}_kPa"] = tab.E_MPa * 1e3 * tab[f"strain_{h}_pct"] / 100
    tab[f"measured_over_E_x_strain_{h}"] = tab[f"stress_{h}_kPa"] / tab[f"E_x_strain_{h}_kPa"]
tab.to_csv(OUT / "instron_vs_actuation_table.csv", index=False)
print(tab.to_string(index=False))

# rank agreement, n = 3: reported for completeness, cannot be significant
from scipy.stats import spearmanr
print("\nSpearman rho, actuated-piece mechanics vs actuation (n = 3, NOT a test):")
A = tab[tab.state == "actuated"]
for mcol in ("E_MPa", "UTS_kPa", "strain_at_break_pct"):
    for acol in ("strain_100s_pct", "stress_100s_kPa", "stress_per_QV"):
        ok = A[[mcol, acol]].dropna()
        print(f"  {mcol:20s} vs {acol:16s} rho = {spearmanr(ok[mcol], ok[acol])[0]:+.2f}  (n = {len(ok)})")

# ---------------------------------------------------------------- figure 1: mechanics vs actuation
MECH = [("E_MPa", "Young's modulus E (MPa)"), ("UTS_kPa", "tensile strength (kPa)"), ("strain_at_break_pct", "strain at break (%)"),
        ("cyclic_peak_strain_pct", "strain at 300 mN, cycle 20 (%)")]
ACT = [("strain_100s_pct", "free strain, 100 s steps (%)"), ("stress_100s_kPa", "blocked stress, 100 s steps (kPa)"),
       ("stress_per_QV", "stress per Q_V (kPa per C/cm3)"), ("tau_s", "tau of the -1 V step (s)")]
fig, ax = plt.subplots(len(ACT), len(MECH), figsize=(17, 14))
for i, (ac, al) in enumerate(ACT):
    for j, (mc, ml) in enumerate(MECH):
        a = ax[i, j]
        for s in PIECES:
            c = SAMPLES[s]["color"]; u = tab[(tab["sample"] == s) & (tab.state == "unactuated")].iloc[0]; v = tab[(tab["sample"] == s) & (tab.state == "actuated")].iloc[0]
            r2 = SAMPLES[s]["round"] == 2
            a.plot([u[mc], v[mc]], [u[ac], v[ac]], "-", color=c, lw=1, alpha=0.5)
            a.plot(u[mc], u[ac], "o", mfc="white", mec=c, ms=8, mew=1.5, label=f"{SAMPLES[s]['short']}: sibling piece, unactuated" if i == 0 and j == 0 else None)
            a.plot(v[mc], v[ac], "D" if r2 else "s", color=c, ms=8, label=f"{SAMPLES[s]['short']}: the actuated piece, after" if i == 0 and j == 0 else None)
            pt = (v[mc], v[ac]) if np.isfinite(v[mc]) else (u[mc], u[ac])
            a.annotate(SAMPLES[s]["short"], pt, xytext=(5, 4), textcoords="offset points", fontsize=8, color=c)
        a.set_xscale("log")
        if ac in ("stress_100s_kPa", "stress_per_QV"):
            a.set_yscale("log")
        a.grid(alpha=0.3, which="both")
        if i == len(ACT) - 1: a.set_xlabel(ml)
        if j == 0: a.set_ylabel(al)
ax[0, 0].legend(fontsize=7, loc="upper left")
fig.suptitle(f"Tensile properties (Instron) vs actuation performance, {len(PIECES)} pieces (round 1 squares, round 2 diamonds). Hollow = unactuated sibling piece, filled = the actuated piece after the marathon; "
             "line joins the two states of one sample. ALONG #2 has no unactuated test; PPy #2 has no FORCE run.", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "instron_vs_actuation.png", dpi=130); plt.close(fig)

# ---------------------------------------------------------------- figure 2: blocked stress vs E x free strain
fig, ax = plt.subplots(1, 2, figsize=(12, 5.5))
for k, h in enumerate(("100s", "1500s")):
    a = ax[k]
    for s in PIECES:
        c = SAMPLES[s]["color"]
        r2 = SAMPLES[s]["round"] == 2
        for state, mk, fc in (("unactuated", "o", "white"), ("actuated", "D" if r2 else "s", c)):
            r = tab[(tab["sample"] == s) & (tab.state == state)].iloc[0]
            if not np.isfinite(r[f"E_x_strain_{h}_kPa"] * r[f"stress_{h}_kPa"]): continue
            a.plot(r[f"E_x_strain_{h}_kPa"], r[f"stress_{h}_kPa"], mk, mec=c, mfc=fc, ms=9, mew=1.5, label=f"{SAMPLES[s]['short']} (E {state})")
        r = tab[(tab["sample"] == s) & (tab.state == "actuated")].iloc[0]
        if np.isfinite(r[f"measured_over_E_x_strain_{h}"]):
            a.annotate(f"{SAMPLES[s]['short']}: {r[f'measured_over_E_x_strain_{h}']*100:.0f} % of E x strain", (r[f"E_x_strain_{h}_kPa"], r[f"stress_{h}_kPa"]),
                       xytext=(6, -12), textcoords="offset points", fontsize=8, color=c)
    lim = [1, 2e4]; a.plot(lim, lim, "k-", lw=1, label="measured = E x free strain")
    for f_, ls in ((0.1, "--"), (0.01, ":")):
        a.plot(lim, [f_ * x for x in lim], "k" + ls, lw=0.8, label=f"{f_:g} x")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(*lim); a.set_ylim(1, 2e4); a.grid(alpha=0.3, which="both")
    a.set_xlabel(f"E (Instron) x free strain (LENGTH run, {h} steps)  (kPa)"); a.set_ylabel(f"measured blocked stress (FORCE run, {h} steps)  (kPa)")
    a.set_title(f"{h} steps")
ax[0].legend(fontsize=6.5, loc="upper left", ncol=2)
fig.suptitle("Is the blocked stress what the modulus and the free strain predict?  Linear actuator theory: sigma_blocked = E x eps_free (1:1 line)", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "blocked_stress_check.png", dpi=130); plt.close(fig)
print("wrote", OUT / "instron_vs_actuation.png", OUT / "blocked_stress_check.png")
