"""Capacitance and ECSA for the FOUR groups on the all_pieces piece set (PPy #2 #3 #4 films, decell #2-#4, ALONG #2 #3 #4, AGAINST #2 #3;
round-1 pieces left out), with error bars. Top row: bars at 2.5 mV/s (capacitance in mF, ECSA in cm2, capacitance per volume
in F/cm3). Bottom row: capacitance and ECSA against scan rate, per-group mean +- sd, thin lines = runs.
Capacitance = average half-gap of the CV / scan rate (as in ecsa_from_cv.py); ECSA = C / C_S with C_S = 40 uF/cm2 ASSUMED
(literature 20-60), so every ECSA scales inversely with that choice. Error bars are naive: each FORCE or LENGTH run is one
measurement, bar = mean, error bar = +- 1 sd across runs.
PPy #2's FORCE run is included here (its CV is clean; it is excluded only from the stress figures). AGAINST #2 has no LENGTH export.
Outputs: results/ecsa/ecsa_four_groups.png, ecsa_four_groups_runs.csv, ecsa_four_groups_summary.csv, ecsa_four_groups_vs_rate.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS, volume_cm3
OUT = RESULTS / "ecsa"; C_S_UF_CM2 = 40.0; RATE_REF = 2.5
GROUPS = {"PPy film\n(#2, #3, #4)": ["pure_ppy_2", "pure_ppy_3", "pure_ppy_4"], "ALONG\n#2, #3, #4": ["along_2", "along_3", "along_4"], "AGAINST\n#2, #3": ["against_2", "against_3"], "Raw decell ECM\n(no PPy)": ["decell_2", "decell_3", "decell_4"]}
COL = {"PPy film\n(#2, #3, #4)": "#1a1a19", "ALONG\n#2, #3, #4": "#2a78d6", "AGAINST\n#2, #3": "#eb6834", "Raw decell ECM\n(no PPy)": "#1baf7a"}
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.color": "#e1e0d9", "axes.spines.top": False, "axes.spines.right": False})
rows = []
for grp, ss in GROUPS.items():
    for s in ss:
        for mode in ("FORCE", "LENGTH"):
            f = RESULTS / s / f"{mode}_cv_scan_rate.csv"
            if not f.exists(): continue
            d = pd.read_csv(f); d = d[~d.label.str.contains("cond") & d.half_width_uA_mean.notna()]
            for rate, g in d.groupby("rate_mV_s"):
                C = g.half_width_uA_mean.mean() / rate
                rows.append(dict(group=grp.replace("\n", " "), sample=s, piece=SAMPLES[s]["short"], run=mode, rate_mV_s=rate, C_mF=C, ECSA_cm2=C * 1e-3 / (C_S_UF_CM2 * 1e-6), C_vol_F_cm3=C * 1e-3 / volume_cm3(SAMPLES[s])))
R = pd.DataFrame(rows); R.to_csv(OUT / "ecsa_four_groups_runs.csv", index=False)
ref = R[R.rate_mV_s == RATE_REF]
S = ref.groupby("group", sort=False).agg(n_runs=("run", "size"), n_pieces=("sample", "nunique"), C_mean_mF=("C_mF", "mean"), C_sd_mF=("C_mF", "std"), ECSA_mean_cm2=("ECSA_cm2", "mean"), ECSA_sd_cm2=("ECSA_cm2", "std"), Cvol_mean=("C_vol_F_cm3", "mean"), Cvol_sd=("C_vol_F_cm3", "std")).reset_index()
S.to_csv(OUT / "ecsa_four_groups_summary.csv", index=False)
V = R.groupby(["group", "rate_mV_s"], sort=False).agg(n_runs=("run", "size"), C_mean_mF=("C_mF", "mean"), C_sd_mF=("C_mF", "std"), ECSA_mean_cm2=("ECSA_cm2", "mean"), ECSA_sd_cm2=("ECSA_cm2", "std")).reset_index()
V.to_csv(OUT / "ecsa_four_groups_vs_rate.csv", index=False)
fig, ax = plt.subplots(2, 3, figsize=(16, 10)); ax[1, 2].axis("off")
for a, key, mkey, skey, ylab, ttl in ((ax[0, 0], "C_mF", "C_mean_mF", "C_sd_mF", "capacitance (mF)", f"capacitance from the {RATE_REF:g} mV/s CV"),
                                      (ax[0, 1], "ECSA_cm2", "ECSA_mean_cm2", "ECSA_sd_cm2", "ECSA (cm2)", f"ECSA = capacitance / {C_S_UF_CM2:g} uF/cm2 (assumed)"),
                                      (ax[0, 2], "C_vol_F_cm3", "Cvol_mean", "Cvol_sd", "capacitance per volume (F/cm3)", "capacitance per piece volume (L0 x W x T)")):
    for i, grp in enumerate(GROUPS):
        g = ref[ref.group == grp.replace("\n", " ")]; m = g[key].mean(); sd = g[key].std(ddof=1) if len(g) > 1 else 0.0; c = COL[grp]
        a.bar(i, m, 0.6, color=c, alpha=0.5, edgecolor=c, lw=1.2); a.errorbar(i, m, yerr=sd, color="0.2", capsize=5, lw=1.5)
        for _, r in g.iterrows(): a.plot(i + np.random.default_rng(hash(r.piece + r.run) % 1000).uniform(-0.2, 0.2), r[key], "o" if r.run == "FORCE" else "s", color="k", ms=6, mfc="k" if r.run == "FORCE" else "white")
        a.text(i, m + sd + 0.04 * a.get_ylim()[1] if False else m + sd, f"{m:.3g} ± {sd:.2g}\nn = {len(g)} runs, {g['sample'].nunique()} piece{'s' if g['sample'].nunique() > 1 else ''}", ha="center", va="bottom", fontsize=8)
    a.set_xticks(range(len(GROUPS))); a.set_xticklabels(list(GROUPS)); a.set_ylabel(ylab); a.set_title(ttl, fontsize=9.5); a.set_ylim(0, a.get_ylim()[1] * 1.22)
ax[0, 0].plot([], [], "o", color="k", label="FORCE run"); ax[0, 0].plot([], [], "s", color="k", mfc="white", label="LENGTH run"); ax[0, 0].legend(fontsize=8, loc="upper left")
for a, key, mkey, skey, ylab in ((ax[1, 0], "C_mF", "C_mean_mF", "C_sd_mF", "capacitance (mF)"), (ax[1, 1], "ECSA_cm2", "ECSA_mean_cm2", "ECSA_sd_cm2", "ECSA (cm2)")):
    for grp in GROUPS:
        gl = grp.replace("\n", " "); c = COL[grp]
        for (s, mode), g in R[R.group == gl].groupby(["sample", "run"]):
            g = g.sort_values("rate_mV_s"); a.loglog(g.rate_mV_s, g[key], "-" if mode == "LENGTH" else ":", color=c, lw=0.8, alpha=0.4, marker="o" if mode == "LENGTH" else "s", ms=3, mfc=c if mode == "LENGTH" else "white")
        v = V[V.group == gl].sort_values("rate_mV_s"); a.errorbar(v.rate_mV_s, v[mkey], yerr=v[skey].fillna(0), fmt="D-", color=c, ms=6, lw=1.6, capsize=3, label=f"{gl}: mean ± sd across runs")
    a.set_xlabel("scan rate (mV/s)"); a.set_ylabel(ylab); a.set_title(f"{ylab.split(' (')[0]} vs scan rate (thin: runs, LENGTH solid / FORCE dotted)", fontsize=9.5)
ax[1, 1].legend(fontsize=7.5, loc="lower left")
ax[1, 2].text(0, 0.95, "Reading these\n\n- Capacitance = average half-gap of the CV loop divided by the scan rate.\n  It keeps rising towards slow scans (no plateau), so the 2.5 mV/s value\n  is a lower bound, not THE capacitance.\n- ECSA = capacitance / 40 uF/cm2, the capacitance of 1 cm2 of smooth\n  surface. 40 is an ASSUMPTION (literature 20-60 uF/cm2): every ECSA here\n  scales inversely with it. And PPy stores charge through its volume\n  (doping), so for the PPy groups this is an EQUIVALENT area, how much\n  smooth surface would store the same charge, not a literal surface.\n- Per volume is the assumption-free number: it divides by L0 x W x T.\n- Error bars: each FORCE or LENGTH run counts once; the PPy film and the\n  decell are one piece each, so their bars are run-to-run only.\n- ECSA vs scan rate is the capacitance curve rescaled, so it has the same\n  1/sqrt(rate) fall: a porous electrode that is only partly reached at\n  faster scans.", fontsize=8.4, va="top", linespacing=1.35)
fig.suptitle(f"Capacitance and ECSA, four groups on the all_pieces piece set (PPy #2 #3 #4 films, decell #2-#4, ALONG #2 #3 #4, AGAINST #2 #3); bars at {RATE_REF:g} mV/s, lines over the scan-rate series", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "ecsa_four_groups.png", dpi=150); plt.close(fig)
pd.set_option("display.width", 200); print(S.round(1).to_string(index=False))
