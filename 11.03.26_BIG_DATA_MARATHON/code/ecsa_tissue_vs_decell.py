"""
Capacitance and ECSA with error bars for the round-2 tissue pieces and the decell control.

Groups: ALONG (#2, #3, #4), AGAINST (#2, #3) and raw decell ECM.  The first ALONG and AGAINST pieces (round 1, different
polymerisation protocol) are left out, for both their FORCE and LENGTH runs.
Capacitance = average half-gap of the 2.5 mV/s CV / scan rate (as in ecsa_from_cv.py); ECSA = capacitance / C_S (assumed).
Error bars are NAIVE: every run (FORCE or LENGTH) counts as one measurement, bar = mean, error bar = +- 1 SD across runs.
AGAINST #2 has only its FORCE run (no potentiostat record for LENGTH); decell is one piece measured in two runs, so its
error bar is run-to-run repeatability, not piece-to-piece spread.  The per-piece numbers are in the CSV.
Outputs: results/ecsa/ecsa_tissue_vs_decell.png, ecsa_tissue_vs_decell_runs.csv, ecsa_tissue_vs_decell_summary.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS

OUT = RESULTS / "ecsa"; C_S_UF_CM2 = 40.0; RATE_REF = 2.5
GROUPS = {"ALONG": ["along_2", "along_3", "along_4"], "AGAINST": ["against_2", "against_3"], "Raw decell ECM\n(no PPy)": ["decell"]}
COL = {"ALONG": SAMPLES["along"]["color"], "AGAINST": SAMPLES["against"]["color"], "Raw decell ECM\n(no PPy)": SAMPLES["decell"]["color"]}
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True, "grid.color": "#e1e0d9", "axes.spines.top": False, "axes.spines.right": False})

rows = []
for g, ids in GROUPS.items():
    for s in ids:
        for mode in ("FORCE", "LENGTH"):
            f = RESULTS / s / f"{mode}_cv_scan_rate.csv"
            if not f.exists(): continue
            d = pd.read_csv(f); d = d[~d.label.str.contains("cond") & d.half_width_uA_mean.notna() & (d.rate_mV_s == RATE_REF)]
            if d.empty: continue
            C = d.half_width_uA_mean.mean() / RATE_REF
            rows.append(dict(group=g.replace("\n", " "), key=g, piece=SAMPLES[s]["short"], run=mode, C_mF=C, ECSA_cm2=C * 1e-3 / (C_S_UF_CM2 * 1e-6)))
runs = pd.DataFrame(rows); runs.drop(columns="key").to_csv(OUT / "ecsa_tissue_vs_decell_runs.csv", index=False)
summ = runs.groupby("group", sort=False).agg(n_runs=("run", "size"), n_pieces=("piece", "nunique"), C_mean_mF=("C_mF", "mean"), C_sd_mF=("C_mF", "std"), ECSA_mean_cm2=("ECSA_cm2", "mean"), ECSA_sd_cm2=("ECSA_cm2", "std")).reset_index()
pp = runs.groupby(["group", "piece"], sort=False).C_mF.mean().groupby("group", sort=False).agg(C_piece_mean_mF="mean", C_piece_sd_mF="std").reset_index()
summ = summ.merge(pp, on="group"); summ.to_csv(OUT / "ecsa_tissue_vs_decell_summary.csv", index=False)
pd.set_option("display.width", 220); print(runs.drop(columns="key").round(1).to_string(index=False)); print(summ.round(1).to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.8))
for a, key, ylab, title in ((ax[0], "C_mF", "capacitance (mF)", f"Capacitance from the {RATE_REF:g} mV/s CV"), (ax[1], "ECSA_cm2", "ECSA (cm2)", f"ECSA = capacitance / {C_S_UF_CM2:g} uF/cm2 (assumed)")):
    for i, g in enumerate(GROUPS):
        d = runs[runs.key == g]; v = d[key].values; mean = v.mean(); sd = v.std(ddof=1)
        a.bar(i, mean, 0.6, color=COL[g], alpha=0.5, edgecolor=COL[g], lw=1.3); a.errorbar(i, mean, yerr=sd, color="0.15", capsize=7, lw=1.4, zorder=3)
        for k, (_, r) in enumerate(d.iterrows()):
            a.plot(i + (k - (len(d) - 1) / 2) * 0.085, r[key], "o" if r.run == "FORCE" else "s", color="0.1", ms=5.5, mfc="0.1" if r.run == "FORCE" else "white", mew=1.1, zorder=4)
        a.text(i, max(mean + sd, v.max()) + 0.04 * runs[key].max(), f"{mean:.3g} ± {sd:.2g}\nn = {len(v)} runs, {d.piece.nunique()} piece" + ("s" if d.piece.nunique() > 1 else ""), ha="center", va="bottom", fontsize=9)
    a.set_xticks(range(len(GROUPS))); a.set_xticklabels([f"{g}\n" + ", ".join(p.split(" ")[-1] for p in runs[runs.key == g].piece.unique()) if "decell" not in g else g for g in GROUPS]); a.set_ylabel(ylab); a.set_title(title, fontsize=10.5)
    a.set_ylim(0, runs[key].max() * 1.32)
h = [plt.Line2D([], [], marker="o", ls="", color="0.1", ms=6, label="FORCE run"), plt.Line2D([], [], marker="s", ls="", color="0.1", mfc="white", ms=6, label="LENGTH run")]
ax[0].legend(handles=h, fontsize=8.5, loc="upper right")
fig.suptitle("Round-2 PPy-infused tissue vs the decell control: bar = mean, error bar = +- 1 SD across runs (each FORCE or LENGTH run counted once), points = runs.\n"
             "First ALONG and AGAINST pieces left out. Decell is one piece, so its error bar is run-to-run only", y=0.995, fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(OUT / "ecsa_tissue_vs_decell.png", dpi=200); plt.close(fig)
print("wrote", OUT / "ecsa_tissue_vs_decell.png")

# ---- the same at every scan rate: mean line per group, shaded band = +- 1 SD across runs (naive, as above)
rr = []
for g, ids in GROUPS.items():
    for s_ in ids:
        for mode in ("FORCE", "LENGTH"):
            f = RESULTS / s_ / f"{mode}_cv_scan_rate.csv"
            if not f.exists(): continue
            d = pd.read_csv(f); d = d[~d.label.str.contains("cond") & d.half_width_uA_mean.notna()]
            for rate, q in d.groupby("rate_mV_s"):
                C = q.half_width_uA_mean.mean() / rate
                rr.append(dict(group=g.replace("\n", " "), key=g, piece=SAMPLES[s_]["short"], run=mode, rate_mV_s=rate, C_mF=C, ECSA_cm2=C * 1e-3 / (C_S_UF_CM2 * 1e-6)))
rr = pd.DataFrame(rr)
by = rr.groupby(["group", "key", "rate_mV_s"], sort=False).agg(n_runs=("run", "size"), n_pieces=("piece", "nunique"), C_mean_mF=("C_mF", "mean"), C_sd_mF=("C_mF", "std"),
                                                              ECSA_mean_cm2=("ECSA_cm2", "mean"), ECSA_sd_cm2=("ECSA_cm2", "std")).reset_index().sort_values(["group", "rate_mV_s"])
by.drop(columns="key").to_csv(OUT / "ecsa_tissue_vs_decell_vs_rate.csv", index=False); print(by.drop(columns="key").round(2).to_string(index=False))
fig, ax = plt.subplots(1, 2, figsize=(13.5, 6))
for a, mk, sk, ylab, title in ((ax[0], "C_mean_mF", "C_sd_mF", "apparent capacitance = half gap / scan rate (mF)", "Capacitance vs scan rate"),
                               (ax[1], "ECSA_mean_cm2", "ECSA_sd_cm2", "apparent ECSA (cm2)", f"ECSA = capacitance / {C_S_UF_CM2:g} uF/cm2 (assumed) vs scan rate")):
    for g in GROUPS:
        d = by[by.key == g]; c = COL[g]; lo = np.clip(d[mk] - d[sk], d[mk] * 0.05, None)
        a.fill_between(d.rate_mV_s, lo, d[mk] + d[sk], color=c, alpha=0.2, lw=0)
        a.errorbar(d.rate_mV_s, d[mk], yerr=[d[mk] - lo, d[sk]], fmt="o-", color=c, ms=5, lw=1.5, capsize=3, elinewidth=1,
                   label=f"{g.replace(chr(10), ' ')} (n = {int(d.n_runs.max())} runs, {int(d.n_pieces.max())} piece" + ("s" if d.n_pieces.max() > 1 else "") + ")")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xticks(sorted(by.rate_mV_s.unique())); a.set_xticklabels([f"{x:g}" for x in sorted(by.rate_mV_s.unique())]); a.minorticks_off()
    a.set_xlabel("scan rate (mV/s)"); a.set_ylabel(ylab); a.set_title(title, fontsize=10.5); a.legend(fontsize=8.5, loc="lower left")
fig.suptitle("Round-2 PPy-infused tissue vs the decell control at every scan rate: line = mean, band and bars = +- 1 SD across runs (each FORCE or LENGTH run counted once).\n"
             "The slowest scan is closest to the true capacitance; the fall towards fast scans is the material not having time to charge", y=0.995, fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(OUT / "ecsa_tissue_vs_decell_vs_rate.png", dpi=200); plt.close(fig)
print("wrote", OUT / "ecsa_tissue_vs_decell_vs_rate.png")
