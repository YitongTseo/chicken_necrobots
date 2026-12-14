"""How far each CV loop is from closing ON ITS OWN, before the straight-line corrections used in cv_four_panel.py.
Per piece and scan rate (last non-conditioning scan; scans run +1 -> -1 -> +1 V):
  strain, stress : end - start of the uncorrected lever signal (2 s medians at each end)        -> drift of the baseline over one scan
  j              : current at the end - current at the start, both at +1 V (start-up samples dropped)
  Q              : net charge of the scan = integral of i dt over the whole scan (anodic > 0)
Figure 1 (loop_closure_relative): non-closure as % of the loop height (max - min AFTER the correction): 0 = closes by itself.
Figure 2 (loop_closure_per_time): strain / stress gap and net charge divided by the scan duration: drift rate and mean net current (mA cm-3).
          A rate-independent process (constant leak current, constant creep) gives a flat line here and a rising one in figure 1.
Colours = group, markers per group; thin lines join each piece's rates. Open markers / shaded = rates run as ONE scan (2.5, 5, 10 mV/s, each
following a different rate), filled = 2nd of two scans at that rate.  Decell is left out of the strain / stress % panels (no actuation loop to divide by).
Run: /opt/miniconda3/bin/python paper_figures/supplement_cv/loop_closure.py"""
from pathlib import Path
import pickle, numpy as np, pandas as pd, matplotlib
from matplotlib.colors import LogNorm
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; SRC = OUT.parents[1] / "11.03.26_BIG_DATA_MARATHON/results"
import sys as _sys; _sys.path.insert(0, str(OUT.parent)); from piece_set import GROUPS, uses
src = (OUT / "cv_four_panel.py").read_text(); exec(src[src.index("NAME = {"):src.index("def load(")])
exec(src[src.index("def startup("):src.index("D, NET = {}, []")])
RATES = [2.5, 5, 10, 20, 50, 100, 200]          # this figure keeps every scan rate, including 2.5 mV/s
GCOL = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "PPy": "#3b3b3b", "Decell": "#16a07a"}; GMK = {"ALONG": "o", "AGAINST": "s", "PPy": "^", "Decell": "D"}
J_FROM_FORCE = {"against_2"}
def scans(s, mode):
    p = SRC / s / f"{mode}_res.pkl"
    if not p.exists() or not uses(s, mode): return None
    r = pickle.load(open(p, "rb")); cv = r["cv"]; cv = cv[~cv.label.str.contains("cond")]; last = cv.groupby("rate_mV_s").block.max()
    if not set(RATES) <= set(last.index): return None
    return r, {rt: r["cv_curves"][int(last[rt])] for rt in RATES}
rows = []
for g, ss in GROUPS.items():
    for s in ss:
        L, F = scans(s, "LENGTH"), scans(s, "FORCE"); EL = F if s in J_FROM_FORCE else L
        for rt in RATES:
            row = dict(group=g, piece=NAME[s], rate_mV_s=rt)
            for q, run in (("strain", L), ("stress", F)):
                if run is None: continue
                r, c = run[0], run[1][rt]; t, yn = r["t_sc"], r["yn_sc"]
                end = lambda tc: np.median(yn[(t >= tc - 1) & (t <= tc + 1)])
                row[f"{q}_gap"] = end(c["t"][-1]) - end(c["t"][0]); row[f"{q}_height"] = np.ptp(c["y"] * float(r["meta"]["norm"])); row["T_s"] = c["t"][-1] - c["t"][0]
            if EL is None: rows.append(row); continue
            r, c = EL[0], EL[1][rt]; k0 = startup(c["i"]); vol = float(r["meta"]["vol_cm3"]); i = c["i"][k0:] * 1e-6 / vol; E = c["E"][k0:]
            tt = np.r_[0, np.cumsum(np.abs(np.diff(E)))] / (rt / 1000); Qr = np.r_[0, np.cumsum(0.5 * (i[1:] + i[:-1]) * np.diff(tt))]
            row.update(j_gap=i[-1] - i[0], j_height=np.ptp(i), Q_gap=Qr[-1], Q_height=np.ptp(Qr - Qr[-1] * tt / tt[-1]), T_pot_s=tt[-1])
            rows.append(row)
T = pd.DataFrame(rows)
for q in ("strain", "stress", "j", "Q"): T[f"{q}_rel_pct"] = T[f"{q}_gap"] / T[f"{q}_height"] * 100
T["strain_per_h"] = T.strain_gap / T.T_s * 3600; T["stress_per_h"] = T.stress_gap / T.T_s * 3600; T["Q_mean_mA_cm3"] = T.Q_gap / T.T_pot_s * 1e3; T["j_per_h"] = T.j_gap / T.T_pot_s * 3600
T.round(4).to_csv(OUT / "loop_closure.csv", index=False)
SINGLE = {2.5, 5, 10}          # one scan only at these rates; 20-200 mV/s were run twice and the 2nd scan is used
def fig(cols, labels, name, ylims, skip_decell=()):
    n = len(cols); f = plt.figure(figsize=(0.45 + 1.6 * n, 1.95)); W, H = f.get_size_inches(); ax = [f.add_axes([(0.45 + 1.6 * i) / W, 0.33 / H, 1.22 / W, 1.35 / H]) for i in range(n)]
    for a, c, lab, yl in zip(ax, cols, labels, ylims):
        for (g, p), d in T.groupby(["group", "piece"], sort=False):
            if g == "Decell" and c in skip_decell: continue
            d = d.dropna(subset=[c]); a.plot(d.rate_mV_s, d[c], color=GCOL[g], lw=0.5, alpha=0.55, zorder=1)
            for single in (True, False):
                e = d[d.rate_mV_s.isin(SINGLE) == single]; a.plot(e.rate_mV_s, e[c], ls="", marker=GMK[g], ms=2.8, mfc="white" if single else GCOL[g], mec=GCOL[g], mew=0.6, zorder=2, clip_on=False)
        a.axhline(0, color="0.6", lw=0.5, zorder=0); a.axvspan(1.9, 14, color="0.94", lw=0, zorder=-1); a.set_xscale("log"); a.set_xlim(1.9, 260)
        a.set_xticks([2.5, 10, 50, 200]); a.set_xticklabels(["2.5", "10", "50", "200"]); a.minorticks_off(); a.set_ylim(*yl)
        a.set_xlabel("Scan rate (mV s$^{-1}$)"); a.set_ylabel(lab)
        out = T[c][(T.group != "Decell") | (c not in skip_decell)].dropna(); assert out.between(*yl).all(), (c, out.min(), out.max())
    h = [plt.Line2D([], [], color=GCOL[g], marker=GMK[g], lw=0.5, ms=3, mec=GCOL[g]) for g in GCOL] + [plt.Line2D([], [], ls="", marker="o", ms=3, mfc="white", mec="0.3", mew=0.6), plt.Line2D([], [], ls="", marker="o", ms=3, mfc="0.3", mec="0.3")]
    f.legend(h, list(GCOL) + ["single scan (shaded)", "2nd of two scans"], loc="upper center", ncol=6, frameon=False, handlelength=1.5, columnspacing=1.0, bbox_to_anchor=(0.5, 1.0))
    for e in ("png", "pdf", "svg"): f.savefig(OUT / f"{name}.{e}")
    plt.close(f)
fig(["strain_rel_pct", "stress_rel_pct", "j_rel_pct", "Q_rel_pct"], ["Strain gap (% of loop)", "Stress gap (% of loop)", "j gap (% of loop)", "Net charge (% of loop)"], "loop_closure_relative",
    [(-100, 40), (-250, 60), (-30, 20), (-40, 100)], skip_decell=("strain_rel_pct", "stress_rel_pct"))
fig(["strain_per_h", "stress_per_h", "Q_mean_mA_cm3"], ["Strain drift (% h$^{-1}$)", "Stress drift (kPa h$^{-1}$)", "Mean net current (mA cm$^{-3}$)"], "loop_closure_per_time",
    [(-15, 2), (-600, 1500), (-100, 500)])
pd.set_option("display.width", 250)
for c in ("strain_rel_pct", "stress_rel_pct", "j_rel_pct", "Q_rel_pct", "Q_mean_mA_cm3", "strain_per_h"):
    print(c); print(T.pivot_table(index="piece", columns="rate_mV_s", values=c, sort=False).round(1).to_string())
