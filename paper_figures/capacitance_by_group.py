"""Capacitance from the CVs, by group, and a figure explaining how it is measured.

C = cathodic charge of one scan / 2 V window (marathon cv_capacitance.py, column C_Q_mF): the negative current on the +1 -> -1 V sweep is
integrated over time, Q_cath = |integral of i dt| where i < 0, and divided by the 2 V it was swept over.  One value per piece and scan rate
(mean of the LENGTH and FORCE runs where both exist).  Pieces: ALONG 2-4, AGAINST 2-3, PPy 2 & 4, decell 2-4; 5-200 mV/s (2.5 left out, as
in the CV figures).  Not normalised by size (mF).
Outputs: capacitance_by_group.{png,pdf,svg} (+ _data.csv), capacitance_method.{png,pdf,svg}
Run: /opt/miniconda3/bin/python paper_figures/capacitance_by_group.py"""
from pathlib import Path
import pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; RES = OUT.parent / "11.03.26_BIG_DATA_MARATHON/results"
GROUPS = {"ALONG": ["along_2", "along_3", "along_4"], "AGAINST": ["against_2", "against_3"], "PPy": ["pure_ppy_2", "pure_ppy_4"], "Decell": ["decell_2", "decell_3", "decell_4"]}
GCOL = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "PPy": "#3b3b3b", "Decell": "#16a07a"}
RATES = [5, 10, 20, 50, 100, 200]; OFF = {"ALONG": -0.27, "Decell": -0.27, "AGAINST": 0.0, "PPy": 0.27}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "ytick.right": True, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
def save(f, n):
    for e in ("png", "pdf", "svg"): f.savefig(OUT / f"{n}.{e}")
    plt.close(f)

# ---- (1) C by group and scan rate
c = pd.read_csv(RES / "all_pieces/cv_capacitance.csv"); name = {s: g for g, ss in GROUPS.items() for s in ss}
c = c[c["sample"].isin(name) & c.rate_mV_s.isin(RATES)]; P = c.groupby(["sample", "rate_mV_s"]).C_Q_mF.mean().reset_index(); P["group"] = P["sample"].map(name)
P.round(3).to_csv(OUT / "capacitance_by_group_data.csv", index=False)
f = plt.figure(figsize=(3.4, 2.2)); W, H = f.get_size_inches(); a = f.add_axes([0.5 / W, 0.33 / H, 2.8 / W, 1.55 / H])
for j, rt in enumerate(RATES):
    for g in GROUPS:
        v = P[(P.rate_mV_s == rt) & (P.group == g)].C_Q_mF.values
        if not len(v): continue
        x = j + OFF[g]; lo, q1, md, q3, hi = np.percentile(v, [0, 25, 50, 75, 100])
        a.add_patch(plt.Rectangle((x - 0.1, q1), 0.2, max(q3 - q1, 1e-9), facecolor=GCOL[g], alpha=0.25, edgecolor=GCOL[g], lw=0.5, zorder=2))
        a.plot([x - 0.1, x + 0.1], [md, md], color=GCOL[g], lw=1.0, zorder=3); a.plot([x, x], [lo, q1], color=GCOL[g], lw=0.5); a.plot([x, x], [q3, hi], color=GCOL[g], lw=0.5)
        a.plot([x] * len(v), v, "o", ms=1.9, mfc="white", mec=GCOL[g], mew=0.5, zorder=4)
a.set_yscale("log"); a.set_xticks(range(len(RATES))); a.set_xticklabels([f"{r:g}" for r in RATES]); a.set_xlim(-0.6, len(RATES) - 0.4); a.minorticks_off(); a.tick_params(axis="x", top=False)
a.set_xlabel("Scan rate (mV s$^{-1}$)"); a.set_ylabel("Capacitance (mF)")
h_ = [plt.Rectangle((0, 0), 1, 1, facecolor=GCOL[g], alpha=0.25, edgecolor=GCOL[g], lw=0.5) for g in GROUPS]
f.legend(h_, list(GROUPS), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.55, 1.0), handlelength=1.2)
save(f, "capacitance_by_group")
print(P.groupby(["group", "rate_mV_s"]).C_Q_mF.agg(["mean", "std", "size"]).unstack("rate_mV_s").round(1).to_string())

# ---- (2) how C is measured: ALONG 2, 5 mV/s
r = pickle.load(open(RES / "along_2/LENGTH_res.pkl", "rb")); cv = r["cv"]; cv = cv[~cv.label.str.contains("cond")]; k = int(cv.groupby("rate_mV_s").block.max()[5])
cc = r["cv_curves"][k]; E, i = cc["E"], cc["i"] / 1000.0; rt = 5 / 1000; t = np.r_[0, np.cumsum(np.abs(np.diff(E)))] / rt
j = int(np.argmin(E)); cath = np.arange(len(E)) <= j; neg = cath & (i < 0); Q = abs(np.trapezoid(np.where(neg, i, 0)[cath], t[cath]))          # mC
row = c[(c["sample"] == "along_2") & (c.rate_mV_s == 5)]
f = plt.figure(figsize=(6.6, 2.0)); W, H = f.get_size_inches()
a1 = f.add_axes([0.5 / W, 1.2 / H, 1.75 / W, 0.62 / H]); a2 = f.add_axes([0.5 / W, 0.33 / H, 1.75 / W, 0.82 / H], sharex=a1)
a1.plot(t, E, color="0.2", lw=0.8); a1.axvspan(0, t[j], color="#ececec", lw=0); a1.set_ylabel("E (V)"); plt.setp(a1.get_xticklabels(), visible=False); a1.set_yticks([-1, 0, 1])
a2.plot(t, i, color=GCOL["ALONG"], lw=0.8); a2.fill_between(t, 0, i, where=neg, color=GCOL["ALONG"], alpha=0.35, lw=0); a2.axhline(0, color="0.6", lw=0.5)
a2.axvspan(0, t[j], color="#ececec", lw=0, zorder=0); a2.set_xlabel("Time (s)"); a2.set_ylabel("Current (mA)")
a3 = f.add_axes([2.75 / W, 0.33 / H, 1.55 / W, 1.49 / H])
a3.plot(E, i, color=GCOL["ALONG"], lw=0.8); a3.fill_between(E[cath], 0, i[cath], where=i[cath] < 0, color=GCOL["ALONG"], alpha=0.35, lw=0); a3.axhline(0, color="0.6", lw=0.5)
a3.annotate("", xy=(-0.55, i[cath][np.argmin(abs(E[cath] + 0.5))]), xytext=(0.25, i[cath][np.argmin(abs(E[cath] - 0.3))]), arrowprops=dict(arrowstyle="-|>", color="0.3", lw=0.6))
a3.set_xlabel("E (V)"); a3.set_ylabel("Current (mA)"); a3.set_xlim(1.05, -1.05)
a4 = f.add_axes([4.75 / W, 0.33 / H, 1.7 / W, 1.49 / H]); a4.axis("off")
a4.text(0, 0.95, "Cathodic charge (shaded)", fontsize=7, va="top", fontweight="bold")
a4.text(0, 0.8, f"Q = ∫ |i| dt  while i < 0\n      on the +1 → −1 V sweep\n      = {Q:.0f} mC", fontsize=7, va="top")
a4.text(0, 0.42, "Capacitance", fontsize=7, va="top", fontweight="bold")
a4.text(0, 0.27, f"C = Q / ΔV = {Q:.0f} mC / 2 V\n   = {Q / 2:.0f} mF", fontsize=7, va="top")
print("method check: Q", round(Q, 1), "mC -> C", round(Q / 2, 1), "mF; stored C_Q_mF (LENGTH, FORCE mean) at 5 mV/s:", row.C_Q_mF.round(1).tolist())
save(f, "capacitance_method")
