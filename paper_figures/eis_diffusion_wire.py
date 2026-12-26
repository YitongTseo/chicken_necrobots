"""What the diffusion element Z_d = R_D coth(sqrt(jw tau))/sqrt(jw tau) of the Madden + Rct circuit says, by group (before-actuation EIS).
Z_d is a finite transmission line: R_D = total ionic resistance of the 'wire' through the film, C_D = tau/R_D = total chemical (bulk) capacitance on it.
Three panels: Warburg coefficient sigma_W = R_D/sqrt(tau) (the part of Z_d the 10 mHz data pin down for every piece), R_D, C_D.
For R_D and C_D each dot is the best fit and the bar spans every tau within 5 % of the best rms (tau profile); an arrow = the bar is open-ended
(the spectrum never reaches the capacitive plateau above 10 mHz, so R_D and C_D only have lower bounds).  Decell omitted: R_D / tau hit their bounds (no resolved Z_d).
PPy = 1, 4, 5 as in tau_vs_thickness (PPy 2's profile is degenerate).
Data: 11.03.26_BIG_DATA_MARATHON/results/eis_madden/all_before_params.csv, tau_profile{,_round1,_round4}.csv
Run: /opt/miniconda3/bin/python paper_figures/eis_diffusion_wire.py"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; RES = OUT.parent / "11.03.26_BIG_DATA_MARATHON/results/eis_madden"
GROUPS = {"PPy": ["pure_ppy", "pure_ppy_4", "pure_ppy_5"], "ALONG": ["along_2", "along_3", "along_4"], "AGAINST": ["against_2", "against_3", "against_4"]}
GCOL = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "PPy": "#3b3b3b"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6,
    "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "ytick.right": True, "xtick.major.size": 0, "ytick.major.size": 2.5, "ytick.major.width": 0.6,
    "ytick.major.pad": 2, "axes.labelpad": 2, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
E = pd.read_csv(RES / "all_before_params.csv"); E = E[E.fit_on == "all"].set_index("piece")
P = pd.concat([pd.read_csv(RES / f"tau_profile{s}.csv") for s in ("", "_round1", "_round4")]).drop_duplicates(["piece", "tau"])
TMAX = P.tau.max(); rows = []
for g, ss in GROUPS.items():
    for s in ss:
        b = P[(P.piece == s) & (P.rms <= 1.05 * P[P.piece == s].rms.min())]; C = b.tau / b.RD * 1e3; sw = b.RD / np.sqrt(b.tau)
        rows.append(dict(group=g, piece=s, T_um=E.loc[s, "T_mm"] * 1e3, sigmaW=E.loc[s, "R_D_ohm"] / np.sqrt(E.loc[s, "tau_D_s"]), sigmaW_lo=sw.min(), sigmaW_hi=sw.max(),
                         RD=E.loc[s, "R_D_ohm"], RD_lo=b.RD.min(), RD_hi=b.RD.max(), C_mF=E.loc[s, "C_bulk_mF"], C_lo=C.min(), C_hi=C.max(), open=bool(b.tau.max() >= TMAX)))
D = pd.DataFrame(rows); D.to_csv(OUT / "eis_diffusion_wire_data.csv", index=False, float_format="%.4g")
PAN = [("σ$_W$ = R$_D$/√τ (Ω s$^{-1/2}$)", "sigmaW", (0, 80), False), ("R$_D$: ionic resistance (Ω)", "RD", (30, 5e3), True), ("C$_D$ = τ/R$_D$ (mF)", "C_mF", (10, 3e3), True)]
f = plt.figure(figsize=(4.6, 1.75)); W, H = f.get_size_inches()
for i, (lab, k, yl, lg) in enumerate(PAN):
    a = f.add_axes([(0.45 + 1.5 * i) / W, 0.3 / H, 1.1 / W, 1.35 / H]); kl, kh = {"sigmaW": ("sigmaW_lo", "sigmaW_hi"), "RD": ("RD_lo", "RD_hi"), "C_mF": ("C_lo", "C_hi")}[k]
    for j, g in enumerate(GROUPS):
        d = D[D.group == g]; v = d[k].values; xs = j + np.array([-0.14, 0, 0.14])
        if k == "sigmaW":   # well-determined for every piece -> box
            lo, q1, md, q3, hi = np.percentile(v, [0, 25, 50, 75, 100])
            a.add_patch(plt.Rectangle((j - 0.28, q1), 0.56, q3 - q1, facecolor=GCOL[g], alpha=0.25, edgecolor=GCOL[g], lw=0.5))
            a.plot([j - 0.28, j + 0.28], [md, md], color=GCOL[g], lw=1.0); a.plot([j, j], [lo, q1], color=GCOL[g], lw=0.5); a.plot([j, j], [q3, hi], color=GCOL[g], lw=0.5)
        for x, (_, r) in zip(xs, d.iterrows()):
            if k != "sigmaW":
                top = yl[1] if r.open else r[kh]
                a.plot([x, x], [r[kl], top], color=GCOL[g], lw=0.6, solid_capstyle="butt")
                if r.open: a.annotate("", (x, yl[1]), (x, yl[1] / 1.6), arrowprops=dict(arrowstyle="-|>", color=GCOL[g], lw=0.6, mutation_scale=4))
            a.plot(x, r[k], "o", ms=2.2, mfc="white", mec=GCOL[g], mew=0.6, zorder=3)
    if lg: a.set_yscale("log"); a.minorticks_off()
    a.set_ylim(*yl); a.set_xticks(range(len(GROUPS))); a.set_xticklabels(list(GROUPS), rotation=30, ha="right"); a.set_xlim(-0.6, len(GROUPS) - 0.4); a.set_title(lab, pad=3)
for e in ("png", "pdf", "svg"): f.savefig(OUT / f"eis_diffusion_wire.{e}", bbox_inches="tight")
print(D.to_string(float_format=lambda v: f"{v:.3g}"))
