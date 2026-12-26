"""SI figure: the two halves of the diffusion element Z_d = R_D coth(sqrt(j w tau_D)) / sqrt(j w tau_D) (Madden + Rct circuit, before actuation), shown separately.
a  R_D = ionic resistance of the film / construct;  b  C_D = tau_D / R_D = its chemical (bulk) capacitance.   sigma_W (main figure) = R_D / sqrt(tau_D) = sqrt(R_D / C_D).
Dot = best fit; bar = every tau_D whose refit is within 5 % of the best rms (tau profile, 30 values 0.3-3000 s); arrow = bar runs to the top of the grid
(the spectrum never reaches the capacitive plateau above 10 mHz, so only a lower bound exists).  n = 3: PPy 1/4/5, ALONG 2-4, AGAINST 2-4.
Decell: no resolved diffusion element (R_D, tau_D at the fit bounds) -> text box.
Run: /opt/miniconda3/bin/python paper_figures/eis_rd_cd_si.py"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; RES = OUT.parent / "11.03.26_BIG_DATA_MARATHON/results/eis_madden"
GROUPS = {"PPy": ["pure_ppy", "pure_ppy_4", "pure_ppy_5"], "ALONG": ["along_2", "along_3", "along_4"], "AGAINST": ["against_2", "against_3", "against_4"]}
GCOL = {"PPy": "#3b3b3b", "ALONG": "#2a6fbb", "AGAINST": "#d9622b", "Decell": "#16a07a"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6,
    "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "ytick.right": True, "xtick.major.size": 0, "ytick.major.size": 2.5, "ytick.major.width": 0.6,
    "ytick.major.pad": 2, "axes.labelpad": 2, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
E = pd.read_csv(RES / "all_before_params.csv"); E = E[E.fit_on == "all"].set_index("piece")
P = pd.concat([pd.read_csv(RES / f"tau_profile{s}.csv") for s in ("", "_round1", "_round4")]).drop_duplicates(["piece", "tau"]); TMAX = P.tau.max()
rows = []
for g, ss in GROUPS.items():
    for s in ss:
        b = P[P.piece == s]; b = b[b.rms <= 1.05 * b.rms.min()]; C = b.tau / b.RD * 1e3
        rows.append(dict(group=g, piece=s, RD=E.loc[s, "R_D_ohm"], RD_lo=b.RD.min(), RD_hi=b.RD.max(), CD=E.loc[s, "C_bulk_mF"], CD_lo=C.min(), CD_hi=C.max(),
                         tau=E.loc[s, "tau_D_s"], open=bool(b.tau.max() >= TMAX)))
D = pd.DataFrame(rows); D.to_csv(OUT / "eis_rd_cd_si_data.csv", index=False, float_format="%.4g")
PAN = [("RD", "R$_D$: ionic resistance (Ω)", (30, 1e4)), ("CD", "C$_D$ = τ$_D$/R$_D$ (mF)", (10, 3e3))]
f = plt.figure(figsize=(3.9, 1.9)); W, H = f.get_size_inches()
for i, (k, lab, yl) in enumerate(PAN):
    a = f.add_axes([(0.47 + 1.85 * i) / W, 0.32 / H, 1.3 / W, 1.35 / H])
    for j, (g, ss) in enumerate(GROUPS.items()):
        d = D[D.group == g]
        for x, (_, r) in zip(j + np.array([-0.16, 0, 0.16]), d.iterrows()):
            top = yl[1] if r.open else r[k + "_hi"]; a.plot([x, x], [r[k + "_lo"], top], color=GCOL[g], lw=0.6)
            if r.open: a.annotate("", (x, yl[1]), (x, yl[1] / 1.7), arrowprops=dict(arrowstyle="-|>", color=GCOL[g], lw=0.6, mutation_scale=4))
            a.plot(x, r[k], "o", ms=2.4, mfc="white", mec=GCOL[g], mew=0.6, zorder=3)
    a.set_yscale("log"); a.minorticks_off(); a.set_ylim(*yl); a.set_xticks(range(3)); a.set_xticklabels(list(GROUPS), rotation=35, ha="right"); a.set_xlim(-0.6, 2.6)
    a.set_title(lab, pad=3)
    bx = a.inset_axes([0.58, 0.03, 0.39, 0.22]); bx.set_xticks([]); bx.set_yticks([]); [sp.set_linewidth(0.5) for sp in bx.spines.values()]
    bx.text(0.5, 0.5, "No resolved\nWarburg element\nfor decell", color=GCOL["Decell"], fontsize=4.6, linespacing=1.15, ha="center", va="center", transform=bx.transAxes)
    f.text((0.08 + 1.85 * i) / W, 1.8 / H, "ab"[i], fontsize=8, fontweight="bold")
for e in ("png", "pdf", "svg"): f.savefig(OUT / f"eis_rd_cd_si.{e}", bbox_inches="tight")
print(D.round(3).to_string())
