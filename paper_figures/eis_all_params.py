"""Every fitted EIS parameter (before actuation, Madden + Rct circuit, all-points fit) by group, decell included, plus a model-free capacitance.
Top row: raw values.  Bottom row: normalised by the wetted area A = L0 x W (one face; Yitong 2026-12-16: L0 is the wetted length).
Rs is not area-normalised: it equals the bare-Pt cell resistance (grey band = the two Pt controls), i.e. it is the cell, not the material.
C10 = 1/(2 pi f |Z''|) at 10 mHz, straight from the spectrum (no model).  R_D, tau_D, C_D: dot = best fit, bar = tau within 5 % of best rms,
arrow = open-ended (lower bound only).  Decell: R_D / tau_D hit the fit bounds (no resolved diffusion element) -> 'n.r.'.
n = 3 per type: ALONG 2-4, AGAINST 2-4, PPy 1/4/5 (as tau_vs_thickness; PPy 2's tau is degenerate), decell 2-4.
Second figure eis_film_capacitance_scaling: all six PPy films, C10 per area and per volume vs thickness.
Run: /opt/miniconda3/bin/python paper_figures/eis_all_params.py"""
from pathlib import Path
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; M = OUT.parent / "11.03.26_BIG_DATA_MARATHON"; RES = M / "results"
sys.path.insert(0, str(M / "code")); from samples import SAMPLES
GROUPS = {"PPy": ["pure_ppy", "pure_ppy_4", "pure_ppy_5"], "ALONG": ["along_2", "along_3", "along_4"], "AGAINST": ["against_2", "against_3", "against_4"], "Decell": ["decell_2", "decell_3", "decell_4"]}
GCOL = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "PPy": "#3b3b3b", "Decell": "#16a07a"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6,
    "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "ytick.right": True, "xtick.major.size": 0, "ytick.major.size": 2.5, "ytick.major.width": 0.6,
    "ytick.major.pad": 2, "axes.labelpad": 2, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
E = pd.read_csv(RES / "eis_madden/all_before_params.csv"); E = E[E.fit_on == "all"].set_index("piece")
P = pd.concat([pd.read_csv(RES / f"eis_madden/tau_profile{s}.csv") for s in ("", "_round1", "_round4")]).drop_duplicates(["piece", "tau"]); TMAX = P.tau.max()
SP = pd.read_csv(RES / "eis/eis_spectra.csv"); SP = SP[SP.stage == "before"]
PA = pd.read_csv(RES / "eis/platinum_spectra_all.csv"); PT_RS = [g[g.stage == "before"].sort_values("f_Hz").Zre_ohm.iloc[-1] for _, g in PA.groupby("pt")]
def c10(s): r = SP[SP["sample"] == s].sort_values("f_Hz").iloc[0]; return 1 / (2 * np.pi * r.f_Hz * abs(r.Zim_ohm)) * 1e3      # mF
def area(s): return SAMPLES[s]["L0_mm"] * SAMPLES[s]["W_mm"] / 100                                                             # cm2
rows = []
for g, ss in GROUPS.items():
    for s in ss:
        A = area(s); d = dict(group=g, piece=s, A_cm2=A, T_um=SAMPLES[s]["T_mm"] * 1e3, Rs=E.loc[s, "Rs_ohm"], Rct=E.loc[s, "Rct_ohm"], C10=c10(s), n_cpe=E.loc[s, "n_cpe"], resolved=g != "Decell")
        b = P[P.piece == s]; b = b[b.rms <= 1.05 * b.rms.min()]
        if d["resolved"]:
            d.update(RD=E.loc[s, "R_D_ohm"], RD_lo=b.RD.min(), RD_hi=b.RD.max(), tau=E.loc[s, "tau_D_s"], tau_lo=b.tau.min(), tau_hi=b.tau.max(), CD=E.loc[s, "C_bulk_mF"],
                     CD_lo=(b.tau / b.RD).min() * 1e3, CD_hi=(b.tau / b.RD).max() * 1e3, sW=E.loc[s, "R_D_ohm"] / np.sqrt(E.loc[s, "tau_D_s"]), open=bool(b.tau.max() >= TMAX))
        rows.append(d)
D = pd.DataFrame(rows)
for k, sgn in (("Rct", 1), ("RD", 1), ("RD_lo", 1), ("RD_hi", 1), ("sW", 1)): D[k + "_A"] = D[k] * D.A_cm2          # Ohm cm2
for k in ("C10", "CD", "CD_lo", "CD_hi"): D[k + "_A"] = D[k] / D.A_cm2                                              # mF/cm2
D.to_csv(OUT / "eis_all_params_data.csv", index=False, float_format="%.4g")

def box(a, j, v, c):
    lo, q1, md, q3, hi = np.percentile(v, [0, 25, 50, 75, 100])
    a.add_patch(plt.Rectangle((j - 0.3, q1), 0.6, max(q3 - q1, 1e-12), facecolor=c, alpha=0.22, edgecolor=c, lw=0.5)); a.plot([j - 0.3, j + 0.3], [md, md], color=c, lw=1.0)
    a.plot([j, j], [lo, q1], color=c, lw=0.5); a.plot([j, j], [q3, hi], color=c, lw=0.5)
def panel(a, k, title, yl, bars=None):
    for j, (g, ss) in enumerate(GROUPS.items()):
        d = D[D.group == g]; c = GCOL[g]
        if k not in d or d[k].isna().all(): a.text(j, np.sqrt(yl[0] * yl[1]), "n.r.", ha="center", va="center", fontsize=6, color=c); continue
        xs = j + np.array([-0.15, 0, 0.15])
        if bars is None: box(a, j, d[k].values, c)
        for x, (_, r) in zip(xs, d.iterrows()):
            if bars:
                top = yl[1] if r.open else r[bars[1]]; a.plot([x, x], [r[bars[0]], top], color=c, lw=0.6)
                if r.open: a.annotate("", (x, yl[1]), (x, yl[1] / 1.7), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.6, mutation_scale=4))
            a.plot(x if bars else j, r[k], "o", ms=2.2, mfc="white", mec=c, mew=0.6, zorder=3)
    a.set_yscale("log"); a.minorticks_off(); a.set_ylim(*yl); a.set_xticks(range(4)); a.set_xticklabels(list(GROUPS), rotation=35, ha="right", fontsize=6)
    a.set_xlim(-0.6, 3.6); a.set_title(title, pad=3, fontsize=6.5)

TOP = [("Rs", "R$_s$ (Ω)", (20, 2e4), None), ("Rct", "R$_{ct}$ (Ω)", (20, 1e5), None), ("C10", "C at 10 mHz (mF)", (1, 1e3), None),
       ("CD", "C$_D$ = τ/R$_D$ (mF)", (1, 3e3), ("CD_lo", "CD_hi")), ("RD", "R$_D$ (Ω)", (20, 1e4), ("RD_lo", "RD_hi")), ("tau", "τ$_D$ (s)", (1, 5e3), ("tau_lo", "tau_hi")),
       ("sW", "σ$_W$ = R$_D$/√τ (Ω s$^{-½}$)", (10, 300), None)]
BOT = [("Rct_A", "R$_{ct}$·A (Ω cm$^2$)", (3, 1e4), None), ("C10_A", "C$_{10 mHz}$/A (mF cm$^{-2}$)", (10, 3e3), None), ("CD_A", "C$_D$/A (mF cm$^{-2}$)", (10, 2e4), ("CD_lo_A", "CD_hi_A")),
       ("RD_A", "R$_D$·A (Ω cm$^2$)", (3, 3e3), ("RD_lo_A", "RD_hi_A")), ("sW_A", "σ$_W$·A (Ω cm$^2$ s$^{-½}$)", (1, 100), None)]
f = plt.figure(figsize=(7.1, 3.6)); W, H = f.get_size_inches(); pw, ph, dx = 0.72, 1.05, 0.98
for i, (k, t, yl, bars) in enumerate(TOP):
    a = f.add_axes([(0.42 + dx * i) / W, 2.25 / H, pw / W, ph / H]); panel(a, k, t, yl, bars)
    if k == "Rs": a.axhspan(min(PT_RS), max(PT_RS), color="#8a6bb0", alpha=0.25, lw=0); a.text(3.5, max(PT_RS) * 1.15, "bare Pt", ha="right", va="bottom", fontsize=5.5, color="#8a6bb0")
for i, (k, t, yl, bars) in enumerate(BOT):
    a = f.add_axes([(0.42 + dx * i) / W, 0.45 / H, pw / W, ph / H]); panel(a, k, t, yl, bars)
f.text(0.05 / W, 3.45 / H, "a  fitted values", fontsize=7, fontweight="bold"); f.text(0.05 / W, 1.65 / H, "b  per wetted area A = L$_0$ × W", fontsize=7, fontweight="bold")
for e in ("png", "pdf", "svg"): f.savefig(OUT / f"eis_all_params.{e}", bbox_inches="tight")

# ---- film capacitance scaling: all six PPy films (tissue T is tissue thickness, not PPy, so tissues only in the per-area panel)
FILMS = ["pure_ppy", "pure_ppy_2", "pure_ppy_3", "pure_ppy_4", "pure_ppy_5", "pure_ppy_6"]
F_ = pd.DataFrame([dict(piece=s, T_um=SAMPLES[s]["T_mm"] * 1e3, A=area(s), C=c10(s)) for s in FILMS]); F_["CA"] = F_.C / F_.A; F_["CV"] = F_.C * 1e-3 / (F_.A * F_.T_um * 1e-4)
T_ = D[D.group.isin(["ALONG", "AGAINST"])]
F_.to_csv(OUT / "eis_film_capacitance_scaling_data.csv", index=False, float_format="%.4g")
f2 = plt.figure(figsize=(4.6, 1.75)); W, H = f2.get_size_inches(); tt = np.linspace(15, 170, 100)
a = f2.add_axes([0.45 / W, 0.35 / H, 1.15 / W, 1.25 / H]); a.plot(F_.T_um, F_.C, "o", ms=2.6, mfc="white", mec=GCOL["PPy"], mew=0.7)
a.set_xlim(0, 70); a.set_ylim(0, 100); a.set_xlabel("film thickness (µm)"); a.set_title("C at 10 mHz (mF)", pad=3)
a = f2.add_axes([2.0 / W, 0.35 / H, 1.15 / W, 1.25 / H]); ca = np.median(F_.CA)
a.axhline(ca, color=GCOL["PPy"], lw=0.6, ls="--"); a.plot(F_.T_um, F_.CA, "o", ms=2.6, mfc="white", mec=GCOL["PPy"], mew=0.7)
for g in ("ALONG", "AGAINST"): d = T_[T_.group == g]; a.plot(d.T_um, d.C10_A, "o", ms=2.6, mfc="white", mec=GCOL[g], mew=0.7)
a.set_xlim(0, 170); a.set_ylim(0, 1600); a.set_xlabel("thickness (µm)"); a.set_title("C / area (mF cm$^{-2}$)", pad=3)
a.text(165, 1500, "PPy", color=GCOL["PPy"], ha="right", va="top", fontsize=6); a.text(165, 1350, "ALONG", color=GCOL["ALONG"], ha="right", va="top", fontsize=6); a.text(165, 1200, "AGAINST", color=GCOL["AGAINST"], ha="right", va="top", fontsize=6)
a = f2.add_axes([3.55 / W, 0.35 / H, 1.15 / W, 1.25 / H]); t2 = np.linspace(15, 70, 100)
a.plot(t2, ca * 1e-3 / (t2 * 1e-4), color=GCOL["PPy"], lw=0.6, ls="--"); a.plot(F_.T_um, F_.CV, "o", ms=2.6, mfc="white", mec=GCOL["PPy"], mew=0.7)
a.set_xlim(0, 70); a.set_ylim(0, 250); a.set_xlabel("film thickness (µm)"); a.set_title("C / volume (F cm$^{-3}$)", pad=3)
for e in ("png", "pdf", "svg"): f2.savefig(OUT / f"eis_film_capacitance_scaling.{e}", bbox_inches="tight")
print(D[["group", "piece", "A_cm2", "T_um", "Rs", "Rct", "C10", "CD", "RD", "tau", "sW", "Rct_A", "C10_A", "CD_A", "RD_A", "sW_A"]].to_string(float_format=lambda v: f"{v:.3g}"))
print(F_.to_string(float_format=lambda v: f"{v:.3g}"))
