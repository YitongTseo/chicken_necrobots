"""Capacitance vs frequency, PPy film vs ALONG vs AGAINST kept separate, raw (a) and per wetted area (b).
PPy 1-6 (n = 6); ALONG 2-4, AGAINST 2-4 (the n = 3 actuation sets, fixed in advance - not chosen on these curves).
C = -1/(2 pi f Z''), every measured frequency 10 Hz -> 10 mHz, 5-point running median per piece; A = L0 x W (one face).
Line = group mean, band = +/- 1 SD.  No significance marks; Mann-Whitney p (each construct type vs film, uncorrected) in _stats.csv.
Run: /opt/miniconda3/bin/python paper_figures/fig_capacitance_freq_groups.py"""
from pathlib import Path
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
OUT = Path(__file__).resolve().parent; M = OUT.parent / "11.03.26_BIG_DATA_MARATHON"
sys.path.insert(0, str(M / "code")); from samples import SAMPLES
GROUPS = {"PPy film": ["pure_ppy"] + [f"pure_ppy_{i}" for i in range(2, 7)], "ALONG": ["along_2", "along_3", "along_4"], "AGAINST": ["against_2", "against_3", "against_4"]}
GCOL = {"PPy film": "#3b3b3b", "ALONG": "#2a6fbb", "AGAINST": "#d9622b"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "ytick.right": True, "xtick.top": True, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.3, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
SP = pd.read_csv(M / "results/eis/eis_spectra.csv"); SP = SP[SP.stage == "before"].copy(); SP["C_mF"] = 1e3 / (2 * np.pi * SP.f_Hz * SP.Zim_ohm.abs())
FQ = np.sort(SP[(SP["sample"] == "pure_ppy") & (SP.f_Hz <= 10.5)].f_Hz.values)[::-1]
def curve(s):
    d = SP[SP["sample"] == s].sort_values("f_Hz"); idx = [int(np.argmin(abs(d.f_Hz.values - f0))) for f0 in FQ]
    return np.array([np.median(d.C_mF.values[max(i - 2, 0):i + 3]) for i in idx])
def area(s): return SAMPLES[s]["L0_mm"] * SAMPLES[s]["W_mm"] / 100
V = {norm: {g: np.array([curve(s) / (area(s) if norm else 1) for s in ss]) for g, ss in GROUPS.items()} for norm in (False, True)}
rows = []
for norm in (False, True):
    for k, f0 in enumerate(FQ):
        r = dict(per_area=norm, f_Hz=f0)
        for g in GROUPS: r[f"{g}_mean"] = V[norm][g][:, k].mean(); r[f"{g}_sd"] = V[norm][g][:, k].std(ddof=1)
        for g in ("ALONG", "AGAINST"): r[f"p_{g}_vs_film"] = mannwhitneyu(V[norm][g][:, k], V[norm]["PPy film"][:, k]).pvalue
        rows.append(r)
ST = pd.DataFrame(rows); ST.to_csv(OUT / "fig_capacitance_freq_groups_stats.csv", index=False, float_format="%.4g")
f = plt.figure(figsize=(6.0, 2.0)); W, H = f.get_size_inches()
for i, (norm, lab) in enumerate(((False, "C (mF)"), (True, "C / area (mF cm$^{-2}$)"))):
    a = f.add_axes([(0.45 + 3.0 * i) / W, 0.38 / H, 2.4 / W, 1.45 / H]); top = 0
    for g in GROUPS:
        m, sd = V[norm][g].mean(0), V[norm][g].std(0, ddof=1); top = max(top, (m + sd).max())
        a.fill_between(FQ, m - sd, m + sd, color=GCOL[g], alpha=0.15, lw=0); a.plot(FQ, m, color=GCOL[g], lw=1.1)
    a.set_xscale("log"); a.set_xlim(12, 0.0085); a.set_ylim(0, top * 1.12); a.set_xlabel("frequency (Hz)"); a.set_ylabel(lab)
    a.set_xticks([10, 1, 0.1, 0.01]); a.set_xticklabels(["10", "1", "0.1", "0.01"])
    if i == 0:
        for n, g in enumerate(GROUPS): a.text(10, top * (1.07 - 0.1 * n), f"{g} (n = {len(GROUPS[g])})", color=GCOL[g], ha="left", va="top", fontsize=6)
    f.text((0.0 + 3.0 * i) / W, 1.92 / H, "ab"[i], fontsize=8, fontweight="bold")
for e in ("png", "pdf", "svg"): f.savefig(OUT / f"fig_capacitance_freq_groups.{e}", bbox_inches="tight")
print(ST[ST.f_Hz.isin(FQ[[0, 9, 19, 24, len(FQ) - 1]])].round(3).T.to_string())

# ---- chosen version (Yitong 2026-12-16): raw C only, no legend text, inset (top left) adds decell 2-4 on a log axis
DEC = ["decell_2", "decell_3", "decell_4"]; DCOL = "#16a07a"; Vd = np.array([curve(s) for s in DEC])
f = plt.figure(figsize=(3.2, 2.1)); W, H = f.get_size_inches(); a = f.add_axes([0.45 / W, 0.38 / H, 2.6 / W, 1.6 / H]); top = 0
for g in GROUPS:
    m, sd = V[False][g].mean(0), V[False][g].std(0, ddof=1); top = max(top, (m + sd).max())
    a.fill_between(FQ, m - sd, m + sd, color=GCOL[g], alpha=0.15, lw=0); a.plot(FQ, m, color=GCOL[g], lw=1.1)
a.set_xscale("log"); a.set_xlim(12, 0.0085); a.set_ylim(0, top * 1.05); a.set_xlabel("frequency (Hz)"); a.set_ylabel("C (mF)")
a.set_xticks([10, 1, 0.1, 0.01]); a.set_xticklabels(["10", "1", "0.1", "0.01"])
b = a.inset_axes([0.07, 0.5, 0.45, 0.45])
for g, VV, c in [(g, V[False][g], GCOL[g]) for g in GROUPS] + [("Decell", Vd, DCOL)]:
    m, sd = VV.mean(0), VV.std(0, ddof=1); b.fill_between(FQ, np.clip(m - sd, 1e-3, None), m + sd, color=c, alpha=0.15, lw=0); b.plot(FQ, m, color=c, lw=0.8)
b.set_xscale("log"); b.set_yscale("log"); b.set_xlim(12, 0.0085); b.set_xticks([10, 0.1]); b.set_xticklabels(["10", "0.1"])
b.tick_params(labelsize=5, length=1.5, pad=1, which="both"); b.tick_params(which="minor", length=0); [sp.set_linewidth(0.5) for sp in b.spines.values()]
b.set_ylim(0.015, 300)
for e in ("png", "pdf", "svg"): f.savefig(OUT / f"fig_capacitance_freq_raw.{e}", bbox_inches="tight")
pd.DataFrame(dict(f_Hz=FQ, decell_mean=Vd.mean(0), decell_sd=Vd.std(0, ddof=1))).to_csv(OUT / "fig_capacitance_freq_raw_decell.csv", index=False, float_format="%.4g")
print("decell at 10 mHz", Vd.mean(0)[-1].round(2), "+/-", Vd.std(0, ddof=1)[-1].round(2))

# ---- stretched trial (Yitong 2026-12-16): same content, wide axes; inset kept at ~the same physical size (top left)
for tag, AW, AH, IW in [("wide", 5.6, 1.6, 0.24), ("wide_short", 5.6, 1.2, 0.24)]:
    f = plt.figure(figsize=(AW + 0.6, AH + 0.5)); W, H = f.get_size_inches(); a = f.add_axes([0.45 / W, 0.38 / H, AW / W, AH / H]); top = 0
    for g in GROUPS:
        m, sd = V[False][g].mean(0), V[False][g].std(0, ddof=1); top = max(top, (m + sd).max())
        a.fill_between(FQ, m - sd, m + sd, color=GCOL[g], alpha=0.15, lw=0); a.plot(FQ, m, color=GCOL[g], lw=1.1)
    a.set_xscale("log"); a.set_xlim(12, 0.0085); a.set_ylim(0, top * 1.05); a.set_xlabel("frequency (Hz)"); a.set_ylabel("C (mF)")
    a.set_xticks([10, 1, 0.1, 0.01]); a.set_xticklabels(["10", "1", "0.1", "0.01"])
    b = a.inset_axes([0.04, 0.5, IW, 0.45])
    for g, VV, c in [(g, V[False][g], GCOL[g]) for g in GROUPS] + [("Decell", Vd, DCOL)]:
        m, sd = VV.mean(0), VV.std(0, ddof=1); b.fill_between(FQ, np.clip(m - sd, 1e-3, None), m + sd, color=c, alpha=0.15, lw=0); b.plot(FQ, m, color=c, lw=0.8)
    b.set_xscale("log"); b.set_yscale("log"); b.set_xlim(12, 0.0085); b.set_xticks([10, 0.1]); b.set_xticklabels(["10", "0.1"])
    b.tick_params(labelsize=5, length=1.5, pad=1, which="both"); b.tick_params(which="minor", length=0); [sp.set_linewidth(0.5) for sp in b.spines.values()]
    b.set_ylim(0.015, 300)
    for e in ("png", "pdf", "svg"): f.savefig(OUT / f"fig_capacitance_freq_raw_{tag}.{e}", bbox_inches="tight")
    plt.close(f)
