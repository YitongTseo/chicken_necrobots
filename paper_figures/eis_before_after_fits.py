"""Before vs after actuation EIS, same panel per piece, both fitted with the Madden + Rct circuit Rs + [CPE || (Rct + Z_d)] (all 67 points,
|Z|-weighted, 30 restarts), and the paired Rs change.
Rs here = the raw high-frequency real part Z'(50 kHz) - no fitting needed (it slightly includes the small high-frequency arc); the fitted Rs is
also written to the CSV for comparison.  After = the 1st after-sweep (a 2nd exists for some pieces; not used, as in eis_by_type).
Pieces: n = 3 per type, ALONG 2-4, AGAINST 2-4, PPy 2, 4, 5, decell 2-4 (the comparison set, 2026-12-10).
Figures: data + fit lines (solid = before, dashed = after; Yitong 2026-12-03); bare-Pt control panel (11.25) fitted with its own circuit; the Rs panel has both Pt runs (11.25, 12.04).  Fits still go to the CSV.
Outputs (paper_figures/): eis_before_after_fits_nyquist.*, eis_before_after_fits_bode.*, eis_rs_before_after.*, eis_before_after_fits.csv
Run: /opt/miniconda3/bin/python paper_figures/eis_before_after_fits.py"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import least_squares
OUT = Path(__file__).resolve().parent; RES = OUT.parent / "11.03.26_BIG_DATA_MARATHON/results"
GROUPS = {"ALONG": ["along_2", "along_3", "along_4"], "AGAINST": ["against_2", "against_3", "against_4"], "PPy": ["pure_ppy_2", "pure_ppy_4", "pure_ppy_5"], "Decell": ["decell_2", "decell_3", "decell_4"]}   # n = 3 per type (2026-12-10)
GC = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "PPy": "#3b3b3b", "Decell": "#16a07a"}; SC = {"before": "#2a78d6", "after": "#e0592a"}
NAME = {s: f"{g} {s.split('_')[-1]}" for g, ss in GROUPS.items() for s in ss}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 5.5, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
sp = pd.read_csv(RES / "eis/eis_spectra.csv"); rng = np.random.default_rng(2)
def zd(w, RD, tau): s = np.sqrt(1j * w * tau); return RD / (s * np.tanh(s))
def model(p, w): Rs, Q, n, Rct, RD, tau = p; return Rs + 1 / (Q * (1j * w) ** n + 1 / (Rct + zd(w, RD, tau)))
LOGM = np.array([False, True, False, True, True, True])
def fit(f, Z):
    z50 = Z.real[np.argmax(f)]; lo = np.array([0.3 * z50, 1e-7, 0.2, 1, 1, 0.05]); hi = np.array([1.05 * z50, 1.0, 1.0, 1e6, 1e6, 1e4]); L, Hh = np.where(LOGM, np.log10(lo), lo), np.where(LOGM, np.log10(hi), hi); w = 2 * np.pi * f
    to = lambda x: np.where(LOGM, 10 ** x, x); res = lambda x: np.r_[((model(to(x), w) - Z) / np.abs(Z)).real, ((model(to(x), w) - Z) / np.abs(Z)).imag]
    b = min((least_squares(res, L + rng.random(6) * (Hh - L), bounds=(L, Hh), max_nfev=5000) for _ in range(30)), key=lambda r: r.cost)
    return to(b.x), np.sqrt(np.mean(b.fun ** 2)) * 100
rows, D = [], {}
for g, ss in GROUPS.items():
    for s in ss:
        for st in ("before", "after"):
            d = sp[(sp["sample"] == s) & (sp.stage == st)].sort_values("f_Hz"); f = d.f_Hz.values; Z = d.Zre_ohm.values - 1j * d.Zim_ohm.values
            p, rms = fit(f, Z); D[(s, st)] = (f, Z, p)
            rows.append(dict(group=g, piece=NAME[s], stage=st, Rs_HF_ohm=Z.real[np.argmax(f)], Rs_fit_ohm=p[0], Rct_ohm=p[3], R_D_ohm=p[4], tau_D_s=p[5], C_bulk_mF=p[5] / p[4] * 1e3, n_cpe=p[2], rms_pct=rms))
T = pd.DataFrame(rows); T.to_csv(OUT / "eis_before_after_fits.csv", index=False, float_format="%.4g"); pd.set_option("display.width", 220)
print(T.pivot_table(index="piece", columns="stage", values=["Rs_HF_ohm", "Rct_ohm", "C_bulk_mF", "rms_pct"], sort=False).round(1).to_string())
# bare-platinum control (11.25, same solution as PPy 4): results/eis/platinum_spectra.csv
pt = pd.read_csv(RES / "eis/platinum_spectra.csv"); PT_COL = "#8a6bb0"
# Pt fitted with its own circuit (blocking metal + small high-f arc, code/eis_platinum_fit.py model M2): Rs + (R1||CPE1) + (CPE||Rp)
PF = pd.read_csv(RES / "eis/platinum_fits.csv"); PF = PF[PF.model == "M2"].set_index("stage")
PT_P = {st: PF.loc[st, ["Rs", "R1", "Q1", "n1", "Q", "n", "Rp"]].values.astype(float) for st in ("before", "after")}
def pt_model(p, w): Rs, R1, Q1, n1, Q, n, Rp = p; return Rs + 1 / (Q1 * (1j * w) ** n1 + 1 / R1) + 1 / (Q * (1j * w) ** n + 1 / Rp)
PT = {st: (g.sort_values("f_Hz").f_Hz.values, (g.sort_values("f_Hz").Zre_ohm - 1j * g.sort_values("f_Hz").Zim_ohm).values) for st, g in pt.groupby("stage")}
order = [s for ss in GROUPS.values() for s in ss]; ff = np.logspace(-2, np.log10(5e4), 300)
# Nyquist and Bode, one panel per piece, before and after together
for kind in ("nyquist",):                                                       # Bode drawn separately below (|Z| + phase)
    fig, ax = plt.subplots(2, 7, figsize=(9.6, 3.4)); ax = ax.flat
    for a, s in zip(ax, order + ["platinum"]):
        c = PT_COL if s == "platinum" else GC[next(g for g, ss in GROUPS.items() if s in ss)]      # colour = sample type; filled = before, open = after; data only, no fit lines
        for st in ("before", "after"):
            f, Z = PT[st] if s == "platinum" else D[(s, st)][:2]
            mk = dict(ms=1.7, mfc=c if st == "before" else "white", mec=c, mew=0.5)
            x, y = (Z.real, -Z.imag) if kind == "nyquist" else (f, np.abs(Z))
            pl = a.plot if kind == "nyquist" else a.loglog
            pl(x, y, "o", ls="", **mk, label=st, zorder=3)                                  # data drawn on top of the fit lines
            Zf = pt_model(PT_P[st], 2 * np.pi * ff) if s == "platinum" else model(D[(s, st)][2], 2 * np.pi * ff)        # fit: solid = before, dashed = after
            pl(*((Zf.real, -Zf.imag) if kind == "nyquist" else (ff, np.abs(Zf))), color=c, lw=0.7, ls="-" if st == "before" else (0, (3, 1.6)), zorder=1)
        a.set_title("Pt (control)" if s == "platinum" else NAME[s], pad=2)
        if kind == "nyquist":
            a.locator_params(nbins=3); zz = np.r_[[(PT[st][1] if s == "platinum" else D[(s, st)][1]) for st in ("before", "after")]].ravel()       # axes set by the DATA (fit lines may run outside)
            a.set_xlim(0, zz.real.max() * 1.05); a.set_ylim(min(0, (-zz.imag).min()) - 0.05 * (-zz.imag).max(), (-zz.imag).max() * 1.15)
        a.tick_params(labelsize=5.5)
    ax[-1].axis("off")                                                            # 13 panels on a 2 x 7 grid: hide the spare one
    ax[-1].legend([plt.Line2D([], [], ls="-", lw=0.8, color="0.3", marker="o", ms=3, mfc="0.3", mec="0.3"), plt.Line2D([], [], ls=(0, (3, 1.6)), lw=0.8, color="0.3", marker="o", ms=3, mfc="white", mec="0.3")],
                  ["before actuation (fit: solid)", "after actuation (fit: dashed)"], loc="center", frameon=False, fontsize=6.5)   # one shared legend in the spare panel
    for a in ax[7:]: a.set_xlabel("Z' (Ω)" if kind == "nyquist" else "f (Hz)")
    for a in (ax[0], ax[7]): a.set_ylabel("−Z'' (Ω)" if kind == "nyquist" else "|Z| (Ω)")
    fig.tight_layout(w_pad=0.6, h_pad=0.8)
    for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"eis_before_after_fits_{kind}.{e}")
    plt.close(fig)
# full Bode: |Z| (upper) and -phase (lower) for every piece, 4 rows x 6 columns (rows 1-2 = first six pieces, rows 3-4 = the rest + Pt)
fig = plt.figure(figsize=(9.6, 5.6)); gs = fig.add_gridspec(5, 7, hspace=0.12, wspace=0.55, height_ratios=[1, 0.75, 0.42, 1, 0.75]); items = order + ["platinum"]   # row 2 = spacer between the two blocks
for i, s in enumerate(items):
    r0, cc = (0 if i < 7 else 3), i % 7; az = fig.add_subplot(gs[r0, cc]); ap = fig.add_subplot(gs[r0 + 1, cc], sharex=az)
    c = PT_COL if s == "platinum" else GC[next(g for g, ss in GROUPS.items() if s in ss)]
    for st in ("before", "after"):
        f, Z = PT[st] if s == "platinum" else D[(s, st)][:2]; Zf = pt_model(PT_P[st], 2 * np.pi * ff) if s == "platinum" else model(D[(s, st)][2], 2 * np.pi * ff)
        mk = dict(ms=1.6, mfc=c if st == "before" else "white", mec=c, mew=0.5, ls="", zorder=3); ln = dict(color=c, lw=0.7, ls="-" if st == "before" else (0, (3, 1.6)), zorder=1)
        az.loglog(f, np.abs(Z), "o", **mk); az.loglog(ff, np.abs(Zf), **ln)
        ap.semilogx(f, -np.degrees(np.angle(Z)), "o", **mk); ap.semilogx(ff, -np.degrees(np.angle(Zf)), **ln)
    az.set_title("Pt (control)" if s == "platinum" else NAME[s], pad=2); plt.setp(az.get_xticklabels(), visible=False)
    for a_ in (az, ap): a_.tick_params(labelsize=5.5)
    ap.set_ylim(0, max(60, ap.get_ylim()[1])); ap.set_xticks([1e-2, 1, 1e2, 1e4])
    if cc == 0: az.set_ylabel("|Z| (Ω)"); ap.set_ylabel("−phase (°)")
    if r0 == 3: ap.set_xlabel("f (Hz)")
lg = fig.add_subplot(gs[3:, 6]); lg.axis("off")
lg.legend([plt.Line2D([], [], ls="-", lw=0.8, color="0.3", marker="o", ms=3, mfc="0.3", mec="0.3"), plt.Line2D([], [], ls=(0, (3, 1.6)), lw=0.8, color="0.3", marker="o", ms=3, mfc="white", mec="0.3")],
          ["before actuation (fit: solid)", "after actuation (fit: dashed)"], loc="center", frameon=False, fontsize=6.5)
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"eis_before_after_fits_bode.{e}", bbox_inches="tight")
plt.close(fig)
# paired Rs (raw high-frequency Z') before -> after, one panel per group + the bare-Pt controls; box = range/quartiles, line = median, dots = pieces
PA = pd.read_csv(RES / "eis/platinum_spectra_all.csv")       # Pt 11.25 (same solution as PPy 4) and Pt 12.04 (same solution as AGAINST 4)
PTV = {st: np.array([g_[g_.stage == st].sort_values("f_Hz").Zre_ohm.iloc[-1] for _, g_ in PA.groupby("pt")]) for st in ("before", "after")}   # Z' at 50 kHz
print("Pt Rs before", PTV["before"].round(1), "after", PTV["after"].round(1))
SHARED = {"ALONG", "AGAINST", "Pt"}; YSH = 900          # Yitong 2026-12-10: Pt on the same scale as the tissue panels (ALONG/AGAINST/Pt share 0-900 ohm)
fig, ax = plt.subplots(1, 5, figsize=(6.4, 1.8))
for a, g in zip(ax, list(GROUPS) + ["Pt"]):
    c = PT_COL if g == "Pt" else GC[g]
    for k, st in enumerate(("before", "after")):
        v = PTV[st] if g == "Pt" else T[(T.group == g) & (T.stage == st)].Rs_HF_ohm.values; lo, q1, md, q3, hi = np.percentile(v, [0, 25, 50, 75, 100])
        a.add_patch(plt.Rectangle((k - 0.22, q1), 0.44, max(q3 - q1, 1e-9), facecolor=c, alpha=0.12 if st == "before" else 0.3, edgecolor=c, lw=0.5))
        a.plot([k - 0.22, k + 0.22], [md, md], color=c, lw=1.0); a.plot([k, k], [lo, q1], color=c, lw=0.5); a.plot([k, k], [q3, hi], color=c, lw=0.5)
        a.plot([k] * len(v), v, "o", ls="", ms=2.4, mfc="white", mec=c, mew=0.6, zorder=4)
    a.set_xticks([0, 1]); a.set_xticklabels(["Before", "After"]); a.set_xlim(-0.6, 1.6); a.set_title("Pt (control)" if g == "Pt" else g, pad=3); a.tick_params(axis="x", top=False)
    a.set_ylim(0, YSH if g in SHARED else None)
ax[0].set_ylabel("R$_s$ = Z' at 50 kHz (Ω)")
fig.tight_layout(w_pad=0.8)
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"eis_rs_before_after.{e}")
R = T.pivot_table(index=["group", "piece"], columns="stage", values="Rs_HF_ohm", sort=False); R["ratio"] = R.after / R.before; print(R.round(2).to_string())
