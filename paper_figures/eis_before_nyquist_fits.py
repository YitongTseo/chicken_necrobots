"""Main-text candidate: Nyquist plots of every before-actuation EIS spectrum (comparison set) with the Madden + Rct fit,
Rs + [CPE || (Rct + Z_d)], fitted on all 67 points (parameters from 11.03.26_BIG_DATA_MARATHON/results/eis_madden/all_before_params.csv,
code/eis_madden_rct_all.py).  One panel per piece, coloured by type, no labels; three circuits overlaid (see MODELS), equal x/y scale in every panel (true Nyquist shape).
Each panel is windowed to its own spectrum (equal x/y scale); decell in kΩ.
Run: /opt/miniconda3/bin/python paper_figures/eis_before_nyquist_fits.py"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; RES = OUT.parent / "11.03.26_BIG_DATA_MARATHON/results"
ROWS = [["along_2", "along_3", "along_4", "against_2", "against_3"], ["pure_ppy_2", "pure_ppy_4", "decell_2", "decell_3", "decell_4"]]
GRP = lambda s: "ALONG" if s.startswith("along") else "AGAINST" if s.startswith("against") else "PPy" if "ppy" in s else "Decell"
GC = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "PPy": "#3b3b3b", "Decell": "#16a07a"}
NAME = lambda s: f"{GRP(s)} {s.split('_')[-1]}"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
sp = pd.read_csv(RES / "eis/eis_spectra.csv"); sp = sp[sp.stage == "before"]
P = pd.read_csv(RES / "eis_madden/all_before_params.csv"); P = P[P.fit_on == "all"].set_index("piece")
from scipy.optimize import least_squares
def zd(w, RD, tau): s = np.sqrt(1j * w * tau); return RD / (s * np.tanh(s))
# three circuits, all fitted here on all 67 points (|Z|-weighted, log parameters, 30 restarts):
#  nested  Rs + [CPE || (Rct + Z_d)]      Madden + Rct (used throughout)
#  series  Rs + (Rct || CPE) + Z_d        Albery & Mount 1994, electrons >> ions limit
#  madden  Rs + [C_DL || Z_d]             Madden's published circuit, no Rct
MODELS = {
    "nested": (lambda p, w: p[0] + 1 / (p[1] * (1j * w) ** p[2] + 1 / (p[3] + zd(w, p[4], p[5]))), [False, True, False, True, True, True], [(0.3, 1.05), (1e-7, 1), (0.2, 1), (1, 1e6), (1, 1e6), (0.05, 1e4)]),
    "series": (lambda p, w: p[0] + 1 / (p[1] * (1j * w) ** p[2] + 1 / p[3]) + zd(w, p[4], p[5]), [False, True, False, True, True, True], [(0.3, 1.05), (1e-7, 1), (0.2, 1), (1, 1e6), (1, 1e6), (0.05, 1e4)]),
    "madden": (lambda p, w: p[0] + 1 / (1j * w * p[1] + 1 / zd(w, p[2], p[3])), [False, True, True, True], [(0.5, 1.05), (1e-7, 1), (1, 1e6), (0.05, 1e4)])}
rng = np.random.default_rng(4)
def fit(name, f, Z):
    mdl, logm, b = MODELS[name]; logm = np.array(logm); z50 = Z.real[np.argmax(f)]
    lo = np.array([b[0][0] * z50] + [x[0] for x in b[1:]]); hi = np.array([b[0][1] * z50] + [x[1] for x in b[1:]]); L, H = np.where(logm, np.log10(lo), lo), np.where(logm, np.log10(hi), hi); w = 2 * np.pi * f
    to = lambda x: np.where(logm, 10 ** x, x); res = lambda x: np.r_[((mdl(to(x), w) - Z) / np.abs(Z)).real, ((mdl(to(x), w) - Z) / np.abs(Z)).imag]
    best = min((least_squares(res, L + rng.random(len(L)) * (H - L), bounds=(L, H), max_nfev=5000) for _ in range(30)), key=lambda r: r.cost)
    return to(best.x), np.sqrt(np.mean(best.fun ** 2)) * 100
STYLE = {"nested": dict(lw=0.9, ls="-"), "series": dict(lw=0.8, ls=(0, (3, 1.5)), color="0.25"), "madden": dict(lw=0.8, ls=(0, (1, 1.2)), color="0.55")}
LABEL = {"nested": "R$_s$ + [CPE || (R$_{ct}$ + Z$_d$)]", "series": "R$_s$ + (R$_{ct}$ || CPE) + Z$_d$", "madden": "R$_s$ + [C$_{DL}$ || Z$_d$]  (Madden)"}
RMS, FITP, DATA = [], {}, {}
ff = np.logspace(-2, np.log10(5e4), 400)
fig, ax = plt.subplots(2, 5, figsize=(7.0, 3.0))
for r_, row in enumerate(ROWS):
    for c_, s in enumerate(row):
        a = ax[r_, c_]; g = GRP(s); col = GC[g]; k = 1e-3 if g == "Decell" else 1.0
        d = sp[sp["sample"] == s].sort_values("f_Hz"); f = d.f_Hz.values; Z = d.Zre_ohm.values - 1j * d.Zim_ohm.values
        for name in ("madden", "series", "nested"):                                    # nested drawn last (on top of the other fits, under the data)
            p, rms = fit(name, f, Z); Zf = MODELS[name][0](p, 2 * np.pi * ff); RMS.append(dict(piece=s, model=name, rms_pct=rms)); FITP[(s, name)] = p; DATA[s] = (f, Z)
            a.plot(Zf.real * k, -Zf.imag * k, zorder=1, **({"color": col} if name == "nested" else {}), **STYLE[name])
        a.plot(Z.real * k, -Z.imag * k, "o", ms=1.8, mfc="white", mec=col, mew=0.5, zorder=2)
        x, y = Z.real * k, -Z.imag * k; span = 1.12 * max(np.ptp(x), y.max() - min(0, y.min()))          # window fitted to THIS spectrum, equal x/y scale
        x0 = x.min() - 0.06 * span; y0 = min(0, y.min()) - 0.06 * span
        a.set_xlim(x0, x0 + span); a.set_ylim(y0, y0 + span); a.set_aspect("equal", adjustable="box")
        a.locator_params(nbins=3)
        unit = "kΩ" if g == "Decell" else "Ω"
        if r_ == 1 or c_ in (3, 4): a.set_xlabel(f"Z′ ({unit})")
        if c_ == 0 or (r_ == 1 and c_ == 2): a.set_ylabel(f"−Z″ ({unit})")
fig.legend([plt.Line2D([], [], color="0.3", **STYLE["nested"])] + [plt.Line2D([], [], **STYLE[m]) for m in ("series", "madden")], [LABEL[m] for m in ("nested", "series", "madden")],
           loc="upper center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.06), handlelength=2.4)
fig.tight_layout(w_pad=0.3, h_pad=0.6)
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"eis_before_nyquist_fits.{e}", bbox_inches="tight")
# ---- Bode (|Z| above -phase) for the same pieces and the same three fits, 2 blocks x 5 columns
fig = plt.figure(figsize=(7.0, 4.9)); gs = fig.add_gridspec(5, 5, hspace=0.1, wspace=0.5, height_ratios=[1, 0.72, 0.38, 1, 0.72])
for b, row in enumerate(ROWS):
    for c_, s in enumerate(row):
        g = GRP(s); col = GC[g]; az = fig.add_subplot(gs[3 * b, c_]); ap = fig.add_subplot(gs[3 * b + 1, c_], sharex=az); f, Z = DATA[s]
        for name in ("madden", "series", "nested"):
            Zf = MODELS[name][0](FITP[(s, name)], 2 * np.pi * ff); kw = dict(zorder=1, **({"color": col} if name == "nested" else {}), **STYLE[name])
            az.loglog(ff, np.abs(Zf), **kw); ap.semilogx(ff, -np.degrees(np.angle(Zf)), **kw)
        az.loglog(f, np.abs(Z), "o", ms=1.6, mfc="white", mec=col, mew=0.45, zorder=2); ap.semilogx(f, -np.degrees(np.angle(Z)), "o", ms=1.6, mfc="white", mec=col, mew=0.45, zorder=2)
        plt.setp(az.get_xticklabels(), visible=False); ap.set_xticks([1e-2, 1, 1e2, 1e4]); ap.set_ylim(0, 90); ap.set_yticks([0, 45, 90])
        az.set_ylim(np.abs(Z).min() / 1.25, np.abs(Z).max() * 1.25)               # |Z| axis set by the data (fits may run outside)
        for a_ in (az, ap): a_.tick_params(labelsize=5.5)
        if c_ == 0: az.set_ylabel("|Z| (Ω)"); ap.set_ylabel("−phase (°)")
        if b == 1: ap.set_xlabel("f (Hz)")
fig.legend([plt.Line2D([], [], color="0.3", **STYLE["nested"])] + [plt.Line2D([], [], **STYLE[m]) for m in ("series", "madden")], [LABEL[m] for m in ("nested", "series", "madden")],
           loc="upper center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 0.95), handlelength=2.4)
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"eis_before_bode_fits.{e}", bbox_inches="tight")
R = pd.DataFrame(RMS).pivot(index="piece", columns="model", values="rms_pct"); R.round(2).to_csv(OUT / "eis_before_nyquist_fits_rms.csv"); print(R.round(2).to_string())
