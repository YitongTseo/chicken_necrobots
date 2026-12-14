"""Supplementary figure: slab-diffusion (Fickian) fits of the -1 V square-wave steps, comparison set (ALONG 2-4, AGAINST 2-3, PPy 2 & 4; decell left out, Yitong 2026-12-03: not pertinent).

Fits come from marathon_pipeline v2 (results/<piece>/{LENGTH,FORCE}_res.pkl -> "fits", "steps"):
    y(t) = d0 + s t + A * slab(t; D/L^2),  slab = 1 - (8/pi^2) sum_n exp(-(2n+1)^2 pi^2 (D/L^2) t) / (2n+1)^2,  tau = 1 / (pi^2 D/L^2)
Only "constrained" fits are used: R2 >= 0.8 and tau <= hold (a hold shorter than tau cannot pin tau down).
Panels:
  a  every constrained -1 V step, creep term removed and divided by its fitted amplitude, against t / tau: collapse onto the slab curve
  b  fitted tau vs hold time, group mean +- SD across pieces (piece value = median over that hold's steps); a single-D slab would be flat
  c  tau (median of the 50/100/200 s holds) vs piece thickness, with lines of constant D: diffusion needs tau ~ L^2
Outputs: sw_diffusion_fits_{strain,stress}.{png,pdf,svg}, sw_diffusion_fits_tau.csv
Run: /opt/miniconda3/bin/python paper_figures/supplement_sw/sw_diffusion_fits.py"""
from pathlib import Path
import sys, pickle, numpy as np, pandas as pd, matplotlib, matplotlib.ticker as mt
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; ROOT = OUT.parents[1] / "11.03.26_BIG_DATA_MARATHON"; SRC = ROOT / "results"
sys.path.insert(0, str(ROOT / "code"))
from samples import SAMPLES
from marathon_pipeline import slab
GROUPS = {"ALONG": ["along_2", "along_3", "along_4"], "AGAINST": ["against_2", "against_3"], "PPy": ["pure_ppy_2", "pure_ppy_4"]}
GCOL = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "PPy": "#3b3b3b", "Decell": "#16a07a"}
HOLDS = [5, 10, 20, 50, 100, 200, 1500]; TAU_HOLDS = [50, 100, 200]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 5.5, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2, "lines.linewidth": 0.7, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600, "axes.grid": False, "axes.edgecolor": "k", "axes.spines.top": True, "axes.spines.right": True})
snap = lambda h: min(HOLDS, key=lambda x: abs(np.log(h / x)))

rows, curves = [], []
for g, ss in GROUPS.items():
    for s in ss:
        for mode, q in (("LENGTH", "strain"), ("FORCE", "stress")):
            p = SRC / s / f"{mode}_res.pkl"
            if not p.exists(): continue
            r = pickle.load(open(p, "rb"))
            if not len(r["steps"]): continue                                     # PPy 2 FORCE: aborted run
            for (k, n), f in r["fits"].items():
                d0, sl, A, kk = f["p"]; tau = 1 / (np.pi ** 2 * kk); h = snap(f["hold"])
                rows.append(dict(group=g, piece=s, quantity=q, hold_s=h, tau_s=tau, r2=f["r2"], ok=f["ok"], T_mm=SAMPLES[s]["T_mm"]))
                if f["ok"]: curves.append(dict(group=g, quantity=q, x=f["t"] / tau, y=(f["y"] - d0 - sl * f["t"]) / abs(A)))   # / |A|: keeps the direction of the response (strain falls at -1 V, stress rises)
F = pd.DataFrame(rows); C = pd.DataFrame(curves); ok = F[F.ok]
ok = pd.concat([ok, ok.assign(quantity="combined")])          # combined = strain and stress fits pooled (same -1 V process, two readouts; Yitong 2026-12-04)
per_hold = ok.groupby(["quantity", "group", "piece", "hold_s"]).tau_s.median().reset_index()
per_piece = ok[ok.hold_s.isin(TAU_HOLDS)].groupby(["quantity", "group", "piece", "T_mm"]).agg(tau_s=("tau_s", "median"), n_fits=("tau_s", "size")).reset_index()
per_piece["D_if_diffusion_cm2_s"] = (per_piece.T_mm / 10) ** 2 / (np.pi ** 2 * per_piece.tau_s)
per_piece.to_csv(OUT / "sw_diffusion_fits_tau.csv", index=False, float_format="%.4g")
wide = per_piece.pivot_table(index=["group", "piece", "T_mm"], columns="quantity", values=["tau_s", "n_fits"]); wide.columns = [f"{a}_{b}" for a, b in wide.columns]
wide = wide.reset_index(); wide["D_if_diffusion_cm2_s_combined"] = (wide.T_mm / 10) ** 2 / (np.pi ** 2 * wide.tau_s_combined)
wide.to_csv(OUT / "sw_diffusion_fits_tau_combined.csv", index=False, float_format="%.4g")

def collapse(a, q, legend=True, xlabel=True):
    c = C[C.quantity == q]
    for g in GROUPS:
        for _, w in c[c.group == g].iterrows():
            m = w.x <= 4; a.plot(w.x[m], w.y[m], color=GCOL[g], lw=0.4, alpha=0.35, zorder=2)
    sg = np.sign(np.median([w.y[-1] for w in c.itertuples()]))                # -1 for strain (contracts at -1 V), +1 for stress
    xx = np.linspace(0, 4, 300); a.plot(xx, sg * slab(xx, 1 / np.pi ** 2), color="k", lw=1.0, ls="--", zorder=3, label="Slab model")
    a.plot(xx, sg * (1 - np.exp(-xx)), color="0.55", lw=0.8, ls=":", zorder=3, label="Single exponential")
    for g in GROUPS: a.plot([], [], color=GCOL[g], lw=1, label=f"{g} (n = {(c.group == g).sum()})")
    a.set(xlim=(0, 4), ylim=(-0.25, 1.35) if sg > 0 else (-1.35, 0.25))
    if xlabel: a.set_xlabel("t / τ")
    if legend: a.legend(frameon=False, loc="lower right" if sg > 0 else "upper right", handlelength=1.6, labelspacing=0.15, borderaxespad=0.2)
    return sg

for q in ("strain", "stress", "combined"):
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.05), gridspec_kw=dict(wspace=0.42))
    # a: collapse onto the slab curve (combined: strain on top, falling; stress below, rising)
    if q == "combined":
        sub = ax[0].get_subplotspec().subgridspec(2, 1, hspace=0.08); ax[0].remove(); a1, a2 = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
        collapse(a1, "strain", legend=False, xlabel=False); collapse(a2, "stress", legend=False); plt.setp(a1.get_xticklabels(), visible=False)
        for a_ in (a1, a2): a_.locator_params(axis="y", nbins=3)
        a1.text(0.97, 0.93, "strain", transform=a1.transAxes, ha="right", va="top", fontsize=5.5); a2.text(0.97, 0.07, "stress", transform=a2.transAxes, ha="right", va="bottom", fontsize=5.5)
        fig.text(a1.get_position().x0 - 0.045, (a1.get_position().y1 + a2.get_position().y0) / 2, "(y − d0 − s·t) / |A|", rotation=90, ha="center", va="center", fontsize=7)
        h_, l_ = a1.get_legend_handles_labels(); a1.legend(h_[:2], l_[:2], frameon=False, loc="lower left", handlelength=1.6, fontsize=5, labelspacing=0.1, borderaxespad=0.2)   # groups: see middle panel legend
    else:
        sg = collapse(ax[0], q); ax[0].set_ylabel(f"Normalised {q} change\n(y − d0 − s·t) / |A|")
    # b: tau vs hold
    a = ax[1]; ph = per_hold[per_hold.quantity == q]; hx = np.array([20, 1500])
    a.plot(hx, hx, color="0.7", lw=0.6, ls="--"); a.text(24, 40, "τ = hold", fontsize=5.5, color="0.5", rotation=33)
    for j, g in enumerate(GROUPS):
        pv = ph[ph.group == g].pivot(index="hold_s", columns="piece", values="tau_s"); pv = pv[pv.index >= 20]
        if pv.empty: continue
        mu, sd, nn = pv.mean(axis=1), pv.std(axis=1), pv.notna().sum(axis=1); xs = pv.index.values * (1 + 0.06 * (j - 1.5))
        a.errorbar(xs, mu, yerr=sd.fillna(0), color=GCOL[g], marker="o", ms=2.6, lw=0.8, capsize=1.2, elinewidth=0.6, label=g)
    a.set(xscale="log", yscale="log", xlim=(14, 2200), ylim=(3, 1200), xlabel="Hold time (s)", ylabel="Fitted τ (s)")
    a.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}")); a.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
    a.legend(frameon=False, loc="upper left", handlelength=1.4, labelspacing=0.15, borderaxespad=0.2)
    if q == "combined": a.text(0.97, 0.04, "strain + stress pooled", transform=a.transAxes, ha="right", fontsize=5.5, color="0.35")
    # c: tau vs thickness
    a = ax[2]; pp = per_piece[per_piece.quantity == q]; th = np.array([0.015, 0.3])
    a.set(xscale="log", yscale="log", xlim=(0.015, 0.3), ylim=(1, 2000))
    for D, xl in ((1e-8, 0.05), (1e-7, 0.12), (1e-6, 0.27)):
        a.plot(th, (th / 10) ** 2 / (np.pi ** 2 * D), color="0.78", lw=0.6, zorder=0)
        y0 = (xl / 10) ** 2 / (np.pi ** 2 * D); p0, p1 = a.transData.transform([(xl, y0), (xl * 1.5, y0 * 2.25)]); ang = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
        a.text(xl, y0 * 1.35, f"D = 10$^{{{int(np.log10(D))}}}$ cm²/s", fontsize=5, color="0.5", rotation=ang, rotation_mode="anchor", ha="right", va="bottom")
    for g in GROUPS:
        w = pp[pp.group == g]; a.plot(w.T_mm, w.tau_s, "o", color=GCOL[g], ms=3.4, mec="white", mew=0.3, label=g)
    a.xaxis.set_major_locator(mt.FixedLocator([0.02, 0.05, 0.1, 0.2])); a.xaxis.set_minor_locator(mt.LogLocator(subs=np.arange(2, 10)))
    a.set(xlabel="Piece thickness (mm)", ylabel="τ, 50–200 s holds (s)")
    a.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}")); a.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
    for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"sw_diffusion_fits_{q}.{e}", bbox_inches="tight")
    plt.close(fig)
print(wide.round(2).to_string()); print(ok.groupby(["quantity", "group"]).size())
