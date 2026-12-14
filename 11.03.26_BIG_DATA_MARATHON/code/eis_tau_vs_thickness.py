"""tau_D (diffusion time from the EIS fit, Rs + [CPE || (Rct + Z_d)], all 67 points) against piece thickness - no thickness enters the y value.
ONE rule for every piece: the bar spans every tau_D whose fit is within 5 % of the best rms (profile from code/eis_tau_profile.py).
EIS only (Yitong 2026-12-03: no actuation cap).  Each contiguous run of acceptable tau is drawn as a bar; a run reaching the top of the scanned
range is open-ended (arrow): the spectra (>= 10 mHz) cannot exclude longer tau.  A run of a single grid value is a dot (AGAINST 2).
AGAINST 3 has two separate acceptable runs (18.6-48 s, and >= 125 s).
Pieces: ALONG 2-4, AGAINST 2-4, PPy films 1 (round 1), 4 and 5 (2026-12-10: n = 3 per type; PPy 2 stays out, its profile minimum
is at the 0.3 s scan edge; PPy 1 was Yitong's 2026-12-03 replacement).  Round-4 profiles: eis_tau_profile.py --round4.  Output results/eis_madden/tau_vs_thickness.{png,pdf,svg,csv}"""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd, matplotlib, matplotlib.ticker
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS
OUT = RESULTS / "eis_madden"; TH = 1.05
P = pd.concat([pd.read_csv(OUT / "tau_profile.csv"), pd.read_csv(OUT / "tau_profile_round1.csv"), pd.read_csv(OUT / "tau_profile_round4.csv")])
PIECES = ["pure_ppy", "pure_ppy_4", "pure_ppy_5", "along_2", "along_3", "along_4", "against_2", "against_3", "against_4"]   # n = 3 per type (2026-12-10)
GC = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "PPy film": "#3b3b3b"}
GRP = lambda s: "ALONG" if s.startswith("along") else "AGAINST" if s.startswith("against") else "PPy film"
def t95_cap(s):
    best = 0
    for m in ("LENGTH", "FORCE"):
        p = RESULTS / s / f"{m}_res.pkl"
        if not p.exists(): continue
        r = pickle.load(open(p, "rb")); sw = r["swing"]
        if not len(sw): continue
        row = sw[np.isclose(sw.half_s, 1500, rtol=0.02)]
        if not len(row): continue
        c = r["closed"][int(row.block.iloc[0])]; t, y = c["t"], c["ypw_u"]
        for a in (0, 1500):
            mk = (t >= a) & (t < a + 1500); tt, yy = t[mk] - a, y[mk] - y[mk][:3].mean(); fin = yy[tt > 1350].mean()
            i = np.where(yy / fin >= 0.95)[0] if abs(fin) > 1e-9 else []
            if len(i): best = max(best, tt[i[0]])
    return best / 1.13
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
f = plt.figure(figsize=(3.2, 2.6)); W, H = f.get_size_inches(); a = f.add_axes([0.5 / W, 0.4 / H, 2.0 / W, 2.05 / H]); a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(15, 200); a.set_ylim(3, 3000)
T = np.logspace(np.log10(15), np.log10(250), 50)
# dashed iso-D lines (pure diffusion through half the thickness, tau = (T/2)^2 / D), each labelled in line with itself
for D, xl in ((1e-8, 22), (1e-7, 45), (1e-6, 75), (1e-5, 128)):
    yl = lambda x: (x / 2e4) ** 2 / D; a.plot(T, yl(T), color="0.6", lw=0.6, ls=(0, (4, 2.5)), zorder=0)
    if 3 < yl(xl) < 3000:
        p0, p1 = a.transData.transform([(xl, yl(xl)), (xl * 1.2, yl(xl * 1.2))]); ang = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
        a.text(xl, yl(xl), f"D = 10$^{{{int(np.log10(D))}}}$ cm²/s", fontsize=5.3, color="0.4", rotation=ang, rotation_mode="anchor", ha="center", va="center",
               bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"), zorder=1)
rows = []
for s in PIECES:
    q = P[P.piece == s].reset_index(drop=True); ok = (q.rms / q.rms.min() <= TH).values; Tum = SAMPLES[s]["T_mm"] * 1000; c = GC[GRP(s)]
    runs, st = [], None                                                   # contiguous runs of acceptable tau on the profile grid
    for i, v in enumerate(ok):
        if v and st is None: st = i
        if st is not None and (not v or i == len(ok) - 1): runs.append((st, i if v else i - 1)); st = None
    for i0, i1 in runs:
        t0, t1 = q.tau[i0], q.tau[i1]; open_top = i1 == len(q) - 1
        if i0 == i1: a.plot(Tum, t0, "o", ms=3.2, color=c, mec="white", mew=0.4, zorder=3)          # a single grid value (AGAINST 2)
        elif open_top: a.annotate("", xy=(Tum, t0 * 2.2), xytext=(Tum, t0),          # short arrow: ~1/4 of the earlier AGAINST arrow (Yitong)
                                arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=c, lw=0.75, shrinkA=0, shrinkB=0)); a.plot([Tum * 0.955, Tum * 1.045], [t0, t0], color=c, lw=0.75)
        else: a.plot([Tum, Tum], [t0, t1], color=c, lw=0.75); a.plot([Tum * 0.955, Tum * 1.045], [t0, t0], color=c, lw=0.75); a.plot([Tum * 0.955, Tum * 1.045], [t1, t1], color=c, lw=0.75)
        rows.append(dict(piece=s, T_um=Tum, tau_lo_s=t0, tau_hi_s=np.inf if open_top else t1))
a.set_xlim(15, 200); a.set_ylim(3, 3000); a.set_xticks([20, 50, 100, 200]); a.set_xticklabels(["20", "50", "100", "200"]); a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
a.set_xlabel("Thickness (µm)"); a.set_ylabel("τ$_D$ from EIS (s)"); a.set_title("Dashed: pure diffusion through the thickness at one D", fontsize=6.5, pad=3)
h = [plt.Line2D([], [], lw=0.9, color=GC[g]) for g in ("ALONG", "AGAINST", "PPy film")]
a.legend(h, ["ALONG", "AGAINST", "PPy film"], loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, handlelength=1)
for e in ("png", "pdf", "svg"): f.savefig(OUT / f"tau_vs_thickness.{e}", bbox_inches="tight")
pd.DataFrame(rows).to_csv(OUT / "tau_vs_thickness.csv", index=False, float_format="%.3g"); print(pd.DataFrame(rows).to_string())
