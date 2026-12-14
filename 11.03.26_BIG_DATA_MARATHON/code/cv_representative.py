"""
Representative CV scans (current vs potential) of the four conditions, one specimen each, at every scan rate.

Specimens (all from the LENGTH run of the piece, so the four are the same kind of run; PPy #2's FORCE run was aborted after
two CVs):  pure PPy film #2, ALONG #2, AGAINST #3 (all round 2: -30 C, 0.15 mA/cm2) and the raw decell ECM control.
For each scan rate the last scan of the pipeline's block list is drawn (the 5 mV/s conditioning scan is left out).
Top row: one panel per specimen, colour = scan rate.  Bottom row: the four specimens overlaid at 2.5 mV/s (the scan used for
the ECSA estimate), as raw current and per cm2 of geometric footprint (L0 x W, one face).
Potential axis: -1 V on the left, +1 V on the right.
Output: results/ecsa/cv_representative.png
"""
import sys, pickle
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS

OUT = RESULTS / "ecsa"; OUT.mkdir(parents=True, exist_ok=True)
PICK = [("pure_ppy_2", "LENGTH"), ("along_2", "LENGTH"), ("against_3", "LENGTH"), ("decell_3", "LENGTH")]
RATE_REF = 2.5
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.color": "#e1e0d9", "axes.spines.top": False, "axes.spines.right": False})

data = {}
for s, mode in PICK:
    r = pickle.load(open(RESULTS / s / f"{mode}_res.pkl", "rb")); cv = r["cv"]; cv = cv[~cv.label.str.contains("cond")]
    last = cv.groupby("rate_mV_s", sort=True).tail(1)                      # last scan at each rate
    data[s] = [(float(row.rate_mV_s), r["cv_curves"][int(row.block)]) for _, row in last.iterrows()]

fig = plt.figure(figsize=(18, 9.6)); gs = fig.add_gridspec(2, 4)
rates = sorted({rt for v in data.values() for rt, _ in v}); cmap = plt.cm.viridis_r
col = {rt: cmap(0.08 + 0.87 * k / (len(rates) - 1)) for k, rt in enumerate(rates)}
for n, (s, mode) in enumerate(PICK):
    a = fig.add_subplot(gs[0, n]); S = SAMPLES[s]
    for rt, c in data[s]:
        a.plot(c["E"], c["i"] / 1e3, color=col[rt], lw=1.1, label=f"{rt:g} mV/s")
    a.axhline(0, color="0.6", lw=0.6); a.set_xlim(-1.05, 1.05); a.set_xlabel("potential (V)"); a.set_ylabel("current (mA)")
    a.set_title(f"{S['label']}\n{S['L0_mm']:g} x {S['W_mm']:g} x {S['T_mm']:g} mm, {mode} run", fontsize=9.5)
    if n == 0: a.legend(fontsize=7, title="scan rate", title_fontsize=7.5, loc="upper left")
for k, (norm, ylab, title) in enumerate(((False, "current (mA)", f"all four at {RATE_REF:g} mV/s, raw current"), (True, "current per footprint (mA/cm2)", f"all four at {RATE_REF:g} mV/s, per cm2 of piece (one face)"))):
    a = fig.add_subplot(gs[1, 2 * k:2 * k + 2])
    for s, mode in PICK:
        S = SAMPLES[s]; c = dict(data[s])[RATE_REF]; A = S["L0_mm"] * S["W_mm"] / 100
        a.plot(c["E"], c["i"] / 1e3 / (A if norm else 1), color=S["color"], lw=1.4, label=S["short"] if s != "decell_3" else "raw decell (no PPy)")
    a.axhline(0, color="0.6", lw=0.6); a.set_xlim(-1.05, 1.05); a.set_xlabel("potential (V)"); a.set_ylabel(ylab); a.set_title(title, fontsize=9.5); a.legend(fontsize=8, loc="upper left")
fig.suptitle("Representative CVs, -1 V to +1 V: pure PPy film #2, ALONG #2, AGAINST #3 and the raw decell control (#3). Top: every scan rate (last scan at each rate), each panel on its own current scale.\n"
             f"Bottom: the four overlaid at {RATE_REF:g} mV/s, the scan used for the ECSA estimate", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.955)); fig.savefig(OUT / "cv_representative.png", dpi=200); plt.close(fig)
print("wrote", OUT / "cv_representative.png")
