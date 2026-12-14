"""
CVs of every piece and run layered into one mean loop per material, with a naive +- 1 SD band.

Every CV (last scan at each scan rate, conditioning scan left out) of every piece and of both its runs (FORCE and LENGTH) is
put on the same potential grid (-0.95 .. +0.95 V, forward and return branch separately: the pipeline's cv_curves already
hold them as sym +- half).  Per material the curves are averaged point by point; the band is +- 1 SD across the curves.
NAIVE: the FORCE and LENGTH runs of one piece count as two independent curves, and rounds 1 and 2 (different polymerisation
protocols) are pooled.  Runs with a borrowed potentiostat record are skipped.
Two versions of each: raw current, and current per cm2 of geometric footprint (L0 x W, one face) to take out piece size.
Outputs: results/ecsa/cv_layered.png (2.5 mV/s), cv_layered_all_rates.png (every scan rate, per cm2), cv_layered_counts.csv
"""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, ORDER, ORDER2, EXCLUDE_COMPARE, RESULTS

OUT = RESULTS / "ecsa"; OUT.mkdir(parents=True, exist_ok=True)
RATE_REF = 2.5
MATERIAL = {"pure_ppy": "Pure PPy film", "along": "PPy-muscle, ALONG grain", "against": "PPy-muscle, AGAINST grain", "decell": "Raw decell ECM (no PPy)"}
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.color": "#e1e0d9", "axes.spines.top": False, "axes.spines.right": False})

curves = []      # one row per (piece, run, rate): forward (anodic-going) and return branch on the common grid, in mA
for s in [x for x in ORDER + ORDER2 if x not in EXCLUDE_COMPARE]:
    for mode in ("FORCE", "LENGTH"):
        f = RESULTS / s / f"{mode}_res.pkl"
        if not f.exists(): continue
        r = pickle.load(open(f, "rb")); cv = r["cv"]; cv = cv[~cv.label.str.contains("cond") & cv.half_width_uA_mean.notna()]
        for _, row in cv.groupby("rate_mV_s", sort=True).tail(1).iterrows():
            c = r["cv_curves"][int(row.block)]; A = SAMPLES[s]["L0_mm"] * SAMPLES[s]["W_mm"] / 100
            curves.append(dict(sample=s, material=SAMPLES[s]["base"], mode=mode, rate=float(row.rate_mV_s), A=A, EG=c["EG"], up=(c["sym"] + c["half"]) / 1e3, down=(c["sym"] - c["half"]) / 1e3))
EG = curves[0]["EG"]
counts = pd.DataFrame([dict(material=c["material"], rate_mV_s=c["rate"], piece=SAMPLES[c["sample"]]["short"], run=c["mode"]) for c in curves])
cnt = counts.groupby(["material", "rate_mV_s"]).agg(n_curves=("run", "size"), n_pieces=("piece", "nunique"), curves=("piece", lambda x: "; ".join(f"{p} {m}" for p, m in zip(x, counts.loc[x.index, "run"])))).reset_index()
cnt.to_csv(OUT / "cv_layered_counts.csv", index=False); print(cnt[cnt.rate_mV_s == RATE_REF].to_string(index=False))


def layer(a, rate, per_area, legend=True):
    for m, name in MATERIAL.items():
        sel = [c for c in curves if c["material"] == m and c["rate"] == rate]
        if not sel: continue
        col = SAMPLES[m]["color"]; k = np.array([1 / c["A"] if per_area else 1.0 for c in sel])[:, None]
        for br in ("up", "down"):
            Y = np.array([c[br] for c in sel]) * k; mu = Y.mean(0); sd = Y.std(0, ddof=1) if len(sel) > 1 else np.zeros_like(mu)
            a.fill_between(EG, mu - sd, mu + sd, color=col, alpha=0.18, lw=0)
            a.plot(EG, mu, color=col, lw=1.6, label=f"{name} (n = {len(sel)} CVs, {len({c['sample'] for c in sel})} piece" + ("s" if len({c['sample'] for c in sel}) > 1 else "") + ")" if br == "up" else None)
        Yu = np.array([c["up"] for c in sel]) * k; Yd = np.array([c["down"] for c in sel]) * k        # close the loop at both ends
        for e in (0, -1): a.plot([EG[e], EG[e]], [Yu.mean(0)[e], Yd.mean(0)[e]], color=col, lw=1.6)
    a.axhline(0, color="0.6", lw=0.6); a.set_xlim(-1.0, 1.0); a.set_xlabel("potential (V)")
    if legend: a.legend(fontsize=8, loc="upper left")


fig, ax = plt.subplots(1, 2, figsize=(15, 6.2))
layer(ax[0], RATE_REF, False); ax[0].set_ylabel("current (mA)"); ax[0].set_title("raw current", fontsize=10)
layer(ax[1], RATE_REF, True); ax[1].set_ylabel("current per footprint (mA/cm2)"); ax[1].set_title("per cm2 of piece (one face): piece size taken out", fontsize=10)
fig.suptitle(f"All CVs at {RATE_REF:g} mV/s layered by material: line = mean loop, band = +- 1 SD across every piece and both its runs (FORCE and LENGTH).\n"
             "Naive pooling: the two runs of a piece count as two curves, and rounds 1 and 2 are mixed", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(OUT / "cv_layered.png", dpi=200); plt.close(fig)

rates = sorted({c["rate"] for c in curves})
fig, ax = plt.subplots(2, 4, figsize=(19, 9)); axf = ax.ravel()
for n, rt in enumerate(rates):
    layer(axf[n], rt, True, legend=(n == 0)); axf[n].set_title(f"{rt:g} mV/s", fontsize=10); axf[n].set_ylabel("current per footprint (mA/cm2)")
for a in axf[len(rates):]: a.set_visible(False)
fig.suptitle("All CVs layered by material at every scan rate, per cm2 of piece: line = mean loop, band = +- 1 SD across pieces and runs (naive pooling)", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.965)); fig.savefig(OUT / "cv_layered_all_rates.png", dpi=170); plt.close(fig)
print("wrote", OUT)
