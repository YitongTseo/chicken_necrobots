"""
The CV gap divided by the scan rate, for every piece and every scan rate.

For each CV: half the gap between the forward and return sweep at each potential (the charging current), divided by the
scan rate = the apparent capacitance at that potential (uA / (mV/s) = mF).  If a piece were an ideal capacitor the curves
for all scan rates would lie on top of each other.  They do not: the faster the scan, the lower the curve.
One run per piece (LENGTH; FORCE for AGAINST #2, whose LENGTH run has no potentiostat record), last scan at each rate.
Bottom-right panel: the window average of each curve against scan rate, all pieces together.
Output: results/ecsa/ecsa_gap_over_rate.png
"""
import sys, pickle
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, ORDER, ORDER2, EXCLUDE_COMPARE, RESULTS

OUT = RESULTS / "ecsa"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.color": "#e1e0d9", "axes.spines.top": False, "axes.spines.right": False})
data = {}
for s in [x for x in ORDER + ORDER2 if x not in EXCLUDE_COMPARE]:
    for mode in ("LENGTH", "FORCE"):
        f = RESULTS / s / f"{mode}_res.pkl"
        if not f.exists(): continue
        r = pickle.load(open(f, "rb")); cv = r["cv"]; cv = cv[~cv.label.str.contains("cond") & cv.half_width_uA_mean.notna()]
        if len(cv) < 5: continue
        last = cv.groupby("rate_mV_s", sort=True).tail(1)
        data[s] = (mode, [(float(x.rate_mV_s), r["cv_curves"][int(x.block)]) for _, x in last.iterrows()]); break
rates = sorted({rt for _, v in data.values() for rt, _ in v}); cmap = plt.cm.viridis_r
col = {rt: cmap(0.08 + 0.87 * k / (len(rates) - 1)) for k, rt in enumerate(rates)}

fig, ax = plt.subplots(4, 4, figsize=(19, 16.5)); axf = ax.ravel()
for n, (s, (mode, cs)) in enumerate(data.items()):
    a = axf[n]
    for rt, c in cs:
        y = c["half"] / rt; a.plot(c["EG"], np.where(y > 0, y, np.nan), color=col[rt], lw=1.2, label=f"{rt:g} mV/s")
    a.set_yscale("log"); a.set_xlim(-1, 1); a.set_xlabel("potential (V)"); a.set_ylabel("half gap / scan rate (mF)"); a.set_title(f"{SAMPLES[s]['short']} ({mode} run)", fontsize=10)
    if n == 0: a.legend(fontsize=7, title="scan rate", title_fontsize=7.5, ncol=2, loc="lower center")
for a in axf[len(data):-1]: a.set_visible(False)
a = axf[-1]
for s, (mode, cs) in data.items():
    a.loglog([rt for rt, _ in cs], [c["half"].mean() / rt for rt, c in cs], "o-", color=SAMPLES[SAMPLES[s].get("base", s)]["color"], ms=3.5, lw=1, alpha=0.85, label=SAMPLES[s]["short"])
xr = np.array(rates); a.loglog(xr, 300 / xr, "--", color="0.55", lw=0.9, label="slope -1 (current fixed by resistance)")
a.set_xlabel("scan rate (mV/s)"); a.set_ylabel("window average of half gap / scan rate (mF)"); a.set_title("all pieces: average over the window vs scan rate", fontsize=10); a.legend(fontsize=6.5, ncol=2)
fig.suptitle("CV gap divided by scan rate (apparent capacitance) at every potential, every scan rate, every piece. An ideal capacitor would give one curve per piece;\n"
             "here the curve drops as the scan gets faster, because less of the material has time to charge. Log vertical axis; points where the sweeps cross (gap < 0) are not drawn", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.955)); fig.savefig(OUT / "ecsa_gap_over_rate.png", dpi=170); plt.close(fig)
print({s: m for s, (m, _) in data.items()}); print("wrote", OUT / "ecsa_gap_over_rate.png")
