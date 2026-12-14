"""Joint (shared-parameter) fits of the before/after EIS spectra of the PPy-containing pieces, to see what can be fitted together.
Model per spectrum: Randles + finite reflective Warburg (R-Wo, as in eis_fits.py): Rs + [CPE(Q, n) || (Rct + R_W coth(sqrt(jw tau))/sqrt(jw tau))].
Windows: the per-spectrum stationarity windows from results/eis/eis_fits.csv (R-Wo rows), i.e. the drifted slow points are out.
Variants (parameters shared across spectra, all others per spectrum):
  free           nothing shared (reference; same as eis_fits.py)
  n_shared       one CPE exponent n for all spectra of all pieces (same material / fabrication -> same porous-electrode dispersion)
  n_mat          one n per material (ALONG tissue, AGAINST tissue, pure PPy)
  tau_piece      one Warburg time constant tau per piece (before = after): tests whether the day changed the diffusion time L^2/D
  n_shared+tau   both
The electrolyte resistance is NOT fitted as a shared parameter: it sits in series with each piece's own contact/film resistance
and the two cannot be separated by any fit; the data only bound it: R_sol <= min(Rs) over all spectra.
Outputs results/eis/eis_global_fit.csv (per spectrum x variant: rms, parameters) and eis_global_fit.png.
Usage: /opt/miniconda3/bin/python code/eis_global_fit.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS

OUT = RESULTS / "eis"
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.color": "#e1e0d9", "axes.spines.top": False, "axes.spines.right": False})
sp = pd.read_csv(OUT / "eis_spectra.csv"); sp = sp[~sp.stage.str.contains("clamp")].copy(); sp["Z"] = sp.Zre_ohm - 1j * sp.Zim_ohm
fits = pd.read_csv(OUT / "eis_fits.csv"); fits = fits[fits.model == "R-Wo"].set_index(["sample", "stage"])
PIECES = ["pure_ppy", "along", "against", "pure_ppy_2", "along_2", "against_2", "along_3", "along_4", "against_3", "pure_ppy_3", "pure_ppy_4"]
STAGES = ("before", "after", "after (2nd sweep)"); ABBR = {"before": "bef", "after": "aft", "after (2nd sweep)": "aft2"}
MAT = {s: SAMPLES[s]["base"] for s in PIECES}
specs = []                                             # (sample, stage, w, Z, free params)
for s in PIECES:
    for st in STAGES:
        g = sp[(sp["sample"] == s) & (sp.stage == st)].sort_values("f_Hz", ascending=False)
        if g.empty or (s, st) not in fits.index:
            continue
        r = fits.loc[(s, st)]; keep = (g.f_Hz.values >= r.f_min_Hz) & (g.f_Hz.values <= r.f_max_Hz)
        specs.append(dict(sample=s, stage=st, w=2 * np.pi * g.f_Hz.values[keep], Z=g.Z.values[keep], f_min=r.f_min_Hz,
                          p0=np.array([r.Rs, r.Rct, r.Q, r.n, r.R_W, r.tau]), rms_free=r.rms_rel_pct))
NS = len(specs); NL = np.log10
PN = ["Rs", "Rct", "Q", "n", "R_W", "tau"]


def z_rwo(p, w):
    Rs, Rct, Q, n, RW, tau = p; s = np.sqrt(1j * w * tau)
    return Rs + 1 / (Q * (1j * w) ** n + 1 / (Rct + RW / np.tanh(s) / s))


def run_variant(name, share_n=None, share_tau=False):
    """share_n: None | 'all' | 'material'. Parameter vector = per-spectrum free params (log10) + shared ones (log10)."""
    # map each spectrum's 6 params to indices in the global vector
    idx = np.zeros((NS, 6), dtype=int); cur = 0; shared = {}
    for i, S in enumerate(specs):
        for j, pn in enumerate(PN):
            key = None
            if pn == "n" and share_n == "all": key = ("n", "all")
            if pn == "n" and share_n == "material": key = ("n", MAT[S["sample"]])
            if pn == "tau" and share_tau: key = ("tau", S["sample"])
            if key is None:
                idx[i, j] = cur; cur += 1
            else:
                if key not in shared: shared[key] = cur; cur += 1
                idx[i, j] = shared[key]
    lo = np.full(cur, -9.0); hi = np.full(cur, 6.0); x0 = np.zeros(cur)
    for i, S in enumerate(specs):
        p0 = S["p0"]; Z = S["Z"]
        b = [(NL(0.7 * Z.real[0]), NL(1.05 * Z.real[0])), (0, 5), (-7, -1), (NL(0.2), 0), (0, 6), (-3, 4)]   # n >= 0.2 since 2026-11-18, as in eis_fits.py
        for j in range(6):
            k = idx[i, j]; lo[k] = max(lo[k], b[j][0]) if lo[k] > -9 else b[j][0]; hi[k] = min(hi[k], b[j][1]) if hi[k] < 6 else b[j][1]
            x0[k] = NL(np.clip(p0[j], 10 ** lo[k] * 1.001, 10 ** hi[k] * 0.999)) if x0[k] == 0 else (x0[k] + NL(np.clip(p0[j], 10 ** lo[k] * 1.001, 10 ** hi[k] * 0.999))) / 2
    wts = [1 / np.sqrt(len(S["w"])) for S in specs]                  # equal weight per spectrum
    def resid(x):
        out = []
        for i, S in enumerate(specs):
            r = (z_rwo(10 ** x[idx[i]], S["w"]) - S["Z"]) / np.abs(S["Z"]); out.append(np.r_[r.real, r.imag] * wts[i])
        return np.concatenate(out)
    best = None; rng = np.random.default_rng(0)
    for k in range(6):
        xs = x0 if k == 0 else np.clip(x0 + rng.normal(0, 0.15, cur), lo + 1e-6, hi - 1e-6)
        r = least_squares(resid, xs, bounds=(lo, hi), max_nfev=20000)
        if best is None or r.cost < best.cost: best = r
    x = best.x; rows = []
    for i, S in enumerate(specs):
        p = 10 ** x[idx[i]]; r = (z_rwo(p, S["w"]) - S["Z"]) / np.abs(S["Z"]); rms = np.sqrt(np.mean(np.r_[r.real, r.imag] ** 2)) * 100
        rows.append(dict(variant=name, sample=S["sample"], stage=S["stage"], f_min_Hz=S["f_min"], rms_rel_pct=rms, rms_free_pct=S["rms_free"], **dict(zip(PN, p))))
    return pd.DataFrame(rows), {k: 10 ** x[v] for k, v in shared.items()}


res, shared_vals = [], {}
for name, kw in (("free", {}), ("n_shared", dict(share_n="all")), ("n_mat", dict(share_n="material")), ("tau_piece", dict(share_tau=True)), ("n_shared+tau", dict(share_n="all", share_tau=True))):
    d, sh = run_variant(name, **kw); res.append(d); shared_vals[name] = sh
res = pd.concat(res); res.to_csv(OUT / "eis_global_fit.csv", index=False)
pd.set_option("display.width", 250, "display.float_format", "{:.4g}".format)
summ = res.pivot_table(index=["sample", "stage"], columns="variant", values="rms_rel_pct").reindex(columns=["free", "n_shared", "n_mat", "tau_piece", "n_shared+tau"])
print("rms of the fit (% of |Z|) per spectrum and variant:\n" + summ.to_string())
print("\nshared values:")
for name, sh in shared_vals.items():
    for k, v in sh.items(): print(f"  {name:14s} {k[0]} [{k[1]}] = {v:.4g}")
rs_min = res[res.variant == "free"].Rs.min(); who = res[(res.variant == "free") & (res.Rs == rs_min)].iloc[0]
print(f"\nelectrolyte resistance bound: R_sol <= min Rs = {rs_min:.1f} ohm ({who['sample']} {who.stage}); it cannot be fitted separately from the pieces' own series resistance.")
tp = res[res.variant == "tau_piece"].groupby("sample").tau.first(); tf = res[(res.variant == "free") & (res.stage.isin(["before", "after"]))].pivot(index="sample", columns="stage", values="tau")
print("\nWarburg time constant tau (s): free before / free after / shared per piece:\n" + pd.concat([tf, tp.rename("shared")], axis=1).to_string())

# figure: rms per spectrum per variant; tau before vs after (free) with the shared value
fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
labels = [f"{SAMPLES[s]['short']} {ABBR[st]}" for s, st in summ.index]; xs = np.arange(len(labels)); w = 0.16
for k, v in enumerate(summ.columns):
    ax[0].bar(xs + (k - 2) * w, summ[v], w, label=v)
ax[0].set_xticks(xs); ax[0].set_xticklabels(labels, rotation=60, ha="right", fontsize=8); ax[0].set_ylabel("rms of fit (% of |Z|)"); ax[0].legend(fontsize=8); ax[0].set_title("fit quality per spectrum: free vs shared-parameter fits")
for s in tf.index:
    c = SAMPLES[s]["color"]; ax[1].plot([0, 1], [tf.loc[s, "before"], tf.loc[s, "after"]], "o-", color=c, label=f"{SAMPLES[s]['short']} (shared {tp[s]:.1f} s)")
ax[1].set_yscale("log"); ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["before", "after"]); ax[1].set_ylabel("Warburg tau = L^2/D (s), free fits"); ax[1].legend(fontsize=7); ax[1].set_title("diffusion time constant before vs after the day")
fig.suptitle("Joint R-Wo fits of all PPy pieces on their stationarity windows; shared n = " + ", ".join(f"{k[1]}: {v:.3f}" for k, v in shared_vals["n_mat"].items()) + f"; all: {shared_vals['n_shared'][('n', 'all')]:.3f}", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "eis_global_fit.png"); plt.close(fig); print("wrote", OUT / "eis_global_fit.png")
