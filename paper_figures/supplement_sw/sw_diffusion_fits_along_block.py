"""Square-wave block with the slab fits, ALONG 2, 3 and 4 overlaid (Yitong's sketch 2026-12-03): every measured waveform solid, every -1 V hold's
slab fit  y = d0 + s t + A slab(t; tau)  dashed black.  Same fits as marathon_pipeline v2 (results/<piece>/<mode>_res.pkl "fits"); traces are the
smoothed lever signal the fits were made on (closed["yraw"], zeroed at the block start), so the dashed lines sit exactly on what was fitted.
Outputs (default 100 s holds; pass another hold time as argv[1]):
  sw_diffusion_fits_along_block_{H}s.*          potential strip + strain + stress, shared time axis
  sw_diffusion_fits_along_block_{H}s_{strain,stress}.*   each on its own
Run: /opt/miniconda3/bin/python paper_figures/supplement_sw/sw_diffusion_fits_along_block.py [hold_s]"""
from pathlib import Path
import sys, pickle, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; ROOT = OUT.parents[1] / "11.03.26_BIG_DATA_MARATHON"; SRC = ROOT / "results"
sys.path.insert(0, str(ROOT / "code"))
from marathon_pipeline import slab
HOLD = float(sys.argv[1]) if len(sys.argv) > 1 else 100.0
PIECES = ["along_2", "along_3", "along_4"]; COL = "#2a6fbb"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 5.5, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "lines.linewidth": 0.7, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600, "axes.grid": False, "axes.edgecolor": "k", "axes.spines.top": True, "axes.spines.right": True})
UNIT = {"strain": "Strain (%)", "stress": "Stress (kPa)"}

def load(s, mode):
    r = pickle.load(open(SRC / s / f"{mode}_res.pkl", "rb")); nm = float(r["meta"]["norm"])
    B = [b for b in r["blocks"] if b["kind"] == "MA" and abs(b["half_s"] - HOLD) / HOLD < 0.02][0]; k = B["k"]; c = r["closed"][k]
    fits = []
    for (kk, n), f in sorted(r["fits"].items()):
        if kk != k: continue
        a0 = B["edges"][n]; o = f["y"][0] - np.interp(a0 + f["t"][0], c["t"], c["yraw"])                    # fit is on the absolute signal: shift onto the plotted trace
        tt = np.linspace(0, f["t"][-1], 300); d0, sl, A, kf = f["p"]
        fits.append(dict(t=a0 + tt, y=(d0 + sl * tt + A * slab(tt, kf) - o) * nm, tau=1 / (np.pi ** 2 * kf), ok=f["ok"]))
    return dict(t=c["t"], y=c["yraw"] * nm, edges=B["edges"], sign=B["sign"], x=B["x"], E=B["E"], fits=fits)

D = {(s, q): load(s, m) for s in PIECES for m, q in (("LENGTH", "strain"), ("FORCE", "stress"))}
T_END = max(d["t"][-1] for d in D.values())

def shade(a, d):
    for e, sg in zip(d["edges"], d["sign"]): a.axvspan(e, e + HOLD, color="white" if sg > 0 else "#e6e6e6", lw=0, zorder=0)

def panel(a, q, legend=True):
    shade(a, D[(PIECES[0], q)]); ys = []
    for s in PIECES:
        d = D[(s, q)]; a.plot(d["t"], d["y"], color=COL, lw=0.8, zorder=2); ys.append(d["y"])
    ys = np.concatenate(ys); pad = 0.08 * np.ptp(ys); a.set_ylim(ys.min() - pad, ys.max() + 5.5 * pad)
    for s in PIECES:                                                          # fits clipped to the data range so the steep onset stays out of the voltage headroom
        for f in D[(s, q)]["fits"]: a.plot(f["t"], np.where((f["y"] > ys.max() + pad) | (f["y"] < ys.min() - pad), np.nan, f["y"]), color="k", ls=(0, (3, 1.6)), lw=0.7, zorder=3)          # clip the fits' steep sqrt(t) onset to the data range
    a.set(xlim=(0, T_END), ylabel=UN_(q))
    a.set_yticks([v for v in a.get_yticks() if ys.min() - pad <= v <= ys.max() + pad])   # no strain/stress ticks in the voltage headroom
    vtrace(a, D[(PIECES[0], q)], label=legend)                              # 2026-12-16: red applied potential in the headroom; legend / τ text removed
def vtrace(a, d, label=False, hi=0.94, lo=0.84):
    """programmed +1 / -1 V as a red step line (axes-fraction y) in the headroom; no closing vertical at the right edge"""
    xs, ys = [], []
    for e, sg in zip(d["edges"], d["sign"]):
        if e >= T_END: break
        lv = hi if sg > 0 else lo; xs += [e, min(e + HOLD, T_END)]; ys += [lv, lv]
    a.plot(xs, ys, color="#c0392b", lw=0.8, zorder=4, transform=a.get_xaxis_transform(), solid_joinstyle="miter")
    if label:
        for e, sg in zip(d["edges"][:2], d["sign"][:2]):
            a.text(e + 0.08 * HOLD, (hi - 0.015) if sg > 0 else (lo - 0.015), "+1 V" if sg > 0 else "−1 V", color="#c0392b", fontsize=5.5,
                   ha="left", va="top", transform=a.get_xaxis_transform())
UN_ = lambda q: UNIT[q].replace(" (", "\n(")

def estrip(a):
    d = D[(PIECES[0], "strain")]; shade(a, d); a.plot(d["x"], d["E"], color="k", lw=0.6)
    a.set(xlim=(0, T_END), ylim=(-1.4, 1.4), yticks=[-1, 1], ylabel="E (V)"); plt.setp(a.get_xticklabels(), visible=False)

tag = f"{HOLD:g}s"
# combined: E + strain + stress
fig = plt.figure(figsize=(4.2, 2.95)); W, H = fig.get_size_inches(); ax_ = lambda y, h: fig.add_axes([0.55 / W, y / H, 3.5 / W, h / H])
aS = ax_(1.66, 1.18); aF = ax_(0.42, 1.18)                                    # E strip replaced by the red trace inside each panel
panel(aS, "strain"); panel(aF, "stress", legend=False)
plt.setp(aS.get_xticklabels(), visible=False); aF.set_xlabel("Time in block (s)")
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"sw_diffusion_fits_along_block_{tag}.{e}", bbox_inches="tight")
plt.close(fig)
# each quantity on its own
for q in ("strain", "stress"):
    fig = plt.figure(figsize=(4.2, 1.6)); W, H = fig.get_size_inches(); ax_ = lambda y, h: fig.add_axes([0.55 / W, y / H, 3.5 / W, h / H])
    a = ax_(0.42, 1.03); panel(a, q); a.set_xlabel("Time in block (s)")
    for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"sw_diffusion_fits_along_block_{tag}_{q}.{e}", bbox_inches="tight")
    plt.close(fig)
for (s, q), d in D.items(): print(s, q, [(round(f["tau"], 1), f["ok"]) for f in d["fits"]])
