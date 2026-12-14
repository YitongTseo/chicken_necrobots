"""Chronocoulometry from the square-wave holds (2026-12-05).
Every square-wave step (+-1 V) is a potential step, so its current is a chronoamperogram. For the 200 s and 1500 s holds:
  - Q(t) = integral of (i - leak), leak = mean current over the last 10 % of the hold
  - tau63 = time for Q to reach 63 % of its end value
  - early-time log-log slope of Q vs t: 0.5 = diffusion (Cottrell, Q ~ sqrt t), 1.0 = resistor-limited (constant current at first)
  - fits of the leak-subtracted current: single exponential (RC) vs both-faces slab diffusion  i ~ sum exp(-(2n+1)^2 t / tau_d)
-> results/chronocoulometry/*.csv, *.png
Run: /opt/miniconda3/bin/python code/chronocoulometry_steps.py"""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS
OUT = RESULTS / "chronocoulometry"; OUT.mkdir(exist_ok=True)
G = {"ALONG": ["along_2", "along_3", "along_4"], "AGAINST": ["against_2", "against_3"], "PPy film": ["pure_ppy_2", "pure_ppy_4"], "Decell": ["decell_2", "decell_3", "decell_4"]}
GC = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "PPy film": "#3b3b3b", "Decell": "#16a07a"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def slab_i(t, A, tau):                      # current of a both-faces slab after a step; tau = L^2/(pi^2 D)
    n = np.arange(0, 200)[:, None]
    return A * np.sum(np.exp(-(2 * n + 1) ** 2 * t / tau), axis=0)


def exp_i(t, A, tau): return A * np.exp(-t / tau)


def r2(y, f): return 1 - np.sum((y - f) ** 2) / np.sum((y - y.mean()) ** 2)


def steps_of(b):
    """split an MA block into constant-potential holds"""
    E = np.round(b["E"]); edges = np.r_[0, np.flatnonzero(np.diff(E)) + 1, len(E)]
    return [(E[a], b["t"][a:z] - b["t"][a], b["i_uA"][a:z]) for a, z in zip(edges[:-1], edges[1:]) if z - a > 20]


rows, curves = [], {}
for g, ss in G.items():
    for s in ss:
        for mode in ("LENGTH", "FORCE"):
            p = RESULTS / s / f"{mode}_res.pkl"
            if not p.exists(): continue
            r = pickle.load(open(p, "rb"))
            if r["meta"].get("pot_borrowed"): continue                     # no real current for this run
            for b in [b for b in r["blocks"] if b["kind"] == "MA"]:
                half = round(1 / (2 * float(b["label"].split(" Hz")[0])))
                if half not in (200, 1500): continue
                for k, (E, t, i) in enumerate(steps_of(b)):
                    if k == 0 or t[-1] < 0.9 * half: continue                 # first step follows the previous block / truncated
                    i = i / 1000.0                                              # mA
                    leak = i[t > 0.9 * t[-1]].mean(); y = (i - leak) * np.sign(E)
                    m = t > 0
                    Q = np.r_[0, np.cumsum((y[1:] + y[:-1]) / 2 * np.diff(t))]  # mC
                    Qend = Q[-1]; tau63 = t[np.argmax(Q >= 0.632 * Qend)]
                    w = (t > 2 * np.median(np.diff(t))) & (Q > 0.05 * Qend) & (Q < 0.4 * Qend)
                    slope = np.polyfit(np.log(t[w]), np.log(Q[w]), 1)[0] if w.sum() > 4 else np.nan
                    ff = (t > 0) & (t < 0.6 * t[-1])
                    try:
                        pe, _ = curve_fit(exp_i, t[ff], y[ff], p0=[y[ff][0], tau63], maxfev=20000); r2e = r2(y[ff], exp_i(t[ff], *pe))
                        pd_, _ = curve_fit(slab_i, t[ff], y[ff], p0=[y[ff][0] / 3, tau63 * 3], maxfev=20000); r2d = r2(y[ff], slab_i(t[ff], *pd_))
                    except RuntimeError:
                        continue
                    T = SAMPLES[s]["T_mm"]
                    rows.append(dict(group=g, piece=s, mode=mode, hold_s=half, step=k, E_V=E, T_mm=T, leak_mA=leak, Q_mC=Qend, tau63_s=tau63,
                                     loglog_slope_Q=slope, tau_exp_s=pe[1], r2_exp=r2e, tau_slab_s=pd_[1], r2_slab=r2d,
                                     D_if_slab_cm2_s=(T / 10) ** 2 / (np.pi ** 2 * pd_[1])))
                    curves.setdefault((g, s, half, E), []).append((t, Q / Qend, y))
D = pd.DataFrame(rows); D.to_csv(OUT / "chronocoulometry_steps.csv", index=False, float_format="%.4g")
S = D.groupby(["group", "piece", "hold_s", "E_V"]).agg(T_mm=("T_mm", "first"), n=("step", "size"), tau63_s=("tau63_s", "median"), loglog=("loglog_slope_Q", "median"),
                                                     r2_exp=("r2_exp", "median"), r2_slab=("r2_slab", "median"), tau_exp_s=("tau_exp_s", "median"),
                                                     tau_slab_s=("tau_slab_s", "median"), Q_mC=("Q_mC", "median")).reset_index()
S.to_csv(OUT / "chronocoulometry_summary.csv", index=False, float_format="%.4g")
print(S.round(3).to_string())

# figure: Q/Qend vs sqrt(t), i vs t log-log, tau63 vs thickness
f, ax = plt.subplots(1, 3, figsize=(14, 4))
for (g, s, half, E), cs in curves.items():
    if half != 1500 or E > 0: continue
    t, q, y = cs[0]
    ax[0].plot(np.sqrt(t), q, color=GC[g], lw=1, alpha=0.8)
    m = (t > 0) & (y > 0); ax[1].loglog(t[m], y[m] / y[m][0], color=GC[g], lw=1, alpha=0.8)
tt = np.logspace(-0.5, 3, 50); ax[1].loglog(tt, (tt / tt[0]) ** -0.5, "k:", lw=1); ax[1].text(tt[-1], (tt[-1] / tt[0]) ** -0.5, " slope −½\n (Cottrell)", fontsize=8, va="center")
ax[0].set(xlabel="√t (s^½)", ylabel="Q / Q(end)", title="−1 V, 1500 s holds: Q vs √t", xlim=(0, 20))
ax[1].set(xlabel="t (s)", ylabel="i / i(first sample), leak removed", title="Current decay (diffusion = straight −½ line)", ylim=(1e-4, 2))
for g in G:
    w = S[(S.group == g) & (S.hold_s == 1500)]
    ax[2].plot(w.T_mm, w.tau63_s, "o" , color=GC[g], ms=6, label=g, mfc="none")
    w = S[(S.group == g) & (S.hold_s == 200)]; ax[2].plot(w.T_mm, w.tau63_s, "s", color=GC[g], ms=5)
th = np.linspace(0.02, 0.2, 50); ax[2].plot(th, 15 * (th / 0.025) ** 2, color="0.7", lw=1); ax[2].text(0.07, 15 * (0.07 / 0.025) ** 2, " τ ~ thickness²\n (diffusion, anchored on film)", fontsize=8, color="0.4")
ax[2].set(xscale="log", yscale="log", xlabel="Piece thickness (mm)", ylabel="τ63 from Q(t) (s)", title="τ63 vs thickness (○ 1500 s, □ 200 s holds)"); ax[2].legend(fontsize=8)
from matplotlib.lines import Line2D
ax[0].legend([Line2D([], [], color=c) for c in GC.values()], GC.keys(), fontsize=8, loc="lower right")
f.tight_layout(); f.savefig(OUT / "chronocoulometry_overview.png"); plt.close(f)
