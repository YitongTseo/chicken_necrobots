"""Explainer figures (2026-12-03): what CV capacitance is, the b-value test, the slab-diffusion model behind the square-wave fits, and
whether ion transport into the tissue is faster or slower than into the PPy film.  -> results/explainer_diffusion/*.png
Run: /opt/miniconda3/bin/python code/explainer_diffusion.py"""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS
from marathon_pipeline import slab
OUT = RESULTS / "explainer_diffusion"; OUT.mkdir(exist_ok=True)
G = {"ALONG": ["along_2", "along_3", "along_4"], "AGAINST": ["against_2", "against_3"], "PPy film": ["pure_ppy_2", "pure_ppy_4"], "Decell": ["decell_2", "decell_3", "decell_4"]}
GC = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "PPy film": "#3b3b3b", "Decell": "#16a07a"}
RATES = [5, 10, 20, 50, 100, 200]; RC = plt.get_cmap("viridis")
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.8, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
col = lambda k: RC(0.9 * k / (len(RATES) - 1))
def save(f, n): f.savefig(OUT / f"{n}.png"); plt.close(f)

# 1. capacitance: ideal capacitor vs ALONG 2
r = pickle.load(open(RESULTS / "along_2/LENGTH_res.pkl", "rb")); cv = r["cv"]; cv = cv[~cv.label.str.contains("cond")]; last = cv.groupby("rate_mV_s").block.max()
f, ax = plt.subplots(1, 3, figsize=(12.5, 3.6))
E = np.r_[np.linspace(1, -1, 200), np.linspace(-1, 1, 200)]; C = 0.11
for k, v in enumerate(RATES):
    i = np.r_[-np.ones(200), np.ones(200)] * C * v / 1000 * 1000; ax[0].plot(E, i, color=col(k), lw=1.6)
ax[0].set(title="Ideal capacitor: i = C × v", xlabel="E (V)", ylabel="Current (mA)")
for k, v in enumerate(RATES):
    c = r["cv_curves"][int(last[v])]; ax[1].plot(c["E"], c["i"] / 1000, color=col(k), lw=1.2, label=f"{v} mV/s")
    ax[2].plot(c["E"], c["i"] / 1000 / (v / 1000) / 1000, color=col(k), lw=1.2)
ax[1].set(title="ALONG 2, measured current", xlabel="E (V)", ylabel="Current (mA)"); ax[1].legend(fontsize=8, loc="upper left")
ax[2].set(title="Measured current ÷ scan rate = apparent C", xlabel="E (V)", ylabel="i / v  (F)")
f.tight_layout(); save(f, "1_capacitance")

# 2. b-value: current vs scan rate, plus a series R-C model
d = pd.read_csv(RESULTS.parent.parent / "paper_figures/supplement_cv/cv_delta_all.csv"); d = d[d.quantity == "I"]
f, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
a = ax[0]; v = np.array(RATES, float)
for g, ss in G.items():
    for s in ss:
        w = d[d.piece == s].sort_values("rate_mV_s"); a.plot(w.rate_mV_s, w.delta / 2, "o-", color=GC[g], ms=3.5, lw=1, label=g if s == ss[0] else None)
for b, ls in ((1, "--"), (0.5, ":")):
    a.plot(v, 0.25 * (v / 5) ** b, color="0.4", ls=ls, lw=1); a.text(200, 0.25 * 40 ** b, f"  b = {b}", va="center", fontsize=8.5, color="0.35")
a.set(xscale="log", yscale="log", xlabel="Scan rate (mV/s)", ylabel="Peak current, (max − min)/2 (mA)", title="Measured: every slope is b ≈ 0.1–0.3"); a.legend(fontsize=8, loc="lower right")
a = ax[1]; Rs, Cm = 200.0, 0.11
for k, vv in enumerate([5, 20, 50, 200]):
    vr = vv / 1000; T = 2 / vr; t = np.linspace(0, 2 * T, 4000); Ein = np.where(t < T, 1 - vr * t, -1 + vr * (t - T))
    q = 0.0; Vc = 1.0; ii = []
    dt = t[1] - t[0]
    for e in Ein: i_ = (e - Vc) / Rs; Vc += i_ * dt / Cm; ii.append(i_)
    a.plot(Ein, np.array(ii) * 1000, color=col([5, 10, 20, 50, 100, 200].index(vv)), lw=1.4, label=f"{vv} mV/s")
a.set(xlabel="E (V)", ylabel="Current (mA)", title=f"A plain resistor + capacitor (R = {Rs:.0f} Ω, C = {Cm*1000:.0f} mF)"); a.legend(fontsize=8)
f.tight_layout(); save(f, "2_b_value")

# 3. slab diffusion concept
f, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
x = np.linspace(-1, 1, 400)
def profile(x, tt):
    n = np.arange(0, 60)[:, None]; return 1 - np.sum(4 / ((2 * n + 1) * np.pi) * (-1) ** n * np.cos((2 * n + 1) * np.pi * x / 2) * np.exp(-(2 * n + 1) ** 2 * np.pi ** 2 * tt / 4 * 4 / np.pi ** 2), axis=0)
for k, tt in enumerate([0.02, 0.1, 0.3, 0.7, 1.5, 3]):
    ax[0].plot(x, np.clip(profile(x, tt), 0, 1), color=RC(0.9 * k / 5), lw=1.6, label=f"t = {tt:g} τ")
ax[0].set(xlabel="Position across the thickness (face … centre … face)", ylabel="Ion filling (fraction)", title="Ions enter from both faces"); ax[0].legend(fontsize=8, ncol=2)
tt = np.linspace(0, 4, 300); ax[1].plot(tt, slab(tt, 1 / np.pi ** 2), color="#2a6fbb", lw=2)
ax[1].plot(tt, 1 - np.exp(-tt), color="0.5", ls="--", lw=1.2, label="plain RC charging, 1 − e^(−t/τ)")
ax[1].axvline(1, color="0.7", lw=0.8); ax[1].text(1.05, 0.15, "t = τ = L²/(π²D)", fontsize=9)
ax[1].set(xlabel="Time / τ", ylabel="Total uptake → strain (fraction)", title="Slab model used for the square-wave fits"); ax[1].legend(fontsize=8, loc="lower right")
f.tight_layout(); save(f, "3_slab_model")

# 4. ALONG 2 100 s holds with the slab fit
c = r["closed"]; k_ = [b["k"] for b in r["blocks"] if b["kind"] == "MA" and abs(b["half_s"] - 100) < 1][0]; cc = c[k_]; t, y = cc["t"], cc["ypw_u"] * float(r["meta"]["norm"])
f, a = plt.subplots(figsize=(8, 3.4))
for e in (100, 300): a.axvspan(e, e + 100, color="#ececec", lw=0)
a.plot(t, y, color="#2a6fbb", lw=1.2, label="ALONG 2, measured strain")
for s0 in (100, 300):                                                                   # fit the -1 V (grey) holds only: the +1 V rise is still linear at 100 s, so it has no tau
    m = (t >= s0) & (t <= s0 + 100); tt_, yy = t[m] - s0, y[m]
    p, _ = curve_fit(lambda q, d0, A, kk: d0 + A * slab(q, kk), tt_, yy, p0=[yy[0], yy[-1] - yy[0], 1 / (np.pi ** 2 * 20)], maxfev=20000)
    a.plot(t[m], p[0] + p[1] * slab(tt_, p[2]), color="k", ls="--", lw=1, label="slab fit" if s0 == 0 else None)
    a.text(s0 + 50, 0.5, f"τ = {1 / (np.pi ** 2 * p[2]):.0f} s", ha="center", fontsize=9)
for s0 in (0, 200): a.text(s0 + 50, 1.12, "+1 V: still a straight\nramp at 100 s", ha="center", fontsize=8, color="0.35")
a.set(xlabel="Time in block (s)", ylabel="Strain (%)", title="ALONG 2, 100 s holds: the −1 V relaxation follows the slab curve (white +1 V, grey −1 V)"); a.legend(fontsize=8, loc="upper right")
f.tight_layout(); save(f, "4_step_fit")

# 5. tissue vs film: tau vs thickness, with RC
cap = pd.read_csv(RESULTS / "all_pieces/cv_capacitance.csv"); cap = cap[cap.rate_mV_s == 2.5].groupby("sample").C_Q_mF.mean()
eis = pd.read_csv(RESULTS / "eis/eis_table.csv"); rs = eis[eis.stage == "before"].set_index("sample").Rs_ohm
rows = []
for g, ss in G.items():
    for s in ss:
        tau = []
        for m in ("LENGTH", "FORCE"):
            p_ = RESULTS / s / f"{m}_res.pkl"
            if p_.exists():
                st = pickle.load(open(p_, "rb"))["steps"]
                if len(st): x_ = st[(st.fit_ok == True) & (st.E_V < 0) & (st.hold_s.isin([50, 100, 200]))]; tau += list(x_.fit_tau_s)
        rows.append(dict(group=g, piece=s, T_mm=SAMPLES[s]["T_mm"], tau_s=np.median(tau) if tau else np.nan, n_fits=len(tau), Rs_ohm=rs.get(s, np.nan), C_mF=cap.get(s, np.nan)))
T = pd.DataFrame(rows); T["RC_s"] = T.Rs_ohm * T.C_mF / 1000; T["D_if_diffusion_cm2_s"] = (T.T_mm / 10) ** 2 / (np.pi ** 2 * T.tau_s); T.to_csv(OUT / "tau_vs_thickness.csv", index=False, float_format="%.4g")
f, ax = plt.subplots(1, 2, figsize=(10.5, 3.9)); a = ax[0]
th = np.linspace(0.015, 0.2, 100)
for D, xl in ((1e-8, 0.06), (1e-7, 0.2), (1e-6, 0.2)):
    a.plot(th, (th / 10) ** 2 / (np.pi ** 2 * D), color="0.75", lw=1); a.text(xl, (xl / 10) ** 2 / (np.pi ** 2 * D), f" D = {D:g} cm²/s", fontsize=8, color="0.45", va="top")
for g in G:
    w = T[(T.group == g) & T.tau_s.notna()]; a.plot(w.T_mm, w.tau_s, "o", color=GC[g], ms=7, label=g)
a.set(xscale="log", yscale="log", xlim=(0.015, 0.4), ylim=(1, 2000), xlabel="Piece thickness (mm)", ylabel="Fitted τ at −1 V (s)", title="Diffusion predicts τ ~ thickness²; data are flat")
a.legend(fontsize=8, loc="upper left")
a = ax[1]
for g in G:
    w = T[(T.group == g) & T.tau_s.notna()]; a.plot(w.RC_s, w.tau_s, "o", color=GC[g], ms=7, label=g)
lim = (3, 80); a.plot(lim, lim, color="0.6", ls="--", lw=1); a.text(60, 66, "τ = RC", fontsize=8.5, color="0.45")
a.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Rs (EIS) × C (CV, 2.5 mV/s)  (s)", ylabel="Fitted τ (s)", title="…and sit near the cell's RC time")
f.tight_layout(); save(f, "5_tissue_vs_film")
print(T.round(3).to_string())
