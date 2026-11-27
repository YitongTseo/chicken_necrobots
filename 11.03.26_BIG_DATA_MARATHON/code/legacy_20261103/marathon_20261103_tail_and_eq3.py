"""
Follow-up to marathon_20261103_analysis.py (2026-11-03).

1. TAIL / "OCP" CREEP: the scope kept logging for ~250 s after the last MultiStep block
   (1500 s / 1500 s) ended at scope t = 9106.75 s. NOT open circuit: Yitong's PSTrace script
   holds the cell at +1 V after the last measurement (confirmed 2026-11-03), so the tail is the
   start of an un-logged +1 V step following the longest reduction of the run.
   Fit the tail with linear, log and power-law creep laws and compare with the slide
   during the last 250 s of each 1500 s hold.

2. PAPER METHOD (Harjo et al., PLoS ONE 2020, doi 10.1371/journal.pone.0232851, Eqs 3-4):
       ln(1 - Q/Q_t) = -b t ,   D = b h^2 / 2
   applied to every square-wave step of this run, to see what the method returns when the
   current is dominated by a constant leak. For a pure constant current Q/Q_t = t/T exactly,
   so b is set by the hold time T alone and D comes out proportional to frequency.
   h is unknown: b is reported, D is given for a placeholder h = 100 um (D scales as h^2).
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

POT = "11.03.26-strain_potentials.csv"
SCOPE = "11.03.26_pure_ppy_strain_scope_log_20261103_120400.csv"
OUT = "marathon_20261103_"
GAIN = -413.0; POT_DELTA_S = -9.75
BLUE, ORANGE, GREEN, YELLOW, PINK, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#7b5cd6"
MA_LABEL = {12: "0.1 Hz", 13: "0.05 Hz", 14: "0.025 Hz", 15: "0.01 Hz", 16: "0.005 Hz", 17: "0.0025 Hz", 18: "1/3000 Hz"}
MA_F = {12: 0.1, 13: 0.05, 14: 0.025, 15: 0.01, 16: 0.005, 17: 0.0025, 18: 1 / 3000}

# ---------------- load ----------------
sc = pd.read_csv(SCOPE)
sc["t"] = sc["elapsed_s"].values
sc["d_um"] = sc["ch2_MEAN_V"].values * GAIN
T0 = pd.Timestamp(sc["timestamp"].iloc[0])

lines = open(POT, encoding="utf-16").read().splitlines()
stamps = lines[4].split(",")
raw = pd.read_csv(POT, encoding="utf-16", skiprows=6, header=None, low_memory=False)
steps = []
for k in range(12, 19):
    t = pd.to_numeric(raw.iloc[:, 2 * k], errors="coerce").values
    i = pd.to_numeric(raw.iloc[:, 2 * k + 1], errors="coerce").values
    m = np.isfinite(t) & np.isfinite(i); t, i = t[m], i[m]
    t0 = (pd.Timestamp(stamps[2 * k + 1]) - T0).total_seconds() + POT_DELTA_S
    sgn = np.sign(i); edges = np.r_[0, np.where(np.diff(sgn) != 0)[0] + 1, len(t)]
    for s, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        tt, ii = t[a:b] - t[a], i[a:b]
        if len(tt) < 10: continue
        steps.append(dict(block=k, label=MA_LABEL[k], f_Hz=MA_F[k], step=s, E_V=float(np.sign(ii.mean())),
                          hold_s=tt[-1] - tt[0], t_abs=t0 + t[a], tt=tt, i_uA=ii))
last = steps[-1]; T_END = last["t_abs"] + last["hold_s"]
print(f"last step ends at scope t = {T_END:.1f} s; scope log ends at {sc.t.iloc[-1]:.1f} s "
      f"-> tail = {sc.t.iloc[-1]-T_END:.0f} s")

# ---------------- 1. tail creep ----------------
tail = sc[sc.t > T_END + 2].copy()          # skip the switch-off transient
tau = tail.t.values - T_END; d = tail.d_um.values; d = d - d[0]
lin = np.polyfit(tau, d, 1)
p_log, _ = curve_fit(lambda x, a, c: a * np.log1p(x / c), tau, d, p0=[-50, 50], maxfev=20000)
p_pow, _ = curve_fit(lambda x, a, n: a * x ** n, tau, d, p0=[-1, 1], maxfev=20000)
def r2(y, yh): return 1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)
fits = {"linear": (np.polyval(lin, tau), f"{lin[0]:+.3f} um/s"),
        "log  a*ln(1+t/c)": (p_log[0] * np.log1p(tau / p_log[1]), ("degenerate (collapses to the line)" if p_log[1] > 1e4 else f"a={p_log[0]:.1f} um, c={p_log[1]:.0f} s")),
        "power a*t^n": (p_pow[0] * tau ** p_pow[1], f"a={p_pow[0]:.3f}, n={p_pow[1]:.2f}")}
print("\nTAIL (after last step, cell presumably off), displacement relative to start of tail:")
for k, (yh, txt) in fits.items(): print(f"  {k:18s} {txt:35s} R2={r2(d, yh):.4f}")
rows = []
for a in range(0, int(tau[-1]) - 49, 50):
    m = (tau >= a) & (tau < a + 50)
    rows.append(dict(window_s=f"{a}-{a+50}", rate_um_per_s=np.polyfit(tau[m], d[m], 1)[0]))
print(pd.DataFrame(rows).round(3).to_string(index=False))
# compare with the last 250 s of each 1500 s hold and the last 250 s of the 200 s block
cmp = []
for s in steps[-2:]:
    t1, t2 = s["t_abs"] + s["hold_s"] - 250, s["t_abs"] + s["hold_s"]
    w = sc[(sc.t > t1) & (sc.t < t2)]
    cmp.append(dict(segment=f"last 250 s of {s['E_V']:+.0f} V x {s['hold_s']:.0f} s", rate_um_per_s=np.polyfit(w.t, w.d_um, 1)[0]))
cmp.append(dict(segment=f"tail {tau[-1]:.0f} s (+1 V, unlogged)", rate_um_per_s=lin[0]))
print(pd.DataFrame(cmp).round(3).to_string(index=False))
tail_total = d[-1]
print(f"tail total change: {tail_total:+.1f} um over {tau[-1]:.0f} s")

# ---------------- 2. paper Eq 3/4 ----------------
H_CM = 100e-4   # placeholder 100 um
rows = []
for s in steps:
    tt, ii = s["tt"], np.abs(s["i_uA"]) * 1e-6
    Q = np.concatenate([[0], np.cumsum(0.5 * (ii[1:] + ii[:-1]) * np.diff(tt))]); Qt = Q[-1]
    frac = Q / Qt; m = (frac > 0.02) & (frac < 0.90)
    b = -np.polyfit(tt[m], np.log(1 - frac[m]), 1)[0]
    # what a perfectly constant current gives on the same fit window
    tl = np.linspace(0, s["hold_s"], 2000); fl = tl / s["hold_s"]; ml = (fl > 0.02) & (fl < 0.90)
    b_leak = -np.polyfit(tl[ml], np.log(1 - fl[ml]), 1)[0]
    rows.append(dict(block=s["block"], label=s["label"], f_Hz=s["f_Hz"], step=s["step"], E_V=s["E_V"], hold_s=round(s["hold_s"], 1),
                     Q_mC=Qt * 1e3, b_per_s=b, b_pure_leak_per_s=b_leak, D_h100um_cm2_s=b * H_CM ** 2 / 2))
eq = pd.DataFrame(rows); eq.to_csv(OUT + "paper_eq3_fit.csv", index=False)
print("\nPAPER Eq 3/4 applied to every step (D for placeholder h = 100 um; scales as h^2):")
print(eq.round({"Q_mC": 1, "b_per_s": 4, "b_pure_leak_per_s": 4, "D_h100um_cm2_s": 9}).to_string(index=False))
g = eq[eq.step > 0].groupby("f_Hz").agg(b=("b_per_s", "mean"), b_leak=("b_pure_leak_per_s", "mean"), D=("D_h100um_cm2_s", "mean")).reset_index()
print("\nper frequency (steps after the first):"); print(g.to_string(index=False))
sl = np.polyfit(np.log(g.f_Hz), np.log(g.b), 1)[0]
print(f"b vs f power law exponent: {sl:.2f}  (pure constant current gives exactly 1.00)")

# ---------------- figure ----------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
# tail
w = sc[(sc.t > T_END - 600)]
ax[0].plot(w.t - T_END, w.d_um - w.d_um.iloc[0], color=BLUE, lw=1.2, label="displacement")
ax[0].axvline(0, color="k", ls="--", lw=0.8); ax[0].text(5, ax[0].get_ylim()[0] if False else (w.d_um - w.d_um.iloc[0]).max(), " last step ends\n (cell held at +1 V, no current logged)", va="top", fontsize=8)
off = d[0] + (tail.d_um.iloc[0] - w.d_um.iloc[0])
for (k, (yh, txt)), c in zip(fits.items(), [ORANGE, GREEN, PURPLE]):
    ax[0].plot(tau, yh + (tail.d_um.iloc[0] - w.d_um.iloc[0]), color=c, lw=1.4, ls="--", label=f"{k.split()[0]}: {txt}")
ax[0].set_xlabel("time from end of last step (s)"); ax[0].set_ylabel("displacement change (µm)\n(+ = longer, repo convention)")
ax[0].set_title("Last 600 s of the -1 V hold and the ~250 s tail", fontsize=10); ax[0].legend(fontsize=7, loc="lower left")
# paper eq3 on one step: ln(1-Q/Qt) vs t for the 200 s and 1500 s -1 V steps
for s, c in zip([x for x in steps if x["E_V"] < 0 and x["hold_s"] in (5.0, 10.0, 200.0, 1500.0)][-4:], [YELLOW, GREEN, ORANGE, BLUE]):
    tt, ii = s["tt"], np.abs(s["i_uA"]); Q = np.concatenate([[0], np.cumsum(0.5 * (ii[1:] + ii[:-1]) * np.diff(tt))]); fr = Q / Q[-1]
    m = fr < 0.95
    ax[1].plot(tt[m] / s["hold_s"], np.log(1 - fr[m]), color=c, lw=1.4, label=f"-1 V, {s['hold_s']:.0f} s hold")
x = np.linspace(0, 0.95, 200); ax[1].plot(x, np.log(1 - x), "k:", lw=1.2, label="pure constant current")
ax[1].set_xlabel("t / hold time"); ax[1].set_ylabel("ln(1 - Q/Q_t)   (paper Eq 3)")
ax[1].set_title("Paper Eq 3: our steps are indistinguishable\nfrom a constant current", fontsize=10); ax[1].legend(fontsize=7)
# b vs f
ax[2].loglog(g.f_Hz, g.b, "o-", color=BLUE, label="b from fit (this run)")
ax[2].loglog(g.f_Hz, g.b_leak, "s--", color=ORANGE, label="b for a constant current")
ax[2].set_xlabel("f (Hz)"); ax[2].set_ylabel("b (1/s)  → D = b h²/2")
ax[2].set_title(f"b ∝ f^{sl:.2f}: the 'diffusion coefficient'\nis just the hold time", fontsize=10); ax[2].legend(fontsize=8)
for a in ax: a.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(OUT + "tail_and_eq3.png", dpi=150)
print("\nwrote", OUT + "tail_and_eq3.png", OUT + "paper_eq3_fit.csv")
