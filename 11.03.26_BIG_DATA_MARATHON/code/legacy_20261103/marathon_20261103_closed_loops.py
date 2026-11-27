"""
"Close the loop" version of the 11.03.26 marathon displacement data (2026-11-03).

For every CV scan and every square-wave block the displacement is detrended with ONE straight
line per block so that the trace returns to where it started:
  * CV: line through the displacement at the start and end of the scan (stitch the ends).
  * Square waves: least-squares line through the "anchor" points = displacement at the start of
    every +1 V step (i.e. the ends of consecutive cycles). With >= 3 anchors the residual
    non-closure tells how much of the cycle-to-cycle shift a linear transform does NOT explain.
Outputs: closed_cv.png, closed_steps.png, closed_summary.png, closed_blocks.csv, closed_steps.csv
Sign: repo LENGTH convention, +um = longer.
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

POT = "11.03.26-strain_potentials.csv"; SCOPE = "11.03.26_pure_ppy_strain_scope_log_20261103_120400.csv"; OUT = "marathon_20261103_closed_"
GAIN = -413.0; POT_DELTA_S = -9.75
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7b5cd6", "#777777"]
CV_RATE = {0: 5, 1: 2.5, 2: 5, 3: 10, 4: 20, 5: 20, 6: 50, 7: 50, 8: 50, 9: 50, 10: 200, 11: 200}
CV_LABEL = {0: "5 mV/s (cond.)", 1: "2.5 mV/s", 2: "5 mV/s", 3: "10 mV/s", 4: "20 mV/s s1", 5: "20 mV/s s2", 6: "50 mV/s s1", 7: "50 mV/s s2",
            8: "50 mV/s (b) s1", 9: "50 mV/s (b) s2", 10: "200 mV/s s1", 11: "200 mV/s s2"}
MA_LABEL = {12: "0.1 Hz (5 s)", 13: "0.05 Hz (10 s)", 14: "0.025 Hz (20 s)", 15: "0.01 Hz (50 s)", 16: "0.005 Hz (100 s)", 17: "0.0025 Hz (200 s)", 18: "1/3000 Hz (1500 s)"}
MA_F = {12: 0.1, 13: 0.05, 14: 0.025, 15: 0.01, 16: 0.005, 17: 0.0025, 18: 1 / 3000}

sc = pd.read_csv(SCOPE); sc["t"] = sc.elapsed_s; sc["d"] = sc.ch2_MEAN_V * GAIN
T0 = pd.Timestamp(sc.timestamp.iloc[0])
lines = open(POT, encoding="utf-16").read().splitlines(); stamps = lines[4].split(",")
raw = pd.read_csv(POT, encoding="utf-16", skiprows=6, header=None, low_memory=False)
blocks = {}
for k in range(19):
    x = pd.to_numeric(raw.iloc[:, 2 * k], errors="coerce").values; y = pd.to_numeric(raw.iloc[:, 2 * k + 1], errors="coerce").values
    m = np.isfinite(x) & np.isfinite(y); x, y = x[m], y[m]
    t0 = (pd.Timestamp(stamps[2 * k + 1]) - T0).total_seconds() + POT_DELTA_S
    if k < 12:
        if k in (5, 7, 9, 11): t0 += 4.0 / (CV_RATE[k] / 1000)   # second scan of a 2-scan measurement shares the stamp
        j = np.where(np.abs(np.diff(x)) > 0.05)[0]
        if len(j): x, y = x[:j[0] + 1], y[:j[0] + 1]
        t = t0 + np.concatenate([[0], np.cumsum(np.abs(np.diff(x)))]) / (CV_RATE[k] / 1000)
        blocks[k] = dict(E=x, i=y, t=t, t0=t0, t1=t[-1])
    else:
        sgn = np.sign(y); edges = np.r_[0, np.where(np.diff(sgn) != 0)[0] + 1, len(x)]
        st = [dict(t_start=t0 + x[a], t_end=t0 + x[b - 1], E=float(np.sign(y[a:b].mean())), Q_mC=np.trapezoid(np.abs(y[a:b]), x[a:b]) * 1e-3)
              for a, b in zip(edges[:-1], edges[1:]) if b - a > 10]
        blocks[k] = dict(t=t0 + x, i=y, steps=st, t0=t0, t1=t0 + x[-1])

def win(t1, t2):
    w = sc[(sc.t >= t1) & (sc.t <= t2)]; return w.t.values, w.d.values
def dval(t):  # interpolated displacement at time t (lightly smoothed)
    return np.interp(t, sc.t.values, savgol_filter(sc.d.values, 7, 2))

rows, step_rows = [], []
# ---------------- CV: stitch ends ----------------
fig, ax = plt.subplots(2, 4, figsize=(16, 7.5)); ax = ax.ravel()
for n, k in enumerate(range(12)):
    b = blocks[k]; t, d = win(b["t0"], b["t1"])
    slope = (dval(b["t1"]) - dval(b["t0"])) / (b["t1"] - b["t0"]); d0 = dval(b["t0"])
    dc = d - d0 - slope * (t - b["t0"])
    E = np.interp(t, b["t"], b["E"])
    swing = dc.max() - dc.min()
    rows.append(dict(block=k, label=CV_LABEL[k], kind="CV", rate_or_f=CV_RATE[k], duration_s=b["t1"] - b["t0"], removed_slope_um_per_s=slope,
                     removed_total_um=slope * (b["t1"] - b["t0"]), swing_closed_um=swing, residual_nonclosure_um=0.0, n_anchors=2))
    a = ax[min(n, 7)] if n < 7 else ax[7]
    if n < 7:
        a.plot(E, dc, color=C[0], lw=1.2); a.set_title(f"{CV_LABEL[k]}: swing {swing:.1f} µm, removed {slope:+.3f} µm/s", fontsize=8.5)
        a.set_xlim(1.05, -1.05); a.set_xlabel("E (V)"); a.set_ylabel("Δ length (µm), closed"); a.grid(alpha=.25)
    else:
        a.plot(E, dc, color=C[(n - 7) % 8], lw=1.0, label=CV_LABEL[k])
ax[7].set_xlim(1.05, -1.05); ax[7].set_title("50 mV/s (b) s1/s2, 200 mV/s s1/s2, 50 mV/s s2", fontsize=8.5); ax[7].legend(fontsize=7); ax[7].grid(alpha=.25); ax[7].set_xlabel("E (V)")
fig.suptitle("CV displacement loops, ends stitched (one line per scan removed). +1 V at left.", fontsize=11); fig.tight_layout(); fig.savefig(OUT + "cv.png", dpi=140)

# ---------------- square waves: line through cycle ends ----------------
fig, ax = plt.subplots(7, 2, figsize=(15, 20), gridspec_kw=dict(width_ratios=[3, 1.2]))
sw_summary = []
for r, k in enumerate(range(12, 19)):
    b = blocks[k]; st = b["steps"]
    anchors_t = np.array([s["t_start"] for s in st if s["E"] > 0] + [b["t1"]])
    anchors_d = dval(anchors_t)
    if len(anchors_t) >= 2:
        p = np.polyfit(anchors_t, anchors_d, 1)
    resid = anchors_d - np.polyval(p, anchors_t)
    t, d = win(b["t0"] - 2, b["t1"] + 2); dc = d - np.polyval(p, t)
    # per-step metrics on the closed trace
    for s in st:
        m = (t >= s["t_start"]) & (t <= s["t_end"])
        if m.sum() < 3: continue
        step_rows.append(dict(block=k, label=MA_LABEL[k], f_Hz=MA_F[k], E_V=s["E"], hold_s=s["t_end"] - s["t_start"], Q_mC=s["Q_mC"],
                              d_start_um=dc[m][0], d_end_um=dc[m][-1], d_change_um=dc[m][-1] - dc[m][0],
                              d_extreme_um=dc[m].max() if s["E"] < 0 else dc[m].min()))
    cyc = [x for x in step_rows if x["block"] == k]
    swings = [abs(cyc[j + 1]["d_extreme_um"] - cyc[j]["d_extreme_um"]) for j in range(len(cyc) - 1)]
    # strain per cycle like paper Fig 4b/c: max-min within each cycle (pair of steps)
    pairs = [(cyc[j], cyc[j + 1]) for j in range(0, len(cyc) - 1, 2)]
    sw = [abs(p1["d_extreme_um"] - p0["d_extreme_um"]) for p0, p1 in pairs]
    Qc = [p1["Q_mC"] for p0, p1 in pairs]   # charge of the -1 V (expansion) step
    sw_summary.append(dict(block=k, label=MA_LABEL[k], f_Hz=MA_F[k], n_cycles=len(pairs), swing_mean_um=np.mean(sw), swing_sd_um=np.std(sw),
                           swing_last_um=sw[-1], Q_neg_step_mean_mC=np.mean(Qc), swing_per_mC=np.mean(sw) / np.mean(Qc)))
    rows.append(dict(block=k, label=MA_LABEL[k], kind="square", rate_or_f=MA_F[k], duration_s=b["t1"] - b["t0"], removed_slope_um_per_s=p[0],
                     removed_total_um=p[0] * (b["t1"] - b["t0"]), swing_closed_um=np.mean(sw), residual_nonclosure_um=np.abs(resid).max(), n_anchors=len(anchors_t)))
    a = ax[r, 0]; tt = t - b["t0"]
    a.plot(tt, dc, color=C[0], lw=1.2)
    a.plot(anchors_t - b["t0"], anchors_d - np.polyval(p, anchors_t), "o", color=C[1], ms=5, label="cycle ends (anchors)")
    for s in st: a.axvspan(s["t_start"] - b["t0"], s["t_end"] - b["t0"], color=(C[3] if s["E"] > 0 else C[2]), alpha=0.08)
    a.set_title(f"{MA_LABEL[k]}: removed {p[0]:+.3f} µm/s, residual non-closure {np.abs(resid).max():.1f} µm, swing {np.mean(sw):.1f} µm  (yellow = +1 V, green = -1 V)", fontsize=9)
    a.set_ylabel("Δ length (µm), closed"); a.grid(alpha=.25); a.legend(fontsize=7, loc="upper right")
    if r == 6: a.set_xlabel("time in block (s)")
    # right: overlay cycles vs time within cycle
    a2 = ax[r, 1]
    for j, (p0, p1) in enumerate(pairs):
        s0 = [s for s in st if s["E"] > 0][j]
        T = p1["hold_s"] + p0["hold_s"]; m = (t >= s0["t_start"]) & (t <= s0["t_start"] + T)
        a2.plot(t[m] - s0["t_start"], dc[m] - dc[m][0], color=C[j % 8], lw=1.1, label=f"cycle {j+1}")
    a2.set_title("cycles overlaid, zeroed at +1 V step", fontsize=9); a2.grid(alpha=.25); a2.legend(fontsize=7)
    if r == 6: a2.set_xlabel("time in cycle (s)")
fig.suptitle("Square waves with one straight line per block removed (through the cycle ends)", fontsize=12, y=0.995); fig.tight_layout(rect=(0, 0, 1, 0.985)); fig.savefig(OUT + "steps.png", dpi=120)

# ---------------- summary ----------------
bl = pd.DataFrame(rows); bl.to_csv(OUT + "blocks.csv", index=False)
sr = pd.DataFrame(step_rows); sr.to_csv(OUT + "steps.csv", index=False)
sw = pd.DataFrame(sw_summary); sw.to_csv(OUT + "swing_vs_f.csv", index=False)
pd.set_option("display.width", 250)
print("REMOVED LINE PER BLOCK:"); print(bl.round(3).to_string(index=False))
print("\nSQUARE-WAVE SWING PER CYCLE (closed traces):"); print(sw.round(3).to_string(index=False))
cvb = bl[bl.kind == "CV"]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
ax[0].bar(range(len(bl)), bl.removed_slope_um_per_s, color=[C[0] if k == "CV" else C[1] for k in bl.kind])
ax[0].set_xticks(range(len(bl))); ax[0].set_xticklabels(bl.label, rotation=70, fontsize=7); ax[0].axhline(0, color="k", lw=.8)
ax[0].set_ylabel("slope removed (µm/s)"); ax[0].set_title("the linear part: what was subtracted per block", fontsize=10)
ax[1].errorbar(sw.f_Hz, sw.swing_mean_um, yerr=sw.swing_sd_um, fmt="s", color=C[0], capsize=3, label="square waves (mean ± sd over cycles)")
ax[1].plot(cvb.rate_or_f / 1000 / 4, cvb.swing_closed_um, "o", color=C[1], label="CV scans (f = v / 4 V)")
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("f (Hz)"); ax[1].set_ylabel("swing (µm)"); ax[1].set_title("paper Fig 4b analogue: swing vs frequency", fontsize=10); ax[1].legend(fontsize=8)
ax[2].plot(sw.Q_neg_step_mean_mC, sw.swing_mean_um, "s", color=C[0], label="square waves (Q of -1 V step)")
ax[2].set_xlabel("charge per half-cycle (mC)"); ax[2].set_ylabel("swing (µm)"); ax[2].set_title("paper Fig 4c analogue: swing vs charge", fontsize=10)
pf = np.polyfit(sw.Q_neg_step_mean_mC, sw.swing_mean_um, 1); xx = np.linspace(0, sw.Q_neg_step_mean_mC.max(), 10)
ax[2].plot(xx, np.polyval(pf, xx), "--", color=C[1], label=f"linear: {pf[0]:.3f} µm/mC"); ax[2].legend(fontsize=8)
for a in ax: a.grid(alpha=.25)
fig.tight_layout(); fig.savefig(OUT + "summary.png", dpi=140)
print("\nwrote", OUT + "{cv,steps,summary}.png and csvs")
