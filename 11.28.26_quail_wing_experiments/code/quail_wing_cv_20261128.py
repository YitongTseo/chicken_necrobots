"""11.28.26 quail wing, run 2: CV scan-rate sweep with the tricep as working and the bicep as counter electrode (Yitong 2026-12-04, from memory; the 10.08 files name the tricep as the measured electrode),
-1 to +1 V, 14:01-15:13 (stamps of the PalmSens PC).  Export: electrical_signals/11.28.26_quail_wing_CVs.csv (cumulative: it also holds the 12:27 1500 s square
wave of run 1 and the 15:12-15:58 square-wave steps of run 2, not used here).  Read with the marathon loader (UTF-16 PSTrace layout).
Plotted: 5-200 mV/s (2.5 mV/s dropped), smoothed over SMOOTH_V of potential (summary CSV keeps raw extremes + rms change).  Blocks: 5 mV/s conditioning scan (14:01), 2.5 (14:14), 5 (14:41), 10 (14:54) mV/s single scans; 20, 50, 100, 200 mV/s two scans each.  Scan rates from stamp gaps.
Figure: last scan of each rate, current vs potential, colour = scan rate (light = slow); counter-electrode potential vs working-electrode potential alongside.
Outputs results/quail_wing_cv_20261128.{png,pdf}, results/quail_wing_cv_20261128_summary.csv.  Run: /opt/miniconda3/bin/python code/quail_wing_cv_20261128.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
from scipy.signal import savgol_filter
SMOOTH_V = 0.10          # smoothing window in potential (V): running median then Savitzky-Golay (order 2), along the scan; removes the current-range staircase (Yitong 2026-12-04)
def sm(y, E):
    n = int(round(SMOOTH_V / np.median(np.abs(np.diff(E))))); n += 1 - n % 2
    if n < 5: return y
    from scipy.ndimage import median_filter
    return savgol_filter(median_filter(y, size=n, mode="nearest"), n, 2)      # running median first: the range-switch artefact is a staircase of flat steps
matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H.parent / "11.03.26_BIG_DATA_MARATHON/code"))
from marathon_pipeline import load_pot, infer_rates
B = load_pot(H / "electrical_signals/11.28.26_quail_wing_CVs.csv"); infer_rates(B, {})
cv = sorted([b for b in B if b["kind"] == "CV"], key=lambda b: (b["stamp"], b["scan"])); cond = cv[0]
last = {}
for b in cv[1:]:
    if b["rate"] != 2.5: last[b["rate"]] = b         # 2.5 mV/s dropped (Yitong 2026-12-04)                                     # last scan at each rate (excluding the conditioning scan)
plt.rcdefaults(); plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "pdf.fonttype": 42, "savefig.dpi": 600})
rates = sorted(last); cm = plt.cm.Blues(np.linspace(0.35, 1.0, len(rates))); rows = []
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
for c, r in zip(cm, rates):
    b = last[r]; E = b["x"][2:]; i_raw = b["i_uA"][2:] / 1000; i = sm(i_raw, E)   # first 2 points = PalmSens range-start artefact (0 mA at +1 V)
    ax[0].plot(E, i, color=c, lw=0.9, label=f"{r:g}")
    if b["ce"] is not None: ax[1].plot(E, sm(b["ce"]["y"][2:], E), color=c, lw=0.9)
    j = int(np.argmin(E)); q_c = abs(np.trapezoid(np.clip(i[:j + 1], None, 0), E[:j + 1])) / (r / 1000)   # mC, cathodic on the +1 -> -1 V sweep
    rows.append(dict(rate_mV_s=r, stamp=str(b["stamp"]), scan=b["scan"] + 1, i_max_mA=i.max(), i_max_raw_mA=i_raw.max(), i_min_raw_mA=i_raw.min(), rms_smoothing_mA=float(np.sqrt(np.mean((i - i_raw) ** 2))), i_min_mA=i.min(), i_at_0V_up_mA=float(np.interp(0, E[j:], i[j:])), Q_cathodic_mC=q_c,
                     CE_min_V=b["ce"]["y"][2:].min() if b["ce"] is not None else np.nan, CE_max_V=b["ce"]["y"][2:].max() if b["ce"] is not None else np.nan))
ax[0].set_xlabel("Tricep (working) potential (V)"); ax[0].set_ylabel("Current (mA)"); ax[0].legend(title="mV s$^{-1}$", title_fontsize=6, frameon=False, loc="upper left", handlelength=1.2)
ax[1].set_xlabel("Tricep (working) potential (V)"); ax[1].set_ylabel("Bicep (counter) potential (V)")
for a in ax: a.set_xlim(-1.05, 1.05)
fig.tight_layout(w_pad=2); (H / "results").mkdir(exist_ok=True)
for e in ("png", "pdf"): fig.savefig(H / f"results/quail_wing_cv_20261128.{e}")
S = pd.DataFrame(rows); S.to_csv(H / "results/quail_wing_cv_20261128_summary.csv", index=False); pd.set_option("display.width", 200); print(S.round(3).to_string(index=False))
print("conditioning scan", cond["stamp"], f"{cond['rate']:g} mV/s, i {cond['i_uA'].min()/1000:.2f}..{cond['i_uA'].max()/1000:.2f} mA")
