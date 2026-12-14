"""Box plots of the CV loop height (delta = max - min within one scan) by scan rate, per group, for strain, stress, j and Q.
Same pieces and loops as cv_four_panel.py / cv_delta_table.py (5-200 mV/s; ALONG 2-4, AGAINST 2-3, PPy 2 & 4, decell 2-4).
  strain, stress : creep-corrected loop (straight line through scan start and end removed)
  j              : current density of the LENGTH run (AGAINST 2: FORCE run), potentiostat start-up samples dropped, A cm-3
  Q              : running charge density with the scan's net charge removed as a straight line in time, C cm-3
ONE value per piece per rate, so each box is drawn from n = 2-3 pieces (PPy stress n = 1): with so few values the box is the
spread of the pieces, and the dots (each piece) are the data.  Three slots per rate: ALONG (with decell below it), AGAINST, PPy; log y.
Outputs: cv_delta_boxes.* (strain, stress, current mA, charge mC: NOT normalised; Yitong 2026-12-03),
         cv_delta_boxes_per_volume.* (j, Q per cm3), cv_delta_all.csv
Run: /opt/miniconda3/bin/python paper_figures/supplement_cv/cv_delta_boxes.py"""
from pathlib import Path
import pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; SRC = OUT.parents[1] / "11.03.26_BIG_DATA_MARATHON/results"
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[1])); from piece_set import GROUPS, uses   # shared piece set (2026-12-09): AGAINST 2-4, PPy strain 2/4/5, stress 4/5/6
GCOL = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "PPy": "#3b3b3b", "Decell": "#16a07a"}
RATES = [5, 10, 20, 50, 100, 200]; J_FROM_FORCE = {"against_2"}
UNIT_ALL = {"strain": "Strain $\\Delta$ (%)", "stress": "Stress $\\Delta$ (kPa)", "j": "j $\\Delta$ (A cm$^{-3}$)", "Q": "Q $\\Delta$ (C cm$^{-3}$)",
            "I": "Current $\\Delta$ (mA)", "charge": "Charge $\\Delta$ (mC)"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "ytick.right": True, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
def startup(i):
    k = 0
    while k < 4 and np.isclose(i[k], 62.5, atol=0.5) or np.isclose(i[k], 625, atol=0.5): k += 1
    return k + (1 if k and np.isclose(i[k - 1], 625, atol=0.5) else 0)
def scans(s, mode):
    if not uses(s, mode): return None
    p = SRC / s / f"{mode}_res.pkl"; r = pickle.load(open(p, "rb")); cv = r["cv"]; cv = cv[~cv.label.str.contains("cond")]; last = cv.groupby("rate_mV_s").block.max()
    return (r, {rt: r["cv_curves"][int(last[rt])] for rt in RATES}) if set(RATES) <= set(last.index) else None
rows = []
for g, ss in GROUPS.items():
    for s in ss:
        L, F = scans(s, "LENGTH"), scans(s, "FORCE"); E = F if s in J_FROM_FORCE else L
        for rt in RATES:
            for q, run in (("strain", L), ("stress", F)):
                if run: rows.append(dict(group=g, piece=s, quantity=q, rate_mV_s=rt, delta=np.ptp(run[1][rt]["y"]) * float(run[0]["meta"]["norm"])))
            if E is None: continue
            c = E[1][rt]; k0 = startup(c["i"]); vol = float(E[0]["meta"]["vol_cm3"]); i = c["i"][k0:] * 1e-6 / vol; Ee = c["E"][k0:]
            tt = np.r_[0, np.cumsum(np.abs(np.diff(Ee)))] / (rt / 1000); Qr = np.r_[0, np.cumsum(0.5 * (i[1:] + i[:-1]) * np.diff(tt))]
            rows.append(dict(group=g, piece=s, quantity="j", rate_mV_s=rt, delta=np.ptp(i)))
            rows.append(dict(group=g, piece=s, quantity="Q", rate_mV_s=rt, delta=np.ptp(Qr - Qr[-1] * tt / tt[-1])))
            rows.append(dict(group=g, piece=s, quantity="I", rate_mV_s=rt, delta=np.ptp(i) * vol * 1e3))                          # mA, not normalised
            rows.append(dict(group=g, piece=s, quantity="charge", rate_mV_s=rt, delta=np.ptp(Qr - Qr[-1] * tt / tt[-1]) * vol * 1e3))   # mC, not normalised
P = pd.DataFrame(rows); P.round(5).to_csv(OUT / "cv_delta_all.csv", index=False)
chk = pd.read_csv(OUT / "cv_delta_table.csv"); m = P.merge(chk, on=["piece", "quantity", "rate_mV_s"]); assert np.allclose(m.delta_x, m.delta_y, rtol=1e-4, atol=1e-5), "strain/stress differ from the table"
OFF = {"ALONG": -0.27, "Decell": -0.27, "AGAINST": 0.0, "PPy": 0.27}   # three slots: AGAINST and PPy overlap in current/charge, decell sits far below ALONG
for name, keys in (("cv_delta_boxes", ("strain", "stress", "I", "charge")), ("cv_delta_boxes_per_volume", ("strain", "stress", "j", "Q"))):
  UNIT = {k: UNIT_ALL[k] for k in keys}
  fig = plt.figure(figsize=(6.6, 4.1)); W, H = fig.get_size_inches()
  for i_, q in enumerate(UNIT):
      r_, c_ = divmod(i_, 2); a = fig.add_axes([(0.5 + 3.25 * c_) / W, (0.33 + 1.9 * (1 - r_)) / H, 2.75 / W, 1.45 / H])
      for j, rt in enumerate(RATES):
          for g in GROUPS:
              v = P[(P.quantity == q) & (P.rate_mV_s == rt) & (P.group == g)].delta.values
              if not len(v): continue
              x = j + OFF[g]; lo, q1, md, q3, hi = np.percentile(v, [0, 25, 50, 75, 100])
              a.add_patch(plt.Rectangle((x - 0.1, q1), 0.2, max(q3 - q1, 1e-12), facecolor=GCOL[g], alpha=0.25, edgecolor=GCOL[g], lw=0.5, zorder=2))
              a.plot([x - 0.1, x + 0.1], [md, md], color=GCOL[g], lw=1.0, zorder=3); a.plot([x, x], [lo, q1], color=GCOL[g], lw=0.5); a.plot([x, x], [q3, hi], color=GCOL[g], lw=0.5)
              a.plot([x] * len(v), v, "o", ms=1.9, mfc="white", mec=GCOL[g], mew=0.5, zorder=4)
      a.set_yscale("log"); a.set_xticks(range(len(RATES))); a.set_xticklabels([f"{r:g}" for r in RATES]); a.set_xlim(-0.6, len(RATES) - 0.4); a.minorticks_off(); a.tick_params(axis="x", top=False)
      a.set_ylabel(UNIT[q]); a.set_xlabel("Scan rate (mV s$^{-1}$)")
  h_ = [plt.Rectangle((0, 0), 1, 1, facecolor=GCOL[g], alpha=0.25, edgecolor=GCOL[g], lw=0.5) for g in GROUPS]
  fig.legend(h_, list(GROUPS), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.2)
  for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"{name}.{e}")
print(P[P.quantity.isin(["I", "charge"])].groupby(["quantity", "group", "rate_mV_s"]).delta.agg(["mean", "std", "size"]).unstack("rate_mV_s").round(3).to_string())
