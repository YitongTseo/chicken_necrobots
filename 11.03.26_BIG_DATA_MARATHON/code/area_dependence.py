"""Strain (LENGTH run) and stress (FORCE run) swing of every ALONG / AGAINST piece against its cross-sectional area W x T
(and against thickness alone), at the 100 s and 1500 s holds and the 2.5 mV/s CV. Round 1 hollow, round 2 filled.
Outputs results/all_pieces/strain_stress_vs_area.png + .csv.   Usage: /opt/miniconda3/bin/python code/area_dependence.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.color": "#e1e0d9", "axes.spines.top": False, "axes.spines.right": False})
PIECES = ["along", "against", "along_2", "against_2", "along_3", "along_4", "against_3"]
HOLDS = {"0.005 Hz (100 s)": "100 s hold", "0.0003333 Hz (1500 s)": "1500 s hold"}
BLUE, ORANGE = "#2a78d6", "#eb6834"
rows = []
for s in PIECES:
    S = SAMPLES[s]; A = S["W_mm"] * S["T_mm"]
    r = dict(sample=s, short=S["short"], orient=S["base"], round=S["round"], L0_mm=S["L0_mm"], W_mm=S["W_mm"], T_mm=S["T_mm"], area_mm2=A, vol_mm3=A * S["L0_mm"])
    for mode, key in (("LENGTH", "strain_pct"), ("FORCE", "stress_kPa")):
        f = RESULTS / s / f"{mode}_square_wave_swing.csv"
        if f.exists() and f.stat().st_size > 10:
            d = pd.read_csv(f).set_index("label")
            for lab, nm in HOLDS.items():
                if lab in d.index: r[f"{key}_{nm}"] = d.loc[lab, "swing_cycle_norm"]
            q = pd.read_csv(RESULTS / s / f"{mode}_square_wave_steps.csv") if (RESULTS / s / f"{mode}_square_wave_steps.csv").exists() else None
        c = RESULTS / s / f"{mode}_cv_scan_rate.csv"
        if c.exists():
            cv = pd.read_csv(c); m = cv[np.isclose(cv.rate_mV_s, 2.5)]
            if len(m): r[f"{key}_CV 2.5 mV/s"] = m.swing_norm.iloc[-1]; r[f"Qcath_{mode}_C_cm3_CV2.5"] = m.Q_cath_C_per_cm3.iloc[-1]
    rows.append(r)
T = pd.DataFrame(rows); T.to_csv(RESULTS / "all_pieces" / "strain_stress_vs_area.csv", index=False)
pd.set_option("display.width", 250, "display.float_format", "{:.3g}".format); print(T.to_string(index=False))

fig, ax = plt.subplots(2, 2, figsize=(14, 10))
conds = [("100 s hold", "o", 7), ("1500 s hold", "s", 7), ("CV 2.5 mV/s", "^", 6)]
for row, (xcol, xl) in enumerate((("area_mm2", "cross-sectional area W x T (mm2)"), ("T_mm", "thickness T (mm)"))):
    for col, (key, yl) in enumerate((("strain_pct", "strain swing, LENGTH run (%)"), ("stress_kPa", "stress swing, FORCE run (kPa)"))):
        a = ax[row, col]
        for cond, mk, ms in conds:
            yc = f"{key}_{cond}"
            if yc not in T: continue
            for _, r in T.iterrows():
                if pd.isna(r[yc]): continue
                c = BLUE if r.orient == "along" else ORANGE
                a.plot(r[xcol], r[yc], marker=mk, ms=ms, color=c, mfc=c if r["round"] >= 2 else "white", mec=c, ls="none")
                if cond == "1500 s hold": a.annotate(r.short.replace("ALONG ", "A").replace("AGAINST ", "AG"), (r[xcol], r[yc]), xytext=(4, 3), textcoords="offset points", fontsize=7, color=c)
        a.set_xlabel(xl); a.set_ylabel(yl); a.set_yscale("log"); a.set_xlim(0, None)
        a.set_title(("strain" if col == 0 else "stress") + " vs " + ("area" if row == 0 else "thickness"), fontsize=10)
# legend
from matplotlib.lines import Line2D
h = [Line2D([], [], color=BLUE, marker="s", ls="none", label="ALONG (round 2 filled, round 1 hollow)"), Line2D([], [], color=ORANGE, marker="s", ls="none", label="AGAINST")]
h += [Line2D([], [], color="0.4", marker=mk, ls="none", label=cond) for cond, mk, _ in conds]
ax[0, 0].legend(handles=h, fontsize=8, loc="lower left")
fig.suptitle("Strain and stress swing of each ALONG / AGAINST piece vs cross-section (W x T) and thickness. Labels at the 1500 s points (A = ALONG, AG = AGAINST).\n"
             "Hollow = round-1 recipe (ALONG #1, AGAINST #1). AGAINST #2 strain carries a 45 % length uncertainty.", fontsize=9)
fig.tight_layout(); fig.savefig(RESULTS / "all_pieces" / "strain_stress_vs_area.png", dpi=150); plt.close(fig); print("wrote", RESULTS / "all_pieces" / "strain_stress_vs_area.png")

# ---------------------------------------------------------------- thickness only (Yitong 2026-11-17: thickness matters more than W x T)
# charge per volume and swing per unit charge at the 100 s / 1500 s holds, from the per-step tables
for s in PIECES:
    for mode in ("LENGTH", "FORCE"):
        f = RESULTS / s / f"{mode}_square_wave_steps.csv"
        if not f.exists() or f.stat().st_size < 10: continue
        st = pd.read_csv(f)
        for lab, nm in HOLDS.items():
            m = st[st.label == lab]
            m = m[m.E_V < 0]                                     # the -1 V (cathodic) step only, as in the comparison tables
            if len(m): T.loc[T["sample"] == s, f"Q_{mode}_C_cm3_{nm}"] = m.Q_step_C_per_cm3.abs().mean()
for k in ("Q_LENGTH_C_cm3_1500 s hold", "Q_FORCE_C_cm3_1500 s hold"): T[k] = T.get(k, np.nan)
T["strain_per_Q_1500"] = T["strain_pct_1500 s hold"] / T["Q_LENGTH_C_cm3_1500 s hold"]
T["stress_per_Q_1500"] = T["stress_kPa_1500 s hold"] / T["Q_FORCE_C_cm3_1500 s hold"]
T.to_csv(RESULTS / "all_pieces" / "strain_stress_vs_area.csv", index=False)
fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))
panels = [(ax[0, 0], "strain_pct", "strain swing, LENGTH run (%)", conds), (ax[0, 1], "stress_kPa", "stress swing, FORCE run (kPa)", conds),
          (ax[1, 0], "Q_FORCE_C_cm3", "cathodic charge per volume, FORCE run (C/cm3 per -1 V step)", conds[:2]),
          (ax[1, 1], "stress_per_Q", "stress per unit charge at 1500 s (kPa per C/cm3)", [("1500", "s", 7)])]
for a, key, yl, cc in panels:
    for cond, mk, ms in cc:
        yc = f"{key}_{cond}"
        if yc not in T: continue
        for _, r in T.iterrows():
            if pd.isna(r[yc]): continue
            c = BLUE if r.orient == "along" else ORANGE
            a.plot(r.T_mm, r[yc], marker=mk, ms=ms, color=c, mfc=c if r["round"] >= 2 else "white", mec=c, ls="none")
            if cond in ("1500 s hold", "1500"): a.annotate(r.short.replace("ALONG ", "A").replace("AGAINST ", "AG"), (r.T_mm, r[yc]), xytext=(4, 3), textcoords="offset points", fontsize=7, color=c)
    a.set_xlabel("thickness T (mm)"); a.set_ylabel(yl); a.set_yscale("log"); a.set_xlim(0.07, 0.17)
ax[0, 0].legend(handles=h, fontsize=8, loc="lower right")
fig.suptitle("Thickness only: strain and stress swing, charge per volume and stress per coulomb of each ALONG (blue) / AGAINST (orange) piece.\n"
             "Circles 100 s hold, squares 1500 s hold, triangles 2.5 mV/s CV; hollow = round-1 recipe. Labels at the 1500 s points.", fontsize=9)
fig.tight_layout(); fig.savefig(RESULTS / "all_pieces" / "strain_stress_vs_thickness.png", dpi=150); plt.close(fig); print("wrote", RESULTS / "all_pieces" / "strain_stress_vs_thickness.png")
print(T[["short", "T_mm", "strain_pct_1500 s hold", "stress_kPa_1500 s hold", "Q_FORCE_C_cm3_1500 s hold", "Q_LENGTH_C_cm3_1500 s hold", "strain_per_Q_1500", "stress_per_Q_1500"]].to_string(index=False))

# ---------------------------------------------------------------- every piece, one colour each (Yitong 2026-11-17: "graph it all with the ppy runs and the decell run")
ALL = ["pure_ppy", "pure_ppy_2", "pure_ppy_3", "pure_ppy_4", "decell_2", "decell_3", "decell_4", "along", "along_2", "along_3", "along_4", "against", "against_2", "against_3"]
PAL = {"pure_ppy": "#1a1a19", "pure_ppy_2": "#7a7a78", "decell": "#1baf7a", **{k: SAMPLES[k]["color"] for k in ("pure_ppy_3", "pure_ppy_4", "decell_2", "decell_3", "decell_4")}, "along": "#9ecae1", "along_2": "#2a78d6", "along_3": "#6baed6", "along_4": "#08306b",
       "against": "#fdae6b", "against_2": "#eb6834", "against_3": "#a63603"}
rows = []
SKIP = {("pure_ppy_2", "FORCE")}      # the abandoned 11.10 FORCE try: clean current, but the film lost its 1.3 MPa pretension during the two CVs (slip); no stress numbers
for s in ALL:
    S = SAMPLES[s]; r = dict(sample=s, short=S["short"], T_mm=S["T_mm"], area_mm2=S["W_mm"] * S["T_mm"], round=S["round"])
    for mode, key in (("LENGTH", "strain_pct"), ("FORCE", "stress_kPa")):
        if (s, mode) in SKIP: continue
        f = RESULTS / s / f"{mode}_square_wave_swing.csv"
        if f.exists() and f.stat().st_size > 10:
            d = pd.read_csv(f).set_index("label")
            for lab, nm in HOLDS.items():
                if lab in d.index: r[f"{key}_{nm}"] = d.loc[lab, "swing_cycle_norm"]
        c = RESULTS / s / f"{mode}_cv_scan_rate.csv"
        if c.exists():
            cv = pd.read_csv(c); m = cv[np.isclose(cv.rate_mV_s, 2.5)]
            if len(m): r[f"{key}_CV 2.5 mV/s"] = m.swing_norm.iloc[-1]
        f2 = RESULTS / s / f"{mode}_square_wave_steps.csv"
        if f2.exists() and f2.stat().st_size > 10:
            st = pd.read_csv(f2); st = st[st.E_V < 0]
            for lab, nm in HOLDS.items():
                m = st[st.label == lab]
                if len(m): r[f"Q_{mode}_C_cm3_{nm}"] = m.Q_step_C_per_cm3.abs().mean()
    rows.append(r)
TA = pd.DataFrame(rows); TA.to_csv(RESULTS / "all_pieces" / "strain_stress_vs_thickness_all.csv", index=False)
C1500 = [("1500 s hold", "s", 8)]                       # Yitong 2026-11-17: only the 1500 s hold on this one
fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))
panels = [(ax[0, 0], "strain_pct", "strain swing at the 1500 s hold, LENGTH run (%)"), (ax[0, 1], "stress_kPa", "stress swing at the 1500 s hold, FORCE run (kPa)"),
          (ax[1, 0], "Q_LENGTH_C_cm3", "cathodic charge per volume, 1500 s step, LENGTH run (C/cm3)"), (ax[1, 1], "Q_FORCE_C_cm3", "cathodic charge per volume, 1500 s step, FORCE run (C/cm3)")]
for a, key, yl in panels:
    yc = f"{key}_1500 s hold"
    for _, r in TA.iterrows():
        if yc not in TA or pd.isna(r[yc]): continue
        c = PAL[r["sample"]]
        a.plot(r.T_mm, r[yc], marker="s", ms=8, color=c, mfc=c if r["round"] >= 2 else "white", mec=c, mew=1.5, ls="none")
        a.annotate(r.short, (r.T_mm, r[yc]), xytext=(5, 4), textcoords="offset points", fontsize=8, color=c)
    a.set_xlabel("thickness T (mm)"); a.set_ylabel(yl); a.set_yscale("log"); a.set_xscale("log"); a.set_xlim(0.015, 0.2)
from matplotlib.lines import Line2D
h = [Line2D([], [], color=PAL[s], marker="s", ms=7, mfc=PAL[s] if SAMPLES[s]["round"] >= 2 else "white", mew=1.5, ls="none", label=SAMPLES[s]["short"] + (" (round 1)" if SAMPLES[s]["round"] == 1 else "")) for s in ALL]
ax[0, 0].legend(handles=h, fontsize=8, loc="lower right", ncol=2, title="filled = 11.10 onwards, hollow = round 1", title_fontsize=8)
fig.suptitle("All pieces except decell #1 at the 1500 s hold, one colour each, against thickness (log-log): strain and stress swing, charge per volume in both runs.\n"
             "PPy #2 has no FORCE points: its only FORCE run (11.10, abandoned after two CVs) lost its pretension during the scans.", fontsize=10)
fig.tight_layout(); fig.savefig(RESULTS / "all_pieces" / "strain_stress_vs_thickness_all.png", dpi=150); plt.close(fig); print("wrote", RESULTS / "all_pieces" / "strain_stress_vs_thickness_all.png")
print(TA.to_string(index=False))
