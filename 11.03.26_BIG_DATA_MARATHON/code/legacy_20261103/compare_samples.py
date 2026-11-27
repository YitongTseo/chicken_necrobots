"""
Four-sample comparison (pure PPy, ALONG, AGAINST, raw decell) from the per-run outputs of run_all_samples.py.
Reads results/<sample>/{FORCE,LENGTH}_*.csv / res.pkl and writes results/comparison/*.
Primary swing metric: max-min per cycle after a chord through the same-phase anchors of each cycle
(square waves) / ends-stitched per scan (CVs). The raw decell ECM (no PPy) is the floor: it sees the same
protocol, current and creep but cannot actuate, so whatever "swing" it shows is noise + baseline misfit.
"""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, ORDER, RESULTS, volume_cm3

OUT = RESULTS / "comparison"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7"})
MODES = {"LENGTH": ("strain", "%", "um"), "FORCE": ("stress", "kPa", "mN")}

R = {}
for s in ORDER:
    for m in MODES:
        p = RESULTS / s / f"{m}_"
        d = dict(cv=pd.read_csv(f"{p}cv_scan_rate.csv"), sw=pd.read_csv(f"{p}square_wave_swing.csv"), st=pd.read_csv(f"{p}square_wave_steps.csv"),
                 creep=pd.read_csv(f"{p}creep_per_block.csv"), meta=pd.read_csv(f"{p}meta.csv", header=None, index_col=0)[1],
                 pkl=pickle.load(open(f"{p}res.pkl", "rb")))
        cv = d["cv"]; nc = cv[~cv.label.str.contains("cond")]
        d["cv_last"] = nc.loc[nc.groupby("rate_mV_s").block.idxmax()].sort_values("rate_mV_s")
        d["norm"] = float(d["meta"]["norm"])
        R[(s, m)] = d
eis = pd.read_csv(RESULTS / "eis" / "eis_table.csv")


def style(s):
    S = SAMPLES[s]; return dict(color=S["color"], label=S["label"], lw=1.4, ms=5)


# ------------------------------------------------------------------ 1. swing vs frequency (normalised and raw)
fig, ax = plt.subplots(2, 2, figsize=(14, 9.5))
for j, m in enumerate(("LENGTH", "FORCE")):
    name, un, ur = MODES[m]
    for row, (col_sw, col_cv, unit) in enumerate(((f"swing_cycle_norm", "swing_norm", un), ("swing_cycle", "swing", ur))):
        a = ax[row, j]
        for s in ORDER:
            d = R[(s, m)]; sw, cv = d["sw"], d["cv_last"]; st = style(s)
            sd = sw.swing_cycle_sd * (d["norm"] if row == 0 else 1)
            if s == "decell":
                lo = 0.3 * min(min(R[(x, m)]["sw"][col_sw].min(), R[(x, m)]["cv_last"][col_cv].min()) for x in ORDER)
                a.fill_between(sw.f_Hz, lo, sw[col_sw], color=st["color"], alpha=0.15, label="decell floor (no PPy): square waves"); a.set_ylim(bottom=lo)
                a.plot(sw.f_Hz, sw[col_sw], "s--", color=st["color"], ms=4, lw=1, alpha=0.8)
                a.plot(cv.rate_mV_s / 4000, cv[col_cv], "o:", color=st["color"], ms=4, lw=1, alpha=0.8, label="decell floor: CVs")
            else:
                a.errorbar(sw.f_Hz, sw[col_sw], yerr=sd, fmt="s-", capsize=2, color=st["color"], lw=st["lw"], ms=st["ms"], label=f"{SAMPLES[s]['short']}: square waves")
                a.plot(cv.rate_mV_s / 4000, cv[col_cv], "o:", color=st["color"], ms=st["ms"], lw=1, mfc="none", label=f"{SAMPLES[s]['short']}: CVs (f = v / 4 V)")
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("f (Hz)   [square wave = 1/(2 x hold); CV = scan rate / 4 V]")
        a.set_ylabel(f"{name} swing per cycle ({unit})" if row == 0 else f"swing per cycle, raw lever units ({unit})")
        a.set_title(f"{m}: {name} swing vs frequency" + ("" if row == 0 else "  (raw units: fair view of the noise floor)"), fontsize=9.5)
        if row == 0 and j == 0: a.legend(fontsize=6.5, ncol=2)
fig.suptitle("Swing vs frequency, chord-per-cycle baseline; decell ECM (no PPy) = measurement floor", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(OUT / "compare_swing_vs_f.png"); plt.close(fig)

# ------------------------------------------------------------------ 2. charge density and swing per charge
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
for j, m in enumerate(("LENGTH", "FORCE")):
    name, un, ur = MODES[m]
    for s in ORDER:
        d = R[(s, m)]; sw, cv = d["sw"], d["cv_last"]; st = style(s); mk = "s-" if s != "decell" else "s--"
        ax[j, 0].loglog(sw.f_Hz, sw.Q_neg_C_per_cm3, mk, color=st["color"], ms=4, lw=1.2, label=f"{SAMPLES[s]['short']} steps (-1 V)")
        ax[j, 0].loglog(cv.rate_mV_s / 4000, cv.Q_cath_C_per_cm3, "o:", color=st["color"], ms=4, mfc="none", lw=1, label=f"{SAMPLES[s]['short']} CV cathodic")
        ax[j, 1].loglog(sw.f_Hz, sw.swing_norm_per_QV, mk, color=st["color"], ms=4, lw=1.2, label=SAMPLES[s]["short"])
        ax[j, 1].loglog(cv.rate_mV_s / 4000, cv.swing_norm_per_QV, "o:", color=st["color"], ms=4, mfc="none", lw=1)
        ax[j, 2].loglog(sw.Q_neg_C_per_cm3, sw.swing_cycle_norm, mk, color=st["color"], ms=4, lw=1.2, label=f"{SAMPLES[s]['short']} steps")
        ax[j, 2].loglog(cv.Q_cath_C_per_cm3, cv.swing_norm, "o:", color=st["color"], ms=4, mfc="none", lw=1, label=f"{SAMPLES[s]['short']} CVs")
    ax[j, 0].set_xlabel("f (Hz)"); ax[j, 0].set_ylabel("cathodic charge per volume (C/cm3)"); ax[j, 0].set_title(f"{m} run: charge density per half cycle", fontsize=9.5)
    ax[j, 1].set_xlabel("f (Hz)"); ax[j, 1].set_ylabel(f"{name} swing / Q_V  ({un} per C/cm3)"); ax[j, 1].set_title(f"{m}: {name} per unit volumetric charge", fontsize=9.5)
    ax[j, 2].set_xlabel("cathodic charge per volume (C/cm3)"); ax[j, 2].set_ylabel(f"{name} swing ({un})"); ax[j, 2].set_title(f"{m}: {name} vs charge density (cf. Harjo 2020 Fig 4c)", fontsize=9.5)
    ax[j, 0].legend(fontsize=6.5, ncol=2); ax[j, 1].legend(fontsize=7); ax[j, 2].legend(fontsize=6.5, ncol=2)
fig.tight_layout(); fig.savefig(OUT / "compare_per_charge.png"); plt.close(fig)

# ------------------------------------------------------------------ 3. CV loops: current density and mechanical loops
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
for col, rate in enumerate((5, 50)):
    for s in ORDER:
        d = R[(s, "LENGTH")]; cv = d["cv_last"]; r = cv[cv.rate_mV_s == rate]
        if r.empty: continue
        k = int(r.block.iloc[0]); c = d["pkl"]["cv_curves"][k]; vol = volume_cm3(SAMPLES[s]); st = style(s)
        ax[0, col].plot(c["E"], c["i"] * 1e-6 / vol, color=st["color"], lw=1.1, label=f"{SAMPLES[s]['short']} ({r.label.iloc[0]})")
    ax[0, col].set_xlabel("E (V vs pseudo-ref)"); ax[0, col].set_ylabel("current per volume (A/cm3)"); ax[0, col].set_title(f"CV at {rate} mV/s (LENGTH run), current density per volume", fontsize=9.5); ax[0, col].legend(fontsize=7)
for s in ORDER:
    for j, m in enumerate(("LENGTH", "FORCE")):
        d = R[(s, m)]; cv = d["cv_last"]; r = cv[cv.rate_mV_s == 5]
        if r.empty: continue
        k = int(r.block.iloc[0]); c = d["pkl"]["cv_curves"][k]; st = style(s); name, un, _ = MODES[m]
        a = ax[1, j]; a.plot(c["Es"], (c["y"] - c["y"].mean()) * d["norm"], color=st["color"], lw=1.1, label=f"{SAMPLES[s]['short']}: {r.swing_norm.iloc[0]:.3g} {un}")
        a.set_xlabel("E (V), +1 V at left"); a.set_ylabel(f"{name} ({un}), mean removed"); a.set_title(f"{m}: {name} vs E at 5 mV/s (ends stitched)", fontsize=9.5); a.legend(fontsize=7)
for a in ax[1, :2]: a.invert_xaxis()
a = ax[0, 2]
for s in ORDER:
    d = R[(s, "LENGTH")]; cv = d["cv_last"]; st = style(s)
    a.loglog(cv.rate_mV_s, cv.R_sym_ohm, "o-", color=st["color"], ms=4, lw=1.2, label=f"{SAMPLES[s]['short']} R_sym")
a.set_xlabel("scan rate (mV/s)"); a.set_ylabel("ohm"); a.set_title("resistive slope of the symmetric CV part (leak path)", fontsize=9.5); a.legend(fontsize=7)
a = ax[1, 2]
for s in ORDER:
    d = R[(s, "LENGTH")]; cv = d["cv_last"]; st = style(s)
    a.loglog(cv.rate_mV_s, cv.half_width_uA_mean * 1e-6 / volume_cm3(SAMPLES[s]), "o-", color=st["color"], ms=4, lw=1.2, label=f"{SAMPLES[s]['short']}, b = {float(d['meta']['b_half']):.2f}")
a.set_xlabel("scan rate (mV/s)"); a.set_ylabel("A/cm3"); a.set_title("CV loop half-width per volume vs rate (b ~ 0 everywhere: no diffusion signature)", fontsize=9.5); a.legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "compare_cv_loops.png"); plt.close(fig)

# ------------------------------------------------------------------ 4. step traces (chord-detrended) at 50 s, 200 s and 1500 s
fig, ax = plt.subplots(2, 3, figsize=(17, 8.5))
for j, m in enumerate(("LENGTH", "FORCE")):
    name, un, _ = MODES[m]
    for col, half in enumerate((50, 200, 1500)):
        a = ax[j, col]
        for s in ORDER:
            d = R[(s, m)]; sw = d["sw"]; r = sw[np.isclose(sw.half_s, half, rtol=0.02)]
            if r.empty: continue
            k = int(r.block.iloc[0]); c = d["pkl"]["closed"][k]; st = style(s)
            a.plot(c["t"], c["ypw"] * d["norm"], color=st["color"], lw=0.8 if s != "decell" else 0.7, alpha=1 if s != "decell" else 0.7,
                   label=f"{SAMPLES[s]['short']}: {r.swing_cycle_norm.iloc[0]:.3g} {un}/cycle")
        for n in range(int(2 * c["t"].max() // (2 * half)) + 1):
            a.axvspan(2 * n * half, (2 * n + 1) * half, color="#eda100", alpha=0.07); a.axvspan((2 * n + 1) * half, (2 * n + 2) * half, color="#1baf7a", alpha=0.07)
        a.set_xlim(-2, c["t"].max()); a.set_xlabel("time in block (s)"); a.set_ylabel(f"{name} ({un}), chord per cycle removed")
        a.set_title(f"{m}: +-1 V steps, {half} s holds (yellow +1 V, green -1 V)", fontsize=9.5); a.legend(fontsize=7)
fig.suptitle("Square-wave responses after the per-cycle chord baseline (same y-scale within a panel; decell = floor)", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(OUT / "compare_step_traces.png"); plt.close(fig)

# ------------------------------------------------------------------ 5. kinetics: tau / D / max rate and drift
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
for j, m in enumerate(("LENGTH", "FORCE")):
    name, un, _ = MODES[m]
    for s in ORDER:
        d = R[(s, m)]; st = d["st"]; sty = style(s); neg = st[(st.E_V < 0) & (st.step > 0)]
        ok = neg.fit_amp.notna() & (neg.fit_r2 > 0.5)
        if s != "decell":
            ax[j, 0].semilogx(neg.hold_s[ok], neg.fit_tau_s[ok], "o", color=sty["color"], ms=6, label=f"{SAMPLES[s]['short']}: tau {neg.fit_tau_s[ok].mean():.0f} s, D {neg.fit_D_cm2_s[ok].mean()*1e9:.2g}e-9 cm2/s")
        ax[j, 1].semilogx(neg.hold_s, neg.rate_max_norm_per_s.abs(), "o" if s != "decell" else "x", color=sty["color"], ms=6, label=SAMPLES[s]["short"])
    ax[j, 0].set_xlabel("hold (s)"); ax[j, 0].set_ylabel("slab-fit time constant tau (s)"); ax[j, 0].set_title(f"{m}: -1 V step kinetics (slab fit, R2 > 0.5); D = (D/L^2) x (T/2)^2", fontsize=9); ax[j, 0].legend(fontsize=7)
    ax[j, 1].set_xlabel("hold (s)"); ax[j, 1].set_ylabel(f"max |d{name}/dt| in first 60 s ({un}/s)"); ax[j, 1].set_yscale("log"); ax[j, 1].set_title(f"{m}: peak {name} rate after a step (cf. v_ox in %/s)", fontsize=9); ax[j, 1].legend(fontsize=7)
    a = ax[j, 2]; w = 0.2
    for n, s in enumerate(ORDER):
        cr = R[(s, m)]["creep"]; sty = style(s)
        pre = cr[cr.label.str.startswith("pre-protocol")].slope_norm_per_h.values
        cvs = cr[cr.kind == "CV"].slope_norm_per_h.values; mas = cr[cr.kind == "MA"].slope_norm_per_h.values
        end = cr[cr.label.str.startswith("OCP end") | cr.label.str.startswith("tail")].slope_norm_per_h.values
        vals = [pre.mean() if len(pre) else np.nan, cvs.mean(), mas.mean(), end.mean() if len(end) else np.nan]
        a.bar(np.arange(4) + (n - 1.5) * w, vals, w, color=sty["color"], label=SAMPLES[s]["short"])
    a.set_xticks(range(4)); a.set_xticklabels(["before protocol\n(unpowered)", "during CVs", "during steps", "after protocol\n(cell off / +1 V held)"], fontsize=7.5)
    a.axhline(0, color="k", lw=0.8); a.set_ylabel(f"linear drift ({un}/h)"); a.set_title(f"{m}: background drift per phase ({'+ = lengthening' if m == 'LENGTH' else '+ = tension rising'})", fontsize=9); a.legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "compare_kinetics_creep.png"); plt.close(fig)

# ------------------------------------------------------------------ 6. headline table
rows = []
for s in ORDER:
    S = SAMPLES[s]; row = dict(sample=s, label=S["label"], date=S["date"], L0_mm=S["L0_mm"], W_mm=S["W_mm"], T_mm=S["T_mm"], volume_mm3=volume_cm3(S) * 1e3)
    for m in MODES:
        d = R[(s, m)]; name, un, ur = MODES[m]; cv, sw, st, cr = d["cv_last"], d["sw"], d["st"], d["creep"]
        row[f"{m}_pretension_{ur}"] = cr.iloc[0].y_start if m == "FORCE" else np.nan
        row[f"{m}_pretension_kPa"] = cr.iloc[0].y_start * d["norm"] if m == "FORCE" else np.nan
        for rate in (2.5, 5, 50):
            r = cv[cv.rate_mV_s == rate]
            if not r.empty:
                row[f"{m}_CV{rate:g}_{name}_{un}"] = r.swing_norm.iloc[0]; row[f"{m}_CV{rate:g}_QV_C_cm3"] = r.Q_cath_C_per_cm3.iloc[0]
        for half in (5, 50, 100, 200, 1500):
            r = sw[np.isclose(sw.half_s, half, rtol=0.02)]
            if not r.empty:
                row[f"{m}_step{half}s_{name}_{un}"] = r.swing_cycle_norm.iloc[0]; row[f"{m}_step{half}s_QV_C_cm3"] = r.Q_neg_C_per_cm3.iloc[0]
                row[f"{m}_step{half}s_{name}_per_QV"] = r.swing_norm_per_QV.iloc[0]
        neg = st[(st.E_V < 0) & (st.step > 0)]; ok = neg.fit_amp.notna() & (neg.fit_r2 > 0.5)
        row[f"{m}_tau_s"] = neg.fit_tau_s[ok].mean(); row[f"{m}_D_cm2_s"] = neg.fit_D_cm2_s[ok].mean()
        r100 = neg[np.isclose(neg.hold_s, 100, rtol=0.02)]
        row[f"{m}_maxrate_100s_{un}_per_s"] = r100.rate_max_norm_per_s.abs().mean()
        row[f"{m}_drift_unpowered_{un}_per_h"] = cr[cr.label.str.startswith("pre-protocol")].slope_norm_per_h.mean()
        row[f"{m}_net_change_{un}"] = float(d["meta"]["net_change_norm"]); row[f"{m}_R_sym_5mVs_ohm"] = cv[cv.rate_mV_s == 5].R_sym_ohm.mean()
        row[f"{m}_pot_delta_s"] = float(d["meta"]["delta_s"]); row[f"{m}_gain"] = float(d["meta"]["gain"])
    e = eis[eis["sample"] == s]
    for stg, tag in (("before", "before"), ("after", "after")):
        r = e[e.stage == stg]
        if not r.empty:
            row[f"EIS_Rs_{tag}_ohm"] = r.Rs_ohm.iloc[0]; row[f"EIS_Z10mHz_{tag}_ohm"] = r.Z_10mHz_ohm.iloc[0]; row[f"EIS_Clf_{tag}_mF"] = r.C_lf_10mHz_mF.iloc[0]
    rows.append(row)
T = pd.DataFrame(rows).set_index("sample").T
T.to_csv(OUT / "compare_headline_table.csv")
pd.set_option("display.width", 250, "display.float_format", "{:.4g}".format)
print(T.to_string())

# ------------------------------------------------------------------ 7. headline bars
fig, ax = plt.subplots(1, 4, figsize=(17, 4.6))
items = [("LENGTH_step100s_strain_%", "strain swing, 100 s steps (%)"), ("FORCE_step100s_stress_kPa", "stress swing, 100 s steps (kPa)"),
         ("LENGTH_CV5_strain_%", "strain swing, CV 5 mV/s (%)"), ("FORCE_CV5_stress_kPa", "stress swing, CV 5 mV/s (kPa)")]
for a, (key, title) in zip(ax, items):
    vals = [float(T.loc[key, s]) for s in ORDER]
    a.bar(range(4), vals, color=[SAMPLES[s]["color"] for s in ORDER])
    a.set_xticks(range(4)); a.set_xticklabels([SAMPLES[s]["short"] for s in ORDER]); a.set_title(title, fontsize=9.5)
    for n, v in enumerate(vals): a.text(n, v, f"{v:.3g}", ha="center", va="bottom", fontsize=8)
fig.suptitle("Headline swings (chord-per-cycle baseline). decell = raw ECM without PPy = floor. n = 1 per group.", y=1.02)
fig.tight_layout(); fig.savefig(OUT / "compare_headline.png", bbox_inches="tight"); plt.close(fig)
print("wrote", OUT)
