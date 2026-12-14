"""Round 1 (11.03-11.07, 0.1 mA/cm2 room-temperature polymerisation) vs round 2 (11.10-11.12, -30 C, 0.15 mA/cm2) overlays.
Round-1 pieces: filled markers, solid lines. Round-2 pieces: hollow markers, dashed lines, same colour per material.
Missing runs (PPy #2 FORCE) are simply absent; AGAINST #2 LENGTH has strain but NaN charge (schedule borrowed from its FORCE run).  Outputs results/comparison/rounds_*.png + rounds_table.csv"""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, ORDER, ORDER2, RESULTS, volume_cm3

OUT = RESULTS / "all_pieces"
plt.rcParams.update({"figure.dpi": 140, "font.size": 10, "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7"})
ALL = [s for s in ORDER + ORDER2 if SAMPLES[s]["base"] != "decell"]


def load(s, m):
    p = RESULTS / s / f"{m}_"
    if not (Path(f"{p}square_wave_swing.csv")).exists() or Path(f"{p}square_wave_swing.csv").stat().st_size < 10: return None   # no run, or a CV-only run (PPy #2 FORCE try)
    cv = pd.read_csv(f"{p}cv_scan_rate.csv"); nc = cv[~cv.label.str.contains("cond")]; last = nc.loc[nc.groupby("rate_mV_s").block.idxmax()].sort_values("rate_mV_s")
    sw = pd.read_csv(f"{p}square_wave_swing.csv").sort_values("f_Hz"); st = pd.read_csv(f"{p}square_wave_steps.csv")
    meta = pd.read_csv(f"{p}meta.csv", header=None, index_col=0)[1]
    return dict(cv=last, sw=sw, st=st, norm=float(meta["norm"]), pkl=pickle.load(open(f"{p}res.pkl", "rb")), vol=volume_cm3(SAMPLES[s]))


def sty(s):
    S = SAMPLES[s]; r2 = S["round"] >= 2
    return dict(color=S["color"], ls="--" if r2 else "-", mfc="none" if r2 else S["color"], label=S["short"] + (" (round 2: -30 C, 0.15 mA/cm2)" if S["round"] == 2 else " (11.23-11.30)" if S["round"] == 3 else " (round 1)"))


D = {(s, m): load(s, m) for s in ALL for m in ("LENGTH", "FORCE")}
dec_new = {k: {m: load(k, m) for m in ("LENGTH", "FORCE")} for k in ("decell_2", "decell_3", "decell_4")}

# ---- 1. swing vs f, 2x2
fig, ax = plt.subplots(2, 2, figsize=(13, 10))
for j, m in enumerate(("LENGTH", "FORCE")):
    name, un = ("strain", "%") if m == "LENGTH" else ("stress", "kPa")
    for col, kind in enumerate(("step", "CV")):
        a = ax[j, col]
        fl = [(dv[m]["sw"].f_Hz if kind == "step" else dv[m]["cv"].rate_mV_s / 4000, dv[m]["sw"].swing_cycle_norm if kind == "step" else dv[m]["cv"].swing_norm) for dv in dec_new.values()]
        xf = np.mean([x.values for x, _ in fl], axis=0); yf = np.mean([y.values for _, y in fl], axis=0)      # every decell has the same blocks in the same order
        a.fill_between(xf, 1e-12, yf, color="#1baf7a", alpha=0.12, label="decell floor (mean of #2-#4)")
        for dk, dv in dec_new.items():
            if dv[m] is not None: a.plot(dv[m]["sw"].f_Hz if kind == "step" else dv[m]["cv"].rate_mV_s / 4000, dv[m]["sw"].swing_cycle_norm if kind == "step" else dv[m]["cv"].swing_norm, ":", color="#1baf7a", lw=1.2, label=SAMPLES[dk]["short"])
        for s in ALL:
            d = D[(s, m)]
            if d is None: continue
            k = sty(s)
            if kind == "step":
                a.errorbar(d["sw"].f_Hz, d["sw"].swing_cycle_norm, yerr=d["sw"].swing_cycle_sd * d["norm"], fmt="s", ls=k["ls"], color=k["color"], mfc=k["mfc"], ms=5, lw=1.4, capsize=2, label=k["label"])
            else:
                a.plot(d["cv"].rate_mV_s / 4000, d["cv"].swing_norm, "o", ls=k["ls"], color=k["color"], mfc=k["mfc"], ms=5, lw=1.4, label=k["label"])
        a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(bottom=yf.min() * 0.3); a.set_xlabel("f (Hz)"); a.set_ylabel(f"{name} swing ({un})")
        a.set_title(f"{name}, {'square waves +-1 V' if kind == 'step' else 'CVs +-1 V'}", fontsize=10.5); a.legend(fontsize=7)
fig.suptitle("Round 1 (filled, solid) vs later pieces (hollow, dashed): actuation swing vs frequency", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.975)); fig.savefig(OUT / "rounds_swing_vs_f.png"); plt.close(fig)

# ---- 2. j and Q vs f
fig, ax = plt.subplots(2, 2, figsize=(13, 10))
for col, kind in enumerate(("step", "CV")):
    for s in ALL:
        for m, mk in (("LENGTH", "s"), ("FORCE", "D")):
            d = D[(s, m)]
            if d is None: continue
            k = sty(s)
            if kind == "step":
                neg = d["st"][d["st"].E_V < 0].groupby("block").i_peak_uA.apply(lambda v: v.abs().mean())
                x = d["sw"].f_Hz; jp = neg.reindex(d["sw"].block).values * 1e-6 / d["vol"]; q = d["sw"].Q_neg_C_per_cm3
            else:
                x = d["cv"].rate_mV_s / 4000; jp = d["cv"].i_peak_A_per_cm3; q = d["cv"].Q_cath_C_per_cm3
            ax[0, col].plot(x, jp, mk, ls=k["ls"], color=k["color"], mfc=k["mfc"], ms=5, lw=1.3, label=f"{k['label']} [{m}]")
            ax[1, col].plot(x, q, mk, ls=k["ls"], color=k["color"], mfc=k["mfc"], ms=5, lw=1.3, label=f"{k['label']} [{m}]")
    ax[0, col].set_title(f"j_peak, {'square waves' if kind == 'step' else 'CVs'}", fontsize=10.5); ax[0, col].set_ylabel("peak current density (A/cm3)")
    ax[1, col].set_title(f"Q_V, {'square waves (-1 V step)' if kind == 'step' else 'CVs (cathodic)'}", fontsize=10.5); ax[1, col].set_ylabel("charge density (C/cm3)")
    for a in ax[:, col]: a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("f (Hz)"); a.legend(fontsize=6.5, ncol=2)
fig.suptitle("Round 1 (filled, solid) vs later pieces (hollow, dashed): current and charge density per volume", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.975)); fig.savefig(OUT / "rounds_j_Q_vs_f.png"); plt.close(fig)

# ---- 3. step traces, 200 s and 1500 s, both modes
fig, ax = plt.subplots(2, 2, figsize=(14, 9))
for j, m in enumerate(("LENGTH", "FORCE")):
    name, un = ("strain", "%") if m == "LENGTH" else ("stress", "kPa")
    for col, half in enumerate((200, 1500)):
        a = ax[j, col]
        for s in ALL:
            d = D[(s, m)]
            if d is None: continue
            r = d["sw"][np.isclose(d["sw"].half_s, half, rtol=0.02)]
            if r.empty: continue
            c = d["pkl"]["closed"][int(r.block.iloc[0])]; k = sty(s)
            a.plot(c["t"], c["ypw"] * d["norm"], ls=k["ls"], color=k["color"], lw=1, label=f"{k['label']}: {r.swing_cycle_norm.iloc[0]:.3g} {un}")
        for n in range(int(c["t"].max() // (2 * half)) + 1):
            a.axvspan(2 * n * half, (2 * n + 1) * half, color="#eda100", alpha=0.07); a.axvspan((2 * n + 1) * half, (2 * n + 2) * half, color="#1baf7a", alpha=0.07)
        a.set_xlim(-2, c["t"].max()); a.set_xlabel("time in block (s)"); a.set_ylabel(f"{name} ({un}), chord per cycle removed"); a.set_title(f"{m}: +-1 V steps, {half} s holds", fontsize=10.5); a.legend(fontsize=7)
fig.suptitle("Step responses, round 1 (solid) vs later pieces (dashed); yellow +1 V, green -1 V", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.975)); fig.savefig(OUT / "rounds_step_traces.png"); plt.close(fig)

# ---- 4. headline bars + table
rows = []
for s in ALL:
    S = SAMPLES[s]; row = dict(sample=s, label=S["label"], round=S["round"], base=S["base"], L0_mm=S["L0_mm"], W_mm=S["W_mm"], T_mm=S["T_mm"])
    for m in ("LENGTH", "FORCE"):
        d = D[(s, m)]; name, un = ("strain", "%") if m == "LENGTH" else ("stress", "kPa")
        if d is None: continue
        for h in (100, 1500):
            r = d["sw"][np.isclose(d["sw"].half_s, h, rtol=0.02)]
            if len(r): row[f"{m}_step{h}_{name}"] = r.swing_cycle_norm.iloc[0]; row[f"{m}_step{h}_QV"] = r.Q_neg_C_per_cm3.iloc[0]; row[f"{m}_step{h}_per_QV"] = r.swing_norm_per_QV.iloc[0]
        r5 = d["cv"][d["cv"].rate_mV_s == 5]
        if len(r5): row[f"{m}_CV5_{name}"] = r5.swing_norm.iloc[0]; row[f"{m}_CV5_QV"] = r5.Q_cath_C_per_cm3.iloc[0]
        neg = d["st"][(d["st"].E_V < 0) & (d["st"].step > 0) & d["st"].fit_amp.notna() & (d["st"].fit_r2 > 0.5)]
        row[f"{m}_tau_s"] = neg.fit_tau_s.mean()
    rows.append(row)
T = pd.DataFrame(rows); T.to_csv(OUT / "rounds_table.csv", index=False)
items = [("LENGTH_step100_strain", "strain, 100 s steps (%)"), ("LENGTH_step1500_strain", "strain, 1500 s step (%)"), ("LENGTH_CV5_strain", "strain, CV 5 mV/s (%)"),
         ("FORCE_step100_stress", "stress, 100 s steps (kPa)"), ("FORCE_step1500_stress", "stress, 1500 s step (kPa)"), ("FORCE_CV5_stress", "stress, CV 5 mV/s (kPa)"),
         ("FORCE_step100_QV", "Q_V, 100 s step, FORCE run (C/cm3)"), ("FORCE_step100_per_QV", "stress per Q_V (kPa per C/cm3)"), ("LENGTH_tau_s", "tau of the -1 V step, LENGTH (s)")]
fig, ax = plt.subplots(3, 3, figsize=(16, 12))
bases = ["pure_ppy", "along", "against"]; x = np.arange(3)
slots = [(b, s_) for b in bases for s_ in ALL if SAMPLES[s_]["base"] == b]           # one bar per piece, grouped by material
nper = {b: sum(1 for bb, _ in slots if bb == b) for b in bases}; w = 0.8 / max(nper.values())
for a, (key, title) in zip(ax.ravel(), items):
    seen = set()
    for b, s_ in slots:
        S = SAMPLES[s_]; j = [ss for bb, ss in slots if bb == b].index(s_); xi = x[bases.index(b)] + (j - (nper[b] - 1) / 2) * w
        r = T[T["sample"] == s_]; v = float(r[key].iloc[0]) if len(r) and key in r and np.isfinite(r[key].iloc[0]) else np.nan
        rnd = S["round"]; lab = f"round {rnd}" if rnd not in seen else None; seen.add(rnd)
        a.bar(xi, v, w, color=S["color"], alpha=1 if rnd == 1 else 0.55, hatch="" if rnd == 1 else "//", edgecolor="white", label=lab)
        if np.isfinite(v): a.text(xi, v, f"{v:.3g}", ha="center", va="bottom", fontsize=7, rotation=90)
    a.set_xticks(x); a.set_xticklabels([SAMPLES[b]["short"] + "\n(" + " | ".join(f"#{i + 1}" for i in range(nper[b])) + ")" for b in bases], fontsize=8); a.set_title(title, fontsize=10); a.set_yscale("log"); a.legend(fontsize=7, loc="lower left")
fig.suptitle("Round 1 (solid) vs later pieces (hatched; PPy #3 and #4 are 11.24 / 11.25). Missing bars: PPy #2 FORCE (aborted), AGAINST #2 LENGTH charge (no export).", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.975)); fig.savefig(OUT / "rounds_headline_bars.png"); plt.close(fig)
pd.set_option("display.width", 250, "display.float_format", "{:.3g}".format)
print(T.drop(columns=["label"]).to_string(index=False)); print("wrote rounds_*")
