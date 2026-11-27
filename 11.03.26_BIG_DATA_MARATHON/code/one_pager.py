"""One page per sample: dimensions and headline numbers, swing vs frequency (strain and stress), charge and current density,
CV current and mechanical loops, 200 s and 1500 s step responses, slab-fit kinetics, EIS before/after, Instron, whole-run drift.
Outputs results/one_pagers/<sample>.png (and a copy as results/<sample>/one_pager.png).
Usage: /opt/miniconda3/bin/python code/one_pager.py [sample ...]"""
import sys, pickle, shutil
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, ORDER, ORDER2, RESULTS, volume_cm3

OUT = RESULTS / "one_pagers"; OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9})
C_L, C_F, INK = "#2a78d6", "#eb6834", "#222"
T = pd.read_csv(RESULTS / "all_pieces" / "rounds_table.csv").set_index("sample") if (RESULTS / "all_pieces" / "rounds_table.csv").exists() else None
EIS = pd.read_csv(RESULTS / "eis" / "eis_spectra.csv"); EFIT = pd.read_csv(RESULTS / "eis" / "eis_fits.csv")
ITAB = pd.read_csv(RESULTS / "instron" / "instron_table.csv"); ICUR = pickle.load(open(RESULTS / "instron" / "instron_curves.pkl", "rb"))


def load(s, m):
    p = RESULTS / s / f"{m}_res.pkl"
    if not p.exists(): return None
    R = pickle.load(open(p, "rb")); R["norm"] = float(R["meta"]["norm"])
    if len(R["swing"]) == 0: return None                 # CV-only run (PPy #2's abandoned FORCE try): shown as "no run" on the page
    return R


def fmt(v, d=3):
    return "-" if v is None or not np.isfinite(v) else f"{v:.{d}g}"


def page(s):
    S = SAMPLES[s]; L = load(s, "LENGTH"); F = load(s, "FORCE"); vol = volume_cm3(S)
    fig, ax = plt.subplots(3, 4, figsize=(18, 11.5))
    # ---------------------------------------------------------------- A: text
    a = ax[0, 0]; a.axis("off")
    lines = [f"{S['label']}", f"{S['date']}   L0 {S['L0_mm']} x W {S['W_mm']} x T {S['T_mm']} mm   V = {vol*1e3:.3g} mm3",
             f"runs: {'LENGTH ' if L else ''}{'FORCE' if F else ''}" + ("   (LENGTH schedule borrowed, no Q/j)" if L and L["meta"].get("pot_borrowed") else ""), ""]
    if T is not None and s in T.index:
        r = T.loc[s]
        lines += ["                 100 s steps   1500 s step   CV 5 mV/s",
                  f"strain (%)       {fmt(r.get('LENGTH_step100_strain')):>10s}   {fmt(r.get('LENGTH_step1500_strain')):>10s}   {fmt(r.get('LENGTH_CV5_strain')):>9s}",
                  f"stress (kPa)     {fmt(r.get('FORCE_step100_stress')):>10s}   {fmt(r.get('FORCE_step1500_stress')):>10s}   {fmt(r.get('FORCE_CV5_stress')):>9s}",
                  f"Q_V (C/cm3)      {fmt(r.get('FORCE_step100_QV') if np.isfinite(r.get('FORCE_step100_QV', np.nan)) else r.get('LENGTH_step100_QV')):>10s}   {fmt(r.get('FORCE_step1500_QV') if np.isfinite(r.get('FORCE_step1500_QV', np.nan)) else r.get('LENGTH_step1500_QV')):>10s}",
                  f"stress / Q_V     {fmt(r.get('FORCE_step100_per_QV')):>10s} kPa per C/cm3",
                  f"strain / Q_V     {fmt(r.get('LENGTH_step100_per_QV')):>10s} % per C/cm3",
                  f"tau (-1 V step)  {fmt(r.get('LENGTH_tau_s'), 2):>10s} s (LENGTH)   {fmt(r.get('FORCE_tau_s'), 2)} s (FORCE)", ""]
    e = EFIT[(EFIT["sample"] == s) & (EFIT.model == "R-Wo")]
    if len(e):
        rs = {st: e[e.stage == st].Rs.iloc[0] for st in e.stage.unique()}
        lines.append("EIS Rs (ohm): " + "   ".join(f"{st} {v:.0f}" for st, v in rs.items()))
    it = ITAB[ITAB["sample"] == s]
    for _, r in it.iterrows():
        lines.append(f"Instron {r.state:12s} E {fmt(r.E_pull_steepest_MPa, 3)} MPa, UTS {fmt(r.stress_max_corr_kPa/1000, 3)} MPa at {fmt(r.strain_at_max_pct, 2)} %")
    if "longterm" in S:
        p = RESULTS / f"{s}_1000cycle" / f"along{S['short'].split('#')[-1].strip()}_1000cycle_summary.txt"
        if p.exists():
            txt = p.read_text().splitlines()
            lines += ["", "1000-cycle test (+/-0.7 V, 20 s/phase, after the marathon), cycles 2-26 -> last 25:"]
            for l in txt:
                l = l.strip()
                if l.startswith(("swing_um", "Q_minus_mC", "swing_per_mC")):
                    parts = l.split(); lines.append(f"  {parts[0]:14s} {parts[1]} -> {parts[3]} {parts[4]}  retained {parts[-2]} %")
                if l.startswith("COMPLIANCE"):
                    lines.append("  CE hit +10 V compliance from cycle " + l.split("from cycle ")[1].split(" ")[0] + ": late decay partly instrumental")
    a.text(-0.08, 1.02, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=7, transform=a.transAxes)
    # ---------------------------------------------------------------- B, C: swing vs f
    for a, R, name, un, col in ((ax[0, 1], L, "strain", "%", C_L), (ax[0, 2], F, "stress", "kPa", C_F)):
        if R is None:
            a.text(0.5, 0.5, f"no {'LENGTH' if name == 'strain' else 'FORCE'} run", ha="center", transform=a.transAxes); a.set_title(f"{name} swing vs frequency"); continue
        sw = R["swing"]; cv = R["cv"]; nc = cv[~cv.label.str.contains("cond")]; last = nc.loc[nc.groupby("rate_mV_s").block.idxmax()].sort_values("rate_mV_s")
        a.errorbar(sw.f_Hz, sw.swing_cycle_norm, yerr=sw.swing_cycle_sd * R["norm"], fmt="s-", color=col, ms=5, capsize=2, label="square waves +-1 V (chord per cycle)")
        a.plot(last.rate_mV_s / 4000, last.swing_norm, "o--", color=col, mfc="white", ms=5, label="CVs (f = v / 4 V)")
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("f (Hz)"); a.set_ylabel(f"{name} swing ({un})"); a.set_title(f"{name} swing vs frequency"); a.legend(fontsize=7)
    # ---------------------------------------------------------------- D: Q_V and j vs f
    a = ax[0, 3]; a2 = a.twinx()
    for R, name, col in ((F, "FORCE", C_F), (L, "LENGTH", C_L)):
        if R is None or R["meta"].get("pot_borrowed"): continue
        sw = R["swing"]; st = R["steps"]; neg = st[st.E_V < 0].groupby("block").i_peak_uA.apply(lambda v: np.abs(v).mean())
        a.plot(sw.f_Hz, sw.Q_neg_C_per_cm3, "s-", color=col, ms=4, label=f"Q_V, {name} steps")
        a2.plot(sw.f_Hz, neg.reindex(sw.block).values * 1e-6 / vol, "^:", color=col, ms=4, label=f"j peak, {name} steps")
        cv = R["cv"]; nc = cv[~cv.label.str.contains("cond")]; last = nc.loc[nc.groupby("rate_mV_s").block.idxmax()].sort_values("rate_mV_s")
        a.plot(last.rate_mV_s / 4000, last.Q_cath_C_per_cm3, "o--", color=col, mfc="white", ms=4, label=f"Q_V, {name} CVs")
    a.set_xscale("log"); a.set_yscale("log"); a2.set_yscale("log"); a.set_xlabel("f (Hz)"); a.set_ylabel("charge per volume Q_V (C/cm3)"); a2.set_ylabel("peak current density j (A/cm3)")
    a.set_title("charge and current density vs frequency"); a.legend(fontsize=6.5, loc="lower left"); a2.legend(fontsize=6.5, loc="upper right"); a2.grid(False)
    # ---------------------------------------------------------------- E: CV current, F: mechanical loop
    R0 = L or F; a = ax[1, 0]
    for rate, ls in ((5, "-"), (50, "--")):
        cv = R0["cv"]; nc = cv[(~cv.label.str.contains("cond")) & (cv.rate_mV_s == rate)]
        if nc.empty: continue
        k = int(nc.block.max()); c = R0["cv_curves"][k]
        a.plot(c["E"], c["i"] / 1000, ls, color=INK, lw=1, label=f"{rate} mV/s ({'LENGTH' if L else 'FORCE'} run)")
    a.set_xlabel("E (V)"); a.set_ylabel("i (mA)"); a.set_title("CV current (last scan of the rate)"); a.legend(fontsize=7); a.invert_xaxis()
    a = ax[1, 1]; a2 = a.twinx()
    for R, name, col, ax_ in ((L, "strain (%)", C_L, a), (F, "stress (kPa)", C_F, a2)):
        if R is None: continue
        cv = R["cv"]; nc = cv[(~cv.label.str.contains("cond")) & (cv.rate_mV_s == 5)]
        if nc.empty: continue
        k = int(nc.block.max()); c = R["cv_curves"][k]; y = np.asarray(c["y"]) * R["norm"]; y = y - y.min()
        ax_.plot(c["Es"], y, "o-", color=col, ms=3, lw=1, label=name); ax_.set_ylabel(name, color=col)
    a.set_xlabel("E (V)"); a.set_title("mechanical loop at 5 mV/s (ends stitched)"); a.invert_xaxis(); a2.grid(False)
    # ---------------------------------------------------------------- G: 200 s waveform, H: 1500 s trace
    a = ax[1, 2]; a2 = a.twinx()
    for R, name, col, ax_ in ((L, "strain (%)", C_L, a), (F, "stress (kPa)", C_F, a2)):
        if R is None: continue
        sw = R["swing"]; k = sw[np.isclose(sw.half_s, 200)].block
        if k.empty: continue
        c = R["closed"][int(k.iloc[0])]
        if "wave" in c and np.isfinite(c["wave"]).any(): ax_.plot(c["wave_t"], c["wave"] * R["norm"], color=col, lw=1.5, label=name)
        ax_.set_ylabel(name, color=col)
    a.axvspan(0, 200, color="#f6e7c8", alpha=0.4); a.axvspan(200, 400, color="#cfe9e2", alpha=0.4); a.set_xlabel("s in cycle (+1 V then -1 V)"); a.set_title("200 s steps: cycle-averaged waveform"); a2.grid(False)
    a = ax[1, 3]; a2 = a.twinx()
    for R, name, col, ax_ in ((L, "strain (%)", C_L, a), (F, "stress (kPa)", C_F, a2)):
        if R is None: continue
        sw = R["swing"]; k = sw[np.isclose(sw.half_s, 1500)].block
        if k.empty: continue
        c = R["closed"][int(k.iloc[0])]; t = np.asarray(c["t"]); t = t - t[0]
        ax_.plot(t, np.asarray(c["ypw"]) * R["norm"], color=col, lw=1, label=name); ax_.set_ylabel(name, color=col)
    a.axvspan(0, 1500, color="#f6e7c8", alpha=0.4); a.axvspan(1500, 3000, color="#cfe9e2", alpha=0.4); a.set_xlabel("s in block"); a.set_title("1500 s step (chord baseline removed)"); a2.grid(False)
    # ---------------------------------------------------------------- I: tau and D
    a = ax[2, 0]; a2 = a.twinx()
    for R, name, col in ((L, "LENGTH", C_L), (F, "FORCE", C_F)):
        if R is None: continue
        st = R["steps"]; f = st[st.fit_tau_s.notna()]
        a.plot(f.hold_s, f.fit_tau_s, "o", color=col, ms=5, label=f"tau, {name}"); a2.plot(f.hold_s, f.fit_D_cm2_s, "x", color=col, ms=5, label=f"D, {name}")
    a.set_xscale("log"); a2.set_yscale("log"); a.set_xlabel("hold (s)"); a.set_ylabel("slab-fit tau of the -1 V step (s)"); a2.set_ylabel("D = (T/2)^2 / (pi^2 tau) (cm2/s)")
    a.set_title("step kinetics"); a.legend(fontsize=7, loc="upper left"); a2.legend(fontsize=7, loc="lower right"); a2.grid(False)
    # ---------------------------------------------------------------- J: EIS
    a = ax[2, 1]; es = EIS[EIS["sample"] == s]
    for st, ls, mk in (("before", "-", "o"), ("after", "--", "s")):
        t = es[es.stage == st]
        if t.empty: continue
        rs = e[e.stage == st].Rs.iloc[0] if len(e[e.stage == st]) else np.nan
        a.plot(t.Zre_ohm, t.Zim_ohm, ls, marker=mk, ms=2.5, lw=1, color=S["color"], alpha=1 if st == "before" else 0.6, label=f"{st} actuation (Rs {rs:.0f} ohm)")
    if es.empty: a.text(0.5, 0.5, "no EIS", ha="center", transform=a.transAxes)
    a.set_xlabel("Z' (ohm)"); a.set_ylabel("-Z'' (ohm)"); a.set_title("EIS Nyquist, 50 kHz -> 10 mHz"); a.set_aspect("equal", adjustable="datalim"); a.legend(fontsize=7)
    # ---------------------------------------------------------------- K: Instron
    a = ax[2, 2]
    for (ss, state), c in ICUR.items():
        if ss != s: continue
        ls = {"unactuated": "-", "unactuated_b": ":", "actuated": "--"}[state]; p = c["pull"]
        a.plot(p.strain * 100, p.stress_corr_kPa / 1000, ls, color=S["color"], lw=1.1, label=state)
    if it.empty: a.text(0.5, 0.5, "no Instron test", ha="center", transform=a.transAxes)
    else:
        a.set_xlim(-1, max(it.strain_at_max_pct) * 1.8); a.legend(fontsize=7)
    a.set_xlabel("strain (%)"); a.set_ylabel("stress (MPa)"); a.set_title("Instron pull to failure (zoom to the max)")
    # ---------------------------------------------------------------- L: whole-run drift
    a = ax[2, 3]; a2 = a.twinx()
    for R, name, col, ax_ in ((L, "strain (%)", C_L, a), (F, "stress (kPa)", C_F, a2)):
        if R is None: continue
        t = np.asarray(R["t_sc"]) / 3600; y = np.asarray(R["y_sc"]) * R["norm"]; y = y - y[:40].mean()
        ax_.plot(t, y, color=col, lw=0.5, label=name); ax_.set_ylabel(f"{name}, rel. to start", color=col)
    a.set_xlabel("h"); a.set_title("whole run: lever signal (creep + actuation)"); a2.grid(False)
    fig.suptitle(f"{S['label']} - one page summary", fontsize=12, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(OUT / f"{s}.png", dpi=110); plt.close(fig)
    shutil.copy(OUT / f"{s}.png", RESULTS / s / "one_pager.png")
    print("wrote", OUT / f"{s}.png")


for s in (sys.argv[1:] or [x for x in ORDER + ORDER2 if (RESULTS / x).exists()]):
    page(s)
