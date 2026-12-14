"""Cyclic-loading part only (up to 20 cycles to 300 mN, 1.5 mm/min), all categories, before / after actuation, same axes (Yitong 2026-12-01).
SLACK (Yitong 2026-12-01): every cycle is zeroed where its own loading leg crosses 0 force; data left of that (and unloading below 0) are cut; gauge length of
that cycle = L0 + extension at the crossing.  How far the crossing has moved since cycle 1 is kept as "slack growth".  A cycle that never crosses 0 (10.14 cycle 1 starts
loaded) is dropped.  Pieces that broke before 300 mN are drawn as their single ramp (dashed), same zeroing; the round-1 AGAINST ramps start at ~47 mN with neither channel
zeroed, so their first reading is the zero (Yitong 2026-11-17).  Per cycle: E = secant 100-300 mN on the loading leg; loss = 1 - unloading / loading energy above 0 force.
Outputs results/instron/cyclic_stress_strain.png, _zoom.png, cyclic_per_cycle.png/.csv, cyclic_early_breaks.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.signal import find_peaks
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
from samples import EXCLUDE_INSTRON
G = {"__name__": "x", "__file__": str(H / "instron_analysis.py")}; exec((H / "instron_analysis.py").read_text().split("rows, cyc_rows, curves = [], [], {}", 1)[0], G)
src = (H / "instron_decell.py").read_text(); a = src.index('D = "20211130_"'); ns = {}; exec(src[a:src.index('G["TESTS"]')], ns); DG = ns["GROUPS"]
O, RAW, decode = G["OUT"], G["RAW"], G["decode"]; PAL = ["#1a1a19", "#d62728", "#2a78d6", "#d28e05", "#7b5cd6", "#1baf7a"]
L = []
for col, base, n in (("PPy film", "pure_ppy", 5), ("PPy ALONG", "along", 4), ("PPy AGAINST", "against", 4)):
    for i in range(1, n + 1):
        s = base if i == 1 else f"{base}_{i}"
        if s in EXCLUDE_INSTRON: continue
        for st, row, suf in (("unactuated", "before", ""), ("unactuated_b", "before", "b"), ("actuated", "after", "")):
            if (s, st) in G["TESTS"]: f, l, w, t = G["TESTS"][(s, st)]; L.append((col, row, f"#{i}{suf}", PAL[4] if suf else PAL[i - 1], f, l, w, t))
for g, col, row in (("unactuated ALONG", "decell ALONG", "before"), ("actuated ALONG", "decell ALONG", "after"), ("unactuated AGAINST", "decell AGAINST", "before")):
    for i, (n, f, w, t) in enumerate(DG[g]): L.append((col, row, n.replace("decell ", ""), PAL[i + 1], f, 3.0, w, t))
rows, loops, none = [], {}, []
ramps, rrows = {}, []
def zero_cross(e, l, ip):
    """index on the loading leg where the (median-smoothed) load last rises through 0 before the peak ip; a leg starting at < 20 mN without a negative part starts taut; else None"""
    y = pd.Series(l[:ip + 1]).rolling(11, center=True, min_periods=1).median().values; neg = np.where(y <= 0)[0]
    if len(neg): return min(int(neg[-1]) + 1, ip)
    return 0 if y[0] < 20 else None
def analyse(key, t, e, l, L0, A):
    fs = len(t) / max(t[-1] - t[0], 1e-3); pk, _ = find_peaks(l, height=270, prominence=150, distance=max(int(.3 * fs), 5)); tr, _ = find_peaks(-l, prominence=150, distance=max(int(.3 * fs), 5))
    e01 = None; out = []
    for n, ip in enumerate(pk[:20]):
        pv = tr[tr < ip]; nx = tr[tr > ip]; i0 = pv[-1] if len(pv) else 0; i1 = nx[0] if len(nx) else len(l) - 1
        z = zero_cross(e[i0:i1 + 1], l[i0:i1 + 1], ip - i0)
        if z is None: continue
        z += i0; e0 = e[z]; Lt = L0 + e0; e01 = e0 if e01 is None else e01
        dn = np.where(pd.Series(l[ip:i1 + 1]).rolling(11, center=True, min_periods=1).median().values <= 0)[0]; u1 = ip + int(dn[0]) if len(dn) else i1
        le, ll, ue, ul = e[z:ip + 1], l[z:ip + 1], e[ip:u1 + 1], l[ip:u1 + 1]; m = (ll >= 100) & (ll <= 300); ok = m.sum() > 5
        el = np.trapezoid(ll, le); eu = -np.trapezoid(ul, ue)
        out.append(dict(zip(("category", "row", "piece", "color"), key)) | dict(cycle=n + 1, peak_mN=l[ip], zero_ext_mm=e0, taut_mm=Lt, peak_strain_pct=(e[ip] - e0) / Lt * 100, sigma_MPa=l[ip] / A / 1e3,
                   E_MPa=np.polyfit(le[m], ll[m], 1)[0] * Lt / A / 1e3 if ok else np.nan, loss=1 - eu / el if el > 0 else np.nan, residual_pct=(e0 - e01) / L0 * 100, min_mN=l[i0]))
        loops.setdefault(key[:3], []).append(((e[z:u1 + 1] - e0) / Lt * 100, l[z:u1 + 1] / A / 1e3, n + 1))
    return out
def ramp(key, e, l, L0, A, first_is_zero):
    if first_is_zero: l = l - np.median(l[:20])
    ys = pd.Series(l).rolling(25, center=True, min_periods=1).median().values; j = int(np.argmax(ys)); z = zero_cross(e, l, j); z = 0 if z is None else z
    end = np.where(ys[j:] < 0.2 * ys[j])[0]; k = j + int(end[0]) if len(end) else len(l) - 1; Lt = L0 + (0 if first_is_zero else e[z]); x = (e[z:k + 1] - e[z]) / Lt * 100
    ramps[key[:3]] = (x, ys[z:k + 1] / A / 1e3, key[3]); rrows.append(dict(category=key[0], row=key[1], piece=key[2], max_mN=ys[j], max_stress_MPa=ys[j] / A / 1e3, strain_at_max_pct=x[j - z], start_mN=float(np.median(l[:20]))))
for col, row, n, c, f, l0, w, t in L:
    d = decode(RAW / f"{f}.id_tcyclic"); ps = int(d.step.iloc[-1]); first = d[d.step == ps].t_s.min() if "200323" not in f else d[d.step == 5].t_s.max() + 1e-3
    q = d[d.t_s < first]; A = w * t
    r = analyse((col, row, n, c), q.t_s.values, q.ext_mm.values, q.load_mN.values, l0, A) if len(q) > 100 else []
    rows += r
    if not r: none.append((col, row, n)); ramp((col, row, n, c), d.ext_mm.values, d.load_mN.values, l0, A, n == "#1" and col == "PPy AGAINST")
    if "200323" in f: p = d[d.t_s >= first]; ramp((col, row, n, c), p.ext_mm.values, p.load_mN.values, l0, A, False)
d = pd.read_csv(H.parents[1] / "10.15.26_march_4_final_experiments" / "instron_20261014_tidy_100Hz.csv"); q = d[(d.specimen == 2) & (d.step != 5)]
r0 = analyse(("PPy ALONG", "before", "#0 (10.14)", "#1baf7a"), q.t_s.values, q.ext_mm.values, q.load_mN.values, 4.0, 3.2 * .196)
for r in r0: r["cycle"] += 1            # the recording starts mid-load (~160 mN), so its first load is not found as a peak: what is found are loads 2-20 (labels were one too low until 2026-12-02)
loops[("PPy ALONG", "before", "#0 (10.14)")] = [(x, y, c + 1) for x, y, c in loops[("PPy ALONG", "before", "#0 (10.14)")]]
rows += r0
CLEAN = "--clean" in sys.argv; BAD = set(map(tuple, pd.read_csv(O / "outliers.csv").values)) if CLEAN else set()      # instron_outliers.py
if CLEAN: O = O / "outliers_removed"; O.mkdir(exist_ok=True)
if CLEAN:
    BAD |= {("decell ALONG", "before", "222548")}                     # not settled (cyclic only; its pull stays)
    for k in BAD: loops.pop(k, None); ramps.pop(k, None)
    loops.pop(("decell AGAINST", "before", "200323"), None)           # tore on cycle 3: only its breaking ramp is kept
    rows = [r for r in rows if (r["category"], r["row"], r["piece"]) not in BAD and r["piece"] != "200323"]
    none = [k for k in none if tuple(k) not in BAD]; rrows = [r for r in rrows if (r["category"], r["row"], r["piece"]) not in BAD]
D = pd.DataFrame(rows); D.drop(columns="color").to_csv(O / "cyclic_per_cycle.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
pd.DataFrame(rrows).to_csv(O / "cyclic_early_breaks.csv", index=False); print(pd.DataFrame(rrows).round(3).to_string())
COLS = ["PPy film", "PPy ALONG", "PPy AGAINST", "decell ALONG", "decell AGAINST"]; CL = {(r.category, r.row, r.piece): r.color for r in D.itertuples()}
def panels(name, xlim, ylim, extra="", first=1):
    fig, ax = plt.subplots(2, 5, figsize=(23, 10), sharex=True, sharey=True)
    for j, col in enumerate(COLS):
        for i, row in enumerate(("before", "after")):
            a = ax[i, j]; ks = sorted({k for k in list(loops) + list(ramps) if k[:2] == (col, row)})
            if not ks: a.axis("off"); a.text(.5, .5, "not tested:\nall actuated decell is ALONG", ha="center", va="center", transform=a.transAxes, color="0.45"); ax[0, j].tick_params(labelbottom=True); ax[0, j].set_xlabel("strain from 0 force (%)"); continue
            for k in ks:
                lp = [q_ for q_ in loops.get(k, []) if q_[2] >= first]
                for m, (x, y, cyc) in enumerate(lp):
                    last = m == len(lp) - 1; a.plot(x, y, ":" if cyc == 1 else "-", color=CL[k], lw=1.7 if last else 1.1 if cyc == 1 else .5, alpha=1 if last or cyc == 1 else .2, label=f"{k[2]} (cycles {lp[0][2]}-{lp[-1][2]})" if last else None)
                if k in ramps: x, y, c = ramps[k]; a.plot(x, y, "--", color=c, lw=1.5, label=f"{k[2]}: broke at {y.max():.2f} MPa" + (" (4th load)" if lp else " on 1st ramp"))
            a.set_title(f"{col}\n{row} actuation ({sum(k in loops for k in ks)} cycled, {sum(k in ramps for k in ks)} broke early)", fontsize=10.5); a.grid(alpha=.3); a.legend(fontsize=8, loc="upper right")
            if j == 0: a.set_ylabel("stress (MPa)")
            if i == 1: a.set_xlabel("strain from 0 force (%)")
    ax[0, 0].set_xlim(*xlim); ax[0, 0].set_ylim(*ylim); fig.suptitle("Cyclic loading to 300 mN, slack removed: each cycle starts where its load crosses 0, strain over the taut length there. Dotted = cycle 1, faint = between, bold = last, dashed = broke before completing 300 mN cycles. Same axes everywhere." + extra, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, .97)); fig.savefig(O / name, dpi=105); plt.close(fig)
panels("cyclic_stress_strain.png", (0, 40), (0, 4.6)); panels("cyclic_stress_strain_zoom.png", (0, 40), (0, 1.5), " Cut at 1.5 MPa.")
panels("cyclic_stress_strain_conditioned.png", (0, 25), (0, 4.6), " Cycle 1 (stretch-in) left out.", first=2); panels("cyclic_stress_strain_conditioned_zoom.png", (0, 25), (0, 1.5), " Cycle 1 left out, cut at 1.5 MPa.", first=2)
MET = [("E_MPa", "cyclic modulus, 100-300 mN (MPa)", True), ("loss", "energy lost per cycle (fraction)", False), ("peak_strain_pct", "strain at 300 mN, from 0 force (%)", True), ("residual_pct", "slack growth: shift of the 0-force point (% of L0)", False)]
fig, ax = plt.subplots(4, 5, figsize=(23, 16), sharex=True, sharey="row")
for i, (k, t, lg) in enumerate(MET):
    for j, col in enumerate(COLS):
        a = ax[i, j]
        for row, ls, mk in (("before", "-", "o"), ("after", "--", "s")):
            for pc, g in D[(D.category == col) & (D.row == row)].groupby("piece"):
                a.plot(g.cycle, g[k], ls, marker=mk, ms=3, lw=1.1, mfc=g.color.iloc[0] if row == "before" else "white", color=g.color.iloc[0], label=f"{pc} {row}")
        a.grid(alpha=.3); a.set_yscale("log" if lg else "linear")
        if i == 0: a.set_title(col, fontsize=12); a.legend(fontsize=7, ncol=2)
        if j == 0: a.set_ylabel(t)
        if i == 3: a.set_xlabel("cycle")
fig.suptitle("Cyclic loading, cycle by cycle (solid, filled = before actuation; dashed, hollow = after). Each row shares its y axis.", fontsize=12); fig.tight_layout(rect=(0, 0, 1, .98)); fig.savefig(O / "cyclic_per_cycle.png", dpi=90); plt.close(fig)
M = D[D.cycle >= 2].groupby(["category", "row", "piece"]).tail(1); print(M.groupby(["category", "row"])[["E_MPa", "loss", "peak_strain_pct", "residual_pct"]].agg(["mean", "std", "count"]).round(2).to_string())
print(M[["category", "row", "piece", "cycle", "E_MPa", "loss", "peak_strain_pct", "taut_mm", "residual_pct", "min_mN"]].round(2).to_string(index=False))
