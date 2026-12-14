"""Two-muscle cell, 12.05.26: two PPy-tissue pieces as working and counter electrode (no metal CE), WE on the Aurora lever
(WE 3.3 L x 2.8 W x 0.099 T mm, Yitong 2026-12-09), the usual marathon protocol in FORCE then LENGTH mode, +/-1 V.
Marathon registry id `two_muscle` (11.03.26_BIG_DATA_MARATHON/code/samples.py); per-run outputs in results/two_muscle/.  Plus the two quail-wing
CVs of the same morning (bicep / tricep as WE and CE in situ, 11.28.26_quail_wing_experiments/electrical_signals/12.05.26-*-quail-wing.csv,
+/-1 V, 2 scans each; rate not in the export, 5 mV/s inferred from 1 mV steps and the 28 min between the files).

Outputs (paper_figures/two_muscle/):
  two_muscle_sw_traces.*     rows = hold time, columns = strain (LENGTH run) | stress (FORCE run); raw lever signal after the per-cycle chord, zeroed at
                             each +1 V step (same treatment and shading as supplement_sw/sw_traces_*); thin grey band = ALONG group mean +- SD for scale
  two_muscle_sw_cycle_mean.* cycle-averaged waveform per hold (all cycles of the block), two-muscle vs ALONG / AGAINST group means
  two_muscle_sw_swing.*      swing per cycle vs hold time (log-log), strain and stress, against the four comparison groups (mean +- SD across pieces)
  two_muscle_cv.*            strain / stress / j / Q vs E at 5-200 mV/s (as supplement_cv/piece_*), j and Q per WE volume
  two_muscle_cv_strain_stress.*, two_muscle_cv_j_Q.*  the same CVs split into a mechanics and an electrical figure (Yitong 2026-12-10)
  two_muscle_sw_block_mean.* square waves in the supplement_sw/sw_block_mean style: ALONG block mean +- SD vs the two-muscle cell, strain | stress
  two_muscle_sw_square.*     compact 4 x 4 version: strain (rows 1-2) and stress (rows 3-4) traces per hold + swing-vs-hold curve in the 8th slot
  two_muscle_sw_swing_curves.* swing vs hold time as curves (sw_swing_vs_hold style): each ALONG piece a blue line, two-muscle cell purple
  two_muscle_sw_boxes.*      per-cycle swing boxes (as supplement_sw/sw_boxes_stacked), ALONG vs two-muscle cell; two_muscle_swing_per_cycle.csv
  quail_wing_cv_bicep_tricep.* the two in-situ quail-wing CVs (scan 1 thin, scan 2 thick)
  two_muscle_swing_table.csv
Run: /opt/miniconda3/bin/python paper_figures/two_muscle/two_muscle.py"""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd, matplotlib, matplotlib.ticker
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; ROOT = OUT.parents[1]; SRC = ROOT / "11.03.26_BIG_DATA_MARATHON/results"
sys.path.insert(0, str(OUT.parent)); from piece_set import GROUPS, GCOL, uses
sys.path.insert(0, str(ROOT / "11.03.26_BIG_DATA_MARATHON/code")); from marathon_pipeline import load_pot
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 5.5, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "lines.linewidth": 0.7, "axes.grid": False, "axes.spines.top": True, "axes.spines.right": True, "axes.edgecolor": "black", "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
TM = "#7b5cd6"; HOLDS = [5, 10, 20, 50, 100, 200, 1500]; UNIT = {"strain": "Strain (%)", "stress": "Stress (kPa)"}; MODE = {"strain": "LENGTH", "stress": "FORCE"}


def traces(s, q):
    r = pickle.load(open(SRC / s / f"{MODE[q]}_res.pkl", "rb")); sw = r["swing"]; nm = float(r["meta"]["norm"]); out = {}
    if not len(sw): return out, sw
    blocks = {b["k"]: b for b in r["blocks"] if b["kind"] == "MA"}
    for h in HOLDS:
        row = sw[np.isclose(sw.half_s, h, rtol=0.02)]
        if len(row): k = int(row.block.iloc[0]); c = r["closed"][k]; out[h] = dict(t=c["t"], y=c["ypw_u"] * nm, edges=blocks[k]["edges"], sign=blocks[k]["sign"])
    return out, sw


def cycles(d, h, NG=240):
    grid = np.linspace(0, 2 * h, NG); cyc = []
    for e, sg in zip(d["edges"], d["sign"]):
        if sg < 0: continue
        m = (d["t"] >= e - 1e-6) & (d["t"] <= e + 2 * h + 1e-6)
        if m.sum() >= 8 and d["t"][m][-1] - e >= 1.9 * h: cyc.append(np.interp(grid, d["t"][m] - e, d["y"][m]))
    return grid, np.array(cyc)


TMD = {q: traces("two_muscle", q) for q in UNIT}
REF = {q: {g: [traces(s, q)[0] for s in ss if uses(s, MODE[q])] for g, ss in GROUPS.items()} for q in UNIT}
rows = []
for q in UNIT:
    sw = TMD[q][1]
    for _, r in sw.iterrows():
        rows.append(dict(quantity=q, half_s=r.half_s, n_cycles=r.n_cycles, swing=r.swing_cycle_norm, swing_sd=r.swing_cycle_sd * float(pickle.load(open(SRC / "two_muscle" / f"{MODE[q]}_res.pkl", "rb"))["meta"]["norm"])))
TAB = pd.DataFrame(rows); TAB.round(5).to_csv(OUT / "two_muscle_swing_table.csv", index=False); print(TAB.round(4).to_string(index=False))

# ---- 1. traces: rows = hold, columns = strain | stress; grey band = ALONG mean +- SD on the block time axis
fig = plt.figure(figsize=(4.4, 8.6)); W, H = fig.get_size_inches(); nR = len(HOLDS)
for c_, q in enumerate(UNIT):
    for r_, h in enumerate(HOLDS):
        a = fig.add_axes([(0.62 + 2.0 * c_) / W, (0.42 + 1.17 * (nR - 1 - r_)) / H, 1.6 / W, 0.95 / H]); d = TMD[q][0].get(h)
        if d is None: continue
        for e, sg in zip(d["edges"], d["sign"]): a.axvspan(e, e + h, color="white" if sg > 0 else "#ececec", lw=0, zorder=0)
        tmax = d["edges"][-1] + h; grid = np.linspace(0, tmax, 600)
        P = np.array([np.interp(grid, x[h]["t"], x[h]["y"], left=np.nan, right=np.nan) for x in REF[q]["ALONG"] if h in x])
        mu, sd = np.nanmean(P, 0), np.nanstd(P, 0, ddof=1)
        a.fill_between(grid, mu - sd, mu + sd, color=GCOL["ALONG"], alpha=0.15, lw=0, zorder=1, label="ALONG mean ± SD" if r_ == 0 else None)
        a.plot(grid, mu, color=GCOL["ALONG"], lw=0.5, alpha=0.6, zorder=1)
        a.plot(d["t"], d["y"], color=TM, lw=0.7, zorder=3, label="two-muscle cell" if r_ == 0 else None)
        a.set_xlim(0, tmax); a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=3, prune="upper")); a.locator_params(axis="y", nbins=4)
        a.set_ylabel(f"{h:g} s holds\n{UNIT[q]}" if c_ == 0 else UNIT[q])
        if r_ == 0: a.set_title(q.capitalize(), pad=3)
        if r_ == nR - 1: a.set_xlabel("Time in block (s)")
h_, l_ = fig.axes[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.985))
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"two_muscle_sw_traces.{e}", bbox_inches="tight")
plt.close(fig)

# ---- 2. cycle-averaged waveform: two-muscle (mean +- SD over its cycles) vs ALONG / AGAINST group means (+- SD across pieces)
fig = plt.figure(figsize=(4.4, 8.6))
for c_, q in enumerate(UNIT):
    for r_, h in enumerate(HOLDS):
        a = fig.add_axes([(0.62 + 2.0 * c_) / W, (0.42 + 1.17 * (nR - 1 - r_)) / H, 1.6 / W, 0.95 / H]); a.axvspan(h, 2 * h, color="#ececec", lw=0, zorder=0)
        for g in ("ALONG", "AGAINST"):
            Pm = [cycles(x[h], h)[1].mean(0) for x in REF[q][g] if h in x and len(cycles(x[h], h)[1])]
            if not Pm: continue
            grid = np.linspace(0, 2 * h, 240); Pm = np.array(Pm); mu = Pm.mean(0)
            a.plot(grid, mu, color=GCOL[g], lw=0.8, zorder=2, label=f"{g} (n = {len(Pm)})" if r_ == 0 and c_ == 0 else None)
            if len(Pm) > 1: sd = Pm.std(0, ddof=1); a.fill_between(grid, mu - sd, mu + sd, color=GCOL[g], alpha=0.15, lw=0, zorder=1)
        d = TMD[q][0].get(h)
        if d is not None:
            grid, C = cycles(d, h)
            if len(C):
                a.plot(grid, C.mean(0), color=TM, lw=1.0, zorder=3, label="two-muscle cell" if r_ == 0 and c_ == 0 else None)
                if len(C) > 1: a.fill_between(grid, C.mean(0) - C.std(0, ddof=1), C.mean(0) + C.std(0, ddof=1), color=TM, alpha=0.2, lw=0, zorder=2)
        a.set_xlim(0, 2 * h); a.set_xticks([0, h, 2 * h]); a.locator_params(axis="y", nbins=4); a.set_ylabel(f"{h:g} s holds\n{UNIT[q]}" if c_ == 0 else UNIT[q])
        if r_ == 0: a.set_title(q.capitalize(), pad=3)
        if r_ == nR - 1: a.set_xlabel("Time in cycle (s)")
h_, l_ = fig.axes[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.985))
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"two_muscle_sw_cycle_mean.{e}", bbox_inches="tight")
plt.close(fig)

# ---- 3. swing vs hold, log-log: groups mean +- SD across pieces, two-muscle with cycle SD
SWT = pd.read_csv(OUT.parent / "supplement_sw/sw_swing_table.csv")
fig = plt.figure(figsize=(4.75, 1.95)); W2, H2 = fig.get_size_inches()
for i, q in enumerate(UNIT):
    a = fig.add_axes([(0.5 + 1.85 * i) / W2, 0.33 / H2, 1.4 / W2, 1.35 / H2])
    for g in GROUPS:
        d = SWT[(SWT.group == g) & (SWT.quantity == q)].groupby("half_s").swing.agg(["mean", "std"]).reset_index()
        a.errorbar(d.half_s, d["mean"], yerr=d["std"].fillna(0), color=GCOL[g], marker="o", ms=2.2, mec="white", mew=0.3, lw=0.7, elinewidth=0.4, capsize=0, label=g)
    d = TAB[TAB.quantity == q]; a.errorbar(d.half_s, d.swing, yerr=d.swing_sd, color=TM, marker="D", ms=2.4, mec="white", mew=0.3, lw=0.9, elinewidth=0.4, capsize=0, label="two-muscle")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xticks([5, 20, 100, 1500]); a.set_xticklabels(["5", "20", "100", "1500"]); a.minorticks_off()
    a.set_xlabel("Hold time (s)"); a.set_ylabel(f"Swing, {UNIT[q][0].lower() + UNIT[q][1:]}")
    if i: a.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5), handlelength=1.6, labelspacing=0.2)
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"two_muscle_sw_swing.{e}")
plt.close(fig)

# ---- 4. CV four-panel (re-uses supplement_cv/cv_four_panel.py's loader and drawing for one extra piece)
src = (OUT.parent / "supplement_cv/cv_four_panel.py").read_text()
ns = {"__file__": str(OUT.parent / "supplement_cv/cv_four_panel.py"), "__name__": "cvfp"}
exec(src[:src.index("D, NET = {}, []")], ns)
ns["NAME"] = {"two_muscle": "two-muscle cell"}; ns["uses"] = lambda s, m: True; ns["J_FROM_FORCE"] = set(); ns["OUT"] = OUT
exec(src[src.index("D, NET = {}, []"):src.index("DELTA = {q:")], ns); ns["REF"] = 5
exec(src[src.index("BAD = []"):src.index("for s in NAME: four(")], ns)
ns["four"]("two_muscle", "two_muscle_cv", "Two-muscle cell (PPy-tissue WE and CE), WE on the lever")
def cv_pair(qs, name):                                              # Yitong 2026-12-10: mechanics and electrical CVs as separate figures
    fig = plt.figure(figsize=(3.9, 1.8)); W_, H_ = fig.get_size_inches()
    for i, q in enumerate(qs): a = fig.add_axes([(0.45 + 1.62 * i) / W_, 0.33 / H_, 1.25 / W_, 1.25 / H_]); ns["draw"](a, "two_muscle", q)
    ns["cbar"](fig, [3.47 / W_, 0.3 / H_, 0.06 / W_, 1.3 / H_])
    for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"{name}.{e}")
    plt.close(fig)
cv_pair(("strain", "stress"), "two_muscle_cv_strain_stress"); cv_pair(("j", "Q"), "two_muscle_cv_j_Q")

# ---- 5. quail-wing CVs: bicep / tricep as WE
QW = ROOT / "11.28.26_quail_wing_experiments/electrical_signals"
fig = plt.figure(figsize=(2.2, 2.0)); W3, H3 = fig.get_size_inches(); a = fig.add_axes([0.5 / W3, 0.36 / H3, 1.55 / W3, 1.45 / H3])
for fn, lab, c in (("12.05.26-bicep-working-tricep-counter-quail-wing.csv", "bicep WE, tricep CE", "#8c2d04"), ("12.05.26-tricep-working-bicep-counter-quail-wing.csv", "tricep WE, bicep CE", "#e6550d")):
    for b in load_pot(str(QW / fn)):
        a.plot(b["x"], b["i_uA"] / 1000, color=c, lw=0.9 if b["scan"] == 1 else 0.4, alpha=1 if b["scan"] == 1 else 0.5, label=lab if b["scan"] == 1 else None)
a.set_xlim(-1.05, 1.05); a.set_xticks([-1, 0, 1]); a.set_xlabel("E (V)"); a.set_ylabel("Current (mA)"); a.axhline(0, color="0.7", lw=0.4, zorder=0)
a.legend(frameon=False, loc="upper left", handlelength=1.4, labelspacing=0.2); a.set_title("Quail wing, 5 mV s$^{-1}$ (inferred)", pad=3)
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"quail_wing_cv_bicep_tricep.{e}")
plt.close(fig)


# ---- 6. square-wave package in the supplement_sw style (Yitong 2026-12-10)
# (a) two_muscle_sw_block_mean.*: rows = hold time, columns = strain | stress; ALONG group block mean +- SD (as sw_block_mean_*) and the
#     two-muscle cell's block trace; grey = -1 V holds.  Same panel size, pitch and averaging as supplement_sw/sw_block_mean_*.
nR = len(HOLDS); fig = plt.figure(figsize=(5.75, 8.6)); W, H = fig.get_size_inches()
for c_, q in enumerate(UNIT):
    for r_, h in enumerate(HOLDS):
        d = TMD[q][0].get(h); a = fig.add_axes([(0.62 + 2.95 * c_) / W, (0.42 + 1.17 * (nR - 1 - r_)) / H, 2.45 / W, 0.95 / H])
        for e, sg in zip(d["edges"], d["sign"]):
            if sg < 0: a.axvspan(e, e + h, color="#ececec", lw=0, zorder=0)
        tmax = d["edges"][-1] + h; grid = np.linspace(0, tmax, 600)
        P = np.array([np.interp(grid, x[h]["t"], x[h]["y"], left=np.nan, right=np.nan) for x in REF[q]["ALONG"] if h in x]); mu, sd = np.nanmean(P, 0), np.nanstd(P, 0, ddof=1)
        a.fill_between(grid, mu - sd, mu + sd, color=GCOL["ALONG"], alpha=0.2, lw=0, zorder=2); a.plot(grid, mu, color=GCOL["ALONG"], lw=0.9, zorder=3, label=f"ALONG (n = {len(P)})")
        a.plot(d["t"], d["y"], color=TM, lw=0.9, zorder=4, label="Two-muscle cell")
        a.set_xlim(0, tmax); a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, prune="upper")); a.locator_params(axis="y", nbins=4)
        a.set_ylabel(f"{h:g} s holds\n{UNIT[q]}" if c_ == 0 else UNIT[q])
        if r_ == 0: a.set_title(q.capitalize(), pad=3)
        if r_ == nR - 1: a.set_xlabel("Time in block (s)")
hl = fig.axes[0].get_legend_handles_labels(); fig.legend(*hl, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.985), handlelength=1.6)
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"two_muscle_sw_block_mean.{e}", bbox_inches="tight")
plt.close(fig)

# (b) two_muscle_sw_boxes.*: per-cycle swing (max - min inside each cycle), strain and stress stacked, as supplement_sw/sw_boxes_stacked:
#     box = 25-75 %, whiskers 5-95 %, line = median, ALONG = cycles of all three pieces pooled (dots = piece means); two-muscle = its cycles.
SWC = pd.read_csv(OUT.parent / "supplement_sw/sw_swing_per_cycle.csv"); SWC = SWC[SWC.group == "ALONG"]
TMC = pd.DataFrame([dict(quantity=q, half_s=h, cycle=k + 1, swing=np.ptp(y)) for q in UNIT for h, d in TMD[q][0].items() for k, y in enumerate(cycles(d, h)[1])])
TMC.round(5).to_csv(OUT / "two_muscle_swing_per_cycle.csv", index=False)
def box(a, x, v, c, dots=None):
    p = np.percentile(v, [5, 25, 50, 75, 95])
    a.add_patch(plt.Rectangle((x - 0.13, p[1]), 0.26, max(p[3] - p[1], 1e-9), facecolor=c, alpha=0.25, edgecolor=c, lw=0.5, zorder=2))
    a.plot([x - 0.13, x + 0.13], [p[2]] * 2, color=c, lw=1.0, zorder=3); a.plot([x, x], [p[0], p[1]], color=c, lw=0.5); a.plot([x, x], [p[3], p[4]], color=c, lw=0.5)
    if dots is not None: a.plot([x] * len(dots), dots, "o", ms=1.8, mfc="white", mec=c, mew=0.5, zorder=4)
fig = plt.figure(figsize=(3.4, 3.4)); W, H = fig.get_size_inches(); axs = []
for i_, (q, lab) in enumerate((("strain", "Strain swing (%)"), ("stress", "Stress swing (kPa)"))):
    a = fig.add_axes([0.62 / W, (0.42 + 1.42 * (1 - i_)) / H, 2.65 / W, 1.25 / H], sharex=axs[0] if axs else None); axs.append(a)
    for j, h in enumerate(HOLDS):
        v = SWC[(SWC.quantity == q) & (SWC.half_s == h)]
        if len(v): box(a, j - 0.18, v.swing.values, GCOL["ALONG"], v.groupby("piece").swing.mean().values)
        v = TMC[(TMC.quantity == q) & (TMC.half_s == h)].swing.values
        if len(v): box(a, j + 0.18, v, TM, v if len(v) <= 3 else None)
    a.set_yscale("log"); a.minorticks_off(); a.tick_params(axis="x", which="both", top=False); a.set_ylabel(lab)
    if i_ == 0: plt.setp(a.get_xticklabels(), visible=False)
axs[-1].set_xticks(range(len(HOLDS))); axs[-1].set_xticklabels([f"{h:g}" for h in HOLDS]); axs[-1].set_xlim(-0.6, len(HOLDS) - 0.4); axs[-1].set_xlabel("Hold time (s)")
h_ = [plt.Rectangle((0, 0), 1, 1, facecolor=c, alpha=0.25, edgecolor=c, lw=0.5) for c in (GCOL["ALONG"], TM)]
fig.legend(h_, ["ALONG", "Two-muscle cell"], loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.0), handlelength=1.2)
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"two_muscle_sw_boxes.{e}")
plt.close(fig)

# (c) two_muscle_sw_swing_curves.*: swing per cycle vs hold time as curves, in the style of supplement_sw/sw_swing_vs_hold (Yitong 2026-12-10:
#     curves, not boxes). ALONG pieces as separate blue lines (line style per piece, not named), two-muscle cell in purple; mean of the cycles per hold.
SWT_ = pd.read_csv(OUT.parent / "supplement_sw/sw_swing_table.csv"); LS_ = ["-", "--", ":", "-."]
fig = plt.figure(figsize=(4.75, 1.95)); W, H = fig.get_size_inches()
for i, q in enumerate(UNIT):
    a = fig.add_axes([(0.5 + 1.85 * i) / W, 0.33 / H, 1.4 / W, 1.35 / H])
    for j, pc in enumerate(sorted(SWT_[(SWT_.group == "ALONG") & (SWT_.quantity == q)].piece.unique())):
        d = SWT_[(SWT_.piece == pc) & (SWT_.quantity == q)].sort_values("half_s")
        a.plot(d.half_s, d.swing, color=GCOL["ALONG"], ls=LS_[j], marker="o", ms=2.2, mec="white", mew=0.3, lw=0.8)
    d = TMC[TMC.quantity == q].groupby("half_s").swing.mean()
    a.plot(d.index, d.values, color=TM, marker="D", ms=2.4, mec="white", mew=0.3, lw=1.0)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xticks([5, 20, 100, 1500]); a.set_xticklabels(["5", "20", "100", "1500"]); a.minorticks_off()
    a.set_xlabel("Hold time (s)"); a.set_ylabel(f"Swing, {UNIT[q][0].lower() + UNIT[q][1:]}")
    if i: a.legend([matplotlib.lines.Line2D([], [], color=GCOL["ALONG"], marker="o", ms=2.2, mec="white", mew=0.3), matplotlib.lines.Line2D([], [], color=TM, marker="D", ms=2.4, mec="white", mew=0.3)],
                   ["ALONG", "Two-muscle cell"], frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5), handlelength=1.6, labelspacing=0.2)
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"two_muscle_sw_swing_curves.{e}")
plt.close(fig)

# (d) two_muscle_sw_square.*: the trace figure in a square-ish 4 x 4 grid (Yitong 2026-12-10). Rows 1-2 = strain, rows 3-4 = stress;
#     panels = hold times 5..1500 s (ALONG mean +- SD band, two-muscle trace, grey = -1 V holds); the 8th slot of each block = swing vs hold curve.
fig = plt.figure(figsize=(7.0, 6.3)); W, H = fig.get_size_inches()
PW, PH, X0, DX, Y0, DY, GAP = 1.3, 0.95, 0.62, 1.62, 0.42, 1.33, 0.35
for b_, q in enumerate(UNIT):
    for k, h in enumerate(HOLDS + ["swing"]):
        r, c = divmod(k, 4); row = 3 - (2 * b_ + r)                                   # rows from the bottom
        a = fig.add_axes([(X0 + DX * c) / W, (Y0 + DY * row + (GAP if b_ == 0 else 0)) / H, PW / W, PH / H])
        if h == "swing":
            for j, pc in enumerate(sorted(SWT_[(SWT_.group == "ALONG") & (SWT_.quantity == q)].piece.unique())):
                d = SWT_[(SWT_.piece == pc) & (SWT_.quantity == q)].sort_values("half_s")
                a.plot(d.half_s, d.swing, color=GCOL["ALONG"], ls="-", marker="o", ms=1.8, mec="white", mew=0.3, lw=0.7)
            d = TMC[TMC.quantity == q].groupby("half_s").swing.mean(); a.plot(d.index, d.values, color=TM, marker="D", ms=2.0, mec="white", mew=0.3, lw=0.9)
            a.set_xscale("log"); a.set_yscale("log"); a.set_xticks([5, 20, 100, 1500]); a.set_xticklabels(["5", "20", "100", "1500"]); a.minorticks_off()
            a.set_title("Swing per cycle", pad=2, fontsize=6.5); a.set_xlabel("Hold time (s)"); a.set_ylabel(UNIT[q]); continue
        d = TMD[q][0][h]
        for e, sg in zip(d["edges"], d["sign"]):
            if sg < 0: a.axvspan(e, e + h, color="#ececec", lw=0, zorder=0)
        tmax = d["edges"][-1] + h; grid = np.linspace(0, tmax, 600)
        P = np.array([np.interp(grid, x[h]["t"], x[h]["y"], left=np.nan, right=np.nan) for x in REF[q]["ALONG"] if h in x]); mu, sd = np.nanmean(P, 0), np.nanstd(P, 0, ddof=1)
        a.fill_between(grid, mu - sd, mu + sd, color=GCOL["ALONG"], alpha=0.2, lw=0, zorder=2)
        a.plot(grid, mu, color=GCOL["ALONG"], lw=0.8, zorder=3, label=f"ALONG mean ± SD (n = {len(P)})"); a.plot(d["t"], d["y"], color=TM, lw=0.8, zorder=4, label="Two-muscle cell")
        a.set_xlim(0, tmax); a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=3, prune="upper")); a.locator_params(axis="y", nbins=4)
        a.set_title(f"{h:g} s holds", pad=2, fontsize=6.5)
        if c == 0: a.set_ylabel(UNIT[q])
        if r == 1 or k >= 3: a.set_xlabel("Time (s)")
    fig.text(0.05 / W, (Y0 + DY * (3 - 2 * b_) - DY / 2 + PH / 2 + (GAP if b_ == 0 else 0)) / H, q.capitalize(), rotation=90, va="center", ha="left", fontsize=8, fontweight="bold")
hl = fig.axes[0].get_legend_handles_labels(); fig.legend(*hl, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, (Y0 + DY * 3 + GAP + PH + 0.12) / H), handlelength=1.6)
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"two_muscle_sw_square.{e}", bbox_inches="tight")
plt.close(fig)
