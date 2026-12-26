"""Supplementary square-wave figures for the comparison set in ../piece_set.py: ALONG 2-4, AGAINST 2-4, PPy strain 2/4/5 and stress 4/5/6,
decell 2-4 (PPy 3 left out, poor run; round-1 pieces and decell 1 out as everywhere).  +1 / -1 V steps of 5, 10, 20, 50, 100, 200 and 1500 s per half period.

Data: 11.03.26_BIG_DATA_MARATHON/results/<piece>/{LENGTH,FORCE}_res.pkl (marathon_pipeline v2): the raw (unsmoothed) lever signal of every
square-wave block after the per-cycle chord (straight line between the starts of consecutive +1 V half steps, i.e. creep removed cycle by cycle),
the same trace as results/all_pieces/*_square_wave_traces.png.  Strain from the LENGTH run, stress from the FORCE run (PPy 2 has none).
Outputs (paper_figures/supplement_sw/):
  sw_traces_strain.*, sw_traces_stress.*   rows = half period, columns = group; ONE y range per row (all groups); shading = +1 V (white) / -1 V (grey);
                                            every trace is zeroed at the start of each +1 V half step (per-cycle chord), so stress reads NEGATIVE while
                                            the film relaxes at +1 V and returns to 0 at -1 V
  sw_traces_{strain,stress}_overlay.*       every group overlaid in one column
  sw_cycle_mean_{strain,stress}.*          cycle-averaged waveform per group: mean of the pieces +- SD across pieces (grey = -1 V half)
  sw_cycle_mean_*_ppyscaled.*              the same with PPy drawn x0.2 (strain) / x0.1 (stress), factor in the legend
  sw_cycle_mean_*_peaknorm.*               each group divided by the peak of its own mean (shape comparison; amplitudes in sw_swing_vs_hold); decell left out
  sw_block_mean_{strain,stress}[_ppyscaled].*  every cycle of each block (as sw_traces), group mean +- SD across pieces
  sw_block_mean_{strain,stress}_split.*     tissue groups | PPy film in two columns, each its own y axis (no rescaling)
  sw_block_mean_stress_inset.*              every group at true scale; inset zooms on ALONG and AGAINST (box on the main axes marks the zoom)
  sw_block_mean_{strain,stress}_inset_ppy.* trial: tissue groups at true scale; inset (half width) = all four groups incl. the PPy film
  sw_swing_boxes.*                          per-cycle swing, box per group per half period (cycles of all pieces pooled; dots = piece means)
  sw_current_charge_boxes.*                 per-cycle current delta (mA) and cathodic charge per -1 V hold (mC), not normalised
  sw_boxes_stacked.*                        strain swing, stress swing, current delta, charge per hold stacked vertically (shared hold-time axis)
  sw_swing_vs_hold.*                        swing per cycle (mean over the block's cycles) vs half period, one line per piece, log-log
  sw_swing_table.csv
Run: /opt/miniconda3/bin/python paper_figures/supplement_sw/square_waves.py"""
from pathlib import Path
import pickle, numpy as np, pandas as pd, matplotlib, matplotlib.ticker
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; SRC = OUT.parents[1] / "11.03.26_BIG_DATA_MARATHON/results"
import sys; sys.path.insert(0, str(OUT.parent)); from piece_set import GROUPS, GCOL, uses    # piece set shared with supplement_cv (2026-12-09)
LS = ["-", "-", "-", "-"]   # all solid (Yitong 2026-12-02); was ["-", (0, (3, 1.3)), (0, (1, 1))] to tell pieces apart
HOLDS = [5, 10, 20, 50, 100, 200, 1500]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 5.5, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "lines.linewidth": 0.7, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})
NAME = {s: f"{g} {s.split('_')[-1]}" for g, ss in GROUPS.items() for s in ss}
D, rows = {}, []
for g, ss in GROUPS.items():
    for s in ss:
        for mode, q in (("LENGTH", "strain"), ("FORCE", "stress")):
            if not uses(s, mode): continue                                        # PPy 6: stress only (piece_set.py)
            p = SRC / s / f"{mode}_res.pkl"; r = pickle.load(open(p, "rb")); sw = r["swing"]
            if not len(sw): continue                                              # PPy 2 FORCE: aborted run, no square waves
            nm = float(r["meta"]["norm"]); blocks = {b["k"]: b for b in r["blocks"] if b["kind"] == "MA"}
            for h in HOLDS:
                row = sw[np.isclose(sw.half_s, h, rtol=0.02)]
                if not len(row): continue
                k = int(row.block.iloc[0]); c = r["closed"][k]; b = blocks[k]
                D[(s, q, h)] = dict(t=c["t"], y=c["ypw_u"] * nm, edges=b["edges"], sign=b["sign"])
                rows.append(dict(group=g, piece=NAME[s], quantity=q, half_s=h, n_cycles=int(row.n_cycles.iloc[0]), swing=row.swing_cycle_norm.iloc[0], swing_sd=row.swing_cycle_sd.iloc[0] * nm,
                                 unit=r["meta"]["unit_norm"]))
T = pd.DataFrame(rows); T.round(5).to_csv(OUT / "sw_swing_table.csv", index=False)
UNIT = {"strain": "Strain (%)", "stress": "Stress (kPa)"}

LINTHRESH = 1.0     # kPa: linear within +-1 kPa, log beyond (stress traces cross zero, so a plain log axis is impossible)
for q, ylog in (("strain", False), ("stress", False)):   # symlog stress version dropped (Yitong: log is hard to read)
    fig = plt.figure(figsize=(6.6, 8.6)); W, H = fig.get_size_inches(); nR = len(HOLDS)
    for r_, h in enumerate(HOLDS):
        ys = np.concatenate([D[(s, q, h)]["y"] for s in NAME if (s, q, h) in D]); pad = 0.06 * np.ptp(ys); YL = (ys.min() - pad, ys.max() + pad)
        for c_, (g, ss) in enumerate(GROUPS.items()):
            a = fig.add_axes([(0.55 + 1.53 * c_) / W, (0.42 + 1.17 * (nR - 1 - r_)) / H, 1.38 / W, 0.95 / H]); shaded = False
            for i, s in enumerate(ss):
                if (s, q, h) not in D: continue
                d = D[(s, q, h)]
                if not shaded:
                    for e, sg in zip(d["edges"], d["sign"]): a.axvspan(e, e + h, color="white" if sg > 0 else "#ececec", lw=0, zorder=0)
                    shaded = True
                a.plot(d["t"], d["y"], color=GCOL[g], ls=LS[i], zorder=2)
            if not shaded: a.text(0.5, 0.5, "no FORCE run", transform=a.transAxes, ha="center", va="center", color="0.5", fontsize=6)
            a.set_ylim(*YL)
            if ylog: a.set_yscale("symlog", linthresh=LINTHRESH); a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            a.set_xlim(0, 2 * h * max((T[(T.half_s == h) & (T.quantity == q)].n_cycles.max()), 1)); a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=3, prune="upper")); (None if ylog else a.locator_params(axis="y", nbins=4))
            if c_: plt.setp(a.get_yticklabels(), visible=False)
            else: a.set_ylabel(f"{h:g} s holds\n{UNIT[q]}")
            if r_ == 0: a.set_title(g, pad=3)                                  # no piece legend (figure rule): column title = group
            if r_ == nR - 1: a.set_xlabel("Time in block (s)")
    for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"sw_traces_{q}{'_symlog' if ylog else ''}.{e}")
    plt.close(fig)

# all groups overlaid: one column, rows = half period; colour = group, line style = piece within the group
for q in ("strain", "stress"):
    fig = plt.figure(figsize=(3.3, 8.6)); W, H = fig.get_size_inches(); nR = len(HOLDS)
    for r_, h in enumerate(HOLDS):
        a = fig.add_axes([0.62 / W, (0.42 + 1.17 * (nR - 1 - r_)) / H, 2.45 / W, 0.95 / H]); shaded = False
        for g, ss in GROUPS.items():
            first = True
            for i, s in enumerate(ss):
                if (s, q, h) not in D: continue
                d = D[(s, q, h)]
                if not shaded:
                    for e, sg in zip(d["edges"], d["sign"]): a.axvspan(e, e + h, color="white" if sg > 0 else "#ececec", lw=0, zorder=0)
                    shaded = True
                a.plot(d["t"], d["y"], color=GCOL[g], ls=LS[i], label=g if first else None, zorder=2); first = False
        a.set_xlim(0, 2 * h * T[(T.half_s == h) & (T.quantity == q)].n_cycles.max()); a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, prune="upper")); a.locator_params(axis="y", nbins=4)
        a.set_ylabel(f"{h:g} s holds\n{UNIT[q]}")
        if r_ == 0: a.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.05), handlelength=2.2, labelspacing=0.2)
        if r_ == nR - 1: a.set_xlabel("Time in block (s)")
    for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"sw_traces_{q}_overlay.{e}", bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------------- alternative views
# per cycle: cut each block at its +1 V edges into cycles of 2h, resample every cycle on 0..2h
NG = 240; CYC = {}
for (s_, q, h), d in D.items():
    starts = [e for e, sg in zip(d["edges"], d["sign"]) if sg > 0]; grid = np.linspace(0, 2 * h, NG); cyc = []
    for e in starts:
        m = (d["t"] >= e - 1e-6) & (d["t"] <= e + 2 * h + 1e-6)
        if m.sum() < 8 or d["t"][m][-1] - e < 1.9 * h: continue
        cyc.append(np.interp(grid, d["t"][m] - e, d["y"][m]))
    CYC[(s_, q, h)] = np.array(cyc)
# (a) cycle-averaged waveform: each piece's cycles averaged, then group mean +- SD across pieces (n = 2-3; PPy stress n = 1, no band)
PPY_SCALE = {"strain": 0.2, "stress": 0.1}     # PPy drawn at this fraction in the "_scaled" version so the tissue curves are readable
for q, mode in [(q, m) for q in ("strain", "stress") for m in ("", "_ppyscaled", "_peaknorm")]:
    fig = plt.figure(figsize=(3.3, 8.6)); W, H = fig.get_size_inches(); nR = len(HOLDS)
    for r_, h in enumerate(HOLDS):
        a = fig.add_axes([0.62 / W, (0.42 + 1.17 * (nR - 1 - r_)) / H, 2.45 / W, 0.95 / H]); a.axvspan(h, 2 * h, color="#ececec", lw=0, zorder=0)
        grid = np.linspace(0, 2 * h, NG)
        for g, ss in GROUPS.items():
            P = np.array([CYC[(s_, q, h)].mean(0) for s_ in ss if (s_, q, h) in CYC and len(CYC[(s_, q, h)])])
            if not len(P) or (mode == "_peaknorm" and g == "Decell"): continue          # decell has no waveform to normalise: its own peak is noise
            k = PPY_SCALE[q] if (mode == "_ppyscaled" and g == "PPy") else 1.0
            if mode == "_peaknorm": k = 1.0 / np.abs(P.mean(0)).max()                     # each group's mean scaled to its own peak (shape only)
            mu = P.mean(0) * k; lab = f"{g} (n = {len(P)})" + (f", ×{PPY_SCALE[q]:g}" if k != 1 and mode == "_ppyscaled" else "")
            a.plot(grid, mu, color=GCOL[g], lw=1.0, label=lab, zorder=3)
            if len(P) > 1: sd = P.std(0, ddof=1) * k; a.fill_between(grid, mu - sd, mu + sd, color=GCOL[g], alpha=0.2, lw=0, zorder=2)
        a.set_xlim(0, 2 * h); a.set_xticks([0, h, 2 * h]); a.locator_params(axis="y", nbins=4); a.set_ylabel(f"{h:g} s holds\n" + (f"{UNIT[q].split(' (')[0]} / own peak" if mode == "_peaknorm" else UNIT[q]))
        if r_ == 0: a.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.05), handlelength=1.6, labelspacing=0.2)
        if r_ == nR - 1: a.set_xlabel("Time in cycle (s)")
    for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"sw_cycle_mean_{q}{mode}.{e}", bbox_inches="tight")
    plt.close(fig)
# (a2) whole blocks (every cycle, as in sw_traces_*) as group mean +- SD across pieces on the block time axis; plain and PPy-scaled
for q, mode in [(q, m) for q in ("strain", "stress") for m in ("", "_ppyscaled")]:
    fig = plt.figure(figsize=(3.3, 8.6)); W, H = fig.get_size_inches(); nR = len(HOLDS)
    for r_, h in enumerate(HOLDS):
        a = fig.add_axes([0.62 / W, (0.42 + 1.17 * (nR - 1 - r_)) / H, 2.45 / W, 0.95 / H])
        tmax = 2 * h * T[(T.half_s == h) & (T.quantity == q)].n_cycles.max(); grid = np.linspace(0, tmax, 600); shaded = False
        for g, ss in GROUPS.items():
            keys = [(s_, q, h) for s_ in ss if (s_, q, h) in D]
            if not keys: continue
            if not shaded:
                d0 = D[keys[0]]
                for e, sg in zip(d0["edges"], d0["sign"]):
                    if sg < 0: a.axvspan(e, e + h, color="#ececec", lw=0, zorder=0)
                shaded = True
            P = np.array([np.interp(grid, D[k_]["t"], D[k_]["y"], left=np.nan, right=np.nan) for k_ in keys])
            k = PPY_SCALE[q] if (mode == "_ppyscaled" and g == "PPy") else 1.0; mu = np.nanmean(P, 0) * k
            a.plot(grid, mu, color=GCOL[g], lw=0.9, zorder=3, label=f"{g} (n = {len(P)})" + (f", ×{k:g}" if k != 1 else ""))
            if len(P) > 1: sd = np.nanstd(P, 0, ddof=1) * k; a.fill_between(grid, mu - sd, mu + sd, color=GCOL[g], alpha=0.2, lw=0, zorder=2)
        a.set_xlim(0, tmax); a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, prune="upper")); a.locator_params(axis="y", nbins=4); a.set_ylabel(f"{h:g} s holds\n{UNIT[q]}")
        if r_ == 0: a.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.05), handlelength=1.6, labelspacing=0.2)
        if r_ == nR - 1: a.set_xlabel("Time in block (s)")
    for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"sw_block_mean_{q}{mode}.{e}", bbox_inches="tight")
    plt.close(fig)
# (a3) stress without rescaling PPy: (split) tissue groups and the PPy film in two columns, each with its own y axis;
#      (inset) tissue groups at true scale with the PPy film in a small inset at its own true scale
def block_mean(keys, grid):
    P = np.array([np.interp(grid, D[k_]["t"], D[k_]["y"], left=np.nan, right=np.nan) for k_ in keys]); mu = np.nanmean(P, 0)
    return mu, (np.nanstd(P, 0, ddof=1) if len(P) > 1 else None), len(P)
def draw_groups(a, groups, q, h, grid, lw=0.9, label=True):
    for g in groups:
        keys = [(s_, q, h) for s_ in GROUPS[g] if (s_, q, h) in D]
        if not keys: continue
        mu, sd, n = block_mean(keys, grid); a.plot(grid, mu, color=GCOL[g], lw=lw, zorder=3, label=f"{g} (n = {n})" if label else None)
        if sd is not None: a.fill_between(grid, mu - sd, mu + sd, color=GCOL[g], alpha=0.2, lw=0, zorder=2)
def holds_shade(a, q, h):
    d0 = next(D[(s_, q, h)] for s_ in NAME if (s_, q, h) in D)
    for e, sg in zip(d0["edges"], d0["sign"]):
        if sg < 0: a.axvspan(e, e + h, color="#ececec", lw=0, zorder=0)
def volt_trace(a, q, h, label=False, hi=0.84, lo=0.66, xmax=None):
    """Applied potential (programmed +1 / -1 V) as a red step line in the axes headroom (y in axes fraction), behind any inset; no closing vertical."""
    d0 = next(D[(s_, q, h)] for s_ in NAME if (s_, q, h) in D); xs, ys = [], []
    for e, sg in zip(d0["edges"], d0["sign"]):
        if xmax is not None and e >= xmax: break
        lv = hi if sg > 0 else lo; xs += [e, min(e + h, xmax) if xmax is not None else e + h]; ys += [lv, lv]
    a.plot(xs, ys, color="#c0392b", lw=0.7, zorder=1, transform=a.get_xaxis_transform(), solid_joinstyle="miter")
    if label:
        e0 = d0["edges"][0]; sg0 = d0["sign"][0]
        for k, (e, sg) in enumerate(zip(d0["edges"][:2], d0["sign"][:2])):
            a.text(e + 0.15 * h, (hi + 0.025) if sg > 0 else (lo - 0.025), "+1 V" if sg > 0 else "−1 V", color="#c0392b", fontsize=5, ha="left",
                   va="bottom" if sg > 0 else "top", transform=a.get_xaxis_transform())
TISSUE = ["ALONG", "AGAINST", "Decell"]
for q in ("strain", "stress"):
    # split: two columns
    fig = plt.figure(figsize=(5.4, 8.6)); W, H = fig.get_size_inches(); nR = len(HOLDS)
    for r_, h in enumerate(HOLDS):
        tmax = 2 * h * T[(T.half_s == h) & (T.quantity == q)].n_cycles.max(); grid = np.linspace(0, tmax, 600)
        for c_, (groups, ttl) in enumerate(((TISSUE, "Tissue"), (["PPy"], "PPy film"))):
            a = fig.add_axes([(0.62 + 2.45 * c_) / W, (0.42 + 1.17 * (nR - 1 - r_)) / H, 2.0 / W, 0.95 / H]); holds_shade(a, q, h); draw_groups(a, groups, q, h, grid)
            a.set_xlim(0, tmax); a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, prune="upper")); a.locator_params(axis="y", nbins=4)
            if c_ == 0: a.set_ylabel(f"{h:g} s holds\n{UNIT[q]}")
            if r_ == 0: a.set_title(ttl, pad=3); a.legend(frameon=False, loc="lower left", handlelength=1.4, labelspacing=0.15, fontsize=5) if c_ == 0 or q == "strain" else a.legend(frameon=False, loc="lower left", fontsize=5)
            if r_ == nR - 1: a.set_xlabel("Time in block (s)")
    for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"sw_block_mean_{q}_split.{e}", bbox_inches="tight")
    plt.close(fig)
    # flipped trial (Yitong 2026-12-02): main axes = ALONG, AGAINST, decell at true scale; inset (top right, half width) = all four incl. PPy
    fig = plt.figure(figsize=(3.3, 8.6)); W, H = fig.get_size_inches()
    for r_, h in enumerate(HOLDS):
        tmax = 2 * h * T[(T.half_s == h) & (T.quantity == q)].n_cycles.max(); grid = np.linspace(0, tmax, 600)
        a = fig.add_axes([0.62 / W, (0.42 + 1.17 * (nR - 1 - r_)) / H, 2.45 / W, 0.95 / H]); holds_shade(a, q, h); draw_groups(a, TISSUE, q, h, grid)
        draw_groups(a, ["PPy"], q, h, grid[:1])                                        # legend entry only (PPy lives in the inset)
        lo, hi = a.get_ylim(); a.set_ylim(lo, lo + (hi - lo) / 0.50)           # tissue in the lower half, top right free for the inset
        volt_trace(a, q, h, label=(r_ == 0), xmax=0.475 * tmax)   # stops at the inset's left edge                                    # red applied-potential line in the headroom, behind the inset (Yitong 2026-12-16)
        ins = a.inset_axes([0.485, 0.56, 0.495, 0.40]); holds_shade(ins, q, h); draw_groups(ins, ["PPy"] + TISSUE, q, h, grid, lw=0.6, label=False)
        ins.set_xlim(0, tmax); ins.set_xticks([0, tmax / 2, tmax]); ins.set_xticklabels(["0", f"{tmax / 2:g}", f"{tmax:g}"])
        ins.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=2)); ins.tick_params(labelsize=4.5, length=1.5, pad=1, top=False, right=False)
        ins.set_facecolor("white"); [sp.set_linewidth(0.4) for sp in ins.spines.values()]
        a.set_xlim(0, tmax); a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, prune="upper")); a.set_ylabel(f"{h:g} s holds\n{UNIT[q]}")
        yt = matplotlib.ticker.MaxNLocator(nbins=3).tick_values(lo, hi); a.set_yticks([v for v in yt if lo <= v <= hi])
        if r_ == 0: a.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.05), handlelength=1.6, labelspacing=0.2)
        if r_ == nR - 1: a.set_xlabel("Time in block (s)")
    for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"sw_block_mean_{q}_inset_ppy.{e}", bbox_inches="tight")
    plt.close(fig)
    # inset (stress only, Yitong 2026-12-02): main axes = every group at true scale; the inset zooms on ALONG and AGAINST
    if q != "stress": continue
    fig = plt.figure(figsize=(3.3, 8.6)); W, H = fig.get_size_inches()
    for r_, h in enumerate(HOLDS):
        tmax = 2 * h * T[(T.half_s == h) & (T.quantity == q)].n_cycles.max(); grid = np.linspace(0, tmax, 600)
        a = fig.add_axes([0.62 / W, (0.42 + 1.17 * (nR - 1 - r_)) / H, 2.45 / W, 0.95 / H]); holds_shade(a, q, h); draw_groups(a, ["PPy"] + TISSUE, q, h, grid)
        lo, hi = a.get_ylim(); a.set_ylim(lo, lo + (hi - lo) / 0.47)           # data in the lower 47 %, top right free for the zoom box
        ins = a.inset_axes([0.185, 0.59, 0.795, 0.37]); draw_groups(ins, TISSUE, q, h, grid, lw=0.7, label=False)   # top right, 4/5 of the main width; y range set by the tissue groups
        zl = [np.nanmin([np.nanmin(l.get_ydata()) for l in ins.lines]), np.nanmax([np.nanmax(l.get_ydata()) for l in ins.lines])]
        for c in ins.collections: p_ = c.get_paths()[0].vertices[:, 1]; zl = [min(zl[0], p_.min()), max(zl[1], p_.max())]
        pad = 0.08 * (zl[1] - zl[0]); ins.set_ylim(zl[0] - pad, zl[1] + pad); ins.set_xlim(0, tmax); ins.set_xticks([0, tmax / 2, tmax]); ins.set_xticklabels(["0", f"{tmax / 2:g}", f"{tmax:g}"])
        holds_shade(ins, q, h); ins.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=2)); ins.tick_params(labelsize=4.5, length=1.5, pad=1, top=False, right=False)   # 3 x ticks, ~2 y ticks
        ins.set_facecolor("white"); ins.patch.set_alpha(1); [sp.set_linewidth(0.4) for sp in ins.spines.values()]
        a.set_xlim(0, tmax); a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, prune="upper")); a.set_ylabel(f"{h:g} s holds\n{UNIT[q]}")
        yt = matplotlib.ticker.MaxNLocator(nbins=3).tick_values(lo, hi); a.set_yticks([v for v in yt if lo <= v <= hi])          # main ticks only over the data, not the zoom area
        if r_ == 0: a.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.05), handlelength=1.6, labelspacing=0.2)
        if r_ == nR - 1: a.set_xlabel("Time in block (s)")
    for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"sw_block_mean_{q}_inset.{e}", bbox_inches="tight")
    plt.close(fig)

# (b) box plots of the per-cycle swing (max - min inside each cycle): one box per group per half period, cycles of all pieces pooled; dots = piece means
SW = []
for (s_, q, h), c in CYC.items():
    g = next(G for G, ss in GROUPS.items() if s_ in ss)
    for k, y in enumerate(c): SW.append(dict(group=g, piece=NAME[s_], quantity=q, half_s=h, cycle=k + 1, swing=np.ptp(y)))
SW = pd.DataFrame(SW); SW.round(5).to_csv(OUT / "sw_swing_per_cycle.csv", index=False)
fig = plt.figure(figsize=(6.6, 2.1)); W, H = fig.get_size_inches()
for i, q in enumerate(("strain", "stress")):
    a = fig.add_axes([(0.5 + 3.05 * i) / W, 0.33 / H, 2.55 / W, 1.5 / H]); off = {"ALONG": -0.18, "Decell": -0.18, "PPy": 0.18, "AGAINST": 0.18}   # two slots per hold time: ALONG over decell, PPy over AGAINST (their ranges never overlap)
    for j, h in enumerate(HOLDS):
        for g in GROUPS:
            v = SW[(SW.quantity == q) & (SW.half_s == h) & (SW.group == g)]
            if not len(v): continue
            x = j + off[g]; lv = np.log10(v.swing.clip(lower=1e-6)); p = np.percentile(lv, [5, 25, 50, 75, 95])
            a.add_patch(plt.Rectangle((x - 0.13, 10 ** p[1]), 0.26, 10 ** p[3] - 10 ** p[1], facecolor=GCOL[g], alpha=0.25, edgecolor=GCOL[g], lw=0.5, zorder=2))
            a.plot([x - 0.13, x + 0.13], [10 ** p[2]] * 2, color=GCOL[g], lw=1.0, zorder=3); a.plot([x, x], [10 ** p[0], 10 ** p[1]], color=GCOL[g], lw=0.5); a.plot([x, x], [10 ** p[3], 10 ** p[4]], color=GCOL[g], lw=0.5)
            pm = v.groupby("piece").swing.mean(); a.plot([x] * len(pm), pm, "o", ms=1.8, mfc="white", mec=GCOL[g], mew=0.5, zorder=4)
    a.set_yscale("log"); a.set_xticks(range(len(HOLDS))); a.set_xticklabels([f"{h:g}" for h in HOLDS]); a.set_xlim(-0.6, len(HOLDS) - 0.4); a.minorticks_off(); a.tick_params(axis="x", which="both", top=False)
    a.set_xlabel("Hold time (s)"); a.set_ylabel(f"Swing per cycle, {UNIT[q][0].lower() + UNIT[q][1:]}")
h_ = [plt.Rectangle((0, 0), 1, 1, facecolor=GCOL[g], alpha=0.25, edgecolor=GCOL[g], lw=0.5) for g in GROUPS]
fig.legend(h_, list(GROUPS), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.2)
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"sw_swing_boxes.{e}")
plt.close(fig)
print(SW.groupby(["quantity", "group", "half_s"]).swing.agg(["size", "median"]).unstack("half_s").round(3).to_string())

# (c) electrical side of the square waves, per cycle, NOT normalised (Yitong 2026-12-03): current delta (max - min of i inside the cycle, mA) and
#     cathodic charge per -1 V hold (|integral of i| over the hold, mC).  Current from the LENGTH run (AGAINST 2: FORCE run, its LENGTH run
#     has no export).  The current delta is set by the switching spikes, so it depends on the logging interval (0.01 s up to 200 s holds,
#     0.5 s at 1500 s): compare groups within a hold time, not across hold times.
EL = []
for g, ss in GROUPS.items():
    for s_ in ss:
        if not uses(s_, "LENGTH"): continue                                   # current from the LENGTH runs of the strain set only
        r = pickle.load(open(SRC / s_ / f"{'FORCE' if s_ == 'against_2' else 'LENGTH'}_res.pkl", "rb"))
        for b in r["blocks"]:
            if b["kind"] != "MA": continue
            h = next((x for x in HOLDS if abs(b["half_s"] - x) <= 0.02 * x), None)
            if h is None: continue
            t, i = b["x"], b["i_uA"] / 1000.0; dt = float(np.median(np.diff(t)))
            for k in range(int(round(b["ncycles"]))):
                m = (t >= 2 * h * k) & (t < 2 * h * (k + 1)); mn = (t >= 2 * h * k + h) & (t < 2 * h * (k + 1))
                if m.sum() < 4 or mn.sum() < 2: continue
                EL.append(dict(group=g, piece=NAME[s_], half_s=h, cycle=k + 1, dt_s=dt, current_delta_mA=np.ptp(i[m]), charge_neg_mC=abs(np.trapezoid(i[mn], t[mn]))))
EL = pd.DataFrame(EL); EL.round(5).to_csv(OUT / "sw_current_charge_per_cycle.csv", index=False)
OFF3 = {"ALONG": -0.27, "Decell": -0.27, "AGAINST": 0.0, "PPy": 0.27}
fig = plt.figure(figsize=(6.6, 2.1)); W, H = fig.get_size_inches()
for i_, (col, lab) in enumerate((("current_delta_mA", "Current $\\Delta$ per cycle (mA)"), ("charge_neg_mC", "Charge per $-$1 V hold (mC)"))):
    a = fig.add_axes([(0.5 + 3.05 * i_) / W, 0.33 / H, 2.55 / W, 1.5 / H])
    for j, h in enumerate(HOLDS):
        for g in GROUPS:
            v = EL[(EL.half_s == h) & (EL.group == g)]
            if not len(v): continue
            x = j + OFF3[g]; p = np.percentile(v[col], [5, 25, 50, 75, 95])
            a.add_patch(plt.Rectangle((x - 0.1, p[1]), 0.2, max(p[3] - p[1], 1e-9), facecolor=GCOL[g], alpha=0.25, edgecolor=GCOL[g], lw=0.5, zorder=2))
            a.plot([x - 0.1, x + 0.1], [p[2]] * 2, color=GCOL[g], lw=1.0, zorder=3); a.plot([x, x], [p[0], p[1]], color=GCOL[g], lw=0.5); a.plot([x, x], [p[3], p[4]], color=GCOL[g], lw=0.5)
            pm = v.groupby("piece")[col].mean(); a.plot([x] * len(pm), pm, "o", ms=1.8, mfc="white", mec=GCOL[g], mew=0.5, zorder=4)
    a.set_yscale("log"); a.set_xticks(range(len(HOLDS))); a.set_xticklabels([f"{h:g}" for h in HOLDS]); a.set_xlim(-0.6, len(HOLDS) - 0.4); a.minorticks_off(); a.tick_params(axis="x", which="both", top=False)
    a.set_xlabel("Hold time (s)"); a.set_ylabel(lab)
h_ = [plt.Rectangle((0, 0), 1, 1, facecolor=GCOL[g], alpha=0.25, edgecolor=GCOL[g], lw=0.5) for g in GROUPS]
fig.legend(h_, list(GROUPS), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.2)
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"sw_current_charge_boxes.{e}")
plt.close(fig)
# (d) all four box panels stacked vertically, one shared x axis (hold time), three slots per hold
PANELS = [(SW[SW.quantity == "strain"], "swing", "Strain swing (%)"), (SW[SW.quantity == "stress"], "swing", "Stress swing (kPa)"),
          (EL, "current_delta_mA", "Current $\\Delta$ (mA)"), (EL, "charge_neg_mC", "Charge per\n$-$1 V hold (mC)")]
fig = plt.figure(figsize=(3.4, 6.4)); W, H = fig.get_size_inches(); axs = []
for i_, (df, col, lab) in enumerate(PANELS):
    a = fig.add_axes([0.62 / W, (0.42 + 1.42 * (3 - i_)) / H, 2.65 / W, 1.25 / H], sharex=axs[0] if axs else None); axs.append(a)
    for j, h in enumerate(HOLDS):
        for g in GROUPS:
            v = df[(df.half_s == h) & (df.group == g)]
            if not len(v): continue
            x = j + OFF3[g]; p = np.percentile(v[col], [5, 25, 50, 75, 95])
            a.add_patch(plt.Rectangle((x - 0.1, p[1]), 0.2, max(p[3] - p[1], 1e-9), facecolor=GCOL[g], alpha=0.25, edgecolor=GCOL[g], lw=0.5, zorder=2))
            a.plot([x - 0.1, x + 0.1], [p[2]] * 2, color=GCOL[g], lw=1.0, zorder=3); a.plot([x, x], [p[0], p[1]], color=GCOL[g], lw=0.5); a.plot([x, x], [p[3], p[4]], color=GCOL[g], lw=0.5)
            pm = v.groupby("piece")[col].mean(); a.plot([x] * len(pm), pm, "o", ms=1.8, mfc="white", mec=GCOL[g], mew=0.5, zorder=4)
    a.set_yscale("log"); a.minorticks_off(); a.tick_params(axis="x", which="both", top=False); a.set_ylabel(lab)
    if i_ < 3: plt.setp(a.get_xticklabels(), visible=False)
axs[-1].set_xticks(range(len(HOLDS))); axs[-1].set_xticklabels([f"{h:g}" for h in HOLDS]); axs[-1].set_xlim(-0.6, len(HOLDS) - 0.4); axs[-1].set_xlabel("Hold time (s)")
fig.legend(h_, list(GROUPS), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.55, 1.0), handlelength=1.2)
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"sw_boxes_stacked.{e}")
plt.close(fig)
print(EL.groupby(["group", "half_s"])[["current_delta_mA", "charge_neg_mC", "dt_s"]].median().unstack("half_s").round(2).to_string())

fig = plt.figure(figsize=(4.75, 1.95)); W, H = fig.get_size_inches()
for i, q in enumerate(("strain", "stress")):
    a = fig.add_axes([(0.5 + 1.85 * i) / W, 0.33 / H, 1.4 / W, 1.35 / H])
    for g, ss in GROUPS.items():
        for j, s in enumerate(ss):
            d = T[(T.piece == NAME[s]) & (T.quantity == q)]
            if len(d): a.plot(d.half_s, d.swing, color=GCOL[g], ls=LS[j], marker="o", ms=2.2, mec="white", mew=0.3, label=g)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xticks([5, 20, 100, 1500]); a.set_xticklabels(["5", "20", "100", "1500"]); a.set_xlabel("Hold time (s)"); a.set_ylabel(f"Swing, {UNIT[q][0].lower() + UNIT[q][1:]}")
    if i == 0: a0 = a
    a.minorticks_off()
    if i:                                                                   # one entry per group (no piece labels)
        a.legend([matplotlib.lines.Line2D([], [], color=GCOL[g], marker="o", ms=2.2, mec="white", mew=0.3) for g in GROUPS], list(GROUPS), frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5), handlelength=1.6, labelspacing=0.2)
for e in ("png", "pdf", "svg"): fig.savefig(OUT / f"sw_swing_vs_hold.{e}")
print(T.pivot_table(index=["quantity", "piece"], columns="half_s", values="swing", sort=False).round(3).to_string())
