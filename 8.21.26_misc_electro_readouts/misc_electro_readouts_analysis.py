"""
Everything in 8.21.26_misc_electro_readouts, graphed.

The folder is a dump of PalmSens exports covering four unrelated techniques, so this
script sorts them by technique and gives each the plot it deserves. Every export is
UTF-16 with 5 header rows and side-by-side (x, y) column pairs - one pair per curve.

  CV   7 runs  - the actuation runs (potential + current only; the paired scope logs
                 live in ../8.17.26_no_fix_decell_tissue_experiments and are handled
                 there by cv_nofix_force_length_analysis.py). Here they are plotted as
                 what they are electrochemically: i vs E.
  LSV  5 runs  - anodic sweeps in the 1 M pyrrole / 0.3 M NaDBS bath (+ 2 unlabelled).
  OCP  4 runs  - the reference-electrode calibration chain for the -25 C EG/H2O bath.
  CP/CA/MIX 4  - the long electropolymerisation runs, 3.9 h to 22.2 h.

THINGS THE FILES DO NOT TELL YOU, and how they are handled here:

* CV exports carry no time column. Time is reconstructed the same way as in the
  8.17.26 folder: every full scan travels |dV| = 4.0001 V at 2.5 mV/s -> 1600.0 s per
  scan, 4034 points, 1.015 mV/point. Two scans in the 8.25 set were cut short (0.2 M
  scan 3 = 615 pts, 0.4 M scan 2 = 2257 pts); they are plotted and integrated over
  their real length and labelled "partial", never padded.

* 8.25.26-CV-FORCE-freezedried_YES_FIXED_ALONG_500.csv has NO electrolyte in its
  name while its two siblings say 0.2 M and 0.4 M LiClO4. It ran first (13:45), then
  0.4 M (15:22), then 0.2 M (16:13). It is labelled "baseline (unlabelled)" - the
  concentration is a genuine unknown, not an assumption made here.

* Every LSV export carries the Notes line "Use PSDummyCell WE_B (10 k Ohm 0.1%)".
  That is a stale template note, not what was measured: a 10 kOhm resistor would draw
  85 uA at 0.85 V, and these draw -113 to +3326 uA, with 8.14 passing through zero
  current at +0.75 V. They are treated as real sample sweeps.

* The galvanostatic runs export the potential they had to reach but not always the
  current they were holding. 8.17's CP export is E-only (the applied current is
  missing, exactly as in the 7.28 electropol run); the two Mixed Mode runs do carry
  the current channel, and it reads a flat 99.97 uA and 699.9 uA respectively.

* The 8.17 CA run is named "chronopotentio" but is chronoamperometry: the measured RE
  potential sits at a flat 0.8567 V for all 22.2 h while the current decays 372 -> 15
  uA. Potentiostatic, not galvanostatic.

* 8.csv is a byte-for-byte duplicate of the 8.24 LSV data (same measurement
  timestamp, values identical to float precision). It is skipped, not double-counted.

Colours are one fixed categorical order, assigned per entity and never cycled, and
pass the CVD/contrast checks (worst adjacent deutan dE 10.9, all >= 3:1 on white).
No dual-y-axis anywhere: signals of different scale get their own stacked panel.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = "plots/"
SCAN_RATE_V_PER_S = 0.0025

PALETTE = ["#2b6cb0", "#c0392b", "#b8860b", "#00a0a8", "#7d5ba6", "#d45c9e"]
DASHES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (3, 1, 3, 1))]
INK, MUTED = "#1a1a19", "#6b6b66"

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 150, "font.size": 10,
    "axes.edgecolor": "#c8c8c4", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": "#e6e6e2", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.facecolor": "white",
})


# ------------------------------------------------------------------ loading ---
def load(path):
    """PalmSens export -> (numeric frame, header dict). 5 header rows, UTF-16."""
    with open(path, encoding="utf-16") as fh:
        head = [next(fh).rstrip("\n") for _ in range(6)]
    meta = dict(
        exported=head[0].split(",", 1)[1].strip(),
        notes=head[1].split(",", 1)[1].strip() if "," in head[1] else "",
        technique=head[3].split(",")[0].strip(),
        measured=head[4].split(",")[1].strip() if "," in head[4] else "",
        units=head[5].split(","),
    )
    d = pd.read_csv(path, encoding="utf-16", skiprows=5, low_memory=False)
    d = d.apply(pd.to_numeric, errors="coerce")
    return d, meta


def curve_pairs(d):
    """Split the side-by-side (x, y) column pairs into a list of clean 2-col frames."""
    out = []
    for k in range(d.shape[1] // 2):
        s = d.iloc[:, 2 * k:2 * k + 2].dropna()
        s.columns = ["x", "y"]
        if len(s):
            out.append(s.reset_index(drop=True))
    return out


def cv_scans(path):
    """CV scans with a reconstructed time axis (no timestamps in the export)."""
    d, meta = load(path)
    scans = []
    for k, s in enumerate(curve_pairs(d)):
        v, i = s["x"].values, s["y"].values
        span = np.abs(np.diff(v)).sum()
        scan_s = span / SCAN_RATE_V_PER_S
        t = np.linspace(0, scan_s, len(v))
        scans.append(dict(cycle=k + 1, v=v, i=i, t=t, span=span, dur=scan_s,
                          partial=span < 3.9))
    t0 = 0.0
    for s in scans:                       # chain the scans onto one running clock
        s["t_abs"] = t0 + s["t"]
        t0 += s["dur"]
    return scans, meta


def charge_mC(i_uA, t_s, sign):
    """Anodic (+1) or cathodic (-1) charge in mC from the uA/s trace."""
    y = np.clip(i_uA, 0, None) if sign > 0 else np.clip(i_uA, None, 0)
    return abs(np.trapezoid(y, t_s)) / 1000.0


def arrow(ax, x, y, frac=0.25, color="k"):
    """Small sweep-direction arrow at `frac` along the trace."""
    k = int(len(x) * frac)
    if k < 2 or k + 6 >= len(x):
        return
    ax.annotate("", xy=(x[k + 5], y[k + 5]), xytext=(x[k], y[k]),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, mutation_scale=13))


# ==================================================================== CV ======
CV_RUNS = [
    dict(f="8.18.26-NO_FIX_FORCE_ALONG_500um.csv",
         label="08.18 no-fix - FORCE run", group="nofix", key="nofix_force"),
    dict(f="8.18.26-NO_FIX_LENGTH_ALONG_500um.csv",
         label="08.18 no-fix - LENGTH run", group="nofix", key="nofix_length"),
    dict(f="8.21.26-NO_FIX_0.1mA_electropol_FORCE_ALONG_500um.csv",
         label="08.21 no-fix, 0.1 mA electropol - FORCE run", group="nofix",
         key="nofix_0p1mA_force"),
    dict(f="8.21.26-NO_FIX_0.1mA_electropol_LENGTH_ALONG_500um.csv",
         label="08.21 no-fix, 0.1 mA electropol - LENGTH run", group="nofix",
         key="nofix_0p1mA_length"),
    dict(f="8.25.26-CV-FORCE-freezedried_YES_FIXED_ALONG_500.csv",
         label="08.25 freeze-dried, fixed - baseline (electrolyte unlabelled)",
         group="fd", key="fd_baseline"),
    dict(f="8.25.26-CV-FORCE-freezedried_YES_FIXED_ALONG_500-0.2MLiClO4.csv",
         label="08.25 freeze-dried, fixed - 0.2 M LiClO$_4$", group="fd",
         key="fd_0p2M"),
    dict(f="8.25.26-CV-FORCE-freezedried_YES_FIXED_ALONG_500-0.4MLiClO4.csv",
         label="08.25 freeze-dried, fixed - 0.4 M LiClO$_4$", group="fd",
         key="fd_0p4M"),
]

cv_rows, cv_store = [], {}
for run in CV_RUNS:
    scans, meta = cv_scans(run["f"])
    cv_store[run["key"]] = scans

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    axL, axM, axR = axes
    q_run = 0.0

    for s in scans:
        c = PALETTE[(s["cycle"] - 1) % len(PALETTE)]
        tag = f"cycle {s['cycle']}" + (" (partial)" if s["partial"] else "")
        axL.plot(s["v"], s["i"], color=c, lw=1.6, label=tag)
        arrow(axL, s["v"], s["i"], 0.18, c)
        arrow(axL, s["v"], s["i"], 0.70, c)
        axM.plot(s["t_abs"] / 60.0, s["i"], color=c, lw=1.1)
        q = np.concatenate([[0], np.cumsum(np.diff(s["t"]) *
                            (s["i"][1:] + s["i"][:-1]) / 2)]) / 1000.0
        axR.plot(s["t_abs"] / 60.0, q_run + q, color=c, lw=1.8)
        q_run += q[-1]

        q_ox, q_red = charge_mC(s["i"], s["t"], 1), charge_mC(s["i"], s["t"], -1)
        cv_rows.append(dict(
            run=run["key"], label=run["label"].replace("$_4$", "4"), cycle=s["cycle"],
            partial=s["partial"], points=len(s["v"]), duration_s=round(s["dur"], 1),
            i_max_uA=s["i"].max(), i_min_uA=s["i"].min(),
            E_at_i_max_V=s["v"][int(np.argmax(s["i"]))],
            E_at_i_min_V=s["v"][int(np.argmin(s["i"]))],
            Q_ox_mC=q_ox, Q_red_mC=q_red,
            reversibility=q_red / q_ox if q_ox else np.nan))

    # mark where the last complete scan draws its biggest anodic current. On these
    # films that is the +1 V vertex itself, not a peak - say so rather than imply one.
    last = scans[-1] if not scans[-1]["partial"] else scans[0]
    v_at, i_at = last["v"][int(np.argmax(last["i"]))], last["i"].max()
    at_vertex = abs(v_at - last["v"].max()) < 0.02
    axL.scatter([v_at], [i_at], s=60, fc="none", ec=INK, lw=1.2, zorder=6)
    axL.annotate(f"max anodic {i_at:.0f} $\\mu$A @ {v_at:+.2f} V"
                 + ("\n(at the sweep vertex - no peak reached)" if at_vertex else ""),
                 xy=(v_at, i_at), xytext=(-8, -6), textcoords="offset points",
                 ha="right", va="top", fontsize=8, color=INK)

    axL.axhline(0, color=MUTED, lw=0.8)
    axL.set_xlabel("potential (V)")
    axL.set_ylabel("current ($\\mu$A)")
    axL.set_title("cyclic voltammogram - arrows show sweep direction\n"
                  "sweep starts at +1 V, goes to -1 V, returns", fontsize=9.5)
    axL.legend(fontsize=8.5, loc="upper left")

    axM.axhline(0, color=MUTED, lw=0.8)
    for b in np.cumsum([0] + [s["dur"] for s in scans]) / 60.0:
        axM.axvline(b, color="#c8c8c4", ls=":", lw=0.9)
    axM.set_xlabel("elapsed time (min), reconstructed at 2.5 mV/s")
    axM.set_ylabel("current ($\\mu$A)")
    axM.set_title("current vs time - dotted lines are scan boundaries", fontsize=9.5)

    axR.axhline(0, color=MUTED, lw=0.8)
    axR.set_xlabel("elapsed time (min)")
    axR.set_ylabel("cumulative charge (mC)")
    axR.set_title("cumulative charge across the whole run\n"
                  "an upward staircase = each scan oxidises more than it reduces back",
                  fontsize=9.5)
    net = [charge_mC(s["i"], s["t"], 1) - charge_mC(s["i"], s["t"], -1) for s in scans]
    axR.annotate("net per scan: " + ", ".join(
                     f"{n:+.0f} mC" + ("*" if sc["partial"] else "")
                     for n, sc in zip(net, scans))
                 + ("   (* partial scan)" if any(sc["partial"] for sc in scans) else "")
                 + f"\ntotal {sum(net):+.0f} mC left in the film",
                 xy=(0.03, 0.85), xycoords="axes fraction", fontsize=8.5, color=INK,
                 va="top", bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))

    fig.suptitle(f"{run['label']}   -   CV, 2.5 mV/s, +1 V -> -1 V -> +1 V, "
                 f"{len(scans)} scans   ({meta['measured']})",
                 fontweight="bold", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(f"{OUT}cv_{run['key']}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {OUT}cv_{run['key']}.png")

cvdf = pd.DataFrame(cv_rows)
cvdf.to_csv("summary_cv_scans.csv", index=False)


def cv_overlay(keys, pick, title, fname, note=""):
    """Overlay one chosen scan from each run. `pick` maps key -> scan index."""
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    for n, k in enumerate(keys):
        s = cv_store[k][pick[k]]
        lab = next(r["label"] for r in CV_RUNS if r["key"] == k)
        ax.plot(s["v"], s["i"], color=PALETTE[n], ls=DASHES[n], lw=1.9,
                label=f"{lab}  (scan {s['cycle']})")
        arrow(ax, s["v"], s["i"], 0.18, PALETTE[n])
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("potential (V)")
    ax.set_ylabel("current ($\\mu$A)")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.set_title(title + ("\n" + note if note else ""), fontweight="bold", fontsize=11)
    fig.savefig(f"{OUT}{fname}", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {OUT}{fname}")


nofix = [r["key"] for r in CV_RUNS if r["group"] == "nofix"]
cv_overlay(nofix, {k: 2 for k in nofix},
           "No-fix decell chicken + PPy - settled CV (scan 3) of all four runs",
           "cv_compare_nofix.png",
           "scan 3 chosen: scan 1 carries the first-cycle break-in current")

fd = [r["key"] for r in CV_RUNS if r["group"] == "fd"]
fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6), sharey=True)
for n, k in enumerate(fd):
    lab = next(r["label"] for r in CV_RUNS if r["key"] == k)
    for j, ax in zip((0, 1), axes):
        if j < len(cv_store[k]):
            s = cv_store[k][j]
            ax.plot(s["v"], s["i"], color=PALETTE[n], ls=DASHES[n], lw=1.9,
                    label=f"{lab}" + (" (partial)" if s["partial"] else ""))
for j, ax in enumerate(axes):
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("potential (V)")
    ax.set_title(f"scan {j + 1}", fontsize=10)
    ax.legend(fontsize=8.5, loc="upper left")
axes[0].set_ylabel("current ($\\mu$A)")
fig.suptitle("Freeze-dried, formalin-fixed sample (ALONG, 500 um) - "
             "effect of LiClO$_4$ concentration on the CV\n"
             "run order was baseline (13:45) -> 0.4 M (15:22) -> 0.2 M (16:13), "
             "so decline with each run may be film history, not concentration",
             fontweight="bold", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.90))
fig.savefig(f"{OUT}cv_compare_freezedried_liclo4.png", bbox_inches="tight")
plt.close(fig)
print(f"saved {OUT}cv_compare_freezedried_liclo4.png")

# charge + peak-current summary across every CV scan
SHORT = {"nofix_force": "08.18\nno-fix\nFORCE", "nofix_length": "08.18\nno-fix\nLENGTH",
         "nofix_0p1mA_force": "08.21\n0.1 mA\nFORCE",
         "nofix_0p1mA_length": "08.21\n0.1 mA\nLENGTH",
         "fd_baseline": "08.25 f-d\nbaseline", "fd_0p2M": "08.25 f-d\n0.2 M",
         "fd_0p4M": "08.25 f-d\n0.4 M"}
HATCH = ["", "//", "xx"]

fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6))
full = cvdf[~cvdf["partial"]].copy()
runs_order = [r["key"] for r in CV_RUNS]
x = np.arange(len(runs_order))

for ax, (cols, ttl, ylab) in zip(axes[:2], [
        (["Q_ox_mC", "Q_red_mC"], "charge per scan", "charge (mC)"),
        (["i_max_uA", "i_min_uA"], "largest currents reached", "current ($\\mu$A)")]):
    for c, col in enumerate(cols):
        for cyc in (1, 2, 3):
            sub = full[full["cycle"] == cyc].set_index("run").reindex(runs_order)
            ax.bar(x + (c - 0.5) * 0.4 + (cyc - 2) * 0.115, sub[col].values, 0.11,
                   color=PALETTE[c], hatch=HATCH[cyc - 1], edgecolor="white",
                   linewidth=0.8)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[k] for k in runs_order], fontsize=8)
    ax.set_ylabel(ylab)
    ax.set_title(ttl, fontsize=10)

# the metric that actually matters: how much of the injected charge comes back out
for cyc in (1, 2, 3):
    sub = full[full["cycle"] == cyc].set_index("run").reindex(runs_order)
    axes[2].bar(x + (cyc - 2) * 0.26, sub["reversibility"].values * 100, 0.24,
                color=PALETTE[3], hatch=HATCH[cyc - 1], edgecolor="white",
                linewidth=0.8)
axes[2].axhline(100, color=INK, ls="--", lw=1.0)
axes[2].annotate("100% = fully reversible", xy=(0.02, 0.87), xycoords="axes fraction",
                 fontsize=8.5, color=INK)
axes[2].set_xticks(x)
axes[2].set_xticklabels([SHORT[k] for k in runs_order], fontsize=8)
axes[2].set_ylabel("Q$_{red}$ / Q$_{ox}$ (%)")
axes[2].set_title("charge recovered on the reduction leg\n"
                  "climbs scan to scan as the film settles in", fontsize=10)

handles = [Line2D([], [], color=PALETTE[0], lw=9, label="oxidative (anodic)"),
           Line2D([], [], color=PALETTE[1], lw=9, label="reductive (cathodic)"),
           Line2D([], [], color=PALETTE[3], lw=9, label="Q$_{red}$/Q$_{ox}$")]
handles += [plt.Rectangle((0, 0), 1, 1, fc="0.75", hatch=h, ec="white",
                          label=f"scan {j + 1}") for j, h in enumerate(HATCH)]
fig.legend(handles=handles, fontsize=9, ncol=6, loc="lower center",
           bbox_to_anchor=(0.5, -0.02))
fig.suptitle("All CV runs - charge, current and reversibility per complete scan\n"
             "partial scans (0.2 M scan 3, 0.4 M scan 2) excluded; every run is "
             "2.5 mV/s over +1 V to -1 V", fontweight="bold", fontsize=11.5)
fig.tight_layout(rect=(0, 0.03, 1, 0.90))
fig.savefig(f"{OUT}cv_charge_summary.png", bbox_inches="tight")
plt.close(fig)
print(f"saved {OUT}cv_charge_summary.png")


# =================================================================== LSV ======
LSV_RUNS = [
    dict(f="8.14.26-LSV-4dunk-NO_FIX-aligned-500um.csv",
         label="08.14 no-fix, 4 dunks, aligned 500 um"),
    dict(f="8.18.26=LSV_no-fix-2.csv", label="08.18 no-fix #2"),
    dict(f="8.24.26-LSV-freezedried-yes-fixed-500um-ALONG-1Mppy_0.3MNaDBS.csv",
         label="08.24 freeze-dried, FIXED (1 M ppy / 0.3 M NaDBS)"),
    dict(f="8.25.26-LSV-freezedried-no-fixed-aceticacid-500um-ALONG-1Mppy_0.3MNaDBS.csv",
         label="08.25 freeze-dried, NO fix, acetic acid"),
    dict(f="8.26.26-LSV-freezedried-no-fixed-aceticacid-500um-ALONG-1Mppy_0.3MNaDBS.csv",
         label="08.26 freeze-dried, NO fix, acetic acid"),
]
E_COMMON = 0.85            # the one potential every sweep visits

fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2))
lsv_rows = []
for n, run in enumerate(LSV_RUNS):
    d, meta = load(run["f"])
    s = curve_pairs(d)[0]
    V, I = s["x"].values, s["y"].values
    sm = pd.Series(I).rolling(25, center=True, min_periods=1).median().values
    slope, icept = np.polyfit(V, I, 1)
    r2 = np.corrcoef(V, I)[0, 1] ** 2
    i_at = float(np.interp(E_COMMON, V, sm))

    axes[0].plot(V, I, color=PALETTE[n], lw=0.7, alpha=0.35)
    axes[0].plot(V, sm, color=PALETTE[n], ls=DASHES[n], lw=1.9, label=run["label"])
    axes[1].plot(V, sm, color=PALETTE[n], ls=DASHES[n], lw=1.9)
    lsv_rows.append(dict(run=run["f"], label=run["label"], points=len(V),
                         E_start_V=V[0], E_end_V=V[-1],
                         i_start_uA=sm[0], i_end_uA=sm[-1],
                         i_at_0p85V_uA=i_at, slope_uA_per_V=slope,
                         fit_r2=r2, measured=meta["measured"]))

axes[0].axhline(0, color=MUTED, lw=0.8)
axes[0].set_xlabel("potential (V)")
axes[0].set_ylabel("current ($\\mu$A)")
axes[0].set_title("all five sweeps - thin = raw, thick = 25-pt median\n"
                  "the 08.24 fixed sample is an order of magnitude above the rest",
                  fontsize=9.5)
axes[0].legend(fontsize=7.5, loc="upper left")

axes[1].axhline(0, color=MUTED, lw=0.8)
axes[1].set_ylim(-200, 550)
axes[1].axvline(E_COMMON, color=INK, ls=":", lw=1.1)
axes[1].annotate(f"{E_COMMON:g} V", xy=(E_COMMON, 520), xytext=(3, 0),
                 textcoords="offset points", fontsize=8.5, color=INK)
axes[1].set_xlabel("potential (V)")
axes[1].set_ylabel("current ($\\mu$A)")
axes[1].set_title("same data, zoomed past the 08.24 run\n"
                  "(08.24 leaves the top of this panel)", fontsize=9.5)

ldf = pd.DataFrame(lsv_rows)
ordr = np.arange(len(ldf))
axes[2].barh(ordr, ldf["i_at_0p85V_uA"].values,
             color=[PALETTE[i] for i in ordr], height=0.6)
for k, v in enumerate(ldf["i_at_0p85V_uA"].values):
    axes[2].annotate(f"{v:.0f} $\\mu$A", xy=(v, k), xytext=(6 if v > 0 else -6, 0),
                     textcoords="offset points", va="center",
                     ha="left" if v > 0 else "right", fontsize=9, color=INK)
axes[2].set_yticks(ordr)
axes[2].set_yticklabels([l.split(" ")[0] for l in ldf["label"]], fontsize=9)
axes[2].invert_yaxis()
axes[2].set_xlim(0, ldf["i_at_0p85V_uA"].max() * 1.25)
axes[2].set_xlabel(f"current at {E_COMMON:g} V ($\\mu$A)")
axes[2].set_title(f"current drawn at {E_COMMON:g} V - the one potential\n"
                  "all five sweeps have in common", fontsize=9.5)
axes[2].grid(axis="y", visible=False)

fig.suptitle("Linear sweep voltammetry - anodic sweeps\n"
             "the exports' \"PSDummyCell 10 kOhm\" note is a stale template line: "
             "a 10 kOhm resistor draws 85 uA at 0.85 V, these draw 67-3326 uA",
             fontweight="bold", fontsize=11.5)
fig.tight_layout(rect=(0, 0, 1, 0.90))
fig.savefig(f"{OUT}lsv_all.png", bbox_inches="tight")
plt.close(fig)
ldf.to_csv("summary_lsv.csv", index=False)
print(f"saved {OUT}lsv_all.png")


# =================================================================== OCP ======
OCP_RUNS = [
    dict(f="8.17.26-OCP_agwire_vs_agref_1M_NaCl.csv",
         label="Ag wire vs Ag/AgCl reference, 1 M NaCl",
         note="the calibration: how far the bare Ag wire sits from a real reference"),
    dict(f="8.17.26-OCP_Agwirevs_standardAgAgCl_neg25C_0.3Mppy_EGH2O.csv",
         label="Ag wire vs Ag/AgCl, -25 C bath, BEFORE run",
         note="same pair moved into the -25 C 0.3 M pyrrole EG/H2O bath"),
    dict(f="8.17.26-OCP_Agwirevs_standardAgAgCl_neg25C_0.3Mppy_EGH2O-after-run.csv",
         label="Ag wire vs Ag/AgCl, -25 C bath, AFTER run",
         note="the same pair after the electropolymerisation"),
    dict(f="8.17.26-OCP_ppychivk_vs_Agwire_neg25C_0.3Mppy_EGH2O.csv",
         label="PPy-chicken working electrode vs Ag wire, -25 C bath",
         note="the sample's own rest potential, referenced to the wire"),
]

fig = plt.figure(figsize=(15.0, 9.4))
gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.85], hspace=0.55, wspace=0.22)
ocp_rows = []
for n, run in enumerate(OCP_RUNS):
    d, meta = load(run["f"])
    s = curve_pairs(d)[0]
    t, E = s["x"].values, s["y"].values
    tail = E[t >= t[-1] - 60]                    # settled value = last 60 s
    ax = fig.add_subplot(gs[n // 2, n % 2])
    ax.plot(t, E * 1000, color=PALETTE[n], lw=1.3)
    ax.axhline(tail.mean() * 1000, color=INK, ls="--", lw=1.0)
    # a single transient can be 30x the trace's own range - keep the axis on the
    # signal and say how many points were left outside it, never silently clipped
    lo, hi = np.percentile(E * 1000, [1, 99])
    pad = max((hi - lo) * 0.25, 0.05)
    out = int(((E * 1000 < lo - pad) | (E * 1000 > hi + pad)).sum())
    if out:
        ax.set_ylim(lo - pad, hi + pad)
    note = (f"last 60 s: {tail.mean()*1000:+.1f} $\\pm$ {tail.std()*1000:.1f} mV"
            + (f"\n{out} transient pts outside this window "
               f"(peak {E.max()*1000:+.0f} mV)" if out else ""))
    ax.annotate(note, xy=(0.98, 0.06), xycoords="axes fraction", ha="right",
                fontsize=8.5, color=INK,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
    ax.set_xlabel("time (s)")
    ax.set_ylabel("potential (mV)")
    ax.set_title(f"{run['label']}\n{run['note']}", fontsize=9.5)
    ocp_rows.append(dict(run=run["f"], label=run["label"], duration_s=t[-1],
                         E_start_mV=E[0] * 1000, E_end_mV=E[-1] * 1000,
                         E_settled_mV=tail.mean() * 1000, E_sd_mV=tail.std() * 1000,
                         drift_mV=(E[-1] - E[0]) * 1000,
                         span_mV=(E.max() - E.min()) * 1000))

axl = fig.add_subplot(gs[2, :])
odf = pd.DataFrame(ocp_rows)
for n, r in odf.iterrows():
    axl.plot([r["E_settled_mV"]] * 2, [n - 0.32, n + 0.32], color=PALETTE[n], lw=4)
    axl.annotate(f"{r['E_settled_mV']:+.0f} mV", xy=(r["E_settled_mV"], n),
                 xytext=(0, 12), textcoords="offset points", ha="center",
                 fontsize=9, color=INK)
axl.axvline(0, color=MUTED, lw=1.0)
axl.set_yticks(range(len(odf)))
axl.set_yticklabels([l.replace(", ", ",\n") for l in odf["label"]], fontsize=8)
axl.invert_yaxis()
axl.set_xlabel("settled open-circuit potential (mV)")
axl.set_title("the reference ladder - every settled value on one axis\n"
              f"the Ag wire sits {odf.loc[0,'E_settled_mV']:+.0f} mV from a real "
              f"Ag/AgCl in 1 M NaCl, but {odf.loc[1,'E_settled_mV']:+.0f} mV before "
              f"and {odf.loc[2,'E_settled_mV']:+.0f} mV after the run in the -25 C "
              f"bath - a pseudo-reference that moved "
              f"{odf.loc[2,'E_settled_mV']-odf.loc[1,'E_settled_mV']:+.0f} mV "
              "mid-experiment", fontsize=9.5)
axl.grid(axis="y", visible=False)

fig.suptitle("Open-circuit potentiometry - 2026-08-17/18 reference-electrode chain, "
             "-25 C 0.3 M pyrrole in EG/H$_2$O", fontweight="bold", fontsize=11.5)
fig.savefig(f"{OUT}ocp_reference_chain.png", bbox_inches="tight")
plt.close(fig)
odf.to_csv("summary_ocp.csv", index=False)
print(f"saved {OUT}ocp_reference_chain.png")


# ========================================================== electropol ========
EP_RUNS = [
    dict(f="8.17.26-NO_FIX_electropol-14k_seconds.csv", key="ep_0817_cp",
         label="08.17 no-fix - chronopotentiometry, 3.9 h",
         note="galvanostatic; the applied current is NOT in the export",
         chans=[("potential", "V", 0)]),
    dict(f="8.17.26-chronopotentio_electropol.csv", key="ep_0817_ca",
         label="08.17 - chronoamperometry, 22.2 h",
         note="filename says chronopotentio, but RE sits at a flat 0.857 V: "
              "this run was potentiostatic",
         chans=[("aux input", "V", 0), ("counter-electrode potential", "V", 1),
                ("current", "uA", 2), ("measured RE potential", "V", 3)]),
    dict(f="8-19-26-0.1mA-electropol-potentiostat-run.csv", key="ep_0819_mix",
         label="08.19 - mixed mode at 0.1 mA, 16.3 h",
         note="the electropolymerisation of the 08.21 CV sample",
         chans=[("potential", "V", 0), ("current", "uA", 1)]),
    dict(f="8.25.26-chronopotential-electropol=60Ksec-.7mA-ALONG-500um-fixed.csv",
         key="ep_0825_mix", label="08.25 fixed, ALONG 500 um - mixed mode at 0.7 mA, 16.6 h",
         note="the electropolymerisation of the 08.25 CV sample",
         chans=[("potential", "V", 0), ("current", "uA", 1)]),
]

ep_rows, ep_store = [], {}
for run in EP_RUNS:
    d, meta = load(run["f"])
    pairs = curve_pairs(d)
    chans = run["chans"]
    n_pan = len(chans) + (1 if any(u == "uA" for _, u, _ in chans) else 0)
    fig, axes = plt.subplots(n_pan, 1, figsize=(12.4, 2.5 * n_pan + 1.0), sharex=True)
    axes = np.atleast_1d(axes)

    cur = None
    for a, (name, unit, idx) in enumerate(chans):
        t, y = pairs[idx]["x"].values, pairs[idx]["y"].values
        ax = axes[a]
        k = 1000.0 if unit == "V" else 1.0          # V -> mV, uA stays uA
        u, u_txt = ("mV", "mV") if unit == "V" else ("$\\mu$A", "uA")
        ax.plot(t / 3600.0, y * k, color=PALETTE[a % len(PALETTE)], lw=1.0)
        ax.set_ylabel(f"{name}\n({u})")
        ax.annotate(f"{y[0]*k:+.4g} -> {y[-1]*k:+.4g} {u_txt}"
                    f"   (range {(y.max()-y.min())*k:.4g})",
                    xy=(0.99, 0.10), xycoords="axes fraction", ha="right",
                    fontsize=8.5, color=MUTED,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
        if unit == "uA":
            cur = (t, y)
        ep_rows.append(dict(run=run["key"], label=run["label"], channel=name,
                            unit=unit, duration_h=t[-1] / 3600.0, n=len(t),
                            first=y[0], last=y[-1], mean=y.mean(),
                            min=y.min(), max=y.max()))

    if cur is not None:
        t, y = cur
        q = np.concatenate([[0], np.cumsum(np.diff(t) * (y[1:] + y[:-1]) / 2)]) / 1e6
        ax = axes[-1]
        ax.plot(t / 3600.0, q, color=PALETTE[4], lw=1.8)
        ax.set_ylabel("cumulative\ncharge (C)")
        ax.annotate(f"total {q[-1]:.2f} C  ({q[-1]/3.6:.1f} mAh)",
                    xy=(0.99, 0.12), xycoords="axes fraction", ha="right",
                    fontsize=9, color=INK,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
        ep_rows.append(dict(run=run["key"], label=run["label"],
                            channel="cumulative charge", unit="C",
                            duration_h=t[-1] / 3600.0, n=len(t), first=0.0,
                            last=q[-1], mean=np.nan, min=0.0, max=q.max()))

    axes[-1].set_xlabel("elapsed time (h)")
    ep_store[run["key"]] = pairs
    fig.suptitle(f"{run['label']}\n{run['note']}   ({meta['measured']})",
                 fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.30 / (2.5 * n_pan + 1.0)))
    fig.savefig(f"{OUT}electropol_{run['key']}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {OUT}electropol_{run['key']}.png")

# one axis, all four electropolymerisation potential traces
fig, ax = plt.subplots(figsize=(11.0, 6.0))
for n, run in enumerate(EP_RUNS):
    idx = next((i for name, u, i in run["chans"] if name.startswith("potential")), None)
    if idx is None:                     # the CA run reports the RE potential instead
        idx = next(i for name, u, i in run["chans"] if "RE potential" in name)
    p = ep_store[run["key"]][idx]
    ax.plot(p["x"].values / 3600.0, p["y"].values * 1000, color=PALETTE[n],
            ls=DASHES[n], lw=1.7, label=run["label"])
ax.set_xlabel("elapsed time (h)")
ax.set_ylabel("working-electrode potential (mV)")
ax.legend(fontsize=8.5, loc="lower right")
ax.set_title("Every electropolymerisation run on one axis\n"
             "galvanostatic runs climb as the film grows; the 08.17 potentiostatic "
             "run is the flat line at 857 mV", fontweight="bold", fontsize=11)
fig.savefig(f"{OUT}electropol_compare.png", bbox_inches="tight")
plt.close(fig)
print(f"saved {OUT}electropol_compare.png")

epdf = pd.DataFrame(ep_rows)
epdf.to_csv("summary_electropol.csv", index=False)

pd.set_option("display.width", 230, "display.max_columns", 30)
print("\n=== CV, per scan ===")
print(cvdf.drop(columns=["label"]).round(3).to_string(index=False))
print("\n=== LSV ===")
print(ldf.drop(columns=["run"]).round(3).to_string(index=False))
print("\n=== OCP ===")
print(odf.drop(columns=["run"]).round(2).to_string(index=False))
print("\n=== electropolymerisation ===")
print(epdf.drop(columns=["label"]).round(4).to_string(index=False))
print("\nwrote summary_cv_scans.csv, summary_lsv.csv, summary_ocp.csv, "
      "summary_electropol.csv")
