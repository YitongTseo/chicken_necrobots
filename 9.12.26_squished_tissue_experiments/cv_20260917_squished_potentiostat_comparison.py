"""
Potentiostat comparison of the two 2026-09-17 -40 C squished measurements.

  CONSTRUCT 1  fresh from electropol          L0 3.8 mm, 3.5 x 0.120 mm
  CONSTRUCT 2  the same construct after its first FORCE + LENGTH runs, squashed again
               in the press                   L0 3.0 mm, 2.8 x 0.100 mm

Run order on the day: FORCE 1 (12:14) -> LENGTH 1 (13:10) -> re-squash -> FORCE 2 (14:55)
-> LENGTH 2 (15:51). Every run is 2 CV cycles, +1 -> -1 -> +1 V at 2.5 mV/s, 1600 s/cycle.
All four PalmSens exports are complete (4034 pts/scan, turning point at index 2017).

Actuation numbers are read from
../8.17.26_no_fix_decell_tissue_experiments/cv_force_length_per_cycle.csv, which
cv_nofix_force_length_analysis.py writes; run that first. Final-cycle convention:
FORCE = cycle 2 for both; LENGTH = cycle 1 for construct 1 (its scope log stops at
2276 s) and cycle 2 for construct 2.

Charge is also given per footprint area (L0 x W) - the film coats the construct, so a
smaller construct passes less charge for the same film quality. Footprint is a proxy;
the real wetted/coated area is not measured.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

POT_DIR = "potentiostat_readings/"
PER_CYCLE = "../8.17.26_no_fix_decell_tissue_experiments/cv_force_length_per_cycle.csv"
SCAN_RATE_V_PER_S = 0.0025
N_CYCLES = 2

CONSTRUCTS = [
    dict(key="09.17 -40C SQUISHED", name="construct 1 - fresh from electropol",
         short="1: fresh", L0=3.8, W=3.5, T=0.120, colour="#0f8b8d",
         files={"FORCE": "9.17.26-neg40C-squished-1000um-ALONG-FORCE.csv",
                "LENGTH": "9.17.26-neg40C-squished-1000um-ALONG-LENGTH.csv"},
         final={"FORCE": 2, "LENGTH": 1}),
    dict(key="09.17 -40C RE-SQUISHED", name="construct 2 - squashed again",
         short="2: re-squashed", L0=3.0, W=2.8, T=0.100, colour="#c05621",
         files={"FORCE": "9.17.26-neg40C-squished-secondtime-afterelectropol-1000um-ALONG-FORCE.csv",
                "LENGTH": "9.17.26-neg40C-squished-secondtime-afterelectropol-1000um-ALONG-LENGTH.csv"},
         final={"FORCE": 2, "LENGTH": 2}),
]
CYCLE_LS = {1: ":", 2: "-"}


def load_scans(path):
    """PalmSens CV export -> one frame per scan with t, v, i_uA and the sweep leg."""
    d = pd.read_csv(POT_DIR + path, encoding="utf-16", skiprows=5)
    out = []
    for k in range(N_CYCLES):
        v = pd.to_numeric(d.iloc[:, 2 * k], errors="coerce").values
        i = pd.to_numeric(d.iloc[:, 2 * k + 1], errors="coerce").values
        m = ~(np.isnan(v) | np.isnan(i))
        v, i = v[m], i[m]
        dt = np.abs(np.diff(v)).sum() / SCAN_RATE_V_PER_S / (len(v) - 1)
        turn = int(np.argmin(v))
        out.append(pd.DataFrame(dict(t=np.arange(len(v)) * dt, v=v, i_uA=i,
                                     leg=np.where(np.arange(len(v)) <= turn,
                                                  "cathodic", "anodic"))))
    return out


def scan_metrics(s):
    q_ox = np.trapezoid(np.clip(s["i_uA"], 0, None), s["t"]) / 1000.0     # mC
    q_red = -np.trapezoid(np.clip(s["i_uA"], None, 0), s["t"]) / 1000.0
    cat = s[s["leg"] == "cathodic"]
    an = s[s["leg"] == "anodic"]
    # ignore the first/last 0.1 V of each leg, where the switching transient sits
    cat_in = cat[cat["v"].between(-0.9, 0.9)]
    an_in = an[an["v"].between(-0.9, 0.9)]
    ic = cat_in["i_uA"].idxmin()
    ia = an_in["i_uA"].idxmax()
    return dict(Q_ox_mC=q_ox, Q_red_mC=q_red, Q_red_over_ox=q_red / q_ox,
                i_start_uA=s["i_uA"].iloc[0],
                i_cat_peak_uA=cat_in.loc[ic, "i_uA"], E_cat_peak_V=cat_in.loc[ic, "v"],
                i_an_max_uA=an_in.loc[ia, "i_uA"], E_an_max_V=an_in.loc[ia, "v"])


# ------------------------------------------------------------------ numbers ---
act = pd.read_csv(PER_CYCLE)
rows, scans = [], {}
order = 0
for c in CONSTRUCTS:
    foot = c["L0"] * c["W"]
    for run in ("FORCE", "LENGTH"):
        order += 1
        sc = load_scans(c["files"][run])
        scans[(c["key"], run)] = sc
        for k, s in enumerate(sc, start=1):
            m = scan_metrics(s)
            a = act[(act["sample"] == c["key"]) & (act["run"] == run) & (act["cycle"] == k)]
            rows.append(dict(construct=c["short"], run=run, run_order=order, cycle=k,
                             footprint_mm2=foot, area_mm2=c["W"] * c["T"], **m,
                             Q_ox_per_mm2=m["Q_ox_mC"] / foot,
                             Q_red_per_mm2=m["Q_red_mC"] / foot,
                             swing=a["swing"].iloc[0] if len(a) else np.nan,
                             unit=a["unit"].iloc[0] if len(a) else "",
                             normalised=a["normalised"].iloc[0] if len(a) else np.nan,
                             norm_unit=a["norm_unit"].iloc[0] if len(a) else "",
                             cycle_complete=bool(a["complete"].iloc[0]) if len(a) else None,
                             final_cycle=(k == c["final"][run])))
res = pd.DataFrame(rows)
pd.set_option("display.width", 250, "display.max_columns", 30)
print(res.round(4).to_string(index=False))
res.round(5).to_csv("cv_20260917_squished_potentiostat_comparison.csv", index=False)

fin = res[res["final_cycle"]].set_index(["construct", "run"])
print("\n=== construct 2 / construct 1, final cycles ===")
for run, col in [("FORCE", "normalised"), ("LENGTH", "normalised"),
                 ("FORCE", "Q_red_mC"), ("LENGTH", "Q_red_mC"),
                 ("FORCE", "Q_red_per_mm2"), ("LENGTH", "Q_red_per_mm2")]:
    a, b = fin.loc[("1: fresh", run), col], fin.loc[("2: re-squashed", run), col]
    print(f"  {run:6s} {col:14s}: {a:9.3f} -> {b:9.3f}  ({b / a:.2f}x)")
# actuation per unit reduction charge, final cycles
for run in ("FORCE", "LENGTH"):
    for con in ("1: fresh", "2: re-squashed"):
        r = fin.loc[(con, run)]
        print(f"  {run:6s} {con:15s}: {r['normalised']:.3f} {r['norm_unit']} per "
              f"{r['Q_red_mC']:.0f} mC = {r['normalised'] / r['Q_red_mC'] * 100:.3f} "
              f"{r['norm_unit']}/100 mC")

# ------------------------------------------------------------------- figure ---
plt.rcParams.update({"figure.dpi": 130, "font.size": 10})
fig = plt.figure(figsize=(17, 11.5))
gs = fig.add_gridspec(2, 6, height_ratios=[1.15, 1], hspace=0.38, wspace=1.1)

# row 1: i-vs-E, both constructs overlaid, one panel per run type
for j, run in enumerate(("FORCE", "LENGTH")):
    ax = fig.add_subplot(gs[0, 3 * j:3 * j + 3])
    for c in CONSTRUCTS:
        for k, s in enumerate(scans[(c["key"], run)], start=1):
            ax.plot(s["v"], s["i_uA"] / 1000.0, color=c["colour"], ls=CYCLE_LS[k],
                    lw=1.8 if k == 2 else 1.2,
                    label=f"{c['name']}, cycle {k}")
    ax.axhline(0, color="k", lw=0.5, alpha=0.5)
    # CV convention: -1 V on the left, +1 V on the right (the sweep starts at +1 V)
    ax.set(xlabel="Measured potential (V)", ylabel="current (mA)")
    ax.set_title(f"{run} run - i vs E  (dotted = cycle 1, solid = cycle 2)", fontsize=10.5)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.8, loc="upper right")

# row 2a: charge per scan in run order, squash marked
ax = fig.add_subplot(gs[1, 0:2])
TICKS = [f"{r.run[0]} #{r.construct[0]}\nc{r.cycle}" for r in res.itertuples()]
x = np.arange(len(res))
cols = [next(c["colour"] for c in CONSTRUCTS if c["short"] == r.construct)
        for r in res.itertuples()]
ax.bar(x - 0.2, res["Q_ox_mC"], 0.4, color=cols, ec="k", lw=0.5, label="Q$_{ox}$")
ax.bar(x + 0.2, res["Q_red_mC"], 0.4, color=cols, ec="k", lw=0.5, hatch="///", alpha=0.75,
       label="Q$_{red}$ (hatched)")
ax.axvline(3.5, color="k", ls="--", lw=1)
ax.text(3.6, ax.get_ylim()[1] * 0.80, "re-squashed", fontsize=8, va="top")
ax.set_xticks(x, TICKS, fontsize=7.5)
ax.set_ylabel("charge per scan (mC)")
ax.set_xlabel("F = FORCE run, L = LENGTH run, #construct, cycle", fontsize=8)
ax.set_title("charge per scan, in run order", fontsize=10.5)
ax.grid(alpha=0.3, axis="y")
ax.legend(fontsize=8, loc="upper right")

# row 2b: reversibility
ax = fig.add_subplot(gs[1, 2:4])
ax.plot(x, res["Q_red_over_ox"], color="0.4", lw=1, zorder=1)
ax.scatter(x, res["Q_red_over_ox"], c=cols, s=70, ec="k", lw=0.5, zorder=2)
for xi, v in zip(x, res["Q_red_over_ox"]):
    ax.annotate(f"{v:.2f}", (xi, v), xytext=(0, 7), textcoords="offset points",
                ha="center", fontsize=7.5)
ax.axhline(1, color="k", lw=0.6, ls=":")
ax.axvline(3.5, color="k", ls="--", lw=1)
ax.set_xticks(x, TICKS, fontsize=7.5)
ax.set_ylim(0, 1.15)
ax.set_ylabel("Q$_{red}$ / Q$_{ox}$")
ax.set_title("charge balance (1 = fully reversible)", fontsize=10.5)
ax.grid(alpha=0.3)

# row 2c: final-cycle actuation vs charge, both normalisations
ax = fig.add_subplot(gs[1, 4:6])
fin_r = fin.reset_index()
width = 0.36
metrics = [("FORCE", "stress (kPa)"), ("LENGTH", "strain (%)")]
for j, (run, ylab) in enumerate(metrics):
    axm = ax if j == 0 else ax.twinx()
    for i2, c in enumerate(CONSTRUCTS):
        r = fin.loc[(c["short"], run)]
        xpos = j + (i2 - 0.5) * width
        axm.bar(xpos, r["normalised"], width, color=c["colour"], ec="k", lw=0.5,
                hatch="" if run == "FORCE" else "..")
        cyc = CONSTRUCTS[i2]["final"][run]
        axm.text(xpos, r["normalised"], f"{r['normalised']:.3g}\n(c{cyc}, "
                 f"{r['Q_red_mC']:.0f} mC)", ha="center", va="bottom", fontsize=7.3)
    axm.set_ylabel(ylab)
    axm.set_ylim(0, fin_r.loc[fin_r.run == run, "normalised"].max() * 1.45)
ax.set_xticks([0, 1], ["FORCE -> stress\n(left axis)", "LENGTH -> strain\n(right axis)"])
ax.set_title("final-cycle actuation (label: cycle, Q$_{red}$)", fontsize=10.5)
ax.grid(alpha=0.3, axis="y")

handles = [plt.Rectangle((0, 0), 1, 1, color=c["colour"]) for c in CONSTRUCTS]
fig.legend(handles, [f"{c['name']}  (L0 {c['L0']}, {c['W']} x {c['T']} mm; "
                     f"area {c['W'] * c['T']:.3f} mm$^2$, footprint {c['L0'] * c['W']:.1f} mm$^2$)"
                     for c in CONSTRUCTS],
           loc="upper center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 0.955), frameon=False)
fig.suptitle("2026-09-17 -40 C squished construct - potentiostat runs before vs after "
             "re-squashing (2.5 mV/s, +1 -> -1 -> +1 V, 2 cycles each)",
             fontweight="bold", fontsize=13)
fig.savefig("cv_20260917_squished_potentiostat_comparison.png", bbox_inches="tight")
print("\nsaved cv_20260917_squished_potentiostat_comparison.png / .csv")
