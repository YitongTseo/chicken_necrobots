"""
Where the 2026-08 samples land against every previously measured sample.

Extends 7.28_electropol_experiments_new_cell/cv_20260729_vs_all_samples.py with four
more points: the 2026-06-22 needle-thru slice, both no-fix samples, and the 2026-08-25
freeze-dried formalin-FIXED slice.

The 08.25 freeze-dried sample is drawn with its own marker (a purple hexagon) because it
is not the same kind of point as the rest:
  * it is FORCE-only - no LENGTH run exists, so it has stress and force but no strain and
    no displacement. It is plotted on the two panels it has data for and left off the
    other two rather than imputed, and it is dropped from the strain ranking.
  * at 1.328 mm^2 it lands INSIDE the formalin fitted range (1.26 - 1.74 mm^2), unlike
    the no-fix pair at 0.54 / 0.64 mm^2. It is therefore the first real interpolation
    test of that fit rather than an extrapolation.
  * it is formalin-fixed like the 6.16 set, but freeze-dried, which none of the 6.16 set
    were. It is NOT added to the formalin fit - the dashed line is still the same 5
    points it always was, so the line and this point stay independent.

All values are FINAL-CYCLE (cycle 3) swings, and every point has measured geometry.
All three 08.xx numbers come from cv_force_length_per_cycle.csv, i.e. from measured
potentiostat potential rather than a synthesized triangle - the no-fix pair shifts by
<1% from the synthesized version, which is itself a check on the earlier reconstruction.

2026-09-14: added the 2026-08-27 freeze-dried, NO-fix, ACETIC ACID slice (L0 3.2 mm,
3.5 x 0.2020 mm = 0.707 mm^2), drawn as a green pentagon and now the highlighted point.
Every scatter point is labelled "MM.DD  short condition" so the figure reads on its own.
08.27 differs from every other point in two ways that matter for comparison:
  * its values are CYCLE 2, not cycle 3 - both scope logs stopped before cycle 3
    finished (FORCE 4236 s, LENGTH 3453 s of the 4800 s protocol);
  * no PalmSens export exists, so its potential is the synthesized protocol triangle
    (which matched the measured exports of 08.18/08.21/08.25 to <1%).
Cycles 2 -> 3 moved by 3% or less for 08.18/08.21/08.25, but 08.27 FORCE was still RISING
(11.9 -> 14.8 mN, and the partial cycle 3 had already reached 15.9 mN), so its force and
stress are probably a slight underestimate of a settled value. Its strain FELL cycle 1 -> 2
(1.86 -> 1.43 %), so that one may still be settling downward. Polymerised at -30 C.

2026-09-14 (later): added the 2026-09-12 SQUISHED formalin-fixed slice, also -30 C
(L0 3.2 mm, 2.4 x 0.1080 mm = 0.259 mm^2, the smallest tissue cross-section yet), drawn
as a pink plus and now the highlighted point. Its PalmSens exports turned up later,
so its potential and current are MEASURED; the swings did not move.
Its FORCE log is complete, so force/stress are CYCLE 3 (21.1 mN; cycle 2 was 20.9);
its LENGTH log stops at 3385 s, so displacement/strain are CYCLE 2 (0.0602 mm; cycle 1
was 0.0650). Its 81 kPa stress is ~3.5x anything else measured, which stretches the
stress axis - most of the gain is the tiny area, since raw force (21 mN) is mid-pack.

2026-09-17: added the 2026-09-17 SQUISHED slice polymerised at -40 C, measured fresh from
electropol (L0 3.8 mm, 3.5 x 0.120 mm = 0.420 mm^2), drawn as a teal cross and labelled
"-40C squished" as requested; it is now the highlighted point. Unlike 08.27 / 09.12 its
potential and current are MEASURED (PalmSens exports exist). The run was only TWO cycles,
so force/stress are CYCLE 2 (4.98 mN; cycle 1 was 5.17), and its LENGTH log stops at
2276 s, so displacement/strain are CYCLE 1 (0.0164 mm) - the only complete LENGTH cycle.
The same construct was then squashed again (L0 3.0, 2.8 x 0.100 mm) and re-run; that
second measurement is in cv_force_length_per_cycle.csv but deliberately NOT plotted here.

2026-09-29: added the 2026-09-29 SQUISHED, DRIED slice (L0 4.0 mm, 1.8 x 0.0550 mm =
0.099 mm^2, the smallest cross-section yet at 0.38x the 09.12 one), drawn as a red triangle
and now the highlighted point. Two-cycle run, both scope logs complete, so force/stress AND
displacement/strain are CYCLE 2 (10.9 mN, 0.0254 mm). No PalmSens export exists yet, so
its potential is the synthesized protocol triangle, as for 08.27.
Its 110 kPa is the new stress record, but that is the area talking: raw force (10.9 mN)
is mid-pack and about half of 09.12's 21.1 mN. A 0.055 mm thickness also carries the
largest relative measurement error of any sample - 0.01 mm of caliper error moves the
stress by 18 %.
Its FORCE cycle 1 (25.3 mN) is NOT an actuation swing: the trace sheds 31 mN of pretension
in one smooth step at 600-800 s and jumps 2.8 mN at 805 s. Cycle 2 shows neither.

2026-09-29 (later): the 09.29 thickness was CORRECTED to 0.1050 mm (not 0.0550), so its
area is 0.189 mm^2 and its cycle-2 stress is 57.7 kPa, not 110 kPa - the paragraph above is
kept as a record but its stress numbers are superseded. 09.12's 81 kPa is the stress
record again. Force, displacement and strain do not depend on thickness and are unchanged.
Also added 09.29 TAKE 2 (L0 4.0 mm, 2.7 x 0.1470 mm = 0.397 mm^2), drawn as a gold
inverted triangle and now the highlighted point. Same protocol: two cycles, both logs
complete, synthesized potential, values are CYCLE 2 (17.9 mN, 0.0272 mm). Its FORCE cycle 1
(33.7 mN) repeats take 1's artefact - pretension collapses at 600-800 s with a 50 mV step
at 737.6 s - so it is not an actuation swing either.

2026-10-07: added the first two samples cycled in LiTFSI / propylene carbonate, both squished
and polymerised at -40 C: 09.30 NOT dried (L0 3.6 mm, 3.1 x 0.1570 mm = 0.487 mm^2), a
blue-violet left triangle, and 10.01 DRIED (L0 2.3 mm, 4.3 x 0.1085 mm = 0.467 mm^2), a
dark-green right triangle; both are highlighted. Two-cycle runs, all four scope logs
complete, so every value is CYCLE 2 (09.30: 18.6 mN, 0.0486 mm; 10.01: 4.95 mN, 0.0178 mm).
No PalmSens export exists, so the potential is the synthesized +1 -> -1 -> +1 V triangle -
an ASSUMPTION that the LiTFSI-PC runs used the aqueous window. The swing is a max-min over
the cycle, so it does not depend on the voltage limits, only on the 1600 s cycle length,
which the traces confirm.
These two are the only points NOT in the aqueous electrolyte, and their loops are double-
humped (two maxima per cycle), so their swing is the envelope of a figure-eight rather than
a single expansion/contraction stroke - not strictly the same quantity as the other points.

2026-10-15: `--no-litfsi` redraws the figure as it stood BEFORE the LiTFSI-PC runs - the
09.30 / 10.01 points are dropped from every panel, ranking and correlation, and the two
09.29 dried takes become the highlighted pair. Output goes to the 9.29 folder as
cv_20260929_dried_vs_all_samples_preLiTFSI.png / .csv; the default run is unchanged.

Caveats worth keeping in view:
  * The correction pipelines differ slightly. The 6.16 formalin notebooks and the 6.22
    needle-thru notebooks use a global linear-slippage fit across all three scans; the
    07.20 / 07.29 / 08.18 / 08.21 runs use per-cycle creep removal.
  * The 07.29 numbers here use its OWN measured geometry (L0 4.0, W 5.0, T 0.2230),
    not the borrowed 07.20 geometry that its CV script falls back on.
  * 08.18 and 08.21 are the only points processed WITHOUT formalin fixation (08.25 is
    fixed), and at 0.540 / 0.640 mm^2 their cross-sections are half the previous
    smallest (07.20, 1.08 mm^2), so they extend the area axis well below the fitted
    range - read the formalin trend line there as extrapolation, not interpolation.
  * 08.25 is the counter-check to that caveat: it sits INSIDE the fitted range and still
    comes in at 0.27x the predicted stress, so the fit's over-prediction on the 08.xx
    samples is not merely an artefact of extrapolating below the range.
  * 08.25's cycle 1 loop runs the opposite way round from cycles 2-3: its first-cycle
    creep transient (135.6 -> ~120 mN) is 3x the actuation signal and decays
    nonlinearly, so per-cycle LINEAR creep removal leaves a curved residual. The cycle-3
    value used here is unaffected (5.45 / 5.49 mN on cycles 2 / 3).
  * 08.21 differs from 08.18 in electropolymerisation current (0.1 mA) and is slightly
    thicker (0.160 vs 0.135 mm). Its FORCE run bled off 58% of its pretension, which
    wrecks cycle 1 (27.4 mN swing vs 8.40 for cycles 2-3); the final-cycle value used
    here is the stable one.
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# 6.16.26 formalin set: values read from geometry_correlation.ipynb (executed outputs)
FORMALIN = pd.DataFrame([
    dict(label="1-day",    L0=7.0,  W=4.0, T=0.360, force_mN=13.8403, disp_mm=0.0247),
    dict(label="2-day",    L0=9.0,  W=2.8, T=0.450, force_mN=23.5770, disp_mm=0.0477),
    dict(label="3-day t1", L0=5.0,  W=3.1, T=0.426, force_mN=11.8312, disp_mm=0.0331),
    dict(label="3-day t2", L0=11.0, W=2.5, T=0.696, force_mN=8.0013,  disp_mm=0.0122),
    dict(label="4-day",    L0=11.0, W=3.4, T=0.374, force_mN=29.1361, disp_mm=0.0780),
])
# 6.22.26 needle-thru: geometry from needle_thru_sizes.csv, swings from
# needle_thru_vs_2day_comparison.ipynb (7.30 mN, 0.2671 % strain over L0 = 7 mm)
NEEDLE = pd.DataFrame([
    dict(label="needle-thru", L0=7.0, W=2.7, T=0.808, force_mN=7.3000, disp_mm=0.0187),
])
PRIOR = pd.DataFrame([
    dict(label="07.20 1000um", L0=3.2, W=4.0, T=0.2700, force_mN=12.7911, disp_mm=0.0259),
    dict(label="07.29 ALONG",  L0=4.0, W=5.0, T=0.2230, force_mN=22.8683, disp_mm=0.0524),
])
# both no-fix runs - cycle 3 of cv_nofix_per_cycle.csv (measured potential)
NEW = pd.DataFrame([
    dict(label="08.18 NO-FIX", L0=2.2, W=4.0, T=0.1350, force_mN=4.9818, disp_mm=0.0140),
    dict(label="08.21 NO-FIX 0.1mA", L0=2.3, W=4.0, T=0.1600,
         force_mN=8.4015, disp_mm=0.0262),
])
# 8.25.26 freeze-dried, formalin-FIXED, ALONG - cycle 3 of cv_force_length_per_cycle.csv.
# Geometry measured 2026-08-26. FORCE run only, so strain/displacement are genuinely
# absent, not zero.
FIXED_FD = pd.DataFrame([
    dict(label="08.25 F-D FIXED", L0=3.0, W=4.5, T=0.2950,
         force_mN=5.4906, disp_mm=np.nan),
])
# 8.27.26 freeze-dried, NO fix, acetic acid, ALONG - CYCLE 2 of cv_force_length_per_cycle.csv
# (last complete cycle on both logs; potential synthesized). Geometry given 2026-09-14.
ACETIC = pd.DataFrame([
    dict(label="08.27 ACETIC NO-FIX", L0=3.2, W=3.5, T=0.2020,
         force_mN=14.7520, disp_mm=0.0459),
])
# 9.12.26 squished, formalin-fixed, -30 C - force cycle 3 / displacement cycle 2 of
# cv_force_length_per_cycle.csv (last complete cycle per log). Geometry given 2026-09-14.
SQUISHED = pd.DataFrame([
    dict(label="09.12 SQUISHED FIXED", L0=3.2, W=2.4, T=0.1080,
         force_mN=21.0930, disp_mm=0.0603),
])
# 9.17.26 squished, -40 C, fresh from electropol - force CYCLE 2 (last of a 2-cycle run) /
# displacement CYCLE 1 (LENGTH log stops at 2276 s) of cv_force_length_per_cycle.csv.
# Measured potential. Geometry given 2026-09-17. The re-squashed re-run is not plotted.
NEG40 = pd.DataFrame([
    dict(label="09.17 -40C SQUISHED", L0=3.8, W=3.5, T=0.1200,
         force_mN=4.9828, disp_mm=0.0164),
])
# 9.29.26 squished, DRIED - force and displacement both CYCLE 2 (last of a 2-cycle run,
# both logs complete) of cv_force_length_per_cycle.csv. Potential synthesized.
# Geometry given 2026-09-29.
DRIED = pd.DataFrame([
    dict(label="09.29 SQUISHED DRIED", L0=4.0, W=1.8, T=0.1050,
         force_mN=10.9057, disp_mm=0.0254),
])
# 9.29.26 squished, DRIED, TAKE 2 - same bookkeeping as take 1 (cycle 2 of 2, synthesized
# potential). Geometry given 2026-09-29.
DRIED2 = pd.DataFrame([
    dict(label="09.29 SQUISHED DRIED TAKE 2", L0=4.0, W=2.7, T=0.1470,
         force_mN=17.9304, disp_mm=0.0272),
])
# 9.30.26 / 10.01.26 squished, -40 C, cycled in LiTFSI-PC (not dried / dried) - force and
# displacement both CYCLE 2 (last of a 2-cycle run, all logs complete) of
# cv_force_length_per_cycle.csv. Potential synthesized. Geometry given 2026-10-07.
LITFSI_WET = pd.DataFrame([
    dict(label="09.30 LiTFSI-PC NO-DRY", L0=3.6, W=3.1, T=0.1570,
         force_mN=18.6204, disp_mm=0.0486),
])
LITFSI_DRY = pd.DataFrame([
    dict(label="10.01 LiTFSI-PC DRIED", L0=2.3, W=4.3, T=0.1085,
         force_mN=4.9523, disp_mm=0.0178),
])
FOCUS = ("09.30 LiTFSI-PC NO-DRY", "10.01 LiTFSI-PC DRIED")   # newest points, highlighted
NO_LITFSI = "--no-litfsi" in sys.argv     # redraw as if the LiTFSI-PC runs hadn't happened
if NO_LITFSI:
    FOCUS = ("09.29 SQUISHED DRIED", "09.29 SQUISHED DRIED TAKE 2")
    LITFSI_WET, LITFSI_DRY = LITFSI_WET.iloc[0:0], LITFSI_DRY.iloc[0:0]
OUT = ("../9.29.26_squished_dried_tissues/cv_20260929_dried_vs_all_samples_preLiTFSI"
       if NO_LITFSI else "cv_nofix_vs_all_samples")
SPECIAL = "08.25 F-D FIXED"       # force-only, its own marker everywhere

# date + one/two-word condition, used for every on-plot point label
TAG = {
    "1-day":    "06.18  1-day formalin",
    "2-day":    "06.15  2-day formalin",
    "3-day t1": "06.17  3-day formalin",
    "3-day t2": "06.19  3-day formalin #2",
    "4-day":    "06.16  4-day formalin",
    "needle-thru":  "06.22  needle-thru",
    "07.20 1000um": "07.20  1000um slice",
    "07.29 ALONG":  "07.29  new cell",
    "08.18 NO-FIX": "08.18  no-fix",
    "08.21 NO-FIX 0.1mA": "08.21  no-fix 0.1mA",
    "08.25 F-D FIXED":    "08.25  freeze-dried fixed",
    "08.27 ACETIC NO-FIX": "08.27  acetic acid, -30C",
    "09.12 SQUISHED FIXED": "09.12  squished, -30C",
    "09.17 -40C SQUISHED": "-40C squished",
    "09.29 SQUISHED DRIED": "09.29  squished, dried",
    "09.29 SQUISHED DRIED TAKE 2": "09.29  dried, take 2",
    "09.30 LiTFSI-PC NO-DRY": "09.30  LiTFSI-PC, not dried",
    "10.01 LiTFSI-PC DRIED": "10.01  LiTFSI-PC, dried",
}

for df in (FORMALIN, NEEDLE, PRIOR, NEW, FIXED_FD, ACETIC, SQUISHED, NEG40, DRIED, DRIED2,
           LITFSI_WET, LITFSI_DRY):
    df["area_mm2"] = df["W"] * df["T"]
    df["stress_kPa"] = df["force_mN"] / df["area_mm2"]      # 1 mN/mm^2 = 1 kPa
    df["strain_pct"] = df["disp_mm"] / df["L0"] * 100.0

allx = pd.concat([FORMALIN, NEEDLE, PRIOR, NEW, FIXED_FD, ACETIC, SQUISHED, NEG40, DRIED, DRIED2,
                  LITFSI_WET, LITFSI_DRY], ignore_index=True)
allx["tag"] = allx["label"].map(TAG)
NEWEST = pd.concat([NEW, FIXED_FD, ACETIC, SQUISHED, NEG40, DRIED, DRIED2,
                    LITFSI_WET, LITFSI_DRY], ignore_index=True)
prev = pd.concat([FORMALIN, NEEDLE, PRIOR], ignore_index=True)
cols = ["label", "L0", "W", "T", "area_mm2", "force_mN", "disp_mm",
        "stress_kPa", "strain_pct"]
pd.set_option("display.width", 220, "display.max_columns", 20)
print("=== all samples (final-cycle swings) ===")
print(allx[cols].round(4).to_string(index=False))

for _, row in NEWEST.iterrows():
    print(f"\n=== where {row['label']} ranks ===")
    for m in ["strain_pct", "stress_kPa", "force_mN", "disp_mm", "area_mm2"]:
        if pd.isna(row[m]):
            print(f"  {m:11s}: n/a - FORCE run only, no {m} measured")
            continue
        pool = allx.dropna(subset=[m])
        rank = int((pool[m] > row[m]).sum()) + 1
        others = pool[pool.label != row["label"]][m]
        print(f"  {m:11s}: {row[m]:8.4f}  -> rank {rank} of {len(pool)}"
              f"   (all others {others.min():.4f} - {others.max():.4f})")

print("\n=== area correlations ===")
for resp in ["strain_pct", "stress_kPa", "force_mN", "disp_mm"]:
    pool = allx.dropna(subset=[resp])
    a = stats.pearsonr(FORMALIN["area_mm2"], FORMALIN[resp])
    b = stats.pearsonr(pool["area_mm2"], pool[resp])
    print(f"  {resp:11s} vs area:  formalin-only r={a[0]:+.3f} (p={a[1]:.3f}, n=5)"
          f"   all samples r={b[0]:+.3f} (p={b[1]:.3f}, n={len(pool)})")

print("\n=== out-of-sample check: fit on the 5 formalin samples, predict the 08.xx points ===")
print("    (08.18 / 08.21 / 08.27 / 09.12 / 09.17 / 09.29 / 09.30 / 10.01 are extrapolation - below the fitted area range;")
print("     08.25 is interpolation - inside it)")
for _, row in NEWEST.iterrows():
    print(f"  -- {row['label']} --")
    for resp, unit in [("strain_pct", "%"), ("stress_kPa", "kPa"),
                       ("force_mN", "mN"), ("disp_mm", "mm")]:
        if pd.isna(row[resp]):
            print(f"     {resp:11s}: n/a - FORCE run only")
            continue
        xk = "L0" if resp == "disp_mm" else "area_mm2"
        sl, ic, r, p, se = stats.linregress(FORMALIN[xk], FORMALIN[resp])
        pred = sl * row[xk] + ic
        obs = row[resp]
        ratio = f"{obs/pred:.2f}x" if pred > 0 else "n/a (pred <= 0)"
        print(f"     {resp:11s} vs {xk:9s}: predicted {pred:8.4f} {unit:4s}, "
              f"observed {obs:8.4f} {unit:4s}  ({ratio} predicted)")

print("\n=== 08.21 (0.1 mA electropol) vs 08.18, the matched no-fix pair ===")
a = NEW[NEW.label == "08.18 NO-FIX"].iloc[0]
b = NEW[NEW.label == "08.21 NO-FIX 0.1mA"].iloc[0]
for m, unit in [("strain_pct", "%"), ("stress_kPa", "kPa"),
                ("force_mN", "mN"), ("disp_mm", "mm"), ("area_mm2", "mm^2")]:
    print(f"  {m:11s}: {a[m]:8.4f} -> {b[m]:8.4f} {unit:5s} ({b[m]/a[m]:.2f}x)")

# ============================== FIGURE ======================================
from adjustText import adjust_text

plt.rcParams.update({"figure.dpi": 130, "font.size": 10})

GROUPS = [
    (FORMALIN,                    "formalin-fixed 1-4 day (6.16)", "#2b6cb0", "o", 95),
    (NEEDLE,                      "needle-thru (6.22)",            "#718096", "s", 120),
    (PRIOR,                       "07.20 / 07.29 decell",          "#dd6b20", "D", 150),
    (NEW,                         "08.18 / 08.21 no-fix",          "#c05621", "*", 330),
    (FIXED_FD,      "08.25 freeze-dried FIXED (force only)",       "#7d5ba6", "h", 300),
    (ACETIC, "08.27 acetic acid no-fix, -30C (cycle 2)",           "#2f855a", "p", 330),
    (SQUISHED, "09.12 squished fixed, -30C",                       "#d53f8c", "P", 330),
    (NEG40,    "09.17 -40C squished (2-cycle run)",                "#0f8b8d", "X", 330),
    (DRIED,    "09.29 squished, dried (2-cycle run)",              "#c53030", "^", 330),
    (DRIED2,   "09.29 squished, dried TAKE 2 (2-cycle run)",       "#b7791f", "v", 330),
    (LITFSI_WET, "09.30 LiTFSI-PC, -40C, not dried (new, 2-cycle run)", "#5a4fcf", "<", 360),
    (LITFSI_DRY, "10.01 LiTFSI-PC, -40C, dried (new, 2-cycle run)",     "#22543d", ">", 360),
]
COLOUR = {}
for df, _, col, _, _ in GROUPS:
    for lb in df["label"]:
        COLOUR[lb] = col

fig, axes = plt.subplots(2, 3, figsize=(21.0, 12.5))
PANELS = [
    (axes[0, 0], "area_mm2", "strain_pct", "cross-section area (mm$^2$)",
     "Strain swing (%)", True),
    (axes[0, 1], "area_mm2", "stress_kPa", "cross-section area (mm$^2$)",
     "Stress swing (kPa)", True),
    (axes[0, 2], "L0", "disp_mm", "gauge length L0 (mm)",
     "Displacement swing (mm)", False),
    (axes[1, 0], "area_mm2", "force_mN", "cross-section area (mm$^2$)",
     "Force swing (mN)", True),
]

# labels the repeller keeps parking on top of a marker: (panel y key, label) -> (x, y, ha)
MANUAL_LABEL = {("force_mN", "07.20 1000um"): (0.78, 19.6, "left"),
                ("force_mN", "09.29 SQUISHED DRIED TAKE 2"): (-0.18, 15.6, "left"),
                ("stress_kPa", "08.27 ACETIC NO-FIX"): (0.02, 27.0, "left"),
                ("stress_kPa", "07.29 ALONG"): (0.95, 34.0, "right"),
                ("stress_kPa", "07.20 1000um"): (1.02, 6.0, "right"),
                ("stress_kPa", "08.21 NO-FIX 0.1mA"): (0.02, 15.5, "left"),
                ("force_mN", "09.17 -40C SQUISHED"): (0.02, 1.8, "left"),
                ("strain_pct", "09.29 SQUISHED DRIED"): (-0.22, 0.95, "left"),
                ("disp_mm", "09.29 SQUISHED DRIED"): (4.3, 0.0385, "left"),
                ("force_mN", "09.30 LiTFSI-PC NO-DRY"): (0.02, 25.0, "left"),
                ("strain_pct", "09.30 LiTFSI-PC NO-DRY"): (-0.15, 1.62, "left"),
                ("strain_pct", "10.01 LiTFSI-PC DRIED"): (-0.15, 1.12, "left")}
if NO_LITFSI:   # without the LiTFSI points the repeller parks this one on 06.17's label
    MANUAL_LABEL[("disp_mm", "09.29 SQUISHED DRIED")] = (5.3, 0.041, "left")

for ax, xk, yk, xlab, ylab, fitline in PANELS:
    marks = []
    for df, lab, col, mk, sz in GROUPS:
        if NO_LITFSI and "LiTFSI" in lab:
            continue
        sub = df.dropna(subset=[xk, yk])
        if sub.empty:            # force-only point on a strain/displacement panel
            continue
        marks.append(ax.scatter(sub[xk], sub[yk], s=sz, color=col, marker=mk, ec="k", lw=0.6,
                   zorder=12 if "LiTFSI" in lab else
                          11 if "TAKE 2" in lab else
                          10 if lab.startswith("09.29") else
                          9 if lab.startswith("09.17") else
                          8 if lab.startswith("09.12") else
                          7 if lab.startswith("08.27") else
                          6 if lab.startswith("08.25") else
                          5 if lab.startswith("08.") else 4, label=lab))
    ymax = allx[yk].max() * 1.18
    if fitline:
        sl, ic, rr, pp, se = stats.linregress(FORMALIN[xk], FORMALIN[yk])
        xs = np.linspace(allx[xk].min() * 0.90, allx[xk].max() * 1.05, 50)
        ax.plot(xs, sl * xs + ic, ls="--", color="#2b6cb0", lw=1.6, alpha=0.8,
                label=f"fit on formalin only (r={rr:+.2f})")
        # shade the region below the fitted range
        lo = FORMALIN[xk].min()
        if allx[xk].min() < lo:
            ax.axvspan(ax.get_xlim()[0], lo, color="0.85", alpha=0.45, zorder=0)
            ax.text(0.015, 0.03, "extrapolated\n(below fitted range)",
                    transform=ax.transAxes, fontsize=6.8, va="bottom", color="0.35")
    # every point gets "date  condition"; adjustText keeps the formalin cluster legible
    pts = allx.dropna(subset=[xk, yk])
    # start each label just right of its marker, on a faint white backing, so the
    # repeller never leaves text sitting underneath a (large) marker
    dx = 0.035 * (allx[xk].max() - allx[xk].min())
    texts = [ax.text(r[xk] + dx, r[yk], r["tag"], fontsize=7.6, va="center",
                     color=COLOUR[r["label"]], zorder=9,
                     fontweight="bold" if r["label"] in FOCUS else "normal",
                     bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
             for _, r in pts.iterrows() if (yk, r["label"]) not in MANUAL_LABEL]
    for _, r in pts.iterrows():
        if (yk, r["label"]) in MANUAL_LABEL:
            tx, ty, ha = MANUAL_LABEL[(yk, r["label"])]
            ax.annotate(r["tag"], (r[xk], r[yk]), xytext=(tx, ty), ha=ha, va="center",
                        fontsize=7.6, color=COLOUR[r["label"]], zorder=9,
                        fontweight="bold" if r["label"] in FOCUS else "normal",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
                        arrowprops=dict(arrowstyle="-", color="0.55", lw=0.6))
    ax.margins(x=0.12)
    if yk == "stress_kPa":
        # 09.12's 81 kPa is ~3.5x the next point; on a linear axis every other sample
        # collapses into the bottom sixth, so stress alone gets a log axis
        ax.set_yscale("log")
        ax.set_ylim(allx[yk].min() * 0.6, ymax * 1.3)
        ylab = ylab + " - log scale"
    else:
        ax.set_ylim(0, ymax)      # swings are magnitudes; don't let the fit drag it below 0
    adjust_text(texts, x=pts[xk].values, y=pts[yk].values, ax=ax, force_static=(0.8, 1.2), expand_axes=False,
                expand=(1.3, 1.6), force_text=(0.4, 0.6),
                arrowprops=dict(arrowstyle="-", color="0.55", lw=0.6))
    if FIXED_FD[yk].isna().all():
        ax.set_title(f"08.25 freeze-dried fixed absent here - FORCE run only",
                     fontsize=7.6, color="#7d5ba6", pad=6)
    ax.set(xlabel=xlab, ylabel=ylab)
    ax.grid(alpha=0.3)
    if xk == "area_mm2" and yk == "stress_kPa":
        handles, labels = ax.get_legend_handles_labels()

# --- ranked bars: the direct "where does it fit" read -----------------------
for ax, key, ylab in [(axes[1, 1], "strain_pct", "Strain swing (%)"),
                      (axes[1, 2], "stress_kPa", "Stress swing (kPa)")]:
    r = allx.dropna(subset=[key]).sort_values(key, ascending=False).reset_index(drop=True)
    bars = ax.bar(range(len(r)), r[key], color=[COLOUR[lb] for lb in r["label"]],
                  ec="k", lw=0.6)
    ax.axhline(prev[key].median(), color="k", ls=":", lw=1.2,
               label=f"06.xx-07.xx median = {prev[key].median():.3g}")
    for i, (b, v) in enumerate(zip(bars, r[key])):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3g}", ha="center",
                va="bottom", fontsize=7.5,
                fontweight="bold" if r["label"][i] in FOCUS else "normal")
    ax.set_xticks(range(len(r)))
    ax.set_xticklabels(r["tag"], rotation=40, ha="right", fontsize=7.5)
    ax.set_ylabel(ylab)
    pool = allx.dropna(subset=[key])
    rk = {lb: int((pool[key] > pool.loc[pool.label == lb, key].iloc[0]).sum()) + 1
          for lb in pool["label"]}
    names = (("09.29 dried take 1", "09.29 dried take 2") if NO_LITFSI else
             ("09.30 LiTFSI-PC not dried", "10.01 LiTFSI-PC dried"))
    ax.set_title(f"ranked - {names[0]} is #{rk[FOCUS[0]]}, {names[1]} "
                 f"is #{rk[FOCUS[1]]}, 09.12 squished is "
                 f"#{rk['09.12 SQUISHED FIXED']}, of {len(pool)}",
                 fontsize=9.5)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=7.2)
    ax.margins(y=0.14)

newest = ("Every sample measured BEFORE the LiTFSI-PC runs vs cross-section area - newest: "
          "09.29 dried takes 1 / 2 (red / gold triangles; synthesized potential)" if NO_LITFSI else
          "Every measured sample vs cross-section area - newest: 09.30 / 10.01 LiTFSI-PC "
          "(blue-violet / dark-green side triangles; synthesized potential)")
fig.suptitle(newest + "\n"
             "last complete cycle (cycle 3, except 08.27 both & 09.12 length = cycle 2: "
             "logs stopped early; 09.17 force = cycle 2 of 2, length = cycle 1; "
             + ("09.29 runs" if NO_LITFSI else "09.29, 09.30 & 10.01 runs") + " = cycle 2 of 2), "
             "geometry measured for every point;  08.25 is FORCE-only",
             fontweight="bold", fontsize=13)
fig.legend(handles, [l.replace(" (r=", "  (stress r=") for l in labels],
           loc="upper center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, 0.945),
           frameon=False, markerscale=0.7)
fig.tight_layout(rect=[0, 0, 1, 0.915])
fig.savefig(OUT + ".png", bbox_inches="tight")
out = allx[["tag"] + cols].rename(columns={"tag": "date_condition"})
out.round(5).to_csv(OUT + ".csv", index=False)
print(f"\nsaved {OUT}.png and {OUT}.csv")
