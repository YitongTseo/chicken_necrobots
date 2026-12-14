# 11.03.26 BIG DATA MARATHON — four-sample electro-mechanical comparison

Four samples, one piece each (n = 1 per group so far), run through the same scripted PalmSens-4 protocol on the
Aurora lever, once in FORCE (isometric) mode and once in LENGTH (isotonic) mode, with the GW Instek scope logging
the lever output continuously (`ch2_MEAN_V`, ~0.49 s per sample). Analysis by Claude, 2026-11-09.

| sample | folder tag | day | Aurora piece L0 x W x T (mm) | FORCE run | LENGTH run |
|---|---|---|---|---|---|
| pure PPy film | pure_ppy | 2026-11-03 | 5.2 x 3.9 x 0.021 | 15:05-17:55 | 12:04-14:40 (ran first) |
| PPy-infused muscle, AGAINST grain | against | 2026-11-04 | 4.0 x 3.8 x 0.11 | 15:21-18:03 (2nd try) | 18:31-21:31 |
| raw decell ECM, no PPy (control) | decell | **2026-11-06** (files say 11.05) | 3.6 x 4.6 x 0.024 | 12:41-15:23 | 15:25-18:34 |
| PPy-infused muscle, ALONG grain | along | 2026-11-07 | 2.8 x 4.2 x 0.0845 | 12:03-14:45 | 14:47-17:48 |

Protocol (same for all, pure-PPy LENGTH run is the older v1 variant): OCP 300 s -> CV 5 mV/s (conditioning) -> CV 2.5, 5,
10 mV/s (1 scan), 20, 50, 100, 200 mV/s (2 scans), +-1 V -> MultiStep +-1 V with 5 s (x10 cycles), 10, 20, 50 s (x3),
100, 200 s (x2), 1500 s (x1) holds -> OCP 300 s. PalmSens stamps are ~10 s LATE vs the scope PC on every run
(-8.5 .. -11 s from cross-correlation; the decell runs, which cannot actuate, use -10 s).

## Folder layout
```
code/                 marathon_pipeline.py (v2, per-run analysis), samples.py (registry: files, dimensions, sign),
                      run_all_samples.py, compare_samples.py, eis_before_after.py, eis_fits.py, headline_figure.py, creep_baseline_check.py, instron_analysis.py, compare_j_Q.py, build_walkthrough.py
                      legacy_20261103/   the 11.03 pure-PPy scripts + pipeline v1 (ran from the folder root, old layout)
potentiostat_readings/  PSTrace exports (UTF-16). Drop new exports here.
scope_logs/             scope logger CSVs (copies also sit in ../utils/). Drop new logs here.
instron_readings/       Bluehill CSV stubs (see "missing data")
reference/              Harjo et al. PLoS ONE 2020 figure screenshots (D_ox / v_ox definitions)
results/<sample>/       FORCE_* and LENGTH_*: timeline, cv_scan_rate, square_wave_traces/summary (png), tables (csv), summary.txt
results/comparison/     compare_*.png, compare_headline_figure.png (table as bars), compare_headline_table.csv, creep_baseline_check.*, creep_global_fits.png
results/instron/        instron_table.csv, instron_cycles.csv, instron_pull_curves.png, instron_cycles.png, instron_summary.png
results/eis/            eis_table.csv, eis_spectra.csv, eis_before_after.png
results/legacy_20261103/  outputs of the 11.03 scripts
```
Run (from anywhere): `/opt/miniconda3/bin/python code/run_all_samples.py && python code/eis_before_after.py && python code/compare_samples.py && python code/creep_baseline_check.py`.
To add a sample: new entry in `code/samples.py` (files, L0/W/T, `length_sign`), then rerun.

## Conventions
* FORCE: 113.4 mN/V since 2026-11-17 evening (was 56.7; Yitong: the setup changed, force reads about half -> x2 until a proper recalibration), 1.25 V = no load; force UP = tension = film contracting (physical, unambiguous). Stress = mN / (W x T) = kPa.
* LENGTH: 536.9 um/V magnitude since 2026-11-17 evening (was 413; Yitong: setup changed, 1.3x more strain expected; exact recalibration pending). The lever dial calibration never fixed the DIRECTION. Sign per mount: pure PPy +1 (slack test
  2026-11-03); ALONG and AGAINST +1 from `length_sign="auto"` (the film must shorten at -1 V, as every FORCE run shows force
  rising at -1 V); decell +1 ASSUMED (no actuation to decide from). Strain = um / L0.
* Volumetric charge density Q_V = cathodic charge / (L0 x W x T) in C/cm3; current density per volume in A/cm3.
* Baseline (creep) removal, square waves: straight chord between consecutive same-phase anchors (start of each +1 V half
  step) = piecewise linear per cycle; swing = max - min inside the cycle. CVs: straight line through scan start/end.
  Alternatives (none, one line per block, global linear / log / sqrt) are evaluated in `creep_baseline_check.py`.
* Blocks whose PSTrace stamp lies outside the scope-log window are dropped (the exports made after 11-04 carry a stray
  "Cyclic Voltammetry [1]" stamped 2026-11-04 12:35:17 from the aborted AGAINST run, plus decell conditioning scans).
* Scope dropouts (|dV| > 0.02 V vs a 5-point rolling median, 0-3 per log) are replaced by the median. DENOISING (added
  2026-11-09 on request): 5-point running median + Savitzky-Golay (order 2, window 0.15 x half step for steps, 2 % of the
  scan time for CVs, 3..61 samples) before swings are measured; `swing_unsmoothed_norm` keeps the raw-signal value. Samples after the
  closing OCP (+10 s) are discarded (unclamping jumps).

## EIS
Only three spectra were exported properly (pure PPy before/after, ALONG before). The files named
`11.04.26-EIS-AGAINST-...` and `11.05.26-EIS-unactuated-rawdecell.csv` contain CVs, not EIS. All nine spectra survive as
unlabeled 67-row tables appended under the first column block of the CV/MultiStep exports (PSTrace appends every EIS of
the session); `eis_before_after.py` recovers and assigns them by export time (assignment cross-checked against the three
proper exports: identical). Caveat (corrected 2026-11-18, Yitong): every spectrum follows a 300 s open-circuit rest and is
run at the rest potential measured at the start of the sweep; the protocol ends at -1 V, so the after OCP is 0.5-0.9 V below
the before one and still drifting 13-16 mV/min -> Idc positive before, negative and growing after. Before/after differences
mix material change with oxidation state / DC bias. Next time: longer rest (OCP drift < 1 mV/min) or a conditioning hold to
the same potential before both spectra.
`eis_fits.py` (primary): Randles with a CPE double layer and a finite-length reflective Warburg, Rs + [CPE || (Rct + Z_Wo)]
(R-Wo), fitted over a FREQUENCY WINDOW (default 0.02 Hz .. 20 kHz, `F_WINDOW`, per-spectrum `F_OVERRIDE`) because the
highest- and lowest-frequency points are poorer quality; excluded points are drawn hollow. 0.7-3.4 % rms. Variants kept in
eis_fits.csv: semi-infinite Warburg (R-W), free Warburg exponent (R-Wo-n), and an extra high-frequency arc (HF+R-Wo,
dotted in the Nyquist figure). CPE exponents sit at the 0.5 bound (depressed arcs); the no-bottom-clamp AGAINST spectrum
is excluded. tau_W -> D_app = (T/2)^2 / tau.
`guide_figures.py` -> guide_swing_vs_f.png and guide_j_Q_vs_f.png (the two steering plots: strain/stress swing vs f and j/Q vs f,
square waves and CVs in separate panels). `compare_j_Q.py` -> compare_j_Q.png / compare_j_Q_bars.png / compare_j_Q_table.csv: volumetric j (peak and plateau) and
Q_V, and strain/stress normalised by both. `build_walkthrough.py` -> results/walkthrough/index.html (+ files.json for
the artifact publish), a captioned page through every figure.

## Missing / ambiguous data (as of 2026-11-09)
1. **Instron:** the Bluehill CSVs are empty stubs; the raw `.id_tcyclic` binaries arrived 2026-11-09 (incl. the ALONG
   actuated test, `20211107_213136_ALONG_actuated-...0.0965mmthick`; measured 0.0845 mm used) and are decoded by
   `code/instron_analysis.py` -> `results/instron/`. Method: 20 cycles to 300 mN then ramp to failure, 1.5 mm/min.
   Both AGAINST pieces broke during the FIRST loading ramp (208 mN unactuated, 95 mN actuated): no cycles, UTS from a
   single ramp that started under 45 mN pretension. ALONG-unactuated ends with a 2.5 s rise to 11 N when the crosshead
   stopped at 2.62 mm (long after the 30 % failure; ignored). Load-cell zero at 0 mm is -17..-138 mN; stresses are
   reported raw and zero-corrected. Instron PC clock says year 2021. Extra 10.14 files (paper-towel control etc.) and
   two 0-byte aborted runs are not used.
2. Dimension disagreements: AGAINST actuated Instron file name says 3 mm wide x 4 mm long x **0.12** mm vs typed
   3 mm long x 4 mm wide x **0.11** mm (typed value used, consistent with the Aurora piece). Typed ALONG actuated
   0.0845 mm has no file to disagree with. Decell and ALONG-unactuated file names agree with the typed values.
3. Decell day: every decell record is 2026-11-06; file names say 11.05.26.
4. AGAINST FORCE first try (12:21-15:17, export `...first-try-but-not-cmopleted.csv`, scope log
   `11.04.26_AGAINST_strain_failure_scope_log_20261104_130250.csv` with only 29 min of samples) is not analysed.
5. Duplicates removed from the folder root (byte-identical copies remain in potentiostat_readings/): EIS1, stress export,
   open-circuit, and `11.03.26-strain_potentials.csv` (= `11.03.26-strain_CVs.csv`). `11.03.26-strain_square_waves_pure_ppy.csv`
   is a second export of the same run (same size, different bytes).
6. Electropolymerisation chronopotentiometry exports (AGAINST 11.03 18:56, 14.2 h; ALONG 11.06 18:52, 16.2 h; a second
   pure PPy 11.04 22:23, 16.7 h) contain E vs t only: the applied current is not in the export.
7. Pure-PPy runs have no OCP bookends; its pre-protocol drift is therefore not available, and its post-protocol tail is a
   silent +1 V hold by PSTrace, not open circuit.

## Round 2 (n = 3 pieces), files sorted 2026-11-13
| sample | day | potentiostat export | scope logs | EIS (hidden tables) | status |
|---|---|---|---|---|---|
| pure PPy #2 | 2026-11-10 | `11.10.26-pureppy_DISTANCE_withthefinal1500secondrun-andfinalEIS.csv` (superset of the `..._DISTANC_andbeforethatFORCe...` export) | FORCE `..._FORCE_Ithinkbutitstops..._121738` (12:17-14:41); LENGTH `..._exceptforthe1500srun_144535` (14:45-16:43) + `..._last1500seconds_..._170930` (17:09-17:59) | before (Rs 264) + after (Rs 531) | FORCE run ABORTED after the conditioning CV and the 2.5 mV/s CV (12:22-13:03); LENGTH run complete but the 1500 s block was aborted at 2158 s (MA[6], 16:32) and redone (MA[7], 17:09, own scope log) |
| ALONG #2 | 2026-11-11 | FORCE `11.11.26-ALONG-FORCE.csv`; LENGTH `11.11.26-ALONG-DISPLACMENT_andfinalEIS.csv` (also holds the FORCE blocks) | FORCE `..._111452` (11:14-13:55, complete copy from utils); LENGTH `..._135736` (13:57-17:08) | before (Rs 199) + after (Rs 465) | complete |
| AGAINST #2 | 2026-11-12 | FORCE `11.12.26-AGAINST-FORC.csv`; LENGTH export MISSING (analysed with the FORCE export as a BORROWED schedule: stamps shifted by the scope-start difference, re-synced on the lever; strain is real, i/Q/j are NaN) | FORCE `..._113023` (11:30-14:11, copied from utils; the 31 s `..._112944` false start is in scope_logs/aborted/); LENGTH `..._141400` (14:14-17:36) | before (Rs 196); after NOT exported | LENGTH potentiostat export and the after-EIS still need exporting from PSTrace |
| decell #2 | - | - | - | - | not run yet |
Electropolymerisation: `11.10.26-chronopotentio-pureppy-30C.csv` (two CP runs, 11.07 18:21 and 11.09 16:31, 16.7 h each),
`11.11.26-chronopotentio-ALONG_0.075mApercm2.csv` (11.10 18:45, 15.2 h), `11.12.26-chronopotentio-AGAINST.csv` (11.11 17:35,
16.7 h, after a 1104 s false start). Applied current is still not in the exports (0.075 mA/cm2 is in the ALONG file name).
`potentiostat_readings/single_curve_exports/` holds the 48 numbered `-110.csv .. -157.csv` files PSTrace wrote one per
measurement (11.10: -110..-121, 11.11: -122..-145, 11.12: -146..-157); every one of them is a block already contained in the
combined exports above. `potentiostat_readings/pssession/` holds four PSTrace autosaves (`-10..-13.pssession`, JSON), each
containing only the MultiStep [4] (100 s hold) measurement of its run: duplicates too.
No Instron files and no piece dimensions have arrived for round 2. The 11.10 "EIS-pureppy" export contains CVs + OCP (the EIS
is a hidden table), same as in round 1.

### Round 2 analysis (2026-11-13)
Registered in `code/samples.py` as `pure_ppy_2`, `along_2`, `against_2` (ORDER2) with the 2026-11-13 dimensions
(PPy #2 4.2 L x 3.2 W x 0.0235 T; ALONG #2 2.7 x 3.5 x 0.13; AGAINST #2 4.8 x 5.7 x 0.155 mm). Protocol: -30 C, 0.15 mA/cm2
(the ALONG chronopotentiometry file name says 0.075 mA/cm2 - unresolved). Pipeline additions: `Config.scope` may be a list
of logs merged on absolute timestamps (PPy #2 LENGTH), `Config.exclude_meas` drops blocks (PPy #2 MA[6], the 1500 s block
aborted at 2158 s and redone as MA[7]); despike now uses an 11-point median. PalmSens stamps are ~5-7 s late in round 2
(vs ~10 s in round 1). `compare_rounds.py` -> results/comparison/rounds_{swing_vs_f,j_Q_vs_f,step_traces,headline_bars}.png
+ rounds_table.csv. EIS session B (11.07-11.12) hidden tables -> 5 new spectra; `eis_fits.F_OVERRIDE` narrows ALONG #2
before to 0.1 Hz-20 kHz (Idc wandered below 0.1 Hz).
Headline (100 s steps): strain PPy 0.27 -> 2.09 %, ALONG 0.20 -> 1.09 % (new length scale); stress ALONG 9.2 -> 46 kPa, AGAINST 21.6 -> 8.0 kPa (new force scale);
Q_V ALONG unchanged (~160 C/cm3), AGAINST #2 only 38 C/cm3 (thick piece). Stress per Q_V: ALONG 0.030 -> 0.139, AGAINST
0.182 -> 0.210 kPa per C/cm3 (new force scale).

### Borrowed schedule (2026-11-13) and Instron vs actuation
`Config.pot_stamp_shift_s` / `pot_borrowed` (set by `run_all_samples.py` from `runs[mode]["borrowed_schedule_from"]`): when a run
has a scope log but no potentiostat export, another run of the identical protocol supplies the block sequence and step signs.
Stamps are shifted by the difference of the two scope starts and then synced as usual (AGAINST #2 LENGTH synced at -5.25 s vs
-4.75 s for its own FORCE run). All current/charge columns of that run are NaN. The 5 mV/s conditioning CV of AGAINST #2
LENGTH contains a clamp disturbance at ~400 s (CH2 to 1.0 V), so its 3.9 % "swing" is not actuation.
`code/instron_vs_actuation.py` -> `results/instron/instron_vs_actuation.png`, `blocked_stress_check.png`,
`instron_vs_actuation_table.csv`: round-1 pieces only (n = 3). Blocked stress / (E x free strain): PPy 0.35-0.66 (100 s),
ALONG 0.14-0.26, AGAINST > 1 because its ramp-only Instron modulus (piece broke in the first ramp) is not representative.

## ALONG #3 (2026-11-14) and the 1000-cycle endurance test (2026-11-14 19:15 -> 11-15 06:29)
Third ALONG piece: FORCE marathon 13:12-15:55 (`11.14.26-ALONG_FORC.csv` / `..._FORCE_scope_log_20261114_131232.csv`), LENGTH
marathon 15:56-19:02 (`11.14.26-ALONG-DISTANCE_FINALEIS.csv` also holds the FORCE blocks / `..._DISTANCE_scope_log_20261114_155646.csv`),
then the endurance test on the same mount: `11.15.26_ALONG_1K_LONGTERMTEST.csv` (one MultiStep block, +/-0.7 V per Yitong (not in the export), +0.7 V first, 20 s per phase,
1000 cycles, 0.5 s sampling, CE potential recorded; `_backup.csv` is byte-identical except the export stamp) with scope log
`11.15.26_ALONG_LONGTERM_TEST_scope_log_20261114_191514.csv` (14.0 h: 11.2 h powered + 2.9 h cell off). Registered as `along_3`
with measured dimensions (3.5 x 2.8 x 0.097 mm). Named "ALONG 3 - 1000 cycle". Script `code/longterm_1k_analysis.py` -> `results/along_3_1000cycle/along3_1000cycle_*`.
Findings: the PalmSens time axis is nominal but its real step time on the scope clock WANDERS (40.14-40.77 s per nominal 40 s,
1.06 % long on average; ripple stops at scope t 40435 s), so one fitted period mis-cuts cycles by up to 7 s mid-run. Cycle edges are
tracked in a sliding 10-cycle window (`along3_1000cycle_timebase.png`); `along3_1000cycle_chunks.png` shows five consecutive cycles
at nine points through the run end to end. Cycle-to-cycle swing scatter (10 %, lag-1 autocorr 0.09) is white noise on the max-min metric. Counter electrode hits the +10 V compliance limit during the +0.7 V phase
from cycle 530 (5.95 h), clipped for 52 % of the phase by the end: swing retention 68 % and |Q-| 71 % over 1000 cycles, but 116 %
and 92 % up to cycle 529. Efficiency (um per mC) 96 % retained. Charge balance 0.75-0.8, net +10.8 C. Creep +24.3 um (new length scale), near-linear,
continues unpowered (+5 um in 2.9 h) -> mechanical, under the lever load. Swing only 1.1 um (marathon 20 s block at +/-1 V of the same piece 3 h earlier: 2.5 um).

## 2026-11-16 update: dimensions, round-2 Instron, one-pagers
Dimensions (Yitong 2026-11-16): ALONG 11.14 (= `along_3`) 2.8 W x 3.5 L x 0.097 T; ALONG 11.11 re-measured 3.5 W x 3.0 L x 0.13 T ->
`along_2` uses the mean L0 2.85; AGAINST 11.12 re-measured 5.8 W x 3.3 L x 0.155 T -> `against_2` uses the mean 5.75 W x 4.05 L
(the two length measurements disagree by 45 %; strain and Q_V scale with 1/L0). ALONG #3 EIS before (Rs 49) / after (Rs 539) and
AGAINST #2 after (Rs 358) came out as hidden tables #7-#9 of `11.14.26-ALONG-DISTANCE_FINALEIS.csv` (10 tables, cumulative).
Round-2 Instron binaries: PPy #2 unactuated `20211110_213658-...3.2mmwide` (+ second unactuated piece `20211110_212246-...2.5mmwide`,
state `unactuated_b`), actuated `20211110_220754-...`; ALONG #2 actuated `20211111_203859-...` only (`201336/201644/201740/203059test/
203715` are empty or 0-point attempts); AGAINST #2 unactuated `20211112_204326-...`, actuated `20211112_211351-...`. The 11.11-11.12
tissue tests use step codes cycles=5/hold=3/pull=4 (round 1: 3,6/4/5) and have ~2 s logging gaps on the loading legs, so
`instron_analysis.py` now classifies phases by behaviour, finds cycle legs from load peaks, and falls back to a whole-cycle secant for E_cyc.
`code/one_pager.py` -> `results/one_pagers/<sample>.png` (one page per sample; also copied to `results/<sample>/one_pager.png`).
`code/instron_vs_actuation.py` now covers six pieces. `compare_rounds.py` shows ALONG #2 and #3 side by side.

## Pair comparisons (2026-11-16): `code/compare_pairs.py`
`results/along_comparisons/` (along_2 vs along_3; ALONG #1 deliberately excluded) and `results/against_comparisons/` (against vs
against_2): the per-sample figure set (`<MODE>_timeline`, `_cv_scan_rate`, `_square_wave_traces`, `_square_wave_summary`) with
the runs overlaid (blue = earlier piece, orange = later; PAIR colours), plus `<MODE>_square_wave_swing.csv`, `<MODE>_cv_scan_rate.csv`
and `summary.txt` with side-by-side tables and ratios. Third group `results/along_vs_against/` (along_2, along_3, against,
against_2): ALONG blue / AGAINST orange, earlier piece solid, later dashed; GROUPS entries carry their own colours and line styles.
Each group also gets `EIS_before_after.png` (raw Nyquist + HF zoom + Bode, before solid / after dashed), `EIS_spectra.csv` (raw rows
from results/eis/eis_spectra.csv) and `EIS_table.csv` (Z' at 50 kHz, Z'/-Z'' at 10 mHz, R-Wo fit Rs/Rct); only before/after stages are drawn. Also
`EIS_before_after_area_normalised.png` / `_table_area_normalised.csv`: Z x wetted area (whole piece wetted per Yitong 2026-11-16,
A = 2LW + 2T(L+W)) in ohm cm2, plus C at 10 mHz per volume. The LF hooks in the after spectra are Idc drift (film still
re-equilibrating after the -1 V end of protocol); fits already exclude the lowest 7 points. Needs the pickles from `run_all_samples.py`, which now also store slim block
traces (`blocks`: E, i, edges) for the timeline overlay. To add the next ALONG piece: register it in `samples.py`, run
`run_all_samples.py <id>`, append the id to `GROUPS["along_comparisons"]`, rerun `compare_pairs.py along_comparisons`.
Findings: ALONG #3 = 55-65 % of ALONG #2's stress, 20-40 % of its strain, 2.1-2.7x its charge per volume. AGAINST #2 = 40-50 % of
AGAINST #1's stress and 35-55 % of its charge (similar stress per coulomb); in LENGTH equal at 20-50 s, 2.8x at 1500 s.
1000-cycle test re-analysed with TRACKED cycle edges (see above) after the overlay showed cycles sliding in phase.

## ALONG #4 (2026-11-16 evening)
`along_4`: 3.8 L x 3.0 W x 0.0935 T mm (thickness first reported 0.1015, corrected the same evening); FORCE `11.16.26-ALONG-FORCE.csv` /
`11.16.26_ALONG_FORCE_scope_log_20261116_115456.csv`, LENGTH `11.16.26-ALONG-DISTANC.csv` / `..._143845.csv`. EIS: one before and
TWO after sweeps back to back, orphan tables 1-3 of the DISTANC export (table 1 also in the FORCE export); stage names `before`, `after`,
`after (2nd sweep)`. `eis_fits.py` / `eis_global_fit.py` / `compare_pairs.eis_fig` carry the 2nd sweep (dotted). Added to
`GROUPS["along_comparisons"]` and `["along_vs_against"]` (3 ALONG: solid/dashed/dotted). No Instron yet. LENGTH log has a -1.3 % lever
jump at ~150 s before the first powered block (offset only).
Findings: same charge per volume as ALONG #2 at every hold (within 6 %), 80-115 % of its stress (72 vs 90 kPa at 1500 s, new force scale), 43-54 % of
its strain (1.16 vs 2.52 % at 1500 s, new length scale). EIS Rs 294 -> 857 (1st after) / 817 ohm (2nd). Neither after sweep hooks (Idc only -23 / -15 uA at
10 mHz) but the 2nd sweep is 5 % (50 kHz) to 18 % (10 mHz) below the 1st: still relaxing; quote the 2nd sweep, take a 3rd next time.

## AGAINST #1 removed from the comparisons (2026-11-16 evening)
Yitong: AGAINST #1 (11.04) was polymerised with the round-1 recipe (-40 C, 0.1 mA/cm2; round 2 is -30 C, 0.15 mA/cm2) and its lever
log is spiky, so it is out of `compare_pairs.py`: the `against_comparisons` group is gone (AGAINST #2 would be alone) and
`along_vs_against` is along_2/3/4 vs against_2. `results/against_comparisons/` deleted. The per-sample figures and the
round-1 four-sample comparison still include AGAINST #1.

## AGAINST #3 (2026-11-17)
`against_3`: 5.1 L x 6.0 W x 0.143 T mm (length first noted as 4.0, re-measured 5.1 the same evening); FORCE `11.17.26-AGAINST-FORCE.csv` / scope 11:48, LENGTH `11.17.26-AGAINST_DISTANCE_finalEIS.csv` / scope 14:40;
EIS before 11:28:30, after 17:21:56 and 17:40:12 (two sweeps back to back, as for ALONG #4). The LENGTH export's OCP[3] (14:39:24, a 60 s OCP
aborted before the scope started) is excluded so that OCP[4] is the start OCP. The instrument was adjusted during the second 50 mV/s scan of
the LENGTH run (scope t 4465-4470 s, lever ramps -19 um): `lever_jumps=[(4464.5, 4471.0)]` in the registry makes `marathon_pipeline` hold the
window flat and remove the offset from everything after it (logged as "LEVER JUMP", red dashed line on the timeline). Headline: FORCE 16.6 kPa at
100 s / 27.6 kPa at 1500 s (new force scale); LENGTH 0.53 % / 1.20 % (new length scale); stress 1.4-2.1x AGAINST #2 at 20-200 s holds but 0.7x at 1500 s, strain 1.5-2.3x and 0.54x. Rs 153 -> 376 / 361 ohm.
`results/against_comparisons/` (AGAINST #2 vs #3) is back, round-2 only; `along_vs_against/` now holds all five round-2 pieces.

## 1000-cycle test of ALONG #4 and the two-run comparison (2026-11-17)
`code/longterm_1k_analysis.py [along_3|along_4]` (default along_3) -> `results/<sample>_1000cycle/along<N>_1000cycle_*` (+ `_scope.npz`:
cleaned lever trace and tracked edges). ALONG #4: `11.16.26-ALONG-FORC-LONGTERM.csv` (LENGTH mode despite the name; holds an aborted
213-pt MultiStep 31 s before the real one, the longest block is used) + scope `..._LONGTERM_TEST_DISTANCE_scope_log_20261116_181217.csv`.
New in the script: lever glitches (> 25 um off a 100 s rolling median; ALONG #4 has one 600 um, 7 s dip at 1.86 h) are bridged linearly; the
tracked switch delay is searched over one period and unwrapped (it used to saturate at +-25 s for ALONG #4, giving 30-50 s "local periods").
ALONG #4: swing 2.47 -> 1.61 um (65 %, new length scale), |Q-| 108 %, efficiency 60 %, CE max +2.1 V (never at compliance), creep -0.2 % of L0.
`code/longterm_1k_compare.py` -> `results/along_1000cycle_comparison/{retention,chunks,whole_run}.png, per_cycle_binned.csv, summary.txt`:
% of initial (cycles 2-26 = 100 %), 25-cycle bins with sd error bars, raw close-ups side by side on one y scale. ALONG #4 starts at 2.3x
ALONG #3's swing with 0.44x the charge (5.3x the efficiency); retention 65 vs 68 % but ALONG #3 loses charge (compliance from cycle 530)
while ALONG #4 loses efficiency at constant charge.

## Potentiostat exports cleaned of carried-over data (2026-11-17)
PSTrace exports are cumulative: a LENGTH export also holds the day's FORCE blocks, and both hold spectra and blocks from earlier days
(the 11.17 files held ALONG #4's three spectra; the 11.14 files held ALONG #3's polymerisation of 11.12 and AGAINST #2's after spectrum;
the 11.05/11.06 decell files held an aborted AGAINST CV of 11.04 and the pure-PPy and AGAINST spectra). `code/clean_potentiostat_exports.py`
(dry run by default, `--apply` to rewrite) removes: spectra and blocks whose stamp date is not the file's own session date when they live in
a file of their own date (R1/R2); the day's FORCE blocks from the LENGTH export when byte-identical (R3); the stray 11.04 12:35:17 CV
everywhere except the first-try file (R4). Data that would survive nowhere was first written to its own file:
`11.12.26-EIS-extracted-1655.csv` (AGAINST #2 after spectrum) and `11.12.26-extracted-from-11.14.26-ALONG-DISTANCE_FINALEIS.csv`
(ALONG #3 polymerisation: 2 chronopotentiometries + 3 LSVs of 11.12 18:03-18:08). Every appended spectrum carries its own
"Date and time" line, so `eis_before_after.py` now reads spectra BY STAMP from each piece's own export (table `ASSIGN`); the stamps
confirmed every earlier assignment (AGAINST #2 after = 16:55:35, not ~17:40). Verified by rerunning every script before and after and
diffing `results/` (identical); the backup copy was then deleted.
**Damage and repair (same evening).** v1 of the cleaner column-filtered the appended impedance-section rows as well, so in files where
dropped blocks sat in the first eight columns the KEPT spectra were truncated or wiped (11.04 AGAINST-strain and second-try: 4 fields
left; 11.11 DISPLACMENT, 11.14 DISTANCE/FORC, 11.16 DISTANC, 11.17 DISTANCE: sections gone). This was only noticed after the backup
had been deleted. `code/repair_eis_sections.py` rebuilt every affected section from the pre-clean `eis_spectra.csv` snapshot (kept as
`potentiostat_readings/_eis_spectra_preclean_snapshot_20261117.csv`) in PSTrace's section format and appended it to the spectrum's
home file; `eis_before_after.py` then reproduces the snapshot exactly (all 1541 rows, zero difference). Eight spectra therefore have
reconstructed rather than original raw text (AGAINST #1 after 21:12:59; ALONG #2 after 16:39:10; ALONG #3 12:53:29 and 18:38:21;
ALONG #4 17:20:22 and 17:38:40; AGAINST #3 17:21:56 and 17:40:12) - numerically identical, cosmetic formatting differs (e.g. "0.01"
for "0.0100"). If the original text matters, re-export those spectra from the PSTrace session files. The cleaner now copies section
rows through untouched and asserts that no kept block shares a row with a kept section. Files named chronopot*/LSV*/LONGTERM* are archives and were not touched;
`11.10.26-pureppy_DISTANC_andbeforethatFORCebutthatwasjumbled.csv` is a strict subset of the `_withthefinal...` export and
`11.15.26_ALONG_1K_LONGTERMTEST_backup.csv` a byte copy, both left in place.

## PPy #2 revisited and the all-pieces thickness figure (2026-11-17 evening)
`pure_ppy_2` LENGTH: `lever_jumps=[(2301.5, 2310.0)]` (570 um dip inside the 2.5 mV/s scan, returns to the trend) -> 2.5 mV/s swing 3.79 %
(was 3.06 smoothed / 7.68 raw). The abandoned FORCE try (scope `11.10.26_pureppy_FORCE_Ithinkbutitstops...`, blocks OCP[1], CV[1] 5 mV/s,
CV[2] 2.5 mV/s inside the window) is registered as the FORCE run with `cv_rates={2: 2.5}` (no following block to infer the rate from)
and `pot_delta_s=-10` (no square waves to sync on); `marathon_pipeline` now tolerates CV-only runs (empty step tables, no square-wave
figures). Verdict: current fine (Q 269 / 353 C/cm3 vs 267 / 318 in the LENGTH run), force useless (1.3 MPa pretension lost during the
two scans, zero afterwards; force falls at -1 V) -> excluded from every stress figure (`SKIP` in `code/area_dependence.py`).
`results/comparison/strain_stress_vs_thickness{,_all}.png` + csv: strain/stress/charge vs thickness, ALONG+AGAINST only and all ten pieces.

## EIS stationarity cutoff and joint fits (2026-11-16)
`eis_fits.py`: per-spectrum drift cutoff (`drift_cutoff`: below 1 Hz, first point where Z' falls > 1 % under its running max with
the next point also below; f_min = max(window, that)); `f_drift_Hz` column added. Cause: rest potential still moving 13-16 mV/min
after a run (OCP end blocks), Idc grows through the sweep, Z' turns back -> hooks. After-spectrum 10 mHz capacitances unreliable.
`eis_global_fit.py` -> results/eis/eis_global_fit.{csv,png}: joint R-Wo fits sharing n (all / per material) and tau (per piece):
n pins at 0.5 everywhere (free or shared, no cost); shared tau costs <= 0.5 % rms (tau poorly determined on the cut windows).
Electrolyte resistance is NOT separable by fitting (series with piece contact); bound R_sol <= 48.8 ohm (along_3 before).
Rightward shift of every after spectrum = series resistance growth (piece + contact; oxidation state after the -1 V end of the protocol plus a 5 min rest vs as-made, and/or
degradation) - to separate, take the after EIS at the same oxidation state as the before.

## results/comparison retired, results/all_pieces added (2026-11-17 late)
`results/comparison/` (the round-1 four-sample comparison: compare_*, guide_*, creep_*, headline) was deleted and its scripts moved to
`code/legacy_20261103/` (compare_samples, compare_j_Q, guide_figures, headline_figure, creep_baseline_check). The walkthrough sections
built on them (guide, headline table, baseline, swing, traces, j and Q, kinetics) are gone. `results/all_pieces/` now holds: the new
`compare_pairs.py` group `all_pieces` (PPy #2, decell, ALONG #2-4, AGAINST #2-3, one colour each; PPy #1 dropped 2026-11-17 late at Yitong's request; PPy #2 LENGTH only),
`compare_rounds.py` outputs (rounds_*.png, rounds_table.csv, still read by one_pager.py and instron_vs_actuation.py) and the
`area_dependence.py` thickness figures (`strain_stress_vs_thickness{,_all}.png`, the latter 1500 s hold only).
`results/tissue_vs_decell/` (2026-11-17 late): compare_pairs group `tissue_vs_decell` = decell + ALONG #2-4 + AGAINST #2-3, no PPy film.

## Force gain doubled (2026-11-17 evening)
`Config.force_gain_mN_per_V` 56.7 -> 113.4 (exactly 2x; Yitong: "I changed the actual setup ... roughly double the force"). Every FORCE output
(stress swings, pretension, stress per coulomb, Instron-vs-actuation ratios) was regenerated; strains, charges, EIS and the 1000-cycle
tests are unaffected. Other folders (9.12 squished: 81 kPa) still use 56.7 mN/V. Replace the factor 2 with a weight calibration when possible.

## Length gain x1.3 (2026-11-17 evening)
`Config.length_gain_um_per_V` 413 -> 536.9 and `longterm_1k_analysis.GAIN` likewise (Yitong: "1.3x more strain is what we expect"). Every LENGTH
output (strain swings, lever um, 1000-cycle swings and creep, strain per coulomb, Instron-vs-actuation ratios) was regenerated; charges, stresses
(already x2) and EIS are unaffected; retention percentages and ratios unchanged. Other folders still use 413 um/V.

## Square-wave figures reorganised, slab fits on their own (2026-11-17 late)
`*_square_wave_traces.png` (per sample and per comparison group) now show only the raw lever signal after the per-cycle chord (no smoothed
lines, no fit overlays). `*_square_wave_summary.png`: the slab-collapse panel is replaced by swing per cathodic charge per volume vs
frequency, and the slab-fit amplitude markers are gone. New `results/<sample>/<MODE>_square_wave_slab.png` and
`results/<group>/<MODE>_slab_fits.png`: measured -1 V step responses vs their slab fits, the collapse onto the slab Fickian uptake curve
(dashed grey, x-axis focused on the data; fits with R2 >= 0.8 only), fitted tau and amplitude vs hold. The slab fit is now made on the
50, 100, 200 AND 1500 s holds (was 50-200). Model: d0 + s t + A [1 - (8/pi^2) sum exp(-(2n+1)^2 pi^2 t D/L^2)/(2n+1)^2], tau = L^2/(pi^2 D).
Square-wave summary (same evening, later): charge per step is now plotted in mC per step (not per volume) and SIGNED, plateau current
signed too (+1 V holds above zero, -1 V below; charge on a symlog axis), the CV points are off the swing-vs-frequency panel, and the panels
are spaced so titles and axes do not collide. Applies to the per-sample figures and to every compare_pairs group (per-run and by-type).
Slab fits on EVERY -1 V step (same evening, later; Yitong): holds >= 50 s keep the 4-parameter fit, holds < 50 s fix the creep slope at 0
(3 parameters, >= 8 points). Short holds only see the initial rise, so A and D/L^2 are nearly degenerate there and tau is poorly
constrained (R2 often < 0.8 at 5 s); figures show R2 >= 0.8 fits only in the collapse/tau panels and draw a power-law tau ~ hold^b per
type (a single-D slab would be flat, b = 0). Group slab figure: collapse + tau vs hold on top, measured-vs-fit per hold below; the
fitted-amplitude panel is gone.
`results/tissue_vs_decell_raw_data/` (2026-11-17 late): compare_pairs group with `raw=True` -> displacement in mm, force in mN (every *_norm
column and the normalised scope trace rescaled by new_norm/old_norm in `to_raw`); swing-per-charge panel per mC. Same six pieces, by type.
`*_slab_fits_first50s.png` (per comparison group, 2026-11-17 late): the same layout with every step of >= 50 s refitted on its FIRST 50 s
only, extrapolated over the whole hold. Fixed window -> tau ~ 20 s at every hold for ALONG and AGAINST alike; the whole-hold tau grows as
hold^0.4 only because a single-slab fit absorbs the slow tail. Checked on a synthetic two-mode response (12 s + 150 s): same behaviour.
First-50 s fits (final rule): 4-parameter model on the first 50 s, kept if R2 >= 0.8, tau <= 50 s and the slab term carries >= 30 % of the
change in the window; per-hold panels show at most 200 s. tau = 19-22 s at 50/100/200 s holds for ALONG and AGAINST. The 1500 s steps fail
the 30 % rule: their first 50 s is nearly linear (constant-current, rate-limited reduction after a long oxidation), not slab-like.
`code/eis_circuit.py` -> `results/eis/eis_circuit.png/.pdf` (2026-11-18): schematic of the R-Wo equivalent circuit with what each element is
(Rs = electrolyte + clamp contact + PPy electronic path, read at 50 kHz; CPE n pinned at 0.5 = porous transmission line; Rct; finite
reflective Warburg tau_W = L^2/D). Added at the top of the walkthrough's EIS section.
`code/eis_fit_overview.py` -> `results/eis/eis_fits_overview_round{1,2}.png` (2026-11-18): the R-Wo fit drawn on every spectrum, one row
per piece (Nyquist, HF zoom, Bode |Z|, phase), fitted values in the legend. Note for readers: `results/ecsa/circuit_simulation.png`
(other session) draws the SAME circuit with the CPE replaced by its effective ideal capacitance Cdl for the time-domain CV simulation.
`code/eis_model_compare.py` -> `results/eis/eis_model_compare.png` (2026-11-18): R-Wo (one arc) vs HF+R-Wo (two arcs) on phase + HF Nyquist.
The one-arc model misses the after-spectrum phase (1-2.6 deg rms on 3-10 deg phases; n at the 0.5 bound in 19/22 fits); the two-arc
model halves that and should be quoted for the after spectra. Under it: Rs after 290-740 ohm, plus an HF arc R1 150-455 ohm (8-115 before)
with nF-scale capacitance at 1-70 kHz = contact / thin resistive skin (where a clamp effect would show). Decell has an HF arc too.
EIS refit (2026-11-18): R-Wo CPE exponent floor 0.5 -> 0.2 in eis_fits.py and eis_global_fit.py (shared n now 0.35; 0.43 ALONG, 0.32
AGAINST, 0.36 PPy). After-spectrum phase error 1-2.6 -> 0.3-1.3 deg, |Z| rms 2-6 -> 0.4-2.7 %. n after = 0.2-0.4 (9/22 at the floor):
the flat CPE absorbs the HF arc, and Rs_fit falls 10-20 % below Z'(50 kHz) -> keep quoting the raw Rs. A modulus+phase-weighted
residual was tried and does not improve on the complex-weighted one.
`code/eis_summary_by_type.py` (2026-11-18) -> `results/eis/eis_params_by_type.png/.csv` (Rs raw + fitted, Rct, R_W, tau_W, n, C/vol at
10 mHz, C_W, C at 10 mHz; by type, before vs after, mean +- sd) and `capacitance_eis_vs_cv.png/capacitance_cv.csv` (EIS series C(f)
vs CV half-width/scan-rate at f = v/4 V). Hsu-Mansfeld Cdl dropped: meaningless for n < 0.5.
Transmission-line test (2026-11-18): Bisquert two-rail TL (Rs + R_ion, R_el, distributed CPE||Rct) fitted to all spectra
-> `results/eis/eis_transmission_line_test.csv`. Worse than R-Wo on 18/22 (phase 0.4-2.8 deg, |Z| 1.2-6.6 %), Rs 30-45 % under the
50 kHz value, R_el -> 0. Not adopted. The after spectra need the HF contact arc (HF+R-Wo), not a line.
EIS model decision (2026-11-18): `code/eis_models.py` = one arc (R-Wo) for BEFORE, two arcs (HF+R-Wo) for AFTER; used by
eis_fit_overview, eis_summary_by_type, compare_pairs (EIS tables: Rs_fit_ohm = Rs + R1 after) and build_walkthrough. eis_circuit.py now
draws both circuits + Nyquist sketches. by-type figure: n panel replaced by contact-arc R1 (two-arc fit on both stages).
`code/cv_capacitance.py` (2026-11-18) -> `results/all_pieces/cv_capacitance.png/.csv/_by_type.csv`: C = half-width/scan rate and
Q_cath/2 V, mF and F/cm3, per piece + per type. ALONG = AGAINST ~105-130 mF at 2.5 mV/s (PPy #2 ~48, decell 3-10); per volume
PPy 150 > ALONG 100-125 > AGAINST 28 > decell 8-24 F/cm3.
`code/ecsa_four_groups.py` (2026-11-18) -> `results/ecsa/ecsa_four_groups.png` + summary/runs/vs_rate CSVs: capacitance, ECSA
(C / 40 uF/cm2 assumed) and C per volume at 2.5 mV/s, four groups on the all_pieces set, mean +- sd across runs; lines vs rate.
`code/longterm_1k_showcase.py` (2026-11-18) -> `results/along_1000cycle_comparison/showcase.png/.pdf`: both 1000-cycle runs overlaid
(strain per cycle + rolling median, retention bins, raw 3-cycle windows at start/middle/end). whole_run.png top panel fixed (sharex bug).

## Round 3: 11.23-11.30 (added 2026-11-30): decell #2-#4, PPy #3-#4
Originals were dropped in `results/`, COPIED byte-identical to `scope_logs/` and `potentiostat_readings/` (the 11.23 `-makingsure` re-export, same curves, to
`potentiostat_readings/duplicates/`; three quail-wing exports to `../11.28.26_quail_wing_experiments/electrical_signals/`). Exports NOT cleaned (they still carry 11.16/11.17 spectra; everything is read by stamp).

| id | day | L0 x W x T (mm) | before EIS | after EIS (2 sweeps) | FORCE log starts with |
|---|---|---|---|---|---|
| decell_2 | 11.23 | 4.0 x 3.1 x 0.0825 | 10:47:43 | 16:36:48, 16:55:03 | 3 (not 2) 10 mV/s conditioning scans, OCP, EIS |
| pure_ppy_3 | 11.24 | 5.8 x 4.4 x 0.0575 | 12:42:59 | 18:43:08, 19:01:23 | OCP, EIS |
| pure_ppy_4 | 11.25 | 5.4 x 4.5 x 0.031 | 10:47:09 | 16:31:20, 16:49:35 | OCP, EIS |
| decell_3 | 11.27 | 3.4 x 3.8 x 0.0640 | 12:17:28 | 18:12:06, 18:30:21 | 2 conditioning scans, OCP, EIS |
| decell_4 | 11.30 | 3.4 x 3.9 x 0.043 | 10:41:55 | 16:28:37, 16:46:52 | 2 conditioning scans, OCP, EIS |

* Clock: PalmSens stamps are 170 s BEHIND the scope PC in this batch (PPy cross-correlation, all four runs; `CLOCK3` in samples.py). Decell uses exactly 170 s.
* FORCE lead-in: `start_meas` cuts and re-zeroes the log at the protocol's own start OCP; the cut part is drawn in `FORCE_lead_in.png`.
* Logs sampled at 0.25 s (0.49 s before): averaged to 0.5 s (`resample_dt`) so filters match. Brief lever bumps bridged without offset (`lever_dips`): PPy #3 FORCE 5305.5-5313.5 s, PPy #3 LENGTH 16.4-24.5 s, decell #3 LENGTH 2704.5-2721.5 s (raw log time).
* FORCE (113.4 mN/V) and LENGTH (536.9 um/V) gains assumed unchanged from 11.17; polymerisation recipe of PPy #3/#4 not recorded here.
* PPy #4 FORCE: 20 kPa/s drop at 400 s of the conditioning CV (exactly the -1 V turn). Pretension 1555 -> ~900 kPa; excluded conditioning scan only.
* New groups `pure_ppy_comparisons/`, `decell_comparisons/`; `eis_platinum.py` = bare platinum EIS of 11.25; `eis_fits_overview_round3.png`.
* compare_pairs `agg` now merges x within 2 % (9.995 vs 10 s holds used to split the type means).
* Known: `clean_potentiostat_exports.py` skips the LAST column pair (the final OCP) and crashes on `_eis_spectra_preclean_snapshot_20261117.csv` (UTF-8). Do not --apply before fixing.
* Not updated: Instron (no new tests), walkthrough page, paper_figures/.

**2026-12-01:** decell #1 removed from every comparison / pooled figure (`EXCLUDE_COMPARE` in samples.py and the group lists); decell = #2-#4. Its own folder, one-pager and the
per-piece EIS panels stay; the Instron tables still hold it (the only decell pulled). PPy #2 = LENGTH only: FORCE figures now say so instead of listing it in the title.

## Instron sort + ALONG line-up (2026-12-01)
`instron_readings/` sorted: 266 redundant files deleted (byte-identical copy verified at deletion, or 0-byte " copy"), 48 moved; log `instron_readings/_SORT_LOG_20261201.csv`. Pre-cleaning PSTrace exports
found there -> `potentiostat_readings/raw_uncleaned_originals/` (KEEP: the cleaner of 11.17 rewrote the working copies); psmethod/psscript -> `potentiostat_readings/protocol_methods/`; rest -> `set_aside_from_instron_20261201/`.
New Instron tests 11.24-11.30 (decell #2-#4, PPy #3-#4, unactuated decell ALONG/AGAINST) are NOT yet in `instron_analysis.py`. `code/instron_along_electropol.py` -> `results/instron/along_electropol_pulls.png`, `_table.csv`.
ALONG #4 11.16 21:47 is the unactuated strip (the actuated piece was on the lever, 1000-cycle run from 18:12). ALONG #3/#4 actuated had marathon + 1000 cycles; #1/#2 marathon only.

Decell Instron (2026-12-01): `code/instron_decell.py` -> `results/instron/decell_pulls.png`, `decell_table.csv`, `decell_summary.csv`. Same reduction as the marathon pieces. Unactuated ALONG = GOOD files only (Yitong);
213359 (unmarked), 222028 (MESSY) and 221321 (15 mN, no test) left out, raw files kept. Grip length 3 mm. `20211127_224033` = decell #3, actuated ALONG (confirmed by Yitong 2026-12-01; the file name carries 4.5 x 3 x 0.064 mm but not the sample or state). All actuated decells are ALONG (Yitong).

PPy #3/#4 pulls added to `instron_analysis.py` (2026-12-01). `code/instron_all_before_after.py` -> `results/instron/all_before_after.png` (+ `_zoom`, `_summary`, .csv): all categories, before/after, same axes. PPy #4 actuated is flagged "no failure" by the rule but its trace breaks at the end.

Cyclic part only: `code/instron_cyclic_all.py` -> `results/instron/cyclic_stress_strain.png`, `cyclic_force_strain.png`, `cyclic_per_cycle.png/.csv` (2026-12-01).

2026-12-01: cyclic figures re-zeroed per cycle at the 0-force crossing (slack cut, gauge length = taut length); `cyclic_stress_strain*.png` (+`_zoom`, `_conditioned` = no cycle 1); early breaks drawn dashed; force figure removed. Slack tails read -15..-30 mN.

2026-12-01: `code/instron_cyclic_table.py` -> `results/instron/cyclic_table.csv/.png`, `_groups.csv` (means at no / 15 % / 10 % settling cutoff), `_pairs.csv`, `cyclic_modulus_compare.png`. 222548 (not settled) and 200323 (tore on cycle 3; cycle 2 shown) are listed but not averaged.

2026-12-02 outliers: `code/instron_outliers.py` (Grubbs / MAD / Tukey on logs, >= 2 votes) removes PPy film #3 after and PPy ALONG #3 after; cleaned figures/tables (scripts with `--clean`) in `results/instron/outliers_removed/`; the full set stays in `results/instron/`.

2026-12-02: `code/fig_cyclic_modulus_loss.py` -> `results/instron/fig_cyclic_modulus_loss.png/.pdf` (+ `_own_axes`, data/summary csv). #0 (10.14) cycle labels corrected by +1 (loads 2-20); cyclic tables rerun.

2026-12-02: `code/fig_cyclic_bars.py` -> `results/instron/fig_cyclic_bars.png/.pdf` (settled values, bars) and `fig_cyclic_map.png/.pdf` (modulus vs energy loss).

2026-12-02: **ALONG #3 length re-measured 3.0 mm (was 3.5; Yitong).** Strain and per-volume values x 1.167; per-area values use the smaller face; FORCE stress, raw um/mC/ohm and % retention unchanged. Regenerated: every results file that depends on it (133, checked against a 3.5 mm control run). Supersedes the 3.5 mm in older notes above. Not regenerated: walkthrough page. Instron strips have their own dimensions (3.0 mm long already).

2026-12-02: PPy film #3 out of every Instron comparison, before and after (`EXCLUDE_INSTRON`, Yitong); raw files and `instron_table.csv` rows kept; outlier screen rerun.

## Mechanical analysis piece set (2026-12-03, Yitong)
The strips used for the mechanical analysis are listed, with their Instron files and dimensions, in `../paper_figures/mechanics_pieces.csv` and explained in
`../paper_figures/METHODS_NOTES.md` ("MECHANICAL ANALYSIS PIECE SET"). The source of truth is the DROP set in `../paper_figures/cyclic_table.py`.

## Round 4 (2026-12-09): PPy #5 (12.02), AGAINST #4 (12.04), two-muscle cell (12.05), PPy #6 (12.08) + RC test
Copied from the USB (originals untouched): exports to `potentiostat_readings/`, logs to `scope_logs/`, numbered single-curve exports -373..-471 and pssessions -29..-39 to
their subfolders, psmethod/psscript to `protocol_methods/`. Registered in `samples.py` (`_r4`, `ORDER4`, not appended to ORDER2). Clock lag still 170 s (+2..4.5 s lever sync).
* `12.4.26_DECELL_LENGTH_scope_log_20261204_140845.csv` is the AGAINST #4 LENGTH run (name wrong).
* PPy #6 LENGTH log begins with the 0 ohm RC run; `start_meas=("OCP", 8)` cuts it. The RC test (100/330/1000/3300/0 ohm) -> `code/rc_series_resistor.py`, `results/rc_series_resistor/`.
* Two-muscle FORCE log: 2 x 10 mV/s conditioning, no OCP -> start at CV[0] (5 mV/s); LENGTH log starts at CV[9].
* Not done for round 4: compare_pairs groups, EIS fits, Instron (12.03 PPy and 12.04 AGAINST strips are on the USB, not copied).
* 2026-12-10: PPy #5 length corrected 5.0 -> 4.0 mm (Yitong); results/pure_ppy_5 regenerated.
