# Notes for the methods section

Started 2026-11-30. Items marked **[CONFIRM]** have not been checked against the lab notebook.

## Wet/dry weights, chem-pol mass gain
Figures: `mass_gain_decell_chempol_electropol` (main), `si_wet_dry_fits_final` (supplement).

### Corrected 10x decimal-entry errors
| Sheet | Entry | As entered | Used as | Where it matters | Status |
|---|---|---|---|---|---|
| 07.23.26 dunking | row 18, AGAINST 1000 um, chem-pol wet | 0.429 g | 0.0429 g | chem-pol fit and main bar | **Confirmed by Yitong, 2026-11-30** |
| 07.23.26 dunking | row 27, ALONG 1000 um, decell wet | 0.731 g | 0.0731 g | main bar (not a fit) | **[CONFIRM]** |
| 07.23.26 dunking | row 17, ALONG 1000 um, chem-pol wet | 0.345 g | 0.0345 g | only the excluded +152 % piece | **[CONFIRM]** |
| 8.24.26 freeze-dry | row 9, acetic acid, no fix, decell dry | 0.022 g | 0.0022 g | paired panel | **[CONFIRM]** |
| 8.17.26 no-fix | row 19, ALONG 500 um, decell wet | 0.385 g | 0.0385 g | neither figure (run piece, no dry weight) | **[CONFIRM]** |

Rules applied by the scripts: 07.23, chem-pol wet > decell wet, or decell wet > 4x chem-pol wet -> divide by 10. 8.24 and 8.17 sheets: only
the > 4x rule. The first rule must not be used on the no-fix tissue, where chem-pol can raise wet mass.
Row numbers count the header line as row 1.

### Fits (dry = k x wet, least squares through the origin; +/- = 95 % CI; R2 about the mean)
| Tissue | Decell | Chem-pol, 4 dunks |
|---|---|---|
| Fixed (07.23) | 0.1035 +/- 0.0171, R2 0.56, n 14 | 0.2662 +/- 0.0993, R2 0.86, n 4 |
| Not fixed (8.17) | 0.1703 +/- 0.0363, R2 0.71, n 8 | 0.2103 +/- 0.0177, R2 0.97, n 5 |

- The main figure uses the FIXED fits only. Fixed and unfixed were not pooled: decell slopes differ (F-test p = 0.008);
  chem-pol slopes not detectably (p = 0.20, small n).
- "Fixed" for the 07.23 sheet comes from project notes, not from the sheet. **[CONFIRM]**
- Unfixed pieces are all 500 um; the fixed set mixes 500 and 1000 um, so fixation is confounded with thickness.
- Chem-pol dried pieces in the repo: 4 (07.23, fixed, 4 dunks), 5 (07.15/07.20 round 1), 5 (07.20 round 2), 5 (8.17 no-fix), plus
  8 dry-only paired (8.24). Round 1, round 2 and the 8.24 pieces are in no fit. No 07.23 wet/dry pair was dropped.

### Main figure, chem-pol bar: 29.6 +/- 21.8 % (mean +/- SD, n = 6)
- 1000 um pieces, ALONG and AGAINST pooled. Decell dry weight is always estimated from wet weight; chem-pol dry weight is measured
  for 2 of 6 pieces (both also in the fit) and estimated for 4.
- Excluded: the +152 % piece (row 17; Tukey 1.5 x IQR). It shows almost no wet loss (2 % vs 46-61 % for the others) and was never dried.
- Slope uncertainty alone puts the mean at about -5 to +72 % (95 %), so the drawn SD understates the uncertainty.

### Main figure, electropol bar: 71.1 +/- 41.7 % (n = 6); dashed charge ceiling 98.9 %
- Measured November pieces, compounded on the mean chem-pol change. SD combines both steps in quadrature.
- Excluded: 11.12 AGAINST actuated (+172 %, bad sample); 11.11 unactuated (-33 %, negative changes dropped); pieces lost or not weighed.
- Ceiling: 0.15 mA/cm2 x area x 60,000 s x 0.74 mg/C.

### Paired dry weights (8.24.26)
- Same pieces dried and weighed before and after 4 dunks: -9.5 +/- 5.8 %, n = 8, paired t-test p = 0.008. Without the corrected piece:
  -10.2 +/- 5.9 %, n = 7, p = 0.009. Fixed only -10.1 % (n = 4, p = 0.08); not fixed -8.9 % (n = 4, p = 0.05).
- All 500 um ALONG; 4 of 8 with acetic acid. This is the opposite sign to the modelled +29.6 % bar: address it in the text.

### Draft caption, si_wet_dry_fits_final
> Dry mass calibration for chemical polymerization. Dry versus wet weight of decellularized (left) and chemically polymerized
> (middle, four dunks) tissue, fitted separately for formalin-fixed (circles, solid lines; n = 14 and 4) and unfixed (diamonds,
> dashed lines; n = 8 and 5) samples. Lines are least-squares fits through the origin and shaded bands are 95% confidence intervals of
> the fit; R2 is calculated about the mean. Thicknesses and grain directions are pooled. Right: dry weight of the same
> pieces before and after four dunks (500 um, along the grain; mean change -9.5 +/- 5.8%, mean +/- SD, n = 8; pieces with and without acetic acid
> pooled). Points are offset horizontally for clarity.

## Instron tensile overlays
Figures: `instron_tensile_before_actuation`, `instron_tensile_after_actuation`.
- 20 cycles to 300 mN, then pull to failure, both at 1.5 mm/min. Dashed curves broke on the first ramp (no cycles).
- Stress = load / (W x T), load zeroed at the pull start. Strain = crosshead extension / taut length, from 2 % of the maximum stress;
  curves end once the stress stays below 20 % of maximum. Dashed curves are drawn as 0.5 % strain bin means.
- Before and after are different strips. No "before" test exists for ALONG 2 or AGAINST 3.
- ALONG 4 "before" state is not in its file name. **[CONFIRM]**
- ALONG 2 "5cmwide-3cmtall" is read as 5 x 3 mm. **[CONFIRM]**
- ALONG 3 "after" is named FAILED; AGAINST 1 "after" dimensions differ between file name and typed values (typed used). **[CONFIRM]**
- ALONG 1 / AGAINST 1: -40 C, 0.1 mA/cm2; all others -30 C, 0.15 mA/cm2 (the ALONG 2 electropol file name says 0.075 mA/cm2 **[CONFIRM]**).

## EIS overlays by type
Figures: `eis_by_type_before`, `eis_by_type_before_after` (script `eis_by_type.py`).
- 50 kHz to 10 mHz, 67 points, raw ohm (no area normalisation). All points are drawn. Group colours, no piece labels.
- Pieces (Yitong 2026-12-10: n = 3 per type): ALONG 2-4, AGAINST 2-4, PPy film 2, 4, 5, decell 2-4 = the piece_set.py comparison set; PPy = its
  strain set (2, 4, 5), so PPy 6 (after-sweep follows the RC-test day) is out. Round-1 pieces, PPy 3 and decell 1 are out as in every comparison.
- Round-4 sweeps added to `11.03.26_BIG_DATA_MARATHON/code/eis_before_after.py` (stamps from samples.py); the 15 older pieces' spectra are unchanged.
  Not used: AGAINST 4 first try (12.04 09:47, |Z| 6 kohm at 10 mHz) and the PPy 6 series-resistor sweeps. PPy 6 "after" (12.08 23:58) follows
  FORCE + the RC test + LENGTH, a longer history than any other piece. PPy 5 after: Z' at 50 kHz 191 -> 2551 ohm, the largest rise.
- Each sweep is at the rest potential measured after a 300 s open-circuit rest. After actuation that potential is 0.5-0.9 V lower and
  still drifting 13-16 mV/min, so before/after differences mix material change with oxidation state; low-frequency "after" hooks are drift.
- Not drawn: AGAINST 1 without the bottom clamp; 2nd after sweeps (every piece from ALONG 4 on has two; the 2nd is usually lower at 10 mHz).

## 1000-cycle endurance (n = 3)
Figures: `endurance_1000cycles_{retention,waveform,whole_run}` (script `endurance_1000cycles.py`). Pieces 1-3 = ALONG 3 (11.14), ALONG 4 (11.16), ALONG 5 (12.01).
- Each piece is normalised to its own cycles 2-26; 25-cycle bins; mean +/- sample SD across the three pieces.
- `endurance_1000cycles_retention` is a box plot (2026-12-02): ten 100-cycle blocks (first = 2-100), per-cycle values of the 3 pieces pooled, box = quartiles, whiskers = 5-95 %, colored dots = each piece's median (offset sideways for clarity). Cycles are not independent; n = 3. Same y range in all panels. Third panel: strain per cathodic charge = swing / |Q-| per cycle (dimensions cancel in % of initial).
- `endurance_1000cycles_retention_lines` draws one smoothed curve per piece (local-linear Gaussian, SD 40 cycles); quoted numbers are from unsmoothed cycles.
- Waveforms: five cycles (2-6, 499-503, 996-1000), time from the start of the experiment as programmed, (cycle - 1) x 40 s; the measured clocks differ between pieces by up to ~1.3 %, linear creep over the window removed.
- Piece 1: counter electrode at its +10 V limit from cycle 530 (not marked in the figure; state it in the caption). Piece 3: counter-electrode potential not recorded.
- Piece 3: 19.8 s phases on the export clock (others 20 s); start taken from the length ripple because the stamp is 421 s off; scope averaged from 4 to 2 Hz.
- Piece 3 is 3.2 L x 4.0 W x 0.24 T mm (Yitong, 2026-12-02), 2.5x thicker than pieces 1-2. Separate ALONG piece, same +/-0.7 V, lever mount and gain (536.9 um/V) as pieces 1-2: **confirmed by Yitong, 2026-12-02**.
- Piece 1 (ALONG 3) is 3.0 L x 2.8 W x 0.097 T mm; length re-measured by Yitong 2026-12-02 (was 3.5).

## Baseline drift, power on / off
Figure `endurance_drift_power_off` (script of the same name, stats csv). Aligned at the end of cycle 1000; baseline = per-cycle mean (on), 40 s means (off); % of length; drift rate = slope in a 1 h window that never crosses power-off.
Recorded after power-off: ALONG 3 2.77 h, ALONG 4 2.74 h, ALONG 5 8.93 h. Rate in the last powered hour -> first unpowered hour (10-70 min): 1.4 -> 3.1, -0.1 -> 2.7, 2.8 -> 2.2 um/h. ALONG 3 and 4 level off ~2 h after power-off.
Do NOT call it "creep" without a no-voltage control: the rate changes at power-off in two of three pieces, and open-circuit relaxation from -0.7 V would also lengthen them. Lever/thermal drift not excluded.

## Supplementary CV figures (supplement_cv/, script cv_four_panel.py; style of Harjo et al. 2020 Fig 3)
- Pieces: ALONG 2-4, AGAINST 2-3, PPy 2-4, decell 2-4 (round-1 pieces and decell 1 excluded as in every comparison). PPy 2 has no FORCE run.
- Per scan rate the last non-conditioning scan; all scans +1 -> -1 -> +1 V. The CV figures show 5-200 mV/s: 2.5 mV/s dropped for readability (Yitong 2026-12-02); loop_closure still shows it.
- Strain / stress: straight line through scan start and end removed (creep), zeroed at the start, so loops close by construction.
- j, Q from the LENGTH run (AGAINST 2: FORCE run, its LENGTH run has no export); potentiostat start-up samples dropped (fixed 62.5 / 625 uA range values).
- Q: net charge of each scan removed as a straight line in time. Net charges are large and anodic at slow rates (e.g. ALONG 3 611 C/cm3 at 2.5 mV/s, 1.6 at 200): parasitic oxidation, so slow-rate Q loop shapes depend on this correction (net_charge_per_scan.csv).
- Each grid shares ONE y range across all rows and pieces (Yitong 2026-12-02). Grid columns sorted by that quantity's max-min at 5 mV/s. Median ALONG piece (strain, 5 mV/s) = ALONG 3 (0.62 %) vs ALONG 4 0.62 %, ALONG 2 1.35 %: effectively a tie with ALONG 4.
- **[CHECK]** PPy 2 strain at 2.5 mV/s has a step near +0.7 V (lever artefact?); no longer drawn since 2.5 mV/s was dropped.
- Loop closure (supplement_cv/loop_closure.py -> loop_closure_relative, loop_closure_per_time, loop_closure.csv): gaps measured on the UNcorrected data.
  2.5, 5, 10 mV/s were each run as ONE scan (each after a different rate); 20-200 mV/s twice, 2nd used. Paired scans: j closes to within ~1 % of the loop;
  single scans open 5-27 % (not at steady state). Net charge per unit time is roughly rate-independent at 20-200 mV/s (constant leak; decell 10-65,
  PPy 2 ~420 mA cm-3). Strain shortens and stress rises over a scan in every PPy-bearing piece (same direction in both modes).
- representative_ALONG_best = ALONG 2 (strain max-min 1.35 % at 5 mV/s vs 0.62 / 0.62 %; at 2.5 mV/s 1.69 vs 0.78 / 0.74 %). If used in the main text, caption must say "best-performing of three ALONG pieces" and point to the supplement grids. ALONG 2 L0 is the mean of two measurements (2.7 and 3.0 mm).
- supplement_cv/with_2p5mVs/: the same CV figures with the 2.5 mV/s scan added (`cv_four_panel.py --with-2p5`). Column order, median and best piece still from 5 mV/s so both sets match; shared y ranges are wider (PPy 2 2.5 mV/s step included).
- PPy 3 removed from all supplement_cv figures and CSVs (poor run, Yitong 2026-12-02); PPy row = PPy 2 and PPy 4.

## ATR-FTIR (ftir_4dunk_fixed)
- Electropol row = two pieces from two separate experiments, both 4-dunk chem-pol then electropolymerised: ELECTROPOLED_4_DUNK_FIXED (formalin-fixed) and
  ELECTROPOLED_4_DUNK_NO_FIXED (not fixed), added 2026-12-02 so the row is not n = 1. Shape correlation between them r = 0.93 (2000-800 cm-1).
  Decell and chem-pol rows are fixed tissue only. State the fixation difference in the methods/caption (Yitong will).

## Square-wave supplement (supplement_sw/square_waves.py)
- Pieces: ALONG 2-4, AGAINST 2-3, PPy 2 & 4, decell 2-4 (PPy 3 out). +/-1 V, half periods 5-1500 s. Strain from LENGTH runs, stress from FORCE runs (no PPy 2 stress).
- Traces = raw lever signal after the per-cycle chord (zeroed at each +1 V step start); one y range per row. Swing = mean per-cycle max-min (swing_cycle_norm).
- Shading now white (+1 V) / grey (-1 V). Extra versions: sw_traces_stress_symlog (symlog, linear within +-1 kPa; distorts shapes and amplifies decell noise, exploratory only) and sw_traces_{strain,stress}_overlay (all groups in one column).
- All square-wave trace lines solid now (pieces not distinguished; LS list in the script to restore). New views: sw_cycle_mean_{strain,stress} (cycle-averaged waveform per group, mean +- SD ACROSS PIECES, n = 2-3, PPy stress n = 1) and sw_swing_boxes (per-cycle swings pooled across pieces; at 200 s only 2 cycles and at 1500 s 1 cycle per piece, so those boxes rest on 2-6 values).
- PPy-vs-tissue scale problem: sw_cycle_mean_*_ppyscaled draws PPy x0.2 (strain) / x0.1 (stress), factor in the legend; sw_cycle_mean_*_peaknorm scales each group to its own peak (decell omitted). Log / symlog versions dropped (Yitong: hard to read).
- 2026-12-02: x label "Hold time (s)" (was half period); box plot uses two slots per hold time (ALONG over decell, PPy over AGAINST). New sw_block_mean_{strain,stress}[_ppyscaled]: whole blocks, group mean +- SD across pieces, -1 V holds grey.
- PPy-scale alternatives without rescaling (2026-12-02): sw_block_mean_{strain,stress}_split (tissue | PPy film columns, own true-unit y axes) and _inset (PPy film inset at its own true scale). Split recommended.
- sw_block_mean_stress_inset rebuilt (2026-12-02, Yitong): main axes = all four groups at true kPa; inset = zoom on ALONG and AGAINST only (decell left out of the zoom), marked by a grey box/connectors on the main axes. Inset y labels inside on its right. Stress only; no strain inset.
- Stress inset moved to the top right at half the panel width (2026-12-02); 3 x ticks, ~2 y ticks; zoom box kept, connector lines removed.
- Stress inset widened to 4/5 of the panel; zoom-region box on the main axes removed (Yitong 2026-12-02).
- Stress inset draws ALONG, AGAINST and decell only (PPy taken back out, Yitong 2026-12-02).
- Trial (2026-12-02): sw_block_mean_{strain,stress}_inset_ppy = ALONG/AGAINST/decell at true scale in the main panel, inset (half width, top right) = all four incl. PPy. Yitong cares most about the tissue comparison. The earlier stress inset (PPy in main, tissue zoom) is kept as sw_block_mean_stress_inset.
- 2026-12-03: piece legends (ALONG 3/4/5) removed from all endurance figures and the drift figure; colours (indigo/coral/teal = ALONG 3/4/5) must be given in the caption if needed.
- CV delta table (supplement_cv/cv_delta_table.py -> .tex/.csv/preview.pdf, 2026-12-03): strain and stress loop height by scan rate (5-200; 2.5 dropped), group mean +- SD across pieces, same creep-corrected loops as the CV grids. PPy stress n = 1. 
- CV delta box plots (supplement_cv/cv_delta_boxes.py -> cv_delta_boxes.*, cv_delta_all.csv, 2026-12-03): strain/stress/j/Q delta vs scan rate 5-200, box per group from n = 2-3 piece values (one per piece), dots = pieces; same two-slot layout as sw_swing_boxes. Strain/stress cross-checked against cv_delta_table.csv. ALONG j/Q spread driven by ALONG 3 (~3x the others, largest leak current).
- 2026-12-03: cv_delta_boxes now shows current (mA) and charge (mC) UN-normalised (Yitong); per-volume j/Q kept as cv_delta_boxes_per_volume. AGAINST pieces are 3-4x the volume of ALONG (3.6/4.4 vs 0.8-1.3 mm3), which is why AGAINST looked small per volume. Three slots per rate (ALONG+decell, AGAINST, PPy).
- sw_current_charge_boxes (2026-12-03): per-cycle current delta (mA) and |charge| per -1 V hold (mC), not normalised, AGAINST 2 from its FORCE run; three slots per hold. Current delta is spike-dominated and logging-interval dependent: compare groups within a hold, not across.
- sw_boxes_stacked (2026-12-03): strain swing, stress swing, current delta, charge per -1 V hold stacked vertically, shared hold-time axis, three slots per hold.

## Capacitance (capacitance_by_group.py, 2026-12-03)
- C = cathodic charge of one scan / 2 V (negative current on the +1 -> -1 V sweep integrated over time), one value per piece and rate (mean of LENGTH and FORCE runs), mF, not normalised. 5-200 mV/s.
- At 5 mV/s: ALONG 115 +/- 27, AGAINST 106 +/- 24, PPy 64 +/- 32, decell 3.7 +/- 1.2 mF. Falls ~25-30x by 200 mV/s (cell RC). Method figure (capacitance_method) checked: ALONG 2 at 5 mV/s Q 226 mC -> 113 mF = stored value.
- Relation to Madden's circuit (Rs + C_DL || Z_d): slow-scan CV C ~ C_DL + the bulk (volumetric) capacitance inside Z_d, bulk dominating; fast-scan C is reduced by Rs and the ion-transport resistance.

## EIS fits, Madden + Rct (11.03.26_BIG_DATA_MARATHON/code/eis_madden_rct_all.py, 2026-12-03)
- Rs + [CPE || (Rct + Z_d)], Z_d finite reflective diffusion; all 15 before spectra; fitted on all 67 points (50 kHz-10 mHz): 0.9-3.7 % rms (window-only fits 1-4 % when checked on all points).
- Report Rs and Rct (well determined for every piece incl. decell). C_bulk and tau_D only for PPy-bearing pieces and with caution (ALONG tau 9-333 s, poorly constrained; PPy 2 tau at bound). Do not interpret the CPE (n 0.2-0.6). Decell Z_d meaningless.
- Refs: Lazanas & Prodromidis 2023 ACS Meas Sci Au (open); Gamry Basics of EIS parts 2/3 (finite Warburg); Albery & Mount 1994 Faraday Trans 90:1115 (transmission line + Rct for PPy); Bisquert et al. 1999 JEAC 475:152; Madden 2004 IEEE JOE.
- Albery & Mount 1994 (read in full 2026-12-03): supports adding Rct for PPy (high-f semicircle; Rct in series with the transmission line). It does NOT validate the nested Randles form Cdl || (Rct + Z_d): they call that "tempting but wrong" in general; it is exact only when the ionic rail conducts better than the electronic one. In their R1 -> 0 limit the arc sits in SERIES: Rs + (Rct||Cdl) + Z_d. Fitted both (code/eis_albery_compare.py): same rms for every tissue piece (0.9-3.7 %), PPy films 0.4-0.7 points worse in series form; Rs, Rct, R_D, tau, C_bulk nearly identical for tissue. Their Rct is at the metal/polymer contact. Cite as precedent for an interfacial resistance, not as confirmation of the exact circuit.
- Bare Pt EIS 11.25 (code/eis_platinum_fit.py, results/eis/platinum_fits.*): Rs + (R1||CPE1) + (CPE||Rp) fits 0.4/0.8 %; Rs 162/175 ohm, HF arc R1 139/46 ohm (n1 at bound before -> loose), Rp 18.4 -> 12.3 kOhm (leakier after), C_dl ~0.35-0.52 mF. PPy 4 same solution: Rs 105, Rct 77 ohm, C 55 mF. Bare metal shows a HF resistive feature the size of PPy Rct -> Rct may be partly cell/reference, not polymer interface. Pt area unknown [CONFIRM].
- Ion path (code/eis_ion_path.py, results/eis_madden/ion_path.*): C_bulk fixed to CV C at 2.5 mV/s pins R_D (95 % CI +-7-21 %). R_D similar for all (PPy 212-291, ALONG 280-409, AGAINST 214-306 ohm). Normalised to a slab (2 faces, path T/2): kappa PPy 1.5e-5, ALONG 5-12e-5, AGAINST 5.4e-5 S/cm; D_eff PPy ~1e-7, ALONG 0.5-1.1e-6, AGAINST ~1.9e-6 cm2/s. Tissue 4x thicker but tau only ~2x longer -> ions reach PPy in tissue faster than through a solid slab (shortcuts). Caveats: fixing C costs fit quality for 4/7 pieces (EIS bulk C < CV C, CV inflated by leak); CIs ignore C/model uncertainty; slab geometry assumed for tissue; n = 2-3.
- Ion path revised (2026-12-03): PPy 2 removed (free fit degenerate). Free fit (all 67 points) is now PRIMARY; C fixed to CV is only a sensitivity check (Yitong: mixing CV and EIS capacitance is a reach - CV is large-signal over +-1 V incl. leak, EIS is small-signal at rest potential; EIS C ~0.5-0.9x CV). Determined free fits (tau CI <= 2.5x): ALONG 2, AGAINST 2, AGAINST 3, PPy 4 -> tissue D_eff 2.2-4.8e-6 vs PPy film 2.8e-7 cm2/s (8-17x). ALONG 3/4 not determined (tau 200-330 s, knee below 0.01 Hz).
- CORRECTION (tau profile, code/eis_tau_profile.py): Jacobian CIs in ion_path were overconfident. Profiling tau_D (fit within 10 % of best rms) determines tau only for AGAINST 2 (9.9-13.6 s, D 4.4-6.1e-6) and PPy 4 (7.2-9.9 s, D 2.4-3.3e-7). Bounds only: ALONG 2 tau <= 19 s (D >= 2.3e-6); AGAINST 3 tau >= 14 s; ALONG 3 >= 66 s (D <= 3.5e-7); ALONG 4 >= 125 s (D <= 1.7e-7). So "tissue faster than film" holds for AGAINST 2 and ALONG 2 but ALONG 3/4 may be no faster than the film. Figures: results/eis_madden/tau_profile.png, D_vs_thickness.png.
- tau profile, threshold + round 1 (2026-12-03): strong = AGAINST 2 (13.6 s), PPy 4 (7-10 s); moderate (within 5 %) = ALONG 2 (5-14 s), PPy round-1 (dip 7 s, short side only 6 % worse); weak = AGAINST 3 (25 s dip only 2 % better than long tau); none = ALONG 3, ALONG 4 (5 s dip is a LOCAL min, 18 % worse than long-tau floor), round-1 ALONG and AGAINST (tau >= 48 s). Yitong read ALONG 4 / AGAINST 3 dips as determined; told why not. results/eis_madden/tau_profile_round1.png
- tau_D vs thickness (code/eis_tau_vs_thickness.py -> results/eis_madden/tau_vs_thickness.*): plot tau_D (fitted, no thickness in it) rather than D_eff (Yitong: D uses T, circular on a D-vs-T plot). Films ~7-10 s at 21-31 um; fast tissue (ALONG 2, AGAINST 2/3) 10-26 s at 130-155 um; slow tissue (ALONG 1/3/4, AGAINST 1) >= 48-125 s at 85-110 um. No tau ~ T^2 trend: thickness is not what sets tau.
- tau_D vs thickness final form (2026-12-03): all pieces same marker, one rule (fits within 5 % of best rms); open-ended ranges capped by actuation: tau_D <= max t95 in the 1500 s hold / 1.13 (slab 95 % uptake), capped part dashed (ALONG 3, ALONG 4, AGAINST 3; caps 640-810 s). Bars quantised to the 30-point profile grid (x1.37 per step). Pieces: PPy 1, PPy 4, ALONG 2-4, AGAINST 2-3.
- tau_D vs thickness revised again (Yitong): EIS only, NO actuation cap; no dots except AGAINST 2 (single grid value). Open-ended runs drawn as arrows to the plot top. AGAINST 3 profile allows two separate ranges: 18.6-48 s or >= 125 s (bump ~60-100 s is > 5 % worse; long-tau plateau only 2.4 % worse than best) - genuinely ambiguous from EIS.
- tau_D vs thickness: iso-D grey lines replaced by a viridis background of D = (T/2)^2/tau (log, 1e-10..1e-4 cm2/s, colourbar); open-ended arrows shortened to a x2.2 stub (Yitong). Orange marks: AGAINST 2 = dot (13.6 s, 155 um); AGAINST 3 = bar 18.6-48 s + stub arrow >= 125 s (143 um).
- 2026-12-03: tau_vs_thickness back to dashed iso-D lines with in-line labels (no colour background). Clean profile figure code/eis_tau_profile_plot.py -> results/eis_madden/tau_profile_selected.png: PPy 1, PPy 4, ALONG 2-4, AGAINST 2-3; no shading, no verdict text; dotted line = 5 % threshold, grey vertical = 0.01 Hz lowest measured frequency.
- Before/after EIS (paper_figures/eis_before_after_fits.py, 2026-12-03): Madden+Rct fits before 1.2-3.7 %, after 0.7-4.7 % but after-spectra of ALONG 2-4, AGAINST 2, PPy 4 show a low-frequency |Z| turn-down/loop (drift: OCP still moving 13-16 mV/min) that no circuit fits -> after-fit parameters only indicative. Rs = raw Z at 50 kHz (no fit): every PPy-bearing piece up 1.8-11x (ALONG 199/49/294 -> 465/539/857; AGAINST 196/153 -> 358/376; PPy 264/137 -> 531/931), decell flat (0.8-1.2x). Rct also up ~3-26x for PPy-bearing; C_bulk mixed. Figure eis_rs_before_after = paired box plots.

## Cyclic modulus and energy loss (cyclic_modulus_loss.py, 2026-12-03)
- Instron 20 cycles to 300 mN at 1.5 mm/min; values = last cycle. Each cycle zeroed where its loading leg crosses 0 force (slack cut), strain over the taut length there. Modulus = secant 100-300 mN on loading; energy lost = 1 - unloading/loading work above 0 N.
- Comparison set: ALONG 2-4, PPy 2 (+2b) & 4, decell 2-4 (after) / three GOOD unactuated decell ALONG strips (before; 222548 out, not settled). Before and after are different strips. Bars = mean +- SD, dots = strips (bars, no joining lines: Yitong 2026-12-03).
- Not shown: AGAINST (Yitong); ALONG 3 after broke on the first loading ramp [caption]; PPy 3 excluded from all Instron (Yitong). 300 mN = a different stress per piece, so decell's modulus gap mostly disappears at matched stress (16 vs 17 MPa at 0.1-0.3 MPa).
- Before/after EIS figures: data only (no fit lines), type colours, filled = before / open = after, plus a bare-Pt control panel (purple, 11.25 before/after). Pt: Rs flat (181 -> 180 ohm), low-f |Z| down ~30 % (solution leakier).
- Main-text candidate eis_before_nyquist_fits.* (2026-12-03): before-actuation Nyquist + Madden+Rct fit (all-points), 2 x 5 panels, type colours, open markers, equal x/y scale windowed per spectrum, rms % in corner; decell in kOhm. ALONG 2 and AGAINST 3 have scattered low-f points (drift).
- eis_before_bode_fits.* (2026-12-03): companion Bode (|Z| over -phase, phase axis 0-90) for the same 10 pieces, same three fits and layout as eis_before_nyquist_fits.


## All pulls to failure (instron_pulls_all.py, 2026-12-03)
- Layout (2026-12-03): ALONG row (decell, PPy-tissue before, after actuation) over AGAINST row (same order). - One panel per group on the SAME x and y axes: ALONG before/after, AGAINST before/after (PPy-infused), unactuated decell ALONG (3 GOOD strips) and AGAINST. Replaces instron_decell_unactuated (removed).
- Group colours only, no per-piece labels (see Style rules). Solid = completed the 20 cycles to 300 mN; dashed = broke before (0.5 % strain-bin means). Same reduction as the Instron overlays.
- Caption: ALONG 3 after, AGAINST 1 (before/after) and AGAINST 3 after broke on the first ramp; decell AGAINST 195103/195944 on the first ramp, 200323 on its 4th load; no ALONG 2 / AGAINST 3 before tests.

## Style rules (Yitong, 2026-12-03) - apply to every new figure
- NO per-piece labels or legends ("ALONG 1", "AGAINST 2", ...). Identify groups by colour and panel titles; piece identities go in the caption if needed.
- Group colours, always: ALONG #2a6fbb, AGAINST #d9622b, PPy #3b3b3b, Decell #16a07a.

## Mechanics table (cyclic_table.py -> cyclic_table.tex / .pdf, 2026-12-03)
- Cyclic (cycle 20: E_cyclic = secant 100-300 mN, energy lost, permanent stretch) + pull to failure (strength, strain at strength, toughness), mean +- SD per group/state.
- Pieces as the cleaned figures, except: decell ALONG 222548 INCLUDED (marked GOOD; Yitong expected n = 3); PPy-tissue AGAINST 2 EXCLUDED everywhere (Yitong: only AGAINST that survived the cycles, not trusted) -> no cyclic values for PPy-tissue AGAINST, its pull values are first-ramp breaks only. One n column = all strips tested, broke in brackets; pull columns use every pulled strip incl. first-ramp breaks (ALONG 3 after back in); decell AGAINST row back, pull values only (Yitong 2026-12-03). Then (Yitong): ALONG 3 removed before AND after; PPy film 2b (unpaired 2nd unactuated strip of film 2) removed. E_unload, strain at 300 mN, stiffening dropped (Yitong: one E).

## MECHANICAL ANALYSIS PIECE SET - the reference list (Yitong, 2026-12-03)
These are THE strips for the mechanical (Instron) analysis. Machine-readable list with the Instron file and L x W x T of every strip: `paper_figures/mechanics_pieces.csv`
(written by cyclic_table.py from its DROP set - change exclusions there, nowhere else). Strip IDs below follow the marathon run numbering.
- PPy film: before #1, #2, #4 / after #1, #2, #4 (paired). OUT: #2b (unpaired 2nd unactuated strip of film 2), #3 (whole film, both states).
- PPy-tissue ALONG: before #0 (10.14 pre-marathon strip), #1, #4 / after #1, #2, #4. OUT: #3 (both strips; its after strip broke on the first ramp). Unpaired but kept: before #0, after #2.
- PPy-tissue AGAINST: before #1 / after #1, #3 - all broke on the first ramp (pull values only, no cyclic). OUT: #2 (both states; only AGAINST strip to survive the cycles, not trusted).
- Decell ALONG: before 214630, 220353, 222548 (the three GOOD unactuated strips) / after decell #2 (11.23), #3 (11.27), #4 (11.30). OUT: 213359 (not marked GOOD), 222028 (MESSY).
- Decell AGAINST: before 195103, 195944 (first ramp), 200323 (broke on its 4th load) - pull values only. No actuated decell AGAINST exists.
- n in the table = all strips tested (broke in brackets); cyclic columns = strips that completed the 20 cycles; pull columns = every strip (a broken strip from the ramp it broke on).
- Figures NOT yet aligned to this set (2026-12-03): fig_cyclic_bars / fig_cyclic_map / fig_cyclic_modulus_loss (results/instron), cyclic_modulus_loss and instron_pulls_all (paper_figures).

## Round 4 pieces added to the supplement figures (2026-12-09)
- Piece set now lives in `paper_figures/piece_set.py` (square_waves.py, cv_four_panel.py, cv_delta_boxes.py, cv_delta_table.py, loop_closure.py import it).
- AGAINST 4 (12.04, 5.5 W x 2.5 L x 0.065 T mm) added. Yitong's message called the 12/4 piece "ALONG"; every file (and the 12.04 Instron strip) says AGAINST -> registered as AGAINST. "5.5mm thick" read as width. Confirmed by Yitong 2026-12-09.
- PPy film 5 (12.02, 4.2 W x 5.0 L x 0.0485 T) and 6 (12.08, 2.8 W x 6.0 L x 0.04 T). Yitong: keep PPy 2 for strain and add only the best new run -> PPy strain = 2, 4, 5 (PPy 5 0.81 % vs PPy 6 0.28 % at 100 s); PPy stress = 4, 5, 6. j/Q/current from the strain (LENGTH) set.
- CV grids: every row now has three pieces, so the colour bar moved to the right of the grid. loop_closure stress-drift axis widened to -600..1500 kPa/h (PPy 6).
- Not updated with the new pieces: EIS figures, capacitance_by_group, sw_diffusion_fits, Instron.

## Series-resistor (RC) test, PPy 6 (rc_series_resistor/, 2026-12-09)
- +/-1 V, 200 s x 3 cycles, 100/330/1000/3300 ohm then 0 ohm (and the LENGTH marathon's own 200 s block as a 2nd 0 ohm point), same mount. Analysis: 11.03.26_BIG_DATA_MARATHON/code/rc_series_resistor.py.
- x = TOTAL series resistance from the current jump at the +1 -> -1 V switch (2nd sample after the switch; the 1st is a transition sample). The cell's own resistance roughly doubled over the afternoon, so the '0 ohm' runs (done last) sit at 0.84/0.92 kohm, above the 100 ohm run (0.65). EIS Z'(50 kHz) after each run agrees in order.
- Current tau (-1 V hold, exp + constant) = 24 s + R x 16 mF (28 -> 89 s over 0.65 -> 4.2 kohm): the electrical step IS RC-limited. Strain tau stays 27-36 s from 0.65 to 1.8 kohm (3300 ohm: swing at noise level): the strain kinetics are NOT set by the series RC.
- Charge per -1 V hold falls 121 -> 39 mC and follows total R regardless of run order. Strain swing falls 0.81 -> 0.06 %, but strain per coulomb also drifted down ~35 % over the day (the late 0 ohm runs give 0.44-0.46 % at 107-111 mC vs 0.65 % at 104 mC for 330 ohm): strain-vs-R is partly time drift.
- Leak: -1 V holds end at -230..-290 uA, so 0.18-0.66 V of the 1 V is lost across the series R at the end of each hold; R lowers the reached potential as well as slowing it.
- +1 V steps sit on the 625 uA current-range ceiling for a few s (range switch), not analysed.

## RuHex roughness (roughness_ruhex/, 2026-12-09)
- 5 mM [Ru(NH3)6]Cl3, 0 -> -0.4 -> 0 V; PPy film (A_geo 0.27 cm2, both faces) then ALONG tissue (0.22 cm2). Scan rates inferred from stamps (61 s + n x 0.8 V / v): 100..0.5 (0.25) mV/s.
- No peaks resolved: uncompensated resistance throttles the wave (PPy R_u ~1.3 kohm). Randles-Sevcik on raw peak heights is not possible.
- Fit: reversible planar diffusion (semi-integral) + R_u + C + linear background, joint over 5-100 mV/s; D = 8.4e-6 cm2/s. RF = A/A_geo: PPy 1.13 (1.00-1.28), ALONG 4.8 (4.2-6.2) (range = cost within 10 % of best, profile over A). E0 -0.18 / -0.20 V agree. A ~ D^-1/2 (5.5e-6 -> x1.24); the ALONG/PPy ratio (~4.2x per geometric area) does not depend on D. Electrolyte not recorded.
- Roughness here = area seen by a 20-60 um diffusion layer, so tissue features of that scale count; slow scans (<= 2 mV/s) are convection-limited and not fitted.

## Two-muscle cell and quail-wing CVs (two_muscle/, 2026-12-09)
- 12.05: PPy-tissue WE (3.3 L x 2.8 W x 0.099 T) and PPy-tissue CE, full marathon FORCE + LENGTH (registry id two_muscle). Swing ~1/4-1/6 of ALONG strain, stress ~ AGAINST (12 kPa / 0.10 % at 100 s; 32 kPa / 0.48 % at 1500 s). Colour #7b5cd6 (not one of the four groups).
- Quail wing CVs (bicep/tricep as WE/CE in situ), 2 scans each, 5 mV/s inferred.
- Strain vs charge timing within the -1 V holds (cycles 2-3), from rc_traces.npz. Strain t50 is 21-27 s at every R. The t50 of the transient charge (leak i_inf x t removed) rises 20 -> 41 s from 0.65 to 1.8 kohm. Steady leak is 55-63 % of the total charge per 200 s hold. At the lowest R, strain and charge happen on the same time scale, so the earlier "tau ~ Rs*C" agreement was coincidence. Strain does not wait for the charge: R lowers the amplitude, not the timing. The film (11-20 s) vs tissue (25-35 s) strain tau difference is therefore a material property, not cell RC (current tau is the same for film, tissue and decell). n = 1 film piece; not yet repeated on tissue.
- RuHex update (2026-12-09): checked the block assignment again. PPy = CV[1]-[9] (17:11-18:37), ALONG = CV[10]-[20] (20:22-23:09), all from the same day, so the assignment is correct. Rates of the last blocks are inferred from the capacitive half-gap vs the local trend of the known rates: PPy CV[9] 0.2-0.3 (shown as 0.25), ALONG CV[20] ~0.09 (shown as 0.1; Yitong remembered 0.1 mV/s as the slowest).
- The pieces look alike at slow scans and differ at fast ones. Mean of the two sweeps at -0.37 V, per geometric area:

  | scan rate | PPy (mA/cm2) | ALONG (mA/cm2) | ALONG/PPy |
  |---|---|---|---|
  | slowest (~0.1-0.25 mV/s) | 0.28 | 0.32-0.35 | 1.2x |
  | 100 mV/s | 0.58 | 2.72 | 4.7x |

  This model-free ratio agrees with the fitted RF ratio (4.2x). Slow scans have a diffusion layer of hundreds of um (plus convection), larger than the surface texture, so both pieces read close to their footprint. Fast scans (diffusion layer 6-30 um) follow the textured surface.
- Capacitive half-gap per geometric area: ALONG is ~15x the PPy film at 5 mV/s.
- The figure now shows the panel titles with rate ranges, a current-vs-rate panel, and the inferred rates marked with a dagger. The fit profile is in the CSV only.
- rc_tau_vs_R (2026-12-09): full range plus a zoom on the 0.6-1.0 kohm cluster, with every run labelled by the resistor added.
  - 3.3 kohm strain tau comes from cycle 1 (34.9 s, R2 0.98) and is drawn as a diamond. In cycles 2-3 the swing is ~0.05 %, the size of the baseline wander. Their fits fail (R2 0.28-0.57), and so does a fit to the averaged holds (R2 0.45). For every other resistance, cycle 1 tau is within ~3 s of cycles 2-3.
  - Bug fixed in code/rc_series_resistor.py: the chord anchor at t = 0 was NaN when the scope log starts just after the block (3.3 kohm), so the cycle-1 swing was NaN and is now 0.088 %.
  - New columns tau_s_avg23_s and tau_s_avg23_R2: a fit to the averaged cycle 2-3 holds.
- RuHex conditions (Yitong 2026-12-09): electrolyte = PBS; reference = standard Ag/AgCl (KCl, concentration unknown).
  - The fitted E0 of -0.18/-0.20 V is consistent with that reference.
  - PBS (~150 mM salt) gives a solution resistance of ~100-300 ohm. ALONG's fitted R_u of 0.37 kohm is about that. The film's 1.3 kohm is NOT solution resistance: the film itself or its contact is resistive. This fits the film being partly reduced (dedoped) in 0 to -0.4 V against Ag/AgCl.
  - Capacitance per footprint at 5 mV/s in this cell: PPy film 14 mF/cm2, the same as decell in PC. In PC/LiClO4 the film gives 110-330.
  - Caveat for the ALONG roughness factor: Ru(NH3)6 3+ is a cation, and decellularised ECM (GAGs) carries negative charge at pH 7.4. The probe may preconcentrate in the tissue and inflate the apparent area. A neutral probe (ferrocenemethanol) would rule this out.
  - The linear background in the fit (G) likely includes O2 reduction in air-saturated PBS.
- 2026-12-10: PPy 5 length corrected from 5.0 to 4.0 mm (Yitong rechecked notes). Its strain went up x1.25 (100 s: 0.81 -> 1.01 %), and its volume-normalised j and Q went up x1.25. Stress is unchanged.
  - Pipeline rerun for pure_ppy_5. Rerun downstream: supplement_sw, supplement_cv (incl. --with-2p5), delta boxes/table, loop_closure, two_muscle.
  - Still not refreshed for this change: the 9.12 strain-vs-charge scripts, if they use PPy 5.

## Round-4 Instron strips (2026-12-10)
- Added: PPy film #5 after actuation (12.03, 4.4 W x 3 L x 0.0485 T mm, 20 cycles then pull; strength 4.6 MPa / 4.2 % - the weakest film) and PPy-tissue AGAINST #4 after (12.04, 3.8 x 3 x 0.065 mm, broke on the first ramp: 0.49 MPa / 15 %). No unactuated strip of either piece.
- NOT added, pending Yitong: 2nd 12.04 AGAINST strip 20211204_210643 (3.4 x 3 x 0.184 mm, first-ramp break at 149 mN; thickness disagrees with the piece's 0.065); 20211201_174824 unactuated ALONG 2.5 mm "notagreatsample" (no thickness, 6 cycles); unnamed 20211204_210103 / _210403 (3-4 cycles, ~0.05 mm extension).
- Outlier rule rerun with PPy 5 would newly flag PPy film after #1 on E_unload (a metric no longer in the table) -> outliers.csv kept at the 12.03 set (only ALONG 3 after).
- instron_pulls_all now uses the mechanics piece set (ALONG #0 in, ALONG 3 and AGAINST 2 out).

## EIS update 2026-12-10: n = 3 per type, |Z| at 10 mHz, second Pt control
- Every EIS paper figure now uses ALONG 2-4, AGAINST 2-4, PPy film 2/4/5, decell 2-4 (eis_by_type, eis_z10mhz_before_after, eis_rs_rct_capacitance,
  eis_before_after_fits + eis_rs_before_after, eis_groups/). capacitance_by_group.py (CV) was NOT updated.
- `eis_z10mhz_before_after`: |Z| at 10 mHz, paired before -> after (1st after-sweep), short bar = median, no boxes. After/before ratio:
  ALONG 1.7-3.2, AGAINST 2.0-4.2, PPy 2.2-7.2, decell 0.48-0.78, Pt 0.70 and 1.35.
- 2nd bare-Pt control 12.04 (same day/solution as AGAINST 4): before 09:47:49 (the only sweep in 12.4.26-PLATINUM_ELECTRODE_EIS_BEFORE_ACTUATION.csv;
  earlier mislabelled an AGAINST 4 first try), after 17:26:10. Z' at 50 kHz 163.5 -> 150.7 ohm (11.25: 180.9 -> 180.0). Both in results/eis/platinum_spectra_all.csv.
  The Pt circuit fit (eis_platinum_fit.py) still covers 11.25 only; the fit figures show the 11.25 Pt panel, the Rs panel both.
- Madden + Rct fits extended to AGAINST 4, PPy 5, PPy 6 (fitted after the original 15, whose values are unchanged); CV capacitance of AGAINST 4 / PPy 5
  read from each piece's own scan-rate table with the cv_capacitance.py rule (checked to reproduce every existing value).
- eis_groups/ uses the 2nd after-sweep where one exists; every other figure uses the 1st.
- 2026-12-10 (Yitong): PPy film stays n = 3 -> PPy film #5 (after) EXCLUDED from the table (cyclic_table.py DROP); films in = #1, #2, #4 before and after.
- `eis_rs_before_after` (2026-12-10): Pt drawn as a box plot like the other groups (n = 2: 11.25 + 12.04); ALONG, AGAINST and Pt share a 0-900 ohm axis.
- tau_D vs thickness (marathon code/eis_tau_vs_thickness.py, results/eis_madden/tau_vs_thickness.*): now ALONG 2-4, AGAINST 2-4, PPy 1, 4, 5.
  New profiles (code/eis_tau_profile.py --round4): PPy 5 determined, 7.2-13.6 s (5 % rule; 7.2-18.6 s at 10 %), T 48.5 um; AGAINST 4 open-ended >= 91 s, T 65 um;
  PPy 6 determined 7.2-13.6 s (not plotted). PPy 2 stays out (profile minimum at the 0.3 s scan edge).

## Model-free roughness (roughness_model_free.py, 2026-12-10)
- No fit: j per geometric area; forward + reverse averaged at -0.38..-0.36 V (capacitive current cancels); ratio ALONG / PPy at the same scan rate.
- Ratio 4.7 (100 mV/s, diffusion length ~60 um) falling to 1.5 (0.5 mV/s, ~800 um): roughness is only seen when the diffusion layer is thinner than the surface features. Fast-rate ratio matches the modelled RF 4.8 / 1.13 = 4.2.
- Caveats: includes PPy's own background current; relative to the film (taken as flat).

## j vs sqrt(v) (roughness_sqrt_v.py, 2026-12-10)
- |j| at -0.37 V vs sqrt(v), PPy and ALONG separately, straight-line fits (all 8 measured rates). Slopes: PPy 0.030-0.031, ALONG 0.232-0.242 mA cm-2 per sqrt(mV/s); flat-electrode Randles-Sevcik 0.123.
- NOT linear: ALONG bends over at fast rates (iR throttling), both have large intercepts (background), PPy slope is 1/4 of a flat electrode (impossible for a real area -> current not diffusion-limited). Slope-based RF (0.24 / 1.9-2.0, ratio ~8) is therefore not trustworthy; the fitted model (roughness_ruhex.py) exists because of this.
