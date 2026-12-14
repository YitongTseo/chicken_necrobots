"""
Registry of the four 11.03-11.07 marathon samples: files, dimensions, lever conventions.

Dimensions are the pieces that were ACTUATED on the Aurora lever (Yitong, 2026-11-09).
L0 = free length along the lever axis, W = width, T = thickness, all mm.
Note the folder/file names for the raw decell sample say 11.05.26 but every record
(potentiostat stamps + scope logs) is from 2026-11-06.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POT = ROOT / "potentiostat_readings"
SCOPE = ROOT / "scope_logs"
RESULTS = ROOT / "results"

SAMPLES = {
    "pure_ppy": dict(
        label="Pure PPy film", short="PPy", color="#1a1a19", date="2026-11-03", has_ppy=True,
        L0_mm=5.2, W_mm=3.9, T_mm=0.021,
        runs=dict(
            LENGTH=dict(pot=POT / "11.03.26-strain_CVs.csv",
                        scope=SCOPE / "11.03.26_pure_ppy_strain_scope_log_20261103_120400.csv",
                        length_sign=+1,      # slack test done on this mount 2026-11-03: CH2 up = longer
                        note="protocol v1: 7 CV blocks (the '100 mV/s' block ran at 50), 6 steps + 1500 s; no OCP bookends"),
            FORCE=dict(pot=POT / "11.03.26-stress_data_pureppy.csv",
                       scope=SCOPE / "11.03.26_stress_pure_ppy_scope_log_20261103_150459.csv",
                       note="protocol v2 structure (cond 5, 2.5, 5, 10, 20x2, 50x2, 100x2, 200x2 mV/s; 5/10/20/50/100/200/1500 s steps) but no OCP bookends"),
        ),
        eis_before="11.03 10:19 (EIS1 export + orphan #1)", eis_after="11.03 17:57 (1and2 export [1] + orphan #2)",
    ),
    "against": dict(
        label="PPy-infused muscle, AGAINST grain", short="AGAINST", color="#eb6834", date="2026-11-04", has_ppy=True,
        L0_mm=4.0, W_mm=3.8, T_mm=0.11,
        runs=dict(
            FORCE=dict(pot=POT / "11.04.26-AGAINST-stress-second-try-GOODDATA.csv",
                       scope=SCOPE / "11.04.26_AGAINST_FORCE_scope_log_20261104_152057.csv",
                       note="second try; first try 12:21-15:17 incomplete (see *-first-try-* export and the strain_failure scope log)"),
            LENGTH=dict(pot=POT / "11.04.26-AGAINST-strain.csv",
                        scope=SCOPE / "11.04.26-AGAINST_DISTANCE_scope_log_20261104_183124.csv",
                        length_sign="auto"),
        ),
        eis_before="orphan #3 (no bottom clamp) and #4 (with bottom clamp), 11.04 ~10:00-10:36", eis_after="orphan #5, 11.04 ~21:15-22:18",
    ),
    "decell": dict(
        label="Raw decell ECM (no PPy)", short="decell", color="#1baf7a", date="2026-11-06", has_ppy=False,
        L0_mm=3.6, W_mm=4.6, T_mm=0.024,
        runs=dict(
            FORCE=dict(pot=POT / "11.05.26-FORC-rawdecell.csv",
                       scope=SCOPE / "11.05.26_FORCE_raw_decellscope_log_20261106_124039.csv"),
            LENGTH=dict(pot=POT / "11.05.26-STRAIN-raw-decell.csv",
                        scope=SCOPE / "11.05.26_STRAIN_rawdecellscope_log_20261106_152514.csv",
                        length_sign=+1,      # ASSUMED (no PPy -> no response to determine it from); magnitude only
                        ),
        ),
        eis_before="orphan #6, 11.06 ~10:46-12:32", eis_after="orphan #7, 11.06 ~18:07-18:25",
    ),
    "along": dict(
        label="PPy-infused muscle, ALONG grain", short="ALONG", color="#2a78d6", date="2026-11-07", has_ppy=True,
        L0_mm=2.8, W_mm=4.2, T_mm=0.0845,
        runs=dict(
            FORCE=dict(pot=POT / "11.07.26-ALONG-FORCE.csv",
                       scope=SCOPE / "11.07.26_ALONG_FORCE_scope_log_20261107_120245.csv"),
            LENGTH=dict(pot=POT / "11.07.26-ALONG-LENGTH.csv",
                        scope=SCOPE / "11.07.26-ALONG_DISTANCE_scope_log_20261107_144703.csv",
                        length_sign="auto"),
        ),
        eis_before="11.07 11:43 (ALONG-EIS-beforeactuation export + orphan)", eis_after="orphan, 11.07 ~17:29-17:47",
    ),
}
# ---------------------------------------------------------------- round 2 (new polymerisation protocol: -30 C, 0.15 mA/cm2
# per Yitong 2026-11-13; the ALONG chronopotentiometry file name says 0.075 mA/cm2). Dimensions given 2026-11-13.
SAMPLES["pure_ppy_2"] = dict(
    label="Pure PPy film #2 (-30 C, 0.15 mA/cm2)", short="PPy #2", color="#1a1a19", base="pure_ppy", round=2, date="2026-11-10", has_ppy=True,
    L0_mm=4.2, W_mm=3.2, T_mm=0.0235,
    runs=dict(
        LENGTH=dict(pot=POT / "11.10.26-pureppy_DISTANCE_withthefinal1500secondrun-andfinalEIS.csv",
                    scope=[SCOPE / "11.10.26_pureppy_DISTANCE_exceptforthe1500srun_scope_log_20261110_144535.csv",
                           SCOPE / "11.10.26_pureppy_DISTANCE_last1500seconds_square_wave_redonescope_log_20261110_170930.csv"],
                    length_sign="auto", exclude_meas=[("MA", 6)],     # MA[6] = 1500 s block aborted at 2158 s, redone as MA[7]
                    lever_jumps=[(2301.5, 2310.0)],   # 440 um dip for ~5 s inside the 2.5 mV/s scan, returning to the trend (lever knocked): held flat
                    note="2.5 mV/s scan carried a 5 s lever dip (bridged 2026-11-17); the abandoned FORCE try's CVs are electrochemically fine but mechanically useless (pretension collapse)"),
        # The FORCE try (scope 12:17-14:41) was abandoned after two complete CVs: the 5 mV/s conditioning CV (12:22) and the
        # 2.5 mV/s CV (12:36-13:03). No square waves. Analysed for those two CVs only (Yitong 2026-11-17: "a good 2.5 mV/s run").
        FORCE=dict(pot=POT / "11.10.26-pureppy_DISTANCE_withthefinal1500secondrun-andfinalEIS.csv",
                   scope=SCOPE / "11.10.26_pureppy_FORCE_Ithinkbutitstops...scope_log_20261110_121738.csv",
                   cv_rates={2: 2.5},          # CV[2] 12:36 has no following block inside the window (next is 14:42): 2.5 mV/s by protocol (1600 s scan)
                   pot_delta_s=-10.0,          # no square waves to sync on: the usual ~10 s PalmSens lag (as for decell)
                   note="abandoned after the 5 mV/s conditioning CV and the 2.5 mV/s CV; CV-only run, no square waves"),
    ),
    eis_before="hidden table #3 of session B (11.10 ~12:00)", eis_after="hidden table #4 (11.10 ~18:10)",
)
SAMPLES["along_2"] = dict(
    label="ALONG #2 (-30 C, 0.15 mA/cm2)", short="ALONG #2", color="#2a78d6", base="along", round=2, date="2026-11-11", has_ppy=True,
    L0_mm=2.85, W_mm=3.5, T_mm=0.13,       # mean of two measurements: 2.7 L (2026-11-13) and 3.0 L (2026-11-16); W, T agree
    runs=dict(
        FORCE=dict(pot=POT / "11.11.26-ALONG-FORCE.csv", scope=SCOPE / "11.11.26_ALONG_FORCE_scope_log_20261111_111452.csv"),
        LENGTH=dict(pot=POT / "11.11.26-ALONG-DISPLACMENT_andfinalEIS.csv", scope=SCOPE / "11.11.26_ALONG_DISTANCE_scope_log_20261111_135736.csv", length_sign="auto"),
    ),
    eis_before="hidden table #5 (11.11 ~11:00)", eis_after="hidden table #6 (11.11 ~16:45)",
)
SAMPLES["against_2"] = dict(
    label="AGAINST #2 (-30 C, 0.15 mA/cm2)", short="AGAINST #2", color="#eb6834", base="against", round=2, date="2026-11-12", has_ppy=True,
    L0_mm=4.05, W_mm=5.75, T_mm=0.155,     # mean of two measurements: 4.8 L x 5.7 W (2026-11-13) and 3.3 L x 5.8 W (2026-11-16); the length disagrees by 45 %
    runs=dict(
        FORCE=dict(pot=POT / "11.12.26-AGAINST-FORC.csv", scope=SCOPE / "11.12.26_AGAINST_FORCE_scope_log_20261112_113023.csv"),
        # The LENGTH run (14:14-17:36) has a complete scope log but NO potentiostat export (the four .pssession files are
        # single-block exports). The scope trace shows the identical protocol with identical block timing, so the FORCE
        # export is borrowed as the schedule (stamps shifted by the scope-start difference, then synced on the lever signal).
        # Strain is real; current, charge, j and Q for this run are NaN until the export is made.
        LENGTH=dict(pot=POT / "11.12.26-AGAINST-FORC.csv", scope=SCOPE / "11.12.26_AGAINST_LENGTH_scope_log_20261112_141400.csv",
                    length_sign="auto", borrowed_schedule_from=SCOPE / "11.12.26_AGAINST_FORCE_scope_log_20261112_113023.csv",
                    note="potentiostat export missing; schedule borrowed from the FORCE run (strain only, no Q/j)"),
    ),
    eis_before="11.12 11:10:39, appended spectrum in 11.12.26-AGAINST-FORC.csv", eis_after="11.12 16:55:35, only ever in the 11.14 exports -> 11.12.26-EIS-extracted-1655.csv",
)
SAMPLES["along_3"] = dict(
    label="ALONG #3 (-30 C, 0.15 mA/cm2)", short="ALONG #3", color="#7fb3e8", base="along", round=2, date="2026-11-14", has_ppy=True,
    L0_mm=3.0, W_mm=2.8, T_mm=0.097,         # L re-measured 3.0 on 2026-12-02 (was 3.5, 2026-11-16) (same piece for the marathon and the 1000-cycle test)
    runs=dict(
        FORCE=dict(pot=POT / "11.14.26-ALONG_FORC.csv", scope=SCOPE / "11.14.26_ALONG_FORCE_scope_log_20261114_131232.csv"),
        LENGTH=dict(pot=POT / "11.14.26-ALONG-DISTANCE_FINALEIS.csv", scope=SCOPE / "11.14.26_ALONG_DISTANCE_scope_log_20261114_155646.csv", length_sign="auto"),
    ),
    longterm=dict(pot=POT / "11.15.26_ALONG_1K_LONGTERMTEST.csv", scope=SCOPE / "11.15.26_ALONG_LONGTERM_TEST_scope_log_20261114_191514.csv",
                  note="1000 cycles of +0.7/-0.7 V, 20 s per phase, started 19:15 on 11.14 right after the LENGTH marathon of the same piece"),
    eis_before="11.14 12:53:29", eis_after="11.14 18:38:21, both appended spectra in 11.14.26-ALONG-DISTANCE_FINALEIS.csv",
)
SAMPLES["along_4"] = dict(
    label="ALONG #4 (-30 C, 0.15 mA/cm2)", short="ALONG #4", color="#3d6fb0", base="along", round=2, date="2026-11-16", has_ppy=True,
    L0_mm=3.8, W_mm=3.0, T_mm=0.0935,        # reported 2026-11-16 (thickness corrected from 0.1015 the same evening)
    runs=dict(
        FORCE=dict(pot=POT / "11.16.26-ALONG-FORCE.csv", scope=SCOPE / "11.16.26_ALONG_FORCE_scope_log_20261116_115456.csv"),
        LENGTH=dict(pot=POT / "11.16.26-ALONG-DISTANC.csv", scope=SCOPE / "11.16.26_ALONG_DISTANCE_scope_log_20261116_143845.csv", length_sign="auto"),
    ),
    longterm=dict(pot=POT / "11.16.26-ALONG-FORC-LONGTERM.csv", scope=SCOPE / "11.16.26_ALONG_LONGTERM_TEST_DISTANCE_scope_log_20261116_181217.csv",
                  note="1000 cycles of +0.7/-0.7 V, 20 s per phase, started 18:12 on 11.16 right after the LENGTH marathon (file says FORC but it is the LENGTH/DISTANCE lever mode); "
                       "the export also holds an aborted 213-pt MultiStep started 18:11:51"),
    eis_before="11.16 11:31:32, appended spectrum in 11.16.26-ALONG-DISTANC.csv (read by stamp)", eis_after="two sweeps back to back, 17:20:22 and 17:38:40, in 11.16.26-ALONG-DISTANC.csv",
)
SAMPLES["against_3"] = dict(
    label="AGAINST #3 (-30 C, 0.15 mA/cm2)", short="AGAINST #3", color="#c2491b", base="against", round=2, date="2026-11-17", has_ppy=True,
    L0_mm=5.1, W_mm=6.0, T_mm=0.143,         # reported 2026-11-17 (length first given as 4.0, re-measured as 5.1 the same evening)
    runs=dict(
        FORCE=dict(pot=POT / "11.17.26-AGAINST-FORCE.csv", scope=SCOPE / "11.17.26_AGAINST_FORCE_scope_log_20261117_114801.csv",
                   note="export also holds a 2-scan CV at 11:07 and an OCP at 11:23 taken before the scope log started (dropped by the window filter)"),
        LENGTH=dict(pot=POT / "11.17.26-AGAINST_DISTANCE_finalEIS.csv", scope=SCOPE / "11.17.26_AGAINST_LENGTH_scope_log_20261117_144018.csv", length_sign="auto",
                    exclude_meas=[("OCP", 3)],    # OCP[3] 14:39:24 = a 60 s OCP aborted before the scope log started; OCP[4] 14:40:24 is the real start OCP
                    lever_jumps=[(4464.5, 4471.0)],   # Yitong adjusted the instrument during the 50 mV/s CV (scan 2): the lever ramps -15 um over 4465-4470 s; held flat + offset removed
                    note="cumulative export: also holds every FORCE block (dropped by the window filter)"),
    ),
    eis_before="11.17 11:28:30, appended spectrum in 11.17.26-AGAINST_DISTANCE_finalEIS.csv (read by stamp)",
    eis_after="two sweeps back to back, 17:21:56 and 17:40:12, appended spectra in 11.17.26-AGAINST_DISTANCE_finalEIS.csv",
)
# ---------------------------------------------------------------- round 3 (11.23-11.30: three raw decell controls, two pure PPy films). Dimensions from Yitong, 2026-11-30.
# The PalmSens PC clock runs ~170 s BEHIND the scope PC in this batch (it was ~10 s ahead before): the four PPy runs cross-correlate at +169..+171 s
# (|r| up to 0.92) and all ten scope logs start 168.7-170.8 s after their block's stamp. CLOCK3 is added to every stamp; PPy runs then sync on the lever, the decells
# (no response) use exactly this value. FORCE logs start early: decell with the 10 mV/s conditioning CVs, PPy with OCP + EIS -> start=("OCP", n) is the protocol's own start OCP.
CLOCK3 = 170.0


def _r3(id_, date, label, short, color, base, dims, f_pot, l_pot, f_scope, l_scope, start, eis_before, eis_after, f_dips=(), l_dips=(), note=""):
    ppy = base == "pure_ppy"; W, L0, T = dims
    common = dict(stamp_shift_s=CLOCK3, resample_dt=0.49, **({} if ppy else {"pot_delta_s": 0.0}))
    SAMPLES[id_] = dict(label=label, short=short, color=color, base=base, round=3, date=date, has_ppy=ppy, L0_mm=L0, W_mm=W, T_mm=T,
                        runs=dict(FORCE=dict(pot=POT / f_pot, scope=SCOPE / f_scope, start_meas=start, lever_dips=list(f_dips), note=note, **common),
                                  LENGTH=dict(pot=POT / l_pot, scope=SCOPE / l_scope, length_sign="auto" if ppy else +1, lever_dips=list(l_dips), **common)),
                        eis_before=eis_before, eis_after=eis_after)


_r3("decell_2", "2026-11-23", "Raw decell ECM #2 (no PPy)", "decell #2", "#0b7a52", "decell", (3.1, 4.0, 0.0825), "11.23.26_DECELL_FORC.csv", "11.23.26_DECELL_LENGTH.csv",
    "11.23.26_DECELL_FORCE_scope_log_20261123_102527_NOTE--startedwithtwo10mvpersec_conditioning_cycles_then5minOCP_then_EIS_andonlythendidtheactualusualstuffstart.csv",
    "11.23.26_DECELL_LENGTH_scope_log_20261123_135805.csv", ("OCP", 1), "11.23 10:47:43", "11.23 16:36:48 and 16:55:03 (an EIS at 13:47:34, between the runs, stopped at 58 of 67 points: not used)",
    note="conditioning was THREE 10 mV/s scans (10:22:37, 1204 s), after one aborted 10:18:46")
_r3("pure_ppy_3", "2026-11-24", "Pure PPy film #3", "PPy #3", "#5b5b59", "pure_ppy", (4.4, 5.8, 0.0575), "11.24.26_PURE_PPY_FORCE_FIRST_EIS.csv", "11.24.26_PURE_PPY_LENGTH_ANDFINALEIS.csv",
    "11.24.26_PURE_PPY_FORCE_scope_log_20261124_124045_one_note_reading_started_right_with_open_circuit5min_andEIS_first_run_notlike11.23.26_which_also_included_conditioning_also_thefirstEISwasatest.csv",
    "11.24.26_PURE_PPY_LENGTHscope_log_20261124_160424.csv", ("OCP", 2), "11.24 12:42:59 (11:48:39 was a test)", "11.24 18:43:08 and 19:01:23",
    f_dips=[(5305.5, 5313.5)], l_dips=[(16.4, 24.5)])            # lever bumped: 7 s excursions that return to the trend (dips: bridged, no offset removed)
_r3("pure_ppy_4", "2026-11-25", "Pure PPy film #4", "PPy #4", "#a3a3a0", "pure_ppy", (4.5, 5.4, 0.031), "11.25.26-PurePPY_FORC.csv", "11.25.26-PUREPPY_LENGTH_withfinalEIS.csv",
    "11.25.26_PURE_PPY_FORCE_scope_log_20261125_104456_note-5minOCP_and_EIS_tacked_to_the_start_of_this_recording_Like_in11.24.26.csv",
    "11.25.26_PURE_PPY_LENGTH_scope_log_20261125_135234.csv", ("OCP", 2), "11.25 10:47:09", "11.25 16:31:20 and 16:49:35 (10:00:41 and 17:11:05 are bare platinum: code/eis_platinum.py)")
_r3("decell_3", "2026-11-27", "Raw decell ECM #3 (no PPy)", "decell #3", "#66c9a0", "decell", (3.8, 3.4, 0.0640), "11.27.26_DECELL_FORCE.csv", "11.27.26_DECELL_LENGTH.csv",
    "11.27.26_DECELL_FORCE_scope_log_20261127_120152_NOTE-started_with_two10mvpersec_conditioning_cycles_EIS_and5minOCP_before_noraml_start.csv",
    "11.27.26_DECELL_LENGTH_scope_log_20261127_153323.csv", ("OCP", 1), "11.27 12:17:28", "11.27 18:12:06 and 18:30:21", l_dips=[(2704.5, 2721.5)])
_r3("decell_4", "2026-11-30", "Raw decell ECM #4 (no PPy)", "decell #4", "#2f9e44", "decell", (3.9, 3.4, 0.043), "11.30.26_DECELL_FORC.csv", "11.30.26_DECELL_LENGTH.csv",
    "11.30.26_DECELL_FORCE_scope_log_20261130_102619_note-startedwithconditioning_then5minocp_thenEIS_before_gettingintoit.csv",
    "11.30.26_DECELL_LENGTH_scope_log_20261130_135000.csv", ("OCP", 1), "11.30 10:41:55", "11.30 16:28:37 and 16:46:52")
# ---------------------------------------------------------------- round 4 (12.02-12.08, added 2026-12-09). Same 170 s PalmSens clock lag (checked: every log starts
# 168-173 s after the stamp of its first block). Dimensions from Yitong 2026-12-09 (W, L0, T in mm).
def _r4(id_, date, label, short, color, base, dims, f_pot, l_pot, f_scope, l_scope, f_start, l_start, eis_before, eis_after, sync=True, note="", **extra):
    W, L0, T = dims
    common = dict(stamp_shift_s=CLOCK3, resample_dt=0.49, **({} if sync else {"pot_delta_s": 0.0}))
    SAMPLES[id_] = dict(label=label, short=short, color=color, base=base, round=4, date=date, has_ppy=True, L0_mm=L0, W_mm=W, T_mm=T,
                        runs=dict(FORCE=dict(pot=POT / f_pot, scope=SCOPE / f_scope, start_meas=f_start, note=note, **common),
                                  LENGTH=dict(pot=POT / l_pot, scope=SCOPE / l_scope, start_meas=l_start, length_sign="auto", **common)),
                        eis_before=eis_before, eis_after=eis_after, **extra)


_r4("pure_ppy_5", "2026-12-02", "Pure PPy film #5", "PPy #5", "#6e6e6b", "pure_ppy", (4.2, 4.0, 0.0485), "12.2.26-PURE_PPY_FORCE.csv", "12.2.26-PURE_PPY_LENGTH.csv",
    "12.2.26_PURE_PPY_FORCE_scope_log_20261202_113010.csv", "12.2.26_PURE_PPY_LENGTH_scope_log_20261202_142816.csv", ("OCP", 2), ("OCP", 4),
    "12.02 10:48:37", "12.02 17:06:52 and 17:25:07",
    note="export also holds OCP 10:43, OCP 11:06, a 5 mV/s CV at 11:11 and an aborted CV at 11:25, all before the log started (dropped)")
_r4("against_4", "2026-12-04", "AGAINST #4", "AGAINST #4", "#e0855a", "against", (5.5, 2.5, 0.065), "12.4.26-AGAINST-FORCE.csv", "12.4.26-AGAINST-LENGTH.csv",
    "12.4.26_AGAINST_FORCE_scope_log_20261204_104646_note_started_with_conditioning_OCP_EIS_before_meat.csv",
    "12.4.26_DECELL_LENGTH_scope_log_20261204_140845.csv",            # file says DECELL but it is the AGAINST LENGTH run (starts at the AGAINST export's OCP[3], 14:05:53 + 170 s)
    ("OCP", 1), ("OCP", 3), "12.04 11:02:17 (09:47:49 = the bare-Pt control's before sweep, not this piece)", "12.04 16:47:20 and 17:05:35",
    note="Yitong's message called the 12/4 piece ALONG; every file says AGAINST (and the 12.04 Instron strip AGaINST, 0.065 mm). Registered as AGAINST; "
         "dims 5.5 W x 2.5 L x 0.065 T as given ('5.5mm thick' read as width)")
_r4("pure_ppy_6", "2026-12-08", "Pure PPy film #6", "PPy #6", "#8c8c89", "pure_ppy", (2.8, 6.0, 0.04),
    "12.09.26_PURE_PPY_RCEXPERIMENTS_0OHMS_AND_LENGTH_EXPERIMENT.csv", "12.09.26_PURE_PPY_RCEXPERIMENTS_0OHMS_AND_LENGTH_EXPERIMENT.csv",
    "12.08.26_PURE_PPY_FORCE_scope_log_20261208_103000_note_started_along_OCP_then_EIS_thenOCP_andonlythenthefullyitinerary_5mvpersecscan,2.5mvpersecscan,etc.csv",
    "12.08.26_ADoozy!_RCExperiments_0Ohm_resistor_PurePPY_thenmoves_straightinto_OCP_then_EIS_thentheCV_curves_and_square_wave_experiments_withEIS_at_the_end_for_DISTANCEscope_log_20261208_202956.csv",
    ("OCP", 1), ("OCP", 8), "12.08 10:32:09", "12.08 23:58:28 and 12.09 00:16:43 (FORCE end: 13:31:50, 13:50:04)",
    note="between FORCE and LENGTH the same mount ran the series-resistor (RC) test: 100/330/1000/3300 ohm (own scope logs) and 0 ohm (start of the LENGTH log, "
         "cut by start_meas); see code/rc_series_resistor.py. The 200 s block of the LENGTH run has 3 cycles (200SEC_WAVES_3CYCLES), the FORCE run 2.")
# Two PPy-tissue electrodes (WE + CE both muscle) on the lever, WE = the piece on the lever (2.8 W x 3.3 L x 0.099 T). FORCE log starts with 2 x 10 mV/s
# conditioning scans and NO OCP (straight into 5 mV/s): start = the 5 mV/s CV[0]. LENGTH log starts at the 5 mV/s CV[9] (its OCP[0] ran 16 min earlier).
_r4("two_muscle", "2026-12-05", "Two-muscle cell (PPy-tissue WE and CE)", "2-muscle", "#7b5cd6", "two_muscle", (2.8, 3.3, 0.099),
    "12.5.26_TWO_MUSCLE_ELECTRODES_FORCE.csv", "12.5.26_TWO_MUSCLE_ELECTRODES_DISTANCE.csv",
    "12.5.26_bicep_tricep_twomuscle_electrodes_FORCE_scope_log_20261205_140540_note_starts_with_2cyclesof_10mvpersec_conditionig_then_NO_OCP_immediately_into5mvpersec_then2.5mvpersec_then5mvpersec_etc.csv",
    "12.05.26_BICEP_TRICEP_2muscle_electrode_LENGTH_scope_log_20261205_170644.csv", ("CV", 0), ("CV", 9), "none", "none")
for k, S in SAMPLES.items():
    S.setdefault("round", 1); S.setdefault("base", k)
ORDER = ["pure_ppy", "along", "against", "decell"]
ORDER2 = ["pure_ppy_2", "along_2", "against_2", "along_3", "along_4", "against_3"]
ORDER3 = ["decell_2", "pure_ppy_3", "pure_ppy_4", "decell_3", "decell_4"]      # 11.23-11.30
ORDER2 = ORDER2 + ORDER3      # every script that loops ORDER + ORDER2 picks the new pieces up; ROUND2 below is round 2 alone
ROUND2 = [s_ for s_ in ORDER2 if s_ not in ORDER3]
ORDER4 = ["pure_ppy_5", "against_4", "two_muscle", "pure_ppy_6"]   # 12.02-12.08; NOT appended to ORDER2 (comparison scripts would pick up the two-muscle cell)


def volume_cm3(s):
    return s["L0_mm"] * s["W_mm"] * s["T_mm"] * 1e-3


def out_prefix(sample, mode):
    d = RESULTS / sample
    d.mkdir(parents=True, exist_ok=True)
    return str(d / f"{mode}_")


# decell #1 (11.06, 0.024 mm) is OUT of every comparison and pooled figure (Yitong 2026-12-01): 99 kPa creep artefact at 1500 s, decell #2-#4 agree at 4-5 kPa.
# Its own folder, one-pager and the per-piece EIS inventory stay.
EXCLUDE_COMPARE = {"decell"}

# Pieces that only have a 1000-cycle run (kept out of SAMPLES so the marathon loops do not pick them up).
# Separate ALONG piece, +/-0.7 V, same lever mount and gain as #3/#4 (confirmed by Yitong 2026-12-02); "#5" is a working label.
LONGTERM_ONLY = {"along_5": dict(
    short="ALONG #5", date="2026-12-01", L0_mm=3.2, W_mm=4.0, T_mm=0.24,   # given 2026-12-02
   
    longterm=dict(pot=POT / "12.2.26_1000_run_ALONG.csv", scope=SCOPE / "12.2.26_1000_run_ALONG_scope_log_20261201_103130.csv",
                  half_s=19.8, scope_t0_s=0.0, scope_average=2,
                  note="sign switches every 19.8 s on the export clock, 0.3 s sampling, no CE potential. Stamp is 421 s after the scope start, but the "
                       "ripple runs from scope t ~0 to ~39840 s = 1000 x 39.84 s, so the stamp is not used."))}

# PPy film #3 (11.24) is out of every Instron comparison, before AND after (Yitong 2026-12-02: "a bit rubbish", actuation being redone). Raw files and instron_table.csv rows stay.
EXCLUDE_INSTRON = {"pure_ppy_3"}
