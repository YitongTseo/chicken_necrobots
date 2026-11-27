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
    L0_mm=3.5, W_mm=2.8, T_mm=0.097,         # measured 2026-11-16 (same piece for the marathon and the 1000-cycle test)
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
for k, S in SAMPLES.items():
    S.setdefault("round", 1); S.setdefault("base", k)
ORDER = ["pure_ppy", "along", "against", "decell"]
ORDER2 = ["pure_ppy_2", "along_2", "against_2", "along_3", "along_4", "against_3"]


def volume_cm3(s):
    return s["L0_mm"] * s["W_mm"] * s["T_mm"] * 1e-3


def out_prefix(sample, mode):
    d = RESULTS / sample
    d.mkdir(parents=True, exist_ok=True)
    return str(d / f"{mode}_")
