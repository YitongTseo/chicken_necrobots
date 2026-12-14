"""
EIS before/after actuation for every marathon piece.

PSTrace appends every impedance spectrum still open in the session to a curves export, as complete impedance sections
(Measurement / Notes / "Date and time" / Fixed at 67 freqs / freq header / 67 rows) below the column block. Each section
carries its own time stamp, so the spectra are read BY STAMP from the export of the piece's own day (after
code/clean_potentiostat_exports.py every file holds only its own day's spectra; AGAINST #2's after-spectrum, which was only
ever in the 11.14 exports, lives in 11.12.26-EIS-extracted-1655.csv).

Caveat for the before/after comparison: every spectrum is taken at the rest potential measured at the start of the sweep,
after a 300 s open-circuit rest (Yitong 2026-11-18). The protocol ends at -1 V, so the after rest potential is 0.5-0.9 V below
the before one (end OCPs -0.3..-0.6 V) and still drifting 13-16 mV/min; during the ~20 min sweep the held DC level falls
behind the moving OCP, which is why Idc is positive in every "before" and negative, growing, in every "after" spectrum.
Before/after differences therefore mix material change with oxidation state / DC bias; 5 min of rest is not long enough.
ALONG #4 (11.16) and AGAINST #3 (11.17): one before and TWO after sweeps back to back.
Outputs: results/eis/eis_table.csv, eis_spectra.csv, eis_before_after.png (250 dpi) + eis_before_after.pdf (vector)
"""
import sys, re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, ORDER, ORDER2, POT, RESULTS
PANELS = ORDER + ORDER2

OUT = RESULTS / "eis"; OUT.mkdir(parents=True, exist_ok=True)
COLS = ["f_Hz", "negphase_deg", "Idc_uA", "Z_ohm", "Zre_ohm", "Zim_ohm", "Cs_F"]
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.color": "#e1e0d9", "axes.spines.top": False, "axes.spines.right": False})


def eis_sections(path):
    """Every impedance spectrum in a PSTrace export (proper EIS export or the sections appended to a curves export): {stamp: DataFrame}."""
    lines = open(path, encoding="utf-16").read().splitlines(); out = {}; i = 0
    while i < len(lines):
        if lines[i].startswith("Measurement:") and i + 1 < len(lines) and lines[i + 1].startswith("Notes:"):
            j = i + 1
            while not lines[j].startswith("Date and time:"): j += 1
            stamp = lines[j].split(",")[1].strip(); k = j
            while not lines[k].startswith("freq"): k += 1
            rows = []; e = k + 1
            while e < len(lines) and re.match(r"^\d", lines[e]):
                rows.append([float(x) for x in lines[e].split(",")[:7]]); e += 1
            out[stamp] = pd.DataFrame(rows, columns=COLS); i = e
        else:
            i += 1
    return out


# (sample, stage, file, stamp): the stamp is PSTrace's own "Date and time" of the spectrum
ASSIGN = [
    ("pure_ppy", "before", "11.03.26-EIS1_pure_ppy.csv", "2026-11-03 10:19:32"), ("pure_ppy", "after", "11.03.26-EIS-pureppy-1and2.csv", "2026-11-03 17:57:35"),
    ("against", "before (no bottom clamp)", "11.04.26-AGAINST-strain.csv", "2026-11-04 09:53:10"), ("against", "before", "11.04.26-AGAINST-strain.csv", "2026-11-04 10:16:23"),
    ("against", "after", "11.04.26-AGAINST-strain.csv", "2026-11-04 21:12:59"),
    ("decell", "before", "11.05.26-STRAIN-raw-decell.csv", "2026-11-06 10:46:52"), ("decell", "after", "11.05.26-STRAIN-raw-decell.csv", "2026-11-06 18:06:51"),
    ("along", "before", "11.07.26-ALONG-LENGTH.csv", "2026-11-07 11:43:37"), ("along", "after", "11.07.26-ALONG-LENGTH.csv", "2026-11-07 17:28:36"),
    ("pure_ppy_2", "before", "11.10.26-pureppy_DISTANCE_withthefinal1500secondrun-andfinalEIS.csv", "2026-11-10 11:58:22"),
    ("pure_ppy_2", "after", "11.10.26-pureppy_DISTANCE_withthefinal1500secondrun-andfinalEIS.csv", "2026-11-10 18:06:45"),
    ("along_2", "before", "11.11.26-ALONG-DISPLACMENT_andfinalEIS.csv", "2026-11-11 10:54:37"), ("along_2", "after", "11.11.26-ALONG-DISPLACMENT_andfinalEIS.csv", "2026-11-11 16:39:10"),
    ("against_2", "before", "11.12.26-AGAINST-FORC.csv", "2026-11-12 11:10:39"), ("against_2", "after", "11.12.26-EIS-extracted-1655.csv", "2026-11-12 16:55:35"),
    ("along_3", "before", "11.14.26-ALONG-DISTANCE_FINALEIS.csv", "2026-11-14 12:53:29"), ("along_3", "after", "11.14.26-ALONG-DISTANCE_FINALEIS.csv", "2026-11-14 18:38:21"),
    ("along_4", "before", "11.16.26-ALONG-DISTANC.csv", "2026-11-16 11:31:32"), ("along_4", "after", "11.16.26-ALONG-DISTANC.csv", "2026-11-16 17:20:22"),
    ("along_4", "after (2nd sweep)", "11.16.26-ALONG-DISTANC.csv", "2026-11-16 17:38:40"),
    ("against_3", "before", "11.17.26-AGAINST_DISTANCE_finalEIS.csv", "2026-11-17 11:28:30"), ("against_3", "after", "11.17.26-AGAINST_DISTANCE_finalEIS.csv", "2026-11-17 17:21:56"),
    ("against_3", "after (2nd sweep)", "11.17.26-AGAINST_DISTANCE_finalEIS.csv", "2026-11-17 17:40:12"),
    # 11.23-11.30: one before, two after sweeps each. Not used: 11.23 13:47:34 (58 of 67 points, between FORCE and LENGTH), 11.24 11:48:39 (test), 11.25 10:00:41 / 17:11:05 (bare platinum, eis_platinum.py)
    ("decell_2", "before", "11.23.26_DECELL_LENGTH.csv", "2026-11-23 10:47:43"), ("decell_2", "after", "11.23.26_DECELL_LENGTH.csv", "2026-11-23 16:36:48"), ("decell_2", "after (2nd sweep)", "11.23.26_DECELL_LENGTH.csv", "2026-11-23 16:55:03"),
    ("pure_ppy_3", "before", "11.24.26_PURE_PPY_LENGTH_ANDFINALEIS.csv", "2026-11-24 12:42:59"), ("pure_ppy_3", "after", "11.24.26_PURE_PPY_LENGTH_ANDFINALEIS.csv", "2026-11-24 18:43:08"), ("pure_ppy_3", "after (2nd sweep)", "11.24.26_PURE_PPY_LENGTH_ANDFINALEIS.csv", "2026-11-24 19:01:23"),
    ("pure_ppy_4", "before", "11.25.26-PUREPPY_LENGTH_withfinalEIS.csv", "2026-11-25 10:47:09"), ("pure_ppy_4", "after", "11.25.26-PUREPPY_LENGTH_withfinalEIS.csv", "2026-11-25 16:31:20"), ("pure_ppy_4", "after (2nd sweep)", "11.25.26-PUREPPY_LENGTH_withfinalEIS.csv", "2026-11-25 16:49:35"),
    ("decell_3", "before", "11.27.26_DECELL_LENGTH.csv", "2026-11-27 12:17:28"), ("decell_3", "after", "11.27.26_DECELL_LENGTH.csv", "2026-11-27 18:12:06"), ("decell_3", "after (2nd sweep)", "11.27.26_DECELL_LENGTH.csv", "2026-11-27 18:30:21"),
    ("decell_4", "before", "11.30.26_DECELL_LENGTH.csv", "2026-11-30 10:41:55"), ("decell_4", "after", "11.30.26_DECELL_LENGTH.csv", "2026-11-30 16:28:37"), ("decell_4", "after (2nd sweep)", "11.30.26_DECELL_LENGTH.csv", "2026-11-30 16:46:52"),
    # round 4 (12.02-12.08, added 2026-12-10; stamps as registered in samples.py). Not used: 12.04 09:47:49 (= the bare-Pt "before" control, see eis_platinum.py; NOT an AGAINST 4 try),
    # the 12.08 RC-test sweeps 13:31:50 ... 20:52:07 (PPy 6 with series resistors / after its FORCE run; see rc_series_resistor.py). Two-muscle cell: no EIS.
    # PPy 6 "after" = end of its LENGTH run (23:58), i.e. after FORCE + the whole RC test + LENGTH, a longer history than any other piece.
    ("pure_ppy_5", "before", "12.2.26-PURE_PPY_LENGTH.csv", "2026-12-02 10:48:37"), ("pure_ppy_5", "after", "12.2.26-PURE_PPY_LENGTH.csv", "2026-12-02 17:06:52"), ("pure_ppy_5", "after (2nd sweep)", "12.2.26-PURE_PPY_LENGTH.csv", "2026-12-02 17:25:07"),
    ("against_4", "before", "12.4.26-AGAINST-LENGTH.csv", "2026-12-04 11:02:17"), ("against_4", "after", "12.4.26-AGAINST-LENGTH.csv", "2026-12-04 16:47:20"), ("against_4", "after (2nd sweep)", "12.4.26-AGAINST-LENGTH.csv", "2026-12-04 17:05:35"),
    ("pure_ppy_6", "before", "12.09.26_PURE_PPY_RCEXPERIMENTS_0OHMS_AND_LENGTH_EXPERIMENT.csv", "2026-12-08 10:32:09"), ("pure_ppy_6", "after", "12.09.26_PURE_PPY_RCEXPERIMENTS_0OHMS_AND_LENGTH_EXPERIMENT.csv", "2026-12-08 23:58:28"),
    ("pure_ppy_6", "after (2nd sweep)", "12.09.26_PURE_PPY_RCEXPERIMENTS_0OHMS_AND_LENGTH_EXPERIMENT.csv", "2026-12-09 00:16:43"),
]
FALLBACK = {"11.12.26-EIS-extracted-1655.csv": "11.14.26-ALONG-DISTANCE_FINALEIS.csv"}     # before the exports were cleaned
cache = {}
def section(fname, stamp):
    f = POT / fname
    if not f.exists() and fname in FALLBACK: f = POT / FALLBACK[fname]
    if f not in cache: cache[f] = eis_sections(f)
    assert stamp in cache[f], (fname, stamp, list(cache[f]))
    return cache[f][stamp]
spectra = [(s, st, stamp[5:16], section(fname, stamp)) for s, st, fname, stamp in ASSIGN]
print(f"{len(spectra)} spectra read by stamp from {len(cache)} files")

rows, long = [], []
for s, st, when, t in spectra:
    S = SAMPLES[s]; A_cm2 = S["L0_mm"] * S["W_mm"] / 100.0           # one-face geometric footprint
    lo = t.iloc[-1]; jmax = int(t.negphase_deg.idxmax())
    Rs = t.Zre_ohm.iloc[0]
    rows.append(dict(sample=s, stage=st, when=when, Rs_ohm=Rs, Rs_x_A_ohm_cm2=Rs * A_cm2,
                     Z_10mHz_ohm=lo.Z_ohm, Zre_10mHz_ohm=lo.Zre_ohm, Zim_10mHz_ohm=lo.Zim_ohm, R_lf_minus_Rs_ohm=lo.Zre_ohm - Rs,
                     phase_max_deg=t.negphase_deg.max(), f_at_phase_max_Hz=t.f_Hz.iloc[jmax], phase_10mHz_deg=lo.negphase_deg,
                     C_lf_10mHz_mF=1 / (2 * np.pi * lo.f_Hz * lo.Zim_ohm) * 1e3 if lo.Zim_ohm > 0 else np.nan,
                     C_lf_per_vol_F_cm3=(1 / (2 * np.pi * lo.f_Hz * lo.Zim_ohm)) / (S["L0_mm"] * S["W_mm"] * S["T_mm"] * 1e-3) if lo.Zim_ohm > 0 else np.nan,
                     Idc_min_uA=t.Idc_uA.min(), Idc_max_uA=t.Idc_uA.max()))
    long.append(t.assign(sample=s, stage=st))
tab = pd.DataFrame(rows); tab.to_csv(OUT / "eis_table.csv", index=False)
pd.concat(long).to_csv(OUT / "eis_spectra.csv", index=False)
pd.set_option("display.width", 250, "display.float_format", "{:.4g}".format)
print(tab.to_string(index=False))

C_BEF, C_AFT = "#2a78d6", "#eb6834"        # before = blue, after = orange, the same in every panel
# layout: the 10 pieces in order (round 1 then round 2) split into two equal blocks of 5, each block a Nyquist row over a Bode row; saved at 250 dpi + PDF
H = 5; ROWS = [PANELS[i:i + H] for i in range(0, len(PANELS), H)]; NC = max(len(r) for r in ROWS); lf_slopes = []
fig, ax = plt.subplots(2 * len(ROWS), NC, figsize=(4.6 * NC, 4.4 * 2 * len(ROWS)))
for ri, row in enumerate(ROWS):
    for n in range(NC):
        if n >= len(row):
            ax[2 * ri, n].set_visible(False); ax[2 * ri + 1, n].set_visible(False); continue
        s = row[n]; S = SAMPLES[s]; a = ax[2 * ri, n]; b = ax[2 * ri + 1, n]; b2 = b.twinx(); b2.set_ylim(0, 45); b2.grid(False)
        xmax = ymax = 0; zlo = flo = np.inf; zhi = 0
        for st_, col, mfc, ls_ in (("before", C_BEF, C_BEF, "-"), ("after", C_AFT, "white", "-"), ("after (2nd sweep)", C_AFT, "none", ":")):
            sel = [x for x in spectra if x[0] == s and x[1] == st_]
            if not sel:
                continue
            t = sel[0][3]
            a.plot(t.Zre_ohm, t.Zim_ohm, ls_, color=col, lw=1.2, marker="o" if "2nd" not in st_ else "^", ms=2.5, mfc=mfc, mec=col, label=f"{st_} (Idc {t.Idc_uA.min():+.0f}..{t.Idc_uA.max():+.0f} uA)")
            lf = t[t.f_Hz <= 0.1]; slope = np.polyfit(np.log10(lf.f_Hz), np.log10(lf.Z_ohm), 1)[0]; lf_slopes.append((s, st_, slope))   # log-log slope over the lowest decade (10-100 mHz)
            b.loglog(t.f_Hz, t.Z_ohm, ls=ls_, color=col, lw=1.3, label=f"|Z| {st_} (slope {slope:+.2f} below 0.1 Hz)")
            zlo = min(zlo, t.Z_ohm.min()); zhi = max(zhi, t.Z_ohm.max()); flo = min(flo, t.f_Hz.min())
            b2.semilogx(t.f_Hz, t.negphase_deg, ":", color=col, lw=1.0, label=f"-phase {st_}")
            xmax = max(xmax, t.Zre_ohm.max()); ymax = max(ymax, t.Zim_ohm.max())
        a.set_xlim(0, xmax * 1.05); a.set_ylim(0, max(ymax * 1.15, 1))                 # origin at (0, 0), each panel scaled to its own data
        a.plot([0, ymax * 1.15], [0, ymax * 1.15], "--", color="0.55", lw=0.9, zorder=0, label="45 deg (slope 1) from the origin")
        a.set_title(f"{S['label']}\nNyquist (50 kHz -> 10 mHz)", fontsize=9); a.set_xlabel("Z' (ohm)"); a.set_ylabel("-Z'' (ohm)"); a.legend(fontsize=7)
        b.set_xlabel("f (Hz)"); b.set_ylabel("|Z| (ohm, log scale), solid"); b.set_title("Bode (solid log|Z|, dotted -phase)", fontsize=9); b.grid(True, which="minor", axis="y", alpha=0.25)
        mid = (np.log10(zlo) + np.log10(zhi)) / 2; half = max(1.0, (np.log10(zhi) - np.log10(zlo)) / 2 + 0.2)    # every |Z| axis spans >= 2 decades, so slopes compare across panels
        b.set_ylim(10 ** (mid - half), 10 ** (mid + half))
        b.plot([flo, flo * 10 ** (2 * half)], [10 ** (mid + half), 10 ** (mid - half)], "--", color="0.55", lw=0.9, zorder=0, label="slope -1 (pure capacitor)")
        h1, l1 = b.get_legend_handles_labels(); h2, l2 = b2.get_legend_handles_labels(); b.legend(h1 + h2, l1 + l2, fontsize=6.5, loc="upper right")
        if n == len(row) - 1: b2.set_ylabel("-phase (deg), dotted")
fig.suptitle("EIS before (blue) / after (orange; ALONG #4, AGAINST #3 and the 11.23-11.30 pieces have two back-to-back after-sweeps: 1st solid, 2nd dotted) the marathon. Pieces in run order: round 1 (11.03-11.06) = first four panels, then round 2 (11.10-11.17), then 11.23-11.30.\n"
             "EIS at the rest potential measured after a 300 s open-circuit rest; Idc sign flips before->after (the after OCP is still drifting), so DC bias differs. Nyquist axes start at the origin, each panel on its own scale; grey dashed = slope-1 line from the origin (45 deg at equal scales). Bode |Z| axes span 2 decades; grey dashed = slope -1", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.975))
fig.savefig(OUT / "eis_before_after.png", dpi=250); fig.savefig(OUT / "eis_before_after.pdf"); plt.close(fig)
print(pd.DataFrame(lf_slopes, columns=["sample", "stage", "Z_slope_below_0.1Hz"]).to_string(index=False)); print("wrote", OUT)
