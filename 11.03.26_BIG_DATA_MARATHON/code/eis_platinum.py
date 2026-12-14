"""Bare-platinum EIS of 11.25 (10:00:41 before, 17:11:05 after that day's actuation): the cell-and-contact baseline, read by stamp.
Outputs results/eis/platinum_before_after.png, platinum_spectra.csv"""
import re, sys
from pathlib import Path
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import POT, RESULTS
from eis_before_after import eis_sections
OUT = RESULTS / "eis"
B = eis_sections(POT / "11.25.26-EIS-pure_PLATINUM_before_actuation.csv")["2026-11-25 10:00:41"].assign(stage="before")
A = eis_sections(POT / "11.25.26-EIS-pure_PLATINUM_after_actuation.csv")["2026-11-25 17:11:05"].assign(stage="after")
pd.concat([B, A]).to_csv(OUT / "platinum_spectra.csv", index=False)       # 11.25 only (read by eis_platinum_fit.py and paper_figures/eis_before_after_fits.py)
# 2nd bare-Pt control, 12.04 (added 2026-12-10), same day/solution as AGAINST 4: before = 09:47:49 (the ONLY sweep in the PLATINUM_BEFORE export;
# it had been mistaken for an AGAINST 4 first try), after = 17:26:10 (after AGAINST 4's two after-sweeps). Both Pt runs -> platinum_spectra_all.csv
B2 = eis_sections(POT / "12.4.26-PLATINUM_ELECTRODE_EIS_BEFORE_ACTUATION.csv")["2026-12-04 09:47:49"].assign(stage="before")
A2 = eis_sections(POT / "12.4.26-PLATINUM_ELECTRODE_EIS_afterACTUATION.csv")["2026-12-04 17:26:10"].assign(stage="after")
pd.concat([B.assign(pt="Pt 11.25"), A.assign(pt="Pt 11.25"), B2.assign(pt="Pt 12.04"), A2.assign(pt="Pt 12.04")]).to_csv(OUT / "platinum_spectra_all.csv", index=False)
for t in (B2, A2): print("Pt 12.04", t.stage.iloc[0], "Z' 50 kHz", round(t.Zre_ohm.iloc[0], 1), "|Z| 10 mHz", t.Z_ohm.iloc[-1])
fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
for t, c in ((B, "#2a78d6"), (A, "#eb6834")):
    l = f"{t.stage.iloc[0]}: Z' at 50 kHz {t.Zre_ohm.iloc[0]:.1f} ohm"
    ax[0].plot(t.Zre_ohm, t.Zim_ohm, "o-", color=c, ms=3, lw=1, label=l); ax[1].loglog(t.f_Hz, t.Z_ohm, "o-", color=c, ms=3, lw=1); ax[2].semilogx(t.f_Hz, t.negphase_deg, "o-", color=c, ms=3, lw=1); print(l, t.Z_ohm.iloc[-1])
for a, (x, y) in zip(ax, (("Z' (ohm)", "-Z'' (ohm)"), ("f (Hz)", "|Z| (ohm)"), ("f (Hz)", "-phase (deg)"))): a.set_xlabel(x); a.set_ylabel(y); a.grid(alpha=.3)
ax[0].legend(fontsize=8); fig.suptitle("Bare platinum, EIS before and after the 11.25 actuation day"); fig.tight_layout(); fig.savefig(OUT / "platinum_before_after.png", dpi=150)
