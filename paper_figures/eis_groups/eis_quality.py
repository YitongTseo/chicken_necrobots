"""Data-quality score for every marathon EIS spectrum, used to pick the 3 least messy pieces per group (Yitong 2026-12-02: "the EIS data is honestly quite messy").

Two scores per spectrum (50 kHz -> 10 mHz, 67 points):
  KK   = Kramers-Kronig residual (lin-KK, Schonleber et al. 2014): Z is fitted with R0 + sum_k R_k/(1 + j w tau_k) + 1/(j w C) + j w L, tau_k log-spaced
         over the measured range (M = 2 per decade = 14), linear least squares on Re and Im jointly, weighted by 1/|Z|.  Any causal, linear, STEADY
         system fits this; drift during the sweep (the after-actuation OCP still moving) or noise does not.  Score = rms of (Z - Zfit)/|Z| over Re and Im, in %.
  jag  = point-to-point jaggedness: rms of the 2nd difference of log10|Z| (x1000) and of the phase (deg) along frequency, summed.  Smooth spectra -> small.
Spectrum score = KK / median(KK) + jag / median(jag) over all spectra (each term ~1 for a typical spectrum), so a spectrum must be both steady and smooth.
Piece score = the WORSE of its before and after spectrum scores (after = 2nd sweep where one exists); lowest 3 per group are chosen.
Outputs: eis_quality.csv (every spectrum), eis_quality_pieces.csv (per piece, ranked within group).
Run: /opt/miniconda3/bin/python paper_figures/eis_groups/eis_quality.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
OUT = Path(__file__).resolve().parent; MAR = OUT.parents[1] / "11.03.26_BIG_DATA_MARATHON"
sys.path.insert(0, str(MAR / "code")); from samples import SAMPLES  # noqa: E402
GROUPS = {"ALONG": ["along", "along_2", "along_3", "along_4"], "AGAINST": ["against", "against_2", "against_3"],
          "PPy film": ["pure_ppy", "pure_ppy_2", "pure_ppy_3", "pure_ppy_4"], "Decell": ["decell", "decell_2", "decell_3", "decell_4"]}
d = pd.read_csv(MAR / "results/eis/eis_spectra.csv")
d = d[d.stage != "before (no bottom clamp)"]      # AGAINST 1 without the bottom clamp: a different set-up, never compared (Yitong 2026-12-02)


def linkk(f, Z, per_decade=2):
    w = 2 * np.pi * f; M = int(round(np.log10(f.max() / f.min()) * per_decade))
    tau = 1 / (2 * np.pi * np.logspace(np.log10(f.min()), np.log10(f.max()), M))
    cols = [np.ones_like(w, complex)] + [1 / (1 + 1j * w * t) for t in tau] + [1 / (1j * w), 1j * w]
    A = np.array(cols).T; wt = 1 / np.abs(Z)
    AA = np.vstack([A.real * wt[:, None], A.imag * wt[:, None]]); b = np.r_[Z.real * wt, Z.imag * wt]
    p, *_ = np.linalg.lstsq(AA, b, rcond=None); Zf = A @ p
    r = (Z - Zf) / np.abs(Z)
    return 100 * np.sqrt(np.mean(np.r_[r.real, r.imag] ** 2)), Zf


rows = []
for g, ps in GROUPS.items():
    for s in ps:
        for st in sorted(d[d["sample"] == s].stage.unique()):
            t = d[(d["sample"] == s) & (d.stage == st)].sort_values("f_Hz")
            f = t.f_Hz.values; Z = t.Zre_ohm.values - 1j * t.Zim_ohm.values
            kk, _ = linkk(f, Z)
            jag = 1000 * np.sqrt(np.mean(np.diff(np.log10(t.Z_ohm.values), 2) ** 2)) + np.sqrt(np.mean(np.diff(t.negphase_deg.values, 2) ** 2))
            rows.append(dict(group=g, sample=s, piece=SAMPLES[s]["short"], stage=st, KK_resid_pct=kk, jaggedness=jag))
q = pd.DataFrame(rows); q["score"] = q.KK_resid_pct / q.KK_resid_pct.median() + q.jaggedness / q.jaggedness.median(); q.round(3).to_csv(OUT / "eis_quality.csv", index=False)


def pick(s, kind):
    sub = q[q["sample"] == s]
    if kind == "before": return sub[sub.stage == "before"].iloc[0]
    a2 = sub[sub.stage == "after (2nd sweep)"]
    return a2.iloc[0] if len(a2) else sub[sub.stage == "after"].iloc[0]


P = []
for g, ps in GROUPS.items():
    for s in ps:
        b, a = pick(s, "before"), pick(s, "after")
        P.append(dict(group=g, sample=s, piece=SAMPLES[s]["short"], KK_before=b.KK_resid_pct, KK_after=a.KK_resid_pct, after_sweep=a.stage,
                      jag_before=b.jaggedness, jag_after=a.jaggedness, score_before=b.score, score_after=a.score, score_worst=max(b.score, a.score)))
P = pd.DataFrame(P)
P["rank_in_group"] = P.groupby("group").score_worst.rank(method="first").astype(int)
P = P.sort_values(["group", "rank_in_group"], key=lambda c: c.map({g: k for k, g in enumerate(GROUPS)}) if c.name == "group" else c)
P["chosen"] = P.rank_in_group <= 3
P.round(3).to_csv(OUT / "eis_quality_pieces.csv", index=False)
pd.set_option("display.width", 200); print(q.round(2).to_string(index=False)); print(); print(P.round(2).to_string(index=False))
