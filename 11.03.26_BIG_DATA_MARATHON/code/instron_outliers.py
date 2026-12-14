"""Outlier screen of the Instron results, identical for every group (category x before/after): log values; Grubbs (two-sided 5 %, n >= 3), modified z (MAD) > 3.5 (n >= 4),
Tukey fences 1.5 IQR (n >= 4). Strain at 300 mN is NOT screened (2026-12-02): it is set by the cross-section, not the material. Output outlier_screen.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
O = Path(__file__).resolve().parents[1] / "results" / "instron"
def screen(d, metrics, src):
    out = []
    for (c, r), g in d.groupby(["category", "row"]):
        for m in metrics:
            h = g[["piece", m]].dropna(); h = h[h[m] > 0]; n = len(h)
            if n < 3: continue
            v = np.log(h[m].values); i = int(np.argmax(np.abs(v - v.mean()))); G = abs(v[i] - v.mean()) / v.std(ddof=1); t = stats.t.ppf(1 - .05 / (2 * n), n - 2); Gc = (n - 1) / np.sqrt(n) * np.sqrt(t * t / (n - 2 + t * t))
            mad = np.median(np.abs(v - np.median(v))); z = .6745 * np.abs(v - np.median(v)) / mad if mad > 0 else v * 0; q1, q3 = np.percentile(v, [25, 75]); f = (v < q1 - 1.5 * (q3 - q1)) | (v > q3 + 1.5 * (q3 - q1))
            k = int(np.argmax(z)); out.append(dict(source=src, category=c, row=r, metric=m, n=n, piece=h.piece.iloc[i], value=h[m].iloc[i], x_vs_median=h[m].iloc[i] / h[m].median(), G=G, G_crit=Gc, grubbs=G > Gc, mad_z=z.max(), mad=n >= 4 and z.max() > 3.5, mad_piece=h.piece.iloc[k], tukey=n >= 4 and bool(f.any())))
    return out
C = pd.read_csv(O / "cyclic_table.csv"); P = pd.read_csv(O / "all_before_after.csv")
R = pd.DataFrame(screen(C[C.status == "ok"], ["E_300_MPa", "E_unload_MPa", "loss_frac"], "cyclic") + screen(P, ["E_MPa", "UTS_MPa", "strain_pct", "toughness"], "pull"))
R.to_csv(O / "outlier_screen.csv", index=False); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); print(R.round(2).to_string())
# RULE (2026-12-02): a piece-state leaves the cleaned set if >= 2 of the 3 tests flag the SAME piece on the same metric (MAD and Tukey need n >= 4, so n = 3 groups never lose a piece on Grubbs alone).
R["votes"] = R.grubbs.astype(int) + (R.mad & (R.mad_piece == R.piece)).astype(int) + R.tukey.astype(int); F = R[R.votes >= 2]
F[["category", "row", "piece"]].drop_duplicates().to_csv(O / "outliers.csv", index=False); R.to_csv(O / "outlier_screen.csv", index=False); print("\nREMOVED:\n", F[["source", "category", "row", "metric", "piece", "value", "x_vs_median", "votes"]].round(2).to_string())
