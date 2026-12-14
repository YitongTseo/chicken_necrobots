"""EDS elemental weight ratios (C:O, O:N, N:S) for pure PPy, pure decell tissue and electropolymerised tissue
-> LaTeX table (booktabs) + standalone preview.

Pure PPy   : 3 spot spectra (pureppy_06_EDS01, _06_EDS02, _07_EDS01)       } 7.24.26_FIB_SEM_EDS/EDS.xlsx
Decell     : 3 spot spectra (decell_07_EDS1, _08_EDS1, _09_EDS1)           }
Electropol : electropol_02 line scan, the 64 points beyond 3.0 um (below the Pt cap), each renormalised to
             C+N+O+S = 100 wt%  (reproduces Yitong's 81.17 / 7.47 / 6.70 / 4.65 wt% exactly).
Ratio = ratio of mean wt%; uncertainty = SD propagated from the two elements' SDs (independent errors).
Decell N:S is not quantifiable: S is 0.02-0.15 wt% with sigma 0.02-0.07 (detection limit) -> reported as >20.

Run:  python paper_figures/eds_ratio_table.py   (then: tectonic paper_figures/eds_ratio_table_preview.tex)
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent

SPOTS = {  # wt% from EDS.xlsx (Tru-Q)
    "ppy":    {"C": [82.68, 83.31, 82.85], "O": [8.22, 6.76, 7.93], "N": [6.87, 7.33, 6.82], "S": [1.35, 1.57, 1.55]},
    "decell": {"C": [93.69, 83.99, 85.47], "O": [6.29, 12.06, 11.90], "N": [0.00, 3.63, 2.39], "S": [0.02, 0.15, 0.05]},
}
line = pd.read_csv(ROOT / "7.24.26_FIB_SEM_EDS/electropol_02_Line.csv", encoding="utf-8-sig").dropna(axis=1, how="all")
line.columns = ["x", "C", "O", "Pt", "S", "N"]
ep = line[line.x > 3.0][["C", "O", "N", "S"]]
ep = ep.div(ep.sum(axis=1), axis=0) * 100
SPOTS["ep"] = {k: ep[k].to_numpy() for k in "CONS"}

PAIRS = [("C", "O"), ("O", "N"), ("N", "S")]
COLS = [("ppy", "Pure PPy"), ("decell", "Decell tissue"), ("ep", "Electropolymerised")]


def ratio(v, a, b):
    m = {k: np.mean(x) for k, x in v.items()}
    s = {k: np.std(x, ddof=1) for k, x in v.items()}
    r = m[a] / m[b]
    return r, r * np.hypot(s[a] / m[a], s[b] / m[b])


def fmt(r, sd):
    d = 2 if r < 2 else 1
    return f"${r:.{d}f} \\pm {sd:.{d}f}$"


rows = []
for a, b in PAIRS:
    cells = []
    for key, _ in COLS:
        r, sd = ratio(SPOTS[key], a, b)
        print(f"{a}:{b} {key:7s} {r:6.2f} +/- {sd:.2f}")
        cells.append("$>$20$^{a}$" if (key, a, b) == ("decell", "N", "S") else fmt(r, sd))
    rows.append(f"{a}:{b} & " + " & ".join(cells) + r" \\")
n = {k: len(SPOTS[k]["C"]) for k, _ in COLS}

table = r"""\begin{table}[ht]
  \centering
  \caption{EDS elemental weight ratios of pure polypyrrole, decellularised tissue and electropolymerised tissue.}
  \label{tab:eds_ratios}
  \begin{tabular}{lccc}
    \toprule
     & Pure PPy & Decell tissue & Electropolymerised \\
    \midrule
""" + "\n".join("    " + r for r in rows) + r"""
    \bottomrule
  \end{tabular}

  \vspace{2pt}
  \begin{minipage}{0.9\linewidth}\footnotesize
    Ratios of mean wt\%; $\pm$ SD propagated from the element SDs. Pure PPy and decell tissue: """ + \
    f"$n = {n['ppy']}$ and ${n['decell']}$ spot spectra; electropolymerised: $n = {n['ep']}$ line-scan points below the Pt cap, " + r"""renormalised to C+N+O+S.
    $^{a}$S at the EDS detection limit ($\leq$0.15 wt\%), so N:S is indicative only.
  \end{minipage}
\end{table}
"""
(OUT / "eds_ratio_table.tex").write_text(table)
(OUT / "eds_ratio_table_preview.tex").write_text(
    "\\documentclass[11pt]{article}\n\\usepackage[margin=1in]{geometry}\n\\usepackage{booktabs}\n"
    "\\pagestyle{empty}\n\\begin{document}\n\\input{eds_ratio_table.tex}\n\\end{document}\n")
print("wrote eds_ratio_table.tex + eds_ratio_table_preview.tex")
