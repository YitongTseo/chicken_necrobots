"""LaTeX table: CV loop height (delta = max - min within one scan) of strain and stress by scan rate, mean +- SD across pieces per group.
Same pieces and same loops as cv_four_panel.py (ALONG 2-4, AGAINST 2-3, PPy 2 & 4, decell 2-4; last non-conditioning scan per rate;
straight line through the scan start and end removed, i.e. the creep-corrected loop).  5-200 mV/s (2.5 mV/s left out, as in the figures).  Sweep time = one full
+1 -> -1 -> +1 V scan = 4 V / rate.  SD = sample SD across pieces (n - 1); PPy stress is n = 1 (PPy 2 has no FORCE run) -> no SD.
Outputs: cv_delta_table.tex (booktabs), cv_delta_table.csv (per piece), cv_delta_table_preview.tex.
Run: /opt/miniconda3/bin/python paper_figures/supplement_cv/cv_delta_table.py   (then: tectonic paper_figures/supplement_cv/cv_delta_table_preview.tex)"""
from pathlib import Path
import pickle, numpy as np, pandas as pd
OUT = Path(__file__).resolve().parent; SRC = OUT.parents[1] / "11.03.26_BIG_DATA_MARATHON/results"
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[1])); from piece_set import GROUPS as _G, uses   # shared piece set (2026-12-09): AGAINST 2-4, PPy strain 2/4/5, stress 4/5/6
GROUPS = {g: _G[g] for g in ("Decell", "ALONG", "AGAINST", "PPy")}
RATES = [5, 10, 20, 50, 100, 200]   # 2.5 mV/s left out (Yitong 2026-12-03), as in the CV figures
rows = []
for g, ss in GROUPS.items():
    for s in ss:
        for mode, q in (("LENGTH", "strain"), ("FORCE", "stress")):
            if not uses(s, mode): continue
            r = pickle.load(open(SRC / s / f"{mode}_res.pkl", "rb")); cv = r["cv"]; cv = cv[~cv.label.str.contains("cond")]; last = cv.groupby("rate_mV_s").block.max()
            if not set(RATES) <= set(last.index): continue                   # PPy 2 FORCE aborted
            for rt in RATES:
                rows.append(dict(group=g, piece=s, quantity=q, rate_mV_s=rt, delta=np.ptp(r["cv_curves"][int(last[rt])]["y"]) * float(r["meta"]["norm"])))
P = pd.DataFrame(rows); P.round(5).to_csv(OUT / "cv_delta_table.csv", index=False)
S = P.groupby(["quantity", "group", "rate_mV_s"]).delta.agg(["mean", "std", "size"]).reset_index()

def fmt(m, sd, n):
    if n < 2 or not np.isfinite(sd): return f"${m:.{dec(m)}f}$"
    d = dec(sd); return f"${m:.{d}f} \\pm {sd:.{d}f}$"
def dec(x):                                                              # two significant figures of the SD (or of the value)
    x = abs(x); return 0 if x >= 10 else max(0, 1 - int(np.floor(np.log10(x)))) if x > 0 else 2
N = {(q, g): int(S[(S.quantity == q) & (S.group == g)]["size"].iloc[0]) for q in ("strain", "stress") for g in GROUPS}
L = [r"\begin{table}[ht]", r"  \centering",
     r"  \caption{CV loop height ($\Delta$, maximum minus minimum within one scan) of strain and blocked stress by scan rate. Mean $\pm$ SD across pieces.}",
     r"  \label{tab:cv_deltas}", r"  \begin{tabular}{rr" + "c" * len(GROUPS) + "}", r"    \toprule",
     "    Scan rate & Sweep time & " + " & ".join(GROUPS) + r" \\",
     r"    (mV\,s$^{-1}$) & (s) & " + " & ".join([""] * len(GROUPS)) + r" \\"]
for q, ttl in (("strain", r"Strain $\Delta$ (\%)"), ("stress", r"Stress $\Delta$ (kPa)")):
    L += [r"    \midrule", f"    \\multicolumn{{{2 + len(GROUPS)}}}{{l}}{{\\textit{{{ttl}}}}} \\\\",
          "    & & " + " & ".join(f"$n = {N[(q, g)]}$" for g in GROUPS) + r" \\", r"    \addlinespace[2pt]"]
    for rt in RATES:
        cells = []
        for g in GROUPS:
            x = S[(S.quantity == q) & (S.group == g) & (S.rate_mV_s == rt)].iloc[0]; cells.append(fmt(x["mean"], x["std"], int(x["size"])))
        L.append(f"    {rt:g} & {4000 / rt:g} & " + " & ".join(cells) + r" \\")
L += [r"    \bottomrule", r"  \end{tabular}", "", r"  \vspace{2pt}", r"  \begin{minipage}{0.92\linewidth}\footnotesize",
      r"    $\Delta$ from the last scan at each rate (+1 $\to$ $-$1 $\to$ +1 V); a straight line through the scan's start and end values was removed to correct for creep."
      r" Sweep time is one full scan (4~V divided by the scan rate). 5 and 10~mV\,s$^{-1}$ were single scans; 20--200~mV\,s$^{-1}$ use the second of two."
      r" Decell: pieces 2--4; ALONG: 2--4; AGAINST: 2--4; PPy film: strain 2, 4, 5; stress 4, 5, 6.",
      r"  \end{minipage}", r"\end{table}"]
(OUT / "cv_delta_table.tex").write_text("\n".join(L) + "\n")
(OUT / "cv_delta_table_preview.tex").write_text("\\documentclass[11pt]{article}\n\\usepackage[margin=0.8in]{geometry}\n\\usepackage{booktabs}\n\\pagestyle{empty}\n\\begin{document}\n\\input{cv_delta_table.tex}\n\\end{document}\n")
print("\n".join(L))
