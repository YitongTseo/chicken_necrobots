"""Mechanical summary table -> LaTeX (booktabs), standalone preview and cropped PDF (Yitong 2026-12-03).
Cyclic loading (20 cycles to 300 mN, 1.5 mm/min; last cycle; each cycle zeroed where its load crosses 0 N, strain over the taut length):
  E_cyclic = secant 100-300 mN on loading; energy lost = 1 - W_unload / W_load; permanent stretch = shift of the zero-force point, cycle 2 -> 20, % of the 3 mm grip.
Pull to failure (after the cycles, or the single ramp of a piece that broke first): strength, strain at strength, toughness to strength.
Sources: marathon results/instron/outliers_removed/cyclic_table.csv and all_before_after.csv.  Pieces: as the cleaned figures (PPy film 3 excluded from all Instron;
PPy-tissue ALONG 3 after excluded as an outlier from the CYCLIC figures), EXCEPT: every pulled piece (incl. first-ramp breaks such as ALONG 3 after) is in the pull columns; decell ALONG 222548 IS included (marked GOOD by Yitong; it was left out of the cyclic figures as not settled);
PPy-tissue AGAINST 2 is excluded everywhere (Yitong: the only AGAINST that survived the cycles, not trusted) -> no cyclic values for PPy-tissue AGAINST.
One n column = all pieces tested (broke in brackets); decell AGAINST row back with pull values only (Yitong 2026-12-03).
2026-12-16: PPy-tissue AGAINST before gains two unpaired 12.16 unactuated strips (1216a 0.25 mm, 1216b 0.14 mm; both broke on the first ramp) -> n 1 -> 3.  Mean +- SD; n = 1 shown as the single value.
Run: /opt/miniconda3/bin/python paper_figures/cyclic_table.py   (renders cyclic_table.pdf, cropped)"""
from pathlib import Path
import subprocess, numpy as np, pandas as pd, pymupdf
OUT = Path(__file__).resolve().parent; SRC = OUT.parent / "11.03.26_BIG_DATA_MARATHON/results/instron/outliers_removed"
C = pd.read_csv(SRC / "cyclic_table.csv"); P = pd.read_csv(SRC.parent / "all_before_after.csv")      # ALL pulled pieces (PPy film 3 already excluded): a first-ramp break is a real strength
DROP = {("PPy AGAINST", "#2"), ("PPy ALONG", "#3"), ("PPy film", "#2b"), ("PPy film", "#5")}      # Yitong 2026-12-03: ALONG 3 out before AND after (its after strip broke); PPy film 2b = the unpaired 2nd unactuated strip of film 2
C = C[[(a, b) not in DROP for a, b in zip(C.category, C.piece)]]; P = P[[(a, b) not in DROP for a, b in zip(P.category, P.piece)]]
C = C[(C.status == "ok") | (C.piece == "222548")]
ROWS = [("PPy film", "PPy film"), ("PPy ALONG", "PPy--tissue, ALONG"), ("PPy AGAINST", "PPy--tissue, AGAINST"), ("decell ALONG", "Decell, ALONG"), ("decell AGAINST", "Decell, AGAINST")]
CC = [("E_300_MPa", 1, 1), ("loss_frac", 100, 0), ("slack_growth_c2_last_pct", 1, 2)]; PC = [("UTS_MPa", 1, 2), ("strain_pct", 1, 0), ("toughness", 1, 0)]
def fmt(v, d):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if not len(v): return "--"
    dd = 0 if abs(v.mean()) >= 100 else max(d, 1) if abs(v.mean()) < 10 and d == 0 else d       # small values keep one decimal (avoids "8 +- 0")
    return f"${v.mean():.{dd}f}$" if len(v) == 1 else f"${v.mean():.{dd}f} \\pm {v.std(ddof=1):.{dd}f}$"
body, csv = [], []
for key, name in ROWS:
    for st in ("before", "after"):
        c = C[(C.category == key) & (C.row == st)]; p = P[(P.category == key) & (P.row == st)]
        if c.empty and p.empty: continue
        broke = int((p.cycles < 20).sum()); nn = f"{len(p)}" + (f" ({broke})" if broke else "")        # ONE n: every piece tested; in brackets those that broke before finishing the cycles
        cells = [nn] + [fmt(c[k] * s, d) for k, s, d in CC] + [fmt(p[k] * s, d) for k, s, d in PC]
        body.append(f"    {name if st == 'before' else ''} & {st.capitalize()} & " + " & ".join(cells) + r" \\")
        csv.append(dict(group=name.replace("--", "-"), state=st, n_cyclic=len(c), n_pull=len(p), **{f"{k}_mean": (c if (k, s, d) in CC else p)[k].mean() * s for k, s, d in CC + PC}, **{f"{k}_sd": (c if (k, s, d) in CC else p)[k].std(ddof=1) * s for k, s, d in CC + PC}))
    body.append(r"    \addlinespace")
body = body[:-1]
tex = r"""\begin{table}[ht]
  \centering
  \caption{Mechanical properties of the films and tissue constructs before and after actuation.}
  \label{tab:mechanics}
  \small
  \begin{tabular}{llc@{\hspace{10pt}}ccc@{\hspace{14pt}}ccc}
    \toprule
     & & & \multicolumn{3}{c}{Cyclic loading (cycle 20 of 20, to 300\,mN)} & \multicolumn{3}{c}{Pull to failure} \\
    \cmidrule(lr){4-6} \cmidrule(lr){7-9}
     & & $n$ & $E_\mathrm{cyclic}$ & Energy lost & Permanent & Strength & Strain at & Toughness \\
     & & (broke) & (MPa) & per cycle (\%) & stretch (\%) & (MPa) & strength (\%) & (kJ\,m$^{-3}$) \\
    \midrule
""" + "\n".join(body) + r"""
    \bottomrule
  \end{tabular}

  \vspace{2pt}
  \begin{minipage}{0.97\linewidth}\footnotesize
    $n$: strips tested; in brackets, those that broke before completing the 20 cycles. Mean $\pm$ SD (a single value where only one strip contributes). Cyclic values: strips that completed the cycles; pull-to-failure values: every strip, including those that broke early (from the ramp on which they broke). Before and after are different strips. Cyclic loading at 1.5\,mm\,min$^{-1}$; each cycle is zeroed where its load crosses 0\,N and strain is taken over the taut length there.
    $E_\mathrm{cyclic}$: secant 100--300\,mN on loading. Energy lost $= 1 - W_\mathrm{unload}/W_\mathrm{load}$. Permanent stretch: shift of the zero-force point from cycle 2 to cycle 20, as \% of the 3\,mm grip length.
    Pull to failure at 1.5\,mm\,min$^{-1}$ after the cycles; strain counted from 2\,\% of the maximum stress; toughness = area under the curve up to the strength.
    PPy--tissue AGAINST: the one strip per state that completed the cycles is excluded as unreliable (not counted in $n$). Not included: PPy--tissue ALONG run 3 (its after strip broke on the first ramp; both strips removed) and a second, unpaired unactuated strip of one PPy film.
    300\,mN is a different stress for each piece (1--4\,MPa for films, 0.3--1.4\,MPa for tissue).
  \end{minipage}
\end{table}
"""
# ---- manifest: the exact strips behind the mechanical analysis (Yitong 2026-12-03: "these specific ones are the ones for the mechanical analysis")
IT = pd.read_csv(SRC.parent / "instron_table.csv"); DT = pd.read_csv(SRC.parent / "decell_table.csv"); SID = {"PPy film": "pure_ppy", "PPy ALONG": "along", "PPy AGAINST": "against"}
def src(cat, row, piece):
    if piece.startswith("#0"): return "10.15.26_march_4_final_experiments/10.14.26_electropol_sample1_unactuated_mechanical (4 x 3.2 x 0.196 mm)"
    if piece.startswith("1216"):                       # 12.16 unpaired unactuated AGAINST strips (added 2026-12-16)
        r = IT[(IT["sample"] == "against_" + piece) & (IT.state == "unactuated")].iloc[0]; return f"instron_readings/{r.file} ({r.L0_mm:g} x {r.W_mm:g} x {r.T_mm:g} mm)"
    if cat.startswith("decell"):
        r = DT[(DT["sample"] == piece) | (DT["sample"] == "decell " + piece)].iloc[0]
    else:
        n = piece[1:].rstrip("b"); s_ = SID[cat] + ("" if n == "1" else f"_{n}"); st_ = ("unactuated_b" if piece.endswith("b") else "unactuated") if row == "before" else "actuated"
        r = IT[(IT["sample"] == s_) & (IT.state == st_)].iloc[0]
    return f"instron_readings/{r.file} ({r.L0_mm:g} x {r.W_mm:g} x {r.T_mm:g} mm)"
ALLP = pd.read_csv(SRC.parent / "all_before_after.csv"); ALLC = pd.read_csv(SRC / "cyclic_table.csv"); man = []
WHY = {("PPy AGAINST", "#2"): "excluded: only AGAINST strip to survive the cycles, not trusted (Yitong)", ("PPy ALONG", "#3"): "excluded: run 3 after strip broke on first ramp; both strips removed (Yitong)",
       ("PPy film", "#2b"): "excluded: unpaired 2nd unactuated strip of film 2 (Yitong)", ("PPy film", "#5"): "excluded: Yitong wants PPy film n = 3 (2026-12-10); unpaired (no unactuated strip of film 5)"}
for g_, x in ALLP.iterrows():
    k = (x.category, x.piece); c_ = C[(C.category == x.category) & (C.row == x.row) & (C.piece == x.piece)]
    man.append(dict(group=x.category, state=x.row, piece=x.piece, included=k not in DROP, in_cyclic_columns=bool(len(c_)) and k not in DROP, in_pull_columns=k not in DROP,
                    cycles_completed=int(x.cycles), note=WHY.get(k, "broke before completing the cycles (pull values only)" if x.cycles < 20 else ""), instron_file=src(x.category, x.row, x.piece)))
man.append(dict(group="PPy film", state="both", piece="#3", included=False, in_cyclic_columns=False, in_pull_columns=False, cycles_completed=20, note="excluded from all Instron (Yitong 2026-12-02)", instron_file="instron_readings/20211124_231717_*, 20211124_230628_*"))
M = pd.DataFrame(man).sort_values(["group", "state", "piece"]); M.to_csv(OUT / "mechanics_pieces.csv", index=False)
(OUT / "cyclic_table.tex").write_text(tex); pd.DataFrame(csv).round(3).to_csv(OUT / "cyclic_table_data.csv", index=False)
(OUT / "cyclic_table_preview.tex").write_text("\\documentclass[11pt]{article}\n\\usepackage[margin=0.6in,landscape]{geometry}\n\\usepackage{booktabs}\n\\pagestyle{empty}\n\\begin{document}\n\\input{cyclic_table.tex}\n\\end{document}\n")
subprocess.run(["tectonic", str(OUT / "cyclic_table_preview.tex")], check=True, capture_output=True)
d = pymupdf.open(OUT / "cyclic_table_preview.pdf"); pg = d[0]; r = pymupdf.Rect()
for b in pg.get_text("blocks"): r |= pymupdf.Rect(b[:4])
for dr in pg.get_drawings(): r |= dr["rect"]
pg.set_cropbox(pymupdf.Rect(r.x0 - 6, r.y0 - 6, r.x1 + 6, r.y1 + 6)); d.save(OUT / "cyclic_table.pdf")
print(tex)
