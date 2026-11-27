"""One-off repair (2026-11-17): clean_potentiostat_exports.py v1 applied its column filter to the appended impedance-section rows too,
so kept spectra lost fields in files where dropped blocks sat in the first eight columns. This rebuilds those sections from the
pre-clean results/eis/eis_spectra.csv snapshot (kept as potentiostat_readings/_eis_spectra_preclean_snapshot_20261117.csv) in
PSTrace's own section format and appends them to each spectrum's home file (truncated sections are removed first).
Usage: /opt/miniconda3/bin/python code/repair_eis_sections.py"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import POT
SNAP = pd.read_csv(POT / "_eis_spectra_preclean_snapshot_20261117.csv")
# stamp -> (sample, stage) and home files (same table as eis_before_after.ASSIGN)
src = open(Path(__file__).with_name("eis_before_after.py")).read(); ns = {"__file__": "x"}; exec(src[src.index("ASSIGN = ["):src.index("FALLBACK")], ns)
ASSIGN = ns["ASSIGN"]; WANT = {stamp: (s, st) for s, st, _, stamp in ASSIGN}


def num(x):
    return repr(float(x))          # shortest round-tripping text: the snapshot holds the export's own (already rounded) values


def section_lines(sample, stage, stamp, idx):
    t = SNAP[(SNAP["sample"] == sample) & (SNAP.stage == stage)]
    assert len(t) == 67, (sample, stage, len(t))
    sfx = f" [{idx}]" if idx else ""
    out = [f"Measurement:,Impedance Spectroscopy{sfx}", "Notes:,", f"Date and time:,{stamp}", f"Fixed at 67 freqs{sfx}",
           "freq / Hz,neg. Phase / °,Idc / uA,Z / Ohm,Z' / Ohm,Z'' / Ohm,Cs / F,"]
    for _, r in t.iterrows():
        out.append(",".join(num(v) for v in (r.f_Hz, r.negphase_deg, r.Idc_uA, r.Z_ohm, r.Zre_ohm, r.Zim_ohm)) + f",{r.Cs_F:.3E},")
    return out


def sections(lines):
    out = []; i = 0
    while i < len(lines):
        if lines[i].startswith("Measurement:") and i + 1 < len(lines) and lines[i + 1].startswith("Notes:"):
            s0 = i - 1 if i > 0 and lines[i - 1].lstrip("﻿") == "File date:" else i
            j = i + 1
            while not lines[j].startswith("Date and time:"): j += 1
            stamp = lines[j].split(",")[1].strip(); k = j
            while not lines[k].startswith("freq"): k += 1
            e = k + 1; ok = True; vals = []
            while e < len(lines) and re.match(r"^\d", lines[e]):
                fs = [x for x in lines[e].split(",") if x != ""]; ok = ok and len(fs) >= 7
                if len(fs) >= 7: vals.append([float(x) for x in fs[:7]])
                e += 1
            ok = ok and (e - k - 1) == 67
            if ok and stamp in WANT:                                   # values must equal the snapshot exactly
                s_, st_ = WANT[stamp]; t = SNAP[(SNAP["sample"] == s_) & (SNAP.stage == st_)][["f_Hz", "negphase_deg", "Idc_uA", "Z_ohm", "Zre_ohm", "Zim_ohm", "Cs_F"]].values
                ok = (abs(np.array(vals) - t) <= 1e-9 * np.maximum(abs(t), 1)).all()
            out.append(dict(start=s0, end=e, stamp=stamp, ok=ok)); i = e
        else:
            i += 1
    return out


by_file = {}
for s, st, fname, stamp in ASSIGN:
    by_file.setdefault(fname, []).append((s, st, stamp))
for fname, want in by_file.items():
    f = POT / fname; txt = open(f, encoding="utf-16", newline="").read(); eol = "\r\n" if "\r\n" in txt else "\n"; lines = txt.split(eol)
    secs = sections(lines); have = {x["stamp"]: x for x in secs}
    bad = [x for x in secs if not x["ok"]]; missing = [(s, st, stamp) for s, st, stamp in want if stamp not in have or not have[stamp]["ok"]]
    if not bad and not missing:
        print(f"ok       {fname}"); continue
    # drop truncated sections (bottom-up), then append the rebuilt ones at the end
    for x in sorted(bad, key=lambda x: -x["start"]): del lines[x["start"]:x["end"]]
    while lines and lines[-1].strip(",") == "": lines.pop()
    add = []
    for n, (s, st, stamp) in enumerate(missing):
        add += [""] + section_lines(s, st, stamp, n + 1)
    with open(f, "w", encoding="utf-16", newline="") as fh:
        fh.write(eol.join(lines + add + [""]))
    print(f"REPAIRED {fname}: removed {len(bad)} truncated section(s), appended {len(missing)}: " + ", ".join(stamp[5:] for _, _, stamp in missing))
