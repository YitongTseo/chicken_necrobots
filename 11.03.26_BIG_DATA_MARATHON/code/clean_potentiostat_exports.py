"""Remove bleed-over from the PSTrace exports in potentiostat_readings/ (Yitong, 2026-11-17).

PSTrace exports are cumulative: a "curves" export carries every measurement still open in the session, and the EIS spectra of
the session are appended below the column block as complete impedance sections ("File date / Measurement / Date and time /
Fixed at 67 freqs / freq header / 67 rows"). So a LENGTH export also holds the day's FORCE blocks, and both hold spectra and
blocks from earlier days (11.17: ALONG #4's three spectra of 11.16; 11.14: AGAINST #2's polymerisation of 11.12; 11.05/11.06:
an aborted AGAINST CV of 11.04 and the pure-PPy / AGAINST spectra of 11.03-11.04; ...).

Rules (a file's "session date" = the majority date of its own column blocks):
  R1  impedance section whose "Date and time" date != session date -> removed. Every spectrum is kept in the files of its own
      day (the proper EIS exports of 11.03/11.07/11.10/11.11, or the day's FORCE/LENGTH exports). A spectrum that would then
      survive nowhere is first written to its own proper EIS file (<MM.DD>.26-EIS-extracted-<HHMM>.csv).
  R2  column block (CV/MA/OCP/CP/LSV) whose stamp date != session date -> removed if an identical block (same name, stamp and
      data) lives in a file of its own date; otherwise all such blocks of one date are first written to
      <MM.DD>.26-extracted-from-<file>.csv (same column layout), then removed. Only run exports are treated this way (files
      named chronopot*/LSV*/LONGTERM* are archives of polymerisations and are left alone).
  R3  in a LENGTH/DISTANCE export, blocks identical (name, stamp, data) to blocks of the same day's FORCE export -> removed.
  R4  the stray "Cyclic Voltammetry [1]" stamped 2026-11-04 12:35:17 (aborted AGAINST first try) is kept only in
      11.04.26-AGAINST-stress-first-try-but-not-cmopleted.csv.
Files are rewritten in the original form (UTF-16 LE with BOM, CRLF, trailing comma per data row). The appended impedance sections
(columns 0-7) are copied through untouched; v1 of this script column-filtered them too and truncated the kept spectra, which were
rebuilt from the pre-clean eis_spectra.csv snapshot by code/repair_eis_sections.py (2026-11-17).
Usage: python code/clean_potentiostat_exports.py            (dry run: prints the plan)
       python code/clean_potentiostat_exports.py --apply    (rewrites the files; keep a backup of potentiostat_readings/ first)"""
import sys, re, hashlib
from pathlib import Path
from collections import defaultdict, Counter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import POT

APPLY = "--apply" in sys.argv
ARCHIVE = ("chronopot", "LSV", "LONGTERM", "open_circuit")
STRAY = "2026-11-04 12:35:17"; STRAY_HOME = "11.04.26-AGAINST-stress-first-try-but-not-cmopleted.csv"
FORCE_OF = {"11.11.26-ALONG-DISPLACMENT_andfinalEIS.csv": "11.11.26-ALONG-FORCE.csv", "11.14.26-ALONG-DISTANCE_FINALEIS.csv": "11.14.26-ALONG_FORC.csv",
            "11.16.26-ALONG-DISTANC.csv": "11.16.26-ALONG-FORCE.csv", "11.17.26-AGAINST_DISTANCE_finalEIS.csv": "11.17.26-AGAINST-FORCE.csv"}


def read(f):
    txt = open(f, encoding="utf-16", newline="").read(); eol = "\r\n" if "\r\n" in txt else "\n"
    return [l.split(",") for l in txt.split(eol)], eol


class Export:
    def __init__(self, f):
        self.f = f; self.rows, self.eol = read(f); self.name = f.name
        self.proper = len(self.rows) > 1 and self.rows[1][0].startswith("Measurement:")      # a proper EIS export: only its sections matter (homes)
        self.blocks = []; self.sections = []; self.session = None
        if len(self.rows) < 7: return
        # impedance sections appended under the first columns: each one starts with its own BOM + "File date:" (PSTrace concatenates files)
        i = 0 if self.proper else 6
        while i < len(self.rows):
            # a spectrum = [File date (only the first of a run of spectra, with its own BOM)] Measurement / Notes / Date and time / Fixed at / freq header / 67 rows
            if self.rows[i] and self.rows[i][0].startswith("Measurement:") and i + 1 < len(self.rows) and self.rows[i + 1][0].startswith("Notes:"):
                if i > 0 and self.rows[i - 1][0].lstrip("\ufeff") == "File date:": i -= 1
                j = i + 1
                while j < len(self.rows) and not self.rows[j][0].startswith("Date and time:"): j += 1
                stamp = self.rows[j][1].strip(); k = j
                while k < len(self.rows) and not self.rows[k][0].startswith("freq"): k += 1
                e = k + 1
                while e < len(self.rows) and re.match(r"^\d", self.rows[e][0] or ""): e += 1
                self.sections.append(dict(start=i, end=e, stamp=stamp, date=stamp[:10], n=e - k - 1)); i = e
            else:
                i += 1
        if self.proper: return
        in_sec = set(); [in_sec.update(range(s["start"], s["end"])) for s in self.sections]
        names, stamps = self.rows[3], self.rows[4]
        for c in range(0, len(names) - 1, 2):
            nm = names[c].strip()
            if not nm: continue
            st = stamps[c + 1].strip() if c + 1 < len(stamps) else ""
            col = [("", "") if (c < 8 and 6 + k in in_sec) else (r[c] if c < len(r) else "", r[c + 1] if c + 1 < len(r) else "") for k, r in enumerate(self.rows[6:])]
            n = max((i for i, (a, b) in enumerate(col) if a or b), default=-1) + 1
            h = hashlib.md5("\n".join(f"{a},{b}" for a, b in col[:n]).encode()).hexdigest()[:10]
            self.blocks.append(dict(col=c, name=nm, stamp=st, date=st[:10], hash=h, nrows=n))
        self.session = Counter(b["date"] for b in self.blocks).most_common(1)[0][0] if self.blocks else None

    def write_rows(self, rows, path):
        with open(path, "w", encoding="utf-16", newline="") as fh:
            fh.write(self.eol.join(",".join(r) for r in rows))


exports = {f.name: Export(f) for f in sorted(POT.glob("*.csv"))}
run_files = {n: E for n, E in exports.items() if not E.proper and E.blocks and not any(k in n for k in ARCHIVE)}
# where does each (name, stamp, hash) block live in a file of its own date?  where does each EIS stamp live in a file of its own date?
home_block = defaultdict(set); home_sec = defaultdict(set)
for n, E in exports.items():
    for b in E.blocks:
        if b["date"] == E.session: home_block[(b["name"], b["stamp"], b["hash"])].add(n)
    for s in E.sections:
        if E.session is None or s["date"] == E.session: home_sec[s["stamp"]].add(n)
plan = {}; extract_secs = {}; extract_blocks = defaultdict(dict)
for n, E in run_files.items():
    drop_b, drop_s, why = [], [], []
    for b in E.blocks:
        key = (b["name"], b["stamp"], b["hash"])
        if b["stamp"] == STRAY and n != STRAY_HOME:
            drop_b.append(b); why.append(f"R4 stray {b['stamp']} {b['name'][:28]}"); continue
        if b["date"] != E.session:
            if home_block[key]:
                drop_b.append(b); why.append(f"R2 {b['stamp']} {b['name'][:28]} (home {sorted(home_block[key])[0]})")
            else:
                prev = extract_blocks[b["date"]].get((b["name"], b["stamp"]))
                if prev is None or b["nrows"] > prev[1]["nrows"]: extract_blocks[b["date"]][(b["name"], b["stamp"])] = (n, b)
                drop_b.append(b); why.append(f"R2 {b['stamp']} {b['name'][:28]} -> EXTRACT (no home)")
            continue
        if n in FORCE_OF:
            F = exports[FORCE_OF[n]]
            if any((x["name"], x["stamp"], x["hash"]) == key for x in F.blocks):
                drop_b.append(b); why.append(f"R3 {b['stamp']} {b['name'][:28]} (= {FORCE_OF[n]})")
            elif any((x["name"], x["stamp"]) == key[:2] for x in F.blocks):
                why.append(f"KEEP {b['stamp']} {b['name'][:28]}: also in {FORCE_OF[n]} but with different data ({b['nrows']} rows here)")
    for s in E.sections:
        if s["date"] != E.session:
            drop_s.append(s)
            if home_sec[s["stamp"]]: why.append(f"R1 EIS {s['stamp']} (home {sorted(home_sec[s['stamp']])[0]})")
            else:
                why.append(f"R1 EIS {s['stamp']} -> EXTRACT (no home)")
                if s["stamp"] not in extract_secs: extract_secs[s["stamp"]] = (n, s)
    plan[n] = (drop_b, drop_s, why)

print(f"{'file':70s} session  blocks  EIS   drop-blocks drop-EIS")
for n, E in exports.items():
    if E.proper: print(f"{n:70s} proper EIS export, untouched: " + ", ".join(x["stamp"] for x in E.sections)); continue
    if n not in run_files: print(f"{n:70s} {E.session}  {len(E.blocks):3d}   {len(E.sections):3d}   archive, untouched"); continue
    db, ds, why = plan[n]; print(f"{n:70s} {E.session}  {len(E.blocks):3d}   {len(E.sections):3d}   {len(db):3d}      {len(ds):3d}   EIS kept: " + ", ".join(x["stamp"][5:] for x in E.sections if x not in ds))
    for w in why: print("      " + w)
print("\nEXTRACTIONS (would be written to potentiostat_readings/):")
for st, (n, s) in extract_secs.items(): print(f"  EIS {st} from {n} -> {st[5:7]}.{st[8:10]}.26-EIS-extracted-{st[11:13]}{st[14:16]}.csv")
for d, blocks in extract_blocks.items():
    src = Counter(n for n, b in blocks.values()).most_common(1)[0][0]
    print(f"  {len(blocks)} blocks of {d} from {src} -> {d[5:7]}.{d[8:10]}.26-extracted-from-{src}")
    for (nm, st), (n, b) in blocks.items(): print(f"      {st} {nm[:50]} ({b['nrows']} rows, from {n})")

if not APPLY:
    print("\nDRY RUN: nothing written. Re-run with --apply."); sys.exit()

# ---- apply: extractions first (from the untouched sources), then rewrites
for st, (n, s) in extract_secs.items():
    E = exports[n]; rows = [r[:8] for r in E.rows[s["start"]:s["end"]]]; rows[0][0] = rows[0][0].lstrip("\ufeff"); out = POT / f"{st[5:7]}.{st[8:10]}.26-EIS-extracted-{st[11:13]}{st[14:16]}.csv"
    E.write_rows(rows + [[""]], out); print("wrote", out.name)
for d, blocks in extract_blocks.items():
    src = Counter(n for n, b in blocks.values()).most_common(1)[0][0]; E = exports[src]
    cols = []
    for (nm, st), (n, b) in blocks.items():
        X = exports[n]; cols.append((X, b))
    H = max(b["nrows"] for X, b in cols)
    rows = [E.rows[0][:2], E.rows[1][:2], E.rows[2][:2]] + [[] for _ in range(3 + H)]
    for X, b in cols:
        c = b["col"]
        for k in (3, 4, 5): rows[k] += [X.rows[k][c], X.rows[k][c + 1] if c + 1 < len(X.rows[k]) else ""]
        for i in range(H):
            r = X.rows[6 + i] if 6 + i < len(X.rows) else []
            rows[6 + i] += [r[c] if c < len(r) else "", r[c + 1] if c + 1 < len(r) else ""]
    out = POT / f"{d[5:7]}.{d[8:10]}.26-extracted-from-{src}"; E.write_rows(rows + [[""]], out); print("wrote", out.name)
for n, (db, ds, why) in plan.items():
    if not db and not ds: continue
    E = exports[n]; rows = [list(r) for r in E.rows]
    sec_rows = set(); [sec_rows.update(range(s["start"], s["end"])) for s in ds]
    for i in sec_rows:
        for c in range(min(8, len(rows[i]))): rows[i][c] = ""
    dropc = set(); [dropc.update((b["col"], b["col"] + 1)) for b in db]
    keep_sec = set(); [keep_sec.update(range(x["start"], x["end"])) for x in E.sections if x not in ds]
    # the appended impedance sections live in columns 0-7 and must NOT be column-filtered (v1 of this script did, and truncated them);
    # they may only share a row with a dropped block, never with a kept one (checked)
    for i in keep_sec:
        assert all(v == "" for c, v in enumerate(rows[i]) if c >= 8 and c not in dropc), (n, i, "kept block data beside a kept EIS section")
    rows = [(r[:8] if i in keep_sec else [v for c, v in enumerate(r) if c not in dropc]) for i, r in enumerate(rows)]
    W = max(len(r) for r in rows[6:]) if len(rows) > 6 else 0
    # trailing: drop fully-empty rows at the end (keep one blank), keep each row's own field count otherwise
    while len(rows) > 7 and all(v == "" for v in rows[-1]) and all(v == "" for v in rows[-2]): rows.pop()
    E.write_rows(rows, E.f); print(f"rewrote {n}: -{len(db)} blocks, -{len(ds)} EIS sections")
print("done")
