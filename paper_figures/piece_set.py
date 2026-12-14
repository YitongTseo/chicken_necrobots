"""The actuation comparison set used by the square-wave and CV figures (supplement_sw/, supplement_cv/), in one place.

Pieces = 11.03.26_BIG_DATA_MARATHON/code/samples.py ids.  Round-1 pieces, decell 1 and PPy 3 stay out (see METHODS_NOTES.md).
2026-12-09 (Yitong): AGAINST 4 (12.04) added; PPy film 5 (12.02) and 6 (12.08) added.  PPy strain keeps the old PPy 2 (LENGTH only)
and takes only the BEST new run for strain: PPy 5 (0.81 % vs 0.28 % at 100 s holds, 1.26 vs 0.36 % at 5 mV/s).  So
    PPy strain (LENGTH run, also its current / charge) = PPy 2, 4, 5
    PPy stress (FORCE run)                             = PPy 4, 5, 6      (PPy 2 has no FORCE run)
"""
GROUPS = {"ALONG": ["along_2", "along_3", "along_4"], "AGAINST": ["against_2", "against_3", "against_4"],
          "PPy": ["pure_ppy_2", "pure_ppy_4", "pure_ppy_5", "pure_ppy_6"], "Decell": ["decell_2", "decell_3", "decell_4"]}
GCOL = {"ALONG": "#2a6fbb", "AGAINST": "#d9622b", "PPy": "#3b3b3b", "Decell": "#16a07a"}
SKIP = {("pure_ppy_6", "LENGTH")}        # PPy 6: stress only (its LENGTH run is the weaker of the two new PPy strain runs)


def uses(piece, mode):
    """True if this piece's LENGTH (strain, j, Q) or FORCE (stress) run belongs in the comparison figures."""
    return (piece, mode) not in SKIP


def name(piece):
    g = next(g for g, ss in GROUPS.items() if piece in ss)
    return f"{g} {piece.split('_')[-1]}"
