"""One place that decides which equivalent circuit each spectrum is reported with (2026-11-18 decision):
   before the actuation day  -> R-Wo    (one arc: Rs + [CPE || (Rct + Wo)])
   after (and 2nd sweep)     -> HF+R-Wo (two arcs: Rs + [R1 || CPE1] + [CPE || (Rct + Wo)]; the extra fast arc is the
                                          contact / skin that appears at 1 to 70 kHz after a day of cycling)
Both fits are in results/eis/eis_fits.csv; `pick` returns the chosen row, `z_of` evaluates it, `rs_total` gives the
series resistance comparable with the raw Z'(50 kHz) reading (Rs alone for one arc; Rs + R1 for two arcs, since the raw
50 kHz point sits part-way through the contact arc)."""
import numpy as np, pandas as pd

MODEL_FOR = lambda stage: "R-Wo" if stage.startswith("before") else "HF+R-Wo"


def z_rwo(p, w):
    Rs, Rct, Q, n, RW, tau = p; s = np.sqrt(1j * w * tau)
    return Rs + 1 / (Q * (1j * w) ** n + 1 / (Rct + RW / np.tanh(s) / s))


def z_hf_rwo(p, w):
    Rs, R1, Q1, n1, Rct, Q, n, RW, tau = p
    return Rs + R1 / (1 + R1 * Q1 * (1j * w) ** n1) + z_rwo([0.0, Rct, Q, n, RW, tau], w)


def z_of(row, w):
    if row.model == "HF+R-Wo":
        return z_hf_rwo([row.Rs, row.R1, row.Q1, row.n1, row.Rct, row.Q, row.n, row.R_W, row.tau], w)
    return z_rwo([row.Rs, row.Rct, row.Q, row.n, row.R_W, row.tau], w)


def load_fits(path):
    """eis_fits.csv reduced to the chosen model per stage, indexed by (sample, stage); adds Rs_series and arc_label."""
    F = pd.read_csv(path); F = F[[m == MODEL_FOR(s) for m, s in zip(F.model, F.stage)]].copy()
    F["Rs_series"] = np.where(F.model == "HF+R-Wo", F.Rs + F.R1, F.Rs)
    return F.set_index(["sample", "stage"])


def label_of(row, rms=True):
    s = f"Rct {row.Rct:.0f}, R_W {row.R_W:.0f} ohm, tau_W {row.tau:.2g} s"
    if row.model == "HF+R-Wo":
        s = f"two arcs: Rs {row.Rs:.0f} + R1 {row.R1:.0f} ohm (f1 {row.f1_Hz:.2g} Hz), " + s
    else:
        s = f"one arc: Rs {row.Rs:.0f} ohm, " + s + f", n {row.n:.2f}"
    return s + (f", rms {row.rms_rel_pct:.1f} %" if rms else "")
