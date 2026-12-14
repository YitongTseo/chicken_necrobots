"""Readable view of the chosen fits (one-arc R-Wo before, two-arc HF+R-Wo after; see eis_models.py) on top of the measured spectra: one row per piece, Nyquist (full), Nyquist high-frequency zoom,
Bode |Z| and Bode phase; before (blue) and after (orange) with the second after-sweep dotted. Markers = data on the fitted
window, crosses = points dropped by the drift cutoff, lines = the fitted model evaluated on the window. Parameters from
results/eis/eis_fits.csv. Outputs results/eis/eis_fits_overview_round1.png and _round2.png."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, ORDER, ROUND2, ORDER3, RESULTS
from eis_models import load_fits, z_of, label_of
OUT = RESULTS / "eis"
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.color": "#e1e0d9", "axes.spines.top": False, "axes.spines.right": False})
sp = pd.read_csv(OUT / "eis_spectra.csv"); sp = sp[~sp.stage.str.contains("clamp")]
fits = load_fits(OUT / "eis_fits.csv")
C = {"before": "#2a78d6", "after": "#eb6834", "after (2nd sweep)": "#eb6834"}; LS = {"before": "-", "after": "-", "after (2nd sweep)": ":"}; MK = {"before": "o", "after": "s", "after (2nd sweep)": "^"}


def draw(pieces, fname, title):
    fig, ax = plt.subplots(len(pieces), 4, figsize=(19, 3.9 * len(pieces)))
    for r, s in enumerate(pieces):
        S = SAMPLES[s]; aN, aZ, aB, aP = ax[r]
        for st in ("before", "after", "after (2nd sweep)"):
            t = sp[(sp["sample"] == s) & (sp.stage == st)].sort_values("f_Hz", ascending=False)
            if t.empty or (s, st) not in fits.index: continue
            f = fits.loc[(s, st)]; keep = (t.f_Hz >= f.f_min_Hz) & (t.f_Hz <= f.f_max_Hz); c = C[st]
            w = 2 * np.pi * np.logspace(np.log10(f.f_min_Hz), np.log10(f.f_max_Hz), 300); Zm = z_of(f, w)
            lab = f"{st}, {label_of(f)}"
            kw = dict(color=c, marker=MK[st], ms=3.5, mfc=c if st == "before" else "white", mec=c, ls="none", label=lab)
            for a in (aN, aZ): a.plot(t.Zre_ohm[keep], t.Zim_ohm[keep], **kw); a.plot(Zm.real, -Zm.imag, color=c, lw=1.3, ls=LS[st]); a.plot(t.Zre_ohm[~keep], t.Zim_ohm[~keep], "x", color=c, ms=3, alpha=0.4)
            aB.loglog(t.f_Hz[keep], t.Z_ohm[keep], **kw); aB.loglog(w / 2 / np.pi, np.abs(Zm), color=c, lw=1.3, ls=LS[st]); aB.loglog(t.f_Hz[~keep], t.Z_ohm[~keep], "x", color=c, ms=3, alpha=0.4)
            aP.semilogx(t.f_Hz[keep], t.negphase_deg[keep], **kw); aP.semilogx(w / 2 / np.pi, -np.degrees(np.angle(Zm)), color=c, lw=1.3, ls=LS[st]); aP.semilogx(t.f_Hz[~keep], t.negphase_deg[~keep], "x", color=c, ms=3, alpha=0.4)
        aN.set_title(f"{S['label']}: Nyquist (markers = data, lines = fit, x = dropped by the drift cutoff)", fontsize=8.5); aN.set_xlabel("Z' (ohm)"); aN.set_ylabel("-Z'' (ohm)"); aN.legend(fontsize=6, loc="upper left"); aN.axis("equal")
        x0 = sp[(sp["sample"] == s)].Zre_ohm.min(); span = 0.35 * (sp[(sp["sample"] == s)].Zre_ohm.max() - x0)
        aZ.set_xlim(x0 - 0.05 * span, x0 + span); aZ.set_ylim(-0.05 * span, 0.6 * span); aZ.set_title("high-frequency end (same data)", fontsize=8.5); aZ.set_xlabel("Z' (ohm)"); aZ.set_ylabel("-Z'' (ohm)")
        aB.set_title("Bode |Z|", fontsize=8.5); aB.set_xlabel("f (Hz)"); aB.set_ylabel("|Z| (ohm)")
        aP.set_title("Bode phase", fontsize=8.5); aP.set_xlabel("f (Hz)"); aP.set_ylabel("-phase (deg)")
    fig.suptitle(title, y=1.0); fig.tight_layout(h_pad=2.0); fig.savefig(OUT / fname, dpi=140); plt.close(fig); print("wrote", OUT / fname)


draw(ORDER, "eis_fits_overview_round1.png", "Fits on the measured spectra, round-1 pieces: one arc (R-Wo) before in blue, two arcs (HF+R-Wo) after in orange")
draw(ROUND2, "eis_fits_overview_round2.png", "Fits on the measured spectra, round-2 pieces: one arc (R-Wo) before in blue, two arcs (HF+R-Wo) after in orange, second after-sweep dotted")
draw(ORDER3, "eis_fits_overview_round3.png", "Fits on the measured spectra, 11.23-11.30 pieces: one arc (R-Wo) before in blue, two arcs (HF+R-Wo) after in orange, second after-sweep dotted")
