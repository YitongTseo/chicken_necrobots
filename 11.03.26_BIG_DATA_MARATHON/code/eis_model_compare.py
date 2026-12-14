"""Single-arc (R-Wo) vs two-arc (HF+R-Wo: an extra R1 || CPE1 in series) fits on the Bode phase and the high-frequency Nyquist end,
every piece, before and after. Both fits come from results/eis/eis_fits.csv. Output results/eis/eis_model_compare.png"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, ORDER, ORDER2, RESULTS
OUT = RESULTS / "eis"
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.color": "#e1e0d9", "axes.spines.top": False, "axes.spines.right": False})
sp = pd.read_csv(OUT / "eis_spectra.csv"); sp = sp[~sp.stage.str.contains("clamp")]
F = pd.read_csv(OUT / "eis_fits.csv").set_index(["sample", "stage", "model"])
def z_rwo(p, w):
    Rs, Rct, Q, n, RW, tau = p; s = np.sqrt(1j * w * tau); return Rs + 1 / (Q * (1j * w) ** n + 1 / (Rct + RW / np.tanh(s) / s))
def z_hf(p, w):
    Rs, R1, Q1, n1, Rct, Q, n, RW, tau = p; s = np.sqrt(1j * w * tau); return Rs + 1 / (Q1 * (1j * w) ** n1 + 1 / R1) + 1 / (Q * (1j * w) ** n + 1 / (Rct + RW / np.tanh(s) / s))
pieces = [s for s in ORDER + ORDER2 if SAMPLES[s]["base"] != "decell"]
fig, ax = plt.subplots(len(pieces), 4, figsize=(19, 3.4 * len(pieces)))
for r, s in enumerate(pieces):
    for ci, st in enumerate(("before", "after")):
        t = sp[(sp["sample"] == s) & (sp.stage == st)].sort_values("f_Hz", ascending=False)
        aP, aN = ax[r, 2 * ci], ax[r, 2 * ci + 1]
        if t.empty or (s, st, "R-Wo") not in F.index: aP.set_visible(False); aN.set_visible(False); continue
        f1, f2 = F.loc[(s, st, "R-Wo")], F.loc[(s, st, "HF+R-Wo")]
        keep = (t.f_Hz >= f1.f_min_Hz) & (t.f_Hz <= f1.f_max_Hz); w = 2 * np.pi * np.logspace(np.log10(f1.f_min_Hz), np.log10(f1.f_max_Hz), 400)
        Z1 = z_rwo([f1.Rs, f1.Rct, f1.Q, f1.n, f1.R_W, f1.tau], w); Z2 = z_hf([f2.Rs, f2.R1, f2.Q1, f2.n1, f2.Rct, f2.Q, f2.n, f2.R_W, f2.tau], w)
        col = "#2a78d6" if st == "before" else "#eb6834"
        aP.semilogx(t.f_Hz[keep], t.negphase_deg[keep], "o", color=col, ms=3.5, mfc="white", label="data")
        aP.semilogx(w / 2 / np.pi, -np.degrees(np.angle(Z1)), "-", color="0.35", lw=1.3, label=f"R-Wo (one arc), n {f1.n:.2f}")
        aP.semilogx(w / 2 / np.pi, -np.degrees(np.angle(Z2)), "--", color=col, lw=1.5, label=f"HF+R-Wo (two arcs): R1 {f2.R1:.0f} ohm at {f2.f1_Hz:.3g} Hz")
        aP.set_title(f"{SAMPLES[s]['short']} {st}: Bode phase", fontsize=9); aP.set_xlabel("f (Hz)"); aP.set_ylabel("-phase (deg)"); aP.legend(fontsize=6.5)
        aN.plot(t.Zre_ohm[keep], t.Zim_ohm[keep], "o", color=col, ms=3.5, mfc="white"); aN.plot(Z1.real, -Z1.imag, "-", color="0.35", lw=1.3); aN.plot(Z2.real, -Z2.imag, "--", color=col, lw=1.5)
        x0 = t.Zre_ohm.min(); span = 0.3 * (t.Zre_ohm.max() - x0); aN.set_xlim(x0 - 0.05 * span, x0 + span); aN.set_ylim(-0.05 * span, 0.6 * span)
        aN.set_title(f"{SAMPLES[s]['short']} {st}: high-frequency Nyquist end", fontsize=9); aN.set_xlabel("Z' (ohm)"); aN.set_ylabel("-Z'' (ohm)")
fig.suptitle("One arc (R-Wo, grey solid) vs two arcs (HF+R-Wo, coloured dashed) on the phase and the high-frequency end; the after spectra need the second arc", y=1.0)
fig.tight_layout(h_pad=1.8); fig.savefig(OUT / "eis_model_compare.png", dpi=130); plt.close(fig); print("wrote", OUT / "eis_model_compare.png")
