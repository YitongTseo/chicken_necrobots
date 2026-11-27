"""Quick sketch of the one-arc EIS model (eis_fits.py "R-Wo"):  Rs + [ CPE || ( Rct + Wo ) ], with the Nyquist shape it produces
(drawn with the fitted values of one "before" spectrum).  Output: results/eis/eis_one_arc_model.png"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent)); from samples import SAMPLES, RESULTS
INK, SUB = "#1a1a19", "#555550"; SAMPLE = "along_3"
fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw=dict(width_ratios=[1.55, 1]))
def wire(pts): a.plot(*zip(*pts), color=INK, lw=1.6, solid_capstyle="round")
def res(x0, x1, y, label, sub):
    L = x1 - x0; xs = np.linspace(x0 + 0.18 * L, x1 - 0.18 * L, 13); ys = y + 0.16 * np.array([0, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, 0])
    wire([(x0, y), (xs[0], y)]); a.plot(xs, ys, color=INK, lw=1.6); wire([(xs[-1], y), (x1, y)])
    a.text((x0 + x1) / 2, y + 0.3, label, ha="center", va="bottom", fontsize=13, weight="bold"); a.text((x0 + x1) / 2, y - 0.3, sub, ha="center", va="top", fontsize=9, color=SUB)
a.axis("off"); a.set_xlim(-0.6, 11.2); a.set_ylim(-2.4, 2.6); a.set_aspect("equal")
yT, yB, yM = 1.1, -1.1, 0.0
a.text(-0.15, yM, "RE", fontsize=12, weight="bold", ha="right", va="center"); wire([(0, yM), (0.3, yM)])
res(0.3, 2.5, yM, "Rs", "electrolyte + contacts"); wire([(2.5, yM), (3.2, yM)]); wire([(3.2, yB), (3.2, yT)]); a.plot(3.2, yM, "o", color=INK, ms=5)
# top branch: CPE
wire([(3.2, yT), (5.9, yT)]); wire([(6.25, yT), (9.4, yT)])
for dx in (5.9, 6.25): a.plot([dx - 0.12, dx + 0.06, dx - 0.12], [yT + 0.34, yT, yT - 0.34], color=INK, lw=2.2)
a.text(6.08, yT + 0.5, "CPE", ha="center", va="bottom", fontsize=13, weight="bold"); a.text(6.08, yT - 0.48, "double layer (non-ideal capacitor)", ha="center", va="top", fontsize=9, color=SUB)
# bottom branch: Rct + Wo
wire([(3.2, yB), (3.7, yB)]); res(3.7, 5.9, yB, "Rct", "charge transfer"); wire([(5.9, yB), (6.4, yB)])
a.add_patch(plt.Rectangle((6.4, yB - 0.24), 2.2, 0.48, fc="#f3e9d6", ec=INK, lw=1.6)); a.text(7.5, yB, "Wo", ha="center", va="center", fontsize=13, weight="bold")
a.text(7.5, yB - 0.42, "ions filling the PPy\n(finite Warburg)", ha="center", va="top", fontsize=9, color=SUB); wire([(8.6, yB), (9.4, yB)])
wire([(9.4, yB), (9.4, yT)]); a.plot(9.4, yM, "o", color=INK, ms=5); wire([(9.4, yM), (10.2, yM)]); a.text(10.35, yM, "WE", fontsize=12, weight="bold", ha="left", va="center")
a.set_title("One-arc model:  Z = Rs + [ CPE || ( Rct + Wo ) ]", fontsize=12.5)

f = pd.read_csv(RESULTS / "eis" / "eis_fits.csv"); p = f[(f["sample"] == SAMPLE) & (f.stage == "before") & (f.model == "R-Wo")].iloc[0]
w = 2 * np.pi * np.logspace(np.log10(5e4), -2, 400); s = np.sqrt(1j * w * p.tau); Z = p.Rs + 1 / (p.Q * (1j * w) ** p.n + 1 / (p.Rct + p.R_W / np.tanh(s) / s))
d = pd.read_csv(RESULTS / "eis" / "eis_spectra.csv"); d = d[(d["sample"] == SAMPLE) & (d.stage == "before")]
b.plot(d.Zre_ohm, d.Zim_ohm, "o", color="#2a78d6", ms=3.5, mfc="white", label=f"measured ({SAMPLES[SAMPLE]['short']}, before)"); b.plot(Z.real, -Z.imag, color=INK, lw=1.6, label="one-arc model fit")
b.annotate("Rs", (p.Rs, 0), xytext=(p.Rs, -14), ha="center", fontsize=10, arrowprops=dict(arrowstyle="->", color=SUB)); b.annotate("one arc:\nRct with the CPE", (p.Rs + p.Rct * 0.45, 42), xytext=(60, 72), fontsize=9.5, arrowprops=dict(arrowstyle="->", color=SUB))
b.annotate("Wo: 45 deg stretch, then\nturning up as the film fills", (Z.real[-25], -Z.imag[-25]), xytext=(215, 2), fontsize=9.5, arrowprops=dict(arrowstyle="->", color=SUB))
b.set_xlim(0, None); b.set_ylim(-22, None); b.set_xlabel("Z' (ohm)"); b.set_ylabel("-Z'' (ohm)"); b.grid(color="#e1e0d9"); b.spines[["top", "right"]].set_visible(False); b.legend(fontsize=8.5, loc="upper left")
b.set_title("What it looks like on a Nyquist plot", fontsize=11)
fig.tight_layout(); fig.savefig(RESULTS / "eis" / "eis_one_arc_model.png", dpi=180); plt.close(fig); print("wrote eis_one_arc_model.png")
