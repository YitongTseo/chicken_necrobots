"""Schematics of the two equivalent circuits used for the EIS fits (eis_fits.py, chosen per stage in eis_models.py):
   before the day, ONE ARC  (R-Wo):     Rs + [ CPE(Q, n) || ( Rct + Wo(R_W, tau_W) ) ]
   after the day,  TWO ARCS (HF+R-Wo):  Rs + [ R1 || CPE1 ] + [ CPE(Q, n) || ( Rct + Wo(R_W, tau_W) ) ]
plus a Nyquist sketch of what each element draws (computed from the models with illustrative values) and a note on what
each element is in the cell. Output: results/eis/eis_circuit.png (+ .pdf)."""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.path.insert(0, str(Path(__file__).resolve().parent)); from samples import RESULTS
from eis_models import z_rwo, z_hf_rwo
INK = "#1a1a19"; BLUE = "#2a78d6"; ORANGE = "#eb6834"
fig = plt.figure(figsize=(16, 13.2)); G = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.25, 0.95], hspace=0.28, wspace=0.12)


def circuit(ax, two_arc):
    ax.set_xlim(0, 14); ax.set_ylim(-0.2, 4.2); ax.axis("off")
    def wire(x0, y0, x1, y1): ax.plot([x0, x1], [y0, y1], color=INK, lw=1.6)
    def resistor(x, y, w=1.1, label="", above=True):
        ax.add_patch(Rectangle((x, y - 0.2), w, 0.4, fc="white", ec=INK, lw=1.6)); ax.text(x + w / 2, y + (0.4 if above else -0.42), label, ha="center", va="bottom" if above else "top", fontsize=10.5, color=INK)
    def cpe(x, y, label=""):
        for dx in (0, 0.2): ax.plot([x + dx, x + dx + 0.16, x + dx], [y + 0.4, y, y - 0.4], color=INK, lw=1.8)
        ax.text(x + 0.18, y + 0.55, label, ha="center", va="bottom", fontsize=10.5, color=INK)
    def warburg(x, y, w=1.3, label=""):
        ax.add_patch(Rectangle((x, y - 0.2), w, 0.4, fc="white", ec=INK, lw=1.6)); ax.text(x + w / 2, y, "Wo", ha="center", va="center", fontsize=10.5, color=INK); ax.text(x + w / 2, y - 0.42, label, ha="center", va="top", fontsize=9.5, color=INK)
    yM, yT, yB = 2.3, 3.0, 1.6
    ax.text(0.2, yM, "WE", fontsize=11, va="center", color=INK); wire(0.8, yM, 1.3, yM); resistor(1.3, yM, 1.0, "Rs"); x = 2.3
    if two_arc:                                                          # R1 || CPE1 block
        wire(x, yM, x + 0.5, yM); x += 0.5; wire(x, yB, x, yT); wire(x, yT, x + 0.6, yT); resistor(x + 0.6, yT, 1.0, "R1"); wire(x + 1.6, yT, x + 2.2, yT)
        wire(x, yB, x + 0.9, yB); cpe(x + 0.9, yB, ""); ax.text(x + 1.1, yB - 0.55, "CPE1 (Q1, n1)", ha="center", va="top", fontsize=10.5, color=INK); wire(x + 1.3, yB, x + 2.2, yB); wire(x + 2.2, yB, x + 2.2, yT); x += 2.2
        ax.add_patch(Rectangle((x - 2.45, yB - 1.05), 2.7, 2.6, fc="none", ec=ORANGE, lw=1.2, ls="--")); ax.text(x - 1.1, yB - 1.15, "contact / skin arc\n(1 to 70 kHz)", ha="center", va="top", fontsize=9, color=ORANGE)
    wire(x, yM, x + 0.9, yM); x += 0.9
    wire(x, yB, x, yT); wire(x, yT, x + 2.2, yT); cpe(x + 2.2, yT, "CPE (Q, n)"); wire(x + 2.6, yT, x + 5.6, yT)
    wire(x, yB, x + 0.7, yB); resistor(x + 0.7, yB, 1.1, "Rct", above=False); wire(x + 1.8, yB, x + 2.6, yB); warburg(x + 2.6, yB, 1.6, "R_W, tau_W"); wire(x + 4.2, yB, x + 5.6, yB)
    wire(x + 5.6, yB, x + 5.6, yT); ax.add_patch(Rectangle((x - 0.25, yB - 1.05), 6.1, 2.6, fc="none", ec=BLUE, lw=1.2, ls="--")); ax.text(x + 2.8, yB - 1.15, "film arc + diffusion tail\n(PPy redox and ion uptake)", ha="center", va="top", fontsize=9, color=BLUE)
    wire(x + 5.6, yM, x + 6.3, yM); ax.text(x + 6.4, yM, "CE / RE", fontsize=11, va="center", color=INK)
    if two_arc:
        ax.set_title("AFTER the day: TWO ARCS (HF+R-Wo)\nZ = Rs + R1 / (1 + R1 Q1 (jw)^n1) + 1 / [ Q (jw)^n + 1 / (Rct + Z_Wo) ]", fontsize=9.5, color=ORANGE, loc="left")
    else:
        ax.set_title("BEFORE the day: ONE ARC (R-Wo)\nZ = Rs + 1 / [ Q (jw)^n + 1 / (Rct + Z_Wo) ]\nZ_Wo = R_W coth(sqrt(jw tau_W)) / sqrt(jw tau_W),  tau_W = L^2 / D", fontsize=9.5, color=BLUE, loc="left")


def sketch(ax, two_arc):
    """Nyquist drawn from the model with illustrative values (n = 0.8 so the arcs are visible; the real fits have n ~ 0.5 and flatter arcs)."""
    f = np.logspace(np.log10(5e4), -2, 600); w = 2 * np.pi * f
    Rs, Rct, Q, n, RW, tau = 100, 250, 2e-4, 0.8, 250, 8.0
    Z = z_hf_rwo([Rs, 90, 3e-7, 0.9, Rct, Q, n, RW, tau], w)        # contact arc with f1 ~ 20 kHz, as in the after spectra if two_arc else z_rwo([Rs, Rct, Q, n, RW, tau], w)
    col = ORANGE if two_arc else BLUE
    ax.plot(Z.real, -Z.imag, color=col, lw=2); ax.set_aspect("equal"); ax.set_xlabel("Z' (ohm)"); ax.set_ylabel("-Z'' (ohm)"); ax.grid(alpha=0.3)
    for fi, lab, off in ((5e4, "50 kHz", (-34, -12)), (1e3, "1 kHz", (6, -11)), (10, "10 Hz", (4, -11)), (0.1, "0.1 Hz", (4, -11)), (0.01, "10 mHz", (-46, 2))):
        k = np.argmin(abs(f - fi)); ax.plot(Z.real[k], -Z.imag[k], "o", color=col, ms=4, mfc="white"); ax.annotate(lab, (Z.real[k], -Z.imag[k]), off, textcoords="offset points", fontsize=7.5, color="0.35")
    ax.annotate("Rs: where the curve would meet the axis\n" + ("at f -> infinity; the raw Z'(50 kHz) reading\nsits part-way through the contact arc" if two_arc else "(read raw as Z' at 50 kHz, no fit needed)"), (Rs, 0), (Rs - 60, -150), fontsize=8.5, arrowprops=dict(arrowstyle="->", color="0.3"), ha="left")
    x_arc = Rs + (90 if two_arc else 0)
    ax.annotate("film arc: Rct || CPE\nwidth ~ Rct, flattened by n < 1", (x_arc + Rct / 2, 0.42 * Rct), (x_arc + Rct / 2 - 30, 0.42 * Rct + 170), fontsize=8.5, arrowprops=dict(arrowstyle="->", color="0.3"), ha="center")
    ax.annotate("45 deg line: Warburg,\nions diffusing into the film", (x_arc + Rct + 0.35 * RW, 0.35 * RW + 20), (x_arc + Rct + 200, 60), fontsize=8.5, arrowprops=dict(arrowstyle="->", color="0.3"))
    ax.annotate("rise to vertical: ions reach the\nfar wall (finite film), pure storage,\n-Z'' = 1 / (2 pi f C)", (Z.real[-1] + 8, -Z.imag[-1] - 60), (Z.real[-1] + 60, -Z.imag[-1] - 10), fontsize=8.5, arrowprops=dict(arrowstyle="->", color="0.3"))
    if two_arc:
        ax.annotate("contact arc: R1 || CPE1\nwidth R1, top at f1 = 1 to 70 kHz\nso Rs + R1 is what compares\nwith the raw 50 kHz reading", (Rs + 45, 42), (15, 470), fontsize=8.5, arrowprops=dict(arrowstyle="->", color="0.3"), color=ORANGE)
    ax.set_xlim(0, 820); ax.set_ylim(-200, 640)
    ax.set_title(("two arcs: what the after spectra look like" if two_arc else "one arc: what the before spectra look like") + "  (illustrative values, n = 0.8 for visibility)", fontsize=9.5)


circuit(fig.add_subplot(G[0, 0]), False); circuit(fig.add_subplot(G[0, 1]), True)
sketch(fig.add_subplot(G[1, 0]), False); sketch(fig.add_subplot(G[1, 1]), True)
ax = fig.add_subplot(G[2, :]); ax.axis("off"); ax.set_xlim(0, 14); ax.set_ylim(0, 3)
box = dict(boxstyle="round,pad=0.4", fc="#f6f5f0", ec="#c3c2b7")
notes = [
 (0.15, "Rs  (ohm)\nseries resistance: electrolyte\nbetween RE and the piece\n+ clamp / wire contact\n+ the PPy's own electronic path.\nRead straight off the spectrum\nas Z' at 50 kHz, no fit needed.\nDoubles to triples over the day\nin every PPy piece."),
 (2.95, "R1 || CPE1   (after only)\nthe fast CONTACT / SKIN arc that\nappears after a day of cycling:\nR1 = 180 to 460 ohm at 1 to 70 kHz,\nC1 ~ 10 to 900 nF. A thin resistive\nlayer between wire and film bulk\n(reduced PPy skin, delaminated\ncontact, or the clamp interface).\nThe one-arc model cannot draw it."),
 (5.75, "CPE  (Q, n)\nconstant-phase element in place\nof a capacitor: charge storage of\na rough, porous PPy surface.\nn = 1 is an ideal capacitor; the\nfits sit near n = 0.5, the porous\ntransmission-line limit.\n(Free n < 0.5 only mimics the\nmissing contact arc.)"),
 (8.55, "Rct  (ohm)\ncharge-transfer resistance of\nthe PPy redox reaction at the\nfilm / electrolyte interface,\nin parallel with the CPE.\nRises 2 to 10x after the day:\nthe interface got slower, not\nonly more resistive."),
 (11.2, "Wo  (R_W, tau_W)\nfinite-length Warburg, reflective\nboundary: ions diffusing INTO the\nfilm and stopping at the far wall.\ntau_W = L^2 / D (1 to 150 s);\nD_app = (T/2)^2 / tau_W ~ 1e-7\nto 1e-9 cm2/s, the order of the\nmechanical slab fits (~20 s)."),
]
for x, txt in notes: ax.text(x, 2.95, txt, fontsize=8.4, va="top", ha="left", color=INK, bbox=box, linespacing=1.3)
ax.text(0.15, 0.08, "Which model where: one arc for every BEFORE spectrum, two arcs for every AFTER spectrum (eis_models.py; both fits for every spectrum are in results/eis/eis_fits.csv). Fitted on each spectrum's stationarity window by complex\nnon-linear least squares, 40 random starts. The three series contributions to Rs cannot be separated by EIS alone: only the electrolyte part is bounded (<= 49 ohm, the smallest Rs ever measured).", fontsize=8.3, color="#555", va="bottom")
fig.suptitle("Equivalent circuits for the EIS fits: one arc (Randles + finite reflective Warburg) before the actuation day, one extra contact arc after it", fontsize=12, y=0.995)
fig.savefig(RESULTS / "eis" / "eis_circuit.png", dpi=170, bbox_inches="tight"); fig.savefig(RESULTS / "eis" / "eis_circuit.pdf", bbox_inches="tight"); print("wrote", RESULTS / "eis" / "eis_circuit.png")
