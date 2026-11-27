"""
Sketch of the transmission-line picture behind the EIS fit model (eis_fits.py, model R-Wo):
    Rs + [ CPE(Q, n) || ( Rct + Wo(R_W, tau_W) ) ]
Top:    the fitted circuit with the Wo element opened into the R-C ladder it stands for (a one-rail transmission line with a
        closed far end).  The ladder is not fitted section by section: its two totals R_W and C_W = tau_W / R_W are.
Bottom: the general two-rail transmission line for a porous / mixed-conducting electrode (ionic rail + electronic rail), for
        reference only.  It is NOT what is fitted; the fitted Wo is the special case where one rail has no resistance.
Schematic only, no data.  Output: results/eis/eis_transmission_line_sketch.png
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent)); from samples import RESULTS

INK, SUB, HL = "#1a1a19", "#555550", "#f3e9d6"
fig, (a, b) = plt.subplots(2, 1, figsize=(16, 11), gridspec_kw=dict(height_ratios=[1.15, 1]))
def wire(ax, pts, **kw): ax.plot(*zip(*pts), color=kw.pop("color", INK), lw=kw.pop("lw", 1.5), solid_capstyle="round", **kw)
def dot(ax, x, y): ax.plot(x, y, "o", color=INK, ms=4.5)
def res(ax, x0, x1, y, label="", sub="", color=INK):
    L = x1 - x0; xs = np.linspace(x0 + 0.18 * L, x1 - 0.18 * L, 13); ys = y + 0.15 * np.array([0, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, 0])
    wire(ax, [(x0, y), (xs[0], y)], color=color); ax.plot(xs, ys, color=color, lw=1.5); wire(ax, [(xs[-1], y), (x1, y)], color=color)
    ax.text((x0 + x1) / 2, y + 0.28, label, ha="center", va="bottom", fontsize=11, weight="bold", color=color); ax.text((x0 + x1) / 2, y - 0.28, sub, ha="center", va="top", fontsize=8.5, color=SUB)
def cap_v(ax, x, y0, y1, label="", sub="", cpe=False):
    ym = (y0 + y1) / 2; wire(ax, [(x, y0), (x, ym + 0.07)]); wire(ax, [(x, ym - 0.07), (x, y1)])
    for yy in (ym + 0.07, ym - 0.07):
        if cpe: ax.plot([x - 0.22, x, x + 0.22], [yy + 0.08, yy, yy + 0.08], color=INK, lw=2)
        else: ax.plot([x - 0.22, x + 0.22], [yy, yy], color=INK, lw=2.1)
    ax.text(x + 0.3, ym + 0.03, label, ha="left", va="bottom", fontsize=11, weight="bold"); ax.text(x + 0.3, ym - 0.03, sub, ha="left", va="top", fontsize=8.5, color=SUB)

# ------------------------------------------------------------------ top: fitted model, Wo opened up
a.axis("off"); a.set_xlim(-0.3, 16.3); a.set_ylim(-4.6, 2.9); a.set_aspect("equal")
yT, yB = 1.2, -1.4
a.text(-0.1, yT, "RE", fontsize=11, weight="bold", ha="right", va="center"); wire(a, [(0, yT), (0.3, yT)])
res(a, 0.3, 2.3, yT, "Rs", "electrolyte + contact\n+ PPy electronic path"); wire(a, [(2.3, yT), (3.0, yT)]); dot(a, 3.0, yT)
cap_v(a, 3.0, yT, yB, "CPE (Q, n)", "double layer of the\nrough PPy surface", cpe=True); dot(a, 3.0, yB)
wire(a, [(3.0, yT), (4.7, yT)]); res(a, 4.7, 6.5, yT, "Rct", "charge transfer")
# the Wo box
a.add_patch(plt.Rectangle((6.75, yB - 1.0), 8.65, yT - yB + 2.0, fc=HL, ec="#b9a36f", lw=1.2, ls="--", zorder=0))
a.text(10.9, yT + 0.78, "Wo: finite reflective Warburg = this R-C transmission line (fitted through its two totals, R_W and tau_W)", ha="center", va="center", fontsize=10, weight="bold", color="#6b5417")
xs = [6.5, 8.4, 10.3, 12.6, 14.5]
for k, (x0, x1) in enumerate(zip(xs[:-1], xs[1:])):
    if k == 2:
        a.text((x0 + x1) / 2, yT, ". . .", ha="center", va="center", fontsize=17); a.text((x0 + x1) / 2, yB, ". . .", ha="center", va="center", fontsize=17); continue
    res(a, x0, x1, yT, "r dx" if k == 0 else "", "ion resistance of one\nslice of film" if k == 0 else ""); dot(a, x1, yT); wire(a, [(x0, yB), (x1, yB)])
    cap_v(a, x1, yT, yB, "c dx" if k == 0 else "", "charge stored in\nthat slice" if k == 0 else ""); dot(a, x1, yB)
a.text(14.5, yT + 0.3, "closed end", ha="center", va="bottom", fontsize=9, color=SUB); a.text(14.5, yB - 0.25, "(mid-plane of the film:\nions cannot go further)", ha="center", va="top", fontsize=8.5, color=SUB)
wire(a, [(0.3, yB), (6.5, yB)]); wire(a, [(0, yB), (0.3, yB)]); a.text(-0.1, yB, "WE", fontsize=11, weight="bold", ha="right", va="center")
a.annotate("", xy=(14.3, yB - 1.35), xytext=(6.9, yB - 1.35), arrowprops=dict(arrowstyle="->", color=SUB, lw=1.2))
a.text(10.6, yB - 1.5, "depth into the PPy film, x = 0 (surface) to L (half thickness)", ha="center", va="top", fontsize=9, color=SUB)
a.text(0.2, -3.55, "totals:  R_W = r L   (all the slice resistances in series)      C_W = c L   (all the slice capacitances in parallel)      tau_W = R_W C_W = L^2 / D\n"
                   "impedance of the line:  Z_Wo = R_W coth( sqrt(j w tau_W) ) / sqrt(j w tau_W)      high frequency: 45 deg line      low frequency: R_W / 3 in series with C_W (vertical line)",
       ha="left", va="top", fontsize=9.5)
a.set_title("The model fitted to the impedance spectra,  Z = Rs + [ CPE || ( Rct + Wo ) ],  with the Wo element drawn as the transmission line it represents", fontsize=11.5, loc="left")

# ------------------------------------------------------------------ bottom: general two-rail line
b.axis("off"); b.set_xlim(-0.3, 16.3); b.set_ylim(-3.2, 2.6); b.set_aspect("equal")
yI, yE = 1.2, -1.4; CI, CE = "#2a78d6", "#eb6834"
b.text(1.2, yI, "electrolyte\nside", fontsize=9.5, ha="right", va="center", color=CI); b.text(1.2, yE, "current collector\n/ clip side", fontsize=9.5, ha="right", va="center", color=CE)
xs = [1.4, 3.6, 5.8, 8.0, 10.6, 12.8]
for k, (x0, x1) in enumerate(zip(xs[:-1], xs[1:])):
    if k == 3:
        b.text((x0 + x1) / 2, yI, ". . .", ha="center", va="center", fontsize=17); b.text((x0 + x1) / 2, yE, ". . .", ha="center", va="center", fontsize=17); continue
    res(b, x0, x1, yI, "r_ion dx" if k == 0 else "", "", color=CI); res(b, x0, x1, yE, "", "", color=CE); dot(b, x1, yI); dot(b, x1, yE)
    if k == 0: b.text((x0 + x1) / 2, yE - 0.28, "r_el dx", ha="center", va="top", fontsize=11, weight="bold", color=CE)
    cap_v(b, x1, yI, yE, "zeta" if k == 0 else "", "interface element of one slice:\ncapacitor, CPE, or Rct || C" if k == 0 else "")
b.text(7.2, 2.2, "ionic rail: ions moving through the electrolyte-filled pores of the PPy / tissue", ha="center", fontsize=9.5, color=CI)
b.text(7.2, -2.25, "electronic rail: electrons moving along the PPy itself", ha="center", fontsize=9.5, color=CE)
b.text(13.3, 0.0, "The fitted Wo is this ladder with\nr_el = 0 (PPy assumed a perfect\nelectronic conductor) and an ideal\ncapacitor in every slice.\n\nIf the PPy path is resistive, r_el\nhas to be kept, and part of what\nthe fit calls Rs is really r_el.", ha="left", va="center", fontsize=9.3, color=INK)
b.set_title("For reference, NOT what is fitted: the general two-rail transmission line of a porous, mixed-conducting electrode", fontsize=11.5, loc="left")
fig.tight_layout(); fig.savefig(RESULTS / "eis" / "eis_transmission_line_sketch.png", dpi=170); plt.close(fig)
print("wrote", RESULTS / "eis" / "eis_transmission_line_sketch.png")
