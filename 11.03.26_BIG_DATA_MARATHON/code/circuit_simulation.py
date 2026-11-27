"""
The equivalent circuit of a piece, drawn, and its CV simulated in the time domain.

Circuit = the model already fitted to the impedance spectra in eis_fits.py ("R-Wo"): series resistance Rs, then a double-layer
capacitance Cdl in parallel with [charge-transfer resistance Rct + finite (reflective) Warburg element Wo].  The Warburg element
is the slow filling of the PPy: electrically it is a resistive path (total R_W) with the storage capacitance (total C_W = tau / R_W)
spread along it, closed at the far end.  For the simulation it is cut into N_SEG identical R-C sections (a transmission line).
The CPE of the fit is replaced by its effective ideal capacitance Cdl (a CPE has no simple time-domain form; it only matters
above ~100 Hz, far faster than any CV here).

Simulation: the measured protocol, a +-1 V triangle at each scan rate, applied to the circuit; backward-Euler integration of the
(linear) node equations; third cycle kept.  Current = (V - V_node) / Rs.  No parameter is fitted to the CVs: every value comes
from the EIS fit of the same piece, once from its "before" spectrum and once from its "after" spectrum, and the result is
compared with the measured CVs (which were recorded between those two spectra).
Outputs: results/ecsa/circuit_simulation.png, circuit_simulation.csv
"""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS

OUT = RESULTS / "ecsa"; SAMPLE = "along_3"; N_SEG = 60
RATES = [2.5, 5, 10, 20, 50, 100, 200]; SHOW = [2.5, 20, 200]
C_BEF, C_AFT, C_MEAS = "#2a78d6", "#eb6834", "#1a1a19"
plt.rcParams.update({"figure.dpi": 130, "font.size": 9.5, "axes.grid": True, "grid.color": "#e1e0d9", "axes.spines.top": False, "axes.spines.right": False})
S = SAMPLES[SAMPLE]
fits = pd.read_csv(RESULTS / "eis" / "eis_fits.csv"); fits = fits[(fits["sample"] == SAMPLE) & (fits.model == "R-Wo")]
par = {st: fits[fits.stage == st].iloc[0] for st in ("before", "after")}


def simulate(p, rate_mV_s, n_cyc=3, n_step=6000, n_seg=None):
    """CV of Rs - [Cdl || (Rct + N-section R-C line)] for a +1 -> -1 -> +1 V triangle; returns E, i (uA) of the last cycle.
    p: anything with Rs, Rct, R_W (ohm), C_W_mF, Cdl_eff_uF."""
    n_seg = n_seg or N_SEG
    Rs, Rct, RW, CW, Cdl = p["Rs"], p["Rct"], p["R_W"], p["C_W_mF"] * 1e-3, max(p["Cdl_eff_uF"] * 1e-6, 1e-7)
    r, c = RW / n_seg, CW / n_seg; n = n_seg + 1                       # node 0 = after Rs; nodes 1..N = the line
    G = np.zeros((n, n)); Cm = np.diag(np.r_[Cdl, np.full(n_seg, c)]); b = np.zeros(n)
    def link(i, j, R): G[i, i] -= 1 / R; G[j, j] -= 1 / R; G[i, j] += 1 / R; G[j, i] += 1 / R
    link(0, 1, Rct + r / 2)
    for k in range(1, n_seg): link(k, k + 1, r)
    G[0, 0] -= 1 / Rs; b[0] = 1 / Rs
    T = 4.0 / (rate_mV_s / 1000); dt = T / n_step; t = np.arange(n_cyc * n_step + 1) * dt
    ph = (t / T) % 1.0; V = np.where(ph < 0.5, 1 - 4 * ph, -3 + 4 * ph)
    A = np.linalg.inv(Cm / dt - G); x = np.zeros(n); x[:] = 0.0; i = np.zeros(len(t))
    for k in range(1, len(t)):
        x = A @ (Cm @ x / dt + b * V[k]); i[k] = (V[k] - x[0]) / Rs
    sl = slice((n_cyc - 1) * n_step, n_cyc * n_step + 1)
    return V[sl], i[sl] * 1e6


def gap_capacitance(E, i, rate):
    EG = np.linspace(-0.95, 0.95, 381); j = int(np.argmin(E))
    ic = np.interp(EG, E[:j + 1][::-1], i[:j + 1][::-1]); ia = np.interp(EG, E[j:], i[j:])
    return ((ia - ic) / 2).mean() / rate            # uA / (mV/s) = mF


def main():
    sim = {st: {rt: simulate(par[st], rt) for rt in RATES} for st in par}
    meas = {}
    for mode in ("FORCE", "LENGTH"):
        r = pickle.load(open(RESULTS / SAMPLE / f"{mode}_res.pkl", "rb")); cv = r["cv"]; cv = cv[~cv.label.str.contains("cond") & cv.half_width_uA_mean.notna()]
        last = cv.groupby("rate_mV_s", sort=True).tail(1)
        meas[mode] = {float(x.rate_mV_s): (r["cv_curves"][int(x.block)], x.half_width_uA_mean / x.rate_mV_s) for _, x in last.iterrows()}
    rows = [dict(rate_mV_s=rt, **{f"C_sim_{st}_EIS_mF": gap_capacitance(*sim[st][rt], rt) for st in sim}, **{f"C_measured_{m}_mF": meas[m][rt][1] for m in meas if rt in meas[m]}) for rt in RATES]
    tab = pd.DataFrame(rows); tab.to_csv(OUT / "circuit_simulation.csv", index=False); pd.set_option("display.width", 200); print(tab.round(2).to_string(index=False))


    # ---------------------------------------------------------------- drawing helpers (plain matplotlib)
    def wire(a, pts, **kw): a.plot(*zip(*pts), color="0.1", lw=1.4, solid_capstyle="round", **kw)
    def resistor(a, x0, x1, y, label, sub=""):
        L = x1 - x0; xs = np.linspace(x0 + 0.2 * L, x1 - 0.2 * L, 13); ys = y + 0.16 * np.array([0, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, 0])
        wire(a, [(x0, y), (xs[0], y)]); a.plot(xs, ys, color="0.1", lw=1.4); wire(a, [(xs[-1], y), (x1, y)])
        a.text((x0 + x1) / 2, y + 0.3, label, ha="center", va="bottom", fontsize=10.5, weight="bold"); a.text((x0 + x1) / 2, y - 0.3, sub, ha="center", va="top", fontsize=8, color="0.3")
    def capacitor_v(a, x, y0, y1, label, sub="", side=1):
        ym = (y0 + y1) / 2; wire(a, [(x, y0), (x, ym - 0.07)]); wire(a, [(x, ym + 0.07), (x, y1)])
        for yy in (ym - 0.07, ym + 0.07): a.plot([x - 0.22, x + 0.22], [yy, yy], color="0.1", lw=2.2)
        a.text(x + side * 0.32, ym + 0.02, label, ha="left" if side > 0 else "right", va="bottom", fontsize=10.5, weight="bold"); a.text(x + side * 0.32, ym - 0.04, sub, ha="left" if side > 0 else "right", va="top", fontsize=8, color="0.3")
    def warburg(a, x0, x1, y, label, sub=""):
        wire(a, [(x0, y), (x0 + 0.25, y)]); wire(a, [(x1 - 0.25, y), (x1, y)])
        a.add_patch(plt.Rectangle((x0 + 0.25, y - 0.2), x1 - x0 - 0.5, 0.4, fc="#f3e9d6", ec="0.1", lw=1.4)); a.text((x0 + x1) / 2, y, "W", ha="center", va="center", fontsize=11, weight="bold")
        a.text((x0 + x1) / 2, y + 0.3, label, ha="center", va="bottom", fontsize=10.5, weight="bold"); a.text((x0 + x1) / 2, y - 0.3, sub, ha="center", va="top", fontsize=8, color="0.3")


    fig = plt.figure(figsize=(19, 11.5)); gs = fig.add_gridspec(2, 6, height_ratios=[0.85, 1])
    pb = par["before"]
    # ---- circuit
    a = fig.add_subplot(gs[0, :3]); a.axis("off"); a.set_xlim(-0.6, 9.4); a.set_ylim(-2.7, 2.2); a.set_aspect("equal")
    a.add_patch(plt.Circle((0, 0), 0.38, fc="white", ec="0.1", lw=1.4)); a.text(0, 0, "V(t)", ha="center", va="center", fontsize=9)
    a.text(0, -0.62, "potentiostat:\n+-1 V triangle", ha="center", va="top", fontsize=8, color="0.3")
    wire(a, [(0, 0.38), (0, 1.2), (0.8, 1.2)]); resistor(a, 0.8, 2.8, 1.2, "Rs", f"electrolyte, contacts, tissue\n{pb.Rs:.0f} ohm")
    wire(a, [(2.8, 1.2), (3.6, 1.2)]); a.plot(3.6, 1.2, "o", color="0.1", ms=5)
    capacitor_v(a, 3.6, 1.2, -1.2, "Cdl", f"double layer at the\nPPy surface, {pb.Cdl_eff_uF:.0f} uF", side=-1)
    wire(a, [(3.6, 1.2), (4.3, 1.2)]); resistor(a, 4.3, 6.1, 1.2, "Rct", f"charge transfer\n{pb.Rct:.0f} ohm")
    warburg(a, 6.1, 8.3, 1.2, "Wo", f"ions filling the PPy\nR_W {pb.R_W:.0f} ohm, C_W {pb.C_W_mF:.0f} mF")
    wire(a, [(8.3, 1.2), (8.8, 1.2), (8.8, -1.2), (0, -1.2), (0, -0.38)]); a.plot(3.6, -1.2, "o", color="0.1", ms=5)
    a.text(0.75, 1.5, "RE", fontsize=9, weight="bold", color="#8a5a00", ha="center"); a.plot(0.75, 1.2, "v", color="#8a5a00", ms=6)
    a.text(8.8, 1.5, "WE", fontsize=9, weight="bold", color="#8a5a00", ha="center"); a.plot(8.8, 1.2, "v", color="#8a5a00", ms=6)
    a.text(4.4, -1.95, "RE = reference electrode, WE = working electrode (the piece). V(t) is the voltage the potentiostat holds between RE and WE.\n"
                       "The counter electrode is NOT in this loop: it only supplies the current, and its own voltage drop is outside V(t) (3-electrode cell).", ha="center", va="top", fontsize=8, color="0.25")
    a.set_title(f"Equivalent circuit (the model fitted to the impedance spectra), values for {S['short']} before actuation", fontsize=10.5)
    # ---- the Warburg element opened up
    a = fig.add_subplot(gs[0, 3:]); a.axis("off"); a.set_xlim(-0.4, 9.6); a.set_ylim(-2.2, 2.2); a.set_aspect("equal")
    xs = [0.2, 2.0, 3.8, 6.4, 8.2]
    for k, (x0, x1) in enumerate(zip(xs[:-1], xs[1:])):
        if k == 2: a.text((x0 + x1) / 2, 0.9, ". . .", ha="center", va="center", fontsize=16); a.text((x0 + x1) / 2, -0.9, ". . .", ha="center", va="center", fontsize=16); continue
        resistor(a, x0, x1, 0.9, "", "R_W / N" if k == 0 else ""); capacitor_v(a, x1, 0.9, -0.9, "", "C_W / N" if k == 0 else ""); a.plot(x1, 0.9, "o", color="0.1", ms=4)
        wire(a, [(x0, -0.9), (x1, -0.9)])
    a.text(0.2, 1.25, "from Rct", fontsize=8, color="0.3", ha="left"); a.text(8.2, 1.25, "closed end\n(back of the film)", fontsize=8, color="0.3", ha="center")
    a.text(4.6, -1.5, f"For the simulation Wo is cut into N = {N_SEG} identical sections: charge reaches the first capacitors quickly\nand the deep ones only through all the resistance in front of them. That is why fast scans see little capacitance.", ha="center", va="top", fontsize=8.8)
    a.set_title("What Wo is: resistance and storage capacitance spread along the depth of the PPy", fontsize=10.5)
    # ---- simulated vs measured CVs
    for n, rt in enumerate(SHOW):
        a = fig.add_subplot(gs[1, n])
        for m, ls in (("FORCE", "-"), ("LENGTH", "--")):
            if rt in meas[m]: c = meas[m][rt][0]; a.plot(c["E"], c["i"] / 1e3, ls, color=C_MEAS, lw=1.2, label=f"measured, {m} run")
        for st, col in (("before", C_BEF), ("after", C_AFT)):
            E, i = sim[st][rt]; a.plot(E, i / 1e3, color=col, lw=1.6, label=f"simulated, {st}-actuation EIS values")
        a.axhline(0, color="0.6", lw=0.6); a.set_xlim(-1.05, 1.05); a.set_xlabel("potential (V)"); a.set_ylabel("current (mA)"); a.set_title(f"CV at {rt:g} mV/s", fontsize=10.5)
        if n == 0: a.legend(fontsize=7.5, loc="upper left")
    a = fig.add_subplot(gs[1, 3:])
    for m, mk in (("FORCE", "o"), ("LENGTH", "s")):
        a.loglog([rt for rt in RATES if rt in meas[m]], [meas[m][rt][1] for rt in RATES if rt in meas[m]], mk + "-", color=C_MEAS, ms=5, lw=1.2, mfc=C_MEAS if m == "FORCE" else "white", label=f"measured, {m} run")
    for st, col in (("before", C_BEF), ("after", C_AFT)):
        a.loglog(RATES, tab[f"C_sim_{st}_EIS_mF"], "D-", color=col, ms=5, lw=1.6, label=f"simulated, {st}-actuation EIS values (C_W {par[st].C_W_mF:.0f} mF)")
    a.set_xticks(RATES); a.set_xticklabels([f"{x:g}" for x in RATES]); a.minorticks_off(); a.set_xlabel("scan rate (mV/s)"); a.set_ylabel("apparent capacitance = half gap / scan rate (mF)")
    a.set_title("Capacitance vs scan rate: circuit against measurement", fontsize=10.5); a.legend(fontsize=8, loc="lower left")
    fig.suptitle(f"Equivalent circuit of {S['label']} and its simulated CVs. Nothing is fitted to the CVs: every component value comes from the impedance fit of the same piece", y=0.995, fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.965)); fig.savefig(OUT / "circuit_simulation.png", dpi=180); plt.close(fig)
    print("wrote", OUT / "circuit_simulation.png")


if __name__ == "__main__":
    main()
