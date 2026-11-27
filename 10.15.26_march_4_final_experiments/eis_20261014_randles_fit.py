"""
10.14.26 along-decell + PPy sample 1 - EIS (PalmSens4), THIRD_STEP.

Three spectra, 50 kHz -> 10 mHz, 67 freqs:
  * chopped_EIS                                  - 14:11, UNUSABLE (Idc ~2.8 mA flowing the
                                                   whole sweep, phase jumps sign) - plotted
                                                   faintly for the record only, never fitted
  * actually_sane_EIS_gold_clamp_touching        - 16:16, gold clamp touching the electrolyte
  * EIS_without_the_clip                         - 16:51, clip out of the electrolyte

Fits (complex non-linear least squares, modulus-weighted):
  1. Randles, ideal:  Rs + [ Cdl || (Rct + W) ]          (W = semi-infinite Warburg, sigma)
  2. Randles, CPE:    Rs + [ Q,n || (Rct + W) ]          (Cdl -> constant-phase element)
     n is bounded to 0.5-1: left free it runs to n ~ 0.1-0.3 (no-clip: Rs -> 0, n = 0.12),
     i.e. the "CPE" turns into a second resistor and Rs/Rct lose their meaning.
Quality is checked with a linear Kramers-Kronig test (Schoenleber 2014: M fixed-tau RC
elements fitted linearly, residuals should sit within ~1 %).

Clip model ("next step"): if the clamp is just a second electrode in PARALLEL with the
sample, Z_touch = Z_sample || Z_clip, so the clip's own impedance can be recovered
without any circuit model as Z_clip = 1 / (1/Z_touch - 1/Z_noclip). This assumes the
sample itself did not change between 16:16 and 16:51 (it was disturbed in between, and
the high-frequency intercepts differ, so treat it as a first look).

Geometry (exposed region, given 2026-10-15): L 4.0 x W 3.2 x T 0.1960 mm.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

FILES = {
    "clip touching": ("10.14.26-along-decell-ppy-1-THIRD_STEP-actually_sane_EIS_gold_clamp_touching_palmsense4.csv", "#c05621"),
    "no clip":       ("10.14.26-along-decell-ppy-1-THIRD_STEP-EIS_without_the_clip.csv", "#2b6cb0"),
}
CHOPPED = "10.14.26-along-decell-ppy-1-THIRD_STEP-chopped_EIS.csv"
L, W, T = 0.40, 0.32, 0.0196                          # cm
AREA = 2 * L * W + 2 * L * T                          # both faces + long edges, cm^2


def load(path):
    d = pd.read_csv(path, encoding="utf-16", skiprows=5).iloc[:, :6]
    d.columns = ["f", "neg_phase", "idc_uA", "Zmag", "Zre", "Zim_neg"]
    d = d.apply(pd.to_numeric, errors="coerce").dropna()
    return d.sort_values("f", ascending=False).reset_index(drop=True)


def z_randles(p, w, cpe):
    if cpe:
        rs, rct, sig, q, n = p
        zc = 1.0 / (q * (1j * w) ** n)
    else:
        rs, rct, sig, c = p
        zc = 1.0 / (1j * w * c)
    zw = sig * (1 - 1j) / np.sqrt(w)
    zf = rct + zw
    return rs + zc * zf / (zc + zf)


def fit(d, cpe):
    w = 2 * np.pi * d["f"].values
    z = d["Zre"].values - 1j * d["Zim_neg"].values
    p0 = ([d["Zre"].iloc[0] * 0.9, d["Zre"].iloc[-1] - d["Zre"].iloc[0], 50.0, 1e-4, 0.7]
          if cpe else
          [d["Zre"].iloc[0] * 0.9, d["Zre"].iloc[-1] - d["Zre"].iloc[0], 50.0, 1e-4])
    lo = [0, 0, 0, 1e-12, 0.5] if cpe else [0, 0, 0, 1e-12]
    hi = [1e4, 1e5, 1e5, 10, 1.0] if cpe else [1e4, 1e5, 1e5, 10]

    def res(lp):
        p = np.array(lp)
        p[3] = 10 ** lp[3]                 # fit the capacitance in log space
        zm = z_randles(p, w, cpe)
        r = (zm - z) / np.abs(z)
        return np.concatenate([r.real, r.imag])

    lp0 = list(p0); lp0[3] = np.log10(p0[3])
    llo = list(lo); llo[3] = -12
    lhi = list(hi); lhi[3] = 1
    sol = least_squares(res, lp0, bounds=(llo, lhi), max_nfev=20000)
    p = np.array(sol.x); p[3] = 10 ** sol.x[3]
    # parameter standard errors from the Jacobian
    dof = max(2 * len(w) - len(p), 1)
    s2 = (sol.fun ** 2).sum() / dof
    try:
        cov = np.linalg.inv(sol.jac.T @ sol.jac) * s2
        se = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        se = np.full(len(p), np.nan)
    se = se.copy(); se[3] = p[3] * np.log(10) * se[3]
    rms = np.sqrt(np.mean(sol.fun ** 2)) * 100
    return p, se, rms, z_randles(p, w, cpe)


def lin_kk(d, m=None):
    """Linear Kramers-Kronig residuals (%, real and imag) - Schoenleber et al. 2014."""
    f = d["f"].values; w = 2 * np.pi * f
    z = d["Zre"].values - 1j * d["Zim_neg"].values
    m = m or int(len(f) * 0.6)
    tau = np.logspace(np.log10(1 / w.max()), np.log10(1 / w.min()), m)
    A = np.column_stack([np.ones_like(w)] + [1 / (1 + 1j * w * t) for t in tau]
                        + [1j * w])                      # R0, RC_k, series L
    Ab = np.vstack([A.real / np.abs(z)[:, None], A.imag / np.abs(z)[:, None]])
    b = np.concatenate([z.real / np.abs(z), z.imag / np.abs(z)])
    x, *_ = np.linalg.lstsq(Ab, b, rcond=None)
    zk = A @ x
    return (zk.real - z.real) / np.abs(z) * 100, (zk.imag - z.imag) / np.abs(z) * 100


plt.rcParams.update({"figure.dpi": 130, "font.size": 10})
fig, axs = plt.subplots(2, 3, figsize=(18, 10.5))
ax_ny, ax_mag, ax_ph = axs[0]
ax_kk, ax_clipny, ax_clipbode = axs[1]
rows, data = [], {}

ch = load(CHOPPED)
ax_ny.plot(ch["Zre"], ch["Zim_neg"], "x", color="0.75", ms=4, label="chopped (unusable)")
ax_mag.loglog(ch["f"], ch["Zmag"], "x", color="0.75", ms=4)
ax_ph.semilogx(ch["f"], ch["neg_phase"], "x", color="0.75", ms=4)

for name, (path, col) in FILES.items():
    d = load(path); data[name] = d
    f = d["f"].values
    ax_ny.plot(d["Zre"], d["Zim_neg"], "o", color=col, ms=4, mfc="none", label=f"{name} (data)")
    ax_mag.loglog(f, d["Zmag"], "o", color=col, ms=4, mfc="none")
    ax_ph.semilogx(f, d["neg_phase"], "o", color=col, ms=4, mfc="none", label=name)
    for cpe, ls in [(False, ":"), (True, "-")]:
        p, se, rms, zf = fit(d, cpe)
        tag = "Randles-CPE" if cpe else "Randles (ideal C)"
        ax_ny.plot(zf.real, -zf.imag, ls, color=col, lw=1.6, label=f"{name}: {tag}, {rms:.1f} % rms")
        ax_mag.loglog(f, np.abs(zf), ls, color=col, lw=1.4)
        ax_ph.semilogx(f, -np.angle(zf, deg=True), ls, color=col, lw=1.4)
        row = dict(spectrum=name, model=tag, Rs_ohm=p[0], Rs_se=se[0], Rct_ohm=p[1],
                   Rct_se=se[1], sigma_ohm_s_half=p[2], sigma_se=se[2], rms_pct=rms)
        if cpe:
            row.update(Q_F_s_n1=p[3], Q_se=se[3], n=p[4], n_se=se[4],
                       # Brug effective capacitance for a CPE in parallel with Rs/Rct
                       C_eff_F=(p[3] * (1 / p[0] + 1 / p[1]) ** (p[4] - 1)) ** (1 / p[4]))
        else:
            row.update(Cdl_F=p[3], Cdl_se=se[3])
        rows.append(row)
    kr, ki = lin_kk(d)
    ax_kk.semilogx(f, kr, "-", color=col, lw=1.2, label=f"{name} real")
    ax_kk.semilogx(f, ki, "--", color=col, lw=1.2, label=f"{name} imag")
    rows[-1]["linKK_max_resid_pct"] = max(np.abs(kr).max(), np.abs(ki).max())
    rows[-2]["linKK_max_resid_pct"] = rows[-1]["linKK_max_resid_pct"]
    print(f"{name}: Idc drifted {d['idc_uA'].iloc[0]:.2f} -> {d['idc_uA'].iloc[-1]:.2f} uA during the sweep;"
          f" lin-KK max residual {rows[-1]['linKK_max_resid_pct']:.2f} %")

# --- model-free clip impedance: Z_clip = 1/(1/Z_touch - 1/Z_noclip) -------------------
a, b = data["clip touching"], data["no clip"]
assert np.allclose(a["f"].values, b["f"].values, rtol=1e-3)
za = a["Zre"].values - 1j * a["Zim_neg"].values
zb = b["Zre"].values - 1j * b["Zim_neg"].values
zclip = 1 / (1 / za - 1 / zb)
f = a["f"].values
ax_clipny.plot(zclip.real, -zclip.imag, "s-", color="#b7791f", ms=3.5, lw=0.8)
# the derived arc is a clean single semicircle -> Rs + (R || CPE). Below ~0.05 Hz the
# subtraction of two near-equal admittances plus the Idc drift turns to noise, so fit above.
fm = f >= 0.05
wq = 2 * np.pi * f[fm]

def z_rq(p, w):
    return p[0] + p[1] / (1 + p[1] * p[2] * (1j * w) ** p[3])

def res_rq(lp):
    p = [lp[0], lp[1], 10 ** lp[2], lp[3]]
    r = (z_rq(p, wq) - zclip[fm]) / np.abs(zclip[fm])
    return np.concatenate([r.real, r.imag])

sq = least_squares(res_rq, [700, 3500, -5, 0.8], bounds=([0, 0, -12, 0.3], [1e4, 1e5, 1, 1]))
pq = [sq.x[0], sq.x[1], 10 ** sq.x[2], sq.x[3]]
c_eff = (pq[2] * pq[1] ** (1 - pq[3])) ** (1 / pq[3])       # Hsu-Mansfeld for an RQ arc
f_apex = 1 / (2 * np.pi * pq[1] * c_eff)
zq = z_rq(pq, 2 * np.pi * f)
ax_clipny.plot(zq[fm].real, -zq[fm].imag, "-", color="k", lw=1.2,
               label=f"Rs {pq[0]:.0f} + (R {pq[1]:.0f} ohm || CPE n={pq[3]:.2f}),"
                     f" C_eff {c_eff*1e6:.2f} uF, apex {f_apex:.0f} Hz")
ax_clipny.legend(fontsize=7.5, loc="lower left")
print(f"clip-path RQ fit (f >= 0.05 Hz): Rs {pq[0]:.0f} ohm, R {pq[1]:.0f} ohm, Q {pq[2]:.3e},"
      f" n {pq[3]:.3f}, C_eff {c_eff*1e6:.3f} uF, apex {f_apex:.1f} Hz,"
      f" rms {np.sqrt(np.mean(sq.fun**2))*100:.1f} %")
ax_clipny.set(xlabel="Z' (ohm)", ylabel="-Z'' (ohm)",
              title="derived clip-path impedance  Z_clip = 1/(1/Z_touch - 1/Z_noclip)")
ax_clipbode.loglog(f, np.abs(zclip), "s-", color="#b7791f", ms=3.5, lw=0.8, label="|Z_clip|")
ax_clipbode.loglog(f, np.abs(zb), "o-", color="#2b6cb0", ms=3, lw=0.6, label="|Z| sample alone (no clip)")
ax_clipbode.loglog(f, np.abs(za), "o-", color="#c05621", ms=3, lw=0.6, label="|Z| clip touching")
axp = ax_clipbode.twinx()
axp.semilogx(f, -np.angle(zclip, deg=True), "--", color="#b7791f", lw=1, label="clip phase")
axp.set_ylabel("-phase of Z_clip (deg)", color="#b7791f")
ax_clipbode.set(xlabel="frequency (Hz)", ylabel="|Z| (ohm)",
                title="clip path vs sample alone (|Z| per branch)")
ax_clipbode.legend(fontsize=8, loc="upper right"); ax_clipbode.grid(alpha=0.3, which="both")
pd.DataFrame(dict(f_Hz=f, Zclip_re=zclip.real, Zclip_im_neg=-zclip.imag,
                  Zclip_mag=np.abs(zclip), Zclip_neg_phase=-np.angle(zclip, deg=True))
             ).round(4).to_csv("eis_20261014_clip_path_derived.csv", index=False)
print(f"clip path: |Z| {np.abs(zclip)[0]:.0f} ohm at 50 kHz, {np.abs(zclip)[-1]:.0f} ohm at 10 mHz")

ax_ny.set(xlabel="Z' (ohm)", ylabel="-Z'' (ohm)", title="Nyquist (dotted = ideal Randles, solid = CPE Randles)")
ax_ny.set_aspect("equal", adjustable="box")
ax_ny.set(xlim=(0, 1400), ylim=(-50, 450))       # chopped outliers would stretch this 4x
ax_ny.legend(fontsize=7.2, loc="upper left")
ax_mag.set(xlabel="frequency (Hz)", ylabel="|Z| (ohm)", title="Bode |Z|")
ax_ph.set(xlabel="frequency (Hz)", ylabel="-phase (deg)",
          title="Bode phase - never above ~15 deg: almost purely resistive")
ax_ph.legend(fontsize=8)
ax_kk.axhline(0, color="k", lw=0.5)
ax_kk.set(xlabel="frequency (Hz)", ylabel="lin-KK residual (% of |Z|)",
          title="Kramers-Kronig check (within ~1-2 % = self-consistent data)")
ax_kk.legend(fontsize=8)
for ax in (ax_ny, ax_mag, ax_ph, ax_kk, ax_clipny):
    ax.grid(alpha=0.3, which="both")
fig.suptitle("10.14.26 along-decell + PPy #1 - EIS, 50 kHz -> 10 mHz (PalmSens4)   |   "
             f"exposed 4.0 x 3.2 x 0.196 mm, area used {AREA:.3f} cm$^2$ (both faces + long edges)",
             fontweight="bold")
fig.tight_layout()
fig.savefig("eis_20261014_randles_fit.png", bbox_inches="tight")

out = pd.DataFrame(rows)
out["area_cm2"] = AREA
if "C_eff_F" in out:
    out["C_eff_per_area_uF_cm2"] = out["C_eff_F"] / AREA * 1e6
out["Cdl_per_area_uF_cm2"] = out.get("Cdl_F", np.nan) / AREA * 1e6
out.to_csv("eis_20261014_randles_fit.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 30)
print(out.T.to_string())
print("saved eis_20261014_randles_fit.png / .csv, eis_20261014_clip_path_derived.csv")
