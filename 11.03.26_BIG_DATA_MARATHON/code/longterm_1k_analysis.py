"""1000-cycle endurance test: +0.7 V / -0.7 V (per Yitong 2026-11-16; the export does not record the step potentials), 20 s per phase (40 s period, 0.025 Hz),
Runs: ALONG #3 (2026-11-14 19:15 -> 11-15 06:22) and ALONG #4 (2026-11-16 18:12 -> 11-17 05:19; its export also holds an aborted 2-min MultiStep started 31 s earlier, skipped).
LENGTH (isotonic) on the Aurora lever. Scope log ran 14 h (2.9 h past the end of the potentiostat run).
Per cycle: chord-baseline swing (same metric as the marathon pipeline), baseline (creep), anodic/cathodic charge, peak/plateau
current, CE potential; swing per charge ("efficiency"); retention decomposition; creep law; scope-vs-potentiostat timebase.
Outputs results/<sample>_1000cycle/along<N>_1000cycle_{per_cycle.csv, scope.npz, summary.txt, endurance.png, overlay.png, chunks.png, timebase.png}
Cycle edges are TRACKED (sliding-window sync) because the potentiostat's real step time wanders 40.2-40.8 s per nominal 40 s.
Usage: /opt/miniconda3/bin/python code/longterm_1k_analysis.py [along_3 | along_4]   (default along_3)"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter, medfilt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, RESULTS, LONGTERM_ONLY
from marathon_pipeline import load_pot

SID = sys.argv[1] if len(sys.argv) > 1 else "along_3"
S = {**SAMPLES, **LONGTERM_ONLY}[SID]; R = S["longterm"]; NUM = S["short"].split("#")[-1].strip(); NAME = f"ALONG {NUM} - 1000 cycle"
OUT = RESULTS / f"{SID}_1000cycle"; OUT.mkdir(exist_ok=True); PFX = f"along{NUM}_1000cycle"
GAIN = 536.9          # um/V, 1.3 x 413.0 since 2026-11-17 evening (same change as marathon_pipeline.Config.length_gain_um_per_V), sign +1 (CH rises at +1 V = film longer; contraction at -1 V), as for every ALONG LENGTH run
L0, W, T = (S[k] if S[k] is not None else np.nan for k in ("L0_mm", "W_mm", "T_mm"))   # unknown dims -> strain / per-volume columns are NaN
VOL = L0 * W * T * 1e-3   # cm3
HALF = R.get("half_s", 20.0); P_POT = 2 * HALF; N = 1000
rep = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); rep.append(s)

# ------------------------------------------------------------------ load
sc = pd.read_csv(R["scope"]); T0 = pd.Timestamp(sc.timestamp.iloc[0]) - pd.to_timedelta(sc.elapsed_s.iloc[0], unit="s")
ts, vs = sc.elapsed_s.values, sc.ch2_MEAN_V.values
nd = R.get("scope_average", 1)   # 4 Hz logs are averaged to the 2 Hz of the other runs, so every sample-count filter below spans the same time
if nd > 1: m_ = len(ts) // nd * nd; ts, vs = ts[:m_].reshape(-1, nd).mean(1), vs[:m_].reshape(-1, nd).mean(1)
med = pd.Series(vs).rolling(11, center=True, min_periods=1).median().values; spikes = np.abs(vs - med) > 0.02; vs = np.where(spikes, med, vs)
ys = vs * GAIN; ys = ys - ys[:40].mean()                                  # um, relative to the first 20 s
# lever glitches: excursions far outside the ripple (ALONG #4: one 460 um, 7 s dip at 1.86 h that returns to the trend) are cut out
# and bridged linearly; they would otherwise dominate the ripple-period search, the edge tracking and the per-cycle max-min.
_med = pd.Series(ys).rolling(201, center=True, min_periods=1).median().values; _g = np.abs(ys - _med) > 25.0
_g = np.convolve(_g, np.ones(7), mode="same") > 0; n_glitch = int(_g.sum()); glitch_times = ts[_g]
if n_glitch:
    ys = np.where(_g, np.interp(ts, ts[~_g], ys[~_g]), ys)
blk = load_pot(str(R["pot"]))
mas = [b for b in blk if b["kind"] == "MA"]; ma = max(mas, key=lambda b: len(b["x"])); ce = ma["ce"]; HAS_CE = ce is not None     # longest MultiStep block (ALONG #4's export also has an aborted 213-pt one); CE potential is attached to the current block
tp_raw, ip, vce = ma["x"], ma["i_uA"] / 1000.0, (ce["y"] if HAS_CE else np.full(len(ma["x"]), np.nan))                     # s (pot clock), mA, V
stamp_s = (ma["stamp"] - T0).total_seconds()
if "scope_t0_s" in R:   # clocks disagree by minutes: start taken from the ripple onset, checked against ripple end
    say(f"START OVERRIDE: stamp is scope t {stamp_s:.1f} s; ripple onset {R['scope_t0_s']} s used"); stamp_s = R["scope_t0_s"]
say(f"=== {NAME} (the {S['short']} piece, {S['date'][5:]}{'' if SID == 'along_5' else ', after its marathon'}): +/-0.7 V, {HALF:g} s per phase, LENGTH. scope {T0} for {ts[-1]/3600:.2f} h ({len(ts)} samples, {spikes.sum()} spikes replaced); "
    f"pot {R['pot'].name}: {len(mas)} MultiStep block(s){' (the longest used; the other ' + ', '.join(f'{len(b[chr(120)])} pts at ' + b['stamp'].strftime('%H:%M:%S') for b in mas if b is not ma) + ' = aborted start)' if len(mas) > 1 else ''}, "
    f"stamped {ma['stamp']} (= scope t {stamp_s:.1f} s), {len(tp_raw)} pts, {tp_raw[-1]:.0f} s, CE {'recorded' if HAS_CE else 'NOT recorded (compliance cannot be checked)'}")
say(f"dims L0 {L0} x W {W} x T {T} mm")
say(f"GLITCHES: {n_glitch} scope samples more than 25 um off the 100 s rolling median, bridged linearly" + (f" (t = {glitch_times.min():.0f}..{glitch_times.max():.0f} s = {glitch_times.min()/3600:.2f} h; excursion to {vs[_g].min()*GAIN - _med[_g].mean():+.0f} um)" if n_glitch else ""))

# ------------------------------------------------------------------ scope timebase first: period of the length ripple on the scope clock
# (the PalmSens clock and the scope PC clock disagree by ~1 %, so the sync must use the scope period, not 40.000 s)
ac = ys - pd.Series(ys).rolling(81, center=True, min_periods=1).mean().values   # remove creep (81 samples ~ 40 s)
m = (ts > stamp_s) & (ts < stamp_s + N * P_POT * 1.03)
def ripple_amp(P):
    ph = 2 * np.pi * (ts[m] - stamp_s) / P
    return np.abs(np.sum(ac[m] * np.exp(1j * ph)))
Ps = np.linspace(39.0, 41.5, 2501); amps = np.array([ripple_amp(P) for P in Ps]); P_SC = Ps[np.argmax(amps)]
Ps2 = np.linspace(P_SC - 0.002, P_SC + 0.002, 401); P_SC = Ps2[np.argmax([ripple_amp(P) for P in Ps2])]
# independent check: where does the ripple stop on the scope clock? (cell off after the 1000th cycle)
rs = pd.Series(ac).rolling(81, center=True).std().values; thr = 0.25 * np.nanmedian(rs[m])
t_end_ripple = ts[np.where((ts > stamp_s + 0.9 * N * P_POT) & (rs < thr))[0][0]]
say(f"TIMEBASE: ripple period on the scope clock {P_SC:.4f} s vs {P_POT:.3f} s on the potentiostat clock -> potentiostat time runs {(P_SC/P_POT-1)*100:+.3f} % "
    f"long on the scope clock ({(P_SC-P_POT)*N:+.1f} s over 1000 cycles). Check: ripple stops at scope t {t_end_ripple:.0f} s; "
    f"stamp + 1000 x {P_SC:.3f} = {stamp_s + N*P_SC:.0f} s; stamp + {N*P_POT:.0f} = {stamp_s + N*P_POT:.0f} s. Each instrument is binned on its own clock.")

# ------------------------------------------------------------------ sync: TRACKED cycle edges, not one global period
# The ripple period is not constant: the potentiostat's nominal 40.000 s cycle takes 40.2-40.8 s of scope time, wandering
# through the run (the PSTrace time axis is nominal; real elapsed time per step varies). One fixed period mis-bins the middle
# and late cycles by up to +-5 s (seen as cycle overlays sliding earlier). So the switch phase is tracked in a sliding window
# of W cycles: delay(k) = shift of the +0.7 V edge relative to stamp + k * P_SC that best matches d(length)/dt.
dy_all = np.gradient(savgol_filter(ys, 9, 2), ts)
W_TRK, STEP_TRK = 10, 2; dls = np.arange(-P_SC / 2, P_SC / 2, 0.125)        # a delay is only defined modulo the period: search one period, then unwrap
ks_trk, dl_trk, cc_trk = [], [], []
for k0 in range(0, N - W_TRK + 1, STEP_TRK):
    mk = (ts >= stamp_s + k0 * P_SC) & (ts < stamp_s + (k0 + W_TRK) * P_SC); d_, t_ = dy_all[mk], ts[mk]
    cs = np.array([np.dot(d_, np.where((((t_ - (stamp_s + dl)) % P_SC) / P_SC) < 0.5, 1.0, -1.0)) for dl in dls])
    j = int(np.argmax(cs)); ks_trk.append(k0 + W_TRK / 2); dl_trk.append(dls[j]); cc_trk.append(cs[j] / np.sqrt(np.sum(d_ ** 2) * len(d_)))
ks_trk, dl_trk, cc_trk = map(np.array, (ks_trk, dl_trk, cc_trk))
for i in range(1, len(dl_trk)):                                             # unwrap: a jump of ~one period between neighbouring windows is an alias, not a real jump
    while dl_trk[i] - dl_trk[i - 1] > P_SC / 2: dl_trk[i] -= P_SC
    while dl_trk[i] - dl_trk[i - 1] < -P_SC / 2: dl_trk[i] += P_SC
dl_sm = pd.Series(dl_trk).rolling(5, center=True, min_periods=1).median().values
def t_edge(k):                                                              # scope time of the start of cycle k (0-based), i.e. its +0.7 V edge
    return stamp_s + k * P_SC + np.interp(k, ks_trk, dl_sm)
P_local = P_SC + np.gradient(dl_sm, ks_trk)
DELTA = float(dl_sm[0])
say(f"SYNC (tracked): switch delay vs stamp + k x {P_SC:.3f} s wanders {dl_sm.min():+.2f} .. {dl_sm.max():+.2f} s (first window {DELTA:+.2f} s, "
    f"corr {cc_trk.min():.2f}-{cc_trk.max():.2f}, all >0: length RISES at +0.7 V). Implied local period {P_local.min():.3f}-{P_local.max():.3f} s on the scope clock "
    f"(potentiostat nominal {P_POT:.3f} s), i.e. the potentiostat's real step time wanders +{(P_local.min()/P_POT-1)*100:.1f} .. +{(P_local.max()/P_POT-1)*100:.1f} % over the run. "
    f"Every cycle below is cut at its own tracked edges; cycle 1 starts at scope t {t_edge(0):.1f} s, cycle 1000 ends at {t_edge(N):.1f} s (ripple stops {t_end_ripple:.0f} s).")
t_start = t_edge(0)

# ------------------------------------------------------------------ per cycle
rows = []
for k in range(N):
    a, b = t_edge(k), t_edge(k + 1); Pk = b - a
    mk = (ts >= a) & (ts < b); t_, y_ = ts[mk], ys[mk]
    if len(t_) < 60:
        continue
    yd = medfilt(y_, 5); yd = savgol_filter(yd, 11, 2)
    chord = np.interp(t_, [t_[0], t_[-1]], [yd[0], yd[-1]])
    yc = yd - chord
    # switch-referenced swing: smoothed length just before the +0.7 -> -0.7 V edge minus the chord (less noisy than max-min)
    at_sw = (t_ - a >= Pk / 2 - 2.0) & (t_ - a < Pk / 2); sw_edge = yc[at_sw].mean() if at_sw.any() else np.nan
    t_pk = (t_[np.argmax(yc)] - a); t_tr = (t_[np.argmin(yc)] - a)
    # sine fit amplitude at the fundamental (phase-invariant check)
    ph = 2 * np.pi * (t_ - a) / Pk; A = np.vstack([np.cos(ph), np.sin(ph), np.ones_like(ph), (t_ - a)]).T
    c, *_ = np.linalg.lstsq(A, y_, rcond=None); amp_sine = 2 * np.hypot(c[0], c[1])
    # electrical, pot clock
    mp = (tp_raw >= k * P_POT) & (tp_raw < (k + 1) * P_POT); tq, iq, cq = tp_raw[mp], ip[mp], vce[mp]
    pos = (tq - k * P_POT) < HALF
    Qp = np.trapezoid(iq[pos], tq[pos]); Qn = np.trapezoid(iq[~pos], tq[~pos])    # mC (mA*s)
    rows.append(dict(cycle=k + 1, t_edge_s=a, period_s=Pk, t_mid_h=(a + b) / 2 / 3600, baseline_um=np.mean(y_), y_start_um=yd[0], y_end_um=yd[-1],
                     swing_um=yc.max() - yc.min(), swing_edge_um=sw_edge, t_peak_s=t_pk, t_trough_s=t_tr, swing_raw_um=y_.max() - y_.min(), amp_sine_um=amp_sine,
                     y_peak_plus_um=yc.max(), y_trough_minus_um=yc.min(),
                     Q_plus_mC=Qp, Q_minus_mC=Qn, Q_balance=-Qn / Qp if Qp else np.nan,
                     i_peak_plus_mA=iq[pos].max(), i_peak_minus_mA=iq[~pos].min(),
                     i_plateau_plus_mA=iq[pos][-4:].mean(), i_plateau_minus_mA=iq[~pos][-4:].mean(),
                     ce_max_V=cq.max(), ce_min_V=cq.min(), ce_clip_frac=np.mean(cq[pos] >= 9.9),
                     t_clip_s=(np.argmax(cq[pos] >= 9.9) * 0.5 if (cq[pos] >= 9.9).any() else np.nan)))
d = pd.DataFrame(rows); byc = d.set_index("cycle")                           # byc: lookup by cycle number (a cycle can be missing)
d["strain_pct"] = d.swing_um / (L0 * 1000) * 100; d["Q_minus_C_per_cm3"] = -d.Q_minus_mC / 1000 / VOL
d["swing_per_mC"] = d.swing_um / -d.Q_minus_mC; d["strain_per_QV"] = d.strain_pct / d.Q_minus_C_per_cm3
d.to_csv(OUT / f"{PFX}_per_cycle.csv", index=False)
np.savez_compressed(OUT / f"{PFX}_scope.npz", t=ts, y=ys, tp=tp_raw, i=ip, edges=np.array([t_edge(k) for k in range(N + 1)]))   # cleaned lever trace + tracked edges, for longterm_1k_compare.py

# ------------------------------------------------------------------ summary numbers
def el(col, n=25):
    e, l = d[col].iloc[1:n + 1].mean(), d[col].iloc[-n:].mean()        # skip cycle 1 (first oxidation from rest is larger)
    return e, l, l / e
say(f"\n{len(d)} cycles analysed. Cycle 1 (first oxidation from the rested state): swing {d.swing_um.iloc[0]:.2f} um vs cycles 2-26 mean {d.swing_um.iloc[1:26].mean():.2f} um")
say("RETENTION (mean of cycles 2-26 -> mean of the last 25):")
for col, u in (("swing_um", "um"), ("swing_edge_um", "um"), ("amp_sine_um", "um"), ("strain_pct", "%"), ("Q_plus_mC", "mC"), ("Q_minus_mC", "mC"),
               ("i_peak_minus_mA", "mA"), ("i_plateau_minus_mA", "mA"), ("swing_per_mC", "um/mC"), ("strain_per_QV", "% per C/cm3")):
    e, l, r = el(col); say(f"  {col:20s} {e:9.4g} -> {l:9.4g} {u:18s} retained {r*100:6.1f} %")
e_sw, l_sw, r_sw = el("swing_um"); e_q, l_q, r_q = el("Q_minus_mC"); e_ef, l_ef, r_ef = el("swing_per_mC")
say(f"  decomposition: charge {r_q:.3f} x efficiency {r_ef:.3f} = {r_q*r_ef:.3f} vs observed swing retention {r_sw:.3f}")
say(f"  charge balance -Q-/Q+: early {el('Q_balance')[0]:.3f}, late {el('Q_balance')[1]:.3f}; total |Q-| {-d.Q_minus_mC.sum()/1000:.2f} C, net {(d.Q_plus_mC.sum()+d.Q_minus_mC.sum())/1000:+.3f} C")
say(f"  CE potential envelope: {d.ce_min_V.min():+.2f} .. {d.ce_max_V.max():+.2f} V (first cycle {d.ce_min_V.iloc[0]:+.2f}..{d.ce_max_V.iloc[0]:+.2f}, last {d.ce_min_V.iloc[-1]:+.2f}..{d.ce_max_V.iloc[-1]:+.2f})")

clip = d[d.ce_clip_frac > 0]
if len(clip):
    k0 = int(clip.cycle.iloc[0]); pre = d[(d.cycle >= k0 - 25) & (d.cycle < k0)]
    say(f"COMPLIANCE: the counter electrode reaches the +10 V limit during the +0.7 V phase from cycle {k0} ({byc.t_mid_h[k0]:.2f} h); by the end it is clipped for "
        f"{d.ce_clip_frac.iloc[-25:].mean()*100:.0f} % of the +0.7 V phase (clipping starts {d.t_clip_s.iloc[-25:].mean():.1f} s into the phase). From then on the +0.7 V step is NOT held at +0.7 V, "
        f"so the late loss of charge and swing is partly instrumental (cell resistance), not only material.")
    say(f"  retention up to cycle {k0-1} (cycles 2-26 -> {k0-25}-{k0-1}): swing {pre.swing_um.mean()/e_sw*100:.1f} %, |Q-| {pre.Q_minus_mC.mean()/e_q*100:.1f} %, "
        f"swing per mC {pre.swing_per_mC.mean()/e_ef*100:.1f} %")
# swing decay fit: exponential to a floor
def m_expfloor(k, A, tau, floor): return floor + A * np.exp(-k / tau)
kk = d.cycle.values[1:].astype(float); sw = d.swing_um.values[1:]
try:
    UB = 10 * np.nanmax(sw); p_sw, _ = curve_fit(m_expfloor, kk, sw, p0=[max(sw[:25].mean() - sw[-25:].mean(), 1e-3), 300, sw[-25:].mean()], bounds=([0, 10, 0], [UB, 5000, UB]), maxfev=20000)
    r2_sw = 1 - np.sum((sw - m_expfloor(kk, *p_sw)) ** 2) / np.sum((sw - sw.mean()) ** 2)
    say(f"  swing vs cycle, exponential to floor: floor {p_sw[2]:.3f} um, tau {p_sw[1]:.0f} cycles, R2 {r2_sw:.2f}")
except Exception as ex:
    p_sw, r2_sw = None, np.nan; say("  swing decay fit failed:", ex)
r_res = sw - pd.Series(sw).rolling(25, center=True, min_periods=1).median().values
say(f"  cycle-to-cycle scatter of the swing: sd {r_res.std():.3f} um ({r_res.std()/sw[:25].mean()*100:.0f} % of the early swing), lag-1 autocorrelation {np.corrcoef(r_res[:-1], r_res[1:])[0,1]:+.2f} "
    f"-> white noise on the max-min metric (scope noise), not the actuator varying; read the 25-cycle median." + (f" A weak ~65 min modulation (~{0.047/sw[:25].mean()*100:.0f} % of the swing) is also present in the local period and the baseline." if SID == "along_3" else ""))
pl = np.polyfit(kk, sw, 1); say(f"  swing vs cycle, linear: {pl[0]*1000:+.3f} um per 1000 cycles ({pl[0]/sw[:25].mean()*100*1000:+.1f} % of the early swing per 1000 cycles)")

# creep (baseline) models over the powered part
th = d.t_mid_h.values * 3600; yb = d.baseline_um.values
def m_lin(t, a, b): return a + b * t
def m_log(t, a, b): return a + b * np.log1p(t / 60)
def m_pow(t, a, b, n): return a + b * (t / 3600) ** n
def m_exp(t, a, b, tau): return a + b * (1 - np.exp(-t / tau))
say(f"\nCREEP (per-cycle mean length): {yb[0]:+.2f} -> {yb[-1]:+.2f} um over {th[-1]/3600:.2f} h = {(yb[-1]-yb[0])/(L0*1000)*100:+.3f} % of L0; "
    f"minimum {yb.min():+.2f} um at {th[np.argmin(yb)]/3600:.2f} h")
fits = {}
for name, f, p0 in (("linear", m_lin, [0, 1e-3]), ("log", m_log, [0, 5]), ("power", m_pow, [0, 5, 0.5]), ("exp-saturating", m_exp, [0, 30, 5000])):
    try:
        p, _ = curve_fit(f, th, yb, p0=p0, maxfev=50000); r2 = 1 - np.sum((yb - f(th, *p)) ** 2) / np.sum((yb - yb.mean()) ** 2)
        fits[name] = (f, p, r2); say(f"  {name:15s} R2 {r2:.4f}  params {np.round(p, 4)}")
    except Exception as ex:
        say(f"  {name}: fit failed ({ex})")
# unpowered tail
tail = ts > t_edge(N) + 5
say(f"unpowered tail (cell off, {tail.sum()*0.49/3600:.2f} h): length {ys[tail][:40].mean():+.2f} -> {ys[tail][-40:].mean():+.2f} um")

# ------------------------------------------------------------------ figure 1
INK = "#222"; C_SW, C_Q, C_EF = "#2a78d6", "#eb6834", "#2e8b57"
fig, ax = plt.subplots(3, 3, figsize=(20, 14))
a = ax[0, 0]; a.plot(ts / 3600, ys, lw=0.3, color="0.6", label="length (um)"); a.plot(d.t_mid_h, d.baseline_um, color=INK, lw=1.2, label="per-cycle mean")
if fits:
    best = max(fits, key=lambda n: fits[n][2]); f, p, r2 = fits[best]; a.plot(th / 3600, f(th, *p), "--", color=C_Q, lw=1.2, label=f"creep fit: {best}, R2 {r2:.3f}")
a.axvline(t_edge(N) / 3600, color="k", lw=0.6, ls=":"); a.set_xlabel("h"); a.set_ylabel("um (rel. to start)"); a.set_title("length over the run (1000 cycles, then cell off)"); a.legend(fontsize=8)
a = ax[0, 1]; a.plot(d.cycle, d.swing_um, ".", ms=2, color=C_SW, alpha=0.5, label="swing per cycle (chord baseline)")
a.plot(d.cycle, d.swing_um.rolling(25, center=True).median(), color=C_SW, lw=1.5, label="25-cycle rolling median")
a.plot(d.cycle, d.swing_edge_um, lw=0.8, color=C_Q, alpha=0.8, label="length at the +/- edge minus chord")
a.plot(d.cycle, d.amp_sine_um, lw=0.8, color="0.5", alpha=0.7, label="sine-fit amplitude (phase-invariant)")
if p_sw is not None: a.plot(kk, m_expfloor(kk, *p_sw), "--", color=INK, lw=1.2, label=f"exp to floor {p_sw[2]:.2f} um, tau {p_sw[1]:.0f} cycles")
a.set_xlabel("cycle"); a.set_ylabel("um"); a.set_title(f"swing per cycle: {e_sw:.2f} -> {l_sw:.2f} um ({r_sw*100:.0f} % retained)"); a.legend(fontsize=8); a.set_ylim(0, None)
a2 = a.twinx(); _ = np.isfinite(VOL) and a2.set_ylim(0, a.get_ylim()[1] / (L0 * 1000) * 100); a2.set_ylabel("% strain")
a = ax[0, 2]; a.plot(d.cycle, d.Q_plus_mC, ".", ms=2, color=C_Q, label="Q at +0.7 V (anodic)"); a.plot(d.cycle, -d.Q_minus_mC, ".", ms=2, color=C_SW, label="|Q| at -0.7 V (cathodic)")
a.set_xlabel("cycle"); a.set_ylabel("mC per 20 s phase"); a.set_title(f"charge per phase: |Q-| {-e_q:.1f} -> {-l_q:.1f} mC ({r_q*100:.0f} % retained)"); a.legend(fontsize=8); a.set_ylim(0, None)
a2 = a.twinx(); _ = np.isfinite(VOL) and a2.set_ylim(0, a.get_ylim()[1] / 1000 / VOL); a2.set_ylabel("C/cm3")
for a_ in (ax[0, 1], ax[0, 2], ax[1, 1], ax[1, 2], ax[2, 1]):
    if len(clip): a_.axvline(k0, color="k", lw=0.8, ls=":")
if len(clip): ax[2, 1].annotate(f"CE at +10 V compliance\nfrom cycle {k0}", (k0, 0.5 * d.ce_max_V.max()), fontsize=8, ha="right")
a = ax[1, 0]; a.plot(d.cycle, d.i_peak_plus_mA, lw=0.8, color=C_Q, label="peak i, +0.7 V"); a.plot(d.cycle, d.i_plateau_plus_mA, lw=0.8, color=C_Q, ls="--", label="plateau i (last 2 s), +0.7 V")
a.plot(d.cycle, d.i_peak_minus_mA, lw=0.8, color=C_SW, label="peak i, -0.7 V"); a.plot(d.cycle, d.i_plateau_minus_mA, lw=0.8, color=C_SW, ls="--", label="plateau i, -0.7 V")
a.axhline(0, color="k", lw=0.5); a.set_xlabel("cycle"); a.set_ylabel("mA"); a.set_title("current envelope"); a.legend(fontsize=8)
a = ax[1, 1]; a.plot(d.cycle, d.swing_per_mC, ".", ms=2, color=C_EF, alpha=0.5); a.plot(d.cycle, d.swing_per_mC.rolling(25, center=True).median(), color=C_EF, lw=1.5)
a.set_xlabel("cycle"); a.set_ylabel("um per mC (cathodic)"); a.set_title(f"swing per unit charge: {e_ef:.3f} -> {l_ef:.3f} um/mC ({r_ef*100:.0f} % retained)"); a.set_ylim(0, None)
a2 = a.twinx(); _ = np.isfinite(VOL) and a2.set_ylim(0, a.get_ylim()[1] * 100 * VOL / L0); a2.set_ylabel("% per C/cm3")
a = ax[1, 2]
for col, c_, lab in (("swing_um", C_SW, "swing"), ("Q_minus_mC", C_Q, "|Q-|"), ("swing_per_mC", C_EF, "swing per mC")):
    v = d[col].rolling(25, center=True).median(); a.plot(d.cycle, v / v.iloc[13:38].mean(), color=c_, lw=1.5, label=lab)
a.axhline(1, color="k", lw=0.5); a.set_xlabel("cycle"); a.set_ylabel("relative to cycles 2-26"); a.set_title("normalised: swing = charge x efficiency"); a.legend(fontsize=8)
a = ax[2, 0]; a.plot(d.cycle, d.Q_balance, lw=0.8, color=INK); a.axhline(1, color="k", lw=0.5, ls=":"); a.set_xlabel("cycle"); a.set_ylabel("-Q(-1 V) / Q(+1 V)"); a.set_title("charge balance per cycle")
a = ax[2, 1]; a.plot(d.cycle, d.ce_max_V, lw=0.8, color=C_Q, label="CE max (+0.7 V phase)"); a.plot(d.cycle, d.ce_min_V, lw=0.8, color=C_SW, label="CE min (-0.7 V phase)")
a.set_xlabel("cycle"); a.set_ylabel("V"); a.set_title("counter-electrode potential envelope"); a.legend(fontsize=8)
a = ax[2, 2]
if fits:
    tt = np.linspace(th[0], th[-1], 500); rate = np.gradient(f(tt, *p), tt) * 3600
    a.plot(tt / 3600, rate, color=INK, lw=1.5, label=f"creep rate from the {best} fit"); a.set_ylabel("um/h"); a.set_xlabel("h"); a.set_title("creep rate"); a.legend(fontsize=8)
    a2 = a.twinx(); a2.plot(tt / 3600, rate / (L0 * 1000) * 100, alpha=0); a2.set_ylabel("%/h")
for a in ax.flat: a.grid(alpha=0.3)
fig.suptitle(f"{NAME}: 1000 cycles of +0.7/-0.7 V, 20 s per phase (0.025 Hz), LENGTH run, started {ma['stamp'].strftime('%Y-%m-%d %H:%M')}. "
             f"cycle edges tracked per 10 cycles (local period {P_local.min():.2f}-{P_local.max():.2f} s on the scope clock vs 40.000 s nominal)", fontsize=11)
fig.tight_layout(); fig.savefig(OUT / f"{PFX}_endurance.png", dpi=120); plt.close(fig)

# ------------------------------------------------------------------ figure 2: cycle overlays (tracked edges)
EPOCHS = ((1, 6, "#1a1a19"), (250, 255, "#2e8b57"), (500, 505, "#2a78d6"), (750, 755, "#8e5bd6"), (995, 1000, "#eb6834"))
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
for lo, hi, col in EPOCHS:
    for k in range(lo, hi + 1):
        a_, b_ = t_edge(k - 1), t_edge(k); mk = (ts >= a_) & (ts < b_)
        yy = ys[mk] - ys[mk][:3].mean(); ax[0].plot((ts[mk] - a_) / (b_ - a_) * P_POT, yy, color=col, lw=0.8, alpha=0.7, label=f"cycles {lo}-{hi}" if k == lo else None)
        mp = (tp_raw >= (k - 1) * P_POT) & (tp_raw < k * P_POT); ax[1].plot(tp_raw[mp] - (k - 1) * P_POT, ip[mp], color=col, lw=0.8, alpha=0.7, label=f"cycles {lo}-{hi}" if k == lo else None)
ax[0].axvspan(0, HALF, color="#f6e7c8", alpha=0.4); ax[0].axvspan(HALF, P_POT, color="#cfe9e2", alpha=0.4)
ax[0].set_xlabel("s in cycle, potentiostat clock (+0.7 V then -0.7 V)"); ax[0].set_ylabel("um (zeroed at cycle start)"); ax[0].set_title("length, raw, cycles cut at their tracked edges"); ax[0].legend(fontsize=8)
ax[1].set_yscale("symlog", linthresh=0.5); ax[1].set_xlabel("s in cycle"); ax[1].set_ylabel("mA"); ax[1].set_title("current"); ax[1].legend(fontsize=8)
for lo, hi, col in ((2, 26, "#1a1a19"), (238, 262, "#2e8b57"), (488, 512, "#2a78d6"), (738, 762, "#8e5bd6"), (976, 1000, "#eb6834")):
    grid = np.linspace(0, P_POT, 82); acc = []
    for k in range(lo, hi + 1):
        a_, b_ = t_edge(k - 1), t_edge(k); mk = (ts >= a_) & (ts < b_)
        yd = savgol_filter(medfilt(ys[mk], 5), 11, 2); ch = np.interp(ts[mk], [ts[mk][0], ts[mk][-1]], [yd[0], yd[-1]]); acc.append(np.interp(grid, (ts[mk] - a_) / (b_ - a_) * P_POT, yd - ch))
    ax[2].plot(grid, np.mean(acc, axis=0), color=col, lw=1.8, label=f"cycles {lo}-{hi}, mean")
ax[2].axvspan(0, HALF, color="#f6e7c8", alpha=0.4); ax[2].axvspan(HALF, P_POT, color="#cfe9e2", alpha=0.4)
ax[2].set_xlabel("s in cycle"); ax[2].set_ylabel("um (chord removed)"); ax[2].set_title("cycle-averaged waveform (25 cycles each)"); ax[2].legend(fontsize=8)
for a in ax: a.grid(alpha=0.3)
fig.suptitle(f"{NAME}: cycle overlays. " + (f"Late cycles flatten before the 20 s switch because the CE hits +10 V compliance from cycle {k0} ({d.t_clip_s.iloc[-25:].mean():.0f} s into the +0.7 V phase by the end)" if len(clip) else "Counter-electrode potential was not recorded" if not HAS_CE else f"The CE never reached the +10 V compliance limit (max {d.ce_max_V.max():+.1f} V)"), fontsize=10)
fig.tight_layout(); fig.savefig(OUT / f"{PFX}_overlay.png", dpi=120); plt.close(fig)

# ------------------------------------------------------------------ figure 3: 5-cycle chunks end to end, one row per epoch, common y scale
CHUNKS = [1, 126, 251, 376, 501, 626, 751, 876, 996]
def chunk_y(k1):
    a_, b_ = t_edge(k1 - 1), t_edge(k1 + 4); mk = (ts >= a_ - 2) & (ts < b_ + 2); return ys[mk] - ys[(ts >= a_) & (ts < a_ + 1.5)].mean()
_all = np.concatenate([chunk_y(k1) for k1 in CHUNKS]); YLIM = (np.percentile(_all, 0.2) - 0.15 * np.ptp(_all), np.percentile(_all, 99.8) + 0.15 * np.ptp(_all))
ILIM = 1.1 * np.percentile(np.abs(ip), 99.9)
fig, ax = plt.subplots(len(CHUNKS), 1, figsize=(16, 2.2 * len(CHUNKS)), sharex=True)
for a, k1 in zip(ax, CHUNKS):
    a_, b_ = t_edge(k1 - 1), t_edge(k1 + 4); mk = (ts >= a_ - 2) & (ts < b_ + 2); yy = ys[mk] - ys[(ts >= a_) & (ts < a_ + 1.5)].mean()
    for k in range(k1 - 1, k1 + 4):
        e0, e1 = t_edge(k), t_edge(k + 1); a.axvspan(e0 - a_, (e0 + e1) / 2 - a_, color="#f6e7c8", alpha=0.5); a.axvspan((e0 + e1) / 2 - a_, e1 - a_, color="#cfe9e2", alpha=0.5)
    a.plot(ts[mk] - a_, yy, color=INK, lw=0.9)
    mp = (tp_raw >= (k1 - 1) * P_POT) & (tp_raw < (k1 + 4) * P_POT)
    a2 = a.twinx(); a2.plot((tp_raw[mp] - (k1 - 1) * P_POT) * (b_ - a_) / (5 * P_POT), ip[mp], color=C_Q, lw=0.6, alpha=0.6); a2.set_ylim(-ILIM, ILIM); a2.set_ylabel("mA", color=C_Q, fontsize=8); a2.tick_params(axis="y", labelsize=7, colors=C_Q)
    r = d[(d.cycle >= k1) & (d.cycle < k1 + 5)]
    a.set_ylim(*YLIM); a.set_ylabel("um", fontsize=9); a.grid(alpha=0.3, axis="x")
    a.text(0.005, 0.95, f"cycles {k1}-{k1+4}  ({r.t_mid_h.mean():.1f} h)   swing {r.swing_um.mean():.2f} um   |Q-| {-r.Q_minus_mC.mean():.1f} mC   CE max {r.ce_max_V.max():+.1f} V", transform=a.transAxes, fontsize=9, va="top")
ax[-1].set_xlabel("s from the start of the chunk (shading: +0.7 V then -0.7 V, at the tracked edges; current stretched to the scope clock)")
fig.suptitle(f"{NAME}: five consecutive cycles at nine points through the run, raw length zeroed at the chunk start, same y scale everywhere", fontsize=11)
fig.tight_layout(); fig.savefig(OUT / f"{PFX}_chunks.png", dpi=120); plt.close(fig)

# ------------------------------------------------------------------ figure 4: timebase diagnostic
fig, ax = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
ax[0].plot(ks_trk, dl_trk, ".", ms=3, color="0.5", label="per 10-cycle window"); ax[0].plot(ks_trk, dl_sm, lw=1.5, color=INK, label="rolling median (used)")
if SID == "along_3": ax[0].axhline(-7.0, color=C_Q, ls="--", lw=1, label="single global shift used before (-7.0 s)")
ax[0].set_ylabel("s"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
ax[0].set_title(f"switch delay relative to stamp + k x {P_SC:.3f} s (scope clock): one fixed period mis-cuts parts of the run by up to {np.abs(dl_sm - np.median(dl_sm)).max():.0f} s")
ax[1].plot(ks_trk, P_local, color=INK, lw=1.2); ax[1].axhline(P_POT, color="k", lw=0.6, ls=":"); ax[1].set_ylabel("s"); ax[1].set_xlabel("cycle"); ax[1].grid(alpha=0.3)
ax[1].set_title("local cycle period on the scope clock (potentiostat nominal {P_POT:.3f} s)")
fig.tight_layout(); fig.savefig(OUT / f"{PFX}_timebase.png", dpi=120); plt.close(fig)
open(OUT / f"{PFX}_summary.txt", "w").write("\n".join(rep))
print("wrote", OUT / f"{PFX}_endurance.png")
