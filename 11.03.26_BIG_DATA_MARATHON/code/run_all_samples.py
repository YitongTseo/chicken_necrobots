"""Run every sample x mode in samples.SAMPLES through marathon_pipeline v2 -> results/<sample>/<MODE>_*.
Usage: /opt/miniconda3/bin/python code/run_all_samples.py [sample ...]"""
import sys, pickle
import pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples import SAMPLES, ORDER, ORDER2, out_prefix, RESULTS
from marathon_pipeline import Config, run

# PalmSens stamps are ~10 s late relative to the scope PC; the no-PPy decell gives no response to sync on,
# so it takes the median shift of the PPy runs of the same protocol (set after a first pass).
FIXED_DELTA = {"decell": -10.0}

which = sys.argv[1:] or (ORDER + ORDER2)
for s in which:
    S = SAMPLES[s]
    for mode in ("FORCE", "LENGTH"):
        if mode not in S["runs"]:
            print(f"--- {s}: no {mode} run\n"); continue
        r = S["runs"][mode]; scope = r["scope"]; scope = [str(x) for x in scope] if isinstance(scope, (list, tuple)) else str(scope)
        shift, borrowed = r.get("stamp_shift_s", 0.0), False
        if r.get("borrowed_schedule_from"):
            # no export for this run: borrow another run's block schedule, shifted by the difference of the two scope starts
            def t0(pth):
                h = pd.read_csv(str(pth), nrows=1); return pd.Timestamp(h["timestamp"].iloc[0]) - pd.to_timedelta(h["elapsed_s"].iloc[0], unit="s")
            first = scope[0] if isinstance(scope, list) else scope
            shift = (t0(first) - t0(r["borrowed_schedule_from"])).total_seconds(); borrowed = True
        cfg = Config(pot=str(r["pot"]), scope=scope, mode=mode, out=out_prefix(s, mode), sample=s, pot_stamp_shift_s=shift, pot_borrowed=borrowed,
                     title=f"{S['label']} ({S['date']}), {mode} {'(isotonic)' if mode == 'LENGTH' else '(isometric)'}",
                     L0_mm=S["L0_mm"], W_mm=S["W_mm"], T_mm=S["T_mm"], length_sign=r.get("length_sign", "auto"),
                     pot_delta_s=r.get("pot_delta_s", FIXED_DELTA.get(s)), exclude_meas=r.get("exclude_meas", []), lever_jumps=tuple(r.get("lever_jumps", ())),
                     cv_rates=r.get("cv_rates", {}), start_meas=r.get("start_meas"), lever_dips=tuple(r.get("lever_dips", ())), resample_dt=r.get("resample_dt"))
        res = run(cfg)
        KEEP = ("k", "kind", "meas", "label", "t0", "t", "E", "i_uA", "x", "edges", "sign", "half_s", "f_Hz", "scan", "rate", "ncycles")
        out = {k: res[k] for k in ("cv", "last", "steps", "swing", "creep", "sync", "closed", "cv_curves", "t_sc", "y_sc", "yn_sc", "meta", "fits")}
        out["blocks"] = [{k: b[k] for k in KEEP if k in b} for b in res["blocks"]]      # slim traces for cross-run overlays (compare_pairs.py)
        pickle.dump(out, open(out_prefix(s, mode) + "res.pkl", "wb"))
        print("\n\n")
