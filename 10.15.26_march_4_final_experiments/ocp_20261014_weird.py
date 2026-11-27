"""
10.14.26 along-decell + PPy #1 - SECOND_STEP open-circuit potential ("WEIRD"),
recorded 12:47:20, right after the 4-scan conditioning CV (12:15). 300 s, 1 s/point,
raw PalmSens export, no processing.
"""

import pandas as pd
import matplotlib.pyplot as plt

F = "10.14.26-along-decell-ppy-1-SECOND_STEP-open_circuit_Potential-WEIRD.csv"
d = pd.read_csv(F, encoding="utf-16", skiprows=5).iloc[:, :2]
d.columns = ["t", "E"]
d = d.apply(pd.to_numeric, errors="coerce").dropna()

print(f"{len(d)} pts, {d.t.iloc[0]:.0f}-{d.t.iloc[-1]:.0f} s; E start {d.E.iloc[0]:.4f} V, "
      f"end {d.E.iloc[-1]:.4f} V, min {d.E.min():.4f} V at {d.t[d.E.idxmin()]:.0f} s, "
      f"max {d.E.max():.4f} V at {d.t[d.E.idxmax()]:.0f} s")

plt.rcParams.update({"figure.dpi": 130, "font.size": 10})
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(d["t"], d["E"], "o-", color="#7d5ba6", ms=2.5, lw=0.9)
ax.set(xlabel="time (s)", ylabel="open-circuit potential (V)")
ax.grid(alpha=0.3)
ax.set_title("10.14.26 along-decell + PPy #1 - open-circuit potential, SECOND_STEP (\"WEIRD\")\n"
             "raw, started 12:47:20 after the conditioning CV", fontweight="bold", fontsize=10)
fig.tight_layout()
fig.savefig("ocp_20261014_weird.png", bbox_inches="tight")
print("saved ocp_20261014_weird.png")
