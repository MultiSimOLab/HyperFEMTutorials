"""One-off generator of docs/src/assets/fsi_flag_stabilised_result.svg for the tutorial fsi_flag_stabilised.jl.

Not run by the test suite or the documentation build. It reads the saved histories of the whole FSI2 runs of this
tutorial and of tutorial 18 and draws the vertical displacement of the tip and the lift, over the whole run and over
the last 1.5 s.

    python3 docs/animations/fsi_flag_stabilised_result.py data/reference docs/src/assets/fsi_flag_stabilised_result.svg

Needs Python 3 with matplotlib.
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(file):
    rows = list(csv.reader(open(file)))
    data = [[float(x) for x in row] for row in rows[1:]]
    return {k: [row[i] for row in data] for i, k in enumerate(rows[0])}


folder, out = sys.argv[1], sys.argv[2]
stab = read(os.path.join(folder, "fsi_flag_stabilised_fsi2.csv"))
quad = read(os.path.join(folder, "fsi_flag_fsi2.csv"))
t_end = stab["t"][-1]
fig, ax = plt.subplots(2, 2, figsize=(9, 4.6), gridspec_kw={"width_ratios": [2, 1.3]}, sharex="col")
for i, (key, scale, label) in enumerate((("uy", 1e3, r"$u_y(A)$ [mm]"), ("lift", 1.0, "lift [N/m]"))):
    for j, (t0, t1) in enumerate(((0.0, t_end), (t_end - 1.5, t_end))):
        for d, name, style in ((quad, "tutorial 18: quadratic", dict(color="0.55", lw=1.6)),
                               (stab, "this tutorial: linear, stabilised", dict(color="C0", lw=1.0))):
            pts = [(t, scale * y) for t, y in zip(d["t"], d[key]) if t0 <= t <= t1]
            ax[i][j].plot([p[0] for p in pts], [p[1] for p in pts], label=name, **style)
        ax[i][j].set_xlim(t0, t1)
        ax[i][j].grid(alpha=0.3)
    ax[i][0].set_ylabel(label)
ax[1][0].set_xlabel("t [s]")
ax[1][1].set_xlabel("t [s]")
ax[0][0].legend(loc="upper left", fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(out)
