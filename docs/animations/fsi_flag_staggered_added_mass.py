"""One-off generator of docs/src/assets/fsi_flag_staggered_added_mass.svg for the tutorial fsi_flag_staggered.jl.

Not run by the test suite or the documentation build. It reads `data/reference/fsi_flag_staggered_added_mass.csv`
(the lift of the first 0.5 s of the tutorial with one pass per step, for three densities of the flag, and with
passes until the three fields agree) and draws its size on a log scale.

    python3 docs/animations/fsi_flag_staggered_added_mass.py data/reference/fsi_flag_staggered_added_mass.csv out.svg

Needs Python 3 with matplotlib.
"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open(sys.argv[1])))
cases = (("one_pass_rho1e3", r"one pass per step, $\rho_s/\rho_f = 1$", dict(color="C3", ls="--")),
         ("one_pass_rho1e4", r"one pass per step, $\rho_s/\rho_f = 10$ (this flag)", dict(color="C3", ls="-")),
         ("one_pass_rho1e5", r"one pass per step, $\rho_s/\rho_f = 100$", dict(color="C2", ls="-")),
         ("passes_rho1e4", r"passes until they agree, $\rho_s/\rho_f = 10$", dict(color="k", ls="-")))
fig, ax = plt.subplots(figsize=(7, 3.6))
for case, label, style in cases:
    r = [x for x in rows if x["case"] == case]
    ax.semilogy([float(x["t"]) for x in r], [abs(float(x["lift"])) for x in r], label=label, lw=1.3, **style)
ax.set_xlim(0, 0.5)
ax.set_ylim(1e-4, 1e4)
ax.set_xlabel("t [s]")
ax.set_ylabel("|lift| [N/m]")
ax.legend(fontsize=8, loc="lower right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(sys.argv[2])
