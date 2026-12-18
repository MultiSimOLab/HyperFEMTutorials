"""One-off generator of docs/src/assets/bloch_floquet_result.svg (Bloch-Floquet tutorial).

Not run by the test suite or the documentation build.

    python3 docs/animations/bloch_floquet.py results/bloch_floquet/bands.csv docs/src/assets/bloch_floquet_result.svg

Draws the dispersion diagram written by tutorials/bloch_floquet.jl (frequency of the lowest bands along
Gamma-X-M-Gamma) and shades the band gaps. Needs Python 3 with numpy and matplotlib.
"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(src, out):
    rows = list(csv.DictReader(open(src)))
    s = np.array([float(r["s"]) for r in rows])
    bands = np.array([[float(v) for k, v in r.items() if k.startswith("band")] for r in rows]) / 1e3
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for j in range(bands.shape[1]):
        ax.plot(s, bands[:, j], "-", color="#1f4e79", lw=1.8)
    top, bottom = bands.max(axis=0), bands.min(axis=0)
    first = True
    for j in range(bands.shape[1] - 1):
        if bottom[j + 1] > top[j]:
            ax.axhspan(top[j], bottom[j + 1], color="#d1495b", alpha=0.25, lw=0,
                       label="band gap" if first else None)
            first = False
    corners = [s[0], s[len(s) // 3], s[2 * len(s) // 3], s[-1]]
    for c in corners:
        ax.axvline(c, color="#999", lw=0.8)
    ax.set_xticks(corners)
    ax.set_xticklabels(["Γ", "X", "M", "Γ"])
    ax.set_xlim(s[0], s[-1])
    ax.set_ylim(0, bands.max() * 1.02)
    ax.set_ylabel("frequency (kHz)")
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(out, format="svg")


if __name__ == "__main__":
    main(*sys.argv[1:3])
