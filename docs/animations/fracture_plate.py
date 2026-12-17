"""One-off generator of docs/src/assets/fracture_plate.gif and fracture_plate_curve.svg (fracture tutorial).

Not run by the test suite or the documentation build.

    python3 docs/animations/fracture_plate.py results/fracture_frames docs/src/assets/fracture_plate.gif
    python3 docs/animations/fracture_plate.py --curve data/reference docs/src/assets/fracture_plate_curve.svg

The first form reads the frames written by docs/animations/fracture_plate_frames.jl and draws the crack field next to
the force on the pins; frames are taken at equal steps of "crack grown + load applied", so that the fast growth of a
crack inside one load step is shown slowly. The second form draws the force against the displacement of the pins of
the tutorial (fracture_plate.csv) and of the finer mesh (fracture_plate_fine.csv), with the reference peaks.

Needs Python 3 with numpy, matplotlib and Pillow.
"""
import csv
import io
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

REFERENCE = ([0.30, 0.33], [600.0, 630.0], [1.7, 1.7], [134.0, 150.0])   # ranges of the published peaks (l = 0.25 mm)


def reference(ax):
    x1, f1, x2, f2 = REFERENCE
    ax.plot(x1, f1, "k-", lw=3, solid_capstyle="butt")
    ax.plot(x2, f2, "k-", lw=3, solid_capstyle="butt", label="reference peaks (l = 0.25 mm)")


def read_csv(file):
    rows = list(csv.DictReader(open(file)))
    return [0.0] + [float(r["displacement_mm"]) for r in rows], [0.0] + [float(r["force_N"]) for r in rows]


def curve(folder, out):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for name, label, style in (("fracture_plate.csv", "this tutorial: h = 1 mm, l = 2 mm", dict(color="C0")),
                               ("fracture_plate_fine.csv", "finer mesh: h = 0.5 mm, l = 1 mm", dict(color="C1"))):
        x, f = read_csv(os.path.join(folder, name))
        ax.plot(x, f, label=label, lw=1.4, **style)
    reference(ax)
    ax.set_xlabel("displacement of the top pin (mm)")
    ax.set_ylabel("force (N)")
    ax.set_xlim(0, 1.8)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)


def gif(run, out, nmax=60):
    from PIL import Image
    xy = np.fromfile(os.path.join(run, "coords.bin"), dtype=np.float32).reshape(-1, 2)
    nc = len(xy) // 3
    meta = np.loadtxt(os.path.join(run, "frames.txt")).reshape(-1, 2)
    d = np.fromfile(os.path.join(run, "frames.bin"), dtype=np.float32)
    nf = min(len(meta), len(d) // (3 * nc))
    d, meta = d[:nf * 3 * nc].reshape(nf, 3 * nc), meta[:nf]
    tri = mtri.Triangulation(xy[:, 0], xy[:, 1], np.arange(3 * nc).reshape(-1, 3))
    grown = np.array([np.clip(f, 0, 1).sum() for f in d])
    score = 0.5 * grown / grown[-1] + 0.5 * np.arange(nf) / (nf - 1)
    idx = sorted(set(np.searchsorted(score, np.linspace(0, 1, nmax)).clip(0, nf - 1)))
    x, f = read_csv(os.path.join(run, "curve.csv"))

    def draw(i):
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 5.2), dpi=90, gridspec_kw=dict(width_ratios=[1, 1.25]))
        a.tripcolor(tri, np.clip(d[i], 0, 1), shading="gouraud", cmap="inferno", vmin=0, vmax=1)
        a.set_aspect("equal")
        a.axis("off")
        a.set_title(f"u = {meta[i, 0]:.3f} mm", fontsize=10)
        b.plot(x, f, color="0.75", lw=1)
        k = np.array(x) <= meta[i, 0] + 1e-9
        b.plot(np.array(x)[k], np.array(f)[k], color="C0", lw=1.5)
        b.plot(meta[i, 0], meta[i, 1], "o", color="C3", ms=4)
        reference(b)
        b.set_xlabel("displacement of the top pin (mm)")
        b.set_ylabel("force (N)")
        b.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        buf.seek(0)
        return Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=64)

    imgs = [draw(i) for i in idx]
    imgs[0].save(out, save_all=True, append_images=imgs[1:] + [imgs[-1]] * 8, duration=110, loop=0)


if sys.argv[1] == "--curve":
    curve(sys.argv[2], sys.argv[3])
else:
    gif(sys.argv[1], sys.argv[2])
