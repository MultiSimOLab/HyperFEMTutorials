"""One-off generator of docs/src/assets/fsi_flag_vortices.gif, the animation of the tutorial fsi_flag.jl.

Not run by the test suite or the documentation build. It reads the frames written by the whole run of the tutorial
(`t_end = 14.0`, `when=Every(2)`: `results/fsi_flag/fluid_*.vtu`, `solid_*.vtu` and the collection `flag.pvd`) and
draws the vorticity on the deformed mesh over the last period of the swing.

    python3 docs/animations/fsi_flag.py results/fsi_flag docs/src/assets/fsi_flag_vortices.gif

Needs Python 3 with vtk, numpy, matplotlib and Pillow (`pip install vtk matplotlib pillow`; ParaView's pvpython has
vtk and numpy).
"""
import re
import sys
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import vtk
from matplotlib.collections import PolyCollection
from PIL import Image
from vtk.util.numpy_support import vtk_to_numpy

folder, out = sys.argv[1], sys.argv[2]
period = float(sys.argv[3]) if len(sys.argv) > 3 else 0.52    # one swing of the flag (1.92 Hz)
W = 100.0                                                      # colour scale: ω in [-W, W] 1/s, logarithmic beyond 25 1/s


def read(file):
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(file)
    r.Update()
    g = r.GetOutput()
    x = vtk_to_numpy(g.GetPoints().GetData())[:, :2]
    cells = vtk_to_numpy(g.GetCells().GetConnectivityArray()).reshape(-1, 3)
    pd = g.GetPointData()
    return x, cells, {pd.GetArrayName(i): vtk_to_numpy(pd.GetArray(i)) for i in range(pd.GetNumberOfArrays())}


# frames of the last period, from the collection written by the post-processor
datasets = ET.parse(f"{folder}/flag.pvd").getroot().iter("DataSet")
frames = {}
for d in datasets:
    t, f = float(d.get("timestep")), d.get("file")
    m = re.search(r"fluid_(\d+)\.vtu", f)
    if m:
        frames[t] = m.group(1)
times = sorted(frames)
times = [t for t in times if t > times[-1] - period + 0.005]   # one period, without repeating its first phase

norm = mcolors.SymLogNorm(linthresh=25.0, linscale=1.0, vmin=-W, vmax=W, base=10)


def smooth(x, cells, w):
    """Merge coincident vertices, if the writer repeated them (averaging ω), and draw ω with a linear interpolant on a
    refined triangulation, so that the output cells do not show. Not a cubic one: it overshoots where ω changes sign
    within an element (in front of the cylinder) and draws spots that are not in the solution."""
    key = np.round(x * 1e9).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    wm, n = np.zeros(len(first)), np.zeros(len(first))
    np.add.at(wm, inv, w); np.add.at(n, inv, 1)
    tri = mtri.Triangulation(x[first, 0], x[first, 1], inv[cells])
    interp = mtri.LinearTriInterpolator(tri, wm / n)
    return mtri.UniformTriRefiner(tri).refine_field(wm / n, triinterpolator=interp, subdiv=2)

images = []
for t in times:
    step = frames[t]
    x, cells, d = read(f"{folder}/fluid_{step}.vtu")
    xs, cs, ds = read(f"{folder}/solid_{step}.vtu")
    fig, ax = plt.subplots(figsize=(10, 2.62), dpi=100)
    fig.subplots_adjust(0.0, 0.0, 1.0, 0.91)
    tri, w = smooth(x + d["u"][:, :2], cells, d["ω"])
    ax.tripcolor(tri, np.clip(w, -W, W), shading="gouraud", cmap="RdBu_r", norm=norm)
    xd = xs + ds["u"][:, :2]
    ax.add_collection(PolyCollection(xd[cs], facecolor="0.25", edgecolor="0.25", linewidth=0.3, zorder=4))
    ax.add_patch(plt.Circle((0.2, 0.2), 0.05, color="0.45", zorder=5))
    ax.set_xlim(0, 1.7); ax.set_ylim(0, 0.41); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"vorticity on the deformed mesh, t = {t:.2f} s", fontsize=10)
    fig.canvas.draw()
    images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3]))
    plt.close(fig)

palette = images[len(images) // 2].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
frames_p = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
frames_p[0].save(out, save_all=True, append_images=frames_p[1:], duration=80, loop=0, optimize=False)
print(f"{len(images)} frames, t = {times[0]:.2f} … {times[-1]:.2f} s → {out}")
