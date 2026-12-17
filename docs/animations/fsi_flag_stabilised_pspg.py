"""One-off generator of docs/src/assets/fsi_flag_stabilised_pspg.png for the tutorial fsi_flag_stabilised.jl.

Not run by the test suite or the documentation build. It reads the fluid frame at t = 1.2 s of two runs of the
tutorial, one with `PSPG = 0.0` and one as it is (`when=Every(10)`: `fluid_0120.vtu`), and draws the pressure in front of
the cylinder and at the outlet, each triangle with the mean of its three nodal values so that the node-to-node oscillation
is visible, and each panel on its own colour scale (2 to 98 % of its triangles).

    python3 docs/animations/fsi_flag_stabilised_pspg.py nopspg/fluid_0120.vtu pspg/fluid_0120.vtu out.png
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy


def read(file):
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(file)
    r.Update()
    g = r.GetOutput()
    x = vtk_to_numpy(g.GetPoints().GetData())[:, :2]
    cells = vtk_to_numpy(g.GetCells().GetConnectivityArray()).reshape(-1, 3)
    pd = g.GetPointData()
    return x, cells, {pd.GetArrayName(i): vtk_to_numpy(pd.GetArray(i)) for i in range(pd.GetNumberOfArrays())}


off, on, out = sys.argv[1], sys.argv[2], sys.argv[3]
windows = (("in front of the cylinder", (0.1, 0.32), (0.1, 0.3)), ("at the outlet", (2.2, 2.5), (0.0, 0.41)))
fig, ax = plt.subplots(2, 2, figsize=(9, 6), gridspec_kw={"width_ratios": [1.1, 0.75]})
for col, (where, xl, yl) in enumerate(windows):
    for row, (f, title) in enumerate(((off, "without PSPG"), (on, "with PSPG"))):
        a = ax[row, col]
        x, cells, d = read(f)
        xd = x + d["u"][:, :2]
        pe = d["p"][cells].mean(axis=1)                   # one value per triangle
        mid = xd[cells].mean(axis=1)
        inside = (mid[:, 0] >= xl[0]) & (mid[:, 0] <= xl[1]) & (mid[:, 1] >= yl[0]) & (mid[:, 1] <= yl[1])
        lo, hi = np.percentile(pe[inside], [2, 98])        # each panel on its own scale
        tri = mtri.Triangulation(xd[:, 0], xd[:, 1], cells)
        m = a.tripcolor(tri, facecolors=pe, cmap="viridis", vmin=lo, vmax=hi)
        a.triplot(tri, lw=0.2, color="k", alpha=0.3)
        a.add_patch(plt.Circle((0.2, 0.2), 0.05, color="0.6", zorder=5))
        a.set_aspect("equal"); a.set_xlim(*xl); a.set_ylim(*yl); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"{title}, {where}", fontsize=9, loc="left")
        fig.colorbar(m, ax=a, shrink=0.8, label="p [Pa]")
fig.suptitle("pressure at t = 1.2 s", fontsize=10)
fig.savefig(out, dpi=130, bbox_inches="tight")
print("written", out)
