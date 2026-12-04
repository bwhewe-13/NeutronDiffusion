"""
BIBLIS assembly powers
======================

The BIBLIS PWR is a full core of 17 x 17 assemblies with a checkerboard of
fresh and burnt fuel, a few rodded positions and a ring of reflector.  The
quantity every BIBLIS paper reports is the power of each assembly, so this
example solves the core and turns the flux into an assembly power map.

The cross sections and assembly map come from :mod:`ndiffusion.materials`; the
stepped outline runs on the unstructured solver with square cells, built in
``examples/_benchmarks.py``.
"""

import _benchmarks as B
import matplotlib.pyplot as plt
import numpy as np
from _plotting import FLUX, INK, INK2, NEUTRAL, SERIES, colorbar, frameless, plot_cells, use_style
from matplotlib.patches import Rectangle

import ndiffusion as nd

use_style()

# %%
# Solve the core
# --------------
# Six square cells across each 23.1 cm assembly is enough to land within a few
# pcm of the published eigenvalue; ``plot_benchmarks`` shows the convergence.

bench = nd.materials.BIBLIS
CELLS_PER_ASSEMBLY = 6
mesh = B.biblis_mesh(CELLS_PER_ASSEMBLY)
result = B.solve_biblis(CELLS_PER_ASSEMBLY)
print(f"keff = {result.keff:.5f}   (published {bench.reference_keff})")
print(f"{len(mesh.material_id)} cells")

# %%
# Flux to assembly power
# ----------------------
# With the energy per fission taken as constant, power is proportional to the
# fission rate ``sum_g nuSigf_g phi_g``.  Each cell belongs to the assembly its
# centroid falls in; since every cell has the same area, an assembly's power is
# the mean over its cells.  The map is normalized to an average of 1 over the
# fuel assemblies (composition 3 is the reflector, 0 the void outside).

mats = bench.materials()
material = np.asarray(mesh.material_id)
nusigf = np.asarray(mats.nusigf).reshape(mats.n_mat, mats.n_groups)[material]
fission = (nusigf * result.flux).sum(axis=1)

centroids = np.column_stack(nd.cell_centroids(mesh))
col, row = np.floor(centroids / bench.pitch).astype(int).T

amap = np.asarray(bench.assembly_map)
n = len(amap)
power = np.full((n, n), np.nan)
for j in range(n):
    for i in range(n):
        if amap[j, i] not in (0, 3):
            power[j, i] = fission[(col == i) & (row == j)].mean()
power /= np.nanmean(power)
print(f"peak assembly power {np.nanmax(power):.3f}")

# %%
# The full core and one quarter
# -----------------------------
# The thermal flux shows the checkerboard of fuel types and rises into the
# reflector, where neutrons thermalize without being absorbed.  The core has
# octant symmetry, so one quarter carries every distinct assembly power; the
# hottest assembly is outlined.

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={"width_ratios": [1.12, 1]})

ax = axes[0]
thermal = result.flux[:, 1] / result.flux[:, 1].max()
cells = plot_cells(ax, mesh, thermal, cmap=FLUX)
colorbar(cells, ax, "thermal flux (normalized)")
frameless(ax)
ax.set_title(f"BIBLIS full core, keff = {result.keff:.5f}")

ax = axes[1]
quarter = power[n // 2:, n // 2:]           # the center row and column belong to every quarter
lo, hi = np.nanmin(quarter), np.nanmax(quarter)
for j in range(len(quarter)):
    for i in range(len(quarter)):
        comp = amap[n // 2 + j, n // 2 + i]
        if comp == 0:
            continue
        value = quarter[j, i]
        if np.isnan(value):                 # reflector
            ax.add_patch(Rectangle((i, j), 1, 1, fc=NEUTRAL, ec="white", lw=1.5))
            continue
        shade = (value - lo) / (hi - lo)
        ax.add_patch(Rectangle((i, j), 1, 1, fc=FLUX(0.08 + 0.8 * shade), ec="white", lw=1.5))
        ax.text(i + 0.5, j + 0.5, f"{value:.3f}", ha="center", va="center", fontsize=7.4,
                color="white" if shade > 0.45 else INK)
for jp, ip in zip(*np.nonzero(quarter > hi - 5e-4)):    # the peak and its mirror image
    ax.add_patch(Rectangle((ip, jp), 1, 1, fc="none", ec=SERIES[1], lw=2.0))
ax.set_xlim(0, len(quarter))
ax.set_ylim(0, len(quarter))
ax.set_aspect("equal")
ax.axis("off")
ax.set_title("Relative assembly power, quarter core")
ax.text(0, -0.35, f"core center at bottom left; peak {hi:.3f} (outlined, with its mirror "
        "image); gray = reflector", fontsize=8.5, color=INK2, va="top")
fig.tight_layout()
