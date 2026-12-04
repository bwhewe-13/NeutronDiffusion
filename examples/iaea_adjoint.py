"""
Flux and importance in the IAEA core
====================================

The adjoint flux is the *importance* of a neutron: how much a neutron born at a
given place and energy contributes, eventually, to the fission chain.  It is
what weights perturbations in first-order perturbation theory, and where it
differs from the forward flux says something about the reactor.

:func:`ndiffusion.make_adjoint_materials` transposes the scattering and
fission operators.  The diffusion and removal terms are self-adjoint, so any
solver run on the adjoint cross sections solves the adjoint problem.  Here
that is the IAEA two-group quarter core.
"""

import _benchmarks as B
import matplotlib.pyplot as plt
from _plotting import FLUX, INK2, SERIES, colorbar, frameless, plot_cells, use_style
from matplotlib.patches import Rectangle

import ndiffusion as nd

use_style()

# %%
# Forward and adjoint solves
# --------------------------
# Same mesh, same boundary conditions, same solver; only the cross sections
# change.  The two eigenvalues agree, as they must.

H = 2.5   # cm
mesh = B.iaea_mesh(H)
reflective = nd.BoundaryCondition(A=0.0, B=1.0)
bc = [reflective, reflective,                       # symmetry axes, both groups
      nd.BoundaryCondition(A=0.4692, B=2.0),        # outer surface, fast
      nd.BoundaryCondition(A=0.4692, B=0.3)]        # outer surface, thermal

mats = nd.materials.IAEA.materials()
options = dict(epsilon=1e-9, max_outer=2000, max_inner=200)
forward = nd.KEigenSolverUnstructured2D(mats, mesh, bc, **options).solve()
adjoint = nd.KEigenSolverUnstructured2D(nd.make_adjoint_materials(mats), mesh, bc,
                                        **options).solve()
print(f"forward keff = {forward.keff:.8f}")
print(f"adjoint keff = {adjoint.keff:.8f}")
print(f"difference   = {abs(forward.keff - adjoint.keff) * 1e5:.2e} pcm")

# %%
# Thermal flux against thermal importance
# ---------------------------------------
# Both dip in the rodded assemblies (outlined).  They part ways in the
# reflector: water slows neutrons down without absorbing them, so the thermal
# flux piles up just outside the core, but a thermal neutron out there has to
# diffuse back into the fuel before it can cause a fission, so it is worth
# little.  The importance falls off smoothly toward the outer surface instead.

rods = [(i, j) for j, row in enumerate(B.IAEA_MAP) for i, region in enumerate(row) if region == 3]
edges = B.IAEA_EDGES

fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
panels = [(forward, f"Thermal flux, keff = {forward.keff:.5f}", "flux (normalized)"),
          (adjoint, f"Thermal importance, k = {adjoint.keff:.5f}", "importance (normalized)")]
for ax, (result, title, label) in zip(axes, panels):
    thermal = result.flux[:, 1]
    cells = plot_cells(ax, mesh, thermal / thermal.max(), cmap=FLUX)
    cells.set_clim(0, 1)
    for i, j in rods:
        ax.add_patch(Rectangle((edges[i], edges[j]), edges[i + 1] - edges[i],
                               edges[j + 1] - edges[j], fc="none", ec=SERIES[1], lw=1.4))
    frameless(ax)
    ax.set_title(title)
    colorbar(cells, ax, label)
axes[1].set_ylabel("")
fig.text(0.01, -0.02, "Orange squares: rodded assemblies.", fontsize=8.5, color=INK2)
fig.tight_layout()
