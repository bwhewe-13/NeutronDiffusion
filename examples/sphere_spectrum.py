"""
A 618-group spectrum
====================

Nothing in the solvers is specific to two groups.  This example runs a 1-D
sphere with 618 energy groups, a layered plutonium core inside a polyethylene
(HDPE) reflector, and looks at how the neutron spectrum changes with radius.

The cross sections are fission-matrix libraries in ``data/``, loaded with
:func:`ndiffusion.make_materials`.  The layers are the ``plutonium_mix_03``
case of ``data/problem_setup.json``, read as thicknesses from the center out:
3.5 cm of Pu-240, 1.5 cm of Pu-239 and 5 cm of HDPE.

The ``data/`` libraries are not part of the repository, and the 618-group
solve takes about six minutes, so this example is not run when the
documentation is built.  The figure is pre-rendered with::

    python examples/sphere_spectrum.py --plot docs/_static/gallery/sphere_spectrum.png

``--groups 70`` (or 12) uses the coarser libraries and runs in seconds.

.. image:: /_static/gallery/sphere_spectrum.png
   :alt: Flux per unit lethargy against radius and energy in a Pu / HDPE sphere
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from _plotting import FLUX, INK2, SERIES, colorbar, use_style
from matplotlib.colors import LogNorm

import ndiffusion as nd

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
parser.add_argument("--groups", type=int, default=618, choices=[12, 70, 618])
parser.add_argument("--data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   os.pardir, "data"))
parser.add_argument("--plot", default=None, help="save the figure to this path")
args = parser.parse_args()
use_style()

# %%
# Materials and mesh
# ------------------
# Every library carries a ``(G, G)`` nu-fission matrix and no ``chi``, which
# puts the solver in fission-matrix mode.  The group edges run from 20 MeV
# down to 1e-5 eV.

LAYERS = [("Pu_240", 3.5), ("Pu_239", 1.5), ("HDPE", 5.0)]     # center outward, cm
G = args.groups

data = [dict(np.load(os.path.join(args.data, f"{name}_{G}G.npz"))) for name, _ in LAYERS]
energy_edges = data[0]["group_edges"] * 1.0e6                   # MeV -> eV, descending
mats = nd.make_materials(data, G)

radius = sum(width for _, width in LAYERS)
edges = np.linspace(0.0, radius, int(round(radius / 0.05)) + 1)
medium_map = nd.make_medium_map([(m, width) for m, (_, width) in enumerate(LAYERS)],
                                edges=edges)

# %%
# Solve
# -----
# Marshak vacuum outside, using the reflector's diffusion coefficients; the
# center of a sphere is reflective by construction.  Thermal upscatter in the
# polyethylene couples the low groups, which is what makes this solve slow.

D_reflector = np.asarray(mats.D).reshape(len(LAYERS), G)[-1]
bc = nd.boundary_conditions(D_reflector, alpha=0.0)
result = nd.KEigenSolver(mats, medium_map, edges, nd.Geometry.Sphere, bc,
                         epsilon=1e-7, max_outer=500, max_inner=1000).solve()
print(f"{G} groups: keff = {result.keff:.5f}")

# %%
# Flux per unit lethargy
# ----------------------
# Dividing each group flux by its lethargy width ``ln(E_high / E_low)`` removes
# the group structure from the picture, so a spectrum plotted on a log energy
# axis is a fair comparison of where the neutrons are.

lethargy = np.log(energy_edges[:-1] / energy_edges[1:])
phi_u = result.flux / lethargy
phi_u /= phi_u.max()
r = 0.5 * (edges[:-1] + edges[1:])

# %%
# The spectrum against radius
# ---------------------------
# In the metal the spectrum is hard: fission neutrons around 1 MeV, nothing
# thermal, and the resonances of the plutonium cut stripes below a few keV.
# Inside the polyethylene the neutrons slow down to a Maxwellian peak near
# 2kT = 0.05 eV.  Those thermal neutrons barely get back into the core, since
# the thermal band ends sharply at the Pu-239 surface.

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})

ax = axes[0]
image = ax.pcolormesh(edges, energy_edges[::-1], phi_u[:, ::-1].T, cmap=FLUX,
                      norm=LogNorm(vmin=1e-4, vmax=1), shading="flat", rasterized=True)
ax.set_yscale("log")
ax.set_ylim(1e-3, 2e7)
position = 0.0
for name, width in LAYERS:
    ax.text(position + width / 2, 1.0, name.replace("_", "-"), ha="center", va="bottom",
            fontsize=8.5, color=INK2, transform=ax.get_xaxis_transform())
    position += width
    if position < radius:
        ax.axvline(position, color="white", lw=1.0)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.set_xlabel("radius (cm)")
ax.set_ylabel("energy (eV)")
ax.set_title(f"{G}-group flux per unit lethargy, keff = {result.keff:.4f}", pad=18)
colorbar(image, ax, "normalized flux per lethargy")

ax = axes[1]
energy = np.sqrt(energy_edges[:-1] * energy_edges[1:])
for (label, at), color in zip([("Pu-240 core", 1.0), ("Pu-239 shell", 4.25),
                               ("HDPE reflector", 8.0)], SERIES):
    i = int(np.argmin(np.abs(r - at)))
    ax.step(energy, phi_u[i] / phi_u[i].max(), where="mid", color=color, lw=1.4,
            label=f"{label} (r = {at:g} cm)")
ax.set_xscale("log")
ax.set_xlim(1e-3, 2e7)
ax.set_ylim(0, 1.05)
ax.grid(axis="y")
ax.set_xlabel("energy (eV)")
ax.set_ylabel("flux per lethargy (peak = 1)")
ax.set_title("Spectrum at three radii", pad=18)
ax.annotate("thermal peak", (0.06, 0.85), xytext=(1.5, 0.95), fontsize=8.5, color=INK2,
            arrowprops=dict(arrowstyle="-", color="#c2c2c2", lw=0.8))
ax.legend(loc="center", bbox_to_anchor=(0.53, 0.55), fontsize=8.5)
fig.tight_layout()

if args.plot:
    fig.savefig(args.plot, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"figure saved to {args.plot}")
else:
    plt.show()
