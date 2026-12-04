"""
TWIGL seed-blanket transient
============================

TWIGL is the classic two-dimensional, two-group kinetics benchmark: a quarter
core of seed and blanket fuel with one group of delayed neutrons.  The thermal
absorption of the central seed region drops by 0.0035 cm^-1, either all at
once (the *step*) or linearly over 0.2 s (the *ramp*), and the power is
followed for half a second.

The steady state comes from :class:`ndiffusion.KEigenSolver2D`.  The transient
runs on :class:`ndiffusion.TimeDependentSolver2D`, with the perturbation applied
through ``update_materials``.  The reference is the POLCA-T solution tabulated
in J. Kotchoubey, *POLCA-T Neutron Kinetics Model Benchmarking*, MSc thesis,
KTH (2015).
"""

import matplotlib.pyplot as plt
import numpy as np
from _plotting import FLUX, INK2, NEUTRAL, SERIES, colorbar, frameless, plot_grid, use_style
from matplotlib.patches import Rectangle

import ndiffusion as nd

use_style()

# %%
# Geometry and cross sections
# ---------------------------
# The 80 cm quarter core is split 24 / 32 / 24 cm each way.  The central
# 32 cm square is seed region 1, the one that is perturbed.  The two arms
# beside it are seed region 2, with identical cross sections, and everything
# else is blanket.  The reflective edges are x = 0 and y = 0 (the solver's
# default low edges) and the outer edges have zero flux.

seed, blanket = nd.materials.TWIGL.rows
ROWS = [seed, seed, blanket]          # region 1 (perturbed), region 2, blanket
VELOCITY = [1.0e7, 2.0e5]             # cm/s
SIGMA_A2_STEP = 0.0035

H = 2.0
edges = np.linspace(0.0, 80.0, int(round(80.0 / H)) + 1)
centers = 0.5 * (edges[:-1] + edges[1:])


def region(x, y):
    if 24 < x < 56 and 24 < y < 56:
        return 0
    if (x < 24 and 24 < y < 56) or (24 < x < 56 and y < 24):
        return 1
    return 2


medium_map = [region(x, y) for x in centers for y in centers]    # y fastest
zero = [nd.BoundaryCondition(A=1.0, B=0.0)] * 2

# %%
# Steady state
# ------------
# ``scale_to_critical`` divides nu-fission by keff, so the eigenvector is an
# exact steady state of the time-dependent equations.  Without it the
# unperturbed core would drift from the first step.

steady = nd.KEigenSolver2D(nd.materials.two_group(ROWS), medium_map, edges, edges,
                           nd.Geometry2D.XY, zero, zero, epsilon=1e-10,
                           max_outer=2000).solve()
print(f"keff = {steady.keff:.5f}")


def materials(drop):
    """Critical materials with region 1's thermal absorption lowered by *drop*."""
    rows = [list(r) for r in ROWS]
    rows[0][3] -= drop
    mats = nd.scale_to_critical(nd.materials.two_group(rows), steady.keff)
    mats.velocity = VELOCITY
    return mats


delayed = nd.make_delayed_data({"Beta": [0.0075], "Lambda": [0.08]}, G=2, n_mat=3,
                               chi=[1.0, 0.0])
nusigf = np.asarray(materials(0.0).nusigf).reshape(3, 2)[np.asarray(medium_map)]


def power(flux):
    return float((nusigf * np.asarray(flux)).sum())

# %%
# The transients
# --------------
# Crank-Nicolson (``theta = 0.5``) with a 5 ms step.  For the step the
# materials change once, before the first step.  For the ramp they are updated
# every step until 0.2 s, evaluated at the middle of the step, where
# Crank-Nicolson is centered.  Taking them at the end of the step instead runs
# the ramp half a step ahead, and the power comes out about 1% high while the
# insertion is under way.


DT, T_END = 0.005, 0.5
traces, final_flux = {}, {}
for case in ("step", "ramp"):
    solver = nd.TimeDependentSolver2D(materials(0.0), medium_map, edges, edges,
                                      nd.Geometry2D.XY, zero, zero, initial_flux=steady.flux,
                                      epsilon=1e-8, max_inner=3000, delayed=delayed, theta=0.5)
    p0 = power(steady.flux)
    times, powers = [0.0], [1.0]
    for n in range(int(round(T_END / DT))):
        t = (n + 1) * DT
        fraction = 1.0 if case == "step" else min((t - 0.5 * DT) / 0.2, 1.0)
        solver.update_materials(materials(SIGMA_A2_STEP * fraction))
        solver.step(DT)
        times.append(t)
        powers.append(power(solver.result().flux) / p0)
    traces[case] = (np.array(times), np.array(powers))
    final_flux[case] = np.asarray(solver.result().flux)

# POLCA-T reference, relative power at t = 0.1 ... 0.5 s (Kotchoubey 2015).
REFERENCE_T = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
REFERENCE = {"step": np.array([2.061, 2.080, 2.097, 2.114, 2.132]),
             "ramp": np.array([1.308, 1.961, 2.076, 2.093, 2.111])}

print("   t      step   (ref)     ramp   (ref)")
for k, t in enumerate(REFERENCE_T):
    row = [f"{t:4.1f} s"]
    for case in ("step", "ramp"):
        times, powers = traces[case]
        row.append(f"{np.interp(t, times, powers):.4f} ({REFERENCE[case][k]:.3f})")
    print("  ".join(row))

# %%
# Power and the flux tilt
# -----------------------
# The prompt jump takes the step case to about twice the initial power within
# a few tens of milliseconds; delayed neutrons then carry the slow rise.  The
# ramp catches up once the insertion is complete.  The right panel shows that
# the rise is not uniform: the thermal flux grows most in the perturbed square,
# a spatial effect that point kinetics cannot represent.

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})

ax = axes[0]
ax.axvspan(0, 0.2, color=NEUTRAL, lw=0, zorder=0)
ax.text(0.1, 0.98, "ramp window", ha="center", va="top", fontsize=8, color=INK2,
        transform=ax.get_xaxis_transform())
for (case, (times, powers)), color in zip(traces.items(), SERIES):
    ax.plot(times, powers, color=color, lw=2, label=f"{case} (ndiffusion)")
    ax.plot(REFERENCE_T, REFERENCE[case], "o", ms=8, mfc="white", mec=color, mew=1.6,
            label=f"{case} (POLCA-T)")
ax.grid(axis="y")
ax.set_xlim(0, T_END)
ax.set_ylim(0.9, 2.25)
ax.set_xlabel("time (s)")
ax.set_ylabel("relative power")
ax.legend(loc="lower right", ncol=2, fontsize=8.5)
ax.set_title(f"TWIGL: Σa2 in seed 1 drops {SIGMA_A2_STEP} cm⁻¹")

ax = axes[1]
ratio = final_flux["step"][:, 1] / np.asarray(steady.flux)[:, 1]
image = plot_grid(ax, edges, edges, ratio, cmap=FLUX)
ax.add_patch(Rectangle((24, 24), 32, 32, fc="none", ec=SERIES[1], lw=1.4))
colorbar(image, ax, "φ2(0.5 s) / φ2(0)")
frameless(ax)
ax.set_title("Flux tilt after the step")
ax.text(0, -0.17, "Orange: perturbed seed region 1.", transform=ax.transAxes,
        fontsize=8.5, color=INK2)
fig.tight_layout()
