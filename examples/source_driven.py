"""
A source-driven subcritical sphere
==================================

The sphere from the kinetics example made subcritical, with six-group delayed
neutrons, and driven by an external source instead of a reactivity change.
From zero flux, a source switched on at t = 0 brings the power up to the level
the multiplication can sustain; a short source pulse on top of that steady state
then shows how long the system takes to forget it.

Run after installing the package::

    pip install .
    python examples/source_driven.py
"""

import matplotlib.pyplot as plt
import numpy as np

import ndiffusion as nd

CELLS = 60
EDGES = np.linspace(0.0, 100.0, CELLS + 1)
MEDIUM_MAP = [0] * CELLS
BC = [nd.BoundaryCondition(A=1.0, B=0.0)]  # zero flux at the outer face


def core(nusigf=0.1570):
    m = nd.Materials()
    m.n_mat = 1
    m.n_groups = 1
    m.D = [3.850204978408833]
    m.removal = [0.1532]
    m.scatter = [0.0]
    m.chi = [1.0]
    m.nusigf = [nusigf]
    m.velocity = [2.2e5]  # thermal neutron speed, cm/s
    return m


def transient(source=None, initial_flux=None, theta=1.0):
    kwargs = {} if initial_flux is None else {"initial_flux": initial_flux}
    return nd.TimeDependentSolver(
        mats=mats, medium_map=MEDIUM_MAP, edges_x=EDGES,
        geom=nd.Geometry.Sphere, bc=BC, delayed=delayed, source=source,
        epsilon=1e-10, max_inner=2000, theta=theta, **kwargs,
    )


def power(solver):
    return float(np.sum(solver.result().flux))


# %%
# A subcritical assembly
# ----------------------
# The critical sphere with ``nusigf`` cut by 3%.  Unlike the kinetics example
# nothing is scaled to critical: without a source the flux would die away, and
# with one it settles where the source balances the net loss.

mats = core(nusigf=0.97 * 0.1570)
keff = nd.KEigenSolver(mats, MEDIUM_MAP, EDGES, nd.Geometry.Sphere, BC,
                       epsilon=1e-10, max_outer=2000).solve().keff
delayed = nd.make_delayed_data(nd.DELAYED_U235_6GROUP, G=1, n_mat=1, chi=[1.0])
beta = float(np.sum(delayed.beta))
print(f"keff = {keff:.5f}, reactivity = {(keff - 1) / keff / beta:.2f} dollars")

# %%
# Startup
# -------
# A uniform source, per unit volume like the fixed-source solvers', given to
# the constructor: a step change at t = 0, held until it is changed.  The flux
# and the precursors both start at zero.
#
# The steady level is where the run is heading.  With ``theta = 1`` a single
# very long step solves the steady equations, since ``1/(v dt)`` vanishes and
# the precursors reach equilibrium within the step.

q = np.ones((CELLS, 1))

steady = transient(source=q)
steady.step(1e6)
p_inf = power(steady)

solver = transient(source=q)
times, powers = [0.0], [0.0]
for dt, n in ((1e-4, 100), (1e-2, 99), (1.0, 120)):
    for _ in range(n):
        solver.step(dt)
        times.append(solver.time)
        powers.append(power(solver) / p_inf)
times, powers = np.array(times), np.array(powers)
print(f"power after {times[-1]:.0f} s: {powers[-1]:.4f} of the steady level")

# %%
# The prompt neutrons bring the power to about :math:`-\rho / (\beta - \rho)`
# of the steady level within milliseconds - the multiplication with the delayed
# fraction missing.  The rest waits on the precursors, whose longest-lived
# group has a mean life of about 80 s.

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.semilogx(times[1:], powers[1:])
rho = (keff - 1) / keff
ax.axhline(-rho / (beta - rho), color="0.6", ls="--", lw=1,
           label=r"prompt jump, $-\rho/(\beta-\rho)$")
ax.set_xlabel("time (s)")
ax.set_ylabel("power / steady level")
ax.set_ylim(0.0, 1.05)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()

# %%
# A source pulse
# --------------
# Starting from that steady state, a Gaussian pulse of ten times the source,
# 10 ms wide, centered at 50 ms.  A source passed to ``step`` is its value at
# the end of the step, and at ``theta = 0.5`` the step weights it against the
# value at the start, which integrates a smoothly varying source to second
# order.  ``run(dt, n_steps, source=pulsed)`` does the same loop given the
# function itself; it is written out here to record the power after each step.


def pulsed(t):
    return q * (1.0 + 10.0 * np.exp(-(((t - 0.05) / 0.01) ** 2)))


pulse = {}
for theta, dt in ((1.0, 2e-3), (0.5, 2e-3), (0.5, 1e-4)):
    s = transient(source=q, initial_flux=steady.result().flux, theta=theta)
    t, p = [0.0], [1.0]
    for _ in range(round(0.2 / dt)):
        s.step(dt, pulsed(s.time + dt))
        t.append(s.time)
        p.append(power(s) / p_inf)
    pulse[(theta, dt)] = (np.array(t), np.array(p))

ref_t, ref_p = pulse.pop((0.5, 1e-4))
for (theta, dt), (t, p) in pulse.items():
    err = np.max(np.abs(p - np.interp(t, ref_t, ref_p)))
    print(f"theta = {theta}, dt = {dt:.0e}: peak {p.max():.3f}, "
          f"largest error {err:.1e}")
print(f"power 150 ms after the peak: {ref_p[-1]:.4f} of the steady level")

# %%
# The power follows the pulse up, to just under the prompt estimate
# :math:`1 + 10\,\rho / (\rho - \beta)`, and back down on the prompt
# timescale, leaving the power about 1% high from the precursors the pulse
# created.  At the same 2 ms step the Crank-Nicolson error is more than ten
# times smaller than backward Euler's, which smears the pulse and clips its
# peak.

fig, (ax, ax_err) = plt.subplots(2, 1, figsize=(6, 5), sharex=True,
                                 gridspec_kw={"height_ratios": (2, 1)})
ax.plot(ref_t * 1e3, ref_p, color="0.6", lw=3, label=r"$\theta$ = 0.5, 0.1 ms")
for (theta, dt), (t, p) in pulse.items():
    label = rf"$\theta$ = {theta}, {dt * 1e3:.0f} ms"
    ax.plot(t * 1e3, p, ".-", ms=3, lw=1, label=label)
    ax_err.plot(t * 1e3, p - np.interp(t, ref_t, ref_p), lw=1, label=label)
ax.set_ylabel("power / steady level")
ax.legend(frameon=False)
ax_err.axhline(0.0, color="0.6", lw=1)
ax_err.set_xlabel("time (ms)")
ax_err.set_ylabel("error")
fig.tight_layout()

plt.show()
