"""
External source S(t) in the three time-dependent solvers.

The source enters each step as theta*S(t + dt) + (1 - theta)*S(t), so the checks
are:

  1. Infinite medium (reflective everywhere, flat source): the flux follows the
     scalar theta recurrence exactly, in every geometry.
  2. Time order: a sinusoidal source integrated by run(source=callable) is
     first order at theta = 1 and second order at theta = 0.5.
  3. Steady state: a non-multiplying problem driven to t -> inf reproduces the
     matching FixedSource* solve; a subcritical one with delayed neutrons
     reaches q / (Sigma_r - nu Sigma_f).
  4. Structured and unstructured meshes of the same grid agree, which checks
     the cell-area weighting of the FVM source.
  5. The Python API: the source property, step/run semantics, validation.
"""

import numpy as np
import pytest

import ndiffusion as nd

from .test_nearby_unstructured import quad_mesh  # noqa: E402

V = 1000.0  # neutron speed, cm/s


def reflective():
    return nd.BoundaryCondition(A=0.0, B=1.0)


def vacuum():
    return nd.BoundaryCondition(A=1.0, B=0.0)


def one_group(nusigf=0.05):
    m = nd.Materials()
    m.n_mat, m.n_groups = 1, 1
    m.D = [1.0]
    m.removal = [0.1]
    m.scatter = [0.0]
    m.chi = [1.0]
    m.nusigf = [nusigf]
    m.velocity = [V]
    return m


def two_group_absorber():
    m = nd.Materials()
    m.n_mat, m.n_groups = 1, 2
    m.D = [1.3, 0.4]
    m.removal = [0.03, 0.08]
    m.scatter = [0.0, 0.0, 0.02, 0.0]
    m.chi = [1.0, 0.0]
    m.nusigf = [0.0, 0.0]
    m.velocity = [1.0e7, 2.2e5]
    return m


# Each factory builds an n-cell (1-D) or n x n (2-D) problem on a side of L.
def solver_1d(mats, n, L, bc, **kw):
    G = mats.n_groups
    return nd.TimeDependentSolver(mats, [0] * n, np.linspace(0, L, n + 1),
                                  nd.Geometry.Slab, [bc] * G, **kw)


def solver_2d(mats, n, L, bc, **kw):
    G = mats.n_groups
    edges = np.linspace(0, L, n + 1)
    return nd.TimeDependentSolver2D(mats, [0] * (n * n), edges, edges,
                                    nd.Geometry2D.XY, [bc] * G, [bc] * G, **kw)


def solver_un(mats, n, L, bc, **kw):
    G = mats.n_groups
    return nd.TimeDependentSolverUnstructured2D(mats, quad_mesh(n, n, L, L), [bc] * G,
                                                **kw)


FACTORIES = [solver_1d, solver_2d, solver_un]
IDS = ["1d", "2d", "unstructured"]


def cells_of(factory, n):
    return n if factory is solver_1d else n * n


# ---------------------------------------------------------------------------
# 1. Infinite medium
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("factory", FACTORIES, ids=IDS)
@pytest.mark.parametrize("theta", [1.0, 0.5])
class TestInfiniteMedium:
    """(1/v) dphi/dt = -a phi + q with a = Sigma_r - nu Sigma_f: the theta
    scheme gives phi^{n+1} = (phi^n (1/(v dt) - (1-theta) a)
    + theta q^{n+1} + (1-theta) q^n) / (1/(v dt) + theta a)."""

    def test_held_source_follows_the_recurrence(self, factory, theta):
        n, q, dt = 4, 2.0, 1e-3
        a = 0.1 - 0.05
        cells = cells_of(factory, n)
        s = factory(one_group(), n, 4.0, reflective(), epsilon=1e-14,
                    max_inner=500, theta=theta, source=np.full(cells, q))
        phi = 0.0
        for _ in range(8):
            s.step(dt)
            phi = (phi * (1 / (V * dt) - (1 - theta) * a) + q) / (1 / (V * dt) + theta * a)
            np.testing.assert_allclose(s.result().flux, phi, rtol=1e-11)

    def test_end_of_step_source_is_theta_weighted(self, factory, theta):
        n, dt = 3, 1e-3
        a = 0.1 - 0.05
        cells = cells_of(factory, n)
        s = factory(one_group(), n, 3.0, reflective(), epsilon=1e-14,
                    max_inner=500, theta=theta)
        phi, q_old = 0.0, 0.0
        for k in range(1, 6):
            q_new = 1.0 + 0.5 * k
            s.step(dt, np.full(cells, q_new))
            phi = (phi * (1 / (V * dt) - (1 - theta) * a)
                   + theta * q_new + (1 - theta) * q_old) / (1 / (V * dt) + theta * a)
            q_old = q_new
            np.testing.assert_allclose(s.result().flux, phi, rtol=1e-11)


# ---------------------------------------------------------------------------
# 2. Time order
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("theta, order", [(1.0, 1), (0.5, 2)])
def test_time_order_with_a_callable_source(theta, order):
    a, w, T = 0.1 - 0.05, 100.0, 0.05
    lam = V * a

    # phi' = -lam phi + V sin(w t), phi(0) = 0
    exact = V * (lam * np.sin(w * T) - w * np.cos(w * T) + w * np.exp(-lam * T)) \
        / (lam ** 2 + w ** 2)

    errors = []
    for n_steps in (40, 80, 160):
        s = solver_1d(one_group(), 2, 2.0, reflective(), epsilon=1e-13,
                      max_inner=200, theta=theta)
        r = s.run(T / n_steps, n_steps, source=lambda t: np.full(2, np.sin(w * t)))
        errors.append(abs(r.flux[0, 0] - exact))
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    np.testing.assert_allclose(rates, order, atol=0.1)


# ---------------------------------------------------------------------------
# 3. Steady states
# ---------------------------------------------------------------------------


def fixed_source(factory, mats, n, L, bc, q):
    G = mats.n_groups
    if factory is solver_1d:
        s = nd.FixedSourceSolver(mats, [0] * n, np.linspace(0, L, n + 1),
                                 nd.Geometry.Slab, [bc] * G, epsilon=1e-13,
                                 max_inner=1000)
    elif factory is solver_2d:
        edges = np.linspace(0, L, n + 1)
        s = nd.FixedSourceSolver2D(mats, [0] * (n * n), edges, edges, nd.Geometry2D.XY,
                                   [bc] * G, [bc] * G, epsilon=1e-13, max_inner=5000)
    else:
        s = nd.FixedSourceSolverUnstructured2D(mats, quad_mesh(n, n, L, L), [bc] * G,
                                               epsilon=1e-13, max_inner=20000)
    return s.solve(q).flux


@pytest.mark.parametrize("factory", FACTORIES, ids=IDS)
def test_long_transient_reaches_the_fixed_source_solution(factory):
    n, L = 6, 30.0
    mats = two_group_absorber()
    cells = cells_of(factory, n)
    rng = np.random.default_rng(3)
    q = rng.uniform(0.5, 2.0, size=(cells, 2))

    s = factory(mats, n, L, vacuum(), epsilon=1e-13, max_inner=5000, source=q)
    r = s.run(10.0, 20)
    np.testing.assert_allclose(r.flux, fixed_source(factory, mats, n, L, vacuum(), q),
                               rtol=1e-8)


@pytest.mark.parametrize("factory", FACTORIES, ids=IDS)
def test_subcritical_multiplication_with_delayed_neutrons(factory):
    """q / (Sigma_r - nu Sigma_f), the precursors at equilibrium with it."""
    n, q = 3, 1.5
    d = nd.DelayedNeutronData()
    d.n_precursor = 2
    d.lambda_ = [0.08, 1.2]
    d.beta = [0.002, 0.004]
    d.chi_delayed = [1.0, 1.0]

    cells = cells_of(factory, n)
    s = factory(one_group(), n, 3.0, reflective(), epsilon=1e-14, max_inner=500,
                delayed=d, source=np.full(cells, q))
    r = s.run(50.0, 40)
    phi_inf = q / (0.1 - 0.05)
    np.testing.assert_allclose(r.flux, phi_inf, rtol=1e-10)
    np.testing.assert_allclose(r.precursors, np.outer(np.ones(cells),
                               np.array(d.beta) * 0.05 * phi_inf / np.array(d.lambda_)),
                               rtol=1e-10)


# ---------------------------------------------------------------------------
# 4. Structured and unstructured agree
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("theta", [1.0, 0.5])
def test_structured_and_unstructured_agree(theta):
    """Same grid, reflective edges (where both discretizations coincide) and a
    nonuniform source: the FVM source is area-weighted, the FD one is not."""
    n, L, dt = 5, 10.0, 2e-4
    cells = n * n
    x = (np.arange(n) + 0.5) * L / n
    q = np.outer(1.0 + x, np.ones(n)).ravel()  # q[i*ny + j] varies with x

    kw = dict(epsilon=1e-13, max_inner=500, theta=theta)
    a = solver_2d(one_group(), n, L, reflective(), **kw)
    b = solver_un(one_group(), n, L, reflective(), **kw)
    for k in range(6):
        src = q * (1.0 + 0.3 * k)
        a.step(dt, src)
        b.step(dt, src)
    np.testing.assert_allclose(a.result().flux, b.result().flux, rtol=1e-10)
    assert cells == a.n_cells == b.n_cells


# ---------------------------------------------------------------------------
# 5. Python API
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("factory", FACTORIES, ids=IDS)
class TestSourceAPI:
    def test_no_source_by_default(self, factory):
        assert factory(one_group(), 3, 3.0, reflective()).source is None

    def test_constructor_and_property(self, factory):
        cells = cells_of(factory, 3)
        q = np.arange(cells, dtype=float)
        s = factory(one_group(), 3, 3.0, reflective(), source=q)
        assert s.source.shape == (cells, 1)
        np.testing.assert_array_equal(s.source[:, 0], q)

        s.source = q.reshape(cells, 1) * 2
        np.testing.assert_array_equal(s.source[:, 0], 2 * q)
        s.source = None
        assert s.source is None

    def test_step_makes_the_end_value_current(self, factory):
        cells = cells_of(factory, 3)
        s = factory(one_group(), 3, 3.0, reflective())
        s.step(1e-3, np.full(cells, 4.0))
        np.testing.assert_array_equal(s.source, 4.0)
        s.step(1e-3)  # held
        np.testing.assert_array_equal(s.source, 4.0)

    def test_zero_source_changes_nothing(self, factory):
        cells = cells_of(factory, 3)
        phi0 = np.linspace(1.0, 2.0, cells)
        a = factory(one_group(), 3, 3.0, vacuum(), initial_flux=phi0, theta=0.5)
        b = factory(one_group(), 3, 3.0, vacuum(), initial_flux=phi0, theta=0.5,
                    source=np.zeros(cells))
        a.run(1e-4, 5)
        b.run(1e-4, 5)
        np.testing.assert_array_equal(a.result().flux, b.result().flux)

    def test_run_calls_the_source_at_each_end_time(self, factory):
        cells = cells_of(factory, 2)
        s = factory(one_group(), 2, 2.0, reflective())
        seen = []

        def q(t):
            seen.append(t)
            return None if len(seen) == 3 else np.full(cells, t)

        r = s.run(0.25, 4, source=q)
        np.testing.assert_allclose(seen, [0.25, 0.5, 0.75, 1.0])
        assert r.steps == 4
        np.testing.assert_array_equal(s.source, 1.0)

    def test_run_with_an_array_matches_steps(self, factory):
        cells = cells_of(factory, 2)
        q = np.full(cells, 3.0)
        a = factory(one_group(), 2, 2.0, reflective(), theta=0.5)
        b = factory(one_group(), 2, 2.0, reflective(), theta=0.5)
        a.run(1e-3, 3, source=q)
        for _ in range(3):
            b.step(1e-3, q)
        np.testing.assert_array_equal(a.result().flux, b.result().flux)

    @pytest.mark.parametrize("bad, match", [
        (lambda c: np.zeros(c + 1), "n_cells"),
        (lambda c: np.zeros((1, c)), "flat or shaped"),
        (lambda c: np.r_[np.nan, np.zeros(c - 1)], "finite"),
    ])
    def test_invalid_source_is_rejected(self, factory, bad, match):
        cells = cells_of(factory, 2)
        s = factory(one_group(), 2, 2.0, reflective())
        with pytest.raises(ValueError, match=match):
            s.step(1e-3, bad(cells))
        with pytest.raises(ValueError, match=match):
            s.source = bad(cells)
        with pytest.raises(ValueError, match=match):
            factory(one_group(), 2, 2.0, reflective(), source=bad(cells))
        assert s.steps == 0 and s.source is None
