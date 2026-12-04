"""
Within-group CG in the 2-D fixed-source and time-dependent solvers.

CG replaces only the spatial solve inside the same block Gauss-Seidel sweep over
the groups, so on a converged problem it must reproduce the Gauss-Seidel / SOR
answer. Each comparison runs the sweep solver to a tight tolerance as the
reference. The last tests pin down the reason for CG: the sweep-to-sweep change
that stops the point and line sweeps can be small long before the flux has
converged, while a converged within-group CG solve leaves only the group
coupling to resolve.
"""

import numpy as np
import pytest

import ndiffusion as nd

from .test_nearby_unstructured import quad_mesh, triangle_mesh  # noqa: E402

VAC = nd.BoundaryCondition(A=1.0, B=0.0)


def two_group(upscatter=0.0, nusigf=(0.004602, 0.1091)):
    m = nd.Materials()
    m.n_mat, m.n_groups = 1, 2
    m.D = [1.255, 0.211]
    m.removal = [0.00836, 0.1003]
    m.scatter = [0.0, upscatter, 0.02533, 0.0]
    m.chi = [1.0, 0.0]
    m.nusigf = list(nusigf)
    m.velocity = [2.2e7, 2.2e5]
    return m


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def structured_fs(mats, n, L, **kw):
    e = np.linspace(0.0, L, n + 1)
    return nd.FixedSourceSolver2D(mats, [0] * (n * n), e, e, nd.Geometry2D.XY,
                                  [VAC] * 2, [VAC] * 2, **kw)


def source(n_cells):
    rng = np.random.default_rng(7)
    return rng.uniform(0.5, 1.5, size=(n_cells, 2))


# ---------------------------------------------------------------------------
# Fixed source
# ---------------------------------------------------------------------------


class TestFixedSourceStructured:
    @pytest.mark.parametrize("upscatter", [0.0, 1e-3])
    def test_matches_gauss_seidel(self, upscatter):
        n = 24
        q = source(n * n)
        m = two_group(upscatter)
        gs = structured_fs(m, n, 60.0, epsilon=1e-13, max_inner=100000).solve(q)
        cg = structured_fs(m, n, 60.0, use_cg=True).solve(q)
        assert cg.converged
        assert rel(cg.flux, gs.flux) < 1e-9

    def test_downscatter_needs_two_sweeps(self):
        """Exact group solves leave nothing for a second sweep to change."""
        n = 16
        r = structured_fs(two_group(), n, 60.0, use_cg=True).solve(source(n * n))
        assert r.converged
        assert r.iterations == 2
        assert r.residual == 0.0

    def test_rz(self):
        n = 16
        m = two_group()
        e = np.linspace(0.0, 50.0, n + 1)
        q = source(n * n)

        def solve(**kw):
            return nd.FixedSourceSolver2D(m, [0] * (n * n), e, e, nd.Geometry2D.RZ,
                                          [VAC] * 2, [VAC] * 2, **kw).solve(q).flux

        assert rel(solve(use_cg=True), solve(epsilon=1e-13, max_inner=100000)) < 1e-9


class TestFixedSourceUnstructured:
    @pytest.mark.parametrize("mesh_fn", [quad_mesh, triangle_mesh], ids=["quad", "tri"])
    def test_matches_sor(self, mesh_fn):
        mesh = mesh_fn(14, 14, 60.0, 60.0)
        nc = len(mesh.cell_offsets) - 1
        q = source(nc)
        m = two_group(1e-3)
        sor = nd.FixedSourceSolverUnstructured2D(m, mesh, [VAC] * 2, epsilon=1e-13,
                                                 max_inner=100000, omega=1.7).solve(q)
        cg = nd.FixedSourceSolverUnstructured2D(m, mesh, [VAC] * 2,
                                                use_cg=True).solve(q)
        assert cg.converged
        assert rel(cg.flux, sor.flux) < 1e-8

    def test_omega_is_ignored_by_cg(self):
        mesh = triangle_mesh(10, 10, 60.0, 60.0)
        q = source(len(mesh.cell_offsets) - 1)
        a = nd.FixedSourceSolverUnstructured2D(two_group(), mesh, [VAC] * 2,
                                               use_cg=True).solve(q)
        b = nd.FixedSourceSolverUnstructured2D(two_group(), mesh, [VAC] * 2,
                                               omega=1.95, use_cg=True).solve(q)
        np.testing.assert_array_equal(a.flux, b.flux)


def test_cg_fixed_source_is_converged_where_the_sweep_only_looks_it():
    """At a default epsilon the line sweep stops on a small change with the
    flux still well off; CG's answer is the converged one."""
    n = 80
    q = np.ones((n * n, 2))
    m = two_group(1e-3)
    ref = structured_fs(m, n, 80.0, epsilon=1e-12, use_cg=True).solve(q).flux
    cg = structured_fs(m, n, 80.0, use_cg=True).solve(q)
    gs = structured_fs(m, n, 80.0, max_inner=100000).solve(q)
    assert cg.converged and gs.converged
    assert rel(cg.flux, ref) < 1e-9
    assert rel(gs.flux, ref) > 1e-7


# ---------------------------------------------------------------------------
# Time dependent
# ---------------------------------------------------------------------------


def transient(kind, use_cg, epsilon, max_inner, n=12, theta=1.0, with_source=False):
    m = two_group()
    delayed = nd.make_delayed_data(nd.DELAYED_U235_6GROUP, G=2, n_mat=1, chi=[1.0, 0.0])
    L = 100.0
    if kind == "structured":
        e = np.linspace(0.0, L, n + 1)
        k = nd.KEigenSolver2D(m, [0] * (n * n), e, e, nd.Geometry2D.XY, [VAC] * 2,
                              [VAC] * 2, epsilon=1e-11, use_cg=True).solve()
        crit = nd.scale_to_critical(m, k.keff)
        nc = n * n
        s = nd.TimeDependentSolver2D(crit, [0] * nc, e, e, nd.Geometry2D.XY, [VAC] * 2,
                                     [VAC] * 2, initial_flux=k.flux, epsilon=epsilon,
                                     max_inner=max_inner, delayed=delayed, theta=theta,
                                     use_cg=use_cg)
    else:
        mesh = (quad_mesh if kind == "quad" else triangle_mesh)(n, n, L, L)
        k = nd.KEigenSolverUnstructured2D(m, mesh, [VAC] * 2, epsilon=1e-11,
                                          use_cg=True).solve()
        crit = nd.scale_to_critical(m, k.keff)
        nc = len(mesh.cell_offsets) - 1
        s = nd.TimeDependentSolverUnstructured2D(crit, mesh, [VAC] * 2,
                                                 initial_flux=k.flux, epsilon=epsilon,
                                                 max_inner=max_inner, delayed=delayed,
                                                 theta=theta, use_cg=use_cg)
    s.update_materials(nd.scale_to_critical(m, k.keff / 1.002))
    if with_source:
        s.source = source(nc) * 1e-3
    return s


@pytest.mark.parametrize("kind", ["structured", "quad", "tri"])
@pytest.mark.parametrize("theta, with_source", [(1.0, False), (0.5, True)])
def test_transient_matches_gauss_seidel(kind, theta, with_source):
    ref = transient(kind, False, 1e-13, 200000, theta=theta, with_source=with_source)
    cg = transient(kind, True, 1e-10, 200, theta=theta, with_source=with_source)
    for dt in (1e-3, 1e-1, 1.0):
        ref.run(dt, 3)
        cg.run(dt, 3)
    r = cg.result()
    assert r.converged
    assert rel(r.flux, ref.result().flux) < 1e-7
    np.testing.assert_allclose(r.precursors, ref.result().precursors, rtol=1e-7)


@pytest.mark.parametrize("kind", ["structured", "quad"])
def test_cg_transient_is_converged_at_the_default_epsilon(kind):
    ref = transient(kind, True, 1e-12, 2000, n=30)
    cg = transient(kind, True, 1e-6, 50, n=30)
    for s in (ref, cg):
        s.run(1e-4, 10)
    assert cg.result().converged
    assert rel(cg.result().flux, ref.result().flux) < 1e-7
