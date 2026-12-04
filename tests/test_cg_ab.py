"""
A/B regression for the Option B prototype: matrix-free Jacobi-preconditioned CG
as the within-group inner solver, versus the default Gauss-Seidel.

The CG path is a drop-in replacement for the spatial inner solve inside the same
power iteration, so for a *converged* problem it must reproduce the GS keff and
flux shape to tight tolerance. These tests:

  1. Assert GS and CG agree (structured + unstructured, 1- and 2-group).
  2. Assert CG keff is stable under mesh refinement with default settings
     (the property the O(n^2) GS sweep struggles with - see solver_2d.hpp).

The inner solver is selected per-instance with `set_use_cg(True/False)`; the
default (and the existing suite) is unaffected. It can also be forced globally
with the NDIFFUSION_KEIG_CG environment variable.
"""

import warnings

import numpy as np
import pytest

import ndiffusion as nd

# ---------------------------------------------------------------------------
# Helpers (kept self-contained; mirror tests/test_2d_k_eigenvalue.py)
# ---------------------------------------------------------------------------


def linspace(a, b, n):
    return list(np.linspace(a, b, n))


def vacuum():
    return nd.BoundaryCondition(A=1.0, B=0.0)


def reflective():
    return nd.BoundaryCondition(A=0.0, B=1.0)


def one_group_mat():
    m = nd.Materials()
    m.n_mat, m.n_groups = 1, 1
    m.D = [3.850204978408833]
    m.removal = [0.1532]
    m.scatter = [0.0]
    m.chi = [1.0]
    m.nusigf = [0.1570]
    m.velocity = [2.2e5]
    return m


def two_group_mat():
    m = nd.Materials()
    m.n_mat, m.n_groups = 1, 2
    m.D = [1.255, 0.211]
    m.removal = [0.00836, 0.1003]
    m.scatter = [0.0, 0.02533,
                 0.0, 0.0]
    m.chi = [1.0, 0.0]
    m.nusigf = [0.004602, 0.1091]
    m.velocity = [2.2e7, 2.2e5]
    return m


def make_quad_mesh(nx, ny, Lx, Ly, bc_tag_top=0, bc_tag_right=0):
    dx, dy = Lx / nx, Ly / ny
    vx, vy = [], []
    for i in range(nx + 1):
        for j in range(ny + 1):
            vx.append(i * dx)
            vy.append(j * dy)

    def vid(i, j):
        return i * (ny + 1) + j

    cell_vertices, cell_offsets, mat_ids = [], [0], []
    for i in range(nx):
        for j in range(ny):
            cell_vertices += [vid(i, j), vid(i + 1, j),
                              vid(i + 1, j + 1), vid(i, j + 1)]
            cell_offsets.append(len(cell_vertices))
            mat_ids.append(0)

    bv0, bv1, btag = [], [], []
    for i in range(nx):
        bv0.append(vid(i, 0)); bv1.append(vid(i + 1, 0)); btag.append(0)
    for j in range(ny):
        bv0.append(vid(nx, j)); bv1.append(vid(nx, j + 1)); btag.append(bc_tag_right)
    for i in range(nx - 1, -1, -1):
        bv0.append(vid(i + 1, ny)); bv1.append(vid(i, ny)); btag.append(bc_tag_top)
    for j in range(ny - 1, -1, -1):
        bv0.append(vid(0, j + 1)); bv1.append(vid(0, j)); btag.append(0)

    mesh = nd.UnstructuredMesh2D()
    mesh.vx, mesh.vy = vx, vy
    mesh.cell_vertices, mesh.cell_offsets = cell_vertices, cell_offsets
    mesh.material_id = mat_ids
    mesh.bface_v0, mesh.bface_v1, mesh.bface_bc_tag = bv0, bv1, btag
    return mesh


def flux_cosine(a, b):
    """|cos| between two flux vectors - 1.0 when they match up to sign/scale."""
    a, b = np.asarray(a), np.asarray(b)
    return abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))


# ---------------------------------------------------------------------------
# Structured A/B
# ---------------------------------------------------------------------------


def _structured(mats, nx, ny, R, bc_x, bc_y, use_cg):
    s = nd.KEigenSolver2D(
        mats=mats,
        medium_map=[0] * (nx * ny),
        edges_x=linspace(0.0, R, nx + 1),
        edges_y=linspace(0.0, R, ny + 1),
        geom=nd.Geometry2D.XY,
        bc_x=bc_x, bc_y=bc_y,
        epsilon=1e-10, verbose=False,
    )
    s.set_use_cg(use_cg)
    return s.solve()


class TestStructuredAB:
    def test_one_group_agrees(self):
        m = one_group_mat()
        gs = _structured(m, 24, 24, 60.0, [vacuum()], [vacuum()], False)
        cg = _structured(m, 24, 24, 60.0, [vacuum()], [vacuum()], True)
        assert abs(gs.keff - cg.keff) < 1e-7, (gs.keff, cg.keff)
        assert flux_cosine(gs.flux, cg.flux) > 1 - 1e-8

    def test_two_group_agrees(self):
        m = two_group_mat()
        gs = _structured(m, 20, 20, 80.0, [vacuum()] * 2, [vacuum()] * 2, False)
        cg = _structured(m, 20, 20, 80.0, [vacuum()] * 2, [vacuum()] * 2, True)
        assert abs(gs.keff - cg.keff) < 1e-7, (gs.keff, cg.keff)
        assert flux_cosine(gs.flux, cg.flux) > 1 - 1e-8

    def test_refinement_stable(self):
        """CG keff stays put as the mesh is refined (default settings)."""
        m = two_group_mat()
        keffs = [
            _structured(m, n, n, 80.0, [vacuum()] * 2, [vacuum()] * 2, True).keff
            for n in (20, 40, 80)
        ]
        assert max(keffs) - min(keffs) < 5e-4, keffs


# ---------------------------------------------------------------------------
# Unstructured A/B
# ---------------------------------------------------------------------------


def skew(mesh, L, amount):
    """Displace the interior vertices of a quad mesh smoothly, so the centroid
    lines are no longer normal to the faces and the deferred non-orthogonal
    correction is active."""
    vx, vy = np.asarray(mesh.vx), np.asarray(mesh.vy)
    inside = (vx > 0) & (vx < L) & (vy > 0) & (vy < L)
    h = L / np.sqrt(len(mesh.cell_offsets) - 1)
    vx = vx + inside * amount * h * np.sin(2 * np.pi * vy / L)
    vy = vy + inside * amount * h * np.sin(2 * np.pi * vx / L)
    mesh.vx, mesh.vy = vx, vy
    return mesh


def _unstructured(mats, nx, ny, L, use_cg, skew_amount=0.0):
    mesh = make_quad_mesh(nx, ny, L, L, bc_tag_top=0, bc_tag_right=0)
    if skew_amount:
        mesh = skew(mesh, L, skew_amount)
    bc = [vacuum() for _ in range(mats.n_groups)]
    s = nd.KEigenSolverUnstructured2D(
        mats=mats, mesh=mesh, bc=bc, epsilon=1e-10, verbose=False,
    )
    s.set_use_cg(use_cg)
    return s.solve()


class TestUnstructuredAB:
    def test_one_group_agrees(self):
        m = one_group_mat()
        gs = _unstructured(m, 16, 16, 60.0, False)
        cg = _unstructured(m, 16, 16, 60.0, True)
        assert abs(gs.keff - cg.keff) < 1e-7, (gs.keff, cg.keff)
        assert flux_cosine(gs.flux, cg.flux) > 1 - 1e-8

    def test_two_group_agrees(self):
        m = two_group_mat()
        gs = _unstructured(m, 14, 14, 80.0, False)
        cg = _unstructured(m, 14, 14, 80.0, True)
        assert abs(gs.keff - cg.keff) < 1e-7, (gs.keff, cg.keff)
        assert flux_cosine(gs.flux, cg.flux) > 1 - 1e-8

    def test_skewed_mesh_agrees(self):
        """On a non-orthogonal mesh the CG path loosens its tolerance while the
        deferred correction settles; it must still land on the GS answer."""
        for m, n in ((one_group_mat(), 16), (two_group_mat(), 14)):
            gs = _unstructured(m, n, n, 60.0, False, skew_amount=0.3)
            cg = _unstructured(m, n, n, 60.0, True, skew_amount=0.3)
            assert abs(gs.keff - cg.keff) < 1e-7, (gs.keff, cg.keff)
            assert flux_cosine(gs.flux, cg.flux) > 1 - 1e-8


# ---------------------------------------------------------------------------
# Tolerance below round-off
# ---------------------------------------------------------------------------


def _inner_warnings(solver):
    """Run a solve that is capped on purpose; return only the inner-cap warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver.solve()
    return [str(w.message) for w in caught if "inner solve" in str(w.message)]


class TestRoundOffFloor:
    """An epsilon below what round-off allows must not make every outer
    iteration churn through all max_inner sweeps, with either inner solver:
    the sweep loop stops once its change stops shrinking.  max_inner is set
    well past what Gauss-Seidel needs to reach round-off, and the outer cap
    still warns, as it should."""

    MAX_INNER = 5000

    @pytest.mark.parametrize("use_cg", [False, True])
    def test_structured(self, use_cg):
        m = two_group_mat()
        s = nd.KEigenSolver2D(
            mats=m, medium_map=[0] * 400,
            edges_x=linspace(0.0, 80.0, 21), edges_y=linspace(0.0, 80.0, 21),
            geom=nd.Geometry2D.XY, bc_x=[vacuum()] * 2, bc_y=[vacuum()] * 2,
            epsilon=1e-16, max_outer=3, max_inner=self.MAX_INNER,
        )
        s.set_use_cg(use_cg)
        assert _inner_warnings(s) == []

    @pytest.mark.parametrize("use_cg", [False, True])
    @pytest.mark.parametrize("skew_amount", [0.0, 0.3])
    def test_unstructured(self, use_cg, skew_amount):
        m = two_group_mat()
        mesh = make_quad_mesh(14, 14, 60.0, 60.0)
        if skew_amount:
            mesh = skew(mesh, 60.0, skew_amount)
        s = nd.KEigenSolverUnstructured2D(
            mats=m, mesh=mesh, bc=[vacuum()] * 2, epsilon=1e-16,
            max_outer=3, max_inner=self.MAX_INNER, use_cg=use_cg,
        )
        assert _inner_warnings(s) == []

    def test_one_dimensional(self):
        m = two_group_mat()
        s = nd.KEigenSolver(
            m, [0] * 50, linspace(0.0, 80.0, 51), nd.Geometry.Slab,
            [vacuum()] * 2, epsilon=1e-16, max_outer=3, max_inner=self.MAX_INNER,
        )
        assert _inner_warnings(s) == []


class TestSourcelessGroup:
    """A group that nothing scatters or fissions into has exactly zero flux.
    In two_group_mat the only transfer is up-scatter out of the thermal group,
    which therefore gets no source at all; CG must return zero there, not
    round-off of either sign."""

    def test_structured(self):
        s = nd.KEigenSolver2D(two_group_mat(), [0] * 100, linspace(0.0, 80.0, 11),
                              linspace(0.0, 80.0, 11), nd.Geometry2D.XY,
                              [vacuum()] * 2, [vacuum()] * 2, use_cg=True)
        flux = s.solve().flux
        assert np.all(flux[:, 1] == 0.0)
        assert np.all(flux[:, 0] > 0.0)

    def test_unstructured(self):
        s = nd.KEigenSolverUnstructured2D(two_group_mat(), make_quad_mesh(10, 10, 80.0, 80.0),
                                          [vacuum()] * 2, use_cg=True)
        flux = s.solve().flux
        assert np.all(flux[:, 1] == 0.0)
        assert np.all(flux[:, 0] > 0.0)
