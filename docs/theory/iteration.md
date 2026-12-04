# Iterative solution

No solver assembles the full system matrix. Each works with the coefficients of
one group at a time and couples the groups, and fission, by iteration.

## Within a group

| Mesh | Within-group solve |
|---|---|
| 1-D | direct tridiagonal solve (Thomas algorithm) |
| 2-D | Jacobi-preconditioned conjugate gradients |

The within-group operator - leakage plus removal, plus $1/(v_g\Delta t)$ in a
time step - is symmetric positive definite once each row is multiplied by its
cell volume (the finite-volume form already is), so every 2-D solver solves it
with a matrix-free, Jacobi-preconditioned conjugate gradient method, to a
relative residual of $\min(\epsilon/100, 10^{-9})$. The iteration count grows
with the square root of the condition number rather than the condition number
itself, so it pulls ahead of a relaxation sweep as the mesh is refined.

`use_cg=False` selects the relaxation sweeps instead: line relaxation on a
structured mesh (a tridiagonal solve along each row in $x$, sweeping the rows)
and point Gauss-Seidel on an unstructured one, over-relaxed by `omega` in the
fixed-source solver. They are kept for comparison; they are slower, and less
accurate at the same `epsilon`. A sweep stops once it changes the flux by less
than `epsilon`, but on a fine mesh it converges so slowly that a small change
says little about the remaining error. A two-group, 80 x 80 fixed-source problem stopped at a change
of $10^{-8}$ is still $1.4\times10^{-6}$ from the solution. Transients are hit
harder: at small $\Delta t$ each step is easy and ends after a few sweeps, so on
a 120 x 120 mesh twenty steps of $10^{-4}$ s at the default `epsilon` drift
$2\times10^{-3}$ from the converged transient, against $5\times10^{-10}$ with
conjugate gradients.

## Across groups

Scattering couples the groups. Each sweep solves the groups in turn, from fast
to thermal, using the newest flux of every other group in the in-scatter
source (Gauss-Seidel). With down-scatter only and an exact within-group solve -
Thomas in 1-D, conjugate gradients in 2-D - one sweep is exact, and a fixed-source
solve stops after a second that changes nothing. Otherwise - up-scatter, the
relaxation sweeps, or the deferred correction on a non-orthogonal unstructured
mesh - the sweep repeats until the flux stops changing. On a non-orthogonal mesh
the conjugate gradient tolerance follows the sweep's change until the correction
has settled, since solving each group tightly against a right-hand side that is
still moving is wasted work; only a tightly solved sweep can end the
iteration.

## Power iteration

The k-eigenvalue solvers find the fundamental mode of
$A\phi = \frac{1}{k} F \phi$ by power iteration. Starting from a flat flux of
unit norm, each outer iteration solves for the next iterate and takes the
eigenvalue from its norm:

$$
A\,\tilde\phi = F\,\phi^{(n)},
\qquad
k^{(n+1)} = \lVert\tilde\phi\rVert_2,
\qquad
\phi^{(n+1)} = \tilde\phi / k^{(n+1)},
$$

with the inner solves warm-started from the previous iterate. Since every
iterate has unit norm, $k^{(n+1)}$ converges to the eigenvalue. The iteration
stops when both the flux change $\lVert\phi^{(n+1)} - \phi^{(n)}\rVert_2$ and
the change in $k$ fall below `epsilon`. The flux check alone is not enough:
with a dominance ratio near 1 the flux can change slowly while $k$ is still
moving.

Power iteration converges at the dominance ratio, the ratio of the second
eigenvalue to the first. Large, loosely coupled cores have ratios close to 1
and need many outer iterations; `max_outer` caps them, and a solve that hits the
cap warns.

## Time steps

A time step is a fixed-source-like solve with a $1/(v_g \Delta t)$ term added to
the removal, and the fission source treated implicitly - reassembled from the
newest flux inside the group sweep. That keeps the scheme stable through
a supercritical transient, but the sweep then has to resolve the multiplication
as well as the scatter coupling, and only the $1/(v\Delta t)$ term keeps the
iteration contracting. Near critical it converges at roughly $k$ per sweep.

The solvers accelerate that fixed point with Aitken extrapolation
{cite:p}`aitken1926`: the convergence ratio is estimated from successive
changes, and once it has held steady the iterate jumps to the limit of the
geometric series. The jump is safeguarded - the ratio's stability is judged
against $1 - \sigma$, and the step is capped relative to the flux - and
self-correcting, since convergence is still measured across the sweep. In the
hardest case tested (exactly critical, no leakage, $1/(v\Delta t)$ at 3% of
$\Sigma_a$) this cuts the sweeps per step from thousands to a few dozen.

## Convergence warnings

Every solve that stops at an iteration cap - `max_outer`, `max_inner`, or the
inner cap within a time step - returns its last iterate, sets `converged` to
`False` and issues an `ndiffusion.ConvergenceWarning`. A transient's flag stays
`False` for the rest of the run once any step has hit the cap.
