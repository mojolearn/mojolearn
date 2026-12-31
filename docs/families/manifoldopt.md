# Optimization over manifolds (`mojolearn.manifoldopt`)

The minimization of a cost over the points of a manifold, with the names of Pymanopt's public interface. Code: `src/manifoldopt/`;
schema: `src/core/schema/functions/manifoldopt.json`; verify tests: `src/core/schema/verify_lanes.d/manifoldopt_w1300.json` and
`manifoldopt_w1312.json`; the classes as Python objects: `python_capi/tests/test_manifoldopt_objects_w1312.py`; the unit `manifoldopt`. (`mojolearn.manifold`, the embeddings of data, is another module.)

| public names | what they answer |
|---|---|
| `Euclidean`, `Positive`, `Sphere`, `Oblique`, `Stiefel`, `Grassmann`, `SpecialOrthogonalGroup`, `UnitaryGroup`, `SymmetricPositiveDefinite`, `PSDFixedRank`, `Elliptope`, `FixedRankEmbedded`, `Product` | a manifold; its methods are the functions below |
| `dimension`, `typical_dist` | the manifold's dimension; the length an optimizer starts its trust region from |
| `inner_product`, `norm`, `dist`, `projection`, `embedding`, `retraction`, `exp`, `log`, `transport`, `pair_mean` | the geometry at given points |
| `euclidean_to_riemannian_gradient`, `euclidean_to_riemannian_hessian` | the Riemannian derivatives from the Euclidean ones |
| `random_point`, `random_tangent_vector` | draws; one seed gives the same ones on every device |
| `Problem`, `make_problem`, `riemannian_gradient`, `riemannian_hessian` | a cost, given as a saved program, over a manifold, and its derivatives |
| `SteepestDescent`, `ConjugateGradient`, `TrustRegions`, `ParticleSwarm`, `NelderMead` (and `steepest_descent`, ...) | a minimum: `point`, `cost`, `iterations`, `stopping_criterion`, `cost_evaluations`, `step_size`, `gradient_norm`, `status` |
| `manifold_vjp`, `problem_vjp` | the gradients through all of it: what a recorded call runs backward |

## How it is made

A manifold is a table of six whole numbers a factor: kind, three sizes, copies, retraction. A product is the rows one after another.
Each operation of a manifold is written once a call, on the host, as a list of matrix instructions (`manifolds.mojo`), and one interpreter
(`tape_cells.mojo`) runs the list in a problem's thread. The host column and every device run the same bodies, in binary64.

An optimizer is a machine of scalars (`solve_cells.mojo`) that says what comes next: a list of instructions, or an evaluation of the cost.
A batch runs one problem a thread and a whole optimization in one launch; nothing is read back between two iterations. A cost that calls
functions of the library is the exception: each evaluation is a launch and a replay of the program, and one word comes home a round.

The Euclidean gradient is one reverse sweep of the cost's program, and a product with its Hessian one forward sweep over that; both are exact but for
rounding. Products are differences of two gradients in two cases: a cost that calls the library, and `FixedRankEmbedded`.

## The manifolds

| manifold | a point | inner product | retraction | exponential | logarithm, distance |
|---|---|---|---|---|---|
| `Euclidean(n)`, `(n, m)` | any array | sum u v | x + u | the same | y - x |
| `Positive(m, n)` | positive numbers | sum u v / x^2 | the exponential | x e^(u / x) | x log(y / x) |
| `Sphere(n)`, `Oblique(m, n)` | unit length; unit columns | sum u v | (x + u) / length | great circles | yes |
| `Stiefel(n, p)` | orthonormal columns | tr U'V | QR (R's diagonal positive), or polar | Edelman, Arias and Smith's | by shooting, within about 2 |
| `Grassmann(n, p)` | orthonormal columns, standing for their span | tr U'V | polar, or QR | yes | yes, by principal angles |
| `SpecialOrthogonalGroup(n)`, `UnitaryGroup(n)` | orthogonal, determinant 1; unitary | tr W'V | QR of X + X W, or polar | X e^W | yes, but for half a turn |
| `SymmetricPositiveDefinite(n)` | S.P.D. | tr X^-1 U X^-1 V | X + U + U X^-1 U / 2 | X^1/2 e^(...) X^1/2 | yes |
| `PSDFixedRank(n, k)` | Y (n x k), standing for Y Y' | tr U'V | Y + U | the same | Z Q - Y, Q the turn nearest to Z'Y |
| `Elliptope(n, k)` | Y with unit rows | tr U'V | the rows over their lengths | great circles of the rows | not in closed form |
| `FixedRankEmbedded(m, n, k)` | u, s, vt, flat | the matrices' own | the nearest matrix of rank k | not served | not served |

What is not served is refused by the manifold's name: the logarithm, the distance and the middle of two points of `Elliptope` and `FixedRankEmbedded`,
and the exponential of the latter.

**The Stiefel logarithm** is geodesic shooting (D. Bryner, 2017; R. Zimmermann and K. Huper, 2022). From a tangent D the geodesic ends at
q = exp(S) X exp(-A), S = D X' - X D', A = X'D; the part of Y - q that is tangent at q is brought to X by V -> exp(S)' V exp(A), an isometry
that takes q to X, and added to D. S has rank 2 p, so exp(S) comes from one exponential of a 4 p x 4 p matrix. A shot leaves about 1 - sin(e) / e of the
error at a distance e: 0.16 at 1, 0.55 at 2. Forty are taken. Where the geodesic then does not end at Y within 1e-10, the answer is not a number.

**The elliptope's exponential.** Its points Y are a product of spheres, a row each, and Y Q stands for the point Y does. Those turns are isometries of the
product, so a geodesic of the product that leaves along a horizontal tangent (Y'U symmetric) stays horizontal and is the quotient's. The
logarithm is the least over Q of the sum of the rows' squared angles, which has no closed form.

A tangent of the rotations and of the unitary group is the skew matrix W of the direction X W, and `embedding` answers X W. A tangent of the
fixed-rank matrices is (Up, M, Vp), flat, for the direction (u M + Up) vt + u Vp'. A complex number is two real ones along a last axis.
A cost over `Grassmann`, `PSDFixedRank` or `Elliptope` must have one value for all the arrays that stand for one point.

A Riemannian gradient r is the tangent with <r, u> = the derivative of the cost along u, for every tangent u. The Hessian is the projected
derivative of that field. For a manifold with the metric of the space around it, it is P(H u) less the curving terms, such as u <x, g> on the
sphere; for the positive definite matrices it is X sym(H) X + sym(U sym(G) X).

## The optimizers

* **`SteepestDescent`, `ConjugateGradient`**: a line search along a retraction. `line_searcher='adaptive'` (Pymanopt's for conjugate gradients)
  begins at the last accepted step or twice it; `'backtracking'` (its choice for steepest descent) at a guess from the last decrease. The conjugate rules are
  `FletcherReeves`, `HagerZhang`, `HestenesStiefel`, `PolakRibiere` and `LiuStorey`.
* **`TrustRegions`**: the model is minimized by truncated conjugate gradients (P.-A. Absil, C. G. Baker, K. A. Gallivan, 2007).
* **`ParticleSwarm`, `NelderMead`**: no derivatives; they move points by logarithms, so they take the manifolds that have one. A place out of
  a logarithm's reach (the sphere's other end; a point of `Stiefel` farther than 2 away) does not draw a point in that iteration, and a cost that is
  not a number is worse than every number.

A run takes a problem: `TrustRegions().run(Problem(manifold, cost), initial_point)`. A problem is one array of whole numbers (`problem.mojo`): the
manifold's table, the cost's plan as it was lowered, and args where it holds some. The functions (`trust_regions(problem, ...)`) take it too, or `cost=` and
`manifold=` apart: a recorded call is a text, in which a cost is named by its saved program.

`stopping_criterion` says in words why a run ended (absent where the answers stay on the device); `status` by a number: 0 the gradient's length is under `min_gradient_norm`; 1 `max_iterations`; 2 `max_cost_evaluations`; 3 the step is under
`min_step_size` or no lower cost was found; 4 a value is not a number.

## The gradient through a minimum

At an isolated minimum x(a) of f(., a) the Riemannian gradient is 0 for every a near by. So the minimum moves with a by H dx = -(the derivative of
grad f in a), H the Riemannian Hessian, and for a gradient g given in the point, with w = P(g),

    the gradient in a = -(d grad f / da)' H^-1 w.

H^-1 w is one more conjugate gradient solve. Nothing of the search is recorded, and the starting point has no part in it.

**When it holds.** The run has ended at a minimum (`status` 0 or 3; a recorded backward is refused otherwise, for the optimizers with
gradients), and H is positive definite there. Where minima are not isolated (a repeated largest eigenvalue; a cost that does not see a
direction) the minimum has no derivative and the answer is NaN. On the quotients the directions along one point's own arrays are taken out by
the horizontal projection. For `FixedRankEmbedded` it is refused: u, s and vt are not unique, so they have no derivative.

The `cost` answered has the cost's own derivative in a, since the minimum's movement adds nothing at first order. `riemannian_gradient` has
gradients in the point and in `args`; `riemannian_hessian` in the tangent only, since the others are third derivatives.

## Differences from Pymanopt

* A cost is a saved `mojolearn.ops` program in a `UserObjective`, not a Python function, and its derivatives are always formed from it.
* A point of a `Product` is flat, not a list of points.
* `run` takes `args`, the cost's further numbers, in the place of the problem's own. The line searchers are a word and settings, not objects.
* `Stiefel` and `PSDFixedRank` have a logarithm, a distance and a middle, and `Elliptope` an exponential.
* `max_time` takes only None, since a clock would decide the answer; `use_rand` takes only False. `miniter`, `verbosity`,
  `log_verbosity` and `Problem`'s `preconditioner` and derivatives are taken by name at the value that changes nothing. A result has no `time` (it would
  differ between two runs) and no `log`.
* `ParticleSwarm` and `NelderMead` begin from drawn points; one seed gives the same run on every device.
* `orth_value=None` is Pymanopt's infinity: no restart.
* `Grassmann`'s logarithm needs X'Y to be invertible: two subspaces with a right angle between them have none that is unique.

## Work and limits

A manifold's table is read on the host; it holds no data. A session's tensors are read where they lie, and the answers stay on the device.
A gradient through an operation costs one tangent sweep for each number of its arguments, each in a thread of its own: it is made for
manifolds of a few hundred numbers, many at once. A factorization runs in one thread, by Jacobi rotations or Gram-Schmidt.
