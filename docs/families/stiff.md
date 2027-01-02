# Large stiff systems (lanes S11 and S11a, 2027-01-01; written, not compiled, not run)

`integrate.solve_ivp` integrates `M y' = L y + f(t, y)`, one state of n unknowns or a batch with one structure, without a dense n x n
array. The sources are `src/stiff/`, the unit `stiff`; `src/optimize/stiff_call.mojo` reads the calls.

| public name | what it has here |
|---|---|
| `integrate.solve_ivp` | `linear` (L), `mass` (M), `fun_implicit`, `linear_solver`, `preconditioner`, `M` (a preconditioner of your own), a sparse `jac_sparsity`, `contour_points`; methods `'BDF'`, `'Radau'`, `'ARK324L2SA'`, `'ExponentialEuler'`, `'ETDRK4'` |
| `integrate.solve_ivp_vjp` | the gradient in `y0` and `args`, with `matrix_gradients=True` in the stored numbers of `linear` and `mass`, and with `grad_dy` that of a loss on `forward_sensitivity`'s `dy`; what a recorded call of this form runs backward |
| `integrate.forward_sensitivity` | `linear`, `jac_sparsity`, `linear_solver`, `preconditioner`: one state or a batch, each with its derivatives |

## When a call comes here

A call that gives one of the arguments above, a sparse `jac_sparsity`, or one of the three split methods. Every other call, one with a dense
`jac_sparsity` among them, takes the dense steppers as before and pays ten compares, once. An owed A/B, `-D
MOJOLEARN_STIFF_FAST_SPREAD_DENSE_STRUCTURE` (default off), brings a dense `jac_sparsity` of few places here from the size on where the count
in `stiff_call.mojo` puts the dense step behind.

## Reused

| need | home |
|---|---|
| the coefficients and decisions of BDF and Radau | `src/pkpd/implicit_coefficients.mojo`, `src/pkpd/ode_bodies.mojo` (followed decision for decision) |
| sparse LU, structure analysed once, numbers again | `src/decomposition/sparse_square_run.mojo`, through `seam_iteration_factor.mojo` |
| GMRES, BiCGStab, CG | `src/spectral/krylov.mojo`, `krylov_short.mojo` |
| products with a matrix or a linear operator | `src/operators/` |
| a program's value, tangent and pullback | `src/usermodel/` |

## The linear systems

- **Sparse** (`linear_solver='sparse'`): the iteration matrix a M - b J has the union of the places of M, L and f's Jacobian. f's part is found by one
  tangent sweep a group of columns that share no row (Curtis, Powell, Reid). Ordering and analysis are made once an integration for all matrices of one
  structure (the real ones, and the complex ones), the numbers when the step or the Jacobian changes. A batch is one block diagonal matrix, so its states
  share the analysis.
- **Matrix-free** (`'gmres'`, `'bicgstab'`, `'cg'`): J v = L v + (df/dy) v, the program's exact tangent, no difference quotient. The iteration runs on
  the scaled system and ends at 0.05 of Newton's own bound (Brown and Hindmarsh 1986) for each state alone, times a number under the eigenvalues of
  `mass`: it follows `rtol`, and multiplying an equation by a constant changes nothing. Preconditioners: `'jacobi'`, `'ilu'` or `M`.
- `linear_solver=None` takes the factorization where every entry's place is known (a matrix, and a program that is pointwise or comes with
  `jac_sparsity`), else GMRES.
- Radau's and the exponential methods' complex systems are solved as real ones of twice the order.

## Methods

- `'ARK324L2SA'`: Kennedy and Carpenter's additive pair, order 3(2), four stages with one matrix. `linear` and `fun_implicit` are implicit, `fun` explicit.
- `'ExponentialEuler'`, `'ETDRK4'` (Cox and Matthews): `linear` exactly. Each stage is one sweep over the conjugate pairs of `contour_points` points
  (16) on the parabola of Weideman and Trefethen, a sparse complex solve a pair; its error is 2.85^-16 = 5e-8 where the spectrum of L lies on the
  negative real axis. Eigenvalues with an imaginary part must stay inside the contour: the steps are held to a bound made of the skew part of L
  (`src/stiff/steps_etd.mojo` `contour_reach`), and more points allow longer ones. Of a `LinearOperator` no such bound is known.
- Empty rows of `mass` are algebraic equations (`'BDF'`, `'Radau'`). The start is made consistent by Newton's iteration for the slopes and the algebraic
  variables (Brown, Hindmarsh and Petzold's problem) on a matrix of the steps' places whose solution does not depend on how stiff the equation is.

## Gradients

The continuous adjoint M^T da/ds = J^T a along the kept forward states, integrated by BDF, its systems the transposes. The gradient in `args` is the
integral of (df/dargs)^T a by three Gauss points a step. It is the exact solution's gradient to `rtol`, not that of the steps taken, so
`adjoint='discrete'` has no gradient here. The number of `linear` at (i, j) gets the integral of a_i y_j, that of `mass` the integral of -a_i y'_j: in the
order the matrix stores them, and no n x n array is made for a sparse one. The derivatives S_j of `forward_sensitivity` have adjoints of their own; the
state's adjoint gains the slope of their pullback along S_j, a program's second derivative and no Hessian. In a recording Session a tensor `linear` or
`mass`, or the `data` of a sparse one, carries its gradient. Where `mass` has empty rows
(index 1) a loss reads the algebraic variables y_a as functions of the others and of `args`: with G the algebraic equations, xi = -G_a^-T w_a gives
the jump w_d + G_d^T xi of the adjoint and G_args^T xi beside the integral (`src/stiff/start.mojo` `adjoint_jump`), and the adjoint starts again consistently.

## Where the data live

y0, args and grad_y are read on the device where they lie there, and y, grad_y0 and grad_args then stay there. `linear`, `mass` and `jac_sparsity` are
read on the host once, for the ordering: one on the device comes home once. In a step the host reads one number a state for each norm (two a
Newton iteration at most) and the Krylov iteration's small matrices.

## Precision

The default is float32: state, products and Krylov iteration are float32, as `solve_ivp`'s answer; the factorization works in float64 between two
float32 vectors. On a grid as fine as h the product L y has an error of about 6e-8 |L| |y|, which `rtol` can not go below.

With `dtype='float64'` (lane S10c) the state, the products, the norms, the steps' numbers and the numbers of `linear`, `mass`, `args` and the programs are
float64, one body over the word W of `pkpd/width_steps.mojo` for both: a float64 is its 64-bit word, the double unit's on a CPU, NVIDIA and AMD, integer
arithmetic on Apple. The product's error is then about 1e-16 |L| |y|.

- **Sparse**: the right sides and the answers of the factorization are float64 as the factors are (`ITER_SOLVE_WIDE`).
- **Matrix-free**: the basis and the preconditioner stay float32. The right side is a float64 residual divided by its size, and the correction is added in
  float64, so Newton's next residual makes up for what float32 left. A solve that is the answer itself (the slopes of a `mass`, the systems of an
  exponential method) is refined: residual in float64, correction in float32, until the residual is under its bound (Carson and Higham, 2018). It needs
  the scaled system's numbers within float32's range and a condition number well under 1e7; where a correction does not shrink the residual the step is
  halved, and `linear_solver='sparse'` has neither limit.
- **Exponential methods**: 32 contour points by default, 2.85^-32 = 3e-15. A count too small for `rtol` is refused.
- `linear` and `mass` are matrices, sparse or dense, or a `LinearOperator`: its products are then float64. One that holds float32 numbers is widened once,
  exactly, as the call begins; `sparse.linalg.linear_operator(..., dtype='float64')` and `fem.assemble_operator(..., dtype='float64')` make one that
  holds float64 numbers. `M` is a float32 preconditioner.
- `forward_sensitivity(dtype='float64')` in this form integrates the derivatives beside the states in float64 too (`optimize/stiff_call.mojo` `_ivp_run`).
- The gradient of a float64 call is refused in words.

## Bits

Every vector operation is one cell body run a thread an item on the GPU and across the cores on the CPU. Norms add runs of 1,024 components, then the
runs, in ascending order; the steps' decisions are made on the host from those numbers. The states of a batch take one sequence of steps.

## Tests

`src/core/schema/verify_lanes.d/stiff_s11.json`, `stiff_s11a.json` and, in float64, `stiff_float64_s10c.json`, each value worked by hand beside it; the
faults in `src/stiff/sabotage/`, `src/optimize/sabotage/s11_call_unrouted.patch` and `s10c_stiff_dtype_unread.patch`. Recipes: `recipes/fem_heat`, `recipes/reaction_diffusion_front`.
