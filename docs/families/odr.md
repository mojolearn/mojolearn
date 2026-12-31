# Orthogonal distance regression (`mojolearn.odr`)

A model y = f(beta, x) fitted to n observations with errors in x and in y, or an implicit model f(beta, x) = 0, over a saved `mojolearn.ops`
program. The names are those of `scipy.odr`; what is the same and what is not stands in one place, "Compatibility with SciPy" below. Code: `src/odr/`; schema: `src/core/schema/functions/odr.json`; verify tests: `src/core/schema/verify_lanes.d/odr_w1239.json`; the
unit `odr`.

| public name | what it answers |
|---|---|
| `odr.odr` | the fit from arrays: beta, sd_beta, cov_beta, and with `full_output` the rest |
| `odr.ODR(data, model, beta0, ...)`: `run`, `restart`, `set_job` | the same fit of a `Data` and a `Model`: an `Output` (`odr.run_odr`, `odr.restart_odr`, `odr.set_job`) |
| `odr.Data`, `odr.RealData` | the observations and their weights, standard deviations or covariances (`odr.make_data`, `odr.make_real_data`); `we`, `wd` |
| `odr.Model`, `unilinear`, `quadratic`, `exponential`, `multilinear`, `polynomial` | the model; `fcn`, `fjacb`, `fjacd` evaluate it |
| `odr.odr_vjp` | the gradient in x, y, `extra_args`, `we` and `wd` of a number whose gradient in beta and delta is given: what a recorded `odr` runs backward |

## The problem

min over beta (p numbers) and delta (n x m) of the sum over i of eps_i' We_i eps_i + delta_i' Wd_i delta_i, eps_i = f(beta, x_i + delta_i) - y_i (q
numbers). The Jacobian has n (q + m) rows and p + n m columns. It is never formed.

## One step (`odr/cells.mojo`)

Of the Levenberg-Marquardt step (s, t_1 .. t_n) with parameter alpha and scales S and T_i, t_i appears in observation i alone (Boggs, Byrd and
Schnabel 1987). With We = L L', F = df/dbeta, V = df/dx, d = Wd delta, e = L' eps:

    K = L' V,   E = Wd + alpha T^2,   C = I + K E^-1 K' = R R'
    the q rows  [ R^-1 L' F | R^-1 (e - K E^-1 d) ]
    t = -E^-1 (d + K' R^-T (the rows at (s, 1)))

By E^-1 K' = E_0^-1 K' C^-1 (E_0 the E above, E = E_0 + K' K the block of t_i) no difference of large numbers is formed, and C >= I: a We of any size
costs no digit. The rows go into a triangle of p + 1 columns by plane rotations, ODR_RUN observations a run, ODR_JOIN triangles a join; the rows
sqrt(alpha) S last. Work n (q m^2 + m^3 + q p^2), memory n (q (p + m) + 4 m + 2 q).

A number of x that is exact, and every one in an ordinary fit, has the equation t = 0; a parameter that is held the row s_k = 0. A column whose
diagonal is below 2^-40 of its length is determined by the ones before it: its parameter is not moved, its covariance is 0 and `info` has 10
more, or 20 where no free parameter is determined. What its row holds of the columns after it is turned into their rows first, so they are judged
and solved for as if it were not there.

THE RADIUS (More 1978). phi(alpha) = |D p| - radius is brought within a tenth of the radius by Newton's method on 1 / |D p|. Its derivative is
-p' D^2 H^-1 D^2 p / |D p|, and H z = D^2 p is the same elimination with d = -T^2 t and S^2 s on the right. The gain against the linear model's
decides the next radius. The first is `taufac` |D p| of the full step.

AN IMPLICIT MODEL: We = r I and y = 0 for r = 10, 100, .., each pass from the one before, until r |f|^2 is below `sstol` of the corrections' part.
What is left of the constraint is of the order 1 / r. `info` then ends in 2, as ODRPACK's, or in 4 where the iterations ran out, 100 of them unless
`maxit` says otherwise: SciPy's page says 50, its program takes 100 for an implicit model.

COVARIANCE: (R' R)^-1 at alpha = 0, the triangle's own inverse. sd = sqrt(diag x res_var); res_var is the sum of squares over mu = n' - p',
ODRPACK's degrees of freedom: the OBSERVATIONS with a weighted derivative that is not 0, in a free parameter or a free number of x, whatever the
count of responses, less the parameters the data DETERMINE; the sum itself where mu is not above 0. With `var_calc` 2 no derivative is taken at the
end: n' is the observations of weight above 0 and p' the parameters fitted. `inv_condnum` is 1 / (|R S^-1| |S R^-1|) in the largest column's sum, S the
parameters' scales, over the parameters determined; ODRPACK estimates the same number of a triangle whose columns it has reordered, so the digits differ.

`rel_error` without `ndigit` is ODRPACK's measure: the model of the first observation at beta (1 + 100 j 2^-52), j = -2 .. 2, the line through the five
taken off, the largest part of the value left, never less than 2^-52. It is an answer only: the derivatives are exact.

DERIVATIVES. Exact, by a forward sweep an unknown. Where `stpb`, `stpd` or `ndigit` is given they are ODRPACK's quotients instead: z moves by its
relative step times |z| away from 0 (times one over its scale where z = 0), once for a forward difference, to both sides for a central one (deriv 1),
and the quotient is over the width the rounded numbers have. The step of `ndigit` good digits is ODRPACK's, 10^(-ndigit / 2 - 2), central
10^(-ndigit / 3). In x every observation's quotient is its own evaluation.

RESTART. `work` holds, in float64, delta in x's order (m n, where ODRPACK's array has it too), beta, the radius, alpha, the penalty and the count of
iterations. The sums, the scales (from beta0, which a restart is given again) and the Jacobians are made from them by the operations the run used, so a
run of a iterations gone on with for b has the words of one of a + b. It is lent and answered on the device; p + 4 numbers of it come to the driver.

BY HAND. x = (0, 1, 2), y = (0, 2, 1), unit weights: the slope is (Syy - Sxx + sqrt((Syy - Sxx)^2 + 4 Sxy^2)) / (2 Sxy) = 1, the intercept 0; delta =
(0, 1/2, -1/2), eps the opposite, the sum 1; the rows are (xplus, 1) / sqrt 2, so cov = [[4/3, -4/3], [-4/3, 2]].

## A program of all the observations (`odr/observation.mojo`)

SciPy's function takes x of shape (n,) or (m, n) and answers (n,) or (q, n). Such a program is rewritten once a call as one of a single
observation: every value with the axis of n keeps one entry of it, the program's own constants with that axis become inputs an observation. A program
of one observation (x of m numbers) is taken as it is.

REFUSED: a program in which an observation's answer reads another observation's x, or a sum over x (the mean of x taken off, a softmax over the
observations, a cumulative sum). The guide states the problem as y_i = f_i(x_i + delta_i; beta) - eps_i, and ODRPACK moves every x_i at once to take the
differences in x, so SciPy's odr answers a wrong derivative there and says nothing. Sums over parameters, over a row's m numbers or over the
program's own constants are not of this class. An observation's Jacobian by the exact derivative does not serve the general case: df_i / dx_j for j
other than i is not 0, so the corrections no longer stand in n blocks of m, the elimination has a dense matrix of n m unknowns, and the cost grows
with (n m)^3. Where x is exact there are no corrections, and `optimize.curve_fit` fits such a program.

## A model that calls functions of the library (`odr/asked.mojo`)

A program with `Session.function` nodes is replayed between the two passes of a launch that evaluates it (`optimize/points_asked_run.mojo`); the
driver is the one above. Saved for one observation it is run once over all of them where it is elementwise in them, else once an observation.
Saved over all of them (a one-dimensional x, every parameter an input of its own) it is taken where it is elementwise, and refused in words where that
is not known: no instruction of a function says which observation it reads. The exact Jacobians are the replay's pulls, one a
response. The model's values are then float32 numbers: `sstol`, `partol` and the model's relative error have float32's defaults, a smaller
tolerance given is refused in words, and so is a difference's step below 2^-20 of its number. `odr_vjp` takes
such a model too (lane w1265; written, not compiled, not run): its second derivatives, which stand beside the errors left, are differences of two
pulls by We eps, a step of 0.0049 max(1, |z|) above and below: about four digits of that part. An observation asks 2 (p + m) pulls and then three.

## The gradient (`odr/adjoint_cells.mojo`)

At the solution g(z; theta) = 0, z = (beta, delta), g half the gradient of the sum:

    g_beta = sum F' We eps,   g_delta_i = V' We eps + Wd delta

A gradient zb in z gives H lam = zb with H = dg/dz and -(dg/dtheta)' lam in theta. H is the WHOLE Hessian, J' W J + sum over l of (We eps)_l Hess f_l: with errors
left the Gauss-Newton matrix is not the derivative. It has the arrow shape of the step's matrix, so each observation's block E_i (Cholesky) is
taken out: (sum H_i - B_i' E_i^-1 B_i) lam_beta = beta_bar - sum B_i' E_i^-1 delta_bar_i, lam_delta_i = E_i^-1 (delta_bar_i - B_i lam_beta). With
eta = F lam_beta + V lam_delta:

    y: We eta        x, args: -(J_theta' We eta + the part in theta of (Hess of (We eps)' f) lam)
    We: -(eta eps' + eps eta') / 2        Wd: -(lam_delta delta' + delta lam_delta') / 2

The second derivatives are the program's reverse pass differentiated along a direction, p + m of them an observation and one more at the end. A
matrix that is not positive definite says that the solution is no strict minimum: refused.

COST. The fit's triangle is of J' W J, and H is that and the curvature: no factor of the fit is a factor of H, so the blocks are factored anew, n
Cholesky factors of m x m and one of p x p, beside n (p + m + 1) products of a Hessian with a vector, which are most of the work. Of the fit the
backward keeps beta: `odr_vjp` begins at it, so its own fit takes the few iterations that find delta again.

BY HAND. y = b x through the origin, x = (2, 1), y = (1, 2): F(b) = b^2 Sxy + b (w Sxx - Syy) - w Sxy = 0 with 5, 5 and 4 gives b = 1, F' = 8, and db/dy = 2 y / 8,
db/dx = -2 x / 8, db/dw = -(Sxx - Sxy) / 8.

## Compatibility with SciPy

WHOSE NAMES. The classes, functions, parameters, `Output` fields, `job` digits and `info` numbers are those of `scipy.odr` in SciPy 1.16. SciPy has
deprecated that module since 1.17 and announced its removal for 1.19, in favour of the package `odrpack`
(https://docs.scipy.org/doc/scipy/reference/odr.html). `mojolearn.odr` keeps the interface and does not depend on SciPy. The keyword order of
`odr.odr` is the documented one, `ifixx` before `ifixb`.

WHAT DIFFERS.

| subject | SciPy and ODRPACK | here |
|---|---|---|
| the model | a Python function | a saved `mojolearn.ops` program in a `UserObjective`; `fjacb` and `fjacd` are programs too, and a program's `fjacb` answers (q p, n) |
| ready models | `unilinear`, `quadratic`, `exponential`, `multilinear` are objects | the same in Python, Julia, R and MATLAB; in C++, Rust, Go, Mojo and Lean a call without arguments. `polynomial(order)` is a function everywhere; order is 64 at most |
| derivatives | `deriv` 0 and 1 are forward and central differences | exact, unless `stpb`, `stpd` or `ndigit` asks for the differences; their steps are then ODRPACK's |
| `restart(iter)` | goes on from the last run; `OdrError` before a `run` | the same. In Python an `ODR` keeps its last `Output` as `output` and goes on from it; every other language gives that `Output`'s `work` as `last_work` |
| `work` | ODRPACK's whole workspace, its fields named by `work_ind` | delta, beta and the step's numbers, which is what a restart needs; no copies of the other fields, no factors or scales, no `work_ind` |
| `rel_error` without `ndigit` | measured: the model at five points about beta0 | the same measure. The exact derivatives do not use it; SciPy's difference steps do |
| end of an implicit fit | the penalty is 1000 or more and the parameters' change over a pass is within `partol` | the penalty's part of the sum is within `sstol` of the corrections' part. `info` ends in 2, or in 4 at the iteration limit, as ODRPACK's |
| `maxit` of an implicit model | the page says 50, the program takes 100 | 100 |
| `inv_condnum` | estimated, of a triangle with reordered columns | computed, of the triangle without the reordering: the same quantity, other digits |
| `delta0` | an argument of `ODR` | of `odr.odr` too; `del_init` with the errors at the head of `work` is taken as well |
| `set_job` out of range | leaves the digit as it was | refused in words |
| observations that read each other's x | a wrong derivative in x, without a word | refused in words ("A program of all the observations") |
| arrays | float64 | float32, but for `work`; the fit itself is in float64 |
| not taken | | printed reports and files (`iprint`, `errfile`, `rptfile`, `overwrite`), `estimate`, `meta`, `iwork`: refused in words |

WHAT THE NUMBERS ARE CHECKED AGAINST. ODRPACK's published definitions (the paper and the guide under References, and the ODRPACK source that SciPy 1.18
ships: degrees of freedom, scales, difference steps, `info`) and values worked by hand from them, on fits small enough to solve on paper: a line
with errors in both variables, a covariance matrix of x, two responses, a circle as an implicit model, a held and an undetermined parameter. Each
verify test states its arithmetic. The gradients are checked by hand on a line through the origin and against central differences of the fit. No
expected value is an output of SciPy.

## Widths

The fit is in float64 on every column, the second derivatives of the gradient and every array but `work` in float32. A float64 is its 64-bit word
(core/d64_words.mojo): the host, NVIDIA and AMD take their double unit on it, Apple's GPU, which has none, correctly rounded integer arithmetic
(core/soft_f64.mojo). One body calls the same operations in the same order on all of them, every product is pinned and every fused one asked for by
name, and IEEE-754 fixes each result, so the words are the same.

## References

P. Boggs, R. Byrd and R. Schnabel, A Stable and Efficient Algorithm for Nonlinear Orthogonal Distance Regression, SIAM J. Sci. Stat. Comput. 8 (1987)
1052-1078; P. Boggs, R. Byrd, J. Rogers and R. Schnabel, User's Reference Guide for ODRPACK Version 2.01, NISTIR 92-4834 (1992); J. More, The
Levenberg-Marquardt Algorithm: Implementation and Theory, Lecture Notes in Mathematics 630 (1978); W. Fuller, Measurement Error Models (1987).
