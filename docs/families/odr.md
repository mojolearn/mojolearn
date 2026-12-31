# Orthogonal distance regression (`mojolearn.odr`)

A model y = f(beta, x) fitted to n observations with errors in x and in y, or an implicit model f(beta, x) = 0, over a saved `mojolearn.ops`
program. Code: `src/odr/`; schema: `src/core/schema/functions/odr.json`; verify tests: `src/core/schema/verify_lanes.d/odr_w1239.json`; the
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
more.

THE RADIUS (More 1978). phi(alpha) = |D p| - radius is brought within a tenth of the radius by Newton's method on 1 / |D p|. Its derivative is
-p' D^2 H^-1 D^2 p / |D p|, and H z = D^2 p is the same elimination with d = -T^2 t and S^2 s on the right. The gain against the linear model's
decides the next radius. The first is `taufac` |D p| of the full step.

AN IMPLICIT MODEL: We = r I and y = 0 for r = 10, 100, .., each pass from the one before, until r |f|^2 is below `sstol` of the corrections' part.
What is left of the constraint is of the order 1 / r.

COVARIANCE: (R' R)^-1 at alpha = 0, the triangle's own inverse. sd = sqrt(diag x res_var); res_var is the sum of squares over the observations of
weight above 0 less the parameters fitted.

BY HAND. x = (0, 1, 2), y = (0, 2, 1), unit weights: the slope is (Syy - Sxx + sqrt((Syy - Sxx)^2 + 4 Sxy^2)) / (2 Sxy) = 1, the intercept 0; delta =
(0, 1/2, -1/2), eps the opposite, the sum 1; the rows are (xplus, 1) / sqrt 2, so cov = [[4/3, -4/3], [-4/3, 2]].

## A program of all the observations (`odr/observation.mojo`)

SciPy's function takes x of shape (n,) or (m, n) and answers (n,) or (q, n). Such a program is rewritten once a call as one of a single
observation: every value with the axis of n keeps one entry of it, the program's own constants with that axis become inputs an observation. One that
sums or multiplies across the axis is refused. A program of one observation (x of m numbers) is taken as it is.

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

BY HAND. y = b x through the origin, x = (2, 1), y = (1, 2): F(b) = b^2 Sxy + b (w Sxx - Syy) - w Sxy = 0 with 5, 5 and 4 gives b = 1, F' = 8, and db/dy = 2 y / 8,
db/dx = -2 x / 8, db/dw = -(Sxx - Sxy) / 8.

## Widths and differences from SciPy

The fit is in float64 on every column, the second derivatives of the gradient and every array in float32. SciPy's finite differences (deriv 0 and
1) are the exact derivative here. `work` holds four numbers, not ODRPACK's array; delta0 is an argument. `restart(iter)` makes the fit again with
more iterations; from an `Output`, beta, delta and work with the restart digit go on without the first ones. The ready models are called:
`odr.unilinear()`. Refused in words: printed reports and files, `estimate`, `meta`, `ndigit`, `stpb`, `stpd`, `iwork`.

## References

P. Boggs, R. Byrd and R. Schnabel, A Stable and Efficient Algorithm for Nonlinear Orthogonal Distance Regression, SIAM J. Sci. Stat. Comput. 8 (1987)
1052-1078; P. Boggs, R. Byrd, J. Rogers and R. Schnabel, User's Reference Guide for ODRPACK Version 2.01, NISTIR 92-4834 (1992); J. More, The
Levenberg-Marquardt Algorithm: Implementation and Theory, Lecture Notes in Mathematics 630 (1978); W. Fuller, Measurement Error Models (1987).
