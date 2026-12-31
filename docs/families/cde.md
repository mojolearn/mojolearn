# Controlled differential equations (`mojolearn.cde`)

z(t) = z0 + the integral of f(s, z(s), args) dX(s): X a path through a series of c channels, f a saved `mojolearn.ops` program that answers
a matrix of n rows and c columns. Code: `src/cde/`; schema: `src/core/schema/functions/cde.json`; verify tests:
`src/core/schema/verify_lanes.d/cde_w1299.json`; native check: `src/checks/native_tests/cde_check.mojo`; the unit `cde`; the recipe
`recipes/classify_spirals`. Names follow torchcde.

| public name | what it answers |
|---|---|
| `cde.natural_cubic_coeffs` | the natural cubic spline through a series |
| `cde.hermite_cubic_coefficients_with_backward_differences` | the cubic whose slope at a knot is the difference before it: a path that does not read the future |
| `cde.linear_interpolation_coeffs` | the series with its gaps filled on lines; with `rectilinear`, the path that moves in time first and in the values after |
| `cde.interpolation_coeffs_vjp` | the transposes of the three |
| `cde.CubicSpline`, `cde.LinearInterpolation` | a path held, with `evaluate`, `derivative`, `cdeint` and `grid_points`; made by `cde.cubic_path` and `cde.linear_path` |
| `cde.path_evaluate`, `cde.path_evaluate_vjp` | a path, or its derivative, at given times, and the transpose |
| `cde.cdeint`, `cde.cdeint_vjp` | the solution at given times, and its gradient in `z0`, `args` and the path |
| `cde.logsig_windows`, `cde.logsig_windows_vjp` | the log-signature of a series over windows, and the transpose |
| `cde.NeuralCDE` | a ready model: `fit`, `predict`, `weights`, `losses`; by `cde.neural_cde_init`, `neural_cde_fit`, `neural_cde_predict`, `neural_cde_predict_vjp` |

One path is one unit: a device thread, or a turn of a host task. Every body is one for the host and the devices (`src/cde/column.mojo`
`CdeCell`); the columns differ in who runs the items.

## What it shares

The step of the explicit pairs with its error control and first step (`src/pkpd/ode_bodies.mojo` `ode_step`, `ode_start`), their
coefficients (`src/core/rk_tableau.mojo`), the caller's program admitted, loaded and, where it calls functions of the library, asked
between launches (`src/optimize/stepper_call.mojo`, `stepper_field.mojo`, `asked_stepper.mojo`), AdamW's element
(`src/sequence/opt_torch_body.mojo`) and the seeded stream (`src/randstreams/stream.mojo`). A controlled equation is an `OdeField` whose
right-hand side is the program's matrix times X'(t).

## The paths

A cubic path has for piece i the numbers a, b, 2c and 3d, c of each: X = a + (b + (2c / 2 + 3d / 3 f) f) f and X' = b + (2c + 3d f) f, f the
time since knot i. The backward differences: with the slope s of a piece and s' of the one before it (the first piece: s' = s),
b = s', 2c = 4 (s - s') / h, 3d = -3 (s - s') / h^2.

Missing values are NaN. In a linear or a Hermite path a missing value is on the line between the observed ones about it; the natural
spline goes through the observed values alone and is read at every knot. Before the first and after the last observed value the
channel holds that value; a channel with none is 0. The transposes of all three are linear in the given gradient and give a missing value
the gradient 0.

## The solve

X' jumps at the knots of a linear path and X'' at those of a cubic one, so every step ends on a knot or on a time of the answer: a
step's stages lie in one piece. The pairs' slope at a knot is evaluated again on the new piece's side, and a step cut short by a knot does not
shorten the next. `euler`, `midpoint` and `rk4` take steps of `step_size`, or one step a piece; a piece is divided evenly. `rk4` is the
classical one, 1/6, 1/3, 1/3, 1/6.

## The gradient

The discrete adjoint of the steps taken, their ends held. A step from t of length h has the stages Y_s = z + h sum_j a_sj K_j and the slopes
K_s = F(t_s, Y_s) X'(t_s). Backward from lambda, the gradient in the step's end:

    for s, the last slope first:
        bar K_s = h b_s lambda + h sum_(r > s) a_rs bar Y_r
        (bar Y_s, theta') = (the program backward)(the matrix bar K_s X'(t_s)^T)
        bar X'(t_s) = F(t_s, Y_s)^T bar K_s,   which goes to b, 2c, 3d of the piece with 1, f, f^2
    lambda = lambda + sum_s bar Y_s

In a linear piece X' = (x_(i+1) - x_i) / h_i, so its part goes to two rows. A gradient that reaches the coefficients goes on to the series by
the transposes above: a recorded program is differentiable from the raw series, missing values and all, to a loss.

By hand, one Euler step over [0, 1] of dz = k z dX with X from x0 to x1: z1 = z0 (1 + k (x1 - x0)), so dz1/dz0 = 1 + k (x1 - x0), dz1/dk =
z0 (x1 - x0), dz1/dx1 = k z0 = -dz1/dx0: the test `identity.w1299.gradient-hand`.

The continuous adjoint (torchcde's `adjoint=True`, a second solve backward in time) approximates this derivative and is refused in words;
`adjoint=False` and `'discrete'` name what is done here. The memory is a kept row a step: its ends, its state and its slopes.

## Log-signatures

The log-signature of a window is the logarithm of the product of exp(the increment) over its segments, in the tensors of at most `depth`
letters, read at the Lyndon words: by length, in a length by their letters. A window that ends between two times is cut on the line there. The
rows are a path to be interpolated linearly: the first is the series' first value in the words of one letter and 0 in the others, and each
next one adds its window's log-signature. A solve along it with one step a window is the log-ODE method.

The logarithm is evaluated by Horner's rule, x (1 - x (1/2 - x (1/3 - ..))), so its transpose is one more pass of products.

## The model

z(t0) = A X(t0) + a, F(z) = tanh(W2 relu(W1 z + b1) + b2), the answer R z(T) + r. `weights` is one array: W1 (width, hidden), b1, W2 (hidden channels,
width), b2, A (hidden, channels), a, R (outputs, hidden), r. The first weights are uniform in (-w, w), w = 1 / root(the inputs of the layer), from
`random_state`, 0 without one. `fit` takes the series in their order, `batch_size` a step, and AdamW's step on the batch's mean loss by the
gradient above; the batch's gradients are added in blocks of 256 rows, in one order on every column.

## Not here

A vector field that answers more than a matrix, torchcde's `TupleControl`, and `backend` and `options`, which name the solvers of other
packages. Times in decreasing order are refused. The gradient of a whole fit in its data is owed (`src/core/schema/gradient_reasons.tsv`).

References: P. Kidger, J. Morrill, J. Foster and T. Lyons, Neural Controlled Differential Equations for Irregular Time Series (2020); J.
Morrill, C. Salvi, P. Kidger, J. Foster and T. Lyons, Neural Rough Differential Equations for Long Time Series (2021); J. Morrill, P. Kidger, L.
Yang and T. Lyons, Neural Controlled Differential Equations for Online Prediction Tasks (2021).
