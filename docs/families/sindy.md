# Sparse identification of nonlinear dynamics (`mojolearn.sindy`)

Finds equations of motion x' = Theta(x, u) C in measured states: Theta a table of candidate features, C sparse. The names are PySINDy's; what is
the same and what is not stands in one place, "Compatibility with PySINDy" below. Code: `src/sindy/`; schema:
`src/core/schema/functions/sindy.json`; verify tests: `src/core/schema/verify_lanes.d/sindy_w1292.json` and `sindy_w1315.json`; recipe: `recipes/identify_lorenz`; the unit
`sindy`.

| public name | what it answers |
|---|---|
| `SINDy(optimizer, feature_library, differentiation_method, ...)`: `fit`, `predict`, `score`, `simulate`, `equations`, `coefficients`, `get_feature_names`, `to_program`, `refine` | the model (`fit_model`, `predict_model`, `score_model`, `simulate_model`, `model_equations`, `model_coefficients`, `model_feature_names`, `model_program`, `refine_model`) |
| `PolynomialLibrary`, `FourierLibrary`, `IdentityLibrary`, `CustomLibrary`, `ConcatLibrary`, `TensoredLibrary`, `GeneralizedLibrary`, `PDELibrary`, `WeakPDELibrary`: `transform`, `get_feature_names` | the candidate features (`polynomial_library`, .., `library_transform`, `library_feature_names`) |
| `FiniteDifference`, `SmoothedFiniteDifference`, `SpectralDerivative`, `SINDyDerivative`: a call `(x, t)` | the derivative of samples (`finite_difference`, .., `sindy_derivative`, `differentiate`) |
| `STLSQ`, `SR3`, `ConstrainedSR3`, `SSR`, `FROLS`, `MIOSR`, `EnsembleOptimizer`: `fit(theta, y)` | the sparse regression (`stlsq`, .., `sparse_regression`) |
| `library_transform_vjp`, `sparse_regression_vjp`, `fit_model_vjp`, `predict_model_vjp`, `score_model_vjp`, `refine_model_vjp` | what a recorded call of each runs backward |
| `integrate.UniversalDE`: `fit`, `predict`, `to_program` | an equation with a learned term (`integrate.universal_equation`, `universal_fit`, `universal_predict`, `universal_program`), served by this unit |

An object of the first three kinds is one uint32 array (the words of `sindy/words.mojo` PK_*): a call takes the object or its array, in every
language. A model is its coefficients, one row a state, and the settings it was made with.

## The features (`sindy/library.mojo`, `sindy/cells.mojo`)

A library is a list of operations in postfix order, so libraries of libraries need no recursion. Over the inputs of a call (the states, the
controls, a field's derivatives in space) it becomes a list of features, each a PRODUCT OF FACTORS: a whole power of an input, f(number x
input) for f of a saved program's operations, or a number a saved program answers. One body evaluates every library, and one takes a gradient
back: for a feature f_1 .. f_m the slope of each factor times the others.

A `PDELibrary` differentiates the field along each axis by the same band a time derivative is, of second order, for every multi-index up to
`derivative_order`.

A `WeakPDELibrary` (`sindy/weak.mojo`) has the same features, and a row for each of K drawn boxes of space and time in the place of a sample: the integral
over the box of the feature times a test function, the product of (1 - s^2)^p along the axes. A feature that is a derivative of the state alone is the state
integrated against the test function's derivative, (-1)^|a| of it, and so is the target in time; a function times a derivative keeps its band. Along one axis a
box is a line of weights, exact for the samples' piecewise linear interpolant, so a number is a sum over the box of a product of weights, and backward each sample
gathers from the boxes that hold it. The regressions, the score and every gradient then read those rows as they read samples.

## The derivative

Every sample has a window along the axis and its weights: Fornberg's recurrence for any spacing and order; at an end of a trajectory the window
is the first or the last d + order samples. `SmoothedFiniteDifference` first applies the least squares polynomial of a window (Savitzky and
Golay), whose weights are `signal.savgol_coeffs`' for each place of the window; the features are then taken from the smoothed states too. The
transposed product reads the same weights. Where a sample's next one is not later its weights are NaN, so times that do not rise are refused by a fit
even where they lie on the device. `SpectralDerivative` is `fftpack.diff` along the axis, and its transposed product the same with the period
negative: the derivative's matrix is its transpose times (-1)^d. `SINDyDerivative(kind='spline')` is `interpolate.splrep` and `splev`, a curve a call.
These are called by name through the C interface (`sindy/asked.mojo`).

`SINDyDerivative(kind='trend_filtered')` (`sindy/trend.mojo`) replaces each curve y by the x with the least |x - y|^2 / 2 + alpha |M x|_1, M the differences
of order `order` + 1 of the slopes from sample to sample, and takes the central differences of x. An interior point solves the dual, every curve to a gap of
1e-22 of its own spread; its banded systems are solved by cyclic reduction, so no thread goes along a curve. Backward, the rows where M x is not 0 are held:
the gradient is projected on the curves with M x = 0 in the others, by the same system.

## The regressions (`sindy/regress.mojo`)

With G = Theta' Theta and b = Theta' y, in float64, every method reads G, b and y' y alone, so after one pass over the samples the work does not
grow with them. G is a sum over at most 1024 runs of at least 64 samples, a rule of the sample count alone, so its words are the same on every
column. Each target is a regression of its own, side by side on the device's threads. A feature the ones before it determine (a pivot below 2^-40
of its square) gets the coefficient 0.

Forming G squares the condition number: of features whose condition number is above about 10^7 the smallest directions are lost. Scale the states,
or lower the degree, there.

| | |
|---|---|
| `STLSQ` | ridge on the features left; those below the threshold out; again until none goes; then least squares on the ones kept (`unbias`) |
| `SR3` | c = (G + I / nu)^-1 (b + w / nu), w = the proximal map of nu lam R at c, by turns until the squared move of w is below `tol` |
| `ConstrainedSR3` | the same over all targets, c moved onto C c = d by H^-1 C' (C H^-1 C')^-1 each turn |
| `SSR` | one feature out a step (the smallest coefficient, or the one whose loss costs least); the step best for all targets together by error + kappa cond(Theta) terms |
| `FROLS` | one feature in a step, the one that takes most off the error, by the columns of a Cholesky factor; the best step by the same price, of each target alone. Both then refit the features kept without the ridge (`unbias`) |
| `MIOSR` | the least error + alpha \|c\|^2 with at most `target_sparsity` coefficients that are not 0: for each target a branch and bound finds the best features of every count (what a choice can still reach is the cost of all features not yet left out), then the counts are shared among the targets, target after target the least for every total. Proven, or refused at `max_nodes` |
| `EnsembleOptimizer` | any of the others but `ConstrainedSR3` over drawn samples (`bagging`), fewer features (`library_ensemble`) or both: the median or the mean |

cond(Theta) is from Jacobi's rotations of G. Model m of an ensemble draws its samples from stream m of the seed and the features it leaves out
from stream n_models + m.

## THE GRADIENT

Of a fit, the CHOICE of features stands still (it is constant between the values at which a feature enters or leaves); on the features chosen
the coefficients solve M c = r.

- Least squares and ridge (`MIOSR`'s too): M = G + alpha I (alpha 0 where refitted), r = b, over the features whose coefficient is not 0.
- SR3 at its fixed point (`unbias=False`). L1: b - G c = lam sign(c) where c is not 0; the relaxed coefficient u equals c + nu lam sign(c) there and
  is (b - G c)_i nu elsewhere, so M has 1 / nu on the diagonal of the features that are 0. L0: the same without lam. L2: M = G + 2 lam / (1 + 2 lam
  nu) I for u, and c = u / (1 + 2 lam nu).

With gbar the gradient that reached c: M l = gbar, and from dG = dTheta' Theta + Theta' dTheta, db = dTheta' y + Theta' dy,

    ybar = Theta l,        Thetabar = (y - Theta u) l' - (Theta l) u'

a row a sample. The three that need more:

- `normalize_columns` without a refit. With N^2 the squares of the features' lengths, the diagonal of G, the coefficients solve (G + D N^2) u = b - lam N
  sign(c), D what stands beside G above, and L1's answer is c = u - nu lam sign(c) / N. N moves with Theta, so column a of Thetabar gets besides
  theta_a times -2 D l u - lam sign(c) l / N + cbar nu lam sign(c) / N^3.
- `ConstrainedSR3` at its fixed point: M u + C' s = r, C u = d over all targets, so u = M^-1 r - T' (T C')^-1 (C M^-1 r - d) with T = C M^-1, and l
  the same with cbar for r and 0 for d.
- `EnsembleOptimizer`: the mean gives each model an equal part of cbar, the median all of it to the model in the middle (half to each of two). The
  models are fitted again from their draws, and a sample counts as often as a model drew it.

A regression whose turns `max_iter` cut short does not solve these equations, and the gradient is then not exact. Thetabar goes back through the features to x and u, ybar to a given x_dot or through the transposed difference to x. The
backward makes G once and one factor a target; it does not fit again.

A prediction is linear in C; the score is R^2, whose slope is by the quotient rule. A SIMULATION of a continuous model has the adjoint equations,
integrated by `integrate.solve_ivp` over the model's program from each answered time back to the one before; of a discrete-time one the steps
taken back. Controls are inputs of the program beside the coefficients: a held row has its gradient there, and of controls linear between two times
what reaches an interval's value and slope goes on to the two rows. A refinement written by hand takes `simulate`'s gradient in `coef`, or `solve_ivp`'s in `args` of
`to_program(path, coefficients_as_args=True)`; `refine` is the ready one.

NO GRADIENT, refused in words: in the samples a `SINDyDerivative(kind='spline')` was taken of, since a smoothing spline chooses its knots by them. A library over a program that calls a library function is refused where it is made.

## The model in time

`simulate` writes the model as a saved program (`sindy/program.mojo`) and calls `integrate.solve_ivp` through the C interface. A row of controls a
time is linear between two times, one call an interval; one row is held. A discrete-time model is one launch.

The same writer of records makes the program of a reduced model, `dmd.reduced_program` (`sindy/reduced.mojo`, its own table): the operators of
`dmd.galerkin_operators` or `dmd.operator_inference`, and a caller's nonlinear term set inside, sampled at `dmd.deim`'s rows.

## Refinement, and an equation with a learned term (`sindy/universal.mojo`, `sindy/equation.mojo`)

Nothing here integrates, differentiates or steps: a fit is a composition of the library's own calls in a session of operations
(`sindy/session_calls.mojo`, through the C interface). Tests: `verify_lanes.d/universal_s8.json`, `universal_s8a.json`; recipe: `recipes/learn_missing_term`.

`refine(x, t)` fits the coefficients that are not 0 to the trajectory itself, by `integrate.multiple_shooting` over the model's program. The
program's numbers that stand still (those set to 0, the controls of a held row) are constants of the program a fit sees (`freed_record`), so they
have no column in its least squares. Its gradient in x is multiple shooting's own, the implicit function theorem at the solution.

`integrate.UniversalDE` is y' = physics(t, y, p) + network(y, w) as ONE saved program: the caller's nodes and the network's behind them. So
`solve_ivp`, `sde.sdeint`, `dde.solve_dde` and their adjoints take it as they take any program.

- `training='adjoint'`: L = sum w (h(y(t)) - d)^2 / sum w, w = 1 / sigma^2 and 0 where nothing was observed, captured as a program and trained by
  `Program.fit`. The gradient of each step is the solver's adjoint. Of a stochastic equation y(t) is the mean over `n_paths` paths of one seed.
  Bounded numbers are low + (high - low) / (1 + e^-u), low + log(1 + e^u) or high - log(1 + e^u), and the optimizer moves u.
- `training='multiple_shooting'` of an ordinary equation: `integrate.multiple_shooting`, with its own bounds, its several trajectories and its
  program of what is observed.
- `training='multiple_shooting'` of a stochastic or a delay equation (`sindy/segments.mojo`): the optimizer's steps on the loss of the segments,
  whose starts are trained with the numbers, and continuity_weight times the squared gaps over the same sum of w. All segments are one call of one
  solver. Each path of a stochastic equation has its own start in every segment, and its own gap; where a program reads the time, the segment's
  start is one more state without drift or noise. A delay equation is cut at the multiples of the common measure of its delays (at most 64 parts
  of the smallest): the delayed state of a segment is the state of an earlier one at the same time since its start, or the history, so the segments
  side by side are one ordinary equation (Bellman's method of steps), exact. Delays without a common measure, and more than 1024 states of the
  segments together, are refused in words; 'adjoint' takes them.

Gradients: `universal_predict` in y0 and args, by the solver's adjoint; `universal_fit` of an ordinary equation in y, sigma and a y0 that is not
fitted, by the implicit function theorem, which asks that the gradient of the loss be 0 where the fit ended. By 'multiple_shooting' least squares
say so; by 'adjoint' the stopping test does (`tol`, `n_iter_no_change`): the solution is then asked of `integrate.multiple_shooting` over one
segment from there, and the two losses must agree within `tol`. Refused in words: a fit by 'adjoint' without `tol`, one that its epochs ended, and a
stochastic or a delay equation's. Second derivatives are not offered: the gradients are functions without a rule of their own.

## Compatibility with PySINDy

The same: the names, the constructors' arguments, their order and meaning, the feature names, the equations' text, the defaults of the libraries,
`FiniteDifference`, `STLSQ` and `SINDy`. Different, each for a reason:

- Several trajectories are one array and `lengths`, not a list: it is one array in every language and on a device.
- `initial_guess` is `fit`'s, since an optimizer holds no array of a model's shape; `STLSQ` and `SR3` have it in its place, None alone. `feature_names` is `fit`'s as there, and by name the
  constructor's too, for a model that begins with `coef`.
- `ridge_kw`, `sparse_ind`, `verbose`, `trimming_fraction`, `temporal_grid`, `implicit_terms` and `multiindices` take their defaults alone,
  and `PDELibrary`'s `differentiation_method`, `diff_kwargs`, `is_uniform` and `periodic` None.
- `SR3` stops for each target alone, at an equal share of `tol`, so what all of them still move is below `tol`.
- `SINDyDerivative` has `kind='spline'`, with splrep's own rule for the knots, and `'trend_filtered'`, whose slopes are those between the samples and whose
  curve is free in its height: the penalty is on the same differences, the numbers near the ends are not the same.
- `WeakPDELibrary`'s boxes reach out to the next places of the grid, where PySINDy's shrink to those inside; a function times a derivative is integrated as
  it is. The centres are this library's stream, the same on every device, and `H_xt` is one number.
- `SmoothedFiniteDifference(window_length=, polyorder=)` in the place of `smoother_kws`.
- `CustomLibrary` takes the names of our functions, or `program=` a saved program: a function of the caller's language is never called.
- `simulate` of a discrete-time model answers `t` states, the first of them x0.
- Time is the axis before the last; `axis` of a method serves its own call.
- `random_state` is a fixed seed by default: the same call has the same answer.
- `simulate(integrator=)` takes `integrate.solve_ivp`'s six methods; the default is LSODA with rtol 1.2e-5 and atol 1e-6.

Not offered:

| PySINDy | instead |
|---|---|
| `MIOSR(regression_timeout=)`, its constraints | `max_nodes`, which is the same on every machine; `ConstrainedSR3` holds equalities |
| `WeakPDELibrary(implicit_terms=, multiindices=, num_pts_per_domain=)`, several trajectories | its own multi-indices up to `derivative_order`; one call a trajectory |
| `ConstrainedSR3(inequality_constraints=True)` | each turn would be a quadratic program; equalities alone are held |
| `TrappingSR3`, `StableLinearSR3` | each turn also projects the eigenvalues of a matrix made of the coefficients, and moves the trapping region's centre: neither step is here |
| `SINDyDerivative(kind='kalman')` | a Kalman smoother is another estimate: give `x_dot` |
| trimming (`SR3(trimming_fraction=)`), thresholds a coefficient | - |
