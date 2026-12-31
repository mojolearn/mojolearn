# Sparse identification of nonlinear dynamics (`mojolearn.sindy`)

Finds equations of motion x' = Theta(x, u) C in measured states: Theta a table of candidate features, C sparse. The names are PySINDy's; what is
the same and what is not stands in one place, "Compatibility with PySINDy" below. Code: `src/sindy/`; schema:
`src/core/schema/functions/sindy.json`; verify tests: `src/core/schema/verify_lanes.d/sindy_w1292.json`; recipe: `recipes/identify_lorenz`; the unit
`sindy`.

| public name | what it answers |
|---|---|
| `SINDy(optimizer, feature_library, differentiation_method, ...)`: `fit`, `predict`, `score`, `simulate`, `equations`, `coefficients`, `get_feature_names`, `to_program` | the model (`fit_model`, `predict_model`, `score_model`, `simulate_model`, `model_equations`, `model_coefficients`, `model_feature_names`, `model_program`) |
| `PolynomialLibrary`, `FourierLibrary`, `IdentityLibrary`, `CustomLibrary`, `ConcatLibrary`, `TensoredLibrary`, `GeneralizedLibrary`, `PDELibrary`: `transform`, `get_feature_names` | the candidate features (`polynomial_library`, .., `library_transform`, `library_feature_names`) |
| `FiniteDifference`, `SmoothedFiniteDifference`, `SpectralDerivative`: a call `(x, t)` | the derivative of samples (`finite_difference`, .., `differentiate`) |
| `STLSQ`, `SR3`, `ConstrainedSR3`, `SSR`, `FROLS`, `EnsembleOptimizer`: `fit(theta, y)` | the sparse regression (`stlsq`, .., `sparse_regression`) |
| `library_transform_vjp`, `sparse_regression_vjp`, `fit_model_vjp`, `predict_model_vjp`, `score_model_vjp` | what a recorded call of each runs backward |

An object of the first three kinds is one uint32 array (the words of `sindy/words.mojo` PK_*): a call takes the object or its array, in every
language. A model is its coefficients, one row a state, and the settings it was made with.

## The features (`sindy/library.mojo`, `sindy/cells.mojo`)

A library is a list of operations in postfix order, so libraries of libraries need no recursion. Over the inputs of a call (the states, the
controls, a field's derivatives in space) it becomes a list of features, each a PRODUCT OF FACTORS: a whole power of an input, f(number x
input) for f of a saved program's operations, or a number a saved program answers. One body evaluates every library, and one takes a gradient
back: for a feature f_1 .. f_m the slope of each factor times the others.

A `PDELibrary` differentiates the field along each axis by the same band a time derivative is, of second order, for every multi-index up to
`derivative_order`.

## The derivative

Every sample has a window along the axis and its weights: Fornberg's recurrence for any spacing and order; at an end of a trajectory the window
is the first or the last d + order samples. `SmoothedFiniteDifference` first applies the least squares polynomial of a window (Savitzky and
Golay); the features are then taken from the smoothed states too. The transposed product reads the same weights. `SpectralDerivative` is the
derivative of the trigonometric interpolant as a circulant matrix: O(n^2) products a column of a trajectory, no transform.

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
| `SSR` | one feature out a step (the smallest coefficient, or the one whose loss costs least); the best step by error + kappa cond(Theta) terms |
| `FROLS` | one feature in a step, the one that takes most off the error, by the columns of a Cholesky factor; the same choice of the step |
| `EnsembleOptimizer` | any of the others but `ConstrainedSR3` over drawn samples (`bagging`), fewer features (`library_ensemble`) or both: the median or the mean |

cond(Theta) is from Jacobi's rotations of G. Model m of an ensemble draws its samples from stream m of the seed and the features it leaves out
from stream n_models + m.

## THE GRADIENT

Of a fit, the CHOICE of features stands still (it is constant between the values at which a feature enters or leaves); on the features chosen
the coefficients solve M c = r.

- Least squares and ridge: M = G + alpha I (alpha 0 where refitted), r = b, over the features whose coefficient is not 0.
- SR3 at its fixed point (`unbias=False`). L1: b - G c = lam sign(c) where c is not 0; the relaxed coefficient u equals c + nu lam sign(c) there and
  is (b - G c)_i nu elsewhere, so M has 1 / nu on the diagonal of the features that are 0. L0: the same without lam. L2: M = G + 2 lam / (1 + 2 lam
  nu) I for u, and c = u / (1 + 2 lam nu).

With gbar the gradient that reached c: M l = gbar, and from dG = dTheta' Theta + Theta' dTheta, db = dTheta' y + Theta' dy,

    ybar = Theta l,        Thetabar = (y - Theta u) l' - (Theta l) u'

a row a sample. Thetabar goes back through the features to x and u, ybar to a given x_dot or through the transposed difference to x. The
backward makes G once and one factor a target; it does not fit again.

A prediction is linear in C; the score is R^2, whose slope is by the quotient rule. A SIMULATION of a continuous model has the adjoint equations,
integrated by `integrate.solve_ivp` over the model's program from each answered time back to the one before; of a discrete-time one the steps
taken back. The gradient of a whole refinement is then either `simulate`'s in `coef`, or `solve_ivp`'s in `args` of
`to_program(path, coefficients_as_args=True)`.

NO GRADIENT, refused in words: of an `EnsembleOptimizer`, of `ConstrainedSR3`, of `normalize_columns=True` with `unbias=False`, and of a simulation
with controls (use `to_program` and `solve_ivp`). A library over a program that calls a library function is refused where it is made.

## The model in time

`simulate` writes the model as a saved program (`sindy/program.mojo`) and calls `integrate.solve_ivp` through the C interface. A row of controls a
time is linear between two times, one call an interval; one row is held. A discrete-time model is one launch.

## Compatibility with PySINDy

The same: the names, the constructors' arguments, their order and meaning, the feature names, the equations' text, the defaults of the libraries,
`FiniteDifference`, `STLSQ` and `SINDy`. Different, each for a reason:

- Several trajectories are one array and `lengths`, not a list: it is one array in every language and on a device.
- `feature_names` is the constructor's. `initial_guess` is `fit`'s, since an optimizer holds no array of a model's shape.
- `SSR` and `FROLS` choose for each target alone, and `SR3` stops for each target alone.
- `SmoothedFiniteDifference(window_length=, polyorder=)` in the place of `smoother_kws`.
- `CustomLibrary` takes the names of our functions, or `program=` a saved program: a function of the caller's language is never called.
- `simulate` of a discrete-time model answers `t` states, the first of them x0.
- Time is the axis before the last; `axis` of a method serves its own call.
- `random_state` is a fixed seed by default: the same call has the same answer.
- `simulate(integrator=)` takes `integrate.solve_ivp`'s six methods; the default is LSODA with rtol 1.2e-5 and atol 1e-6.

Not offered:

| PySINDy | instead |
|---|---|
| `MIOSR` | it needs a mixed-integer QUADRATIC program; `optimize.milp` solves linear ones. `SSR(criteria='model_residual')` and `FROLS` choose subsets by the error |
| `WeakPDELibrary` | the integrals over drawn subdomains are a table of their own: smooth the field first (`SmoothedFiniteDifference`), or give your own table and targets to `sparse_regression` |
| `ConstrainedSR3(inequality_constraints=True)`, `TrappingSR3`, `StableLinearSR3` | equalities alone are held |
| `SINDyDerivative` (total variation, spline, Kalman) | differentiate by `interpolate.make_smoothing_spline(..).derivative()` and give `x_dot` |
| trimming (`SR3(trimming_fraction=)`), thresholds a coefficient | - |
