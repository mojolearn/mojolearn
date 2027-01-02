# Optimization

The `mojolearn.optimize` module solves linear programs, quadratic programs and smooth minimization
problems. The calls follow `scipy.optimize` and OSQP.

| Problem | Function |
|---|---|
| Minimize `c @ x` subject to linear constraints and bounds | `optimize.linprog` |
| Minimize `1/2 x'Px + q'x` subject to `l <= Ax <= u` | `optimize.solve_qp` |
| Minimize a function of several variables from a starting point | `optimize.minimize` (BFGS, L-BFGS-B, CG, Newton-CG, TNC, Powell, Nelder-Mead, SLSQP, COBYLA, COBYQA) |
| Minimize a function of one variable | `optimize.minimize_scalar` |
| Find a root of a function of one variable | `optimize.root_scalar`, `brentq`, `bisect`, `newton` |
| Find many roots or minima of one variable at once | `optimize.elementwise.find_root`, `find_minimum` |
| Fit a model to data | `optimize.curve_fit` |
| Minimize a sum of squared residuals, with bounds or a robust loss | `optimize.least_squares` |
| Minimize the length of `A x - b` over `x >= 0` | `optimize.nnls` |
| Follow a system `dy/dt = f(t, y)` from its state at one time | `integrate.solve_ivp`, `odeint` |
| Solve `dy/dx = f(x, y)` with conditions at both ends | `integrate.solve_bvp` |
| Integrate a function | `integrate.quad`, `dblquad`, `tplquad`, `nquad`, `quad_vec`, `cubature`, `tanhsinh`, `qmc_quad` |
| Sum a series | `integrate.nsum` |

## A linear program

Minimize `-x1 - 2 x2` subject to `x1 + x2 <= 4`, `x1 + 3 x2 <= 6` and `x >= 0`:

```python
import numpy as np
from mojolearn import optimize

c = np.array([-1.0, -2.0])
A_ub = np.array([[1.0, 1.0],
                 [1.0, 3.0]])
b_ub = np.array([4.0, 6.0])

result = optimize.linprog(c, A_ub=A_ub, b_ub=b_ub)
print(result.x)       # [3. 1.]
print(result.fun)     # -5.0
print(result.slack)   # [0. 0.]   both constraints are tight
```

The result is an `OptimizeResult` with scipy's fields: `x`, `fun`, `success`, `status`, `message`, `nit`,
`slack`, `con`, and the duals as `result.ineqlin.marginals` and `result.eqlin.marginals`. Without
`bounds=`, every variable is at least zero, as in scipy; `bounds=(1, None)` gives every variable the same
bounds. scipy's method names `highs` (the default), `highs-ds`, `highs-ipm` and `simplex` all run this library's
simplex method, which answers the same vertex on every device; `pdlp` runs PDLP, a first-order
method for large problems: the primal-dual hybrid gradient iteration with PDLP's adaptive step size and restarts.

## A quadratic program

`optimize.solve_qp(P, q, A, l, u)` returns a `QPResult`: the solution `x`, the duals `y`, and `info` with
the status, the iteration count, the objective value and the residuals. The tolerances and step settings
(`eps_abs=`, `eps_rel=`, `rho=`, `max_iter=`) have OSQP's names and defaults.

## Your own objective

`optimize.minimize` takes the name of a built-in objective, or an objective you wrote as an `ops` program
and wrapped in `UserObjective`; see [Compose your own models](custom_models.md) for writing one. A Python function is not
accepted: the minimization runs inside the library and does not call back into Python. The gradient is always the
exact one of the objective or the program.

```python
from mojolearn import optimize

result = optimize.minimize("rosenbrock", [-1.2, 1.0])   # BFGS, SciPy's choice without bounds
print(result.x)         # close to [1. 1.]
print(result.hess_inv)  # the approximate inverse Hessian, (2, 2)
```

Bounds are taken by L-BFGS-B, TNC, SLSQP, trust-constr, Powell, Nelder-Mead, COBYLA and COBYQA; linear constraints by
SLSQP, trust-constr, COBYLA and COBYQA. COBYLA and COBYQA read values only, no gradient, and suit a function whose
gradient is of no use. The trust-region methods (`trust-constr`, `dogleg`, `trust-ncg`, `trust-krylov`, `trust-exact`) use the
Hessian: the library forms it exactly from the objective or the program, so you give none.

A constraint that is not linear is another program, given as `eq_constraint` (its values are 0 at the solution) or
`ineq_constraint` (its values are at least 0); `method="SLSQP"`, the default with constraints, takes them, and so do
`"COBYLA"` and `"COBYQA"`.
`optimize.Bounds` and `optimize.LinearConstraint` return the arrays that `bounds` and `constraints` take.

## Roots of several functions

For `root`, `fsolve` and `fixed_point` the program answers as many values as it takes:

```python
from mojolearn import ops, optimize

s = ops.Session(record=False)
x = s.full([2], 0.0)
c = s.tensor([4.0, 9.0])
f = s.sub(s.mul(x, x), c)                     # x0^2 - 4, x1^2 - 9
s.capture(inputs=[x], outputs=[f]).save("squares.prog")

squares = optimize.UserObjective("squares.prog")
print(optimize.fsolve(squares, [1.0, 1.0]))   # [2. 3.]
print(optimize.root(squares, [1.0, 1.0], method="krylov").x)
```

The Jacobian is the program's own, exact. `x0` may hold one start a row: the starts are solved at once.

## Many roots or minima of one variable at once

`optimize.elementwise` has SciPy's `find_root`, `find_minimum`, `bracket_root` and `bracket_minimum`. The function is a program of
`x` and one number of each array of `args`; the arrays broadcast, and each element is a problem of its own that stops by itself.

```python
import numpy as np
from mojolearn import ops, optimize

s = ops.Session(record=False)
x = s.full([1], 1.0)
c = s.full([1], 1.0)
s.capture(inputs=[x, c], outputs=[s.sub(s.mul(x, x), c)]).save("square.prog")   # x^2 - c

square = optimize.UserObjective("square.prog")
found = optimize.elementwise.find_root(square, (0.0, 3.0), args=(np.array([1.0, 4.0]),))
print(found.x)         # [1. 2.]
print(found.status)    # [0 0]
```

Where you know no interval that holds a root, `bracket_root(f, xl0).bracket` is the `init` of `find_root`, and
`bracket_minimum(f, xm0).bracket` that of `find_minimum`. In a recorded session the answers have their derivatives in `args`, so a
model can be trained through a root.

## A global minimum

`differential_evolution`, `dual_annealing`, `basinhopping`, `shgo`, `direct` and `brute` search for the lowest of many
minima. They take SciPy's arguments and a `UserObjective`. `rng` is a seed; without one the search uses a fixed seed, so
two calls return the same answer.

```python
s = ops.Session(record=False)
x = s.full([2], 0.0)
c = s.tensor([1.0, -2.0])
d = s.sub(x, c)
s.capture(inputs=[x], outputs=[s.sum(s.mul(d, d))]).save("bowl.prog")

bowl = optimize.UserObjective("bowl.prog")
result = optimize.differential_evolution(bowl, [(-5, 5), (-5, 5)])
print(result.x)         # close to [ 1. -2.]
```

`differential_evolution` evaluates a whole generation at once and `brute` a whole grid, which is where a GPU helps.
`basinhopping` and `dual_annealing` take minimize's methods for their local searches (`method`, `tol`). `shgo` takes a
constraint as `(fun, lb, ub)`, where `fun` is a program, and SciPy's `options` that say when to stop.

## Functions of one variable, and fitting a curve

The other functions take the same `UserObjective`. For `minimize_scalar`, `root_scalar`, `brentq`, `bisect` and
`newton` its program takes one value and answers one:

```python
from mojolearn import ops, optimize

s = ops.Session(record=False)
x = s.full([1], 0.0)
two = s.tensor([2.0])
f = s.sum(s.sub(s.mul(x, x), two))            # x^2 - 2
s.capture(inputs=[x], outputs=[f]).save("square.prog")

square = optimize.UserObjective("square.prog")
print(optimize.brentq(square, 0.0, 2.0))      # 1.4142135
print(optimize.newton(square, 1.5, fprime=True))   # the program's own derivative
```

For `least_squares` the program answers the vector of residuals. For `curve_fit` its first input is the data and its
other inputs are the parameters, and it answers the model at every point:

```python
points = s.full([3], 0.0)
a = s.full([1], 0.0)
b = s.full([1], 0.0)
line = s.add(s.mul(points, a), b)             # a x + b
s.capture(inputs=[points, a, b], outputs=[line]).save("line.prog")

popt, pcov = optimize.curve_fit(optimize.UserObjective("line.prog"), [0.0, 1.0, 2.0], [1.0, 3.0, 6.0])
print(popt)     # [2.5  0.8333333]
```

Where x has errors too, `odr` fits the same kind of model by orthogonal distance regression. Its program takes the parameters first,
then x:

```python
from mojolearn import odr

s.capture(inputs=[a, b, points], outputs=[line]).save("line_odr.prog")
model = odr.Model(optimize.UserObjective("line_odr.prog"))
data = odr.RealData([0.0, 1.0, 2.0], [0.0, 2.0, 1.0], sx=1.0, sy=1.0)
fit = odr.ODR(data, model, beta0=[1.0, 1.0]).run()
print(fit.beta)     # [1. 0.]
print(fit.delta)    # the errors of x: [0. 0.5 -0.5]
```

`brentq`, `bisect` and `newton` return the root alone; with `full_output=True` an object follows it that holds the
iterations, the evaluations, whether the method converged, why it stopped and the method's name. `nan_policy="omit"` makes `curve_fit` leave out
the points that hold a NaN.

SciPy's older names (`fmin`, `fmin_bfgs`, `fmin_l_bfgs_b`, `fmin_slsqp`, `brent`, `leastsq` and the others) take the same
`UserObjective` and return SciPy's tuples.

These functions compute in float32. The solves of one variable, `least_squares`, `curve_fit`, `leastsq` and `nnls` run
on the CPU for every device.

## Initial value problems

`integrate.solve_ivp` follows SciPy's. The right-hand side is a program whose first input is the time, whose second is
the state and whose others, if any, take the numbers of `args`; it answers the state's derivative:

```python
from mojolearn import integrate, ops, optimize

s = ops.Session(record=False)
t = s.full([1], 0.0)
y = s.full([1], 0.0)
rate = s.full([1], 0.0)
s.capture(inputs=[t, y, rate], outputs=[s.mul(y, rate)]).save("decay.prog")      # y' = rate y

decay = optimize.UserObjective("decay.prog")
res = integrate.solve_ivp(decay, (0, 4), [2.0], t_eval=[0, 1, 2, 4], args=(-0.5,))
print(res.y)        # close to [[2. 1.213 0.7358 0.2707]]

many = integrate.solve_ivp(decay, (0, 4), [[1.0], [2.0], [3.0]], t_eval=[4], args=(-0.5,))
print(many.y.shape)  # (3, 1, 1): three initial states at once, on the GPU side by side
```

`method` is `RK45` (the default), `RK23`, `DOP853`, or `Radau` or `BDF` for a stiff problem. `LSODA` begins with the Adams
methods and changes to BDF, and back, as the problem turns stiff or stops being so. Those last three read the Jacobian:
the program's own, exact one, or `jac`, another program with the same inputs or a constant `(n, n)` array.
Without `t_eval` the answer is at the solver's own steps; with many initial states `res.t` and `res.y` are then lists
with one array for each state. `events` is one more program with the same inputs that answers one value for each event:
`res.t_events` and `res.y_events` hold where each value crosses zero, `direction` chooses the crossings that count and
`terminal` those that end the integration, at once or after a count; each is one value or a list with one for each
event. The state is float32, so `rtol` is at
least 1.2e-5.

### State resets and modes

A ball that bounces, a switch, a dose: `reset` is a program with the same inputs that answers the state after an event, a row of
`n` values for each event, and the integration goes on from there.

```python
s = ops.Session(record=False)
t, y = s.full([1], 0.0), s.full([1, 2], 0.0)                                             # y = (height, speed)
fall = s.add(s.matmul(y, s.tensor([[0.0, 0.0], [1.0, 0.0]])), s.tensor([[0.0, -2.0]]))
s.capture(inputs=[t, y], outputs=[fall]).save("fall.prog")
s.capture(inputs=[t, y], outputs=[s.matmul(y, s.tensor([[1.0], [0.0]]))]).save("floor.prog")       # the height
s.capture(inputs=[t, y], outputs=[s.mul(y, s.tensor([[0.0, -0.5]]))]).save("bounce.prog")          # half the speed, upward

fall, floor, bounce = (optimize.UserObjective(name + ".prog") for name in ("fall", "floor", "bounce"))
res = integrate.solve_ivp(fall, (0, 2.25), [1.0, 0.0], events=floor, direction=-1, reset=bounce)
print(res.t_events[0])   # close to [1. 2.]
print(res.y_resets[0])   # close to [[0. 1.] [0. 0.5]]: the states after the landings
```

* `event_times` are times at which the state is reset whatever it is. They count as one more event, the last: `reset` answers one more
  row for all of them, or one for each. Without `reset` the method only begins anew there, for a right-hand side that jumps.
* `reset_steps=True` applies the last row of `reset` at the end of every step as well: a projection onto what the equations keep and the steps lose
  little by little, such as the length of a pendulum or an energy. The steps and their order stay as they are. Each answered state is taken
  through it, `y0` is not.
* A mode is a component of `y` whose rate is 0. The right-hand side, `events` and `reset` read it, and a reset changes it.
* Events at one time are applied in their order. `y` at an event's time is the state before it.
* Where an event's times accumulate, as those of a ball that comes to rest, the integration ends with `status` -1 and a message; the answer
  up to there is kept.
* Each of many initial states has its own events.

`integrate.forward_sensitivity` takes `reset`, `event_times` and `reset_steps` too, and in a recording session the gradients of both functions go through
them, with respect to the initial state, or many of them, `args` and `event_times`: they count that an event's own time moves (the saltation
matrix). An event whose value only touches zero has no derivative and is refused. `dae.solve_dae` takes the three as well and
`dde.solve_dde` the first two, without a gradient.

### Large stiff systems

A differential equation on a grid or a mesh has many unknowns, and each depends on a few others. Give that part as a sparse matrix, `linear`, and
only the rest as `fun`: `solve_ivp` integrates `mass y' = linear y + fun(t, y)` and makes no dense matrix.

```python
import numpy as np
from mojolearn import integrate, sparse

n = 400                                                                           # the heat equation on n inner points
heat = sparse.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(n, n), format="csr")
start = np.sin(np.pi * np.arange(1, n + 1) / (n + 1))
res = integrate.solve_ivp(None, (0, 2e4), start, method="BDF", t_eval=[2e4], rtol=1e-4, atol=1e-6, linear=heat)
print(res.y.max())   # close to 0.293
```

* `linear_solver` is `'sparse'`, a factorization whose ordering is made once, or `'gmres'`, `'bicgstab'` or `'cg'`, which need only products:
  `linear` may then be a `LinearOperator`. `preconditioner` is `'jacobi'` or `'ilu'`, or give your own as `M`.
* `mass` is a sparse matrix too. An empty row makes its equation algebraic, and the start is made consistent with it.
* If `fun` couples the unknowns, `jac_sparsity` says which; it may be sparse.
* `method="ARK324L2SA"` takes `linear` and `fun_implicit` implicitly and `fun` explicitly. `"ETDRK4"` and `"ExponentialEuler"` solve the
  linear part exactly; they are for diffusion and other matrices with negative real eigenvalues. Where the eigenvalues have imaginary parts
  too, the steps are kept short enough for them, and a larger `contour_points` (16, at most 32) allows longer ones.
* `integrate.solve_ivp_vjp` answers the gradient in `y0` and `args`, and with `matrix_gradients=True` in the numbers that `linear` and `mass` store.
  In a recording session `solve_ivp` carries all of them.
* `integrate.forward_sensitivity` takes `linear`, `jac_sparsity`, `linear_solver` and `preconditioner` too, for one state or a batch.
* A large state takes no `events`, `reset` or `event_times`: integrate from one reset to the next, a call each.

## Integrals of a function

The integrand is a program too: its first inputs are the variables of integration, in SciPy's order, and its others take
the numbers of `args`.

```python
from mojolearn import integrate, ops, optimize

s = ops.Session(record=False)
x = s.full([1], 0.0)
minus = s.tensor([-1.0])
s.capture(inputs=[x], outputs=[s.exp(s.mul(s.mul(x, x), minus))]).save("bell.prog")   # exp(-x^2)

bell = optimize.UserObjective("bell.prog")
value, error = integrate.quad(bell, -float("inf"), float("inf"))
print(value)                                                    # close to 1.77245, the square root of pi

many = integrate.tanhsinh(bell, 0.0, [1.0, 2.0, float("inf")])  # three integrals at once
print(many.integral)                                            # close to [0.74682 0.88208 0.88623]
```

`quad` takes break points (`points`) and the weights `cos`, `sin` (also up to infinity), `cauchy`, `alg`, `alg-loga`,
`alg-logb` and `alg-log`; with `complex_func=True` the program answers a real and an imaginary part. The limits of
`dblquad`, `tplquad` and `nquad` are numbers or programs of the outer variables; `nquad` also takes tolerances, a limit
and break points of each variable's own. `quad_vec` and `cubature` integrate a
program with many values, `cubature` over a box; `nsum` adds up a series; `qmc_quad` averages over the points of a
`stats.qmc` engine and gives the same answer on every call unless you pass one of another seed.

These functions compute in 64-bit arithmetic, the program's values too, so SciPy's default tolerances are met. A number
written in a program (`scale`'s factor, `full`'s value, the exponent of `pow`, `add`'s `alpha`) keeps its float64 digits;
an array made with `Session.tensor` is float32, so pass a constant that needs more digits with `full` or in `args`.

`integrate.solve_bvp` solves a system with conditions at both ends, in 64-bit arithmetic too. `fun` is a program of `x`,
`y` and, if there are any, the unknown parameters `p`; `bc` one of `y(a)`, `y(b)` and `p` that answers what must be
zero. The result has SciPy's fields; `sol` holds the coefficients and nodes of the cubic spline, and
`interpolate.PPoly(res.sol["c"], res.sol["x"])(t)` is the solution at the times `t`.

`integrate.odeint` takes SciPy's older arguments (`func(y, t)`, `y0`, `t`) and returns the states at `t`, a row a time. It
runs `LSODA`; with `full_output=True` a dict says for each time which method was at work, how many steps were taken and
when the method last changed. `tcrit` names times where the function jumps: a step ends on each.

## Interpolation

`mojolearn.interpolate` has SciPy's interpolation, computed in float64 with the same bits on every device. SciPy's classes
have SciPy's names, arguments and methods:

```python
import numpy as np
from mojolearn import interpolate

x = np.array([0.0, 1.0, 2.0, 3.0])
y = x ** 3

spline = interpolate.CubicSpline(x, y)
spline(1.5)                    # 3.375
spline(1.5, 1)                 # the slope, 6.75
spline.derivative()(1.5)       # 6.75
spline.integrate(0, 3)         # 20.25
spline.c, spline.x             # what the fit made

points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
surface = interpolate.LinearNDInterpolator(points, [0.0, 1.0, 2.0])
surface([[0.25, 0.5]])         # [1.25]
X, Y = np.meshgrid([0.0, 0.25], [0.0, 0.5])
surface(X, Y)                  # one value a point of the mesh
interpolate.griddata(points, [0.0, 1.0, 2.0], (X, Y))    # the same
```

`CubicSpline`, `CubicHermiteSpline`, `PchipInterpolator`, `Akima1DInterpolator`, `PPoly`, `BPoly`, `BSpline`,
`UnivariateSpline`, `InterpolatedUnivariateSpline`, `LSQUnivariateSpline`, `BarycentricInterpolator`,
`LinearNDInterpolator` and `CloughTocher2DInterpolator` do their work once, when they are made. `interp1d`,
`RegularGridInterpolator`, `RBFInterpolator`, `NearestNDInterpolator` and `KroghInterpolator` hold the data and compute at
each call: ask for many points in one call. `make_interp_spline`, `make_lsq_spline` and `make_smoothing_spline` return a
`BSpline`. The other language packages have the same classes.

`extend`, `add_xi`, `set_yi` and `set_smoothing_factor` change the object in Python, as SciPy's do. In the other languages
they return the changed object and leave the first one as it is.

```python
curve = interpolate.BarycentricInterpolator([0.0, 1.0], [0.0, 1.0])
curve.add_xi([2.0], [4.0])     # now the parabola through three points
curve(3.0)                     # 9.0
```

SciPy's functions are here too, under SciPy's names:

```python
interpolate.interp1d(x, y, kind="cubic")([0.5, 2.5])     # [0.125, 15.625]

tck = interpolate.splrep(x, y)                           # t, c, k and the residual
interpolate.splev(1.5, (tck.t, tck.c, tck.k))
```

| Data | Classes and functions |
|---|---|
| A curve through points | `interp1d`, `interp`, `CubicSpline`, `PchipInterpolator`, `Akima1DInterpolator`, `make_interp_spline` |
| Values and slopes | `CubicHermiteSpline`, `KroghInterpolator`, `krogh_interpolate` |
| Noisy points | `make_smoothing_spline`, `UnivariateSpline`, `splrep` with `s`, `make_lsq_spline` on your own knots |
| One polynomial | `BarycentricInterpolator`, `barycentric_interpolate`, `lagrange`, `pade` |
| A rectangular grid | `RegularGridInterpolator`, `interpn`: `linear`, `nearest`, `slinear`, `cubic`, `quintic`, `pchip` |
| Scattered points | `LinearNDInterpolator`, `CloughTocher2DInterpolator`, `RBFInterpolator`, `NearestNDInterpolator`, `griddata` |

`LinearNDInterpolator` and `griddata(method="linear")` interpolate over the points' Delaunay triangulation, in two to ten
dimensions; `CloughTocher2DInterpolator` and `griddata(method="cubic")` lay a smooth surface over it in the plane. Where
points lie on one circle, as every cell of a square grid does, more than one triangulation is right: Mojolearn cuts such a
polygon from its lowest row, so SciPy's values inside it can differ.

The knots of a smoothing spline (`splrep` with `s` above 0, `UnivariateSpline`) are found by Mojolearn's own rule, so they
are not FITPACK's; the curve meets the same condition, a residual of `s` within a thousandth. `make_smoothing_spline`
without `lam` picks the parameter by generalized cross-validation and returns it.

For a closed curve, `make_interp_spline(x, y, bc_type="periodic")` joins its ends smoothly; evaluate it with
`extrapolate="periodic"`. `make_lsq_spline` fits by QR; `method="norm-eq"` costs less and keeps
half as many digits on nearly dependent data. `RBFInterpolator` on n points holds an n x n matrix: for many thousands of
points give `neighbors`.
