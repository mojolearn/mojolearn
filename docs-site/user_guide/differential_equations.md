# Stochastic, algebraic, delay and controlled equations, and mechanics

Six modules solve systems that [`integrate.solve_ivp`](optimize.md) does not take:

| Equation | Function |
|---|---|
| With noise, and with jumps: `dy = f(t, y) dt + g(t, y) dW` | `sde.sdeint` |
| Of reacting species, as rates or as counts that jump | `kinetics.ReactionNetwork` |
| With algebraic equations beside the differential ones: `F(t, y, dy/dt) = 0`, or `M dy/dt = f(t, y)` with a singular `M` | `dae.solve_dae` |
| With the state at earlier times: `dy/dt = f(t, y(t), y(t - tau))` | `dde.solve_dde` |
| Driven by a path made from data: `dz = f(t, z) dX` | `cde.cdeint` |
| From an energy that the motion keeps: `q' = dH/dp`, `p' = -dH/dq` | `mechanics.solve_hamiltonian` |

The functions of an equation are saved programs of `mojolearn.ops`, held by a `mojolearn.optimize.UserObjective`, as for
`solve_ivp`: they run on the device inside the solve. A program's first input is the time, its second the state, and its last
ones take the numbers of `args`. Many initial states are solved at once, on the GPU one thread each. All six
solve in float32; `sdeint` without jumps, `solve_dae`, `solve_dde`, `cdeint` and `solve_hamiltonian` also take `dtype='float64'`, and a
recording Session differentiates such a solve in float64 where the arrays that ask for the gradient are float64 tensors
(`Session.tensor(x, dtype='float64')`, `Session.to(x, 'float64')`).
`integrate.forward_sensitivity(dtype='float64')` answers a solution's derivatives in its start and its numbers in float64, and
`dae.solve_dae_vjp(dtype='float64')` the gradient of a float64 `solve_dae`.

## A model written as its equations

`integrate.EquationSystem` writes the program for you, from names and equations:

```python
from mojolearn import integrate, optimize

system = integrate.EquationSystem()
D = system.D
x = system.state("x", 1.0, "m")
v = system.state("v", 0.0, "m/s")
m = system.parameter("m", 2.0, "kg")
k = system.parameter("k", 2.0, "N/m")
c = system.parameter("c", 4.0, "N s/m")
system.equations(D(x) == v, m * D(v) == -k * x - c * v)

model = system.compile()
fun = optimize.UserObjective(model.to_program())
res = integrate.solve_ivp(fun, (0, 2), model.y0, t_eval=[1, 2], args=model.args, rtol=1e-5)
print(res.y[0])              # close to [0.7358 0.4060], (1 + t) exp(-t)
print(model.names("args"))   # m, k, c and their units
```

* An equation states that two sides are equal, in any form. `compile` decides what each one determines, solves for what it can and
  drops it from the state; `model.to_program("observed")` is a program that answers the dropped variables.
* `model.form` says which solver takes it: 0 `integrate.solve_ivp`, 1 `dae.solve_dae` with `mass=model.mass`, 2 `dae.solve_dae`.
* A wrong unit, a missing equation or one too many is refused in words; `system.describe()` prints the whole system and
  `system.structure()` the graph of equations and unknowns with its matching and blocks.
* A system can be a part of others: `circuit.component("r", resistor)` names its quantities `r.…`, and `circuit.connect("r.n", "c.p")` joins
  two connectors, whose variables are declared with `port="across"` (equal when joined) and `port="flow"` (summing to 0).
* Every quantity of the compiled system is in the SI's unit; `y_scale` and `args_scale` lead back to the declared ones.
* For a stiff system of many states pass `method="BDF"` and `jac_sparsity=model.jac_sparsity()`: an implicit step then factors a sparse matrix.
* A fit may move the parameters, so nothing is divided by one that may become 0 while the equations still have a solution. Where that keeps a
  variable in the state, a bound such as `system.parameter("R", 2.0, "ohm", lower=1e-3)` lets it go.

### Constraints: a pendulum in x and y

Equations may bind states to one another. `compile` differentiates such a constraint as often as it must, and keeps it:

```python
from math import pi
from mojolearn import dae, integrate, optimize

system = integrate.EquationSystem()
D = system.D
x, y = system.state("x", 0.6), system.state("y", -0.5)
u, v = system.state("u"), system.state("v")
T, g = system.variable("T"), system.parameter("g", 1.0)
system.equations(D(x) == u, D(y) == v, D(u) == -T * x, D(v) == -T * y - g, x ** 2 + y ** 2 == 1)
print(system.structure().structural_index)            # 3

model = system.compile(fixed=["x", "u"])              # y, v and T are found: -0.8, 0, 0.8
names = list(model.names("states")[0])                # x and u are integrated, y, v and T follow from them
fun = optimize.UserObjective(model.to_program())
res = dae.solve_dae(fun, (0, 1), model.y0, mass=model.mass, args=model.args, rtol=1e-5)
```

* The states that are integrated are chosen for the starting values. On a longer way another choice becomes better:
  `optimize.UserObjective(model.to_program("selection"))`, given as `events` with `terminal=[True]`, ends the solve there, and
  `system.compile(initial_names=names, initial=res.y[:, -1])` chooses anew.
* `index_reduction="projection"` integrates every state and chooses none, so a motion that leaves every choice, a pendulum that swings over, is one
  solve. Give the solver `reset=optimize.UserObjective(model.to_program("projection"))` and `reset_steps=True`: every step then ends on the
  constraint, to rounding.
* `index_reduction="stabilization"` integrates every state too and lets an error of the constraint die out at the rates `alpha` and `beta`.

### Units that are missing

`system.dimensions()` reports what every equation is in, and which names have no unit:

```python
spring = integrate.EquationSystem()
D = spring.D
x, v = spring.state("x", 1.0, "m"), spring.state("v", 0.0, "m/s")
m, k = spring.parameter("m", 2.0, "kg"), spring.parameter("k", 8.0)
spring.equations(D(x) == v, m * D(v) == -k * x)

report = spring.dimensions()
for name, dimension, origin in zip(report.names, report.dimensions, report.origins):
    print(name, dimension, origin)     # ... k kg s^-2 inferred
print(report.problems)                 # '' for each equation that fits
```

A problem names the equation, the term and both dimensions, and all of them are listed, where `compile` stops at the first.

## What a solution should keep

Mass, charge, momentum, energy: a solver knows nothing of them, so how far they move says how good a solution is.
An equation system finds the linear ones itself, and you may declare any other:

```python
spring.conserve("energy", str(m * v ** 2 / 2 + k * x ** 2 / 2))
kept = spring.conserved()
print(list(kept.names), list(kept.shown))                       # ['energy'] [True]: the equations themselves keep it

model = spring.compile(conserved=True)
res = integrate.solve_ivp(optimize.UserObjective(model.to_program()), (0, 10), model.y0, t_eval=list(range(11)), args=model.args, rtol=1e-5)

energy = optimize.UserObjective(model.to_program("conserved"))
names = list(model.names("conserved")[0])
drift = integrate.invariant_drift(res.t, res.y, energy, model.args, names=names, time_axis=-1)
print(drift.values[:, 0], drift.max_drift, drift.relative[-1])  # the energy at each time, and how far it has moved
```

* `integrate.invariant_drift` reads the states any solver answered: `time_axis=-1` for `solve_ivp`, `solve_dae` and `solve_coupled`, `0` for paths of
  `sdeint` and `simulate`, and nothing for `solve_hamiltonian`, whose energy program is the `quantity` as it stands.
* `weights` takes linear quantities in the place of a program: `weights=pairs.structure().conservation_laws` for a reaction network.
* With `grid_axes` the last axes of the states are a grid, and a quantity is its density summed over the cells times `cell`: the mass, momentum and energy
  of a `pde.finite_volume` state are its fields.
* `tol=1e-4` refuses a solution along which a quantity moves by more than that share of its size, and names the quantity and the time.
* A linear quantity is kept to rounding by every Runge-Kutta and multistep method. An energy is not: `solve_ivp` lets it drift by its tolerance, more the longer
  it goes, and a symplectic method of `mechanics` keeps its error bounded.
* In a recording session every answer carries gradients, `max_drift` and `relative` too, so a fit may be made to respect a conservation law.

## Stochastic equations

`sde.sdeint` follows torchsde's function of that name, with `f` and `g` as arguments:

```python
import numpy as np
from mojolearn import ops, optimize, sde

s = ops.Session(record=False)
t, y, a, b = (s.full([1], 0.0) for _ in range(4))
s.capture(inputs=[t, y, a, b], outputs=[s.mul(a, y)]).save("drift.prog")
s.capture(inputs=[t, y, a, b], outputs=[s.mul(b, y)]).save("noise.prog")
drift, noise = optimize.UserObjective("drift.prog"), optimize.UserObjective("noise.prog")

paths = sde.sdeint(drift, noise, np.ones((1000, 1)), [0.0, 0.5, 1.0], [0.5, 0.3], method="milstein", dt=1 / 64, random_state=7)
print(paths.shape)   # (3, 1000, 1): a time, a path, a component

W, U = sde.brownian_interval(0.0, 1.0, n_paths=1000, random_state=7)   # the same paths' Brownian motion over (0, 1)
```

* `noise_type` says what `g` is: `'diagonal'` (the default), `'scalar'`, `'additive'`, `'commutative'` or `'general'`; `sde_type`
  is `'ito'` or `'stratonovich'`.
* `method` is `'euler'`, `'milstein'` or `'srk'` for Ito's integral, and `'midpoint'`, `'heun'`, `'euler_heun'` or `'milstein'` for
  Stratonovich's. `adaptive=True` chooses the steps by `rtol` and `atol`.
* A path depends on `random_state`, its number and the first and last time alone, so another method or another `dt` follows the
  same path, and two solutions of one path can be compared. Without `random_state` the seed is 0.
* `jump_rate` and `jump_effect`, two more programs of the same inputs, make a jump diffusion: how often each kind of jump comes, and what
  it adds to the state.

## Reaction networks

In `mojolearn.kinetics` a network is two matrices of whole numbers, a row a reaction and a column a species: how many of each a reaction takes,
and how many it makes. It can be solved as rate equations, with the noise of the chemical Langevin equation, or as the jump process it is where
counts are small:

```python
from mojolearn import integrate, kinetics

pairs = kinetics.ReactionNetwork(reactants=[[2, 0], [0, 1]], products=[[0, 1], [2, 0]]) # 2 A <-> B
print(pairs.structure().conservation_laws)                                              # [[1 2]]: A + 2 B never changes

fun = optimize.UserObjective(pairs.to_program())
res = integrate.solve_ivp(fun, (0, 1), [100.0, 0.0], args=[0.01, 1.0])                  # the rate equations

counts = pairs.simulate([0.01, 1.0], [100, 0], [0.0, 0.5, 1.0], n_paths=1000, random_state=1)
print(counts.shape)                                                                     # (3, 1000, 2)
```

* A reaction's rate is mass action, or by `rate_laws` `'michaelis_menten'` or `'hill'`; `propensities` takes a program of your own.
* `method` is `'direct'` or `'next_reaction'`, both exact, or `'tau_leaping'`, which takes many reactions at once where counts are large.
* For stiff kinetics give `solve_ivp` the pattern `structure().jac_sparsity`, as a sparse array.
* The rate equations carry gradients in the rates. A path of counts has none; with `return_score=True` the gradient of an expectation is
  estimated in a recording session from `mean(f(counts) * exp(log_ratio))`, the counts detached. The estimate varies widely by nature, the
  more so the more reactions fire: take many paths, and take a constant near the mean off `f`.

## Differential-algebraic equations

`dae.solve_dae` takes the residual `F(t, y, yp)`, or with `mass` the right-hand side `f(t, y)`, and answers what `solve_ivp` does:

```python
from mojolearn import dae

s = ops.Session(record=False)
t, y = s.full([1], 0.0), s.full([1, 2], 0.0)
s.capture(inputs=[t, y], outputs=[s.matmul(y, s.tensor([[-1.0, 1.0], [0.0, -1.0]]))]).save("pair.prog")   # (-y1, y1 - y2)

fun = optimize.UserObjective("pair.prog")
res = dae.solve_dae(fun, (0, 1), [1.0, 0.0], mass=[[1, 0], [0, 0]], t_eval=[0, 1])   # y1' = -y1, 0 = y1 - y2
print(res.y)         # close to [[1. 0.3679] [1. 0.3679]]
```

The start is made consistent first: here `y2` becomes 1, which the second equation asks.
`dae.consistent_initial_conditions` answers that state and its slopes alone. `method` is `'Radau'` (the default) or `'BDF'`, both
for stiff systems. A system whose index is above 1 is refused; differentiate its algebraic equations in the time first.
`reset`, `event_times` and `reset_steps` are `solve_ivp`'s: a reset writes the differential components, and the algebraic ones are found again at the
event's time, so its values for them may be guesses.

## Delay equations

`dde.solve_dde` takes the history, a program of the time that answers the state up to the start, and the delays:

```python
from mojolearn import dde

s = ops.Session(record=False)
t, y, late = (s.full([1], 0.0) for _ in range(3))
s.capture(inputs=[t, y, late], outputs=[s.scale(late, -1.0)]).save("late.prog")                       # y'(t) = -y(t - 1)
s.capture(inputs=[t], outputs=[s.add(s.scale(t, 0.0), s.full([1], 1.0))]).save("before.prog")        # y = 1 up to 0

f, history = optimize.UserObjective("late.prog"), optimize.UserObjective("before.prog")
res = dde.solve_dde(f, history, (0, 2), 1.0, t_eval=[1, 2])
print(res.y)         # close to [[0. -0.5]]
```

`delays` is a number, an array with one for each delayed state, or a program of the time, the state and `args` that answers
them. Steps end where the delays carry the kink of the start, so the solution keeps its accuracy across it. `method` is `'RK45'`,
`'RK23'` or `'DOP853'`; `events`, `terminal`, `direction`, `reset` and `event_times` are `solve_ivp`'s, and their programs take the delayed
states too. The equation reads a reset again a delay after it, and a step ends there.

## Controlled equations and irregular series

`cde` follows torchcde. A series becomes a path, missing values (NaN) and uneven times included, and the path drives the equation. The
program of `cde.cdeint` answers a matrix: a row for each component of the state, a column for each channel of the path.

```python
from mojolearn import cde

s = ops.Session(record=False)
t, z = s.full([1], 0.0), s.full([1], 0.0)
s.capture(inputs=[t, z], outputs=[s.scale(z, 1.0)]).save("field.prog")                                # dz = z dX

X = cde.LinearInterpolation(cde.linear_interpolation_coeffs([[0.0], [np.nan], [0.5]]))
z = cde.cdeint(X, optimize.UserObjective("field.prog"), [1.0], [0.0, 2.0])
print(z)             # close to [[1.] [1.6487]]: exp(X(2) - X(0))
```

`cde.NeuralCDE` is a ready model for such series. Give the time as one of the channels:

```python
x = np.random.default_rng(0).normal(size=(64, 20, 3)).astype(np.float32)
x[:, :, 0] = np.arange(20)                                                                             # the time
x[:, 5:9, 1] = np.nan                                                                                  # not observed
label = (x[:, -1, 2] > x[:, 0, 2]).astype(np.int32)

path = cde.hermite_cubic_coefficients_with_backward_differences(x)
model = cde.NeuralCDE(3, 8, 2, loss="cross_entropy", epochs=20, random_state=0).fit(path, label)
print(model.predict(path).shape)                                                                       # (64, 2)
```

* `natural_cubic_coeffs` is smoother but reads the whole series; `hermite_cubic_coefficients_with_backward_differences` and
  `linear_interpolation_coeffs(x, rectilinear=0)` read no later value than they need, for predictions made as the data come in.
* `cde.logsig_windows` shortens a long series: a row of log-signatures for each window, a path for `interpolation='linear'`.
* `cdeint(..., adjoint='continuous')` takes the gradient by a second solve backward in time, which keeps no step: for a long solve asked at a
  few times. The default is the exact derivative of the steps taken.
* In a recording session a whole fit is differentiable: `neural_cde_fit`'s last weights in its first ones, the paths and the targets.
* `NeuralCDE(..., dtype='float64')` holds, fits and answers in float64, from float64 paths made with `dtype='float64'`.

## Equations with a learned term

`integrate.UniversalDE` is an equation of which a part is stated and the rest is a neural network, `dy/dt = physics(t, y, p) + network(y, w)`.
`fit` learns the network's weights and the physical numbers from observations of the solution:

```python
from mojolearn import integrate

s = ops.Session(record=False)
t, y, a = (s.full([1], 0.0) for _ in range(3))
s.capture(inputs=[t, y, a], outputs=[s.mul(a, y)]).save("growth.prog")                                 # the stated term, a y

times = np.linspace(0, 8, 33)
seen = 2 / (1 + 19 * np.exp(-times))                                                                   # y' = y - y^2 / 2
model = integrate.UniversalDE(optimize.UserObjective("growth.prog"), hidden_layer_sizes=[8], physics_args=[1.0], epochs=200)
model.fit(times, seen[None], [0.1])
print(model.predict(times, [0.1]).shape)                                                               # (1, 33)
```

* `y` has a row for each component and a column for each time. An observation that was not made is NaN, so the times may be uneven and
  components may be seen at different ones. `sigma` holds the errors of the observations, and `observe`, a program of the state, says what was
  measured when it was not the state itself.
* `args_fixed` marks the numbers that are known; `args_lower` and `args_upper` bound the others.
* Several trajectories of one equation are fitted together: `y0` with a row each, and `y` with a first axis of them.
* `training='adjoint'` takes an optimizer's steps on the gradient of the whole solution, for networks of any size. With `tol` it stops once the
  loss no longer falls.
* `training='multiple_shooting'` cuts the time into segments with starts of their own and makes them join, so a first guess need not be careful.
  An ordinary equation with few numbers is fitted by least squares, in a few steps. An equation with noise (`diffusion`) or delays (`delays` and
  `history`) is fitted by the optimizer; the delays then need a common measure, as 0.5 and 1.25 have.
* `to_program('network')` is the learned term as a program. Its values at the observed states, given to `sindy.SINDy().fit` as `x_dot`, become
  a formula, and `SINDy.refine` fits the formula's numbers to the observations again through the solver.

## Motion that keeps an energy

`mechanics.solve_hamiltonian` takes the energy `H(t, q, p, args)` of a system and follows `q' = dH/dp`, `p' = -dH/dq`. The state is `q`, then `p`:

```python
from mojolearn import mechanics

s = ops.Session(record=False)
t, q, p = (s.full([1], 0.0) for _ in range(3))
s.capture(inputs=[t, q, p], outputs=[s.scale(s.add(s.mul(p, p), s.mul(q, q)), 0.5)]).save("spring.prog")      # (p^2 + q^2) / 2

y = mechanics.solve_hamiltonian(optimize.UserObjective("spring.prog"), [1.0, 0.0], [0.0, 0.1])
print(y[1])          # close to [0.995 -0.09975]
```

* The methods are symplectic: the error of the energy stays bounded over long times, where an ordinary solver's grows. `'leapfrog'` (the
  default), `'symplectic_euler'` and `'ruth3'` need an energy `T(p) + V(q)`; `'implicit_midpoint'` takes any, solves an equation a step and is symplectic to
  that equation's tolerance, `tol`. `order=4`, `6` or `8` makes a more accurate step of
  `'leapfrog'` or `'implicit_midpoint'`.
* `integrate.invariant_drift(t, y, hamiltonian, args)` answers the energy at every time and how far it has moved.
* `step_size` is the longest step between two times of `t`; without it there is one step between them. Times evenly apart keep all steps equal.
* `adjoint='reversible'` takes the gradient without keeping the steps: it undoes them. An undone state is off by rounding, which grows with time in
  a chaotic system; more times in `t` keep it closer.

`mechanics.HamiltonianNN` learns the energy itself, from states and their derivatives:

```python
rng = np.random.default_rng(0)
state = rng.uniform(-2, 2, size=(400, 2)).astype(np.float32)                                            # q, p
slope = np.stack([state[:, 1], -np.sin(state[:, 0])], axis=1)                                           # a pendulum: q' = p, p' = -sin(q)

model = mechanics.HamiltonianNN(1, 32, separable=True, epochs=500, learning_rate=0.01, random_state=0).fit(state, slope)
path = model.solve([1.0, 0.0], np.linspace(0, 10, 101), method="leapfrog")
print(path.shape)                                                                                      # (101, 2)
```

`mechanics.LagrangianNN` learns from coordinates, velocities and accelerations, where the momenta are not known. Its Lagrangian is `mass * |v|^2 / 2`
plus the network (`mass=1` keeps the first accelerations finite, `mass=0` is the network alone). Its `predict` answers
accelerations; a program that calls `lagrangian_nn_predict` is the right-hand side with which `integrate.solve_ivp` follows the learned motion.

## Steady states, tipping points and oscillations

`integrate.continuation` follows the steady states of `dy/dt = f(y, args)` as one number of `args` moves, and says where they turn back, lose their
stability or start to oscillate:

```python
s = ops.Session(record=False)
t, y, p = (s.full([1], 0.0) for _ in range(3))
s.capture(inputs=[t, y, p], outputs=[s.sub(p, s.mul(y, y))]).save("tipping.prog")                     # y' = p - y^2
fun = optimize.UserObjective("tipping.prog")

branch = integrate.continuation(fun, [1.0], [1.0], direction=-1, p_max=1.0)
print(list(branch["point_kind"]), branch["point_parameter"])                                            # ['fold'] close to [0.]
print(branch["n_unstable"][0], branch["n_unstable"][branch["length"][0] - 1])                           # 0 1: stable, and unstable past the fold
```

* The answers have a place for each of `max_steps + 1` points; those past `length` are NaN. `y0` or `args` with a row each follow many branches at once.
* `point_kind` is `'fold'`, `'hopf'` (an oscillation starts), `'branch'` (another branch crosses) or `'period_doubling'`. `point_normal_form` is below 0
  at a Hopf point whose oscillation starts softly and is stable, above 0 where it does not.
* To go on along the other branch, start there: `y0=point_y`, `args` with `point_parameter` in its place, `tangent0=point_direction`, and after a Hopf
  point `kind='periodic_orbit'` with `period=point_period`. An orbit's `eigenvalues` are its Floquet multipliers.
* `kind='fold'` or `'hopf'` with `parameter2` follows such a point in two numbers of `args`: the edge of a region of stability.
* `integrate.bifurcation_point` finds one such point near a guess and its derivatives `dparameter` in the other numbers; in a recording session its
  `parameter`, `y` and `period` carry gradients, so a tipping point can be moved to where it is wanted.
* `n_unstable` counts the directions that are unstable beyond the error of their eigenvalue, `n_undecided` those too near to the limit to say: at a fold
  there is one, at a Hopf point two. `tol_stability` widens that margin.
* `solver='krylov'` follows a state of many thousands by products with the Jacobian. It finds folds and Hopf points; `message` says what it did not look
  for, and at how many points the eigenvalues did not converge.
* A step longer than `dsmax` is never taken; a smaller one misses less, as two bifurcations of one kind inside one step cancel each other.

## Gradients

In a recording session each solution carries gradients with respect to the initial state and `args`, for a controlled equation the
path and the series it was made from, and for a delay equation the history's numbers: the exact derivative of the steps taken, not a difference. Fitting an equation to data is a training loop:

```python
s = ops.Session(record=True)
y0 = s.tensor(np.full((256, 1), 1.0, np.float32))
theta = s.tensor(np.array([0.1, 0.3], np.float32), requires_grad=True)
ys = s.sde.sdeint(drift, noise, y0, [0.0, 1.0], theta, dt=1 / 32)     # the first example's programs
s.backward(s.mean(ys))
print(s.grad(theta))
```

`sde.sdeint_vjp`, `dae.solve_dae_vjp`, `dae.consistent_initial_conditions_vjp`, `dde.solve_dde_vjp`, `cde.cdeint_vjp` and `mechanics.solve_hamiltonian_vjp` answer the same gradients
without a session, given the gradient in the solution.
