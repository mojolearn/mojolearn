# Stochastic, algebraic and delay equations

Three modules solve systems that [`integrate.solve_ivp`](optimize.md) does not take:

| Equation | Function |
|---|---|
| With noise: `dy = f(t, y) dt + g(t, y) dW` | `sde.sdeint` |
| With algebraic equations beside the differential ones: `F(t, y, dy/dt) = 0`, or `M dy/dt = f(t, y)` with a singular `M` | `dae.solve_dae` |
| With the state at earlier times: `dy/dt = f(t, y(t), y(t - tau))` | `dde.solve_dde` |

The functions of an equation are saved programs of `mojolearn.ops`, held by a `mojolearn.optimize.UserObjective`, as for
`solve_ivp`: they run on the device inside the solve. A program's first input is the time, its second the state, and its last
ones take the numbers of `args`. Many initial states are solved at once, on the GPU one thread each. All three solve in float32.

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
`'RK23'` or `'DOP853'`; `events`, `terminal` and `direction` are `solve_ivp`'s.

## Gradients

In a recording session each solution carries gradients with respect to the initial state and `args`, and for a delay equation the
history's numbers: the exact derivative of the steps taken, not a difference. Fitting an equation to data is a training loop:

```python
s = ops.Session(record=True)
y0 = s.tensor(np.full((256, 1), 1.0, np.float32))
theta = s.tensor(np.array([0.1, 0.3], np.float32), requires_grad=True)
ys = s.sde.sdeint(drift, noise, y0, [0.0, 1.0], theta, dt=1 / 32)     # the first example's programs
s.backward(s.mean(ys))
print(s.grad(theta))
```

`sde.sdeint_vjp`, `dae.solve_dae_vjp`, `dae.consistent_initial_conditions_vjp` and `dde.solve_dde_vjp` answer the same gradients
without a session, given the gradient in the solution.
