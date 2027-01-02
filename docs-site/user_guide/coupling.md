# Coupled problems

Heat strains a bar, a fluid moves a wall, a reaction runs where a substance spreads: two solvers, each with a state of its own, that need
each other's answer. `mojolearn.coupling` advances both and exchanges what they write.

| Task | Function |
|---|---|
| Advance two solvers that exchange at given times | `coupling.solve_coupled` |
| Write both as one equation, for `integrate.solve_ivp` or `optimize.root` | `coupling.coupled_program` |
| Carry a field from one mesh to another | `coupling.transfer_matrix` |

## Two participants

A participant is a saved program of `mojolearn.ops`. It takes the time, its own state and what it reads of the other, and answers its
state's rate of change. Here each of two numbers moves by the other, `y1' = y2` and `y2' = -y1`:

```python
import numpy as np
from mojolearn import coupling, ops, optimize

s = ops.Session(record=False)
t, u, r = (s.full([1], 0.0) for _ in range(3))
s.capture(inputs=[t, u, r], outputs=[s.scale(r, 1.0)]).save("first.prog")
s.capture(inputs=[t, u, r], outputs=[s.scale(r, -1.0)]).save("second.prog")
first, second = optimize.UserObjective("first.prog"), optimize.UserObjective("second.prog")

res = coupling.solve_coupled(first, second, [1.0, 0.0], np.linspace(0, 1, 11), n_first=1)
print(res.y[:, -1])            # close to [0.5403 -0.8415], cos(1) and -sin(1)
print(res.converged.all())     # True
```

- `y0` holds the first participant's `n_first` numbers, then the second's. `t` holds the times of the exchange.
- What a program answers behind its state's numbers is what it writes for the other, a flux for example. Without any it writes its state.
- `first_kind="step"` takes a program `g(t, h, u, r, args)` that answers the state after a step of length `h`: an implicit step of your
  own, or an equation without a time, as an elasticity that follows a temperature.
- `first_kind="linearly-implicit"` is for a stiff or large participant, `M u' = L u + f(t, u, r, args)`: the program answers `f`, and `first_linear` and
  `first_mass` are `L` and `M`, sparse as `fem.assemble_matrix` answers them, which an implicit step then solves with. An empty row of `M` is an equation without
  a time, and an `M` without any entry a participant that has none. Each step is a linearly implicit Euler step, `(M - h L) u1 = M u0 + h f(t + h, u0, r, args)`:
  of first order, with no limit on `h` from a stiff `L`, so `first_substeps` is chosen for accuracy, and twice as many halve the error. The same for the second
  participant.
- `first_substeps` and `second_substeps` give each its own step inside a window. `waveform="linear"` lets it follow the line between what it
  reads at the window's two ends.

To exchange a quantity that must not be lost, such as heat or mass, between participants of different steps, let one write the amount that has passed so
far, a state of its own whose rate is the flux, and let the other, a `"step"`, take up the difference since its last step. A flux taken at the end of a
window does not add up to what has passed in it.

## Explicit or implicit

`scheme="serial-explicit"` and `"parallel-explicit"` advance each participant once a window. That is cheap, and it can blow up where the
coupling is strong, however short the windows. `"serial-implicit"`, the default, and `"parallel-implicit"` repeat the window until what each reads
is what the other writes, to `rtol`. `acceleration` makes that quick: `"IQN-ILS"` learns from the passes before, `"aitken"` adapts one
factor, `"constant"` moves by `relaxation`. `res.iterations` counts the passes.

Where both are rates, they can be solved as one equation instead, with the error control and the stiff methods of `solve_ivp`:

```python
from mojolearn import integrate

joined = optimize.UserObjective(coupling.coupled_program(first, second, 1, 1))
print(integrate.solve_ivp(joined, (0, 1), [1.0, 0.0], t_eval=[1.0]).y[:, 0])   # close to [0.5403 -0.8415]
```

Two finite element forms on one mesh join in the same way, in one block system. Each takes the point, its own field and gradient and then the other's, and
answers the coefficients of the test function and of its gradient. Here a bar's temperature stretches it:

```python
from mojolearn import fem

s = ops.Session(record=False)
x, field, slope, other = s.full([1], 0.0), s.full([1, 1], 0.0), s.full([1, 1], 0.0), s.full([1, 2], 0.0)
flux = s.matmul(slope, s.tensor([[0.0, 1.0]]))                                      # the row (0, slope)
s.capture(inputs=[x, field, slope], outputs=[flux]).save("heat.prog")
strained = s.sub(flux, s.matmul(other, s.tensor([[0.0, 1.0], [0.0, 0.0]])))         # the row (0, slope - temperature)
s.capture(inputs=[x, field, slope, other], outputs=[strained]).save("bar.prog")
heat, bar = optimize.UserObjective("heat.prog"), optimize.UserObjective("bar.prog")

both = optimize.UserObjective(coupling.coupled_program(heat, bar, 1, 1, kind="form", gdim=1))
mesh = fem.create_interval(2)
res = fem.solve(both, mesh.points, mesh.cells, [0, 2, 3], [0.0, 1.0, 0.0], spaces=[[1, 1], [2, 1]])
print(res.u[5])                # close to 0.5: the temperature x stretches the bar by x^2 / 2
```

With `part="diagonal"` the same call makes the `preconditioner_program` for an iterative `linear_solver`.

## Splitting one equation

With `scheme="strang"` or `"lie"` both programs advance the same state in turn, each by the step that suits it, and read nothing of each
other: a diffusion and a reaction, or an advection and a diffusion. The error of `"strang"` falls with the square of the window, that of `"lie"`
with the window.

## From one mesh to another

`to_first` and `to_second` are the matrices that make what one reads of what the other writes. `transfer_matrix` makes them for triangles,
tetrahedra and intervals:

```python
T = coupling.transfer_matrix([0.0, 1.0, 3.0], [[0, 1], [1, 2]], [0.5, 2.5])
print(T.data)                  # [0.5  0.5  0.25 0.75]: the weights of each target point's two neighbours
```

- `method="linear"` takes the field's value at each point, exactly for a linear field: for temperatures and displacements. A point outside the mesh has the
  value at the mesh's closest point; `outside="error"` refuses it.
- `method="projection"`, with the target's cells too, keeps the integral over the region that both meshes cover: for densities and fluxes.
- The transpose of the matrix made from the target to the source carries loads, and keeps their sum.

## Gradients

In a recording session `y` and `interface` carry gradients in `y0`, `args`, `read0` and the numbers of the transfers. Through an implicit window
they are those of the converged solution: one more iteration of the same kind, whose cost does not depend on how the solution was reached.
`coupling.solve_coupled_vjp` answers them without a session. Starts `(B, n)` and `args` `(B, k)` are solved at once, so a study over uncertain
numbers is one call.
