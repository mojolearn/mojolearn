# Composition: one program from many parts

Everything composes in one of three ways. Take the first that says what you need.

## Estimators inside estimators

A `Pipeline`, a `ColumnTransformer`, a search and every meta-estimator take estimators as settings, and are estimators
themselves:

```python
import mojolearn as ml

model = ml.pipeline.Pipeline([
    ("scale", ml.preprocessing.StandardScaler()),
    ("classify", ml.linear_model.LogisticRegression()),
])
search = ml.model_selection.GridSearchCV(model, {"classify__C": [0.1, 1.0, 10.0]}, cv=5)
```

## Layers

`nn.Sequential` stacks layers, trains them with `configure` and `fit`, and also gives its loss and gradients one batch at a
time with `loss_and_grads` and `apply_gradients`.

## Sessions and programs

An `ops.Session` keeps tensors on the device. Tensor operations, the library's functions and its estimators are called on it
and answer tensors, so any of them can feed any other:

```python
import numpy as np
import mojolearn as ml

samples = np.random.default_rng(0).standard_normal((64, 8)).astype(np.float32)

with ml.ops.Session() as s:
    x = s.tensor(samples)
    pca = s.PCA(n_components=3)                  # an estimator of the session
    pca.fit(x)
    z = pca.transform(x)
    distance = s.sqrt(s.sum(s.square(z), dim=1))
    print(s.numpy(distance).shape)               # one read, at the end
```

`capture(inputs, outputs)` turns the operations between two sets of tensors into a `Program`. It runs in one call, trains with
`fit`, saves with `save`, and a saved one loads with `load_program` in any language, on a GPU or on the CPU.

## A function of your own

The library does not call back into your language. Where a reference library takes a function, give a saved program wrapped in
`optimize.UserObjective`:

| Solver | The program takes | and answers |
|---|---|---|
| `optimize.minimize`, `differential_evolution` | the variables | one value |
| `optimize.least_squares` | the variables | the residuals |
| `optimize.curve_fit` | the data, then the parameters | the model at every point |
| `integrate.solve_ivp` | the time, the state, then the numbers of `args` | the state's derivative |
| `integrate.solve_ivp`, `forward_sensitivity` with `events`, `reset` | the same | a number for each event; the state after each event, a row an event |
| `integrate.multiple_shooting`, `integrate.UniversalDE` | as `solve_ivp` | the state's derivative |
| `pde.method_of_lines` | the time, each of `terms` at all the nodes, then the numbers of `args` | the rate of change at all the nodes |
| `mechanics.solve_hamiltonian` | the time, the coordinates, the momenta, then the numbers of `args` | the energy, one value |
| `neuralops.PINN` | the points, the network's values, each of `derivatives`, a row a point | what is 0 where the equation holds, a row a point |
| `statespace.ensemble_kalman_inversion` | the parameters, then `args` | what would be measured |
| `sensitivity.identifiability`, `profile_likelihood` | the parameters | the residuals |
| `sde.sdeint` | the time, the state, then the numbers of `args` | the drift, and in a second program the diffusion |
| `dde.solve_dde` | the time, the state, each delayed state, then `args` | the state's derivative |
| `cde.cdeint` | the time, the state, then the numbers of `args` | a matrix, a row for each component of the state and a column for each channel of the path |
| `pde.reaction_diffusion` (`reaction`) | the time, the species at one point, then the numbers of `args` | each species' rate there |
| `pde.navier_stokes_2d`, `navier_stokes_3d` (`forcing_program`) | the time, a point's place (x, y, z), then the numbers of `args` | the forcing there: of the vorticity (one number), or of the velocity (three) |
| `pde.navier_stokes_2d`, `navier_stokes_3d` (`closure`) | the time, the velocity's gradient at a point (4 numbers or 9, row by row), then the numbers of `args` | as many: a stress whose divergence is added |
| `dae.solve_dae` with `mass` | the time, the state, then the numbers of `args` | the mass matrix times the state's derivative |
| `odr.odr`, `odr.Model` | the parameters, x, then the numbers of `extra_args` | the model at every observation |
| `control.ilqr`, `control.MPC` | the state, the control, then the numbers of `args` (the final cost: the state, then `args`) | the next state, and in a second program the stage's cost |
| `sparse.linalg.LinearOperator` | a vector, then the numbers of `args` | the matrix times the vector |
| `differentiate.derivative` | one x, then a number of each array of `args` | one value |
| `differentiate.jacobian`, `check_gradient` | the variables, then the numbers of `args` | the values (`hessian`: one) |
| `bayes.UserModel` (the program's path itself) | the parameters | the log density |

Its derivatives are exact and need nothing from you.

### Which optimizer

State what is true of the problem, and `catalog.solvers` answers the optimizers that fit it, the best first, and why each other one
does not:

```sh
mojolearn solvers "bounds,least_squares" --dimension 12
mojolearn solvers "costly,noisy,bounds" --dimension 3 --json
```

| Property | True when |
|---|---|
| `bounds`, `linear_constraints`, `nonlinear_constraints` | the variables are limited so |
| `integer`, `manifold` | some variables are whole numbers; they are a point of a sphere, a rotation, a subspace |
| `least_squares`, `linear_residuals`, `curve`, `errors_in_x` | the objective is a sum of squares; of residuals linear in the variables; a curve is fitted to points; whose places have errors too |
| `linear`, `quadratic`, `convex` | the objective has this form |
| `no_gradient`, `noisy` | `Program.validate(wrt=["input0"])` finds no gradient; the values are rough |
| `costly`, `many_minima`, `many_problems`, `robust` | few evaluations can be made; the lowest of several minima is wanted; many problems are solved together; some residuals are outliers |
| `many_variables` | a matrix of the variables' count by their count is too much to hold or to factor |
| `outside` | the value comes from an experiment or another program |

Leave out what does not hold. An empty text is a smooth function without limits. `--dimension` is the count of variables: a method is
left out above it only where its memory is then past what it can address, such as an n by n matrix above 46,340 variables. For a
problem that is large but below that, say `many_variables`.

A solver runs such a program itself, for many points at once. It has one output, tensors of one or two dimensions, and these
operations: `add`, `sub`, `mul`, `div`, `pow`, `minimum`, `maximum`, `scale`, `neg`, `square`, `exp`, `log`, `sqrt`, `sigmoid`, `tanh`,
`softplus`, `abs`, `sin`, `cos`, `reciprocal`, `relu`, `erf`, `where`, `eq`, `not_equal`, `greater`, `greater_equal`, `less`, `less_equal`,
`sum`, `mean`, `matmul`, `transpose`, `reshape`, `slice` (`y[0:1]`),
`cat`, `pad`, `full` and `detach` (`mojolearn describe optimize.UserObjective` has them as data, under `program_operations`). An input that the answer does not use is allowed, and the numbers of `args` may be one input or
several: their count alone must agree. A Python number beside a tensor keeps the tensor's shape, as in PyTorch: `2.0 * y` and `y - 1.0`
have the shape of `y`. `cat` joins tensors of one count of axes: `y[0:1]` keeps the axis that `y[0]` drops. It may also call the library's own functions, such as `bayesopt.acqf_value` or `pce.polynomial_value`. A program you run, train or `scan` yourself takes every operation of a session.

## Gradients

With `Session(record=True)`, `backward` goes through tensor operations, functions and solvers alike. `differentiable_in` in
`mojolearn describe` lists the arguments a gradient reaches. `vjp`, `jvp` and `hvp` give products with the Jacobian and the
Hessian; `create_graph=True` makes a gradient differentiable again.

## One program for many units, and programs of derivatives

Write the computation for ONE unit (one simulation, one example, one starting point), capture it, and transform the program.
Each transform answers another `Program` of the same session, which you run, save, optimize and transform again. The names
and parameters are JAX's, with the program as the receiver:

| Method | It answers the program of |
|---|---|
| `program.vmap(in_axes=0, out_axes=0, axis_size=None)` | the same computation on `axis_size` units at once (None: as many as each run's arrays hold): one more axis on every mapped input and on every output |
| `program.grad(argnums=0)` | the gradient of the program's one number |
| `program.jacrev(argnums=0)`, `program.jacfwd(argnums=0)` | the Jacobian, shape (output's, input's), by reverse or by forward mode |
| `program.hessian(argnums=0)` | the second derivative, shape (output's, input's, input's) |
| `program.jvp()`, `program.vjp()` | (inputs, tangents) -> (output, J t) and (inputs, cotangent) -> (output, J^T u) |

```python
with ml.ops.Session(record=False) as s:
    x = s.tensor(np.zeros((1, 2), dtype=np.float32))
    f = s.capture(x, s.sum(s.mul(x, x)))             # f(x) = the sum of x * x, for one unit
    many = f.vmap(axis_size=1000)                     # 1000 units in one run
    per_unit_gradients = f.grad().vmap(axis_size=1000)
    print(f.vmap_report(axis_size=1000))              # which operation is batched how, before anything runs
```

- Without `axis_size` the count of units is read from the mapped inputs of each run, which must agree; such a program is run,
  taken by `vjp_if`, `run_if` and the loops, and mapped again. Give `axis_size` for a program that is saved, inspected, fitted
  or differentiated, for `vmap_report`, and where no input is mapped. `in_axes=[0, None]` maps the first input and keeps the
  second.
- What does not depend on a mapped input runs once, whatever the count of units.
- `vmap_report` says the route of every operation: `a` elementwise and `b` an axis shifted (one launch for all units), `c`
  and `d` a library function that declares itself elementwise or batched, `e` written once a unit inside the one program.
  An operation that draws random numbers or writes its operands is refused by name.
- A solver written for one problem is mapped over many: a program that calls `integrate.solve_ivp` (with `t_eval`),
  `optimize.minimize` or `optimize.root` and is mapped over its initial state or start holds ONE call (route `d`), the
  solver's own launch across the problems; `linalg.qr`, `svd`, `svdvals`, `inv` and `det` likewise over stacked matrices.
  A call in another form (a mapped `args`, `solve_ivp` without `t_eval` or with events, `root` with `method='lm'`) is
  written once a unit (route `e`).
- A gradient through a route `d` call (`vjp_if` of the mapped program) is served: `optimize.root` and `optimize.minimize`
  by the rule of one start, once a start, an argument the starts share (`args`, the bounds) getting the sum;
  `integrate.solve_ivp` by its continuous adjoint, so the call says `adjoint='continuous'` (the form of many states keeps
  no steps, which the default derivative of an explicit method replays).
- A convolution (`conv2d`, `conv1d`), the pools (over one, two or three axes, with their options, and the adaptive ones)
  and `cross_entropy` of class codes are batched in one launch too (route `b`): the units are folded into the operation's
  own batch axis, and with a mapped kernel into its groups. `layer_norm` and `rms_norm` with mapped weights are written from
  their parts. A mean of `cross_entropy` with class weights, or with `ignore_index` over integer ids, is written once a
  unit.
- A library function that takes a batch of problems and is called with one already, in a program that is then mapped, is
  written once a unit (route `e`): three units of a call on two problems are three calls on two problems. An array that
  the units share is best handed over as a tensor: one written into the call as numbers can make it route `e`.
- Bits: each unit of a mapped program has the bits of the unmapped program on that unit for elementwise operations, sums,
  means, pools and every operation that moves words. A product of matrices (`matmul`, `linear`) and a convolution have
  them where the inner dimension (for a convolution: channels times the kernel's taps) is at most 64; with a longer one
  the mapped product follows the product kernel's own rule for its larger shape, the same on every device. A mapped
  `cross_entropy` of integer class ids with `reduction='mean'` or `'sum'` adds the same terms in another order than the
  unmapped one (`reduction='none'` and float class codes have the same bits). `vmap_report` says it for your program and
  your count of units: `"same_bits"` is true for an operation whose mapped value has, a unit, the bits of the unmapped
  program on that unit, and the report's own `"same_bits"` is true when every operation's is.
- A solver's gradient through one mapped call of `integrate.solve_ivp` needs `t_eval` given as a tensor.
- `grad`, `jacrev`, `jacfwd`, `hessian`, `jvp` and `vjp` are served for programs written from the operations listed under
  "A function of your own" and from softmax, log_softmax, linear, where, the comparisons, gelu, silu, leaky_relu, elu, the
  hard sigmoid and swish, clamp and the squared, absolute and logistic losses (one output, tensors of one or two
  dimensions); each can be applied to its own answer, so `program.grad().grad()` is a second derivative. `argnums` may be
  a list for the Jacobians and the Hessian (one output for each input; for the Hessian one for each pair). Any other
  operation is refused by name.
- At a kink a derivative program answers what `backward` answers: `relu`, `abs` and the absolute loss 0 at 0,
  `leaky_relu` and `elu` their lower slope at 0, `clamp` passes at its bounds, `minimum` and `maximum` give half to each
  operand at a tie, and `pow` of two tensors answers 0 into the base where the exponent is 0 and 0 into the exponent
  where the base is 0 and the exponent is not negative. A second derivative is that of the side the point is on.
- Per-example gradients of a network with shared weights: `loss.grad(argnums=w).vmap(in_axes=[0, 0, None], axis_size=n)`
  for a loss program of (x, y, weights).
- For a program that calls the library (`Session.function`, a solver), the gradient is taken when the program runs
  (`vjp_if`). Per-unit gradients of such a program: `program.vmap(...)`, then `vjp_if` with a seed of ones.
- Second derivatives in a recording session (`backward(create_graph=True)`, `Session.hvp`, `Session.jvp`) pass through
  tensors of any rank: `permute`, sums and maxima over axes, the batched `matmul`, `cat`, slices, `take` and `index`,
  `embedding`, `conv2d`, `conv1d`, `max_pool2d` and `avg_pool2d`, `gelu` in both forms, `mish`, `prelu`, `pow` of two
  tensors, `minimum`, `maximum`, `expand`, `pad`, `cumsum`, `lgamma` and `digamma`. Not served, refused by name: a
  convolution or a pool over a volume, batch norm, and a third derivative through `digamma`.

## Keep work on the device

- Read values back once, at the end.
- Put the loop inside: `Program.fit` for training, `scan` for a recurrence, `while_loop` for a loop that ends by a condition.
- Give many starts, paths or right sides as one batch. `mojolearn search "" --facets batched` lists what takes one.
