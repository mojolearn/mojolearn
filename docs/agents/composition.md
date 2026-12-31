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
| `sde.sdeint` | the time, the state, then the numbers of `args` | the drift, and in a second program the diffusion |
| `dde.solve_dde` | the time, the state, each delayed state, then `args` | the state's derivative |
| `cde.cdeint` | the time, the state, then the numbers of `args` | a matrix, a row for each component of the state and a column for each channel of the path |
| `dae.solve_dae` with `mass` | the time, the state, then the numbers of `args` | the mass matrix times the state's derivative |
| `odr.odr`, `odr.Model` | the parameters, x, then the numbers of `extra_args` | the model at every observation |
| `control.ilqr`, `control.MPC` | the state, the control, then the numbers of `args` (the final cost: the state, then `args`) | the next state, and in a second program the stage's cost |
| `sparse.linalg.LinearOperator` | a vector, then the numbers of `args` | the matrix times the vector |
| `differentiate.derivative` | one x, then a number of each array of `args` | one value |
| `differentiate.jacobian`, `check_gradient` | the variables, then the numbers of `args` | the values (`hessian`: one) |
| `bayes.UserModel` (the program's path itself) | the parameters | the log density |

Its derivatives are exact and need nothing from you.

A solver runs such a program itself, for many points at once. It has one output, tensors of one or two dimensions, and these
operations: `add`, `sub`, `mul`, `div`, `pow`, `minimum`, `maximum`, `scale`, `exp`, `log`, `sqrt`, `sigmoid`, `tanh`,
`softplus`, `abs`, `sin`, `cos`, `reciprocal`, `relu`, `erf`, `sum`, `mean`, `matmul`, `transpose`, `reshape`, `full` and
`detach`. A program you run, train or `scan` yourself takes every operation of a session.

## Gradients

With `Session(record=True)`, `backward` goes through tensor operations, functions and solvers alike. `differentiable_in` in
`mojolearn describe` lists the arguments a gradient reaches. `vjp`, `jvp` and `hvp` give products with the Jacobian and the
Hessian; `create_graph=True` makes a gradient differentiable again.

## Keep work on the device

- Read values back once, at the end.
- Put the loop inside: `Program.fit` for training, `scan` for a recurrence, `while_loop` for a loop that ends by a condition.
- Give many starts, paths or right sides as one batch. `mojolearn search "" --facets batched` lists what takes one.
