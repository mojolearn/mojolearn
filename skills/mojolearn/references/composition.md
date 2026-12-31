# Compose

Choose the highest level that says what you need.

| You need | Use |
|---|---|
| Preparation, a model, a search over settings | `pipeline.Pipeline`, `compose.ColumnTransformer`, `model_selection.GridSearchCV` |
| A network of standard layers | `nn.Sequential` with `configure` and `fit` |
| Your own forward computation, loss or solver chain | `ops.Session`, captured as an `ops.Program` |

Describe each part first: `composable` says whether it is a `member` (an estimator inside another) or a `node` (a call in a
session).

## A session

A session holds tensors on the device. Its operations, the library's functions and its estimators all take and answer
those tensors. The spelling below is Python's; `languages/<language>.md` has the others.

```python
import numpy as np
import mojolearn as ml

signal = np.sin(np.arange(256) / 8).astype(np.float32)

with ml.ops.Session() as s:
    x = s.tensor(signal)
    power = s.sum(s.square(s.fft.rfft(x)), dim=-1)    # fft.rfft answers pairs: real, imaginary
    program = s.capture(inputs=[x], outputs=[power])
    again = program.run(signal)                       # one call for the whole program
```

- Call a function by its path on the session: `s.linalg.solve(a, b)`, `s.integrate.solve_ivp(...)`.
- Make an estimator on the session: `s.PCA(n_components=3)`; its methods and fitted attributes are tensors.
- Read a value back only when the host program needs it: `s.numpy(h)`, `s.scalar(h)`. Each read is a wait.
- `s.function_report()` says where each function ran and what was copied.

## A program

A captured `Program` is the unit to train, save, move and check: `run`, `fit`, `save`, `validate`, `inspect`. A tensor
that is no input becomes a parameter. A saved program loads in any language and on any device with `load_program`.

## A function of your own

Solvers take a program where their reference library takes a function:

```python
with ml.ops.Session(record=False) as c:
    x = c.full([2], 0.0)
    c.capture(inputs=[x], outputs=[c.sum(c.mul(x, x))]).save("bowl.program")

result = ml.optimize.minimize(ml.optimize.UserObjective("bowl.program"), [3.0, 4.0])
```

`describe` states the inputs each solver hands the program and what it must answer. Capture from a session that does not
record. Numbers that change between calls are inputs, given through `args`, not constants.

A solver runs such a program itself, many times at once, and takes these operations only, on tensors of one or two
dimensions, with one output: `add`, `sub`, `mul`, `div`, `pow`, `minimum`, `maximum`, `scale`, `exp`, `log`, `sqrt`,
`sigmoid`, `tanh`, `softplus`, `abs`, `sin`, `cos`, `reciprocal`, `relu`, `erf`, `sum`, `mean`, `matmul`, `transpose`,
`reshape`, `full`, `detach`. Write `scale(x, -1.0)` for `neg`, `mul(x, x)` for `square`, and a product with a constant matrix
of zeros and ones for a slice or a concatenation. Programs you run, train or `scan` yourself take every operation.

## Validate

```python
report = program.validate(training=True)
```

| Part of the report | Do |
|---|---|
| `valid` false, `problems` | fix each: `error` is an identifier, `node` and `op` say where |
| `gradients` | a row for each gradient asked; `no` names the operation that ends it and `arguments_with_rules` |
| `host_crossings` | replace the operation, or accept the copy |
| `guarantees` | `identical` false: `broken_by` names the operation |
| `unverified` | say so in your report |
| `unknown` | say so in your report; only a run can answer it |

It takes `device`, `mode`, `training` and `wrt` (names: `input0`, `parameter1`).
