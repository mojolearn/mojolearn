# Optimization

The `mojolearn.optimize` module solves linear programs, quadratic programs and smooth minimization
problems. The calls follow `scipy.optimize` and OSQP.

| Problem | Function |
|---|---|
| Minimize `c @ x` subject to linear constraints and bounds | `optimize.linprog` |
| Minimize `1/2 x'Px + q'x` subject to `l <= Ax <= u` | `optimize.solve_qp` |
| Minimize a smooth function from a starting point | `optimize.minimize` (L-BFGS-B, Nelder-Mead, SLSQP) |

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
bounds.

## A quadratic program

`optimize.solve_qp(P, q, A, l, u)` returns a `QPResult`: the solution `x`, the duals `y`, and `info` with
the status, the iteration count, the objective value and the residuals. The tolerances and step settings
(`eps_abs=`, `eps_rel=`, `rho=`, `max_iter=`) have OSQP's names and defaults.

## Your own objective

`optimize.minimize` takes the name of a built-in objective, or an objective you wrote as an `ops` program
and wrapped in `UserObjective`; see [Compose your own models](custom_models.md) for writing one. A Python function is not
accepted: the minimization runs inside the library and does not call back into Python.
