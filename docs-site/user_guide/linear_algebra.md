# Linear algebra

`mojolearn.linalg` has the dense linear algebra under the names and parameters of `numpy.linalg` and
`scipy.linalg`. Every function gives the same bits on the CPU and on every GPU in `identical` mode.

| Use | Names |
|---|---|
| Products | `matmul`, `matmul_bf16`, `matmul_int8`, `matmul_int15` |
| Factorizations | `qr`, `eigh`, `svd`, `svdvals`, `cholesky`, `cho_factor`, `lu_factor` |
| Solves | `solve`, `lstsq`, `solve_triangular`, `cho_solve`, `lu_solve` |
| Matrix exponential | `expm`, `expm_multiply` |

## Triangular and Cholesky solves

```python
import numpy as np
from mojolearn import linalg

a = np.array([[3, 0, 0, 0], [2, 1, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1]], dtype=np.float32)
x = np.asarray(linalg.solve_triangular(a, [4, 2, 4, 2], lower=True))   # [4/3, -2/3, 8/3, -4/3]

A = np.array([[4, 2], [2, 5]], dtype=np.float32)
U = np.asarray(linalg.cholesky(A))                  # [[2, 1], [0, 2]], A = U.T @ U
c, low = linalg.cho_factor(A)
y = np.asarray(linalg.cho_solve((c, low), [2, 1]))   # [0.5, 0]
```

`solve_triangular` reads only the triangle `lower` names (the upper one by default), solves `a x = b` or, with
`trans='T'`, `a.T x = b`, and with `unit_diagonal=True` takes the diagonal as ones; it also solves stacks of matrices
of shape `(..., M, M)` against right-hand sides that broadcast as SciPy's do. `cholesky` and `cho_factor` read
one triangle too and also factor a stack of matrices of shape `(..., M, M)`; `cho_solve` takes the pair `cho_factor`
returns and broadcasts stacks of factors and right-hand sides as SciPy does. In other languages the pair is two
arguments, `c` and `lower`.

These functions run the `Cholesky` estimator's factorization and solve, with no ridge added: `Cholesky` keeps a
fitted factor for repeated solves, its log-determinant and the default ridge; the functions answer one factor or one
solution. Each substitution step is one fused multiply-add and each diagonal a correctly rounded division, in a fixed
order, so the answer does not depend on the device or on how many right-hand sides are solved together.

The computation is float32: float64 input is converted once and the result is float32. A matrix that is not
positive definite raises `LinAlgError`, as in SciPy; so does an exactly zero diagonal in `solve_triangular`.
`overwrite_a` and `overwrite_b` are accepted and never write your arrays. With `check_finite=False` the check for an
infinity or NaN is skipped, as in SciPy.
