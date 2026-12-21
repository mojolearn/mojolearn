# Eigenvalues of tridiagonal matrices

`mojolearn.linalg.eigh_tridiagonal` and `eigvalsh_tridiagonal` solve the eigenvalue problem of a real symmetric
tridiagonal matrix, with the names and parameters of `scipy.linalg.eigh_tridiagonal` and
`scipy.linalg.eigvalsh_tridiagonal`. The matrix is given by its diagonal `d` and its off-diagonal `e`; nothing of size
n x n is formed. In `identical` mode the answer is the same bits on the CPU and on every GPU.

```python
import numpy as np
from mojolearn import linalg

w, v = linalg.eigh_tridiagonal([2.0, 1.0], [1.0])
# w = [0.381966, 2.618034], the eigenvalues (3 -+ sqrt(5)) / 2, ascending
# v = [[-0.525731, 0.850651], [0.850651, 0.525731]], v[:, i] the unit eigenvector of w[i]

d = 3 * np.ones(4)
e = -np.ones(3)
linalg.eigvalsh_tridiagonal(d, e)                                    # 3 - 2 cos(k pi / 5), k = 1 .. 4
linalg.eigvalsh_tridiagonal(d, e, select='i', select_range=(0, 1))   # the two smallest
linalg.eigvalsh_tridiagonal(d, e, select='v', select_range=(2, 4))   # those in the interval (2, 4]
```

`select='a'` returns every eigenvalue, `select='v'` those in the half-open interval `(min, max]` of `select_range`,
`select='i'` those with indices `min` to `max` inclusive (counted from 0). `eigvals_only=True` returns the eigenvalues
alone; `eigvalsh_tridiagonal` is the same call. `d` of shape `(..., n)` and `e` of shape `(..., n - 1)` may carry
leading batch dimensions, which broadcast as in SciPy: `w` then has the batch's dimensions followed by `(M,)`, and `v`
by `(n, M)`; every matrix of a batch must select the same number of eigenvalues.

The eigenvalues are found by bisection on the Sturm count, which is exact in its decisions, so the eigenvalues come out
ascending and in the same words on every device. The eigenvectors are computed by twisted factorization for float32
input and by inverse iteration for float64 input (vectors of close eigenvalues are made orthogonal to each other).
Float32 input gives float32 results; float64 and integer input give float64 results. These are the same computations
the library's own algorithms use: float32 is the tridiagonal step of `linalg.eigh` on larger matrices and of the
Lanczos solves in `KernelPCA` and the manifold estimators; float64 is the step that computes the Slepian tapers of
`signal.windows.dpss` and the multitaper estimators.

Where the answer differs from SciPy's:

- Each eigenvector's sign is fixed: its entry of largest magnitude is positive (the first such entry on a tie), so
  every device returns the same vector.
- `tol` never makes the answer coarser: every eigenvalue is computed to the default width, which lies within any
  `tol`.
- `lapack_driver='auto'` and `'stebz'` run the bisection described above; `'stemr'`, `'sterf'`, `'stev'` and `'stevd'`
  name LAPACK methods this library does not have and are refused for a matrix larger than 1 x 1 (after SciPy's own
  checks of them); a 1 x 1 matrix answers `d[0]` with any driver, as SciPy does.
- An infinity or NaN in `d` or `e` is refused even with `check_finite=False`.
