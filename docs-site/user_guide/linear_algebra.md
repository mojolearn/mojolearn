# Linear algebra

`mojolearn.linalg` has the dense linear algebra under the names and parameters of `numpy.linalg` and
`scipy.linalg`. Every function gives the same bits on the CPU and on every GPU in `identical` mode.

| Use | Names |
|---|---|
| Products | `matmul`, `matmul_bf16`, `matmul_int8`, `matmul_int15`, `matmul_fp8` (with `to_fp8`, `from_fp8`), `matmul_int4` (with `quantize_int4`, `dequantize_int4`), `matmul_mxfp8`, `matmul_mxfp4` |
| Compact storage of float32 values | `to_bf16`, `from_bf16`, `quantize_int8`, `dequantize_int8`, `to_mxfp8`, `from_mxfp8`, `to_mxfp4`, `from_mxfp4`, `to_fp16`, `from_fp16`, `to_fp4`, `from_fp4` |
| Factorizations | `qr`, `eigh`, `eigvalsh`, `eigh_tridiagonal`, `eigvalsh_tridiagonal`, `svd`, `svdvals`, `cholesky`, `cho_factor`, `lu`, `lu_factor`, `polar` |
| General eigenvalue problems | `eig`, `eigvals`, `schur`, `hessenberg` |
| Bases of the range and the null space | `orth`, `null_space` |
| Solves | `solve`, `lstsq`, `solve_triangular`, `cho_solve`, `lu_solve`, `orthogonal_procrustes` |
| Inverses and determinants | `inv`, `pinv`, `det`, `slogdet` |
| Norms and conditioning | `norm`, `cond` |
| Matrix exponential | `expm`, `expm_multiply`, `expm_frechet`, `expm_cond` |
| Functions of a matrix | `sqrtm`, `logm`, `signm`, `fractional_matrix_power`, `cosm`, `sinm`, `tanm`, `coshm`, `sinhm`, `tanhm`, `funm` |
| Matrix equations | `solve_sylvester`, `solve_continuous_lyapunov`, `solve_discrete_lyapunov`, `solve_continuous_are`, `solve_discrete_are` |
| Generalized Schur form | `qz`, `ordqz`, `rsf2csf`, `cdf2rdf` |
| More factorizations | `ldl`, `rq`, `qr_multiply`, `cossin`, `pinvh`, `subspace_angles`, `clarkson_woodruff_transform` |
| Updates of a QR factorization | `qr_update`, `qr_insert`, `qr_delete` |
| Banded systems | `solve_banded`, `solveh_banded`, `cholesky_banded`, `cho_solve_banded`, `eig_banded`, `eigvals_banded` |
| Toeplitz and circulant systems | `solve_toeplitz`, `matmul_toeplitz`, `solve_circulant` |
| Special matrices | `toeplitz`, `circulant`, `hankel`, `companion`, `convolution_matrix`, `block_diag`, `diagsvd`, `dft`, `fiedler`, `fiedler_companion`, `hadamard`, `helmert`, `hilbert`, `invhilbert`, `leslie`, `pascal`, `invpascal`, `tri`, `khatri_rao` |
| Tests of a matrix | `bandwidth`, `issymmetric`, `ishermitian` |

`mojolearn.sparse.linalg` solves linear systems with a sparse matrix, and finds a few of its eigenvalues or singular
values: [Sparse matrices](#sparse-matrices) below.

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

## Symmetric eigenvalue problems

```python
import numpy as np
from mojolearn import linalg

A = np.array([[2, 1, 0], [1, 2, 0], [0, 0, 5]], dtype=np.float32)
w, v = linalg.eigh(A)                                   # w = [1, 3, 5]
w2, v2 = linalg.eigh(A, subset_by_index=[1, 2])         # w2 = [3, 5], v2 of shape (3, 2)
w3 = linalg.eigvalsh(A, subset_by_value=[2.5, 5.0])     # [3, 5]: the interval (2.5, 5]
```

`eigh` and `eigvalsh` take SciPy's parameters: `lower` names the triangle that is read, `subset_by_index` keeps the
eigenvalues of the indices `start` to `end` and `subset_by_value` those in the half-open interval `(low, high]`, and a
stack of matrices of shape `(..., N, N)` is solved matrix by matrix. The computation is float32 and each
eigenvector's entry of largest magnitude is positive, so every device returns the same vectors. With a positive
definite `b` they solve the generalized problem that `type` names: `a x = w b x` (1, the default), `a b x = w x` (2) or
`b a x = w x` (3). Every LAPACK `driver` name is accepted and runs the library's Jacobi method. The
tridiagonal problem has its own functions, `eigh_tridiagonal` and `eigvalsh_tridiagonal` (see
[Tridiagonal eigenproblems](tridiagonal_eigen.md)).

## General eigenvalue problems

```python
import numpy as np
from mojolearn import linalg

a = np.array([[1, -4], [1, 1]], dtype=np.float32)
w, vr = linalg.eig(a)                     # w = [1 + 2j, 1 - 2j]
w, vl, vr = linalg.eig(a, left=True)      # left eigenvectors too
linalg.eigvals(a)                         # the eigenvalues alone
b = np.array([[2, 0], [0, 0]], dtype=np.float32)
linalg.eigvals(a, b)                      # a x = w b x; b is singular: [2.5, inf]
T, Z = linalg.schur(a)                    # a = Z @ T @ Z.T
T, Z = linalg.schur(a, output='complex')  # T upper triangular, a = Z @ T @ Z.conj().T
T, Z, sdim = linalg.schur(a, sort='lhp')  # the eigenvalues with negative real part first; sdim = 0 of them here
H, Q = linalg.hessenberg(np.array([[1, 2, 3], [3, 4, 5], [4, 6, 8]]), calc_q=True)   # a = Q @ H @ Q.T
```

These functions take any real square matrix, or a stack of shape `(..., M, M)`. `eig` and `eigvals` balance the matrix
by powers of two, reduce it to Hessenberg form and bring it to real Schur form with the double-shift QR iteration. The
eigenvalues are complex64 and come in the order of the Schur form's diagonal, the two of a complex pair together with
the positive imaginary part first. The eigenvectors have unit length; they are float32 when every eigenvalue of the call
is real and complex64 otherwise. For a symmetric matrix use `eigh`.

With `b`, of the same shape as `a`, `eig` and `eigvals` solve the generalized problem `a x = w b x` by the QZ iteration.
`b` is never inverted, so it may be singular: an eigenvalue at infinity is `inf`. `homogeneous_eigvals=True` returns the
pairs `(alpha, beta)` instead, with `w = alpha / beta`.

`schur` gives the real form by default, in which a 2 x 2 block on the diagonal of `T` is a complex pair, and with
`output='complex'` the triangular complex form. `sort` moves the eigenvalues in the left half plane (`'lhp'`), the right
half plane (`'rhp'`), inside the unit circle (`'iuc'`) or outside it (`'ouc'`) to the top; the first `sdim` columns of
`Z` then span their invariant subspace.

## Functions of a matrix and matrix equations

```python
import numpy as np
from mojolearn import linalg

a = np.array([[1, 3], [1, 4]], dtype=np.float32)
r = linalg.sqrtm(a)                             # r @ r = a
l = linalg.logm(a)                              # expm(l) = a
linalg.fractional_matrix_power(a, 0.5)          # sqrtm(a)
linalg.funm(a, 'cos')                           # cosm(a): the function is named
linalg.sqrtm([[1, 2], [2, 1]])                  # complex64: -1 is an eigenvalue

x = linalg.solve_sylvester([[-3, -2, 0], [-1, -1, 3], [3, -5, -1]], [[1]], [[1], [2], [3]])   # a x + x b = q
x = linalg.solve_continuous_are([[4, 3], [-4.5, -3.5]], [[1], [-1]], [[9, 6], [6, 4]], 1)

AA, BB, alpha, beta, Q, Z = linalg.ordqz([[1, 0], [0, -2]], np.eye(2), sort='lhp')   # alpha / beta = [-2, 1]
```

The root, the logarithm, the sign and the powers are taken on the matrix's Schur form; the trigonometric and hyperbolic
functions come from `expm`. A result is float32, and complex64 for the whole call when a negative eigenvalue makes a
root, a logarithm or a fractional power complex. `sqrtm` and `logm` of a singular matrix warn, as in SciPy.

The Sylvester and Lyapunov equations are solved on the Schur forms of their coefficients. When two eigenvalues make the
equation singular, or nearly so, the coefficients are perturbed and the call warns. The Riccati equations read their
solution from the ordered QZ form of SciPy's extended pencil, so `r` is never inverted, and `solve_discrete_are` takes a
singular `a` or `r`.

## Banded, Toeplitz and circulant systems

```python
import numpy as np
from mojolearn import linalg

ab = np.array([[0, 1, 1], [4, 4, 4], [1, 1, 0]], dtype=np.float64)
linalg.solve_banded((1, 1), ab, [5, 6, 5])                        # [1, 1, 1]
c = linalg.cholesky_banded([[0, 2, 2], [4, 5, 5]])
linalg.cho_solve_banded((c, False), [6, 9, 7])                    # [1, 1, 1]
w, v = linalg.eig_banded([[0, 2], [1, -2]])                       # of [[1, 2], [2, -2]]: w = [-3, 2]

linalg.solve_toeplitz(([1, 3, 6, 10], [1, -1, -2, -3]), [1, 2, 2, 5])    # [5/3, -1, -8/3, 7/3]
linalg.matmul_toeplitz(([1, 3, 6, 10], [1, -1, -2, -3]), [1, 2, 2, 5])   # [-20, -7, 9, 33]
linalg.solve_circulant([2, 2, 4], [1, 2, 3])                             # [0.75, -0.25, 0.25]
```

The layouts of the diagonals are SciPy's. The banded and Toeplitz solves are a chain of steps along the diagonal and
run in float64 on every device, inside the band: no full matrix is made. Their results are float32 when every array given
is, except `solve_toeplitz`, whose result is float64. `matmul_toeplitz` and `solve_circulant` use the Fourier transforms of
`mojolearn.fft`. `eig_banded` solves the full matrix of the bands, so its memory is a full matrix's.

In other languages a pair of SciPy's is two arguments: `l` and `u`, `cb` and `lower`, `c` and `r`; the four blocks
`cossin` takes in place of a matrix are `X`, `X12`, `X21` and `X22`.

## LU factors, range and null space

```python
import numpy as np
from mojolearn import linalg

a = np.array([[1, 2], [4, 4], [2, 6]], dtype=np.float32)
p, l, u = linalg.lu(a)                    # a = p @ l @ u
rows, l, u = linalg.lu(a, p_indices=True) # a = l[rows] @ u, rows = [2, 0, 1]
pl, u = linalg.lu(a, permute_l=True)      # a = pl @ u

A = np.array([[1, 2], [2, 4]], dtype=np.float32)
linalg.null_space(A)                      # [[0.894427], [-0.447214]]
linalg.orth(A)                            # [[0.447214], [0.894427]]
```

`lu` lays out the factors `lu_factor` computes, and also takes a rectangular matrix; for solving systems use
`lu_factor` with `lu_solve`, or `solve`. `null_space` and `orth` count the singular values above `rcond * max(s)`;
`rcond` defaults to `max(M, N)` times float32's machine epsilon.

## Inverses, determinants and norms

```python
import numpy as np
from mojolearn import linalg

a = np.array([[1, 2], [3, 4]], dtype=np.float32)
linalg.inv(a)                        # [[-2, 1], [1.5, -0.5]]
linalg.det(a)                        # -2.0 (float64)
sign, logabsdet = linalg.slogdet(a)  # -1.0, log 2
B, rank = linalg.pinv(np.array([[1, 2], [2, 4]]), return_rank=True)   # [[0.04, 0.08], [0.08, 0.16]], 1

linalg.norm([0.1, 0.2, 0.3, 0.7])    # sqrt(0.63)
b = np.arange(9, dtype=np.float32).reshape(3, 3) - 4
linalg.norm(b, 1)                    # 7.0, the largest column sum
linalg.norm(b, axis=1)               # one 2-norm per row
linalg.cond(b + np.eye(3), 'fro')
u, p = linalg.polar(np.array([[1, -1], [2, 4]]))
A = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
R, scale = linalg.orthogonal_procrustes(A, A @ [[0, -1], [1, 0]])   # R = [[0, -1], [1, 0]], scale 91
```

`inv` is `solve` of the identity: the same LU factorization with partial pivoting and the same solve, so `inv(a) @ b`
and `solve(a, b)` come from one body. Its `assume_a` reads only what SciPy reads (`'diagonal'`, `'upper triangular'`,
`'lower triangular'`, or the symmetric matrix of one triangle with `'sym'` and `'her'`); with `assume_a='pos'` it
factors the symmetric matrix of one triangle by Cholesky and solves the identity on the factor, the computation of
`cho_factor` and `cho_solve`, and a matrix that is not positive definite raises `LinAlgError`. `det` and `slogdet`
read the diagonal of `lu_factor`'s U and its row interchanges; `det` takes the product in float64, so it does not
overflow where a float32 product would, and `slogdet` gives the sign and the log of the absolute value, which stay
finite for any matrix (a singular one gives sign 0 and `-inf`). `cond` with a norm order other than 2 takes `inv`'s
inverse. `inv`, `det`, `slogdet`, `cond`, `pinv`, `polar` and `orthogonal_procrustes` also take stacks of matrices of
shape `(..., M, N)`.

`pinv` drops every singular value at or below `atol + rtol * max(s)` (`rtol` defaults to `max(M, N)` times float32's
machine epsilon), as SciPy does. `norm` takes numpy's orders: for vectors `None` or 2, 1, `inf`, `-inf`, 0 and any
other power; for matrices `'fro'`, `'nuc'`, 2, -2, 1, -1, `inf` and `-inf`, over the last two axes or the pair you
name. `cond` is numpy's condition number. `polar` and `orthogonal_procrustes` use `svd`'s factorization.

## Interpolative decompositions

`mojolearn.linalg.interpolative` writes a matrix of low rank in a few of its own columns, with SciPy's names, arguments and return
values. The columns are the data's, so they keep its meaning, its signs and its zeros.

```python
import numpy as np
from mojolearn.linalg import interpolative as sli

A = np.array([[2, 0, 2], [0, 3, 6]], dtype=np.float32)
idx, proj = sli.interp_decomp(A, 2, rand=False)          # idx = [2, 0, 1], proj = [[0.5], [-0.5]]
B = sli.reconstruct_skel_matrix(A, 2, idx)               # A[:, idx[:2]]
sli.reconstruct_matrix_from_id(B, idx, proj)             # A again
sli.reconstruct_interp_matrix(idx, proj)                 # P, with A = B @ P

k, idx, proj = sli.interp_decomp(A, 1e-3)                # to a relative precision: the rank is found
U, S, V = sli.svd(A, 1e-3)                               # singular values through the decomposition; A = U @ diag(S) @ V.T
sli.estimate_rank(A, 1e-3)                               # 2
sli.estimate_spectral_norm(A)                            # the largest singular value, by power iteration
```

* The columns are chosen from a random sketch of the matrix, or from the matrix itself with `rand=False`. `rng` is a seed, and None
  the seed 0, so two calls agree; a seed gives the same numbers on the CPU and on every GPU.
* The coefficients are the least-squares ones for the columns chosen, however those were found.
* A real or a complex matrix may be given, or a real `sparse.linalg.LinearOperator` with `matvec` and `rmatvec`, of which only
  products are asked: `sli.svd(L, 20)` costs about seventy of them, whatever its size. For a sparse matrix, give
  `sparse.linalg.aslinearoperator(A)`.
* The numbers are float32, so a precision below about `1e-6` counts rounding as rank.
* In a recording session `proj` and `svd`'s `S` have their gradients in the matrix, at the columns chosen; the three
  reconstructions have theirs in what they are made of, `id_to_svd`'s `S` in `B` and `proj`, and the estimates of a norm in the
  matrix once they have reached it, all for real and complex matrices. A rank and an order of columns have none.

## Sparse matrices

`mojolearn.sparse.linalg` has the iterative solvers of `scipy.sparse.linalg` under SciPy's names, arguments and return
values. The matrix is a CSR, CSC or COO matrix, or a dense array whose nonzeros are taken.

| Use | Names |
|---|---|
| A symmetric positive definite system | `cg` |
| A symmetric system, indefinite or shifted | `minres` |
| A general square system | `gmres`, `lgmres`, `gcrotmk`, `bicgstab`, `bicg`, `cgs`, `tfqmr`, `qmr` |
| Least squares, any shape, with damping | `lsqr`, `lsmr` |
| A few eigenvalues of a symmetric matrix | `eigsh` |
| A few eigenvalues of a general matrix | `eigs` |
| A few singular values | `svds` |

```python
import numpy as np
import scipy.sparse as sp
from mojolearn.sparse import linalg

A = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(100, 100), format='csr')
b = np.ones(100)

x, info = linalg.cg(A, b)                          # info 0: norm(b - A @ x) <= rtol * norm(b)
x, info = linalg.gmres(A, b, restart=50, preconditioner='jacobi')
x, info = linalg.bicgstab(A, b, M=sp.diags([0.5], [0], shape=(100, 100), format='csr'))
x, istop, itn, r1norm = linalg.lsqr(A, b, damp=0.1)[:4]

w, v = linalg.eigsh(A, k=3)                        # the three eigenvalues of largest magnitude, ascending
w = linalg.eigsh(A, k=2, which='BE', return_eigenvectors=False)   # one from each end
w, v = linalg.eigsh(A, k=3, sigma=1.0)             # the three eigenvalues nearest 1
u, s, vh = linalg.svds(A, k=4)                     # the four largest singular values, ascending
```

The solvers of square systems return `(x, info)`: 0 when the solve converged, more than 0 when `maxiter` ended it or the
tolerance is beyond what float32 can reach, and less than 0 when `bicgstab`, `bicg`, `cgs`, `tfqmr` or `qmr` broke down
(SciPy's codes). `rtol` (default 1e-5) and `atol` are SciPy's. The preconditioner `M`, an approximate inverse of A, is a
sparse or dense matrix; `preconditioner='jacobi'` takes the inverse of A's diagonal without one. `lsqr` and `lsmr` return
SciPy's tuples of ten and eight values.

`eigsh` takes `which` as `'LM'`, `'SM'`, `'LA'`, `'SA'` or `'BE'`, `eigs` as `'LM'`, `'SM'`, `'LR'`, `'SR'`, `'LI'` or
`'SI'`. The start vector is `v0`; without one a fixed vector is used, so a call gives the same answer every time (`rng`
chooses another one by its number). With `sigma`, `which` refers to the shifted eigenvalues `1 / (w - sigma)`, so `'LM'`
finds the ones nearest `sigma`; both also take the matrix `M` of the generalized problem. The iteration then runs on a
sparse factorization of `A - sigma M`, made once, so the matrix may have any number of rows; the factorization's ordering
and structure are found on the CPU. `ncv` is the size of the basis; when it is as large as the matrix, or the matrix is
small or nearly dense, the dense factorization is used. `svds` returns one side of the vectors with
`return_singular_vectors='u'` or `'vh'`, and takes `solver='arpack'`, `'lobpcg'` or `'propack'`, and `which='SM'` for the
smallest singular values. Results are float32, and complex64 for `eigs`.

### Matrix types

`mojolearn.sparse` has SciPy's matrix types, so a sparse matrix can be made and computed with here from start to end.

| Type | What it holds | Use it for |
|---|---|---|
| `csr_array`, `csc_array` | the rows, the columns | products, solves, taking rows or columns |
| `coo_array` | the place of each entry | assembling: entries given twice at a place are added |
| `bsr_array` | dense blocks | systems with several unknowns a node |
| `dia_array` | diagonals | matrices of grids |
| `dok_array`, `lil_array` | entries set place by place | building, then one conversion with `tocsr()` |

```python
from mojolearn import sparse

rows, cols = [0, 1, 1, 0], [0, 1, 0, 0]
A = sparse.coo_array(([1.0, 3.0, 2.0, 4.0], (rows, cols)), shape=(2, 2)).tocsr()   # [[5, 0], [2, 3]]

A @ [1.0, 1.0]                                     # [5, 5]; dia and bsr matrices use a product of their own
B = (A + A.T) * 0.5                                # +, -, * (place by place), @, /, ** 2, abs
B[1, :]; B[[0, 1], [1, 1]]; B.sum(axis=0); B.diagonal()
x, info = linalg.cg(B, [1.0, 2.0])                 # taken wherever a sparse matrix is, an estimator's X included
```

* Every type is a class of two axes. `csr_matrix` and SciPy's other older spellings are here too: there `A * B` is the matrix
  product and `A ** n` the matrix power, and `A.multiply(B)` and `A.power(n)` go number by number.
* `A > 1` and the other comparisons answer a sparse matrix of 1 where they hold. `max` and `min` over an axis answer a
  `coo_array`; the sum of two `coo_array`s is a `csr_array`.
* `A[i, j] = v` makes the arrays of a compressed type anew, so give many places at once. A `dok_array` or a `lil_array` only
  notes the number and puts all of them in place together when it is next read.
* The indices of a `csr_array` or `csc_array` ascend and repeated entries are added when it is made.
* The methods are also functions of the arrays a matrix holds (`sparse.array_dot`, `sparse.array_add`, ...). In a session they have
  gradients in the numbers stored, at a fixed pattern, and in the vectors of a product.

### Operators: a matrix given by its products

`LinearOperator(shape, matvec, rmatvec)` stands where any of these functions takes a matrix, `M`, `Minv` and `OPinv`
included, and in `expm_multiply`, `onenormest`, `lobpcg` and `funm_multiply_krylov`. `matvec` and `rmatvec` are saved
programs of `mojolearn.ops`, not Python functions: they run on the device inside the solve, and no matrix is made.

```python
from mojolearn import ops
from mojolearn.optimize import UserObjective

n = 100
s = ops.Session(record=False)
v = s.tensor(np.zeros((n, 1), dtype=np.float32))
d = s.tensor(np.zeros((n, 1), dtype=np.float32))
s.capture(inputs=[v, d], outputs=s.mul(d, v)).save('scale.prog')      # v, then the numbers of args

scale = UserObjective('scale.prog')
D = linalg.LinearOperator((n, n), scale, scale, args=np.linspace(1, 2, n))
A = linalg.aslinearoperator(A)

x, info = linalg.cg(A + 0.5 * D, b)                # sums, multiples, products and powers of operators are operators
x, info = linalg.cg(A, b, M=linalg.LinearOperator.diagonal(np.full(n, 0.5)))
y = (A @ D).T @ b
```

* `A + B`, `A - B`, `A @ B`, `2 * A`, `-A`, `A ** 3`, `A.H` and `A.T` are operators; `A @ x`, `A.matvec(x)` and
  `A.matmat(X)` are products with arrays. `A.block_diagonal(B)` and `A.kronecker(B)` make larger operators, and
  `LinearOperator.identity(n)` and `LinearOperator.diagonal(d)` two common ones.
* `rmatvec` is the product with the transpose. `lsqr`, `lsmr`, `bicg`, `qmr`, `svds`, `expm_multiply` and `onenormest`
  need it, and say so when an operator has none.
* `args` holds the numbers the programs take after the vector. Every solver takes `args` too, in place of the operator's
  own, and a gradient can be taken in them: of a solution in `b` and `args`, and of the eigenvalues and singular values in
  `args`.
* An eigenvalue problem that is small, or whose basis is as large as the operator, is solved from the operator's matrix,
  made by its products.

### Algebraic multigrid

For the large sparse systems of elliptic equations a multigrid cycle costs a few products with the matrix and reduces every
kind of error by about the same factor, so the number of cycles hardly grows with the system. `ruge_stuben_solver` (classical)
and `smoothed_aggregation_solver` read the matrix alone and make the coarser levels from it.

```python
ml = linalg.smoothed_aggregation_solver(A)
x, info, residuals = ml.solve(b)                   # V cycles until the residual is 1e-5 of b
x, info = ml.solve(b, tol=1e-6, accel='cg')        # cg with a cycle as its preconditioner
x, info = linalg.gmres(A, b, M=ml.aspreconditioner(cycle='W'))

ml.levels()                                        # the unknowns and stored entries of each level
ml.operator_complexity()                           # what the levels hold, as a multiple of A
```

* The matrix has a nonzero diagonal; the methods suit symmetric positive definite matrices. `smoothed_aggregation_solver`
  takes the near-nullspace `B`, a vector a column: the rigid motions for elasticity, with `block_size` the unknowns of a node.
* The smoothers sweep all unknowns at once: `'chebyshev'`, `'jacobi'` and `'l1_jacobi'`, chosen by `presmoother` and
  `postsmoother`. The coarse unknowns are chosen many at once too, and `random_state` decides between equal ones, so a hierarchy
  is the same on the CPU and on every GPU.
* `cg` and `minres` need a symmetric cycle: `'V'` or `'W'` with the same smoother on both sides. They refuse another one.
* `ml.solve` keeps the solution and the residual in float64 around float32 cycles, so `x` has float32's precision for an
  ill-conditioned matrix too, and a small `tol` can be reached.
* `multigrid_solve(None, b, A=A)` makes a hierarchy and solves in one call. In a recording session its solution has gradients in
  `b` and in the stored values of `A`; the making of a hierarchy has none, and the solution does not depend on it.

## Storing values in 8 or 4 bits

```python
import numpy as np
from mojolearn import linalg

x = np.array([[1.0, 2.0, -0.5], [4.0, -6.0, 0.5]], dtype=np.float32)
codes, scales = linalg.to_mxfp8(x)                      # codes (2, 3), scales (2, 1), both uint8
y = linalg.from_mxfp8(codes, scales)                    # float32 again
codes, scales = linalg.to_mxfp8(x, element='e5m2')      # a wider range, fewer digits
linalg.from_mxfp8(codes, scales, element='e5m2')
codes, scales = linalg.to_mxfp4(x)                      # codes (2, 2): two elements a byte
linalg.from_mxfp4(codes, scales, count=3)               # rows of 3
```

These are the MXFP8 and MXFP4 formats of the Open Compute Project's Microscaling Formats specification: every 32
elements of a row share one scale, a power of two held in one byte, and each element is a small floating-point number.
A row takes about a quarter of its float32 size in 8 bits and an eighth in 4.

A row whose length is no multiple of 32 ends in a short block with a scale of its own. The specification pads such a row with
zeros to whole blocks. A zero changes neither the largest magnitude of a block nor another element, so the short block has the
scale and the elements of the padded one; the padding is not stored. A row of `c` elements is `c` code bytes in 8 bits, or `c / 2`
rounded up in 4, and `c / 32` rounded up scale bytes: 100 elements are 100 and 4 bytes, or 50 and 4.

* The scale comes from the largest magnitude of its block, and each value is rounded to the nearest element, ties to
  even. A magnitude past the largest element becomes that element, and so does an infinity. These are the scale, rounding
  and saturation of version 1.0 of the specification, section 6.3.
* `to_mxfp8(x, saturate=False)` is the specification's overflow method (section 5.3.1): a magnitude past the largest
  element becomes a NaN in `'e4m3'` and an infinity in `'e5m2'`.
* A NaN stays a NaN in 8 bits. The 4-bit format has none, so a NaN there makes its whole block NaN.
* Unpacking is exact: a value that was packed without rounding comes back as it was.
* `count` is the elements of a row, for both unpacking functions. Only 4-bit rows need it: a row of odd length fills half
  of its last byte.
* The blocks lie along the last axis, whatever the number of axes: an `x` of shape `(2, 4, 99)` has 8-bit codes of shape
  `(2, 4, 99)`, 4-bit codes of shape `(2, 4, 50)` and scales of shape `(2, 4, 4)`.
* In a `Session`, the codes and scales are integer tensors of the values 0 to 255, and the unpacking functions take them
  as they are.

The bytes are the same on the CPU and on every GPU.

## Multiplying matrices held in 8 bits

```python
w = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
x = np.array([[1.0], [1.0]], dtype=np.float32)
codes, scale = linalg.to_fp8(w)                         # codes (2, 2) uint8, scale one integer
linalg.matmul_fp8(codes, x, scale_a=scale)              # [[3.], [7.]], float32
linalg.matmul_fp8(codes, x, scale_a=scale, transpose_a=True)        # w.T @ x, from the same codes
xc, xs = linalg.to_fp8(x, element='e5m2')
linalg.matmul_fp8(codes, xc, scale_a=scale, scale_b=xs, element_b='e5m2')   # both operands in 8 bits
linalg.from_fp8(codes, scale)                           # the float32 values the product reads
```

`to_fp8` packs an array into the same 8-bit elements as `to_mxfp8`, with one power-of-two scale for the whole array
in place of one for every 32 elements: a matrix and its transpose then have the same codes and the same scale, so one
packed matrix is multiplied from either side. It takes `saturate=False` as `to_mxfp8` does.
`matmul_fp8` takes each operand as uint8 codes with its scale and its element format, or as float32 numbers; one operand at
least is codes.

* The arithmetic is float32. Each code becomes its exact float32 value as it is read, and the sums are `matmul`'s, in
  its one fixed order: in `identical` mode `matmul_fp8(a, b, ...)` has exactly the bits of `matmul` on the unpacked
  operands. `fast` mode runs the same computation.
* What the codes save is the memory of the operands, a quarter of float32's: no float32 copy of a packed operand is
  made, on the CPU or on a GPU.
* A NaN code, or the scale 255, makes the cells it enters NaN.
* A scale or an element format given for a float32 operand is refused.

In `identical` mode the bits are the same on the CPU and on every GPU.

## Matrices of 4-bit integers

```python
a = np.array([[1.0, 2.0, 3.0], [0.0, -7.0, 3.5]], dtype=np.float32)
codes, exponents = linalg.quantize_int4(a)              # codes (2, 2) uint8, two integers a byte; exponents (2,) int32
linalg.dequantize_int4(codes, exponents, count=3)       # [[1., 2., 3.], [0., -7., 4.]]
b = np.array([[1.0, 0.0, -1.0], [2.0, 2.0, 2.0]], dtype=np.float32)
linalg.matmul_int4(a, b)                                # a @ b.T, both rounded: [[-2., 12.], [-4., -6.]]
linalg.matmul_int4(codes, b, exponents_a=exponents)     # the same, from the packed rows
```

`quantize_int4` rounds each row to integers from -7 to 7 times one power of two, as `quantize_int8` does with -127 to 127.
`matmul_int4` multiplies rows by rows, `a @ b.T`; an operand is a float32 matrix, which it
rounds itself, or the codes that `quantize_int4` returned with their exponents. `matmul_int8` takes the codes and exponents of
`quantize_int8` by the same names, and `matmul_int15` the planes and exponents of `quantize_int15`
(`matmul_int15(hi, b, lo_a=lo, exponents_a=exponents)`).

* Each cell is an exact integer sum, turned to float32 once: no order of adding can change it.
* A row of odd length fills half of its last byte; `count` tells `dequantize_int4` so.
* The integers have no NaN, so a row that holds one is NaN when it is read back or multiplied. The same holds for
  `quantize_int8` and `quantize_int15`.
* The codes take an eighth of float32's memory, and four bytes a row.

## Multiplying matrices in the block-scaled formats

```python
a = np.array([[1.0, 2.0, -0.5], [4.0, -6.0, 0.5]], dtype=np.float32)
b = np.array([[1.0, 1.0, 2.0]], dtype=np.float32)
linalg.matmul_mxfp8(a, b)                               # a @ b.T, both rounded to MXFP8: [[2.], [-1.]]
codes, scales = linalg.to_mxfp8(a)
linalg.matmul_mxfp8(codes, b, scales_a=scales)          # the same, from the packed rows
linalg.matmul_mxfp8(a, b, element_b='e5m2')             # an element format for each operand
codes, scales = linalg.to_mxfp4(a)
linalg.matmul_mxfp4(codes, b, scales_a=scales)          # the same in 4 bits
```

`matmul_mxfp8` and `matmul_mxfp4` multiply rows by rows, `a @ b.T`: the blocks of 32 that share a scale lie along the rows
of both operands. An operand is a float32 matrix, which the call rounds, or the codes that `to_mxfp8` or `to_mxfp4` returned
with their scales.

* Each element times its block's scale is a float32 number exactly, and the sums are `matmul`'s, in its one fixed order: in
  `identical` mode the product has exactly the bits of `matmul(from_mxfp8(...), from_mxfp8(...), transpose_b=True)`, the same
  on the CPU and on every GPU.
* Rows whose length is no multiple of 32 end in a short block, which stands for one padded with zeros.
* A NaN element, or a block whose scale is NaN, makes the cells it enters NaN.
* The codes take a quarter of float32's memory, or an eighth, and one byte for every 32 elements.

## One scale for an array in half precision or 4 bits

```python
codes, scale = linalg.to_fp16(np.array([1.0, 2049.0], dtype=np.float32))    # float16 [16., 32768.], scale 123
linalg.from_fp16(codes, scale)                          # [1., 2048.]
codes, scale = linalg.to_fp4(a)                         # codes (2, 2) uint8, two elements a byte; scale one integer
linalg.from_fp4(codes, scale, count=3)                  # rows of 3
```

These are the values that `matmul_fp16` and `matmul_fp4` multiply. As in `to_fp8`, the scale `s` stands for `2**(s - 127)`. The
4-bit format has no NaN: an array that holds one has the scale 255 and is NaN when it is unpacked.

## Choosing a format

Bitwise identity shows that a result can be reproduced; the
[record of the formats](https://github.com/mojolearn/mojolearn/blob/main/docs/tests/latest/format_record.md) shows what accuracy is
given up for what memory. For every format, from `float64` to 4-bit integers, it has the error of packing numbers and of a matrix
product, the score of a small network trained in the format and of one whose weights are only held in it, and the bytes. Weights stored
in a format take less memory. Training in one does not: the optimizer keeps its float32 weights and state beside the rounded arrays.

## Sign conventions

A factorization's signs are a free choice; in `mojolearn.linalg` they follow one rule, the same on every device and
every route, so the same matrix always gives the same factors:

* `svd`: each column of U has its largest-magnitude entry positive (the first on a tie), and the matching row of Vh
  is signed with it; the rows of a full Vh beyond `min(M, N)` take their own largest entry positive. The singular
  values are in descending order.
* `qr`: R's diagonal is non-negative, Q's columns flipped with it (`mode='raw'` returns LAPACK's Householder factor
  as it is). The default mode is SciPy's, `'full'`.
* `eigh`: eigenvalues ascending; each eigenvector's entry of largest magnitude is positive.
* `eig`: each eigenvector's entry of largest magnitude is real and positive.
* `null_space` and `orth`: each column's entry of largest magnitude is positive.
* `rq`, `qr_multiply`, `qr_update`, `qr_insert` and `qr_delete`: R's diagonal is non-negative, as `qr`'s.
* `qz` and `ordqz`: BB's diagonal is non-negative.
* `cossin`: the largest entry of each row of V1, and of each row of V2 beside an identity block, is positive; U1 and U2
  follow from them.
* `sparse.linalg`: `eigsh`'s vectors as `eigh`'s, `eigs`' as `eig`'s, `svds`' as `svd`'s, with the singular values
  ascending as in SciPy.

Every sum in these functions is taken in one fixed order, and the sum of squares of `norm` is scaled by an exact
power of two (so it neither overflows nor underflows), so `norm`, `cond` and the rest give the same bits on the CPU
and on every GPU. The results are float32: float64 input is converted once. `det` returns float64, as SciPy's does, and
so do `solve_toeplitz`, the special matrices made by a formula, and the banded solves and QR updates of float64 arrays.
