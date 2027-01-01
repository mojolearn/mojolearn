function varargout = eigs(varargin)
%EIGS  Find k eigenvalues and eigenvectors of a real square matrix (scipy.sparse.linalg.eigs). Returns (w, v), or w alone with return_eigenvectors=False: the eigenvalues, (k,), and their unit eigenvectors in the columns of v, (N, k), both complex64, each vector with its entry of largest magnitude real and positive. which chooses them and their order: 'LM' the largest in magnitude, 'SM' the smallest in magnitude, 'LR' and 'SR' the largest and the smallest real part, 'LI' and 'SI' the largest and the smallest magnitude of the imaginary part, the first one the furthest out; the two of a complex pair stand together, the positive imaginary part first (an odd k may keep one of them). The method is the Arnoldi iteration with Krylov-Schur restarts. A is a CSR, CSC or COO matrix, a dense array or a LinearOperator (with sigma give an operator OPinv, and with M alone Minv, else the problem is solved whole on its matrix). Results are complex64 (float64 input is converted to float32 once), and the same bits come out on the CPU and on every GPU. With sigma, which refers to the shifted eigenvalues 1 / (w - sigma), so 'LM' finds the ones nearest sigma; with M the generalized problem A x = w M x is solved. Both run the iteration on a sparse LU factorization, made in float64; a small or nearly full problem is solved whole by the dense eigensolver. Differences from SciPy: the start vector is fixed when v0 is None; M need not be symmetric; k must be below N - 1 for a dense A too; no convergence raises RuntimeError without the pairs that did converge. Example: eigs of the 4 by 4 shift matrix [[0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]] with k=1, which='LR' is w = [1].
%   [w, v] = mojolearn.sparse.linalg.eigs(A, k, M, sigma, which, v0, ncv, maxiter, tol, return_eigenvectors, Minv, OPinv, OPpart, rng, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     A: an array (F32/U32). The matrix: a CSR, CSC or COO matrix, a dense array (its nonzeros are taken), or a LinearOperator, of which the solve takes the products alone.
%     Minv: an array (F32/U32), optional. The inverse of M as a matrix, sparse or dense, or a LinearOperator, used in the place of M's own factor; only with M and without sigma.
%     OPinv: an array (F32/U32), optional. The inverse of A - sigma M as a matrix, sparse or dense, or a LinearOperator, used as it is given, as SciPy uses it; only with sigma.
%     args: an array (F32), optional. With a LinearOperator A, the numbers of its programs' further inputs in place of the ones it holds, one program's after another's; None keeps those. A gradient is taken in it.
%     sigma: an array (F32/F64/C64/C128), optional. Find the eigenvalues near this number, read on the host. With a complex one the operator is the real or, with OPpart='i', the imaginary part of (A - sigma M)^-1 M, as SciPy's for a real A, and which chooses among its eigenvalues.
%     M: an array (F32/U32), optional. The matrix M of the generalized problem A x = w M x, of A's shape: a CSR, CSC or COO matrix, or a dense array. The iteration runs on a sparse LU factorization of M, or of A - sigma M; a small or nearly full problem is solved whole by the dense eigensolver of mojolearn.linalg.eig. None: the identity.
%     v0: an array (F32), optional. The start vector of the iteration; None is a fixed one (see rng), where SciPy draws a new one on every call.
%     k: How many are wanted (int, default 6).
%     which: 'LM', 'SM', 'LR', 'SR', 'LI' or 'SI' (str, default "LM").
%     ncv: The vectors of the iteration's basis, more than k; None is min(N, max(2 k + 1, 20)) (for svds with min(M, N) for N). A basis as large as the matrix is replaced by the dense factorization (int|None, default null).
%     maxiter: The most iterations. None: 10 N for cg, bicgstab, bicg, cgs, qmr, gmres (restart cycles), eigsh and eigs (restarts of the basis), min(10000, 10 N) half steps for tfqmr, 5 N for minres, min(M, N) for lsmr; for svds 10 min(M, N) restarts, or 2000 iterations with solver='lobpcg' (int|None, default null).
%     tol: The largest residual norm, relative to A's largest row sum of magnitudes; 0 is what float32 rounding leaves (float, default 0).
%     return_eigenvectors: Return the eigenvectors too (bool, default true).
%     OPpart: Which part of the shift-invert operator is used with a complex sigma: 'r', the real part, which None means too, or 'i', the imaginary part, which is refused for a real sigma, as in SciPy (str|None, default null).
%     rng: Which fixed start vector is taken when v0 is None: None is number 0, so a call gives the same bits every time; another int is another start. SciPy also takes a numpy Generator. Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ in a reproducible sequence (int|None|estimator, default null).
%     device: Where the computation runs: None uses this library's device; another device is refused naming the library that serves it (str|None, default null).
%   Outputs, in this order: w, v
%     w: The eigenvalues, complex64, (k,).
%     v: The unit eigenvectors, v[:, i] for w[i], complex64, (N, k).
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('sparse.linalg.eigs'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('sparse.linalg.eigs', entry.spec, varargin{:});
end
