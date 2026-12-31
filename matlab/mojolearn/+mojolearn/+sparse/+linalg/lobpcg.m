function varargout = lobpcg(varargin)
%LOBPCG  Locally optimal block preconditioned conjugate gradient method (scipy.sparse.linalg.lobpcg): the k largest (or, with largest=False, smallest) eigenvalues and eigenvectors of the symmetric problem A x = w B x, starting from the k columns of X. Returns (w, v), then lambdaHistory with retLambdaHistory=True and ResidualNormsHistory with retResidualNormsHistory=True: w (k,), the largest first (the smallest first with largest=False), and v (n, k) with v.T @ B @ v the identity, each column with its entry of largest magnitude positive. M is a preconditioner (an approximate inverse of A) applied to the residuals; the columns of Y are constraints the eigenvectors stay B-orthogonal to. The iteration is SciPy's: a Rayleigh-Ritz step on the span of the iterates, the preconditioned residuals and the previous directions, columns whose residual norm is at most tol left out of later steps, a restart when the residuals grow by 2**restartControl, the block with the smallest mean residual returned after one more Rayleigh-Ritz step, and SciPy's warnings when tol was not reached. When n minus the number of constraints is below 5 k, the dense eigensolver is taken instead, with SciPy's warning (constraints are then refused, and no history is returned). A, B and M are CSR, CSC or COO matrices, dense arrays or LinearOperators. The arithmetic is float32 on every device, and the same bits come out on the CPU and on every GPU; with a float64 X the answers are float64 arrays holding those values. Differences from SciPy: a function is not taken for A, B or M (give a LinearOperator over a saved program); the default tol is sqrt(eps) n with float32's eps for a float64 X too; the eigenvectors' signs are fixed; the histories are arrays with one row per entry, where SciPy returns a list of rows; a residual that is not finite raises ValueError; verbosityLevel must be 0. Example: lobpcg(diag(1, ..., 10), X) with X[:, 0] = e10 + e1 / 2 and X[:, 1] = e9 + e2 / 2 gives w = [10, 9].
%   [w, v, lambdaHistory, ResidualNormsHistory] = mojolearn.sparse.linalg.lobpcg(A, X, B, M, Y, tol, maxiter, largest, verbosityLevel, retLambdaHistory, retResidualNormsHistory, restartControl, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     A: an array (F32/U32). The matrix: a CSR, CSC or COO matrix, a dense array (its nonzeros are taken), or a LinearOperator, of which the iteration takes the products alone.
%     args: an array (F32), optional. With a LinearOperator A, the numbers of its programs' further inputs in place of the ones it holds, one program's after another's; None keeps those. A gradient is taken in it.
%     X: an array (labels). The initial approximations of the k eigenvectors, (n, k), with independent columns; float32 or float64 (an integer array is cast to float32 with a warning).
%     B: an array (F32/U32), optional. The symmetric positive definite matrix of the generalized problem, of A's shape, or a LinearOperator; None is the identity.
%     M: an array (F32/U32), optional. The preconditioner, an approximate inverse of A of A's shape, as a matrix or a LinearOperator; None is none.
%     Y: an array (labels), optional. The constraints, (n, sizeY) with independent columns: the iteration runs in the B-orthogonal complement of their span. None is none.
%     tol: The residual norm at which a column counts as converged. None, or a value that is not positive, is sqrt(eps) n with float32's eps (3.45e-4 n) (float|None, default null).
%     maxiter: The most iterations; None is 20 (int|None, default null).
%     largest: True finds the largest eigenvalues, False the smallest (bool, default true).
%     verbosityLevel: Must be 0: nothing is printed (int, default 0).
%     retLambdaHistory: Also return the eigenvalue history (bool, default false).
%     retResidualNormsHistory: Also return the history of the residual norms (bool, default false).
%     restartControl: The iteration restarts (A X and B X are computed again and the previous directions are dropped) when the mean residual norm is more than 2**restartControl times the smallest one met (int, default 20).
%     device: Where the computation runs: None uses this library's device; another device is refused naming the library that serves it (str|None, default null).
%   Outputs, in this order: w, v, lambdaHistory, ResidualNormsHistory
%     w: The k eigenvalues, (k,): the largest first, or with largest=False the smallest first. float64 for a float64 X.
%     v: The eigenvectors, v[:, i] for w[i], (n, k), B-orthonormal, each with its entry of largest magnitude positive.
%     lambdaHistory: With retLambdaHistory=True, from the iteration: the eigenvalues of the start, of each iteration up to the best one, and of the final step, one row each, (rows, k).
%     ResidualNormsHistory: With retResidualNormsHistory=True, from the iteration: the residual norms of the same rows, (rows, k).
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('sparse.linalg.lobpcg'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('sparse.linalg.lobpcg', entry.spec, varargin{:});
end
