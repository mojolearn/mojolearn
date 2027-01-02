function varargout = least_squares(varargin)
%LEAST_SQUARES  Solve a nonlinear least-squares problem with bounds on the variables (SciPy's least_squares), in float32, or in float64 with dtype='float64': minimize 1/2 sum(rho(r_i(x)^2)) over lb <= x <= ub. fun is a mojolearn.optimize.UserObjective over a saved mojolearn.ops program that takes the variables (one input or more, x0 holding their values one after another) and answers the vector of residuals. method 'trf' (the Trust Region Reflective method, the default, with bounds and the robust losses), 'dogbox' (the dogleg method in a rectangular trust region, with bounds and the robust losses) or 'lm' (MINPACK's Levenberg-Marquardt, without bounds, at least as many residuals as variables). The Jacobian is always exact: the program is differentiated. Returns SciPy's OptimizeResult: x, cost, fun (the residuals), jac, grad, optimality, active_mask, nfev, njev, status, message, success. Example: residuals (x_1 - 1, 2 (x_2 - 3)) from (0, 0) give x = (1, 3), cost 0. Differences from SciPy: values are float32 unless dtype asks for float64, so a tolerance below 1.2e-7 is taken as that (None, or one below 2.2e-16, turns its test off), and a solve whose trust region has shrunk to nothing ends with status 3; jac takes None only and callables are refused, since the Jacobian is the program's own, exact; jac_sparsity makes it in fewer sweeps. The residuals, the Jacobian, their sums and the trust-region steps over the variables are made on the library's device: x0 and args given as tensors on a GPU are read where they lie, and x, cost, fun, jac, grad, optimality and active_mask of such a call stay there; between its steps the library reads a few numbers of the solve (its status and counts, the radius), never the variables. Bounds given as tensors on a GPU are checked and read where they lie too (the library reads two flags of them: whether a lower bound is not below its upper one, and whether any is finite), and the answers of such a call stay there. Raises ValueError, in SciPy's words, for a start outside the bounds, bounds that are not ascending, tolerances that are all off, bounds or a robust loss with 'lm', and residuals that are not finite at the start.
%   [x, cost, fun, jac, grad, optimality, active_mask, nfev, njev, status, message, success] = mojolearn.optimize.least_squares(fun, x0, jac, bounds_lower, bounds_upper, method, ftol, xtol, gtol, x_scale, loss, f_scale, diff_step, tr_solver, tr_options, jac_sparsity, max_nfev, verbose, args, kwargs, callback, workers, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     x0: an array (F32/F64). The start, (n,), or one number, taken in the precision dtype names. A tensor on a GPU is read where it lies.
%     bounds_lower: an array (F32/F64), optional. The lower bounds, (n,), or one number for every variable, in the precision dtype names; None is -inf. A tensor on a GPU is checked and read where it lies.
%     bounds_upper: an array (F32/F64), optional. The upper bounds, (n,), or one number for every variable, in the precision dtype names; None is inf. A tensor on a GPU is checked and read where it lies.
%     jac_sparsity: an array (F32), optional. The structure of the Jacobian, (m, n): not 0 wherever it may differ from 0. Its columns are taken in groups that share no row (differentiate.group_columns), one sweep of the program a group and not one a column, and the Jacobian's numbers are the same. It is taken as it is stated: an entry it misses is wrong in the Jacobian, as in SciPy, and the solve then steps by a wrong matrix. As in SciPy it asks for tr_solver 'lsmr' where none is named, and is refused with 'exact' and with method 'lm'. Read on the host.
%     fun: The residuals: a UserObjective whose program answers a vector (estimator|None, default null).
%     jac: SciPy's Jacobian (a callable, or a finite-difference scheme): the exact one of the program is always used, so only None is taken (None, default null).
%     method: 'trf', 'dogbox' or 'lm' (str, default "trf").
%     ftol: Stop when a step lowers the cost by less than ftol of it; None turns the test off (float|None, default 1e-08).
%     xtol: Stop when a step is shorter than xtol of x; None turns the test off (float|None, default 1e-08).
%     gtol: Stop when the gradient's largest entry ('trf': scaled for the bounds) is below gtol, or for 'lm' the largest cosine between the residuals and a column of the Jacobian; None turns the test off (float|None, default 1e-08).
%     x_scale: Each variable's scale: a number, one a variable, or 'jac' (the inverse norms of the Jacobian's columns, updated); None is 1 for 'trf' and 'jac' for 'lm' (float|str|array|list|None, default null).
%     loss: The loss of a squared residual: 'linear', 'soft_l1', 'huber', 'cauchy' or 'arctan' ('trf') (str, default "linear").
%     f_scale: The residual at which a robust loss turns from quadratic, positive ('linear' does not depend on it) (float, default 1.0).
%     diff_step: SciPy's finite-difference step: only None is taken (None, default null).
%     tr_solver: The trust-region subproblem's solver for 'trf' and 'dogbox': 'exact' (a QR factorization of the Jacobian), or None for it; 'lsmr' (the LSMR iteration on products with the Jacobian: for 'trf' the best step in the plane of its answer and the gradient) (str|None, default null).
%     tr_options: The options of tr_solver 'lsmr', SciPy's: damp (0), atol and btol (1e-6), conlim (1e8), maxiter (the number of variables) and, for method 'trf', regularize (True: a term that helps where the Jacobian has no full rank). Not read by 'exact' (dict|None, default null).
%     max_nfev: The most evaluations of the residuals; None is 100 n (int|None, default null).
%     verbose: Must be 0 (int, default 0).
%     args: SciPy's extra arguments of fun: numbers, one or several, that fill the program's last inputs in their order; the variables are the inputs before them (float|tuple|list|array|None, default null).
%     kwargs: SciPy's keyword arguments of fun: only None is taken (None, default null).
%     callback: SciPy's per-iteration callback: only None is taken (None, default null).
%     workers: SciPy's map for its finite differences: only None is taken (None, default null).
%     dtype: The precision of the solve and of the answers: None is 'float32'. 'float64' is SciPy's, by every method, tr_solver and loss: x0, the bounds and args in float64, the numbers of fun's program as they were written and its arrays as the float32 numbers they are; a tolerance is then taken down to 2.2e-16. The same bits on every device. It takes a program of mojolearn.ops alone, not one that calls functions of the library, and has no gradient in a recording Session. This library's own keyword; SciPy has none (str|None, default null).
%     numeric_mode: Numeric mode of this call: None or this library's own (the answer is the same in both) (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: x, cost, fun, jac, grad, optimality, active_mask, nfev, njev, status, message, success
%     x: The solution, (n,), float32, or float64 with dtype='float64', as cost, fun, jac, grad and optimality are.
%     cost: The cost at x: half the sum of the losses.
%     fun: The residuals at x, (m,).
%     jac: The Jacobian at x, (m, n); with a robust loss its rows scaled so that jac' jac is the Gauss-Newton approximation of the cost's Hessian, as SciPy's.
%     grad: The cost's gradient at x, (n,).
%     optimality: The first-order optimality: the largest entry of the gradient, scaled for the bounds.
%     active_mask: -1 where x is at its lower bound, 1 at its upper one, else 0, (n,).
%     nfev: Evaluations of the residuals.
%     njev: Evaluations of the Jacobian.
%     status: SciPy's: 0 max_nfev reached, 1 gtol, 2 ftol, 3 xtol, 4 both ftol and xtol.
%     message: SciPy's message of the status.
%     success: Whether a tolerance was met (status above 0).
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('optimize.least_squares'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('optimize.least_squares', entry.spec, varargin{:});
end
