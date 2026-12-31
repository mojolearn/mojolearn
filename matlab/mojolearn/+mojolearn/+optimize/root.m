function varargout = root(varargin)
%ROOT  Find a root of n functions of n variables (SciPy's root), float32. fun is a mojolearn.optimize.UserObjective over a saved mojolearn.ops program that takes n values and answers n. method: 'hybr' (the default: Powell's hybrid method, MINPACK's hybrj, with the program's exact Jacobian), 'lm' (Levenberg-Marquardt, least_squares' own; fun may then answer more values than it takes), 'broyden1', 'broyden2', 'anderson', 'krylov' (Newton steps by the inner_method named, LGMRES by default, with exact Jacobian products),'linearmixing', 'diagbroyden', 'excitingmixing' or 'df-sane'. x0 is (n,), or (B, n): a batch of starts solved at once, each answer then with a leading axis B. Returns SciPy's OptimizeResult: x, success, status (not for 'df-sane'), message, fun, nfev and method; njev, fjac, r and qtf for 'hybr'; nit for the methods after 'lm'; inner_method for 'krylov'. options takes SciPy's numbers for the method: xtol, maxfev, factor ('hybr'); xtol, ftol, gtol, maxiter, factor ('lm'; factor, 100 when not given, is the first step's bound in units of the scaled size of x0, or the bound itself where x0 is 0); nit, maxiter, ftol, fatol, xtol, xatol, and alpha, max_rank, to_retain, M, w0, alphamax, inner_maxiter, outer_k given directly where SciPy nests them in jac_options; ftol, fatol, maxfev, M, sigma_eps, sigma_0 ('df-sane'). Example: the program (x0 + x1 - 3, x0 - x1 - 1) from (0, 0) gives (2, 1). Differences from SciPy: values are float32, so an xtol of 'hybr' below 4.8e-7 and an ftol of 'df-sane' below 9.5e-7 are taken as those; the options that set how SciPy differences the function (eps, band, col_deriv, rdiff) change nothing, since the derivatives are the program's own; inner_maxiter is also the length of LGMRES' cycle, which SciPy fixes at its default, 30. With 'lm' the residuals, the Jacobian, its factorizations, the solves and the steps over the variables are least_squares' own, made on the library's device: x0 given as a tensor on a GPU is read where it lies and x and fun stay there, as with every other method. Raises ValueError, in SciPy's words, for an unknown method and a wrong line search, and TypeError when the program does not answer as many values as it takes.
%   [x, success, status, message, fun, nfev, njev, fjac, r, qtf, nit, method, inner_method] = mojolearn.optimize.root(fun, x0, args, method, jac, tol, callback, options, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     x0: an array (F32). The start: (n,), or (B, n) for a batch of starts solved at once (fixed_point: any shape, one start).
%     diag: an array (F32), optional. The scale factor of each variable, (n,), positive (methods 'hybr' and 'lm'); None: the norms of the Jacobian's columns.
%     fun: The functions: a UserObjective whose program takes n values and answers n (or, with 'lm', at least n) (estimator|None, default null).
%     args: SciPy's extra arguments of the function: numbers, one or several, that fill the program's last inputs in their order; the variables are the inputs before them (float|tuple|list|array|None, default null).
%     method: 'hybr', 'lm', 'broyden1', 'broyden2', 'anderson', 'krylov', 'linearmixing', 'diagbroyden', 'excitingmixing' or 'df-sane' (str, default "hybr").
%     jac: None, True or False: the program's own Jacobian, exact in every case, so False takes no differences ('hybr', 'lm'; another method warns, as SciPy's, that it does not use it). Or an approximation given as an object with its parameters, for its own method: BroydenFirst ('broyden1'), BroydenSecond ('broyden2'), Anderson, DiagBroyden, LinearMixing, ExcitingMixing or KrylovJacobian ('krylov') (estimator|bool|None, default null).
%     tol: SciPy's one tolerance: xtol for 'hybr', 'lm' and the Jacobian approximations, ftol for 'df-sane'. An option of the same name wins (float|None, default null).
%     callback: SciPy's per-iteration callback: only None is taken (None, default null).
%     options: The method's numbers, listed in the function's description; another key is SciPy's OptimizeWarning (dict|None, default null).
%     line_search: SciPy's option of that name (a word, so an argument of its own): 'armijo' (the default), 'wolfe' (More and Thuente's search) or 'none' for the Jacobian approximations; 'cruz' (the default) or 'cheng' for 'df-sane' (str|None, default null).
%     inner_method: The solver of 'krylov''s Newton steps (SciPy: jac_options={'method': ...}): 'lgmres' (the default), 'gmres', 'bicgstab', 'cgs', 'minres' (for a symmetric Jacobian) or 'tfqmr' (str|None, default null).
%     inner_M: The preconditioner of 'krylov''s inner solves: InverseJacobian(BroydenFirst(...)), or of a BroydenSecond, DiagBroyden, LinearMixing or ExcitingMixing, which follows the iteration as SciPy's does; None: none. It multiplies from the right, so the inner solves end at the same residual with it as without (estimator|None, default null).
%     reduction_method: How 'broyden1' and 'broyden2' keep at most options['max_rank'] updates (SciPy's option of that name): 'restart' (the default) drops them all, 'simple' the oldest, 'svd' all but the to_retain largest singular parts (str|None, default null).
%     numeric_mode: Numeric mode of this call: None or this library's own (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: x, success, status, message, fun, nfev, njev, fjac, r, qtf, nit, method, inner_method
%     x: The root found, (n,) or (B, n).
%     success: Whether the method converged: a scalar or (B,).
%     status: SciPy's status: 1 converged ('lm': 1 to 4); absent for 'df-sane'.
%     message: SciPy's message (one str, or a list of B).
%     fun: The functions' values at x.
%     nfev: Evaluations of the program.
%     njev: 'hybr': Jacobians formed.
%     fjac: 'hybr': the transposed orthogonal factor of the last Jacobian, (n, n), as SciPy gives it.
%     r: 'hybr': its upper triangular factor, packed by rows.
%     qtf: 'hybr': the transposed orthogonal factor times fun.
%     nit: Iterations (every method but 'hybr' and 'lm').
%     method: The name of the method that ran.
%     inner_method: 'krylov': the name of the solver of its steps that ran.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('optimize.root'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('optimize.root', entry.spec, varargin{:});
end
