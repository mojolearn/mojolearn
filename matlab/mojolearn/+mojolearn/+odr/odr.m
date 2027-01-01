function varargout = odr(varargin)
%ODR  Fit a model y = f(beta, x) to data with errors in x and in y, SciPy's odr(fcn, beta0, y, x, ...): the parameters beta and the errors delta of x that make the sum over the observations of eps' We eps + delta' Wd delta least, where eps = f(beta, x + delta) - y: orthogonal distance regression. fcn is a mojolearn.optimize.UserObjective over a saved mojolearn.ops program of beta and x; its derivatives are exact. With job 1 the model is implicit, f(beta, x + delta) = 0 for every observation, and y is the count of its equations. The method is ODRPACK's trust-region Levenberg-Marquardt method, which takes each observation's errors out by themselves, so the work and the memory grow with n and not with its square. The fit is made in float64 on the device it runs on, the same bits on every one; arrays are float32. Returns beta, sd_beta and cov_beta: the parameters, their standard deviations, and their covariance before it is multiplied by res_var, as SciPy's. full_output=True adds a dict: delta, eps, xplus = x + delta and y = f(beta, xplus); res_var, the sum of squares over the degrees of freedom (the observations that some free parameter or error moves and whose weight is above 0, less the parameters the data determine; the sum itself where none is left); sum_square and its two parts; inv_condnum, the reciprocal condition number of the parameters' triangular factor, each column over its parameter's scale; rel_error, the relative error of fcn's values; work, what a restart takes; info, 1 to 4 for how it ended, 2 or 4 for an implicit model, 10 more where the data do not determine every parameter and 20 more where they determine none, and stopreason, that in words. In a recording mojolearn.ops Session beta and delta carry gradients in y, x, we, wd and extra_args (odr_vjp). On a GPU, x, y, we, wd, extra_args and work given as tensors are read where they lie and the arrays of the data's size stay there; the host reads beta0's few numbers and the ones at the end of work, and forms beta, sd_beta and cov_beta from the last step's. An estimator of a line through noisy abscissas: with a program of b1 x + b0 and y = x = [0, 1, 2], beta is (0, 1). Raises ValueError for weights that are not positive (semi)definite, a model that is not finite at beta0, and shapes that do not fit.
%   [beta, sd_beta, cov_beta, delta, eps, xplus, y, res_var, sum_square, sum_square_delta, sum_square_eps, inv_condnum, rel_error, work, info, stopreason] = mojolearn.odr.odr(fcn, beta0, y, x, we, wd, fjacb, fjacd, extra_args, ifixx, ifixb, job, iprint, errfile, rptfile, ndigit, taufac, sstol, partol, maxit, stpb, stpd, sclb, scld, work, iwork, full_output, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     beta0: an array (F32). The parameters' start, (p,), read on the host, one copy of a tensor.
%     y: an array (F32). The observed responses, (n,), or (q, n) with a row for each of q responses. For an implicit model the whole number q of its equations an observation.
%     x: an array (F32). The observed x, (n,), or (m, n) with a row for each of its m variables.
%     we: an array (F32), optional. The weights of the errors in y: one number for all; (q,), the diagonal of every observation's matrix; (n,), one number an observation, for one response; (q, q), every observation's matrix; (q, n), the diagonals; (q, q, n), the matrices. A weight of 0 leaves an observation out. None is 1. For an implicit model one positive number, the first penalty (10).
%     wd: an array (F32), optional. The weights of the errors in x, in the shapes of we with m for q; every one positive, every matrix positive definite. None is 1.
%     extra_args: an array (F32), optional. Numbers for the inputs of fcn, fjacb and fjacd after beta and x, in their order.
%     ifixx: an array (F32), optional. Which numbers of x have errors: 0 takes one as exact, another number does not; (m,) for every observation, or x's shape. None: all have.
%     ifixb: an array (F32), optional. Which parameters are fitted, (p,): 0 keeps one at its start, another number lets it move. None: all are fitted.
%     stpb: an array (F32), optional. Steps of finite differences in the parameters, (p,), each a part of its parameter's size: the derivative in beta is then taken by differences, forward ones, or central ones with deriv 1. None: the exact derivative.
%     stpd: an array (F32), optional. Those of x, (m,) or x's shape, for the derivative in x.
%     sclb: an array (F32), optional. Scales of the parameters, (p,), positive: about one over each one's size. They shape the steps, not the answer. None: from beta0.
%     scld: an array (F32), optional. Scales of the errors in x, positive: one number, (m,), or x's shape. None: from x.
%     work: an array (F64), optional. For a restart (job's first digit 1): the work an earlier fit of the same data and model answered; the fit goes on from it, and beta0 gives the scales alone; of a work on the device the parameters and the run's numbers come to the host in one copy. With del_init 1 and no restart: an array that begins with the errors of x to start from.
%     delta0: an array (F32), optional. The start of the errors in x, of x's shape; None is 0.
%     fcn: The model f(beta, x): a UserObjective whose program takes the parameters, p numbers in one input or in several, then x, then extra_args' numbers. Its x is either all the observations, (n,) or (m, n), and it answers (n,) or (q, n), as SciPy's function does; or one observation, m numbers, and it answers q (estimator|None, default null).
%     fjacb: The derivative of f in the parameters beta: a program of fcn's inputs that answers (q p, n), the row q' p + k that of response q' in parameter k, or q p numbers for one observation. None: the exact derivative of fcn's program, which is what a fit needs (estimator|None, default null).
%     fjacd: The derivative of f in x, as fjacb: (q m, n), or q m numbers for one observation. None: the exact one (estimator|None, default null).
%     job: ODRPACK's five digits, from the last: fit_type, 0 for errors in both variables, 1 for an implicit model, 2 for ordinary least squares, x exact; deriv, 0 or 1 for the derivatives of fcn itself, exact, or by forward (0) or central (1) differences where stpb, stpd or ndigit is given, 2 for fjacb and fjacd compared with the exact ones first, 3 for fjacb and fjacd as they are; var_calc, 0 for the covariance from derivatives at the solution, 1 from the last step's, 2 for none; del_init, 1 to start from the errors of x given, delta0 or the head of work; restart, 1 to go on from work. set_job writes it. None is 0 with fjacb and fjacd used where given (int|None, default null).
%     iprint: SciPy's printed reports: None only (None, default null).
%     errfile: SciPy's file of errors: None only (None, default null).
%     rptfile: SciPy's file of reports: None only (None, default null).
%     ndigit: The good decimal digits of fcn's values, where they have fewer than float64's: the derivatives not given are then taken by differences, with steps of 10^(-ndigit / 2 - 2) of a number's size, of 10^(-ndigit / 3) for central ones, unless stpb or stpd says others; and rel_error is 10^-ndigit. None, or less than 2: exact derivatives, and rel_error is measured (int|None, default null).
%     taufac: The first trust region's radius as a part of the first full step, in (0, 1]; None, or a value outside, is 1. Less where the first step goes too far (float|None, default null).
%     sstol: The fit ends when the sum of squares changes by less than this part of it, in (0, 1); None, or a value outside, is 1.49e-8, the square root of float64's rounding (float|None, default null).
%     partol: Or when the parameters and errors change by less than this part of their size, in (0, 1); None, or a value outside, is 3.67e-11, and 6.06e-6 for an implicit model (float|None, default null).
%     maxit: The most iterations. None, or a negative number, is 50, 10 for a restart, and 100 for an implicit model either way, which is what SciPy's odr does; 0 answers the numbers of the start itself (int|None, default null).
%     iwork: SciPy's integer work array: None only (None, default null).
%     full_output: Also answer the errors, the sums of squares and how the fit ended, in a dict (bool, default false).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: beta, sd_beta, cov_beta, delta, eps, xplus, y, res_var, sum_square, sum_square_delta, sum_square_eps, inv_condnum, rel_error, work, info, stopreason
%     beta: The fitted parameters, (p,).
%     sd_beta: Their standard deviations, the square roots of res_var times cov_beta's diagonal; 0 for one that was kept fixed.
%     cov_beta: Their covariance before the residual variance multiplies it, (p, p).
%     delta: With full_output: the errors in x, of its shape.
%     eps: With full_output: the errors in y, f(beta, x + delta) - y, of its shape; for an implicit model f itself.
%     xplus: With full_output: x + delta.
%     y: With full_output: f(beta, x + delta).
%     res_var: With full_output: the residual variance.
%     sum_square: With full_output: the weighted sum of squares.
%     sum_square_delta: With full_output: the part of the errors in x.
%     sum_square_eps: With full_output: the part of the errors in y; for an implicit model what the penalty leaves of f.
%     inv_condnum: With full_output: the reciprocal condition number of the parameters the data determine, 0 where they determine none or no covariance was asked for.
%     rel_error: With full_output: the relative error of fcn's values: 10^-ndigit, or as fcn's values at five points about beta0 show it, never less than float64's rounding, 2.2e-16.
%     work: With full_output: what a restart goes on from, (m n + p + 4,): delta in x's order, beta, the trust region's radius, the Levenberg-Marquardt parameter, an implicit model's penalty (else 0) and the iterations made. ODRPACK's array begins with delta too; the rest of its workspace, which SciPy's work_ind names (copies of the other answers, factors, scales), is not here.
%     info: With full_output: 1 the sum of squares converged, 2 the parameters did, 3 both, 4 the iterations ran out (an implicit model's is 2 or 4); 10 more where the problem is not of full rank at the solution, 20 more where no parameter is determined.
%     stopreason: With full_output: that in SciPy's words, a list.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('odr.odr'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('odr.odr', entry.spec, varargin{:});
end
