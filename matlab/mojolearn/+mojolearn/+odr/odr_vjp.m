function varargout = odr_vjp(varargin)
%ODR_VJP  The gradient of a number in the data of a fit, given its gradient in the fitted beta (and delta): the vector-Jacobian product of odr, by the implicit function theorem at the solution. The arguments are odr's, and grad_beta and grad_delta. The fit is made again, then one linear solve with the whole Hessian of the sum of squares, the second derivatives of fcn among it, each observation's errors taken out as in the fit. Returns grad_x and grad_y, of their shapes, and grad_extra_args, grad_we and grad_wd where those are given, of theirs; the gradient in a matrix of weights is that of its symmetric part. An implicit model has no grad_y and no grad_we. The start, the scales and what was kept fixed have no gradient. Example: for the line y = b x with x exact (job 2) and data x = [1, 2], y = [1, 2], b is sum(x y) / sum(x x), and grad_beta = [1] gives grad_y = [0.2, 0.4]. Raises ValueError where the solution is no strict minimum: a parameter the data do not determine has no derivative.
%   [grad_x, grad_y, grad_extra_args, grad_we, grad_wd] = mojolearn.odr.odr_vjp(fcn, beta0, y, x, grad_beta, we, wd, fjacb, fjacd, extra_args, ifixx, ifixb, job, taufac, sstol, partol, maxit, sclb, scld, work, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     beta0: an array (F32). The parameters' start, (p,), read on the host, one copy of a tensor.
%     y: an array (F32). The observed responses, (n,), or (q, n) with a row for each of q responses. For an implicit model the whole number q of its equations an observation.
%     x: an array (F32). The observed x, (n,), or (m, n) with a row for each of its m variables.
%     grad_beta: an array (F32). The number's gradient in the fitted beta, (p,), read on the host, one copy of a tensor.
%     we: an array (F32), optional. The weights of the errors in y: one number for all; (q,), the diagonal of every observation's matrix; (n,), one number an observation, for one response; (q, q), every observation's matrix; (q, n), the diagonals; (q, q, n), the matrices. A weight of 0 leaves an observation out. None is 1. For an implicit model one positive number, the first penalty (10).
%     wd: an array (F32), optional. The weights of the errors in x, in the shapes of we with m for q; every one positive, every matrix positive definite. None is 1.
%     extra_args: an array (F32), optional. Numbers for the inputs of fcn, fjacb and fjacd after beta and x, in their order.
%     ifixx: an array (F32), optional. Which numbers of x have errors: 0 takes one as exact, another number does not; (m,) for every observation, or x's shape. None: all have.
%     ifixb: an array (F32), optional. Which parameters are fitted, (p,): 0 keeps one at its start, another number lets it move. None: all are fitted.
%     sclb: an array (F32), optional. Scales of the parameters, (p,), positive: about one over each one's size. They shape the steps, not the answer. None: from beta0.
%     scld: an array (F32), optional. Scales of the errors in x, positive: one number, (m,), or x's shape. None: from x.
%     work: an array (F64), optional. For a restart (job's first digit 1): the work an earlier fit of the same data and model answered; the fit goes on from it, and beta0 gives the scales alone; of a work on the device the parameters and the run's numbers come to the host in one copy. With del_init 1 and no restart: an array that begins with the errors of x to start from.
%     delta0: an array (F32), optional. The start of the errors in x, of x's shape; None is 0.
%     grad_delta: an array (F32), optional. Its gradient in the fitted delta, of x's shape; None is 0.
%     fcn: The model f(beta, x): a UserObjective whose program takes the parameters, p numbers in one input or in several, then x, then extra_args' numbers. Its x is either all the observations, (n,) or (m, n), and it answers (n,) or (q, n), as SciPy's function does; or one observation, m numbers, and it answers q (estimator|None, default null).
%     fjacb: The derivative of f in the parameters beta: a program of fcn's inputs that answers (q p, n), the row q' p + k that of response q' in parameter k, or q p numbers for one observation. None: the exact derivative of fcn's program, which is what a fit needs (estimator|None, default null).
%     fjacd: The derivative of f in x, as fjacb: (q m, n), or q m numbers for one observation. None: the exact one (estimator|None, default null).
%     job: ODRPACK's five digits, from the last: fit_type, 0 for errors in both variables, 1 for an implicit model, 2 for ordinary least squares, x exact; deriv, 0 or 1 for the derivatives of fcn itself, exact, or by forward (0) or central (1) differences where stpb, stpd or ndigit is given, 2 for fjacb and fjacd compared with the exact ones first, 3 for fjacb and fjacd as they are; var_calc, 0 for the covariance from derivatives at the solution, 1 from the last step's, 2 for none; del_init, 1 to start from the errors of x given, delta0 or the head of work; restart, 1 to go on from work. set_job writes it. None is 0 with fjacb and fjacd used where given (int|None, default null).
%     taufac: The first trust region's radius as a part of the first full step, in (0, 1]; None, or a value outside, is 1. Less where the first step goes too far (float|None, default null).
%     sstol: The fit ends when the sum of squares changes by less than this part of it, in (0, 1); None, or a value outside, is 1.49e-8, the square root of float64's rounding (float|None, default null).
%     partol: Or when the parameters and errors change by less than this part of their size, in (0, 1); None, or a value outside, is 3.67e-11, and 6.06e-6 for an implicit model (float|None, default null).
%     maxit: The most iterations. None, or a negative number, is 50, 10 for a restart, and 100 for an implicit model either way, which is what SciPy's odr does; 0 answers the numbers of the start itself (int|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: grad_x, grad_y, grad_extra_args, grad_we, grad_wd
%     grad_x: The gradient in x, of its shape.
%     grad_y: The gradient in y, of its shape; absent for an implicit model.
%     grad_extra_args: With extra_args: the gradient in them, of their shape.
%     grad_we: With we: the gradient in it, of its shape; absent for an implicit model.
%     grad_wd: With wd: the gradient in it, of its shape.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('odr.odr_vjp'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('odr.odr_vjp', entry.spec, varargin{:});
end
