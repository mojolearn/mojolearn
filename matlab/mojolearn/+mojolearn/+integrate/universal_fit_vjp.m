function varargout = universal_fit_vjp(varargin)
%UNIVERSAL_FIT_VJP  The gradient of a number in the observations of a fit and in their errors, from its gradient in the learned args: what the backward of a recorded universal_fit calls. The arguments are universal_fit's, of an ordinary equation; the fit is made again and differentiated at its solution by the implicit function theorem (integrate.multiple_shooting's own rule), where the gradient of its loss is 0. So a fit by 'adjoint' needs tol, which says that it ended there, and is refused without it, where the epochs ran out first, and where it stopped more than tol above the least of the loss. Returns grad_y, 0 where an observation is NaN, grad_y0, and with sigma grad_sigma.
%   [grad_y, grad_y0, grad_sigma] = mojolearn.integrate.universal_fit_vjp(equation, t, y, y0, grad, args, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     equation: an array (U32). The equation, as universal_equation answers it. It is read on the host.
%     t: an array (F64). The times, (m,), rising, two at least, evenly spaced or not; the first is that of y0. Read on the host.
%     y: an array (F32). The observations, (n, m), a row a number of the state (or of what observe answers) and a column a time, with a first axis of trajectories where y0 has one; NaN where there is none, so trajectories seen at different times share one t that holds them all. Read on the host, and once sent to the device.
%     y0: an array (F32). The state at t[0], (n,), or a row a trajectory, (B, n).
%     grad: an array (F32). The number's gradient in the learned args, of their shape.
%     args: an array (F32), optional. The equation's numbers, the physical ones and then the network's, as universal_equation or a fit answers them.
%     sigma: an array (F32), optional. The errors of the observations, positive: one number, one a number observed, (n,), or of y's shape. None is 1.
%     args_lower: an array (F64), optional. The lower bounds of args, one a number, -inf for none. A bounded number begins strictly inside. Read on the host.
%     args_upper: an array (F64), optional. The upper bounds of args, one a number, inf for none. Read on the host.
%     args_fixed: an array (I64), optional. One mark a number of args: not 0 (or True) where it is known and stays as it was given. None: every number is fitted. Read on the host.
%     observe: The fit's: what is measured of the state (estimator|None, default null).
%     fit_y0: Whether the state at t[0] is fitted too, from y0 on, or is y0 (bool, default false).
%     training: The fit's: 'multiple_shooting', or 'adjoint' with tol (str, default "adjoint").
%     optimizer: The fit's, which multiple shooting does not read (str, default "adam").
%     learning_rate: The fit's, which multiple shooting does not read (float, default 0.01).
%     epochs: The fit's, which multiple shooting does not read (int, default 300).
%     tol: Of a fit by an optimizer: stop once the loss has not fallen by tol below its least for n_iter_no_change steps; the fit then ended at a solution and has a gradient. None makes every step (float|None, default null).
%     n_iter_no_change: With tol: how many steps in a row the loss may stand still, at least 1 (int, default 10).
%     n_segments: 'multiple_shooting' only: the segments, as multiple_shooting's. A delay equation is cut where its delays say, and takes None (int|None, default null).
%     continuity: 'multiple_shooting' only: how the segments join, as multiple_shooting's; of a stochastic or a delay equation 'penalty' (str, default "penalty").
%     continuity_weight: 'multiple_shooting' only: what a squared gap counts, as multiple_shooting's (float, default 100.0).
%     max_nfev: 'multiple_shooting' of an ordinary equation only: the most integrations of the segments, as multiple_shooting's (int|None, default null).
%     method: The solver's method: solve_ivp's 'RK45', 'RK23', 'DOP853', 'Radau', 'BDF' or 'LSODA'; of a stochastic equation sde.sdeint's ('euler', 'milstein', ..), of a delay equation dde.solve_dde's. None is that solver's own default (str|None, default null).
%     rtol: The solver's relative tolerance, at least 1.2e-5; a stochastic equation reads dt instead (float, default 0.0001).
%     atol: The solver's absolute tolerance (float, default 1e-06).
%     dt: The step of a stochastic equation; the others choose theirs by rtol and atol (float, default 0.01).
%     n_paths: The paths of a stochastic equation from each start, all solved at once; an equation without noise has one (int, default 1).
%     random_state: The seed of the network's first numbers, and of a stochastic equation's Brownian paths, the same at every step of a fit. None is 0. Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ in a reproducible sequence (int|None|estimator, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: grad_y, grad_y0, grad_sigma
%     grad_y: The gradient in y, of its shape.
%     grad_y0: The gradient in y0, of its shape; 0 with fit_y0=True, where y0 is a first guess.
%     grad_sigma: With sigma: the gradient in it, of its shape.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('integrate.universal_fit_vjp'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('integrate.universal_fit_vjp', entry.spec, varargin{:});
end
