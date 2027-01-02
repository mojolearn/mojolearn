function varargout = multiple_shooting(varargin)
%MULTIPLE_SHOOTING  Fit the numbers of a differential equation dy/dt = f(t, y, args) to observations of its solution by multiple shooting. The time is cut into segments. Each is integrated from a state of its own, which is fitted too, and the segments are made to join: the end of one meets the start of the next. So an error of the first guess does not grow along the whole trajectory, and a fit converges where the integration over all of it would wander off or overflow. fun is a mojolearn.optimize.UserObjective over a saved mojolearn.ops program that takes t (one value), y (n values) and args' numbers and answers dy/dt, a neural network's among them: its weights are inputs behind y, and their numbers args. y holds the observations, (n, m), a row a component and a column a time of t; NaN marks one that was not made, so a component that is never observed is a row of NaN. What is made least is half the sum of ((solution - y) / sigma)^2, with continuity='penalty' and half continuity_weight times the sum of the squared gaps, or with continuity='constraint' under gaps of 0, by the augmented Lagrangian. Several trajectories of one equation are fitted together by y0 with a row a trajectory, (B, n), and y (B, n, m): args is common to them, each has its own segments, cut at the same times, and trajectories seen at different times share one t that holds them all, NaN where one was not seen; states, y and gaps have the same first axis then. observe is a program of what is measured where that is not the state itself: it takes what fun takes, t, y and args' numbers, and answers the k numbers that y's rows hold, (k, m); the segments still join in all the states. All segments of all trajectories are integrated at once, with the exact derivatives of each in its own start and in args (forward sensitivity), so an iteration costs one segment's time; the steps are least_squares' trust-region methods. With one segment this is single shooting: y is then what forward_sensitivity answers at the fitted numbers, to the bit. Returns args; states, each segment's start, (segments, n); y, the fitted trajectory at t, (n, m); gaps, what is left between the segments; segment_times, where they begin and the last one ends; cost; fun, the weighted residuals, by component and then by segment the gaps; optimality, nfev, njev, status, message and success as least_squares; multipliers with 'constraint', jac with return_jac=True and hess with hessian=True. Limits: n (1 + n + args) is at most 16384. For very many segments the memory of a fit grows as their number, with tr_solver 'lsmr'. In a recording mojolearn.ops Session args and states have gradients in y and sigma, in y0 where it is given (fit_y0=False) and in the bounds that hold a number, by the implicit function theorem at the solution; the backward solves a system of all the unknowns, whose memory grows as the square of the segments with 'penalty'. The times and the bounds are read on the host. The observations, their errors and the first numbers given as tensors on a GPU are read where they lie, and the answers of such a call stay there, but for segment_times and the counts. float32, with each segment's times counted from its own start. Example: y' = a y seen at t = 0, 1, 2 as 1, 2, 4 has a = ln 2 = 0.6931 and, with two segments, the states 1 and 2.
%   [args, states, y, gaps, segment_times, cost, fun, jac, optimality, multipliers, hess, nfev, njev, status, message, success] = mojolearn.integrate.multiple_shooting(fun, t, y, y0, args, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     t: an array (F64). The times of the observations, (m,), ascending, two at least; the integration starts at the first. Read on the host.
%     y: an array (F32). The observations, (n, m), NaN where there is none; with observe a row a number it answers; of several trajectories (B, n, m). A tensor on a GPU is read where it lies.
%     y0: an array (F32). The state at t[0], (n,), or a row a trajectory, (B, n): the first guess of it, or with fit_y0=False the state itself. A tensor on a GPU is read where it lies.
%     args: an array (F32), optional. The first guess of the numbers fitted, for the inputs of fun after t and y, in their order. None: fun has none, and the states alone are fitted. A tensor on a GPU is read where it lies.
%     segment_times: an array (F64), optional. The times where one segment ends and the next begins, (segments - 1,), ascending between the first and the last of t, in the place of n_segments. Read on the host.
%     states0: an array (F32), optional. The first guess of each segment's start, (segments, n), of several trajectories (B, segments, n); with fit_y0=False its first row is not read. None: y0, then the observations at the segments' times, on the line between the nearest two, and y0's value for a component that was never observed; with observe, whose observations are no states, y0 for every segment. A tensor on a GPU is read where it lies.
%     sigma: an array (F32), optional. The errors of the observations, positive: one number, one a component, (n,), or one an observation, of y's shape. None is 1. A tensor on a GPU is read where it lies.
%     args_lower: an array (F32), optional. The lower bounds of args, one a number; None is -inf. Read on the host.
%     args_upper: an array (F32), optional. The upper bounds of args, one a number; None is inf. Read on the host.
%     fun: The right-hand side: a UserObjective whose program takes t, y and args' numbers and answers dy/dt (estimator|None, default null).
%     n_segments: How many segments, each beginning at a time of t, with as equal a count of observed intervals as can be; below the number of times. 1 is single shooting. None: 8, or one an interval where there are fewer, or what segment_times says (int|None, default null).
%     observe: What is measured of the state: a UserObjective whose program takes what fun's takes, t, y and args' numbers, and answers the numbers of a column of y. None: the state itself (estimator|None, default null).
%     continuity: How the segments are made to join: 'penalty' weighs their gaps against the observations, 'constraint' closes them (str, default "penalty").
%     continuity_weight: What a squared gap counts beside a squared residual, positive; with 'constraint' what it counts in the first solve (float, default 100.0).
%     constraint_tol: 'constraint' only: the largest gap left, as a part of the largest size of a segment's start (1 at least) (float, default 1e-05).
%     fit_y0: Whether the state at t[0] is fitted too, or is y0 (bool, default true).
%     method: How a segment is integrated, as solve_ivp's: 'RK45', 'RK23', 'DOP853', 'Radau', 'BDF' or 'LSODA' (str, default "RK45").
%     rtol: The relative tolerance of an integration's step, in the states and in their derivatives; at least 1.2e-5. Ten times finer than solve_ivp's by default: the fit compares solutions (float, default 0.0001).
%     atol: The absolute tolerance, not negative (float, default 1e-06).
%     solver: How the cost is made least, as least_squares' method: 'trf', 'dogbox', or 'lm' without bounds. Each unknown is scaled by its column of the Jacobian (str, default "trf").
%     tr_solver: least_squares' for 'trf' and 'dogbox': 'exact', a factorization of the Jacobian, whose memory grows as the square of the segments, or 'lsmr', products with it alone, which keep of each residual its own segment's slopes, so that the memory grows as the segments. None: 'exact', or 'lsmr' where the Jacobian would have more than 67 million entries (str|None, default null).
%     ftol: Stop when a step lowers the cost by less than ftol of it; 0 turns the test off. Below 1.2e-7 it is taken as that, here and in the next two (float, default 1e-08).
%     xtol: Stop when a step is shorter than xtol of the unknowns; 0 turns the test off (float, default 1e-08).
%     gtol: Stop when the gradient's largest entry is below gtol; 0 turns the test off (float, default 1e-08).
%     max_nfev: The most integrations of the segments, in all the solves of a fit together; None is 100 an unknown. 1 answers the residuals at the first guess (int|None, default null).
%     return_jac: Also answer jac, the derivative of fun in the unknowns as a matrix (bool, default false).
%     hessian: Also answer hess, the exact second derivative at the solution, by one integration of the second sensitivities: N (1 + N + args) values at most 1024, N = n (1 + n + args) (bool, default false).
%     numeric_mode: Numeric mode of this call: None or this library's own (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: args, states, y, gaps, segment_times, cost, fun, jac, optimality, multipliers, hess, nfev, njev, status, message, success
%     args: The fitted numbers, (k,); none of a fit without args.
%     states: Each segment's start, (segments, n); the first row is the state at t[0]. Of several trajectories (B, segments, n).
%     y: The fitted trajectory at t, or what observe answers of it, of the observations' shape; a time on a segment's start is read from that segment.
%     gaps: The end of each segment less the start of the next, (segments - 1, n), of several trajectories (B, segments - 1, n).
%     segment_times: Where the segments begin and the last one ends, (segments + 1,).
%     cost: Half the sum of fun's squares.
%     fun: The residuals in one line: (solution - y) / sigma by trajectory, component and time, 0 where there is no observation, then the gaps by trajectory, segment and component, times the square root of continuity_weight with 'penalty'.
%     jac: With return_jac: their derivative in the unknowns: args, then the first state of each trajectory, which fit_y0=False leaves out, then the other segments' starts, a trajectory's behind another's.
%     optimality: The largest entry of the gradient, as least_squares scales it for bounds; with 'constraint' of the Lagrangian's.
%     multipliers: With 'constraint' and two segments or more: the multiplier of each gap, of gaps' shape.
%     hess: With hessian: the second derivative of the cost in the unknowns; with multipliers, that of the observations' cost and of the multipliers' share of the gaps.
%     nfev: Evaluations of the residuals, in all the solves.
%     njev: Evaluations of the Jacobian.
%     status: least_squares' of the last solve: 1 gtol, 2 ftol, 3 xtol, 4 both, 0 max_nfev reached; 0 too where 'constraint' has not closed the gaps.
%     message: What status means, in words.
%     success: Whether a tolerance was met and the segments join as asked.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('integrate.multiple_shooting'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('integrate.multiple_shooting', entry.spec, varargin{:});
end
