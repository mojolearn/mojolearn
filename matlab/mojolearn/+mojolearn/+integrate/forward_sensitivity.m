function varargout = forward_sensitivity(varargin)
%FORWARD_SENSITIVITY  Solve an initial value problem dy/dt = f(t, y), y(t0) = y0, and, beside it, the derivative of the solution in y0 and in args at every answered time (forward sensitivity analysis). The equation of the derivative S, dS/dt = (df/dy) S + df/dargs with S(t0) = [I, 0], is written exactly from fun's own program and integrated with the solution, in the same steps: rtol and atol hold for both, so the derivative is as accurate as the solution asks. Use it where a few numbers move many values (a fit's Jacobian, an error bar on a trajectory, which parameter matters when); the gradient of one loss in many numbers is cheaper through solve_ivp in a recording mojolearn.ops Session, which also differentiates t_span, t_eval and the times of events. fun, the methods and the options are solve_ivp's, and so are events, terminal and direction. The time of an event moves with the numbers too: where its function g is differentiable and crosses 0, d t_e / dp = -(dg/dy S + dg/dp) / (dg/dt + dg/dy f) by the implicit function theorem, and the state at the event moves with S + f d t_e / dp. They are answered as dt_events and dy_events beside t_events and y_events; where g only touches 0 the divisor is 0 and they are infinite or NaN. Returns t, y (n, m), dy (n, K, m), d y_i / d p_k at [i, k, j] with the K numbers those of y0 and then those of args (wrt='y0' or 'args': those alone), and solve_ivp's counts, status, message and success. With wrt='t0' the one number is t0, the time the solution starts at: the derivative obeys dS/dt = (df/dy) S from S(t0) = -f(t0, y0), which is one evaluation of fun a state before the integration (a y0 on a GPU comes home for it, once). n (1 + K) is at most 1024. y0 of shape (B, n) integrates B initial states at once, as solve_ivp's, each in steps of its own, and wants t_eval: y is (B, n, m), dy (B, n, K, m), NaN where a state did not come, and the arrays of events are (B, k), (B, k, n), (B, k, K) and (B, k, n, K), NaN past a state's own. In a recording Session y and dy carry gradients in y0 and args, with t_eval given, by the continuous adjoint of the joined equation, and so do t_events, y_events, dt_events and dy_events of one state, with or without t_eval, where the event crosses 0. y0 and args given as tensors on a GPU are read there and y and dy stay there. float32. Example: y' = a y from 2 with a = -0.5 has at t = 2 y = 0.7358, d y / d y0 = 0.3679 and d y / d a = 1.4715.
%   [t, y, dy, t_events, y_events, dt_events, dy_events, nfev, njev, nlu, status, message, success] = mojolearn.integrate.forward_sensitivity(fun, t_span, y0, args, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     t_span: an array (F64). The interval (t0, tf); tf may be the smaller. Read on the host.
%     y0: an array (F32). The state at t0, (n,), or a batch of them, (B, n).
%     args: an array (F32), optional. Numbers for the inputs of fun after t and y, in their order; every state of a batch has the same.
%     t_eval: an array (F64), optional. The times to answer at, inside t_span and in the order of the integration; None answers at the solver's own steps. Read on the host.
%     terminal: an array (F64), optional. Whether an event ends the integration, as solve_ivp's: False, True, or the number of its occurrences that does; one for every event or one each. None: none does. Read on the host.
%     direction: an array (F64), optional. The crossings that count, as solve_ivp's: positive from below zero to above, negative the other way, 0 both; one for every event or one each. None: both. Read on the host.
%     fun: The right-hand side: a UserObjective whose program takes t, y and args' numbers and answers dy/dt (estimator|None, default null).
%     wrt: Which numbers the derivative is in: 'y0', 'args', None for y0's and then args', or 't0' for the one time the solution starts at (str|None, default null).
%     method: 'RK45', 'RK23', 'DOP853', 'Radau', 'BDF' or 'LSODA', as solve_ivp's (str, default "RK45").
%     events: The events: a UserObjective whose program takes what fun's takes and answers one value an event (estimator|None, default null).
%     first_step: The first step's size, positive and at most the length of t_span; None lets the solver choose (float|None, default null).
%     max_step: The longest step taken, positive; infinite by default (float, default Inf).
%     rtol: The relative tolerance of a step's error, in y and in dy; at least 1.2e-5 (float, default 0.001).
%     atol: The absolute tolerance, not negative (float, default 1e-06).
%     numeric_mode: Numeric mode of this call: None or this library's own (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: t, y, dy, t_events, y_events, dt_events, dy_events, nfev, njev, nlu, status, message, success
%     t: The times, (m,): t_eval's up to where the integration ended, or t0 and the end of every step.
%     y: The states at t, (n, m), or (B, n, m) for a batch.
%     dy: Their derivatives, (n, K, m): state i, number k, time j; (B, n, K, m) for a batch.
%     t_events: With events: a list with the times of each event, (k,).
%     y_events: With events: a list with the states at those times, (k, n).
%     dt_events: With events: a list with the derivatives of those times, (k, K).
%     dy_events: With events: a list with the derivatives of those states, (k, n, K), the motion of the time counted.
%     nfev: Evaluations of the joined right-hand side.
%     njev: Evaluations of its Jacobian ('Radau' and 'BDF'; else 0).
%     nlu: LU factorizations ('Radau' and 'BDF'; else 0).
%     status: 0: the end of t_span was reached; 1: a terminal event happened; -1: a step failed.
%     message: What status means, in words.
%     success: True when status is not -1.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('integrate.forward_sensitivity'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('integrate.forward_sensitivity', entry.spec, varargin{:});
end
