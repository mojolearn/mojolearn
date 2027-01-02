function varargout = solve_dde_vjp(varargin)
%SOLVE_DDE_VJP  The gradient of a number in y0, args and history_args, given its gradient in the y that solve_dde answers at t_eval: the vector-Jacobian product of the solve, in float32, or with dtype='float64' in float64. The arguments are solve_dde's, t_eval required, with grad_y, of the shape of y. The solve is made again with every step kept, then the steps are taken backward by their exact derivative (the discrete adjoint): the gradient in a delayed state goes to the earlier step it was read from, or through the history's program to history_args, and where a program gives the delays the derivative of their times is included. The steps' ends are held as they were taken; where y0 makes the state jump at t0 and a program gives the delays, the time the jump arrives at moves with y and args, and its derivative is included too. Returns (grad_y0, grad_args, grad_history_args), each with a row a trajectory of a batch: grad_y0 is the gradient in the state at t0. Without y0 that state is the history's: grad_history_args then holds the whole gradient, grad_y0 the part of it that came by the first step's own state, which depends on the steps; give y0 for the gradient in the state alone. The other two are absent without args and history_args. What args or history_args shared by a batch get is the sum of the rows. Of a solve that ended early grad_y has the columns y has; in a batch the columns a trajectory did not reach are not read. A trajectory that failed has the gradient of the times it reached. The memory is twice that of every step of the solve. Example: with y'(t) = -y(t - 1) from y = 1 up to 0 over (0, 1), t_eval [1] and grad_y [[1]], the gradient in y0 = 1 is 1.
%   [grad_y0, grad_args, grad_history_args] = mojolearn.dde.solve_dde_vjp(f, history, t_span, delays, t_eval, grad_y, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     t_span: an array (F64). The interval (t0, tf), tf after t0. Two numbers of the call: a tensor given for them, as for t_eval, is read on the host, where the times decide the solver's steps.
%     t_eval: an array (F64), optional. The times to answer at, inside t_span and ascending; None answers at the solver's own steps, whose ends are the times the solution's derivatives jump at among others. Read on the host.
%     grad_y: an array (F32/F64). The gradient in solve_dde's y, (n, len(t_eval)), or (B, n, len(t_eval)) for a batch.
%     y0: an array (F32/F64), optional. The state at t0, (n,), or a row for each of a batch, (B, n). None is the history's own state there. Where it differs from that the solution jumps at t0: a delayed state before t0 is the history's, and from t0 on the solution's.
%     args: an array (F32/F64), optional. Numbers for the inputs of f, of events and of a program of delays after the state (and, for the first two, the delayed states), in their order: (count,), or a row for each of a batch, (B, count).
%     history_args: an array (F32/F64), optional. Numbers for the inputs of history after t, in their order: (count,), or a row for each of a batch, (B, count).
%     terminal: an array (F64), optional. Whether an event ends the integration: False, True, or the number of its occurrences that does; one for every event or one each. None: none does. Read on the host.
%     direction: an array (F64), optional. The crossings that count: positive from below zero to above, negative the other way, 0 both; one for every event or one each. None: both. Read on the host.
%     f: The right-hand side: a UserObjective whose program takes t (one value), y (n values), the state at t less each delay (n values each, in the order of delays; one input each or one input of all of them) and args' numbers, and answers dy/dt, n values (estimator|None, default null).
%     history: The solution up to t0: a UserObjective whose program takes t (one value) and history_args' numbers and answers the state, n values. It is asked at times of at most t0 (estimator|None, default null).
%     delays: The delays: a positive number, an array with one for each, or, for delays that depend on the time or on the state, a UserObjective whose program takes t, y and args' numbers and answers them. A program's delays must stay positive (float|array|list|estimator|None, default null).
%     method: The explicit Runge-Kutta pair, as in integrate.solve_ivp: 'RK45', 'RK23' or 'DOP853' (str, default "RK45").
%     events: The events: a UserObjective whose program takes what f's takes and answers one value an event (estimator|None, default null).
%     first_step: The first step's size, positive and at most the length of t_span; None lets the solver choose (float|None, default null).
%     max_step: The longest step taken, positive; infinite by default. No step is longer than the smallest delay in any case (float, default Inf).
%     rtol: The relative tolerance: a step's error is kept under atol + rtol |y|. One number, or one a component; at least 1.2e-5, or 2.2e-14 with dtype='float64' (float|array|list, default 0.001).
%     atol: The absolute tolerance, one number or one a component, not negative (float|array|list, default 1e-06).
%     dtype: The precision of the solve and of y, y_events and y_resets, or of solve_dde_vjp's gradients: None is 'float32'. 'float64' takes rtol down to 2.2e-14 and the numbers of the programs as they were written, and gives the same bits on every device; on an Apple GPU, which has no float64 unit, it is computed with integers and is many times slower. It is refused for a program that calls functions of the library (str|None, default null).
%     numeric_mode: Numeric mode of this call: None or this library's own (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: grad_y0, grad_args, grad_history_args
%     grad_y0: The gradient in the state at t0, (n,) or (B, n).
%     grad_args: With args: each trajectory's gradient in them, (count,) or (B, count).
%     grad_history_args: With history_args: each trajectory's gradient in them, (count,) or (B, count).
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('dde.solve_dde_vjp'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('dde.solve_dde_vjp', entry.spec, varargin{:});
end
