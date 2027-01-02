function varargout = solve_dae(varargin)
%SOLVE_DAE  Solve a system of differential-algebraic equations of index 1 from t0 to tf, float32: F(t, y, dy/dt) = 0, or with mass the semi-explicit form M(t, y) dy/dt = f(t, y) whose mass matrix M is singular. fun, mass and events are mojolearn.optimize.UserObjective objects over saved mojolearn.ops programs whose first input is t (one value) and whose second is y (n values); without mass fun's third is yp, dy/dt (n values); args' numbers come last. method 'Radau' (the implicit Runge-Kutta method Radau IIA of order 5, the default) or 'BDF' (variable order 1 to 5), with solve_ivp's step control, interpolants and events; the Jacobians in y and dy/dt are the programs' exact derivatives. Both methods meet the algebraic equations at the end of every step. THE START is made consistent first: from y0 and the guess yp0 the nearest pair that satisfies the equations is found by Newton's method, moving the algebraic components of y0 and the slopes of the others only, so a rough guess of an algebraic component is enough; consistent_initial_conditions answers that pair. A system whose index is above 1 at the start is refused in words: its algebraic equations do not determine the algebraic components, and have to be differentiated in t first. reset and event_times are solve_ivp's: an event, or a given time, changes the state, and the integration goes on from there. The state a reset answers is made consistent as the start is: its differential components stay, the algebraic ones are found again at the event's time, and y_resets holds that state; where none is found the solve ends with status -1 and says so. Returns solve_ivp's result: t, y (one row a component), t_events, y_events, nfev, njev, nlu, status (0 the end of t_span was reached, 1 a terminal event, -1 the step fell below the spacing of numbers), message, success; the first column of y at the solver's own steps is the consistent start. y0 of shape (B, n) integrates B states at once, on the GPU one thread each: with t_eval, y is (B, n, len(t_eval)). In a recording mojolearn.ops Session y carries gradients with respect to y0, yp0 and args, the exact derivative of the steps taken (solve_dae_vjp); a solve with reset or event_times has none. dy/dt at a time t of the solution is consistent_initial_conditions(fun, y, t0=t). Example: y1' = -y1, 0 = y1 - y2 from (1, 0): solve_dae(fun, [0, 1], [1.0, 0.0], mass=[[1, 0], [0, 0]], t_eval=[0, 1]) with fun answering (-y1, y1 - y2) gives y near [[1, 0.3679], [1, 0.3679]]. Raises ValueError, in SciPy's words, for a t_eval outside t_span or not sorted, a y0 that is not finite, and steps or tolerances out of range.
%   [t, y, t_events, y_events, nfev, njev, nlu, status, message, success, ts, interpolants, y_resets] = mojolearn.dae.solve_dae(fun, t_span, y0, yp0, method, t_eval, dense_output, events, args, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     t_span: an array (F64). The interval (t0, tf); tf may be the smaller. Two numbers of the call: a tensor given for them, as for t_eval, is read on the host, where the times decide the solver's steps.
%     y0: an array (F32). The state at t0, (n,), or a batch of them, (B, n). Its algebraic components may be guesses.
%     yp0: an array (F32), optional. A guess of dy/dt at t0, of y0's shape; None is 0.
%     t_eval: an array (F64), optional. The times to answer at, inside t_span and in the order of the integration; None answers at the solver's own steps. Read on the host.
%     args: an array (F32), optional. Numbers for the last inputs of fun, mass and events, in their order; every state of a batch has the same.
%     event_times: an array (F64), optional. Times inside t_span, in the order of the integration and no two alike, at which the state is reset by the last row of reset (or each by a row of its own), as integrate.solve_ivp's; a step ends on each. Without reset the differential components stay as they are and the algebraic ones are found again, for equations that jump at a known time. Read on the host.
%     terminal: an array (F64), optional. Whether an event ends the integration: False, True, or the number of its occurrences that does; one for every event or one each. None: none does. Read on the host.
%     direction: an array (F64), optional. The crossings that count: positive from below zero to above, negative the other way, 0 both; one for every event or one each. None: both. Read on the host.
%     fun: The equations: a UserObjective whose program takes t (one value), y (n values), yp (n values) and args' numbers and answers F(t, y, yp), n values that a solution makes 0. With mass its program takes t, y and args' numbers and answers f(t, y), which is mass times dy/dt (estimator|None, default null).
%     method: 'Radau', the implicit Runge-Kutta method Radau IIA of order 5, or 'BDF', the backward differentiation formulas of variable order 1 to 5 (str, default "Radau").
%     dense_output: Also answer ts, the times of the solver's own steps, and interpolants, its interpolant of each, for one initial state: integrate.OdeSolution(ts, interpolants) is then the solution as a function of the time (bool, default false).
%     events: The events: a UserObjective whose program takes t, y and args' numbers and answers one value an event (estimator|None, default null).
%     mass: The mass matrix M of the form M(t, y) dy/dt = f(t, y): an (n, n) array, a row an equation, or a UserObjective whose program takes t, y and args' numbers and answers the n * n values. A row of zeros is an algebraic equation, 0 = f_i(t, y). None: fun is the residual F(t, y, yp) (estimator|array|None, default null).
%     first_step: The first step's size, positive and at most the length of t_span; None lets the solver choose (float|None, default null).
%     max_step: The longest step taken, positive; infinite by default (float, default Inf).
%     rtol: The relative tolerance, one number for every component: a step's error is kept under atol + rtol |y| (float|array|list, default 0.001).
%     atol: The absolute tolerance, one number or one a component, not negative. Where an algebraic equation joins large and small components, a small one is known only to float32's rounding of the large ones, about 1e-7 of them: an atol below that asks for more than the equations hold (float|array|list, default 1e-06).
%     reset: The state after an event, as integrate.solve_ivp's: a UserObjective whose program takes t, y and args' numbers at the event and answers n values for each event, in the events' order, then n for event_times (or n for each of them). Its algebraic components may be guesses (estimator|None, default null).
%     numeric_mode: Numeric mode of this call: None or this library's own (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: t, y, t_events, y_events, nfev, njev, nlu, status, message, success, ts, interpolants, y_resets
%     t: The times, (m,): t_eval's up to where the integration ended, or t0 and the end of every step. A batch without t_eval: a list with each state's times.
%     y: The states at t, (n, m), or (B, n, m) for a batch. A batch without t_eval: a list with each state's (n, m) array.
%     t_events: With events: a list with the times of each event, (k,), or (B, k) for a batch, NaN past a state's own.
%     y_events: With events: a list with the states at the times of t_events, (k, n) or (B, k, n).
%     nfev: Evaluations of the equations during the integration, a number or (B,); those of the consistent start are not counted.
%     njev: Evaluations of their two Jacobians.
%     nlu: LU factorizations ('Radau' two each time).
%     status: 0: the end of t_span was reached; 1: a terminal event ended the integration; -1: a step failed.
%     message: What status means, in words: one text, or a list of B.
%     success: True when status is not -1.
%     ts: With dense_output: t0 and the end of every step of the solver, (s + 1,).
%     interpolants: With dense_output: the interpolant of every step, a row each, for integrate.OdeSolution.
%     y_resets: With reset or event_times: a list with the consistent states after the events, as y_events holds the states before them.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('dae.solve_dae'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('dae.solve_dae', entry.spec, varargin{:});
end
