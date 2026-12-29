function varargout = solve_ivp(varargin)
%SOLVE_IVP  Solve an initial value problem dy/dt = f(t, y), y(t0) = y0 (SciPy's solve_ivp), float32. fun is a mojolearn.optimize.UserObjective over a saved mojolearn.ops program whose first input is t (one value), whose second is y (n values) and whose others are args' numbers, and which answers dy/dt (n values). method 'RK45' (Dormand and Prince's 5(4) pair, the default), 'RK23' (Bogacki and Shampine's 3(2)), 'DOP853' (Hairer, Norsett and Wanner's order 8) and, for stiff problems, 'Radau' (the implicit Runge-Kutta method Radau IIA of order 5) or 'BDF' (variable order 1 to 5); 'LSODA' (Petzold and Hindmarsh, ODEPACK) begins with the Adams methods of order 1 to 12 and goes over to BDF of order 1 to 5, and back, by itself: once 20 steps have passed since the last change it compares the step that each family could take, Adams's held to its stability limit over the Lipschitz constant that its own iteration (or the Jacobian) shows, and changes to BDF for a step 5 times as long, back to Adams for one at least as long. Each has SciPy's step control and interpolant, and takes the same steps on every device. The Jacobian of 'Radau' and 'BDF' is the program of fun differentiated exactly, or jac. Returns SciPy's result: t, y (one row a component), t_events, y_events, nfev, njev, nlu, status (0 the end of t_span was reached, 1 a terminal event, -1 the step fell below the spacing of numbers), message, success. y0 of shape (B, n) integrates B initial states at once, on the GPU one thread each: with t_eval, y is (B, n, len(t_eval)), NaN where a state did not come; without it every state is answered at its own steps, t and y being lists of B arrays, (m,) and (n, m). The counts, status and success hold one value a state. events is one more program of t, y and args, answering one value an event: each event is found where its value crosses zero, by Brent's method on the step's interpolant. SciPy's attributes of an event function are the arguments terminal and direction, one value for every event or a list with one each; terminal may be a count, as in SciPy. t_events and y_events hold one array an event, in the order of the program's values. Example: y' = -0.5 y from 2 over (0, 10) with t_eval [0, 2] gives y near [[2, 0.7358]]. Differences from SciPy: t and t_events are float64 and y is float32, so rtol is at least 1.2e-5 (a smaller one is raised with SciPy's warning); with 'Radau' and 'BDF', nfev does not count the evaluations SciPy spends on a finite-difference Jacobian, nor with 'LSODA'; 'LSODA' takes the Jacobian from the program of fun where SciPy's differences it, and a banded jac program answers the whole matrix; the continuous solution is given at the times of t_eval, and dense_output=True, an object of functions, is refused. Raises ValueError, in SciPy's words, for a t_eval outside t_span or not sorted, a y0 that is not finite, and steps or tolerances out of range.
%   [t, y, t_events, y_events, nfev, njev, nlu, status, message, success, ts, interpolants] = mojolearn.integrate.solve_ivp(fun, t_span, y0, method, t_eval, dense_output, events, vectorized, args, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     t_span: an array (F64). The interval (t0, tf); tf may be the smaller.
%     y0: an array (F32). The state at t0, (n,), or a batch of them, (B, n).
%     t_eval: an array (F64), optional. The times to answer at, inside t_span and in the order of the integration; None answers at the solver's own steps.
%     args: an array (F32), optional. Numbers for the inputs of fun and of events after t and y, in their order; every state of a batch has the same.
%     terminal: an array (F64), optional. Whether an event ends the integration: False, True, or the number of its occurrences that does; one for every event or one each. None: none does.
%     direction: an array (F64), optional. The crossings that count: positive from below zero to above, negative the other way, 0 both; one for every event or one each. None: both.
%     fun: The right-hand side: a UserObjective whose program takes t, y and args' numbers and answers dy/dt (estimator|None, default null).
%     method: 'RK45', 'RK23', 'DOP853', 'Radau', 'BDF' or 'LSODA' (str, default "RK45").
%     dense_output: Also answer ts, the times of the solver's own steps, and interpolants, its interpolant of each, for one initial state: OdeSolution(ts, interpolants) is then the solution as a function of the time, which Python's result holds as sol (bool, default false).
%     events: The events: a UserObjective whose program takes what fun's takes and answers one value an event (estimator|None, default null).
%     vectorized: In SciPy, that fun may be called with many states at once, which speeds a finite-difference Jacobian: the value does not change the result (the program takes one state, and its Jacobian is exact). For many initial states give y0 of shape (B, n) (bool, default false).
%     first_step: The first step's size, positive and at most the length of t_span; None lets the solver choose (float|None, default null).
%     max_step: The longest step taken, positive; infinite by default (float, default Inf).
%     rtol: The relative tolerance: a step's error is kept under atol + rtol |y|. One number, or one a component ('Radau' and 'BDF' take one number) (float|array|list, default 0.001).
%     atol: The absolute tolerance, one number or one a component, not negative (float|array|list, default 1e-06).
%     jac: The Jacobian of fun in y for 'Radau' and 'BDF', d f_i / d y_j at [i, j]: None for the exact one of fun's own program; a UserObjective whose program takes what fun's takes and answers the n * n values, a row a component of fun; or an (n, n) array where it is constant. The other methods read none, and say so in SciPy's warning (estimator|array|None, default null).
%     jac_sparsity: SciPy's sparsity structure of a finite-difference Jacobian: only None is taken (None, default null).
%     lband: 'LSODA' only: the Jacobian's band. Its entry [i, j] is taken as 0 unless j - uband <= i <= j + lband; None for both is a dense Jacobian, and None for one is 0. With a band jac's program answers SciPy's packed form, (lband + uband + 1) * n values, a row a diagonal: d f_i / d y_j at [i - j + uband, j]; an array jac stays (n, n) (int|None, default null).
%     uband: 'LSODA' only: see lband (int|None, default null).
%     min_step: 'LSODA' only: the shortest step it takes; None is 0, no limit. Where the error asks for a shorter one the integration ends (status -1) (float|None, default null).
%     adjoint: How a recording mojolearn.ops Session differentiates this solve; it changes nothing of the solve's own answer. None: the discrete adjoint, the exact derivative of the steps the solve took, for 'RK45', 'RK23', 'DOP853' and 'Radau' (for 'Radau' each step through its own stage equations, exact to the tolerance of its Newton iteration), and the continuous adjoint for 'BDF' and 'LSODA'. 'continuous': for any method, the adjoint equations integrated backward in time by the same method with the same rtol and atol (numbers), one integration between two answered times; the gradient is then that of the exact solution, accurate to those tolerances and not to rounding, and nothing of the forward's steps is kept, so asking the end alone (t_eval=[tf]) differentiates a long integration in a few words of memory. 'discrete': as None, and refused for 'BDF' and 'LSODA'. The discrete adjoint keeps every step and serves a solve of at most 8192 steps; a longer one is refused in backward, which then names 'continuous'. With events every method has the continuous adjoint: y at t_eval, and t_events and y_events by the implicit function theorem on the event's value. This library's own keyword; SciPy has none (str|None, default null).
%     numeric_mode: Numeric mode of this call: None or this library's own (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: t, y, t_events, y_events, nfev, njev, nlu, status, message, success, ts, interpolants
%     t: The times, (m,): t_eval's up to where the integration ended, or t0 and the end of every step. A batch without t_eval: a list with each state's times.
%     y: The states at t, (n, m), or (B, n, m) for a batch. A batch without t_eval: a list with each state's (n, m) array.
%     t_events: With events: a list with the times of each event, (k,), or (B, k) for a batch, NaN past a state's own.
%     y_events: With events: a list with the states at the times of t_events, (k, n) or (B, k, n).
%     nfev: Evaluations of fun, a number or (B,).
%     njev: Evaluations of its Jacobian ('Radau' and 'BDF'; else 0, as for a constant jac).
%     nlu: LU factorizations ('Radau', two each time, and 'BDF'; else 0).
%     status: 0: the end of t_span was reached; 1: a terminal event ended the integration; -1: a step failed.
%     message: What status means, in words: one text, or a list of B.
%     success: True when status is not -1.
%     ts: With dense_output: t0 and the end of every step of the solver, (s + 1,).
%     interpolants: With dense_output: the interpolant of every step, a row each, for OdeSolution and ode_solution_evaluate.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent spec;
if isempty(spec)
    entry = mojolearn.internal.ml_function_spec('integrate.solve_ivp');
    spec = entry.spec;
end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('integrate.solve_ivp', spec, varargin{:});
end
