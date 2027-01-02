function varargout = odeint(varargin)
%ODEINT  Solve an initial value problem dy/dt = func(y, t), y(t[0]) = y0, at the times t (SciPy's older odeint), in float32, or with dtype='float64' in float64. func is a mojolearn.optimize.UserObjective over a saved mojolearn.ops program whose first input is y (n values), whose second is t (one value) and whose others are args' numbers, and which answers dy/dt; with tfirst=True t is the first input. Returns y, a row a time, (len(t), n), the first one y0; with full_output=True also a dict that says, for each time after the first, how the integration came there: hu the last step's size, tcur the time the integrator had reached, tsw the time of the last change of method, nst, nfe and nje the steps and the evaluations of func and of its Jacobian so far, nqu the order and mused the method (1 Adams, 2 BDF) of the last step; and message. The times ascend or descend and may repeat. The integrator is LSODA, as in SciPy (Petzold and Hindmarsh's, of ODEPACK): it begins with the Adams methods of order 1 to 12 and goes over to the backward differentiation formulas of order 1 to 5 where the problem is stiff, and back, by itself (solve_ivp states the test). The Jacobian is the program of func differentiated exactly, or Dfun. Example: dy/dt = -0.5 y from 2 at t = [0, 2] gives y near [[2], [0.7357589]]. Differences from SciPy: rtol None is 1.2e-5, the finest that float32 values can show, and SciPy's 1.49012e-8 with dtype='float64'; where the integration stops before a time, that row and its infodict hold the state and the counts where it stopped, as SciPy's do. The rows of the times after it are NaN in y and in infodict's hu, tcur and tsw, and 0 in its counts, on every run, where SciPy leaves them unset. mxstep=0 is no limit, where SciPy stops after 500 steps; the last step ends on the last time; the dict has no tolsf, imxer, lenrw and leniw. In a recording mojolearn.ops Session y carries gradients with respect to y0 and args by the continuous adjoint: the adjoint equations integrated backward by LSODA between each two of the times, accurate to rtol and atol and not to rounding. y0 and args given as tensors on a GPU are read there; t and tcrit are read on the host, where the times decide the steps the solver plans.
%   [y, infodict] = mojolearn.integrate.odeint(func, y0, t, args, Dfun, col_deriv, full_output, ml, mu, rtol, atol, tcrit, h0, hmax, hmin, ixpr, mxstep, mxhnil, mxordn, mxords, printmessg, tfirst, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     y0: an array (F32/F64). The state at t[0], (n,).
%     t: an array (F64). The times, ascending or descending, the first one that of y0; a time may repeat. Read on the host.
%     args: an array (F32/F64), optional. Numbers for the inputs of func after y and t, in their order.
%     tcrit: an array (F64), optional. Times that a step ends on, where func or its derivatives jump: no step passes one. Read on the host.
%     func: The right-hand side: a UserObjective whose program takes y, t and args' numbers and answers dy/dt (estimator|None, default null).
%     Dfun: The Jacobian of func in y: a UserObjective whose program takes what func's takes and answers the n * n values, a row a component of func (with ml or mu: the band alone, see ml). None differentiates func (estimator|None, default null).
%     col_deriv: Dfun answers a row a component of y (the derivatives down the columns), not a row a component of func (bool, default 0).
%     full_output: Also return how the integration went (bool, default 0).
%     ml: The Jacobian's lower band: its entry [i, j] is taken as 0 unless j - mu <= i <= j + ml. None for both is a dense Jacobian, None for one is 0. With a band Dfun's program answers SciPy's packed form, (ml + mu + 1) * n values, a row a diagonal: d func_i / d y_j at [i - j + mu, j], or its transpose with col_deriv (int|None, default null).
%     mu: The Jacobian's upper band: see ml (int|None, default null).
%     rtol: The relative tolerance of a step's error, one number for every component; None is 1.2e-5 (float|array|list|None, default null).
%     atol: The absolute tolerance, one number or one a component; None is 1.49012e-8 (float|array|list|None, default null).
%     h0: The first step's size; 0 lets the solver choose (float, default 0.0).
%     hmax: The longest step taken; 0 for no limit (float, default 0.0).
%     hmin: The shortest step taken; 0 for no limit. Where the error asks for a shorter one the integration ends (float, default 0.0).
%     ixpr: Must be 0: nothing is printed; full_output's tsw and mused say when the method changed (int, default 0).
%     mxstep: The most steps between two of the times; 0 for no limit (int, default 0).
%     mxhnil: Must be 0: nothing is printed (int, default 0).
%     mxordn: The highest order of the Adams methods, at most 12 (0, or more, is 12) (int, default 12).
%     mxords: The highest order of the BDF method, at most 5 (0, or more, is 5) (int, default 5).
%     printmessg: Must be 0: full_output gives the message (int, default 0).
%     tfirst: The programs of func and Dfun take t first, then y (bool, default false).
%     dtype: The precision of the integration and of y, as solve_ivp's: None is 'float32'; 'float64', SciPy's, with the same bits on every device and no gradient in a recording Session. This library's own keyword; SciPy has none (str|None, default null).
%     numeric_mode: Numeric mode of this call: None or this library's own (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: y, infodict
%     y: The states at t, (len(t), n), float32, or float64 with dtype='float64'.
%     infodict: With full_output: hu, tcur, tsw, nst, nfe, nje, nqu and mused, each a value a time after the first, (len(t) - 1,), and message.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('integrate.odeint'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('integrate.odeint', entry.spec, varargin{:});
end
