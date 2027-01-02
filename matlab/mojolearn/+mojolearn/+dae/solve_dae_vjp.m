function varargout = solve_dae_vjp(varargin)
%SOLVE_DAE_VJP  The gradient of a number in y0, yp0 and args, given its gradient in the y of solve_dae: the vector-Jacobian product of the solve, in float32 or with dtype='float64' in float64. The arguments are solve_dae's without its events and dense output, and grad_y, of the shape of its y: (n, len(t_eval)), or (B, n, len(t_eval)) for a batch; without t_eval a column for the start and one for each of the solver's steps. The solve is made again with its steps kept, then every step is taken backward by the exact derivative of its formula (the discrete adjoint), its length and order held: one linear solve a step with the transposed matrix of the step's own equations, 'BDF' through its table of backward differences, 'Radau' through its three stages at once. The consistent start is differentiated by the implicit function theorem: a component of y0 that the equations determine has the gradient 0, and what it does to the others is in theirs. Returns (grad_y0, grad_yp0, grad_args): the first two have y0's shape, and grad_args, absent without args, is (len(args),) or a row a state, whose sum is the gradient of the args all states share. Accurate to the tolerance the steps' equations were solved to. The memory is 4 (n + 5) + 4 n bytes a step and state for 'BDF' and 4 (5 n + 5) for 'Radau', twice that in float64, in blocks of at most 512 steps. Where the mass matrix depends on y, or fun on yp nonlinearly, the change of the algebraic directions with the start is in the gradient. Example: for y1' = k y1, 0 = y1 - y2 the solution is y2(1) = y1(0) exp(k), and grad_y = [[0], [1]] at t_eval = [1] gives grad_y0 near (exp(k), 0) and grad_args near y1(0) exp(k), each the derivative of the number the solve answered. A state whose integration stopped early has NaN, with a warning. The times have no gradient here.
%   [grad_y0, grad_yp0, grad_args] = mojolearn.dae.solve_dae_vjp(fun, t_span, y0, grad_y, yp0, method, t_eval, args, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     t_span: an array (F64). The interval (t0, tf); tf may be the smaller. Two numbers of the call: a tensor given for them, as for t_eval, is read on the host, where the times decide the solver's steps.
%     y0: an array (F32/F64). The state at t0, (n,), or a batch of them, (B, n). Its algebraic components may be guesses.
%     grad_y: an array (F32/F64). The gradient in y, of its shape.
%     yp0: an array (F32/F64), optional. A guess of dy/dt at t0, of y0's shape; None is 0.
%     t_eval: an array (F64), optional. The times to answer at, inside t_span and in the order of the integration; None answers at the solver's own steps. Read on the host.
%     args: an array (F32/F64), optional. Numbers for the last inputs of fun, mass and events, in their order; every state of a batch has the same.
%     fun: The equations: a UserObjective whose program takes t (one value), y (n values), yp (n values) and args' numbers and answers F(t, y, yp), n values that a solution makes 0. With mass its program takes t, y and args' numbers and answers f(t, y), which is mass times dy/dt (estimator|None, default null).
%     method: 'Radau', the implicit Runge-Kutta method Radau IIA of order 5, or 'BDF', the backward differentiation formulas of variable order 1 to 5 (str, default "Radau").
%     mass: The mass matrix M of the form M(t, y) dy/dt = f(t, y): an (n, n) array, a row an equation, or a UserObjective whose program takes t, y and args' numbers and answers the n * n values. A row of zeros is an algebraic equation, 0 = f_i(t, y). None: fun is the residual F(t, y, yp) (estimator|array|None, default null).
%     first_step: The first step's size, positive and at most the length of t_span; None lets the solver choose (float|None, default null).
%     max_step: The longest step taken, positive; infinite by default (float, default Inf).
%     rtol: The relative tolerance, one number for every component: a step's error is kept under atol + rtol |y| (float|array|list, default 0.001).
%     atol: The absolute tolerance, one number or one a component, not negative. Where an algebraic equation joins large and small components, a small one is known only to float32's rounding of the large ones, about 1e-7 of them: an atol below that asks for more than the equations hold (float|array|list, default 1e-06).
%     dtype: The precision of the solve, of its steps backward and of the gradients: the dtype given to solve_dae, whose steps are then the ones differentiated. None is 'float32'; 'float64' takes y0, yp0, args, grad_y, mass and the numbers of the programs in float64. A program that calls functions of the library is run in float32 only (str|None, default null).
%     numeric_mode: Numeric mode of this call: None or this library's own (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: grad_y0, grad_yp0, grad_args
%     grad_y0: The gradient in y0, of its shape, float32, or float64 with dtype='float64'.
%     grad_yp0: The gradient in the guess yp0, of y0's shape and grad_y0's dtype: 0 for a slope that the equations determine.
%     grad_args: With args: each state's gradient in them, (count,) or (B, count), of grad_y0's dtype.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('dae.solve_dae_vjp'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('dae.solve_dae_vjp', entry.spec, varargin{:});
end
