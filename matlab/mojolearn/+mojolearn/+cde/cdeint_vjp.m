function varargout = cdeint_vjp(varargin)
%CDEINT_VJP  The gradient of a number in z0, args and the path X, given its gradient in the states cdeint answers: the vector-Jacobian product of the solve, in float32 or with dtype='float64' in float64, where a program that calls the library is refused. The arguments are cdeint's with grad_z, of the shape of its answer. With adjoint='discrete' the solve is made again with every step kept, a step's state and the slopes of its stages, then the steps are taken backward by their exact derivative, their ends held as they were taken; where the error chooses the steps they are counted by one solve more. With 'continuous' the solve is made again, no step kept, and the adjoint equations are solved from its last state to its first. Returns (grad_z0, grad_args, grad_X), each of its argument's shape: one shared by a batch gets the sum over the batch. grad_args is absent without args, grad_X with with_grad_path=False. A trajectory that failed has NaN. Example: with f(z) = z, the linear path [[0], [0.5]], z0 = [1], t = [0, 1] and grad_z [[0], [1]], grad_z0 is exp(0.5).
%   [grad_z0, grad_args, grad_X] = mojolearn.cde.cdeint_vjp(X, func, z0, t, grad_z, adjoint, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     X: an array (F32/F64). The path, as its coefficients: (..., length - 1, 4 channels) for interpolation='cubic', (..., length, channels) for 'linear'.
%     z0: an array (F32/F64). The state at t[0], (..., hidden): the axes before the last are X's, or none, for one start that every path has.
%     t: an array (F64). cdeint's t: the times of the answer, strictly increasing. They are numbers of the call: a tensor given for them is read on the host, where they decide the solver's steps.
%     grad_z: an array (F32/F64). The gradient in cdeint's answer, (..., times, hidden).
%     grid_points: an array (F64), optional. The path's knots, (length,), strictly increasing: the t its coefficients were made with; None is 0, 1, 2 and so on. They are numbers of the call: a tensor given for them is read on the host, where they decide the piece a time lies in.
%     args: an array (F32/F64), optional. Numbers for func's inputs after t and z, in their order: (count,), shared by the batch, or a row for each path of it, (..., count).
%     func: The vector field: a UserObjective whose program takes t (one value), z (hidden values) and args' numbers, and answers a matrix of hidden rows and channels columns. The program is of one path; a batch runs it for each (estimator|None, default null).
%     adjoint: How the gradient is taken; it changes nothing of the solve. 'discrete', or torchcde's False: the exact derivative of the steps the solve took, with a row kept for each step. 'continuous', or torchcde's True: the adjoint equations, a second solve from the last time to the first by the same method, tolerances and step_size, which begins again at the answered state at each time of t; no step is kept, and the gradient is that of the exact solution, to the tolerances. The default is the exact one, where torchcde's is True (str|bool, default "discrete").
%     interpolation: What the coefficients are of: 'cubic' for natural_cubic_coeffs and hermite_cubic_coefficients_with_backward_differences, 'linear' for linear_interpolation_coeffs and logsig_windows (str, default "cubic").
%     method: The Runge-Kutta method: 'RK45' (torchdiffeq's dopri5), 'RK23' and 'DOP853' choose their steps by the error, as integrate.solve_ivp's do; 'euler', 'midpoint' and 'rk4', the classical one, take steps of step_size (str, default "RK45").
%     rtol: The relative tolerance of the methods that choose their steps: a step's error is kept under atol + rtol |z|. One under 1.2e-5, or 2.2e-14 with dtype='float64', is taken as that, and a warning says so, as SciPy's (float, default 0.0001).
%     atol: The absolute tolerance, not negative (float, default 1e-06).
%     step_size: The longest step of 'euler', 'midpoint' and 'rk4': between two knots, or a knot and a time of the answer, the steps are equal and at most this long. None is the shortest distance between two knots (float|None, default null).
%     first_step: The first step of a method that chooses its steps; None lets the solver choose (float|None, default null).
%     max_step: The longest step of a method that chooses its steps, positive; infinite by default. Every step ends at the next knot at the latest (float, default Inf).
%     with_grad_path: Also answer the gradient in the path's coefficients (bool, default true).
%     dtype: The precision the answer is computed and given in: None is 'float32'; 'float64', torchcde's for float64 tensors, gives the same bits on every device. This library's own keyword (str|None, default null).
%     numeric_mode: Numeric mode of this call: None or this library's own (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: grad_z0, grad_args, grad_X
%     grad_z0: The gradient in z0, of its shape.
%     grad_args: With args: the gradient in them, of their shape.
%     grad_X: With with_grad_path: the gradient in the path's coefficients, of X's shape.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('cde.cdeint_vjp'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('cde.cdeint_vjp', entry.spec, varargin{:});
end
