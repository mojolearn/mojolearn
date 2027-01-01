function varargout = cdeint(varargin)
%CDEINT  Solve a controlled differential equation dz(s) = f(s, z(s)) dX(s), that is z'(s) = f(s, z(s)) X'(s), from z(t[0]) = z0, torchcde's cdeint(X, func, z0, t), float32. X is a path: a CubicSpline or a LinearInterpolation, which brings its grid_points and interpolation with it, or its coefficients (natural_cubic_coeffs and its companions; the X of a path object) with grid_points and interpolation. func is a mojolearn.optimize.UserObjective over a saved mojolearn.ops program of t (one value), z (hidden values) and args' numbers that answers the matrix f, hidden rows of channels numbers; layers and other functions of the library may stand in it. The steps are explicit Runge-Kutta steps: chosen by the error, as integrate.solve_ivp's ('RK45', the default, 'RK23', 'DOP853'), or of a fixed size ('euler', 'midpoint', 'rk4'). Every step ends at the path's next knot at the latest, so the jumps in a path's derivative cost no accuracy and no jump_t is asked for, and every time of t is the end of a step. X, z0 and args with the same axes before their last ones are a batch, on the GPU a thread each, each with its own steps; one without them is shared. Differentiable in z0, args and X in a recording Session, by adjoint. A trajectory whose state is no longer finite, or for which no step is short enough, has NaN at the times it did not reach, and a warning says how many did. Example: with f(z) = z as a (1, 1) matrix, the linear path [[0], [0.5]] and z0 = [1], z(1) = exp(0.5) = 1.648721. torchdiffeq's further options (options, adjoint_method and the like) are not taken.
%   [z] = mojolearn.cde.cdeint(X, func, z0, t, adjoint, backend, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     X: an array (F32). The path, as its coefficients: (..., length - 1, 4 channels) for interpolation='cubic', (..., length, channels) for 'linear'.
%     z0: an array (F32). The state at t[0], (..., hidden): the axes before the last are X's, or none, for one start that every path has.
%     t: an array (F64). The times to answer at, (times,), strictly increasing; the first is z0's. They are numbers of the call: a tensor given for them is read on the host, where they decide the solver's steps.
%     grid_points: an array (F64), optional. The path's knots, (length,), strictly increasing: the t its coefficients were made with; None is 0, 1, 2 and so on. They are numbers of the call: a tensor given for them is read on the host, where they decide the piece a time lies in.
%     args: an array (F32), optional. Numbers for func's inputs after t and z, in their order: (count,), shared by the batch, or a row for each path of it, (..., count).
%     func: The vector field: a UserObjective whose program takes t (one value), z (hidden values) and args' numbers, and answers a matrix of hidden rows and channels columns. The program is of one path; a batch runs it for each (estimator|None, default null).
%     adjoint: How the gradient is taken; it changes nothing of the solve. 'discrete', or torchcde's False: the exact derivative of the steps the solve took, with a row kept for each step. 'continuous', or torchcde's True: the adjoint equations, a second solve from the last time to the first by the same method, tolerances and step_size, which begins again at the answered state at each time of t; no step is kept, and the gradient is that of the exact solution, to the tolerances. The default is the exact one, where torchcde's is True (str|bool, default "discrete").
%     backend: 'torchdiffeq' only, torchcde's default: the names of the methods and tolerances are torchdiffeq's and integrate.solve_ivp's; the equation is solved by this library's own steps, and no other package is called (str, default "torchdiffeq").
%     interpolation: What the coefficients are of: 'cubic' for natural_cubic_coeffs and hermite_cubic_coefficients_with_backward_differences, 'linear' for linear_interpolation_coeffs and logsig_windows (str, default "cubic").
%     method: The Runge-Kutta method: 'RK45' (torchdiffeq's dopri5), 'RK23' and 'DOP853' choose their steps by the error, as integrate.solve_ivp's do; 'euler', 'midpoint' and 'rk4', the classical one, take steps of step_size (str, default "RK45").
%     rtol: The relative tolerance of the methods that choose their steps: a step's error is kept under atol + rtol |z|. One under 1.2e-5, float32's own, is taken as that (float, default 0.0001).
%     atol: The absolute tolerance, not negative (float, default 1e-06).
%     step_size: The longest step of 'euler', 'midpoint' and 'rk4': between two knots, or a knot and a time of the answer, the steps are equal and at most this long. None is the shortest distance between two knots (float|None, default null).
%     first_step: The first step of a method that chooses its steps; None lets the solver choose (float|None, default null).
%     max_step: The longest step of a method that chooses its steps, positive; infinite by default. Every step ends at the next knot at the latest (float, default Inf).
%     numeric_mode: Numeric mode of this call: None or this library's own (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: z
%     z: The states at the times of t, (..., times, hidden).
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('cde.cdeint'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('cde.cdeint', entry.spec, varargin{:});
end
