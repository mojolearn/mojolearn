function varargout = sdeint_vjp(varargin)
%SDEINT_VJP  The gradient of a number in y0 and args, given its gradient in the answer of sdeint: the vector-Jacobian product of the solve, in float32 or with dtype='float64' in float64, on sdeint's float64 path, where a program that calls the library is refused. The arguments are sdeint's, with grad_ys, of the shape of its answer. The solve is made again with its states kept, then every step is taken backward by the exact derivative of the scheme (the discrete adjoint), 'milstein''s second derivatives of g included; the Brownian path is asked again, never stored, so the backward pass meets the noise of the forward one. Adaptive steps are differentiated as they were taken, their lengths held. Returns (grad_y0, grad_args): grad_y0 has y0's shape; grad_args holds a row a path, whose sum is the gradient of the args all paths share, and is absent without args. The memory is every state of the solve, 4 d bytes a step and path, 8 d in float64 (two states a step with adaptive=True), and nothing of the noise: a long solve is made lighter by a longer dt, or by taking its paths in several calls. Example: for dy = a y dt + b y dW by 'euler' with two steps, ys[-1] = y0 A B with A = 1 + a h + b W1 and B = 1 + a h + b W2, and grad_ys = [[0], [1]] gives grad_y0 = A B and grad_args = [y0 h (A + B), y0 (W1 B + W2 A)]. The times ts have no gradient: the path is a function of their ends.
%   [grad_y0, grad_args] = mojolearn.sde.sdeint_vjp(f, g, y0, ts, grad_ys, args, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     y0: an array (F32/F64). The state at ts[0]: (d,), or (paths, d) for many paths at once, each with a Brownian motion of its own.
%     ts: an array (F64). The times to answer at, two or more, strictly increasing; the first is that of y0. They are numbers of the call: a tensor given for them is read on the host, where they decide the steps that every path takes.
%     grad_ys: an array (F32/F64). The gradient in sdeint's answer, of its shape.
%     args: an array (F32/F64), optional. Numbers for the inputs of f and g after t and y, in their order: every path has the same.
%     f: The drift: a UserObjective whose program takes t (one value), y (d values) and args' numbers and answers d values (estimator|None, default null).
%     g: The diffusion: a UserObjective whose program takes what f's takes and answers d values for diagonal or scalar noise, else d * m, a row a component of the state and a column a channel of the noise (estimator|None, default null).
%     noise_type: What g is. 'diagonal': component i has a Brownian motion of its own, and g_i reads y_i alone of the state. 'scalar': one Brownian motion for all. 'additive': m of them, and g does not read y. 'commutative': m of them, and the derivative of each column of g along another is that of the other along it, which makes 'milstein' exact without the areas between channels. 'general': m of them, nothing assumed (str, default "diagonal").
%     sde_type: The integral the equation is written in: 'ito' or 'stratonovich'. The two are different equations unless g does not read y: an equation in Stratonovich's sense is Ito's with g dg/dy / 2 added to its drift (str, default "ito").
%     method: The scheme. For 'ito': 'euler' (Euler and Maruyama), 'milstein', 'srk' (Roessler's stochastic Runge-Kutta methods SRI1W1 and SRA1). For 'stratonovich': 'midpoint', 'heun', 'euler_heun', 'milstein'. For additive noise any of them. None: 'srk' for 'ito' ('milstein' for commutative and 'euler' for general noise), 'midpoint' for 'stratonovich' (str|None, default null).
%     dt: The step: each interval between two times of ts is cut into equal steps no longer than it. With adaptive=True the first step tried (float, default 0.001).
%     adaptive: Let the error of each step, one step beside two of its halves on the same path, choose the next one's length. For a method of strong order 1 or more (bool, default false).
%     rtol: With adaptive=True: a step's error is kept under atol + rtol |y| (float, default 1e-05).
%     atol: With adaptive=True: the absolute tolerance (float, default 0.0001).
%     dt_min: With adaptive=True: the shortest step, which is taken whatever its error; a warning counts them (float, default 1e-05).
%     levy_steps: For 'milstein' with general noise: the pieces a step is cut into to form the integrals of one channel against another from the path itself. Their error falls with its square root. None is 16. This library's own argument (int|None, default null).
%     checkpoint_every: For the gradient: how many steps apart the states of a path are kept; those between are made again from the kept ones by the solver's own step, on the same Brownian path. None keeps every state. With k, a path of R states holds about R / k + k of them, fewest near the square root of R, for fewer than R more steps. The gradients are the same for every value. The solve itself keeps no state and does not read it (int|None, default null).
%     random_state: The seed of the Brownian paths (torchsde's entropy). None is the fixed seed 0: the same call gives the same answer on every run and every device. Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ in a reproducible sequence (int|None|estimator, default null).
%     dtype: The precision the paths are computed and answered in: None is 'float32'; 'float64', torchsde's for float64 tensors, draws float64 normals, so a seed's paths are other ones than in float32, and resolves the interval to 2**-48 of it; the same bits on every device. This library's own keyword (str|None, default null).
%     numeric_mode: Numeric mode of this call: None or this library's own (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: grad_y0, grad_args
%     grad_y0: The gradient in y0, of its shape.
%     grad_args: With args: each path's gradient in them, (count,) or (paths, count).
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('sde.sdeint_vjp'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('sde.sdeint_vjp', entry.spec, varargin{:});
end
