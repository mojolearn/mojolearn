function varargout = solve_coupled_vjp(varargin)
%SOLVE_COUPLED_VJP  The gradient of a number in what a coupled integration starts from, given its gradient in solve_coupled's y, in its interface, or in both: what a recording Session's backward calls for a recorded solve_coupled. The other arguments are those of the solve, which is run again; its windows are then taken backward. In an implicit scheme the reads r of a window solve r = H(r), and the gradient m in them solves m = (dH/dr)^T m + what reached r, the transposed exchange, by the same iteration and to the same rtol, each pass one transposed step of each participant; no pass of the solve is unrolled. Returns grad_y0; grad_args where args are given; grad_read0 where read0 is; with transfer_gradients=True grad_to_first and grad_to_second, one number a stored entry of a transfer given as a csr matrix; with matrix_gradients=True grad_first_linear, grad_first_mass, grad_second_linear and grad_second_mass, one number a stored entry of each matrix given. An argument that one batch shares gets the sum over its members. Example: for first = r, second = -r, scheme='parallel-explicit', waveform='constant', method='euler' and one window of length h, y = [y1 + h y2, y2 - h y1], so grad_y = [[0, 1], [0, 0]] gives grad_y0 = [1, h].
%   [grad_y0, grad_args, grad_read0, grad_to_first, grad_to_second, grad_first_linear, grad_first_mass, grad_second_linear, grad_second_mass] = mojolearn.coupling.solve_coupled_vjp(first, second, y0, t, args, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     y0: an array (F32). The state at the first time, (n,): the first participant's numbers, then the second's; with scheme 'lie' or 'strang' the one state of both. (B, n) for B starts integrated at once.
%     t: an array (F64). The times at which the participants exchange, (W + 1,), increasing strictly, the first that of y0: the ends of W windows, which are also the times of the answer. Read on the host.
%     args: an array (F32), optional. The numbers of both programs' last inputs, (k,), or (B, k), a row a member of the batch. A program takes all of them or none.
%     grad_y: an array (F32), optional. The gradient in solve_coupled's y, of its shape.
%     grad_interface: an array (F32), optional. The gradient in its interface, of its shape.
%     to_first: an array (F32), optional. The transfer to the first participant: what it reads is this matrix times what the second writes, a row a number read. A sparse matrix, as transfer_matrix answers it, or a dense array. None: it reads what the second writes as it is. Read on the host once.
%     to_second: an array (F32), optional. The transfer to the second participant, likewise of what the first writes.
%     read0: an array (F32), optional. What the participants read at the first time, the first's numbers and then the second's, (m,) or (B, m). None: of a participant that writes its state, what it writes at y0; of another, 0.
%     first_linear: an array (F32), optional. L of the first participant of kind 'linearly-implicit', M du/dt = L u + what its program answers: a row and a column for each number of its state. A sparse matrix, as fem.assemble_matrix answers one, which is factored sparse, or a dense array. None: no linear part. Read on the host once.
%     first_mass: an array (F32), optional. M of the same, likewise. An empty row is an equation without a time, 0 = L u + what the program answers, and a matrix without an entry makes every row one. None: the identity.
%     second_linear: an array (F32), optional. L of the second participant.
%     second_mass: an array (F32), optional. M of the second participant.
%     first: The first participant, a UserObjective over a saved program. Of kind 'rate' it takes the time, its state, what it reads and args, and answers the state's rate of change; of kind 'step' the time, the length of the step, its state, what it reads at the step's end and args, and answers the state after the step. What it answers behind its state's numbers is what it writes for the other; without any it writes its state. A program that reads nothing has no input for it (estimator|None, default null).
%     second: The second participant, likewise. In a serial scheme it reads what the first has just written (estimator|None, default null).
%     n_first: How many of the state's numbers are the first participant's. None with scheme 'lie' and 'strang', where both programs advance the whole state; needed otherwise (int|None, default null).
%     first_kind: 'rate', a right-hand side that method steps; 'step', a step of its own: an implicit one, or the answer of an equation without a time, as a quasi-static elasticity, whose state after the step follows from what it reads alone; or 'linearly-implicit', the f(t, u, r, args) of M du/dt = L u + f with first_linear or first_mass or both, whose step of length h solves (M - h L) u1 = M u0 + h f(t + h, u0, r at the step's end, args): the linearly implicit Euler step, of first order, as backward Euler in everything but what f makes of u (str, default "rate").
%     second_kind: The same of second (str, default "rate").
%     first_substeps: The steps the first participant takes in a window (in each of its two halves with 'strang') (int, default 1).
%     second_substeps: The steps the second takes in a window (int, default 1).
%     method: The step of a participant of kind 'rate': 'euler', 'midpoint' or 'rk4', the classical Runge-Kutta step of order 4 (str, default "rk4").
%     scheme: How a window is solved. 'serial-explicit': the first participant advances on what it read at the window's start, then the second on what the first wrote; 'parallel-explicit': both on the window's start. 'serial-implicit' and 'parallel-implicit': the same passes, repeated until what goes in comes out, which is the solution with both conditions met at the window's end. 'lie': one state, advanced by first over the window and then by second, an error of first order in the window; 'strang': by first over half the window, second over all of it and first over the other half, second order (str, default "serial-implicit").
%     waveform: What a participant reads inside a window: the line between what was read at the window's two ends ('linear'), or the end's all along ('constant') (str, default "linear").
%     acceleration: The next pass of an implicit scheme, from the residual r, what came out less what went in: 'constant' moves by relaxation r; 'aitken' by a factor made again each pass from the last two residuals; 'IQN-ILS', the interface quasi-Newton method, by the combination of the last passes whose residual is least, which is Anderson's acceleration (str, default "IQN-ILS").
%     relaxation: The share of the residual that is taken, above 0 and at most 1: in every pass with 'constant', in a window's first one with the others (float, default 0.5).
%     history: The differences of passes that 'IQN-ILS' keeps, 1 to 8 (int, default 5).
%     filter_limit: Of 'IQN-ILS': a difference of passes whose part outside the newer ones is at most filter_limit times its own length is left out, as one that float32's rounding has made; at least 0 and under 1. What preCICE calls the limit of the QR2 filter (float, default 0.001).
%     rtol: A window of an implicit scheme has converged where the residual's norm is at most rtol times the norm of what is read, or at most atol; with 'parallel-implicit' for each participant's reads apart. Under 1e-6, float32's rounding, it is taken as that (float, default 1e-05).
%     atol: The norm of the residual that counts as 0 (float, default 0.0).
%     max_iter: The most passes of a window, at least 1 (int, default 50).
%     transfer_gradients: Answer the gradients in the stored numbers of to_first and to_second too (bool, default false).
%     matrix_gradients: Answer the gradients in the stored numbers of the participants' linear and mass too (bool, default false).
%     device: Where the computation runs: None uses this library's device; another device is refused naming the library that serves it (str|None, default null).
%   Outputs, in this order: grad_y0, grad_args, grad_read0, grad_to_first, grad_to_second, grad_first_linear, grad_first_mass, grad_second_linear, grad_second_mass
%     grad_y0: The gradient in y0, of its shape.
%     grad_args: With args: the gradient in them, of their shape.
%     grad_read0: With read0: the gradient in it, of its shape.
%     grad_to_first: With transfer_gradients and to_first: the gradient in its stored numbers, in their order.
%     grad_to_second: The same of to_second.
%     grad_first_linear: With matrix_gradients and first_linear: the gradient in its stored numbers, in their order (a dense array's row by row).
%     grad_first_mass: The same of first_mass.
%     grad_second_linear: The same of second_linear.
%     grad_second_mass: The same of second_mass.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('coupling.solve_coupled_vjp'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('coupling.solve_coupled_vjp', entry.spec, varargin{:});
end
