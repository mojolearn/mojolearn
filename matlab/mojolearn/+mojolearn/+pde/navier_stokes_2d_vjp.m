function varargout = navier_stokes_2d_vjp(varargin)
%NAVIER_STOKES_2D_VJP  The gradient of a number in the vorticity at the start, the viscosity, the forcing and args, given its gradients in navier_stokes_2d's answers: the vector-Jacobian product of the steps, float32 or with dtype='float64' float64, exact for the scheme. The arguments are navier_stokes_2d's with one or more of grad_vorticity, grad_velocity, grad_energy and grad_enstrophy, each of its answer's shape. Returns (grad_vorticity0, grad_viscosity, grad_forcing, grad_args), each of its argument's shape, one that a batch shares with the sum over the batch; grad_viscosity is absent with with_grad_viscosity=False, grad_forcing without forcing, grad_args without args. It takes each step again and its transpose: about three times navier_stokes_2d's work, and the states that checkpoint_every says.
%   [grad_vorticity0, grad_viscosity, grad_forcing, grad_args] = mojolearn.pde.navier_stokes_2d_vjp(vorticity0, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     vorticity0: an array (F32/F64/I32/I64). The vorticity dv/dx - du/dy at the start, (..., ny, nx), four points an axis or more: x along the last axis. The axes before the grid's are a batch. Its mean, which no periodic flow has, and its modes above the two-thirds rule's bound are left out.
%     viscosity: an array (F32/F64/I32/I64). The kinematic viscosity, >= 0: one number, or one for each member, of the batch's shape.
%     grad_vorticity: an array (F32/F64/I32/I64), optional. The gradient in the vorticity answered, its shape; None is 0.
%     grad_velocity: an array (F32/F64/I32/I64), optional. The gradient in the velocity answered, its shape; None is 0.
%     grad_energy: an array (F32/F64/I32/I64), optional. The gradient in the energy answered, a number a member; None is 0.
%     grad_enstrophy: an array (F32/F64/I32/I64), optional. The gradient in the enstrophy answered, a number a member; None is 0.
%     forcing: an array (F32/F64/I32/I64), optional. What is added to the rate of the vorticity at every time, (ny, nx) for all members or of vorticity0's shape for each.
%     args: an array (F32/F64/I32/I64), optional. The numbers that forcing_program takes after the time and the place, and closure after the time and the gradient, each of them all, (count,), or a row for each member of the batch, (..., count).
%     dt: The time step, > 0. Diffusion sets no bound on it; what is advected does: dt times the greatest speed times the greatest wavenumber kept, pi times two thirds over a grid spacing, under about 2 (float, required).
%     steps: The number of time steps, >= 0 (int, required).
%     forcing_program: In the place of forcing, a forcing that moves with the time: a UserObjective whose saved program takes the time (one number), a point's place (x and y, with z on three axes, from 0 at the array's first point) and args' numbers, and answers the forcing there. It is run at every point of the grid (estimator|None, default null).
%     closure: What the scales that the grid leaves out do to the flow, a formula or a neural network to be learned: a UserObjective whose saved program takes the time (one number), the velocity's gradient at a point (du/dx, du/dy, dv/dx, dv/dy, or the nine of three axes row by row) and args' numbers, and answers as many numbers, a stress whose symmetric part's divergence is added to the velocity's rate. A network made by integrate.universal_equation with n_states of 4 (or 9) and no physics, written by universal_program, is one, its numbers the equation's args (estimator|None, default null).
%     length: The box's side: one number, or one for each axis of the grid in the array's order (each > 0) (float|tuple|list, default 6.283185307179586).
%     method: The time scheme, integrate.solve_ivp's words, with steps of one length: 'ETDRK4', Cox and Matthews' of fourth order, which takes the diffusion exactly; 'ARK324L2SA', Kennedy and Carpenter's implicit-explicit pair of third order, which takes it implicitly. Each makes four evaluations of the rest of the equation a step (str, default "ETDRK4").
%     checkpoint_every: How many steps apart the states are kept; those between are computed again. None is the least whole number whose square reaches steps (under nine steps every state is kept). The gradients are the same for every value (int|None, default null).
%     with_grad_viscosity: Also answer the gradient in the viscosity (bool, default true).
%     dtype: The precision the steps and the answers are computed and given in: None is 'float32', whatever the arrays' own; 'float64' gives the same bits on every device. In a recording Session a 'float64' call has its gradient in float64 where an array it is given is a float64 tensor. This library's own keyword (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: grad_vorticity0, grad_viscosity, grad_forcing, grad_args
%     grad_vorticity0: The gradient in vorticity0, its shape.
%     grad_viscosity: With with_grad_viscosity: the gradient in the viscosity, of its shape.
%     grad_forcing: With forcing: the gradient in it, of its shape.
%     grad_args: With args: the gradient in them, of their shape.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('pde.navier_stokes_2d_vjp'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('pde.navier_stokes_2d_vjp', entry.spec, varargin{:});
end
