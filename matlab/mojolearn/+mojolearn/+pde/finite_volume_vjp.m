function varargout = finite_volume_vjp(varargin)
%FINITE_VOLUME_VJP  The gradient of a number in the state at the start, the bathymetry, the forcing, gamma, gravity and coriolis, given its gradient in finite_volume's answer: the vector-Jacobian product of the steps, float32 or with dtype='float64' float64, exact for the scheme. The arguments are finite_volume's with grad_state, of its answer's shape. Returns (grad_state0, grad_bathymetry, grad_forcing, grad_gamma, grad_gravity, grad_coriolis), each of its argument's shape, one that a batch shares with the sum over the batch; each but the first is absent where its argument is not given.
%   [grad_state0, grad_bathymetry, grad_forcing, grad_gamma, grad_gravity, grad_coriolis] = mojolearn.pde.finite_volume_vjp(state0, grad_state, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     state0: an array (F32/F64/I32/I64). What every cell holds at the start, (..., fields, grid), four cells an axis or more, x along the last axis: the density, the momentum along x (y and z) and the energy of a gas, or the depth and the momentum of the water. The density, the pressure and the depth are above 0. The axes before the fields' are a batch.
%     grad_state: an array (F32/F64/I32/I64). The gradient in finite_volume's answer, its shape.
%     bathymetry: an array (F32/F64/I32/I64), optional. The height of the water's bed in every cell, of the grid's shape for all members or (..., grid) for each; None is flat. Still water under a level surface stays still over any bed.
%     forcing: an array (F32/F64/I32/I64), optional. finite_volume's forcing, (fields, grid) or of state0's shape.
%     gamma: an array (F32/F64/I32/I64), or one number; default 1.4. The gas' ratio of specific heats, > 1 (system='euler'; given for the shallow water it is refused): one number, or one for each member, of the batch's shape. 1.4 is air's.
%     gravity: an array (F32/F64/I32/I64), or one number; default 9.81. The acceleration of gravity, > 0 (system='shallow_water'; given for a gas it is refused): one number, or one for each member.
%     coriolis: an array (F32/F64/I32/I64), or one number; default 0.0. The Coriolis parameter f of the shallow water on two axes, which alone takes it: the velocity (u, v) changes at the rate (f v, -f u). One number, or one for each member.
%     system: 'euler', a gas: the density, the momentum and the energy, pressure = (gamma - 1) (energy - density |u|^2 / 2); 'shallow_water': the depth and the momentum, pressure = gravity depth^2 / 2 (str, default "euler").
%     dt: The time step, > 0 (float, required).
%     steps: The number of time steps, >= 0 (int, required).
%     flux: The flux between two states: 'hllc', which keeps a contact sharp; 'hll', by the two outer waves; 'rusanov', by the fastest one, the most robust and the most diffusive (str, default "hllc").
%     reconstruction: The density, velocity and pressure at a cell's faces: 'minmod', 'van_leer' and 'superbee', a limited slope (MUSCL), from the most to the least diffusive; 'weno5', Jiang and Shu's fifth order scheme; 'constant', the cell's own, first order (str, default "van_leer").
%     method: The time scheme: Shu and Osher's strong stability preserving Runge-Kutta schemes of second and of third order, convex sums of forward steps; 'Euler', one forward step (str, default "SSPRK2").
%     grid_axes: How many of state0's last axes are the grid's: 1, 2 or 3 (int, default 1).
%     length: The box's side: one number, or one for each axis of the grid in the array's order (each > 0) (float|tuple|list, default 1.0).
%     boundary: Every side of the box: 'periodic'; 'outflow', the last cell's state goes on outside; 'wall', which turns the velocity across it (str, default "periodic").
%     checkpoint_every: How many steps apart the states are kept; those between are computed again. None is the least whole number whose square reaches steps (under nine steps every state is kept). The gradients are the same for every value (int|None, default null).
%     dtype: The precision the steps and the answers are computed and given in: None is 'float32', whatever the arrays' own; 'float64' gives the same bits on every device. In a recording Session a 'float64' call has its gradient in float64 where an array it is given is a float64 tensor. This library's own keyword (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: grad_state0, grad_bathymetry, grad_forcing, grad_gamma, grad_gravity, grad_coriolis
%     grad_state0: The gradient in state0, its shape.
%     grad_bathymetry: With a bathymetry: the gradient in it, of its shape.
%     grad_forcing: With a forcing: the gradient in it, of its shape.
%     grad_gamma: With gamma given: the gradient in it, of its shape.
%     grad_gravity: With gravity given: the gradient in it, of its shape.
%     grad_coriolis: With coriolis given: the gradient in it, of its shape.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('pde.finite_volume_vjp'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('pde.finite_volume_vjp', entry.spec, varargin{:});
end
