function varargout = ilqr(varargin)
%ILQR  Trajectory optimization: the controls u[0], .., u[T-1] that make the sum of cost(x[t], u[t]) and final_cost(x[T]) least, for x[t+1] = dynamics(x[t], u[t]) from x[0] = x0, with bounds on the controls. dynamics and cost are mojolearn.optimize.UserObjective objects over saved mojolearn.ops programs of x, u and args' numbers; their derivatives are exact. The method is the iterative linear quadratic regulator, or with method='ddp' differential dynamic programming: about the plan at hand the plant is taken as linear and the cost as quadratic, the best correction is found backward through the stages, with a small bounded program at each, and applied with feedback; the longest of max_linesearch_iter step lengths that lowers the cost enough is taken. A linear plant with a quadratic cost takes one iteration, and the stages are swept in time that grows with the horizon and not with its cube. x0 of shape (batch, n) solves many problems at once, in parallel. The work is in float64 on the device it runs on, the same bits on every one. Returns x, (T + 1, n) with x0 first, u, (T, m), and cost, one number a problem, behind the batch where there is one. The stages of a plan follow one another; the problems of a batch, the step lengths and the stages' derivatives are taken at once. In a recording mojolearn.ops Session x, u and cost carry gradients in x0, args and the bounds, the derivative of the solution (ilqr_vjp), so a planner can sit inside a training step; u_init, where the search starts, has none. Example: for the plant x + u, the cost x^2 + u^2, no final cost, x0 = [1] and a horizon of 2, u is [-0.5, 0] and the cost 1.5. A plan that did not converge is answered with a warning. Raises ValueError where u_init leads to a cost that is not finite.
%   [x, u, cost, iterations, status] = mojolearn.control.ilqr(dynamics, cost, x0, u_init, args, final_cost, u_lower, u_upper, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     x0: an array (F32). The state at the start, (n,), or (batch, n) for that many problems at once.
%     u_init: an array (F32). The controls the search starts from, (horizon, m), or (batch, horizon, m): its shape is the horizon's. It must lead to a finite cost, with 'multiple_shooting' stage by stage.
%     args: an array (F32), optional. Numbers for the programs' inputs after x and u, in their order: (k,) for every stage, or (times, k), a row a time, the last row held after its end: a reference to follow, or a plant that changes. Every problem of a batch has the same.
%     u_lower: an array (F32), optional. The controls' lower bounds: one number, (m,), or (horizon, m), a row a stage. None: none.
%     u_upper: an array (F32), optional. Their upper bounds, in the same forms.
%     x_init: an array (F32), optional. With method 'multiple_shooting': the states the search starts from, (horizon + 1, n), or (batch, horizon + 1, n); the first one is x0 whatever its row holds. None: x0 at every stage.
%     dynamics: The plant: a UserObjective whose program takes x (n values), u (m values) and args' numbers and answers the next state, n values. It may call functions of the library (estimator|None, default null).
%     cost: The cost of a stage: a UserObjective whose program takes what the plant's takes and answers one value (estimator|None, default null).
%     final_cost: The cost of the last state: a program of x and args' numbers that answers one value. None: the last state costs nothing (estimator|None, default null).
%     method: 'ilqr' takes the plant as linear about the plan; 'ddp' its second derivatives too, which costs more an iteration and takes fewer near the solution. 'multiple_shooting' takes the plant as 'ilqr' does and the states as unknowns beside the controls: it starts from states that need not follow from one another (x_init, or x0 at every stage), closes the gaps between the stages as it goes, and so serves a plant that runs away under the controls it starts from, where the others refuse u_init. All end at the same plan (str, default "ilqr").
%     lqr_iter: The most iterations of a plan. mpc.pytorch's default is 10, which few nonlinear plants converge in (int, default 100).
%     max_linesearch_iter: The step lengths tried an iteration, 64 at most. They are tried at once (int, default 20).
%     eps: A plan has converged when a step changes no control by more than this part of the plan's size. For programs that call functions of the library, whose values are float32, not below 3e-5 (float, default 1e-07).
%     linesearch_decay: What a step length is multiplied by for the next one tried, between 0 and 1 (float, default 0.5).
%     full_output: Also answer the iterations made and how the search ended (bool, default false).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: x, u, cost, iterations, status
%     x: The states, (horizon + 1, n), or (batch, horizon + 1, n).
%     u: The controls, (horizon, m), or (batch, horizon, m).
%     cost: The plan's cost, a number or one a problem.
%     iterations: With full_output: the iterations made, a number or one a problem.
%     status: With full_output: 0 converged, 1 lqr_iter was reached, 2 no step lowers the cost.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('control.ilqr'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('control.ilqr', entry.spec, varargin{:});
end
