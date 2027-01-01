function varargout = minimize_robust(varargin)
%MINIMIZE_ROBUST  Minimize a function of x that also depends on numbers u that are not known, given as scenarios. fun is a mojolearn.optimize.UserObjective over a saved mojolearn.ops program f(x, u, args) of one value: x has x0's n values, u the p numbers of a row of scenarios. measure says what of the scenarios' values is minimized: 'worst' the largest (robust optimization, a min-max problem), 'expectation' the mean (the sample average of a stochastic problem), 'cvar' the mean of the worst 1 - level of them (the conditional value at risk, between the two: level 0 is the mean). constraint is a program g(x, u, args) of one value that must not be negative, as SciPy's 'ineq': in every scenario with chance=0, and otherwise in all but at most the share chance of them, held through the conditional value at risk of its shortfall, which is a little stricter than the count. For a set of u that is a polytope or a box and an f convex in u the worst case lies at a corner, so give the corners. The maximum and the tail are written with variables of their own, so the problem given to the solver (minimize's SLSQP, with exact gradients) is smooth where f and g are. One solve has rows for 256 scenarios of f and 256 of g. Of more the rows are written for the ones that matter: after each solve every scenario is evaluated at the solution, the ones it breaks the most join, and it is solved again from there, until the solution breaks none; nit and nfev are then those of all the solves. A mean, and a tail ('cvar', or chance) of more scenarios than that, are sums over every scenario, formed side by side at each point the solver asks; such a tail is solved again with the scenarios nearest to its end as rows, until the solution leaves every scenario on its side. A call takes at most 16777215 scenarios, the largest whole number float32 counts to. Returns x, fun (the measure's value), status, success, message, nit and nfev, as minimize. x0 given as a tensor on a GPU is read there and x stays there; scenarios, args and the bounds are read on the host, where they become constants of the program. In a recording Session fun and x have gradients in the scenarios, in args and in the bounds, where x0, the scenarios, args and the bounds are tensors. That of fun is made of the scenarios' own gradients at x, weighed as the measure weighs them ('expectation' evenly; 'worst' the scenario that is the largest, or several that tie with the weights that balance their slopes; 'cvar' the worst ones), and of the price of the constraint and of a bound where they hold x. Among equal scenarios the gradient is shared evenly. That of x, which solves a system of x's size and more, is the implicit function theorem on the conditions that hold at the solution: the slopes balance, the scenarios that tie stay equal and what holds x goes on holding it. Values tie where they are nearer than the square root of tol, as a share of their size. Both are refused where the slopes do not balance at x, as after a solve that did not converge, and for a chance constraint whose tail ends on several scenarios of one value; that of x also where equal scenarios tie, or one that ties has no weight, for x then has no one derivative. float32. Example: f = (x - u)^2 with the scenarios 0, 3, 3, 3 has its best worst case, 2.25, at x = 1.5 and its best mean, 1.6875, at x = 2.25.
%   [x, fun, status, success, message, nit, nfev] = mojolearn.optimize.minimize_robust(fun, x0, scenarios, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     x0: an array (F32). The start, (n,).
%     scenarios: an array (F32). The unknown numbers, a row a scenario, (S, p), each as likely as the others. Read on the host.
%     args: an array (F32), optional. Numbers for the programs' inputs after x and the scenario, in their order. Read on the host.
%     bounds_lower: an array (F32), optional. The lower bounds of x, (n,), or one number for every variable; None is -inf. Read on the host.
%     bounds_upper: an array (F32), optional. The upper bounds of x, (n,), or one number for every variable; None is inf. Read on the host.
%     fun: The function: a UserObjective whose program takes x, one scenario and args' numbers and answers one value (estimator|None, default null).
%     measure: What is minimized: 'worst', 'expectation' or 'cvar' (str, default "worst").
%     level: 'cvar' only: the share of the scenarios left out of the mean, the best ones, in [0, 1) (float, default 0.9).
%     constraint: What must not be negative: a UserObjective whose program takes what fun's takes and answers one value (estimator|None, default null).
%     chance: The share of the scenarios in which the constraint may fail, in [0, 1); 0: in none (float, default 0.0).
%     maxiter: The most iterations of SLSQP, in each solve (int, default 200).
%     tol: SLSQP's ftol, positive (float, default 1e-06).
%     numeric_mode: Numeric mode of this call: None or this library's own (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: x, fun, status, success, message, nit, nfev
%     x: The solution, (n,).
%     fun: The measure's value there.
%     status: SLSQP's exit mode; 0 where it converged.
%     success: Whether it converged.
%     message: What status means, in words.
%     nit: Iterations.
%     nfev: Evaluations of the objective.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('optimize.minimize_robust'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('optimize.minimize_robust', entry.spec, varargin{:});
end
