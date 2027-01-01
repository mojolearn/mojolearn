function varargout = differential_evolution(varargin)
%DIFFERENTIAL_EVOLUTION  Global minimum of a function inside bounds by differential evolution (SciPy's differential_evolution), float32. func is a mojolearn.optimize.UserObjective over a saved mojolearn.ops program that takes the variables and answers one value. A population of popsize times the number of variables is started by init ('latinhypercube', 'sobol', 'halton', 'random', or init_population) and moved by strategy (SciPy's twelve); a whole generation is evaluated at once, on every core or on the GPU. mutation is a number, or a pair the factor is drawn from anew every generation. The search ends when the population's values agree within tol and atol, or after maxiter generations, and polish then runs L-BFGS-B from the best member (SLSQP with constraints). constraints is SciPy's NonlinearConstraint as the triple (fun, lb, ub): fun a UserObjective of the variables, lb and ub one number or one for each of its values. integrality marks the variables that must be integers. Returns SciPy's OptimizeResult: x, fun, nfev, nit, message, success, population, population_energies, jac when the polish improved the answer, maxcv with constraints. Example: the program (x0 - 1)^2 + (x1 + 2)^2 with bounds ((-5, 5), (-5, 5)) gives (1, -2). Differences from SciPy: updating is 'deferred' by default, the form that evaluates a whole generation at once ('immediate', SciPy's default, evaluates one member after another); rng None is a fixed seed, so the same call gives the same answer; the draws are this library's own. With constraints or integrality the best member is read on the host, where its polish is prepared, and the answer is made there. Raises ValueError, in SciPy's words, for bounds that are not finite, a mutation outside [0, 2), an x0 outside the bounds and an integral variable without an integer inside its bounds.
%   [x, fun, nfev, nit, message, success, population, population_energies, jac, maxcv] = mojolearn.optimize.differential_evolution(func, bounds, args, strategy, maxiter, popsize, tol, mutation, recombination, rng, callback, disp, polish, init, atol, updating, workers, constraints_fun, constraints_lb, constraints_ub, x0, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     bounds: an array (F32). SciPy's sequence of (min, max) pairs, one a variable: (n, 2), finite.
%     mutation: an array (F32), optional. The factor of the difference vectors, in [0, 2): one number, or a pair (min, max) it is drawn from every generation; None is (0.5, 1). Read on the host.
%     init_population: an array (F32), optional. SciPy's init given as an array: the first population, (S, n) with S at least 5, clipped into the bounds; popsize and init are then not read.
%     x0: an array (F32), optional. A guess, (n,), that takes the first member's place. Read on the host.
%     integrality: an array (F32), optional. Which variables must be integers: one flag, or one a variable (1 or 0). Read on the host.
%     constraints_lb: an array (F32), optional. The second of constraints: lb, one number or one for each value of fun; None is -inf. Read on the host.
%     constraints_ub: an array (F32), optional. The third of constraints: ub; None is inf. Read on the host.
%     func: The function: a UserObjective whose program takes the variables and answers one value (estimator|None, default null).
%     args: SciPy's extra arguments of the function: numbers, one or several, that fill the program's last inputs in their order; the variables are the inputs before them. A constraint's program does not take them, as in SciPy (float|tuple|list|array|None, default null).
%     strategy: The mutation and the crossover: 'best1bin', 'best1exp', 'rand1bin', 'rand1exp', 'rand2bin', 'rand2exp', 'randtobest1bin', 'randtobest1exp', 'currenttobest1bin', 'currenttobest1exp', 'best2bin' or 'best2exp' (str, default "best1bin").
%     maxiter: The most generations, at least 0 (int, default 1000).
%     popsize: Members a variable: the population holds popsize times the number of variables, at least 5 (the next power of 2 with init='sobol') (int, default 15).
%     tol: The search ends when std(values) <= atol + tol * |mean(values)| (float, default 0.01).
%     recombination: The chance that a variable comes from the mutated vector, in [0, 1] (float, default 0.7).
%     rng: The seed of the draws; None is the fixed seed 0, so a call without one gives the same answer every time (SciPy draws a new one). One seed gives the same bits on every device. Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ in a reproducible sequence (int|None|estimator, default null).
%     callback: SciPy's callback: only None is taken (None, default null).
%     disp: Must be False: nothing is printed (bool, default false).
%     polish: Run a local search from the best member at the end: L-BFGS-B, or SLSQP with constraints (SciPy's is trust-constr) (bool, default true).
%     init: How the first population is drawn: 'latinhypercube', 'sobol' (scrambled, at most 21,201 variables), 'halton' (scrambled) or 'random' (str, default "latinhypercube").
%     atol: The absolute part of the test of tol (float, default 0).
%     updating: 'deferred' (the default; SciPy's is 'immediate'): the best member is replaced once a generation, whose members are evaluated all at once. 'immediate': each member's trial reads the members before it as they already are, so a generation is evaluated one member after another, on one core or one GPU thread (str, default "deferred").
%     workers: Must be 1: the points are always evaluated on every core, or on the GPU, and the count never changes the answer (int, default 1).
%     constraints_fun: The first of constraints (SciPy's NonlinearConstraint as (fun, lb, ub)): a UserObjective of the variables that answers the constrained values; None: no constraint (estimator|None, default null).
%     vectorized: Must be False: the program takes one point, and the population is always evaluated at once (bool, default false).
%     numeric_mode: Numeric mode of this call: None or this library's own (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: x, fun, nfev, nit, message, success, population, population_energies, jac, maxcv
%     x: The best point, (n,).
%     fun: The value there.
%     nfev: Evaluations of the function.
%     nit: Generations.
%     message: SciPy's message.
%     success: Whether the population converged (and the constraints hold).
%     population: The last population, (S, n), the best member first.
%     population_energies: Its values, (S,).
%     jac: The gradient at x, when the polish improved the answer.
%     maxcv: With constraints: the largest violation at x.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('optimize.differential_evolution'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('optimize.differential_evolution', entry.spec, varargin{:});
end
