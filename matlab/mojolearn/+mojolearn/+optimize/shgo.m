function varargout = shgo(varargin)
%SHGO  Global minimum of a function inside bounds, and the local minima found on the way, by simplicial homology global optimization (SciPy's shgo), float32. func is a mojolearn.optimize.UserObjective over a saved mojolearn.ops program that takes the variables and answers one value. The box is sampled at the vertices of SciPy's triangulation of it (sampling_method='simplicial', the default): its corners and its centre at first (5 vertices in the plane), then n more each round, cell by cell, or with n=None every cell cut in each round (13, 41, ..); a vertex whose value is below that of every vertex it shares an edge with starts a local search by L-BFGS-B, all of them at once, each in the box its neighbours span. With 'sobol' or 'halton' the points are n of that sequence (for 'sobol' rounded up to a power of 2), compared along the edges of their Delaunay complex, and a search stays inside the bounds; iters repeats this with n more points. constraints is SciPy's NonlinearConstraint as the triple (fun, lb, ub): fun a UserObjective of the variables, lb and ub one number or one for each of its values; a sampled point that breaks an inequality starts no search, and the searches are then SLSQP's. options holds SciPy's stopping rules. Returns SciPy's OptimizeResult: x, xl (the local minima, a row each, lowest first), fun, funl, success, message, nfev, nlfev, nljev, nlhev and nit. Example: the program (x0^2 - 1)^2 with bounds ((-2, 2),) finds both -1 and 1. Differences from SciPy: a round of 'simplicial' that ends inside a cell takes the cell's corners in a fixed order, where SciPy's follows a Python set; the local method without constraints is L-BFGS-B where SciPy's is SLSQP; options['minhgrd'] compares whole rounds. The points are evaluated on the library's device; they and their values are read on the host, where the complex is built from them and the points that start a search are chosen, and x, xl and funl are made there. Raises ValueError for bounds that are not finite and in order, and where no sampled point meets the constraints.
%   [x, xl, fun, funl, success, message, nfev, nlfev, nljev, nlhev, nit] = mojolearn.optimize.shgo(func, bounds, args, constraints_fun, constraints_lb, constraints_ub, n, iters, callback, minimizer_kwargs, options, sampling_method, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     bounds: an array (F32). SciPy's sequence of (min, max) pairs, one a variable: (n, 2), finite.
%     constraints_lb: an array (F32), optional. The second of constraints: lb, one number or one for each value of fun; None is -inf. Read on the host.
%     constraints_ub: an array (F32), optional. The third of constraints: ub; None is inf. Read on the host.
%     func: The function: a UserObjective whose program takes the variables and answers one value (estimator|None, default null).
%     args: SciPy's extra arguments of the function: numbers, one or several, that fill the program's last inputs in their order; the variables are the inputs before them. A constraint's program does not take them, as in SciPy (float|tuple|list|array|None, default null).
%     constraints_fun: The first of constraints (SciPy's NonlinearConstraint as (fun, lb, ub)): a UserObjective of the variables that answers the constrained values; None: no constraint (estimator|None, default null).
%     n: The points sampled each round, at least 1; with 'sobol' the next power of 2 (100 gives 128). With 'simplicial' the vertices each round adds, 100 standing for the 2^d + 1 of the first triangulation in d variables, as in SciPy; None refines the whole box each round. None is 100 for the others (int|None, default 100).
%     iters: The rounds, at least 1 (int, default 1).
%     callback: SciPy's callback: only None is taken (None, default null).
%     minimizer_kwargs: SciPy's keywords of minimize for the local search: only None is taken; the settings served are arguments of this function (None, default null).
%     options: SciPy's options. What ends the rounds in place of iters: maxiter (rounds), maxfev (evaluations at points the constraints allow), maxev (sampled points), minhgrd (the least number of new local minima a round must bring), f_min with f_tol (the known minimum, and how close, relative to it, is close enough: 1e-4). Then minimize_every_iter (True; False searches after the last round alone), local_iter (the most local searches a round starts: the lowest point first, then the one farthest from the last local minimum; False or 0 for all) and ftol (the local searches' tolerance). infty_constraints (True: a sampled point the constraints forbid stays in the sample with an infinite value; False: it is discarded, so the points around it become neighbours; read with 'sobol' and 'halton', as in SciPy, whose simplicial complex keeps its vertices). symmetry (either value: it does not change the answer; SciPy 1.18.1 triangulates the whole box with it too). maxtime is not taken: an answer never depends on the clock (dict|None, default null).
%     sampling_method: 'simplicial' (the default; at most 16 variables, 14 past the first triangulation), the box cut into cells that are triangulated with a centre each; or 'sobol' (at most 37 variables) or 'halton', both unscrambled (str, default "simplicial").
%     workers: Must be 1: the points are always evaluated on every core, or on the GPU, and the count never changes the answer (int, default 1).
%     maxiter: A local search's most iterations; 0 is L-BFGS-B's own (int, default 0).
%     numeric_mode: Numeric mode of this call: None or this library's own (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: x, xl, fun, funl, success, message, nfev, nlfev, nljev, nlhev, nit
%     x: The best local minimum, (n,).
%     xl: Every local minimum found, (k, n), lowest first.
%     fun: The value at x.
%     funl: The values at xl, (k,).
%     success: Whether a sampled point started a local search.
%     message: SciPy's message.
%     nfev: Evaluations of the function: the sampled points and the local searches'.
%     nlfev: The local searches' evaluations.
%     nljev: Their gradients.
%     nlhev: Their Hessians: 0.
%     nit: Rounds.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('optimize.shgo'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('optimize.shgo', entry.spec, varargin{:});
end
