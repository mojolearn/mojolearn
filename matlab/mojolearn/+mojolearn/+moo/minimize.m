function varargout = minimize(varargin)
%MINIMIZE  Minimize several objectives of D variables at once within bounds, by the evolution of a population toward the Pareto front, what pymoo's minimize(problem, algorithm, ('n_gen', n_gen), seed=) does. problem is a mojolearn.optimize.UserObjective over a saved mojolearn.ops program of one point, (D,), that answers the M objectives and then n_ieq_constr numbers that must end at 0 or below. To maximize an objective answer its negative. algorithm says which method runs. 'nsga2' (NSGA-II) keeps the best fronts and, of the front that does not fit whole, the members with the most room about them; for two or three objectives. 'nsga3' (NSGA-III) keeps members near each of the reference directions ref_dirs, after measuring the objectives in units of the front's own range; for three and more. 'spea2' (SPEA2) prefers a member that fewer and weaker others dominate and then the one with the most room, and of too many that none dominates leaves out the one nearest to another, one at a time; distances are between the objectives as they are, as published: give objectives of like size, or normalization='front', which scales them first as pymoo's SPEA2 does. Its cost grows with the cube of pop_size, at most 4096. 'rnsga2' (R-NSGA-II) is NSGA-II that looks near the points you would like, ref_points: of a front it prefers the members nearest to one of them, no two closer than epsilon, every objective counted alike in the range of the first front; weights, normalization and extreme_points_as_reference_points say otherwise. 'moead' (MOEA/D) has one member a direction, each with an objective of its own, decomposition. A generation takes the directions one after another, as published: a direction makes a new member of two of its neighbours' and gives it to each neighbour for which it is no worse, and the next direction sees that. The order is fixed by seed: directions whose neighbourhoods share none move together, turn after turn, which gives what taking them one at a time in that order gives, but that parents from outside the neighbourhood (prob_neighbor_mating below 1) are read as the turn before left them. Few directions in comparison with n_neighbors mean many turns, and a slower generation. A member that breaks the constraints loses to every one that breaks them by less. New members come from simulated binary crossover and polynomial mutation. The new members of a generation (of MOEA/D: of a turn) are evaluated together, and the same seed gives the same population on every device. Returns X, (pop_size, D), F, (pop_size, M), G, CV, how far each member breaks the constraints, rank, 0 for the members no other dominates, so X[rank == 0] is the set found, and nfev. On a GPU the population stays there; what is read on the host is the bounds, and a few numbers a generation to know that enough fronts were found or how many members leave; of MOEA/D the sizes of its turns, once. Example: minimize(UserObjective(path), [0, 0], [1, 1], pop_size=40, n_gen=100).
%   [X, F, G, CV, rank, nfev] = mojolearn.moo.minimize(problem, xl, xu, algorithm, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     xl: an array (F64). The least value of each variable, (D,). The host reads it.
%     xu: an array (F64). The largest value of each variable, (D,). The host reads it.
%     ref_dirs: an array (F64), optional. With 'nsga3' and 'moead', which need them: the directions, one a row, (H, M), as get_reference_directions answers them.
%     ref_points: an array (F64), optional. With 'rnsga2', which needs them: objectives you would like, a point a row, (R, M); they need not be attainable.
%     weights: an array (F64), optional. With 'rnsga2': how much the square of each objective's difference counts in the distance to a reference point, (M,), none below 0. None: all alike. The host reads them once.
%     sampling: an array (F64), optional. First members of your own, at most pop_size points, (count, D); the others are drawn between the bounds.
%     problem: The objectives and constraints: a UserObjective over a saved program of one point (estimator|None, default null).
%     algorithm: The method: 'nsga2', 'nsga3', 'moead', 'spea2' or 'rnsga2' (str, default "nsga2").
%     pop_size: The members. None: one a direction with 'nsga3' and 'moead', else 100 (int|None, default null).
%     n_gen: The generations, the first members counted as one (int, default 200).
%     n_ieq_constr: How many of the program's last numbers are constraints, met at 0 or below (int, default 0).
%     epsilon: With 'rnsga2': two members of a front whose objectives differ by no more than this in all, each difference over the objective's range, are not both preferred; larger, a wider part of the front (float, default 0.001).
%     normalization: With 'rnsga2' and 'spea2': what each objective's difference is divided by in a distance. 'front': the range of the members no other dominates; 'ever': the range of every member there has been; 'no': nothing. None: 'front' with 'rnsga2', 'no' with 'spea2', as it was published (str|None, default null).
%     extreme_points_as_reference_points: With 'rnsga2': whether of each generation the members nearest to the axes, among those no other dominates, are reference points too, so that the ends of the front stay (bool, default false).
%     prob_crossover: How often two parents cross. None: 1 with 'nsga3' and 'moead', else 0.9 (float|None, default null).
%     eta_crossover: How near their parents the children of a crossover stand: larger, nearer. None: 30 with 'nsga3', 20 with 'moead', else 15 (float|None, default null).
%     prob_mutation: How often a variable of a new member is moved. None: 1 / D (float|None, default null).
%     eta_mutation: How little a moved variable moves: larger, less (float, default 20.0).
%     n_neighbors: With 'moead': the nearest directions a direction takes parents from and gives its new member to, itself among them; at most every one (int, default 20).
%     prob_neighbor_mating: With 'moead': how often the parents are neighbours; else they are any two members (float, default 0.9).
%     decomposition: With 'moead': what a direction makes small, a method of scalarize with the direction as its weights and the least values found as its ideal point. None: 'tchebycheff' for two objectives, 'pbi' for more (str|None, default null).
%     theta: With 'moead' and 'pbi': how much the distance from the direction counts (float, default 5.0).
%     seed: The seed of every draw, from 0 to 2**32 - 1; None is a fixed one, so a call without it gives the same answer every time. Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ in a reproducible sequence (int|None|estimator, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: X, F, G, CV, rank, nfev
%     X: The last members, (pop_size, D).
%     F: Their objectives, (pop_size, M).
%     G: Their constraints, (pop_size, n_ieq_constr).
%     CV: The sum of each member's constraints above 0, (pop_size,).
%     rank: The front each member is in, (pop_size,): 0 the members that no other dominates.
%     nfev: The evaluations made, pop_size times n_gen.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('moo.minimize'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('moo.minimize', entry.spec, varargin{:});
end
