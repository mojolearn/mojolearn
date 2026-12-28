function varargout = linprog(varargin)
%LINPROG  The linear program minimize c @ x subject to A_ub x <= b_ub, A_eq x == b_eq and the bounds (scipy's linprog). Each method name runs the algorithm it names, in float64 and with the same bits on every device: 'highs-ds' a dual simplex method (bounded variables, dual steepest-edge pricing, the bound-flipping ratio test); 'highs-ipm' and scipy's legacy 'interior-point' an interior-point method (Mehrotra's predictor-corrector on the homogeneous self-dual embedding, the normal equations by Cholesky); 'simplex' and 'revised simplex' the two-phase primal revised simplex method with Bland's rule; 'highs' (the default) the dual simplex method, the solver HiGHS itself chooses for a linear program. The interior-point method ends with a crossover, as HiGHS's does: its interior answer is moved to a vertex of the optimal face by the dual simplex method; with options={'run_crossover': False} the answer is the interior point itself (within the tolerances; where a whole face is optimal, a point inside that face). After the crossover the marginals are that vertex's own (the prices of its optimal basis, consistent with x); with run_crossover False they are the interior dual solution. 'pdlp' runs the first-order method for large problems, in float32. On a GPU the problems of a batch of small programs are solved side by side, one device thread each; a large program (by its rows and columns alone) is solved with every device thread working on it, by either simplex method, the interior-point method, the branch and bound or 'pdlp', and the answer's bits do not depend on which of the two ran. The result's message ends with the solver that ran, in brackets. The result is scipy's OptimizeResult: x, fun, slack, con, status, success, message, nit, ineqlin and eqlin (residual, marginals) and, but for 'pdlp', lower and upper (residual, marginals: the sensitivity of fun to each bound, from the reduced costs of the optimal basis). status 2 is an infeasible problem, 3 an unbounded one, 1 the iteration limit: x is then the last point, and the marginals are NaN. Differences from scipy: HiGHS itself is not run, so where several points are optimal another one of them may be answered, and nit counts the running method's pivots or iterations. With integrality naming an integer variable (method='highs') the problem is solved by branch and bound over the dual simplex method: the result then also has mip_node_count, mip_dual_bound and mip_gap, and no marginals (NaN); integrality 2 and 3 are scipy's semi-continuous and semi-integer variables (0, or within the bounds), whose lower bound is 0 or more. Raises ValueError for an infinity or NaN in c, A_ub, b_ub, A_eq or b_eq, in scipy's words.
%   [x, fun, status, success, message, nit, slack, con, ineqlin_marginals, eqlin_marginals, lower_residual, lower_marginals, upper_residual, upper_marginals, mip_node_count, mip_dual_bound, mip_gap, digest_, training_digest_] = mojolearn.optimize.linprog(c, A_ub, b_ub, A_eq, b_eq, bounds, method, callback, options, x0, integrality, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     c: an array (F64). The cost of each variable, (n,).
%     A_ub: an array (F64), optional. The matrix of the inequalities A_ub x <= b_ub, one row each.
%     b_ub: an array (F64), optional. The right-hand side of each inequality.
%     A_eq: an array (F64), optional. The matrix of the equations A_eq x == b_eq, one row each.
%     b_eq: an array (F64), optional. The right-hand side of each equation.
%     bounds: an array (F64), optional. One (min, max) pair for every variable (a vector of two) or a pair per variable ((n, 2)); -inf / +inf for a None side.
%     method: 'highs' (the default) and 'highs-ds' run the dual simplex method, 'highs-ipm' and 'interior-point' the interior-point method (then a crossover to a vertex, unless options={'run_crossover': False}), 'simplex' and 'revised simplex' the primal simplex method, 'pdlp' the first-order one (str, default "highs").
%     callback: Must be None (a C caller has no callback to give) (None, default null).
%     options: scipy's options: maxiter (None: 5000, or 50 for each variable and constraint where that is more), primal_feasibility_tolerance and dual_feasibility_tolerance (1e-9 each for the simplex methods, 1e-7 each for the interior-point method), or tol for both, presolve (either value: it does not change the answer, and the problem is solved as given), disp (False), bland (True, with 'simplex' only); for the interior-point method also ipm_optimality_tolerance (1e-8), run_crossover (True: the answer is moved to a vertex; False: the interior point) and maxiter (None: 1000 iterations), the first two refused with the other methods, which do not read them; for 'pdlp' maxiter (None: 20000) and OR-tools' names: eps_optimal_absolute and eps_optimal_relative (1e-4 each), l_inf_ruiz_iterations (10), step_size_factor (0.9), sufficient_reduction_for_restart (0.2), necessary_reduction_for_restart (0.8), artificial_restart_threshold (0.36), primal_weight_update_smoothing (0.5) and major_iteration_frequency (64: the iterations between two checks; the method stops and restarts at a check only, so another number is another sequence of iterates). time_limit is refused: it would make the answer depend on the machine. mip_rel_gap (1e-4) and mip_max_nodes (1000000) are read when integrality names an integer variable, and refused otherwise (dict|None, default null).
%     x0: Must be None (None, default null).
%     integrality: scipy's integrality: None, one integer for every variable, or one per variable: 0 a continuous variable, 1 an integer one, 2 a semi-continuous one (0, or within its bounds), 3 a semi-integer one (0, or an integer within its bounds); a semi variable takes a lower bound of 0 or more. With any of 1, 2 or 3 the problem is solved by branch and bound over the dual simplex method (branching on the variable farthest from an allowed value, depth first, the nearer side first), with method='highs' only; options mip_rel_gap (1e-4) and mip_max_nodes (1000000) are read by it. The search stops with status 1 at the node limit or on a path of more than 64 branchings a variable, with the best point found so far (int|array|None, default null).
%     numeric_mode: Numeric mode of this call: None or this library's own (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: x, fun, status, success, message, nit, slack, con, ineqlin_marginals, eqlin_marginals, lower_residual, lower_marginals, upper_residual, upper_marginals, mip_node_count, mip_dual_bound, mip_gap, digest_, training_digest_
%     x: The solution, (n,) or (B, n); float64 (simplex) or float32 (pdlp), as the field's dtype says.
%     fun: The objective: a scalar or (B,); the method's dtype.
%     status: scipy's status code: a scalar or (B,).
%     success: Whether it converged (status 0), as a byte 0 / 1; a scalar or (B,).
%     message: scipy's message of the status (one str, or a list of B).
%     nit: Iterations: a scalar or (B,).
%     slack: b_ub - A_ub x (ineqlin's residual), (m_ub,) or (B, m_ub); the method's dtype.
%     con: b_eq - A_eq x (eqlin's residual), (m_eq,) or (B, m_eq); the method's dtype.
%     ineqlin_marginals: ineqlin's marginals (d fun / d b_ub); the method's dtype; NaN when not solved (infeasible or unbounded: scipy has no marginals there).
%     eqlin_marginals: eqlin's marginals (d fun / d b_eq); the method's dtype; NaN when not solved.
%     lower_residual: lower's residual x - lb (inf for an unbounded side), (n,) or (B, n); absent with 'pdlp'.
%     lower_marginals: lower's marginals (d fun / d lb, nonnegative: the positive reduced costs), (n,) or (B, n); NaN when not solved; absent with 'pdlp'.
%     upper_residual: upper's residual ub - x (inf for an unbounded side); absent with 'pdlp'.
%     upper_marginals: upper's marginals (d fun / d ub, nonpositive: the negative reduced costs); NaN when not solved; absent with 'pdlp'.
%     mip_node_count: The nodes the branch and bound solved (0 when integrality names no integer variable): a scalar or (B,); present when integrality is not None, as scipy's.
%     mip_dual_bound: The search's lower bound on the optimal value (0.0 when integrality names no integer variable); present when integrality is not None.
%     mip_gap: |fun - mip_dual_bound| / |fun| (0.0 when integrality names no integer variable); present when integrality is not None.
%     digest_: The digest of the answer (x, fun, the residuals, status, success, the marginals): 64 hex digits, as mojolearn.digest hashes a value.
%     training_digest_: The digest of how the solve ran (iterations and the message): 64 hex digits.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent spec;
if isempty(spec)
    entry = mojolearn.internal.ml_function_spec('optimize.linprog');
    spec = entry.spec;
end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('optimize.linprog', spec, varargin{:});
end
