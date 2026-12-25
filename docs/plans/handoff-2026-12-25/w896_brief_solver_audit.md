# Lane w896 (Fable; composition programme: AUDIT AND FIX of the solver gradient rules (lane w883, T5): root, minimize, least_squares, curve_fit, solve_ivp)
Worktree ~/mojolearn-wt/w896, branch lane/w896 (made from the join at 6a4cd489a5; the rules were written by lanes
that compiled and ran nothing; the runtime unit compiled once on the laptop; NO rule has run).
Read first: the worktree's AGENTS.md WHOLE ("Care" binds every line; part 6 before any Mojo), then
~/mojolearn-evidence/briefs-20261221/_common.md WHOLE, then ~/mojolearn-evidence/briefs-20261221/_feature_1223.md
for the case forms and the fault-arm form (this is NOT a feature lane: no new public name; you finish, prove and
repair what exists). Syntax and meaning follow SciPy / scikit-learn; a default never varies between runs or machines;
a reference's defect is never copied; a refusal is never the fix for what the reference serves; a word runs what it
names; a GPU request is never silently served on the CPU; no added cost on a hot path (no call, copy, allocation,
lookup or branch added inside a loop); no unsafe memory operation added (report added: none, removed: n).
Read docs/plans/SCIENTIFIC_COMPOSITION.md (the seven requirements; part (b) backward; part (d) T4 and T5), then
src/autograd/function_rules.mojo, function_rules_build.mojo, function_rules_expr.mojo (how a text row becomes a
backward program: its grammar, its broadcast sums, its support handling) and function_rule_kit.mojo.
YOU OWN, and only you edit in this wave: src/autograd/function_rules_solvers.mojo, src/core/rk_tableau.mojo, src/usermodel/lower.mojo's derived-record part, and the lanes in src/core/schema/verify_lanes.d/composition_w883.json (other audit lanes own the other rule files; the integration lane
w888 merges everyone: do not edit ops_api.mojo, function_node.mojo, function_args.mojo, function_rules.mojo,
function_rules_expr.mojo or function_rule_kit.mojo; if a defect is there, write the exact fix needed, with
file:line and the corrected text, in ~/mojolearn-evidence/w896/needs.txt and in your reply).
THE AUDIT, every row and rule, none sampled (say how all were covered: a table
~/mojolearn-evidence/w896/audit.tsv with one line per rule: function, argument, the derivative as written, the
derivative you derived independently, verdict, fix sha): derive each rule independently and compare with the program the rule builds, line by line: the implicit function theorem for root (dx/dtheta = -J^-1 dF/dtheta), for minimize (Hessian form), for least_squares and curve_fit INCLUDING the second-derivative term the lane kept (and the Gauss-Newton limit at zero residual), the bordered KKT system on the active set for bounds, the linear constraints array, eq / ineq programs and NonlinearConstraint together (signs of the multipliers, strict complementarity guard, what is refused), gradients to xdata; for solve_ivp: the discrete adjoint of the answered RK45 / RK23 / DOP853 step sequence (each stage's derivative; the tableau in core/rk_tableau.mojo checked coefficient by coefficient against the published Dormand-Prince / Bogacki-Shampine / DOP853 tables: list each constant with its exact rational in constants.tsv), gradients to y0, the parameters, t_span (the lane changed it to the derivative of the answered steps: is the last step's length rule right when the controller clips it?), t_eval through each method's own dense interpolant (DOP853's dense weights were rebuilt from SciPy's formulas with no by-hand interior check: derive an interior check), the refusal of Radau / BDF / LSODA. Guards: non-convergence, singular Jacobian / Hessian / KKT: refused in words before any gradient is written. How a rule obtains exact derivatives (the library called again at the solution with max_nfev=1 / trust-exact / tol=1e30): is each such call guaranteed to return the exact Jacobian / Hessian at the given point without moving it (read the entries), on every vendor with the same bits, and what does it cost (it must cost nothing for a call that never does backward). The lane's unverified items: whether ts / interpolants are visible outputs of the node (read fn_outputs and the schema: if not, make them so in YOUR files or write the exact need); fn_rule_programs' extent argument used consistently; a NonlinearConstraint's default jac='2-point' passed through: the rule must use an exact Jacobian regardless. The one-step lane's expected value that moved from 0.0920833 to 0.09125: re-derive it.
For each rule also: the domain and edges (where the derivative does not exist or is infinite: a support end, a
pole, a branch cut, an integer order, a singular matrix, equal eigenvalues): the rule gives the mathematically
right value or one-sided limit, or the backward is refused in words BEFORE any gradient is written; never a
silent NaN or a silent zero. Broadcasting: the gradient to an argument that was broadcast is summed over the
broadcast axes. Dtypes: a float64 function's gradient is computed in float64 where the kit allows and is cast
once; say where a rule loses digits by running in float32. Arguments the rule does not serve are refused by name
with the served ones listed. A rule that calls a library function as a node calls the SAME body a user's single
call runs (requirement 1 and 2): no private formula for a mathematics the library has as a function; if you
find one, replace it by the node. Raw sqrt / exp / log / pow in rule code go through the owned seams
(core/d64_words.mojo dsqrt64 and the numerics seam), as tools/identity_math_lint.py demands.
Tests: every rule has a verify lane whose gradient is derived by hand in expect_source (the existing lanes
identity.w881.gradient-*, identity.w882.gradient-*, identity.w883.* : check each derivation line by line and
correct any that is wrong, by derivation, never from a product output); add lanes for rules or edges that have
none (light fixtures: a handful of numbers); each group has a fault arm that fails its lane by reading. Constants
you derive go to ~/mojolearn-evidence/w896/constants.tsv with the derivation so the orchestrator checks them with
mpmath. Fault patches touching your files must pass git apply --check; recut what your edits move.
foreground with a long timeout. Do not return with any check undecided or unfixed. Final reply at most 14 lines: head, counts per verdict, each product defect
file:line, tests corrected and why, bits change, what to regenerate / build. "Written, not compiled, not run."
