# The optimize family (lane nf-lpqp, 2026-12-01)

Plan group 2 of `~/CascadeProjects/mlsys/FUTURE_FAMILIES_PLAN.md`: linear and quadratic programming and general
minimizers. Public module `mojolearn.optimize`; bindings `_mojolearn_x_optimize` (GPU) and
`_mojolearn_x_optimize_host` (CPU column); one table "mojolearn.optimize.v1" (`src/optimize/words.mojo`).

## Methods

| public name | reference | method | columns |
|---|---|---|---|
| `solve_qp(P, q, A, l, u, **settings)` | `osqp.OSQP().setup(...).solve()` (osqp 0.6 settings and defaults) | ADMM with Ruiz scaling and adaptive rho; the reduced KKT matrix by a dense Cholesky (`src/pmx/words.mojo`), factored once per rho | GPU: one thread per problem of a batch; CPU: one task per chunk of problems; same body (`src/optimize/qp_body.mojo`) |
| `linprog(..., method='pdlp')` | Google's PDLP / cuPDLP (option names of OR-tools' PDLP) | restarted average PDHG, Ruiz scaling, PDLP's adaptive step (accept / reject, the two-exponent update), primal weight smoothing | GPU: one thread per problem of a batch, or, for a large problem (`opt_lp_spread`), a thread a cell of each stage (`src/optimize/pdlp_drive.mojo`); CPU: the same stages, across the workers; same body and the same bits either way (`src/optimize/lp_body.mojo`, which `portfolio.min_cvar` runs too) |
| `linprog(...)`: `method='simplex'`, `'revised simplex'` | `scipy.optimize.linprog` (its arguments and OptimizeResult) | two-phase primal revised simplex, explicit B^-1, Bland's rule, float64 | GPU: one thread per problem of a batch, or, for a large problem (`src/optimize/words.mojo` `opt_lp_spread`), a thread a cell of each stage (`src/optimize/lp_drive.mojo`); CPU: one task per chunk of problems, or the stages across the workers; same body and the same bits either way (`src/optimize/primal_simplex_body.mojo`, binary64 words of `src/core/d64_words.mojo`) |
| `linprog(...)`: `method='highs'` (the default), `'highs-ds'` | `scipy.optimize.linprog` | dual simplex with bounded variables: the box subproblem for dual phase 1, dual steepest-edge pricing, the bound-flipping ratio test, index tie-breaks, float64 | as above; body `src/optimize/dual_simplex_body.mojo` (the primal method takes the stages they share from it) |
| `linprog(..., integrality=...)` with `method='highs'`; `milp(c, integrality=, bounds=, constraints=, options=)` | `scipy.optimize.linprog` (its `integrality` 0 to 3, `mip_rel_gap`, `mip_max_nodes`, `mip_node_count`, `mip_dual_bound`, `mip_gap`) and `scipy.optimize.milp` (`Bounds` a pair of arrays, `LinearConstraint` a triple, or a sequence of triples) | branch and bound over the dual simplex body: the variable farthest from an allowed value (an integer; 0 or the lower bound for a semi-continuous one), depth first with the nearer side first, each node from the logical basis, float64 | as above; body `src/optimize/milp_body.mojo`, one for both functions |
| `linprog(...)`: `method='highs-ipm'`, `'interior-point'` | `scipy.optimize.linprog` | Mehrotra's predictor-corrector on the homogeneous self-dual embedding, bounded columns (nothing split), dense normal equations by Cholesky, HiGHS's three tolerances, then a crossover to a vertex by the dual simplex body on the optimal face (`run_crossover`, on by default), float64 | as above; body `src/optimize/ipm_body.mojo` |
| `minimize(fun, x0, args, method='L-BFGS-B')` | `scipy.optimize.minimize` | L-BFGS (two-loop recursion) with a backtracking Armijo line search; bounds refused | GPU and CPU, same body (`src/optimize/min_body.mojo`) |
| `minimize(..., method='Nelder-Mead')` | scipy's Nelder-Mead (`adaptive=False`) | reflection 1, expansion 2, contraction 1/2, shrink 1/2 | GPU and CPU, same body |
| `minimize(..., method='BFGS' / 'CG' / 'Newton-CG' / 'Powell' / 'TNC')` (lane w730) | scipy's methods of these names | the strong Wolfe search of Nocedal and Wright; dense inverse Hessian; Polak-Ribiere+; truncated Newton with gradient differences (TNC with bounds); Powell's line searches by Brent | GPU (one kernel a method) and CPU, same body (`src/optimize/min_methods_body.mojo`, decisions N1 to N9) |
| `minimize(..., method='dogleg' / 'trust-ncg' / 'trust-krylov' / 'trust-exact')` (lane w730a) | scipy's methods of these names | the trust-region loop with each method's step; the Hessian or its products analytic, a program's by forward over reverse sweeps (`src/usermodel/eval.mojo` `um_hessian_product`) | GPU (one kernel a method) and CPU, same body (`src/optimize/trust_body.mojo`, decisions T1 to T4) |
| `minimize(..., method='trust-constr')` (lane w730a) | scipy's method of this name, linear constraints and bounds | the Byrd-Omojokun sequential quadratic method; with inequalities, on barrier problems | GPU and CPU, same body (`src/optimize/trust_constr_body.mojo`, decisions C1 to C4) |
| `minimize(..., method='COBYLA' / 'COBYQA')`, `fmin_cobyla` (lane w787) | scipy's methods of these names, bounds, linear constraints and programs | linear interpolation on a simplex, PRIMA's form (`src/optimize/cobyla_body.mojo`); quadratic interpolation in a sequential quadratic program (`src/optimize/cobyqa_body.mojo`, `cobyqa_steps_body.mojo`) | GPU and CPU, same body: every start's first points as one batch, then one thread or task a start (a chain) |
| `minimize(..., eq_constraint=, ineq_constraint=)` (lane w750) | scipy's SLSQP with `{'type': ..., 'fun': ...}` constraints | the same SLSQP body with a row for every value of the constraint programs, linearized by their exact Jacobian (`src/optimize/slsqp_body.mojo` `opt_slsqp_ruled`) | GPU and CPU, same body |
| `root`, `fsolve`, `fixed_point` (lane w750) | scipy's functions of these names | MINPACK's hybrj with the program's exact Jacobian; scipy's Jacobian approximations (broyden1 and broyden2 with their rank reductions, anderson, krylov, the three diagonal ones; Armijo's or More and Thuente's search, `src/optimize/dcsrch_body.mojo`) and df-sane (`src/optimize/roots_body.mojo`); krylov's inner solver is the one named, lgmres by default (`src/spectral/krylov_unit.mojo` on sparse.linalg's cells); 'lm' is least_squares' | GPU: one thread a start; CPU: one task a start; same body. 'lm': as least_squares |
| `differential_evolution`, `brute` (lane w750) | scipy's functions of these names | a generation is one batched evaluation (scipy's updating='deferred', the default here), a grid another (`src/optimize/evolve_body.mojo`); every draw is a counter word of the seed, so it does not depend on the order of evaluation | GPU: one thread a member or grid point; CPU: tasks over them; same body. updating='immediate': one thread a generation (a chain) |
| `dual_annealing`, `basinhopping`, `shgo`, `direct` (lane w750) | scipy's functions of these names | `src/optimize/hops_body.mojo` (H1 to H3), `src/optimize/direct_body.mojo` (D1, D2; shgo's local minimizer pool by a Delaunay neighbour test in any dimension, or by the edges of SciPy's simplicial complex, `src/optimize/simplicial_body.mojo` and `simplicial_complex.mojo`; shgo's rounds, constraints and options `src/optimize/shgo_fn_run.mojo`) | GPU: one thread a walk (dual_annealing, basinhopping: chains), a sampled point (shgo), a new point or a chunk of rectangles (direct, an iteration at a time); CPU: tasks over the same units; same body |
| `fmin`, `fmin_powell`, `fmin_bfgs`, `fmin_cg`, `fmin_ncg`, `fmin_l_bfgs_b`, `fmin_tnc`, `fmin_slsqp`, `fminbound`, `brent`, `golden`, `bracket`, `leastsq` (lane w750) | scipy's older names | minimize, minimize_scalar and least_squares under these names and answers (`src/optimize/legacy_fn_entry.mojo`) | the columns of the function each one runs |
| `lsq_linear`, `line_search`, `approx_fprime`, `check_grad`, `rosen` and its derivatives (lane w750) | scipy's functions of these names | `src/optimize/tools_body.mojo`: BVLS on the tree's Householder QR; the strong Wolfe search of BFGS; forward differences, one unit a variable. lsq_linear's 'trf': `src/optimize/trf_linear_body.mojo` (T1 to T4), its steps by QR or by LSMR (`src/spectral/krylov_unit.mojo`) | GPU and CPU, same body |
| `quadratic_assignment` (lane w750) | scipy's function of this name | FAQ and 2-opt (`src/optimize/qap_body.mojo`, A1, A2) | GPU and CPU, same body; FAQ's linear assignment of each step on the CPU |
| `minimize_scalar`, `root_scalar`, `brentq`, `bisect`, `newton` (lane w730) | scipy's functions of these names | `src/optimize/scalar_body.mojo` (B1 to B3), `src/optimize/root_body.mojo` (R1 to R4), over a program of one variable | the CPU on every column: one chain of evaluations |
| `least_squares`, `curve_fit`, `nnls` (lane w730) | scipy's functions of these names | `src/optimize/lsq_body.mojo` (L1 to L5): trf, dogbox and lm on the tree's Householder QR, the Jacobian by the program's forward sweep; Lawson and Hanson | least_squares and curve_fit: the residuals, the Jacobian, its factorizations, the solves, LSMR (tr_solver='lsmr') and curve_fit's covariance, of full rank or not, on the column's device (`src/optimize/lsq_device.mojo`, `lsq_model.mojo`, `lsq_products.mojo`; of few unknowns a step and its cost in one launch each and one read an iteration, `lsq_small.mojo`), the choice of each step over vectors of n words on the host. nnls: the reduction on the device, the active-set steps on the CPU |
| `integrate.solve_ivp` (lane w741) | scipy's `solve_ivp` | `src/optimize/ivp_body.mojo`: scipy's loop over the steps of `src/pkpd/ode_bodies.mojo` (RK45 and BDF, the steps `pharmacometrics.simulate` takes, and RK23, DOP853 and Radau), the right-hand side, the events and an optional Jacobian saved programs, float32 | GPU: one thread an initial state; CPU: one task per chunk of them; same body |
| `integrate.quad`, `dblquad`, `tplquad`, `nquad`, `quad_vec`, `cubature`, `fixed_quad`, `tanhsinh`, `nsum`, `qmc_quad`, `special.roots_legendre` (lane w751) | scipy's functions of these names | `src/optimize/quad_cells.mojo` (every value and sum), `src/optimize/quadpack.mojo` (QUADPACK's decisions), `src/optimize/quad_adaptive.mojo` and `src/optimize/quad_elementwise.mojo` (the rounds); the integrand and the limits saved programs, evaluated in 64-bit words as the nodes, weights and sums are (lane w763: `src/usermodel/eval.mojo` over UInt64 words, software arithmetic on Apple) | GPU: one thread a value or a run of 1024; CPU: the same units on every core; same body |
| `optimize.minimize_robust` (lane w1354) | the epigraph of a maximum; Rockafellar and Uryasev's CVaR; Nemirovski and Shapiro's approximation of a chance constraint | `src/optimize/robust_program.mojo` writes the objective and the constraints over the scenarios as two programs; `minimize`'s SLSQP over programs solves them; gradients in the scenarios, `args` and the bounds: rule 22873, of `fun` the envelope theorem with the scenarios' own weights, of `x` the implicit function theorem on the conditions that hold there; what ties is found at the square root of `tol` and the values' rounding (Facchinei, Fischer and Kanzow 1998) | as `minimize` with program constraints |
| `optimize.minimize(hessp=)` (lane w1354) | scipy's `hessp` of 'Newton-CG', 'trust-ncg', 'trust-krylov' and 'trust-constr' | `src/optimize/given_product.mojo`: the caller's program of the product stands behind the objective's in one plan | as `minimize` |
| `reset`, `event_times` and `reset_steps` (lane S14a: a projection at every accepted step) of `integrate.solve_ivp` and `integrate.forward_sensitivity` (lane S5) | hybrid systems: the saltation matrix (di Bernardo and others, Piecewise-smooth Dynamical Systems, 2.5) | `src/optimize/hybrid_body.mojo`: the loop with resets over solve_ivp's own steppers, interpolants and root finder; forward: the joined equation's own reset program (`hybrid_program.mojo`); backward: `rules_hybrid_ivp.mojo`, the continuous adjoint and at each event the transposed matrix, for a state or a batch and for the joined equation of `forward_sensitivity` too; float64 by the same body over the 64-bit word; `dae.solve_dae` through the same loop, `dde.solve_dde` in its own (`docs/families/dae.md`, `dde.md`) | as solve_ivp: each state of a batch has its own events in the one launch set |
| `jac_sparsity` of `optimize.least_squares`, `integrate.solve_ivp` and the classes `integrate.Radau` and `BDF` (lanes w1354, w1396) | Curtis, Powell and Reid's groups | `src/optimize/grouped_jacobian.mojo`, `lsq_grouped.mojo`: one forward sweep a group of columns that share no row, the dense Jacobian's numbers | as the two functions |
| `integrate.forward_sensitivity` (lane w1354) | the variational equation (Hairer, Norsett and Wanner I.14) | `src/optimize/sensitivity_program.mojo` writes the program of [y, dy/dy0, dy/dargs] from the saved program's own derivative; one `solve_ivp` integrates it; events are found in the same integration, and their times' derivatives are the implicit function theorem at each (`src/optimize/sensitivity_events.mojo`); gradient: rule 22872, the continuous adjoint of the joined equation, of the events' fields from each event's time on | as solve_ivp |
| `integrate.multiple_shooting` (lane S2) | Bock's multiple shooting (1983); Hestenes' and Powell's augmented Lagrangian for closed gaps | `src/optimize/shooting_model.mojo`: the segments are one batch of `solve_ivp`'s integration, each state with a float block of its own (`words.mojo` `IV_STRIDE`), of `forward_sensitivity`'s joined equation, so all the columns of the Jacobian come in n + args of them; `least_squares`' trf, dogbox and lm take the steps (`lsq_asked.mojo`); `shooting_entry.mojo` cuts the segments and moves the multipliers. Several trajectories (a row of `y0` each) are more segments of the batch; `observe`, a program of what is measured, is evaluated with its slopes once a time of the data behind each integration (`sensitivity_program.mojo` `answers`). With `tr_solver='lsmr'` the solve's rows hold what a residual has and no zero, n + args + 2 words each (`shooting_cells.mojo`, ROWS IN BLOCKS), so the memory grows as the segments; 'exact' and 'lm' factor the same rows by blocks, a segment a block over its own start, the next one's and args (`lsq_chain_cells.mojo`, `lsq_chain.mojo`: the segments eliminated by pairs with Householder reflections, args last; `shooting_chain.mojo`), and a few segments as a matrix (`chain_pays`, a rule of the sizes). `hess_rhs` solves a system with the second derivative by the same pairs, in Cholesky's form, without making the matrix (`shooting_hessian.mojo`), which is what a backward asks; with closed gaps it is the saddle point's system, a start eliminated together with the multiplier of the gap before it, and refused where the second derivative is not positive definite over the moves that keep the gaps closed. gradient: rule 22874, the implicit function theorem at the fit, in the observations and their errors, a given y0 and the bounds that hold a number. The times and the bounds are read on the host; the other arrays where they lie | GPU: one thread a segment, a residual or an entry of the Jacobian; CPU: the same units; same body |
| `integrate.solve_ivp` of one large stiff state (`linear`, `mass`, `linear_solver`, a sparse `jac_sparsity`, the split methods), `integrate.solve_ivp_vjp` (lane S11) | sparse and matrix-free implicit steps, additive Runge-Kutta, exponential integrators | `src/stiff/`, read by `src/optimize/stiff_call.mojo`: [stiff.md](stiff.md) | GPU: each step's vectors spread over the threads; CPU: over the cores; same body |
| `integrate.odeint` (lane w751a) | scipy's `odeint` | `src/optimize/ivp_fn_entry.mojo` `odeint_run`: solve_ivp's BDF under the older signature | as solve_ivp |
| `interpolate.ppoly` (lane w751a) | scipy's `PPoly.__call__` | `src/optimize/quad_cells.mojo` `_ppoly`, float64 | GPU: one thread a value; CPU: the same units; same body |
| `integrate.solve_bvp` (lane w751) | scipy's `solve_bvp` | `src/optimize/bvp.mojo` and `src/optimize/bvp_cells.mojo`: collocation, damped Newton steps, the block system reduced by pairs of blocks (Householder), the mesh refined by the residual; the programs and their Jacobians in 64-bit words | GPU: one thread a node, an interval or a pair; CPU: the same units; same body |

`minimize` takes a BUILT-IN objective family by name (`src/optimize/objective_body.mojo`: rosenbrock, quadratic,
least_squares, logistic); a Python callable is refused, never called. Every array argument may carry a leading batch
axis; an argument without it is shared by the batch (stride 0). QP, PDLP and the minimizers compute in float32; the
simplex method in float64.

## Many problems of one variable at once: `optimize.elementwise` (lane w1235)

| public name | reference | method |
|---|---|---|
| `optimize.elementwise.find_root` | `scipy.optimize.elementwise.find_root` | T. R. Chandrupatla, Advances in Engineering Software 28 (1997) 145: inverse quadratic interpolation or bisection |
| `optimize.elementwise.find_minimum` | `scipy.optimize.elementwise.find_minimum` | T. R. Chandrupatla, Computer Methods in Applied Mechanics and Engineering 152 (1998) 211: a parabola's minimum or a golden section |
| `optimize.elementwise.bracket_root`, `bracket_minimum` | SciPy's functions of these names | an end that moves away by `factor`, or towards its limit by it |
| `optimize.elementwise.find_root_vjp`, `find_minimum_vjp` | none; JAX's and PyTorch's word for the product | the implicit function theorem |

Code: `src/optimize/elementwise_*.mojo`; the unit `elementwise`; tests: `verify_lanes.d/optimize_elementwise_w1235.json` and, for a
thousand problems at once, `src/checks/native_tests/elementwise_check.mojo`. One element is one device thread, or a turn of a host
task; the body (`elementwise_body.mojo`) is one on every column and for both precisions, a compile-time word.

An element is a state that names the abscissa it asks at next, so a kernel holds one copy of the program's evaluation. A launch
answers up to 16 of them for every element that goes on; an element that ended returns at once and its words do not change. One
word comes home between two launches: whether any element goes on. So an element's result is a function of its own numbers, and
the number of launches, the order of the elements and their company change no word.

The call runs in float32 where every array is float32, else in float64, in which the program's numbers are read as they were
written.

THE GRADIENTS. F(x, a) = 0 gives x as a function of a: F_x dx + F_a da = 0, so a gradient g in x is -(g / F_x) F_a in a: one reverse
sweep of the program. At a minimum f_x(x, a) = 0, so the same with F = f_x: -(g / f_xx) f_xa, the column of x of the Hessian, one
product with the direction x; and the least value moves by f_x dx + f_a da = f_a da, so a gradient h in it adds h f_a. The bracket has no
part in either. The backward of a recorded call is refused where an element's status is not 0.

THE PRODUCTS' OWN GRADIENT. grad_args[k] = g dx/da_k + h df/da_k is linear in g and h, so with w the gradient in grad_args, the one in g is
sum_k w_k dx/da_k and the one in h sum_k w_k df/da_k: one more call of the product each, with 1 for the one and 0 for the other. In x and args
it would be a second derivative of the search, which has no rule.

BY HAND. f = p x^2 - q x, p = 1, q = 2: x = q / (2 p) = 1; f_xx = 2, f_xp = 2 x = 2, f_xq = -1, f_p = 1, f_q = -1. With g = 1 and h = 10: -1 + 10 = 9 in p,
1/2 - 10 = -9.5 in q.

IN A COMPOSED PROGRAM a search is an operation of a Session: its arrays are read and its answers left on the device, so
`bracket_root`, `find_root` and what follows are nodes of one program; a saved `mojolearn.ops` Program that holds one trains with
`Program.fit`, the optimizer's gradient passing through the root (the test `identity.w1235.trained-through-a-root`). Such a
Program is no UserObjective of `optimize.minimize`, whose evaluation runs inside a kernel; there the condition f = 0 is a constraint.

Differences from SciPy: `kwargs` takes only None, since a program's inputs have no names, and so does `callback`; `bracket` and
`f_bracket` are one array whose first axis is the points. Where both ends of `bracket_root` pass a change of sign at one step, in
intervals as wide as each other, the left one is answered: SciPy's documentation does not speak of a tie, and its source answers
the interval between the two brackets, which holds none. As in SciPy's source, `find_root` has the status -3 where f is NaN at both
ends of the bracket or an end is not finite, and goes on beside one NaN; and `bracket_root`'s `xr0` left out is
`xl0 + min((xmax - xl0) / 8, 1)`.

## The pinned decisions (the family's rows for the paper's hazards table)

| row | decision | what is pinned |
|---|---|---|
| Q1 | ADMM schedule | termination checks every `check_termination` iterations and at `max_iter`; rho updates every `adaptive_rho_interval` (osqp's 0, "time the setup", is refused) |
| Q2 | ADMM stopping test | `pri_res < eps_pri and dua_res < eps_dua` (strict), max-norms (exact in any order), folds ascending; a NaN residual never passes |
| Q3 | ADMM verdict order | solved, else primal infeasible, else dual infeasible (osqp's order) |
| Q4 | rho update | taken when `est > rho * tol` or `est < rho / tol` (strict); then the factor is rebuilt |
| Q5 | Cholesky pivot | a pivot not `> 0` stops the problem as non-convex (status -7) |
| Q6 | projection on [l, u] | above u gives u, below l gives l; an infinite bound is the word +-1e30, never scaled |
| L1 | PDLP schedule | checks every `major_iteration_frequency` steps tried (accepted or rejected) and at `maxiter`, which limits the steps tried; `nit` is that count |
| L2 | PDLP termination | cuPDLP's three relative tests (`<=`), unscaled; the current iterate first, then the average |
| L3 | restart candidate | the average when its KKT error is strictly smaller, else the current iterate |
| L4 | restart | PDLP's sufficient, necessary (with "larger than the previous candidate") and artificial conditions, in that order; the artificial one counts accepted steps; no restart with no accepted step since the last one |
| L5 | PDLP projections | lb/ub clamp; y >= 0 on the inequality rows |
| L6 | PDLP adaptive step | a step `eta` is accepted when `eta <= limit = (0.5 w |Dx|^2 + 0.5 |Dy|^2 / w) / |Dy' K Dx|`, on float32 words folded in one order on every column, and the next is `min((1 - (t+1)^-0.3) limit, (1 + (t+1)^-0.6) eta)`; where the interaction `|Dy' K Dx|` is 0 nothing bounds the step: it is accepted and the next is `(1 + (t+1)^-0.6) eta`. `t` is the number of the step tried, from 1, rejected ones counted; a rejected step is tried again from the kept point with the next step. The magnitude, the unbounded case and the count are the paper's authors' reference implementation's, where the paper's text is silent. The first step is `step_size_factor / max |K_ij|` (factor 1 unless given). A step that moves nothing is accepted and keeps the step (ours: the reference stops with a numerical error) |
| S1 | simplex entering | Bland: the smallest column index with reduced cost `< -tol` |
| S2 | simplex leaving | the smallest ratio by exact `<`; an exactly equal ratio goes to the smaller basic column (Bland) |
| S3 | phase 1 verdict | infeasible when the artificial sum `> tol * max(1, sum |rhs|)` |
| D1 | dual simplex leaving | dual steepest edge (Forrest and Goldfarb): the largest squared bound violation over the squared norm of the row of `B^-1`, among violations above the primal tolerance; an equal quotient goes to the smaller basic column. `simplex_dual_edge_weight_strategy='devex'` divides by Harris's reference weights instead, `'dantzig'` by 1; None is `'steepest'`; `'steepest-devex'` is refused: SciPy's documentation does not say when it changes rule |
| D2 | dual simplex entering | the bound-flipping ratio test: boxed columns whose breakpoint `|d| / |alpha|` is passed flip to their other bound while the leaving row stays infeasible; at the breakpoint where it would not, the column of the largest `|alpha|` enters, an equal one the smaller index |
| D3 | dual simplex stall | after more than `n + 2 m` pivots in a row with a dual step not above the reduced costs' tolerance, Bland's rule: the leaving row is the infeasible one with the smallest basic column, the entering column the one of the least breakpoint with the smallest index, and nothing flips |
| S5 / D5 | simplex basis factored again | after every `m` pivots, and once between, after `ceil(m / 2)`, when the residual of the basic solution is above the primal tolerance times the right-hand side's size; Gaussian elimination with partial pivoting (largest entry, a tie to the upper row), the same body for the primal method, the dual method and every branch and bound node |
| B3 | branch and bound branching | the variable farthest from its nearer allowed value (the integers around it; 0 and the lower bound inside a semi variable's gap), exact `>` above 1e-6; a tie keeps the smaller index |
| B7 | branch and bound limits | `mip_max_nodes` nodes, 64 branchings a variable on one path, the pivot limit in one node |
| B4 | branch and bound order | depth first; the child `x <=` (the lower neighbour) first when the value is at least as near to it as to the upper one, else `x >=` (the upper neighbour) |
| B5 | branch and bound pruning | a node not below the incumbent by more than `mip_rel_gap` times its size |
| I1 | interior-point start | `tau = kappa = 1`, `y = 0`, each column 1 inside its bound (or `min(1, half its width)`), `z = 1 / (distance to the bound)` |
| I2 | interior-point free column | one column with the proximal weight `2^-27` about the current iterate; never split |
| I3 | interior-point dependent row | a Cholesky pivot of column `j` not above `(max(j, 126) + 2) 2^-53` of its diagonal entry (the pivot's own rounding band): root `2^200`, column 0 |
| I4 | interior-point stop | HiGHS's three tolerances on the scaled residuals and the relative gap; one step length, `0.99995` of the largest |
| I6 | interior-point crossover | a variable is fixed at a bound when that bound's multiplier exceeds its distance to it; the dual simplex method on that face; its basis is accepted when its reduced costs suit the caller's bounds (then it is the problem's optimal basis), else the dual simplex method on the whole problem; the marginals are that basis's prices |
| I5 | interior-point certificate | the embedding's: `tau` below the tolerance with the residuals or `mu` faded; infeasible when the dual objective is positive, else unbounded |
| M1 | Armijo | accept when `f_new <= f + 1e-4 t g'd`; a non-descent direction resets the history |
| M2 | L-BFGS pair | kept when `s'y > 1e-10 y'y` |
| M3 | L-BFGS stop | `|g|_inf <= gtol` or `(f - f_new) / max(|f|, |f_new|, 1) <= ftol` |
| M4 | Nelder-Mead order | a STABLE sort by f (equal values keep their previous order; scipy's argsort is not stable) |
| M5 | Nelder-Mead centroid | the n best vertices summed ascending, times 1/n |

Every product is the pinned `_nd_mul` (never fused), every sum an ascending fold, square root, exp and log the
certified seams of `src/checks/numerics.mojo`. Bits change: none against older code (the family is new); the device and
host columns write the same words by construction (one body, the same folds).

Growth of a one-bit difference (the plan's column): "flips a decision" for every row above. Bland's rule makes the
simplex vertex a pure function of the data and the words (no pricing heuristic reads a vendor's rounding).

## Comparisons owed (not run)

- `solve_qp` against `osqp` 0.6.x (`osqp.OSQP().setup(sparse P, q, sparse A, l, u, polish=False, verbose=False,
  adaptive_rho_interval=25, eps_abs, eps_rel, max_iter, scaling=10, alpha=1.6, sigma=1e-6, rho=0.1)`): objective and
  x to the tolerances, status codes; time against `osqp` (CPU) and against `cuosqp` / OSQP 1.0 CUDA for batches.
  Expected differences: the dense direct solve (osqp uses QDLDL), float32.
- `linprog(method='highs')`, the simplex method, against `scipy.optimize.linprog(method='highs-ds')`: objective to 1e-9; the vertex may
  differ on degenerate problems (Bland's rule). Time against HiGHS on the CPU.
- `linprog(method='pdlp')` against OR-tools `PDLP` (`l_inf_ruiz_iterations=10`, `major_iteration_frequency=64`,
  `restart_strategy=ADAPTIVE_HEURISTIC`, `primal_weight_update_smoothing=0.5`, the same eps) and cuPDLP.jl / cuPDLP-C
  on the GPU: objective within the tolerances; time per batch.
- `minimize` against `scipy.optimize.minimize` (`L-BFGS-B` with `bounds=None`, `Nelder-Mead` with `adaptive=False`)
  on the four objectives: x and fun to the tolerances; iteration counts differ for L-BFGS (Armijo backtracking vs
  More-Thuente). Batched starts against a loop of scipy calls and against `jaxopt` / `torchmin` batched solvers.

## Left (not in this lane)

- Portfolio construction (scope item 4): mean-variance with constraints and minimum variance (a door that forms
  P = Sigma, q = -lambda mu, A = [1'; I; constraint rows] and calls `OPT_OP_QP`), risk parity (a new body: Newton on
  the risk-budget equations, one thread per portfolio), Black-Litterman (closed form: one small Cholesky solve per
  portfolio, `src/optimize/linalg_body.mojo`), Ledoit-Wolf shrinkage (a new body: the sample covariance and the
  shrinkage intensity as ascending folds; scikit-learn's `ledoit_wolf` names).
- `minimize` over a `mojolearn.ops` Program (value and gradient by the program's native vjp): an adapter file
  `src/optimize/program_objective.mojo` behind the same `opt_objective` interface once the ops Program exposes a
  native, GIL-free value-and-gradient entry to another family.
- Block forms of one large QP / LP (a block of threads per problem) for single big problems.

## An objective whose program calls the library (lane w1245, 2026-12-31; written, not compiled, not run)

`minimize(UserObjective(path), x0, method='L-BFGS-B' or 'Nelder-Mead')` takes a saved program that holds
`Session.function` nodes (a loss built from `stats` and `special` functions, a `linalg` call). The point evaluator
cannot run such a node, so the method's own body (`src/optimize/min_body.mojo`, the same statements) is instantiated a
second time with the asking evaluator (`src/usermodel/asked.mojo`): it is run in rounds, each from its last saved iteration with
one more answer, and the program is replayed by a Session at the one point each run asks that its tape cannot answer
(`src/optimize/asked_run.mojo`, `src/usermodel/replay.mojo`). The gradient is the program's backward, through the rules
of the functions it calls; a function without a rule is refused by the session in words that name it, and Nelder-Mead,
which asks the value alone, takes it.

- Which evaluator: decided once, at admission. A program the UserObjective's construction could lower runs as before.
- The same answer on every column: the body, the replay and the order of the evaluations do not depend on the device.
- Cost: one run of the operation and one replay an evaluation. A run begins at the method's last saved iteration (kept
  in the problem's state, device words on a GPU library), so it reads again one iteration's answers at most: L-BFGS-B's
  line search trials (at most maxls - 1), Nelder-Mead's points of one iteration (at most n + 1).
- Where everything lies (lane w1252): the starts, the tapes, the states, `x`, `jac`, the bounds, the program's args and
  the seed of its gradient stay where the operation runs from the first round to the last (device words on NVIDIA, AMD
  and Apple; host lists on the CPU library, by the same statements). The cell that asks writes the row's point where
  the tape lies; the program is replayed at that point and writes its answer into the same row
  (`src/usermodel/replay.mojo` `evaluate_slots`, `src/autograd/program_slots.mojo`). A round brings home the info
  rows alone (5 words a problem: the flag, the ask's kind and row) and sends nothing up: the operation's own request goes up once a solve. A start
  and args a session lent on the device are read there; `x` and `jac` then stay device answers.
- Every other method (lane w1254): BFGS, CG, Newton-CG, Powell, TNC, dogleg, trust-ncg, trust-krylov, trust-exact,
  trust-constr, SLSQP, COBYLA and COBYQA, and `fmin_slsqp` and the older names over them, take such a program too, by the
  asking instance of their own bodies, a problem a unit (`src/optimize/asked_cells.mojo`; the rounds:
  `src/optimize/asked_search.mojo`, where the tapes and states are words of the run and only the ask flags come home).
  A Hessian's product is the central difference of two gradients (`hess='3-point'`'s body; `hess='2-point'`, `'BFGS'` and
  `'SR1'` as named; `hess='cs'` is refused), and dogleg and trust-exact form the Hessian by n of them. Asked again in a
  round, at most: one line search (BFGS, CG), one line (Powell), one iteration (the others).
- Constraints: `eq_constraint`, `ineq_constraint` and a `NonlinearConstraint`'s `fun` may call the library, beside an
  objective that does or does not: each program has a session, a tape and a state of its own. The rows' coefficients are
  central differences of the program's values (or the difference named), or its gradient where it answers one value;
  trust-constr keeps the constraint's Hessian by BFGS or SR1, SciPy's default, and refuses another.
- Tests of the other methods and of the constraints: `identity.w1254.*`; fault arms `w1254-*`.
- `optimize.elementwise` and the quadratures (`integrate.quad`, `dblquad`, `tplquad`, `nquad`, `quad_vec`, `cubature`, `fixed_quad`,
  `tanhsinh`, `nsum`, `qmc_quad`, `solve_bvp`, whose Jacobians are pulls of the replay where none are given,
  `interpolate.approximate_taylor_polynomial`) take one by another
  form (lane w1256), because they evaluate it at many points in one launch and keep their state between launches: the launch is
  run twice, asking and taking (`src/optimize/points_asked_cells.mojo`, a compile-time word of the body), with ONE replay between over all
  the points where the program is elementwise in them, else one a point (`src/optimize/points_asked_run.mojo`). Nothing is run again.
  The replay's numbers are float32. `find_minimum_vjp` forms its second derivatives by differences of two
  gradients (lane w1265). Tests: `identity.w1256.*`, `identity.w1265.*`.
- The finders over one number (`src/optimize/asked_one.mojo`) and the initial-value solvers
  (`src/optimize/asked_stepper.mojo`) take such a program too (lane w1253): docs/plans/SCIENTIFIC_COMPOSITION.md part (g).
  `Radau`, `BDF`, `LSODA` and `VODE` without `jac` ask f's own derivative, a pull a component (`STEP_ASK_SLOPES`).
- A function not named here or in the sections below refuses such a program in words that name the function it calls and the
  solvers that take it (`src/usermodel/lower.mojo` `_refuse_function_node`).
- Tests: `identity.w1245.minimize-library-objective-lbfgsb`, `-nelder-mead`; fault arms
  `w1245-gradient-one-word-early`, `w1245-row-of-another-kind`. Lane w1252: `identity.w1252.minimize-on-slots-transfers`
  (the solve as a node of a session: copies 0, uploads 0, downloads 0), `identity.w1252.minimize-on-slots-args`; fault
  arms `w1252-point-home`, `w1252-value-one-word-early`, `w1252-gradient-one-short`.

### Float32 values under a float64 method (audit w1253a)

A session computes in float32, so a replay answers float32 numbers and is given its point in float32, whatever the solver's
own arithmetic. No solver treats such a value as a float64 one:

- The solvers whose own words are float32 (the steppers, the vector roots, `minimize`) keep the float32 tolerances they have for
  every program.
- The solvers in float64 words raise a relative tolerance below 2^-20 (9.5e-7) to it and say so in a notice: the quadratures
  (`epsrel`, `rtol`), `solve_bvp` (`tol`, `bc_tol`: to 2^-15, because Newton's test reads a thirtieth of them). An error a
  quadrature states is no smaller than 2^-23 of its answer. `optimize.elementwise` raises `xrtol` to its float32 default.
- `differentiate`'s default `rtol` is float32's for such a program, and `odr`'s `sstol` and `partol` too; a smaller one given is
  refused in words, and so is a step of differences below 2^-20 of a number. `differentiate`'s `rtol` of 0 is no tolerance, as for
  every program.
- A derivative is the program's backward in float32: a pull a value. It differs in its last bits from the forward sweep the
  point evaluator makes of a program without a function call; both columns make the same one.

## A vector function whose program calls the library (lane w1255, 2026-12-31; written, not compiled, not run)

`least_squares`, `leastsq`, `curve_fit`, `root` (every method), `fsolve`, `fixed_point`, `broyden1`, `broyden2`, `anderson`,
`linearmixing`, `diagbroyden`, `excitingmixing` and `newton_krylov` take a saved program that holds `Session.function` nodes.

- The Jacobian is the program's own: one pull (its backward, seeded with one output) a row, through the rules of the
  functions it calls (`src/usermodel/jacobian.mojo`). By rows a problem of m residuals pays m pulls for each model; where the
  unknowns are few it is asked by columns, n products with J (the section on products below).
- `least_squares` and `curve_fit` (`src/optimize/lsq_asked.mojo`): one replay a trial point, m pulls a model, m pulls for the
  answer's `fun` and `jac`. No solve is run again. The weights, a covariance `sigma`, the losses, the bounds, `tr_solver` and
  the covariance of the parameters are the ones of every other program. `curve_fit`'s data is an input of the program, whose
  gradient is not asked.
- `root` and the functions named after its methods (`src/optimize/roots_asked.mojo`): rounds, as `minimize`'s. A start's whole
  state stays in place between rounds, so nothing is copied to be saved; a start that ended is not run again. Read again
  in a round, at most: hybr 0 evaluations, df-sane and fixed_point 1, the line searches their earlier trials (Armijo's 16,
  Wolfe's 199). `krylov` asks the Jacobian once a Newton step and multiplies by its rows, or, of a large problem, each product of its inner solve
  (the section on products below). Of a start, three flag words
  come home a round.
- Tests: `identity.w1255.least-squares-library-residuals`, `curve-fit-library-model`, `root-library-function`,
  `fixed-point-library-function`; fault arms `w1255-unit-row-late`, `w1255-factor-left-out`, `w1255-start-read-again`.

## Products, many points and gradients of a program that calls the library (lane w1261, 2026-12-31; written, not compiled, not run)

What was missing behind the replay door (`src/usermodel/replay.mojo`, whose first note is the contract), and what is still refused.

- **J v.** No function has a forward rule; a function's derivative is its backward program. The door's product is a pull of the
  pull (`src/autograd/program_slots_push.mojo`): the program replayed once, its pull of a seed recorded, a function's rule run
  as recorded operations, and one backward a direction. It is served where the program's nodes and the rules of the functions
  it calls are built of operations with a recorded derivative; anything else is refused in the session's words, and the caller
  then takes the Jacobian by rows. Two callers: `least_squares` and `curve_fit` ask the Jacobian by its columns where
  2 n + 1 < m (n products on one replay, where it was m pulls: `src/optimize/lsq_asked.mojo`), and `root`'s `krylov` asks each
  product of its inner solve where n is above four times the most products of one solve (`src/optimize/roots_body.mojo`
  `asked_pushes`; `-D MOJOLEARN_ROOTS_KRYLOV_PUSHES_OFF=1` asks the matrix always; no A/B yet). The words are the same by
  either route. Tests: `identity.w1261.curve-fit-by-columns`, `root-krylov-asks-products`.
- **Many points in one replay.** `ProgramReplay(path, where, points)` is served for a program every node of which is
  elementwise in its arrays: the session's own maps and pairs, and a call whose function's schema row declares
  `"elementwise": true`. Nothing is inferred for a function that declares nothing: its program is replayed one point a call,
  as before. A point's answer is the same words whatever the other points are (the proof is in
  `src/autograd/program_slots.mojo`). The functions that evaluate a program at many points take it as they are written
  (`src/optimize/points_asked_run.mojo`); `identity.w1256.roots-of-erf` runs by one replay once `special.erf` declares it.
- **Gradients through a solve.** A solver's derivative rule asks the library about the same saved program in another role (a
  derived form: `rot`, `dot`, `adjoint`, `costate`). The lowering writes those forms node by node, which it cannot do for a
  call; the door answers them from the program's own replay and pulls, so the rules are the ones of every other program.
  Served: `root`, `fsolve`, `minimize` (its Hessian's products are differences of two gradient asks, in float32: about three
  digits), `least_squares`, `curve_fit`, and `integrate.solve_ivp` and `odeint` with `adjoint='continuous'`. Lane w1265 (written, not
  compiled, not run) added the implicit methods of that adjoint (their Newton matrix is made of the pulls of f alone:
  `src/optimize/asked_stepper.mojo`), `solve_bvp`, the quadratures (a program's slopes as a form of it: `src/optimize/points_form.mojo`),
  `find_minimum`, the solver objects' steps, `sdeint`, `solve_dde`, `solve_dae`, `differentiate` and `odr`; `solve_ivp`'s discrete rules
  needed nothing. Refused in words: the gradient of a `differentiate.hessian` (a third derivative).
  Tests: `identity.w1261.gradient-root-through-erf`, `gradient-minimize-through-erf`, `gradient-ode-through-linalg`.
- The global searches, `line_search`, `approx_fprime`, `check_grad` and `minimize`'s `return_all`: the next section.

## The global searches and the last helpers over a function that calls the library (lane w1264, 2026-12-31; written, not compiled, not run)

`differential_evolution`, `shgo`, `brute`, `direct`, `basinhopping`, `dual_annealing`, `line_search`, `approx_fprime` and `check_grad`
take a saved program that holds `Session.function` nodes, and so does `minimize` with `options={'return_all': True}`. A program without
one runs as it did; which it is, is decided once, at admission.

- **Many points a launch** (`src/optimize/many_asked_cells.mojo`, `many_asked.mojo`): `differential_evolution`, `brute`, `direct`,
  `shgo`'s sample, `approx_fprime` and `check_grad`. One launch leaves the points, the program is replayed at them (all together where
  it is elementwise in its points, else one a point: `src/optimize/points_asked_run.mojo`), the next launch takes the values. Nothing is
  run again. With `updating='immediate'` a member's trial reads the members before it, so a generation is a replay a member; the default,
  `'deferred'`, asks the whole generation at once.
- **A constraint** of `differential_evolution` and `shgo` (a program with its limits, or a `NonlinearConstraint`) may call the library too,
  beside a function that does or does not: the function is asked only where the constraint is met. The polish and the local searches
  under it are SLSQP in rounds. A `NonlinearConstraint` over such a program of several values needs `jac='2-point'` or `'3-point'`.
- **The walks** (`src/optimize/hops_body.mojo` HOP_ASKED, `asked_walk.mojo`): `basinhopping` and `dual_annealing` run in rounds, each from
  the last hop or visit. A local search is one ask of the walk, answered by `minimize` from the points of all the walks that wait, so
  every local method is served. The draws are the ones of any other function: a draw is a function of the seed, the start and the
  draw's number, which a saved step holds. On a GPU the points the local searches start from and what they find (the point, the
  gradient, the value) stay on the device: `minimize` is lent the starts where they lie and its answer is copied device to device into
  the walks' rows; three whole numbers a walk (success, nfev, njev) are read on the host, as a round's flags are.
- **`line_search`** runs in rounds; a round reads the earlier trials again (at most `maxiter` + 21).
- **`check_grad`**'s own gradient is the program's backward, through the rules of the functions it calls; `approx_fprime` answers the
  differences it is named for.
- **`return_all`** (`src/optimize/asked_methods_run.mojo` `KeptIterates`): a method in rounds saves its point at every iteration, and the
  points are read there as the rounds pass.
- What comes to the host: the ask flags, and of a local search its start and its answer; one int a point where a program is replayed a
  point a call.
- Tests: `identity.w1264.*`; fault arms `w1264-*`.
