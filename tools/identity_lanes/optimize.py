# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE nf-lpqp's IDENTITY LANES (2026-12-01): mojolearn.optimize (optimize/qp_body.mojo, optimize/lp_body.mojo and
# optimize/simplex_body.mojo; the device column optimize/device.mojo, the host column optimize/host/host.mojo,
# through the table "mojolearn.optimize.v1").
#
# Verify through `device=` (docs/plans/VERIFY_THROUGH_DEVICE.md): the lanes are device-agnostic; they call the
# functions with no `device=` and the harness's view gives the side, so the same lane runs the host column and the
# device column and the two digests are compared with the reference (linprog(method='simplex') included: its GPU
# path is the batched kernel of the cov-nf-b GPU-gap round, binary64 words in soft arithmetic). The inputs are this file's own small problems (hand-written,
# or from the hashed stream `_hw`), not the fixture matrix: a light dedicated fixture (AGENTS.md "Verification has
# light fixtures"), every code path once at the smallest size that reaches it; every PDLP solve is capped at a few
# thousand iterations of a problem of at most 6 variables. Host inputs only (form "scalar": the functions take no
# device-resident array). Reference OWED (recorded once, at the release's one verification).
#
# Loaded by tools/identity_break.py `_load_lane_fragments` in the harness namespace after `functions`, whose
# `_functions_resident`, `_functions_d` and `_FUNCTIONS_BATCH_NA` this file calls; helpers here are prefixed
# `_optimize_`.


def _optimize_spd(n, seed):
    """A symmetric positive definite float32 n x n matrix from the hashed stream: G G' + I."""
    g = _hw((n, n), seed, -1.0, 1.0).astype(np.float64)
    return np.ascontiguousarray((g @ g.T + np.eye(n)).astype(np.float32))


def _optimize_qp_info(r):
    i = r.info
    return (r.x, r.y, i.status, i.status_val, i.iter, i.obj_val, i.pri_res, i.dua_res, i.rho_estimate)


def _optimize_qp_parts(ml):
    """{part: digest}, one part per code path, so a fault names the path it moves."""
    op = ml.optimize
    d = _functions_d
    inf = np.float32(np.inf)
    # osqp's documentation problem: two variables, an equality row and two boxes
    P0 = np.array([[4.0, 1.0], [1.0, 2.0]], np.float32)
    q0 = np.array([1.0, 1.0], np.float32)
    A0 = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]], np.float32)
    l0 = np.array([1.0, 0.0, 0.0], np.float32)
    u0 = np.array([1.0, 0.7, 0.7], np.float32)
    # a shared P and A with a batch of q: an equality row, a free row, a one-sided row and a box
    P1 = _optimize_spd(3, "opt-qp:P1")
    A1 = _hw((4, 3), "opt-qp:A1", -1.0, 1.0)
    l1 = np.array([0.25, -inf, -inf, -0.5], np.float32)
    u1 = np.array([0.25, inf, 0.8, 0.5], np.float32)
    qs = _hw((6, 3), "opt-qp:qs", -2.0, 2.0)
    # every argument batched
    Pb = np.stack([_optimize_spd(3, "opt-qp:Pb%d" % k) for k in range(3)])
    Ab = _hw((3, 2, 3), "opt-qp:Ab", -1.0, 1.0)
    lb = np.full((3, 2), -1.0, np.float32)
    ub = _hw((3, 2), "opt-qp:ub", 0.2, 1.0)
    qb = _hw((3, 3), "opt-qp:qb", -1.0, 1.0)
    # x1 + x2 >= 2 and x1 + x2 <= 1: primal infeasible
    Ai = np.array([[1.0, 1.0], [1.0, 1.0]], np.float32)
    li = np.array([2.0, -inf], np.float32)
    ui = np.array([inf, 1.0], np.float32)
    # a linear cost unbounded below on x >= 0: dual infeasible
    Pz = np.zeros((2, 2), np.float32)
    qz = np.array([-1.0, 0.0], np.float32)
    Az = np.eye(2, dtype=np.float32)
    lz = np.zeros(2, np.float32)
    uz = np.full(2, inf, np.float32)
    return dict(
        doc=d(*_optimize_qp_info(op.solve_qp(P0, q0, A0, l0, u0))),
        batch=d(*_optimize_qp_info(op.solve_qp(P1, qs, A1, l1, u1))),
        batched_all=d(*_optimize_qp_info(op.solve_qp(Pb, qb, Ab, lb, ub))),
        unconstrained=d(*_optimize_qp_info(op.solve_qp(P1, qs[0]))),
        plain=d(*_optimize_qp_info(op.solve_qp(P1, qs[:2], A1, l1, u1, scaling=0, adaptive_rho=False))),
        primal_infeasible=d(*_optimize_qp_info(op.solve_qp(np.eye(2, dtype=np.float32), q0, Ai, li, ui))),
        dual_infeasible=d(*_optimize_qp_info(op.solve_qp(Pz, qz, Az, lz, uz))),
        non_convex=d(*_optimize_qp_info(op.solve_qp(-np.eye(2, dtype=np.float32), q0))),
        max_iter=d(*_optimize_qp_info(op.solve_qp(P1, qs[:2], A1, l1, u1, max_iter=7, check_termination=0))),
    )


def _optimize_lp_info(r):
    return (r.x, r.fun, r.slack, r.con, r.status, r.nit, r.ineqlin.marginals, r.eqlin.marginals)


def _optimize_lp_feasible(seed, n, mub, meq):
    """A feasible LP from the hashed stream: x* in [1, 2]^n, b_ub = A_ub x* + a positive slack, b_eq = A_eq x*."""
    aub = _hw((mub, n), seed + ":aub", -1.0, 1.0)
    aeq = _hw((meq, n), seed + ":aeq", -1.0, 1.0)
    xs = _hw((n,), seed + ":x", 1.0, 2.0).astype(np.float64)
    bub = (aub.astype(np.float64) @ xs + _hw((mub,), seed + ":s", 0.1, 0.5)).astype(np.float32)
    beq = (aeq.astype(np.float64) @ xs).astype(np.float32)
    return aub, bub, aeq, beq


def _optimize_pdlp_parts(ml):
    op = ml.optimize
    d = _functions_d
    capped = {"maxiter": 3000}
    aub, bub, aeq, beq = _optimize_lp_feasible("opt-pdlp:f", 4, 3, 1)
    cs = _hw((5, 4), "opt-pdlp:c", -1.0, 1.0)

    def lp(c, **kw):
        return op.linprog(c, aub, bub, aeq, beq, bounds=(0.0, 4.0), method="pdlp", **kw)
    return dict(
        doc=d(*_optimize_lp_info(op.linprog([-1.0, 4.0], A_ub=[[-3.0, 1.0], [1.0, 2.0]], b_ub=[6.0, 4.0],
                                            bounds=[(None, None), (-3.0, None)], method="pdlp", options=capped))),
        batch=d(*_optimize_lp_info(lp(cs, options=capped))),
        restarts=d(*_optimize_lp_info(lp(cs[0], options={"maxiter": 2000, "major_iteration_frequency": 8}))),
        unscaled=d(*_optimize_lp_info(lp(cs[1], options={"maxiter": 2000, "l_inf_ruiz_iterations": 0}))),
        limit=d(*_optimize_lp_info(lp(cs[2], options={"maxiter": 5}))),
    )


def _optimize_simplex_parts(ml):
    op = ml.optimize
    d = _functions_d
    f8 = np.float64
    # Beale's cycling example (a degenerate vertex where Dantzig's rule cycles; Bland's rule does not)
    cb = np.array([-0.75, 20.0, -0.5, 6.0], f8)
    Ab = np.array([[0.25, -8.0, -1.0, 9.0], [0.5, -12.0, -0.5, 3.0], [0.0, 0.0, 1.0, 0.0]], f8)
    bb = np.array([0.0, 0.0, 1.0], f8)
    # every column kind: free, upper-only, boxed (a bound row), and a negative right-hand side (a flipped row)
    ce = np.array([1.0, -1.0, 2.0, 0.5], f8)
    Ae_ub = np.array([[1.0, 1.0, 1.0, 1.0], [-1.0, 2.0, 0.0, 1.0]], f8)
    be_ub = np.array([6.0, -1.0], f8)
    Ae_eq = np.array([[1.0, 0.0, -1.0, 1.0]], f8)
    be_eq = np.array([1.0], f8)
    bnds = [(None, None), (None, 3.0), (-1.0, 2.0), (0.0, None)]
    aub, bub, aeq, beq = _optimize_lp_feasible("opt-sx:f", 5, 4, 2)
    cs = _hw((4, 5), "opt-sx:c", -1.0, 1.0).astype(f8)
    return dict(
        doc=d(*_optimize_lp_info(op.linprog([-1.0, 4.0], A_ub=[[-3.0, 1.0], [1.0, 2.0]], b_ub=[6.0, 4.0],
                                            bounds=[(None, None), (-3.0, None)]))),
        beale=d(*_optimize_lp_info(op.linprog(cb, A_ub=Ab, b_ub=bb))),
        kinds=d(*_optimize_lp_info(op.linprog(ce, Ae_ub, be_ub, Ae_eq, be_eq, bounds=bnds))),
        batch=d(*_optimize_lp_info(op.linprog(cs, aub.astype(f8), bub.astype(f8), aeq.astype(f8), beq.astype(f8),
                                              bounds=(0.0, 5.0)))),
        infeasible=d(*_optimize_lp_info(op.linprog([1.0, 1.0], A_ub=[[1.0, 1.0]], b_ub=[-1.0]))),
        unbounded=d(*_optimize_lp_info(op.linprog([-1.0, 0.0], A_ub=[[1.0, -1.0]], b_ub=[1.0]))),
        limit=d(*_optimize_lp_info(op.linprog(cs[0], aub.astype(f8), bub.astype(f8), bounds=(0.0, 5.0),
                                              options={"maxiter": 1}))),
    )


@lane("fn-optimize-qp")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.optimize.solve_qp (lane nf-lpqp, 2026-12-01): osqp's ADMM on small dense problems. Parts: doc (osqp's
    documentation problem), batch (a shared P and A with six q: an equality row, a free row, a one-sided row and a
    box; Ruiz scaling and the adaptive rho), batched_all (P, q, A, l, u all batched), unconstrained (A None),
    plain (scaling 0, fixed rho), primal_infeasible, dual_infeasible, non_convex (the Cholesky pivot test) and
    max_iter (seven iterations, no intermediate check). Sabotage arms coverage-optimize-qp-projection-gpu (the
    projection's upper bound one ulp down, device only) and coverage-optimize-qp-backsolve-cpu (the transpose solve
    skips its last row's division, host only) move every part with a solve. Arms in the one body both columns
    compile (lane cov-nf-b, 2026-12-01): coverage-optimize-qp-scale-mean (the cost scaling's mean over n + 1: every
    scaled part), coverage-optimize-qp-rho-equality (an equality row takes the inequality rho: doc, batch, plain),
    coverage-optimize-qp-primal-infeasible (primal_infeasible), coverage-optimize-qp-dual-infeasible
    (dual_infeasible), coverage-optimize-qp-objective (obj_val of every solved part)."""
    return _functions_resident(ml, "solve_qp", lambda put: _optimize_qp_parts(ml), form="scalar")


@lane("fn-optimize-lp-pdlp")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.optimize.linprog(method='pdlp') (lane nf-lpqp, 2026-12-01): the restarted average PDHG on small LPs,
    every solve capped at a few thousand iterations. Parts: doc (scipy's documentation problem, a free variable),
    batch (five c over a shared feasible A_ub, A_eq), restarts (checks every 8 iterations), unscaled (no Ruiz
    passes), limit (5 iterations: status 1). Sabotage arms coverage-optimize-pdlp-dual-gpu (the inequality
    multipliers' projection skipped, device only) and coverage-optimize-pdlp-restart-cpu (the candidate always the
    average, host only). Arms in the one body (lane cov-nf-b, 2026-12-01): coverage-optimize-pdlp-scale-rows (every
    Ruiz row factor halved: every part but unscaled) and coverage-optimize-pdlp-norm-bound (the step from the larger
    norm bound: every part)."""
    return _functions_resident(ml, "linprog-pdlp", lambda put: _optimize_pdlp_parts(ml), form="scalar")


@lane("fn-optimize-lp-simplex")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.optimize.linprog(method='simplex') (lane nf-lpqp, 2026-12-01): the two-phase revised simplex method
    with Bland's rule, float64, on both columns (one LP per GPU thread). Parts: doc (scipy's documentation problem), beale
    (Beale's cycling example: Bland's rule leaves the degenerate vertex), kinds (free, upper-only and boxed variables,
    an equality row, a flipped row), batch (four c over a shared feasible problem), infeasible, unbounded, limit (one
    pivot). Sabotage arm coverage-optimize-simplex-bland-cpu (the leaving row's tie goes to the LARGER basic index)
    moves beale on both sides. Both columns run optimize/simplex_body.mojo over binary64 words (core/d64_words.mojo:
    native double on the host, soft binary64 in the kernel, the same bits; lane cov-nf-b GPU-gap round, 2026-12-01).
    Arms in the one body (both sides): coverage-optimize-simplex-pivot (the pivot row's basic value off by 1e-7:
    every part with a pivot) and coverage-optimize-simplex-phase1 (S3 never declares infeasible: infeasible);
    one-sided: coverage-optimize-simplex-device-gpu (x[0] one ulp off after the kernel: every part, device side) and
    coverage-optimize-simplex-host-cpu (x[0] one ulp off after the host driver: every part, host side)."""
    return _functions_resident(ml, "linprog-simplex", lambda put: _optimize_simplex_parts(ml), form="scalar")


def _optimize_min_info(r, lbfgs):
    out = (r.x, r.fun, r.status, r.nit, r.nfev)
    return out + (r.jac,) if lbfgs else out


def _optimize_min_parts(ml):
    op = ml.optimize
    d = _functions_d
    starts = _hw((4, 3), "opt-min:x0", -1.5, 1.5)
    Aq = _optimize_spd(3, "opt-min:Aq")
    bq = _hw((3,), "opt-min:bq", -1.0, 1.0)
    As = _hw((7, 3), "opt-min:As", -1.0, 1.0)
    bs = _hw((7,), "opt-min:bs", -1.0, 1.0)
    X = _hw((9, 3), "opt-min:X", -2.0, 2.0)
    y = (_hw((9,), "opt-min:y", 0.0, 1.0) > np.float32(0.5)).astype(np.float32)
    lb = {"maxiter": 200}
    return dict(
        rosen_lbfgs=d(*_optimize_min_info(op.minimize("rosenbrock", starts, options=lb), True)),
        rosen_nm=d(*_optimize_min_info(op.minimize("rosenbrock", starts, method="Nelder-Mead",
                                                   options={"maxiter": 300}), False)),
        quadratic=d(*_optimize_min_info(op.minimize("quadratic", starts[0], args=(Aq, bq), options=lb), True)),
        least_squares=d(*_optimize_min_info(op.minimize("least_squares", starts, args=(As, bs), options=lb), True)),
        logistic=d(*_optimize_min_info(op.minimize("logistic", starts[1], args=(X, y, 0.1), options=lb), True)),
        logistic_nm=d(*_optimize_min_info(op.minimize("logistic", starts[2], args=(X, y), method="Nelder-Mead",
                                                      options={"maxiter": 200}), False)),
        line_search=d(*_optimize_min_info(op.minimize("rosenbrock", starts[3], options={"maxls": 1, "maxiter": 50}),
                                          True)),
    )


@lane("fn-optimize-minimize")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.optimize.minimize (lane nf-lpqp, 2026-12-01): L-BFGS and Nelder-Mead over the built-in objectives,
    every solve capped at a few hundred iterations of at most 3 variables. Parts: rosen_lbfgs and rosen_nm (four
    starting points as a batch), quadratic, least_squares (a batch of starts over shared data), logistic (L2 0.1),
    logistic_nm, line_search (one trial per search: the abnormal line-search status). Sabotage arms
    coverage-optimize-min-armijo-cpu (the Armijo constant 0.5, host only) and coverage-optimize-min-centroid-gpu
    (the Nelder-Mead centroid scaled by 0.999, device only). Arms in the one body (lane cov-nf-b, 2026-12-01):
    coverage-optimize-min-lbfgs-gamma (the two-loop's initial Hessian scale halved: every L-BFGS part),
    coverage-optimize-min-nm-expansion (chi 1.5: rosen_nm, logistic_nm), coverage-optimize-obj-rosenbrock,
    -obj-quadratic, -obj-least-squares and -obj-logistic (each objective's value or gradient: its parts)."""
    return _functions_resident(ml, "minimize", lambda put: _optimize_min_parts(ml), form="scalar")


def _optimize_slsqp_parts(ml):
    """lane nf-leftovers-2: minimize(method="SLSQP") over linear constraints and bounds."""
    op = ml.optimize
    d = _functions_d
    starts = _hw((4, 3), "opt-sqp:x0", -1.0, 1.0)
    Aq = _optimize_spd(3, "opt-sqp:Aq")
    bq = _hw((3,), "opt-sqp:bq", -1.0, 1.0)
    As = _hw((7, 3), "opt-sqp:As", -1.0, 1.0)
    bs = _hw((7,), "opt-sqp:bs", -1.0, 1.0)
    G = _hw((2, 3), "opt-sqp:G", -1.0, 1.0)
    h = _hw((2,), "opt-sqp:h", -2.0, -1.0)  # G x - h >= 0 holds at x = 0: a feasible region around the origin
    eq = {"type": "eq", "A": np.ones(3, np.float32), "b": np.float32(0.5)}
    ineq = {"type": "ineq", "A": G, "b": h}
    box = [(-0.75, 0.75)] * 3
    return dict(
        quadratic=d(*_optimize_min_info(op.minimize("quadratic", starts[0], args=(Aq, bq), method="SLSQP",
                                                    constraints=[eq, ineq], bounds=box), True)),
        least_squares=d(*_optimize_min_info(op.minimize("least_squares", starts, args=(As, bs), method="SLSQP",
                                                        constraints=ineq, bounds=box), True)),
        rosen_bounds=d(*_optimize_min_info(op.minimize("rosenbrock", starts[1], method="SLSQP",
                                                       bounds=[(-0.5, 0.5)] * 3), True)),
    )


@lane("fn-optimize-minimize-slsqp")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.optimize.minimize(method="SLSQP") (lane nf-leftovers-2, 2026-12-02): the constrained method of
    optimize/slsqp_body.mojo over linear equalities, inequalities and bounds, 3 variables, at most 100 iterations.
    Parts: quadratic (an equality, two inequalities and a box), least_squares (a batch of four starts over shared
    data and constraints), rosen_bounds (bounds only). Sabotage arms coverage-optimize-slsqp-merit-cpu (the merit
    weight halved, host only) and coverage-optimize-slsqp-dual-gpu (Hildreth's clamp dropped, device only)."""
    return _functions_resident(ml, "minimize", lambda put: _optimize_slsqp_parts(ml), form="scalar")


_batch_decl(_FUNCTIONS_BATCH_NA, "fn-optimize-qp", "fn-optimize-lp-pdlp", "fn-optimize-lp-simplex",
            "fn-optimize-minimize", "fn-optimize-minimize-slsqp")
