# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The dense quadratic program of one problem by ADMM, OSQP's algorithm (Stellato et al., "OSQP: an operator
splitting solver for quadratic programs", Math. Prog. Comp. 2020; osqp 0.6 src/osqp.c, auxil.c, scaling.c,
lin_sys.c), written ONCE: the device kernel (optimize/device.mojo, one thread per problem of a batch) and the host
task (optimize/host/host.mojo, one task per chunk of problems) both call `opt_qp_problem`, so the host column and
every vendor write the same words.

    minimize 1/2 x'Px + q'x   subject to   l <= Ax <= u            (P read from its UPPER triangle, as OSQP)

THE ALGORITHM, step for step as osqp 0.6 with its defaults:
  * Ruiz equilibration of the KKT matrix [P A'; A 0] (`scaling` passes, OSQP's limit_scaling with MIN_SCALING 1e-4
    and MAX_SCALING 1e4), then the cost scaling c (the mean of P's column max-norms against ||q||_inf).
  * The rho vector: RHO_MIN for a free row, rho * 1e3 for an equality row (u - l < 1e-4), rho otherwise.
  * The reduced KKT matrix M = P + sigma I + A' diag(rho) A, factored ONCE by Cholesky (and again after an accepted
    rho update). The direct solve replaces OSQP's sparse LDL' (QDLDL): a dense factor is the batched form.
  * Each iteration: x~ = M^-1 (sigma x - q + A'(rho z - y)), z~ = A x~, the relaxation alpha, the projection of
    z on [l, u], the dual update.
  * The termination test every `check_termination` iterations and at the last one, on UNSCALED residuals
    (scaled_termination False): the primal and dual residuals against eps_abs + eps_rel * scale, then the primal and
    the dual infeasibility certificates from the last iteration's delta y and delta x, in OSQP's order.
  * The adaptive rho every `adaptive_rho_interval` iterations: rho * sqrt(normalized primal residual / normalized
    dual residual), clamped to [1e-6, 1e6], taken when it moves rho by more than `adaptive_rho_tolerance`.

THE PINNED DECISIONS (the family's hazard rows; docs/families/optimize.md):
  Q1 the schedule is fixed: the iteration count at which each test is made depends on the settings only, never on a
     clock (OSQP's adaptive_rho_interval 0 times the setup; here 0 is refused by the door, the default is 25).
  Q2 the stopping test: converged when pri_res < eps_pri AND dua_res < eps_dua (strict `<`, OSQP's), each a max-norm
     (exact in any order) of words formed by the pinned folds; a NaN residual is never below (linalg_body.mojo).
  Q3 the order of the verdicts at a check: solved, else primal infeasible, else dual infeasible (OSQP's).
  Q4 the rho update: taken when rho_est > rho * tol or rho_est < rho / tol (strict), then the factor is rebuilt.
  Q5 the Cholesky pivot: a pivot that is not > 0 stops the problem as non-convex (status -7), x and y NaN.
  Q6 the projection: v above u gives u, below l gives l, else v (a NaN stays a NaN); an infinite bound is the word
     +-1e30 (OSQP_INFTY), never scaled.
  Q7 POLISH (section 4 of the paper; a compile-time variant, so a solve without it has none of its code): a solved
     problem's rows whose multiplier outweighs their distance to a bound (z - l < -y, u - z < y, scaled words) are
     taken as equations at that bound, and the KKT system [P A_act'; A_act 0] of the equality-constrained problem is
     solved by the factor L D L' of [P + delta I, A_act'; A_act, -delta I] with 3 steps of iterative refinement
     (osqp's polish_refine_iter). delta is 2^-10, where osqp's binary64 one is 1e-6: float32 cannot hold the pivots
     of 1 / 1e-6, and three refinements take the error down by delta over the system's least singular value each. The
     refined z and y are put on the normal cone of [l, u]. The answer is taken when its two residuals are both below the
     unrefined ones, or one is and the other was below 1e-10 (osqp's rule); else the unrefined answer stands
     (status_polish -1). No active row: nothing is done (2), as osqp 1.1.
Every product is `_nd_mul` (never fused), every sum an ascending fold from +0.0 (linalg_body.mojo "THE FOLDS").
"""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_nan
from optimize.linalg_body import (
    PF, PI, opt_abs, opt_is_nan, opt_sqrt, opt_max, opt_min, opt_clamp, opt_norm_inf, opt_dot, opt_cholesky,
    opt_cholesky_solve,
)
from optimize.words import (
    QW_N, QW_M, QW_MAX_ITER, QW_CHECK, QW_SCALING, QW_ADAPT, QW_ADAPT_INTERVAL, QW_SP, QW_SQ, QW_SA, QW_SL, QW_SU,
    QF_RHO, QF_SIGMA, QF_ALPHA, QF_EPS_ABS, QF_EPS_REL, QF_EPS_PINF, QF_EPS_DINF, QF_ADAPT_TOL,
    QI_STATUS, QI_ITER, QI_OBJ, QI_PRI, QI_DUA, QI_RHO, QI_POLISH, QI_LEN,
    QP_POLISH_DONE, QP_POLISH_FAILED, QP_POLISH_NO_ACTIVE, QP_POLISH_NONE, QP_SOLVED, QP_MAX_ITER, QP_PRIMAL_INFEASIBLE, QP_DUAL_INFEASIBLE, QP_NON_CONVEX,
)

# osqp/include/constants.h and glob_opts.h, as float32 words
comptime QP_INFTY = Float32(1.0e30)
comptime QP_INFTY_TEST = Float32(1.0e26)   # OSQP_INFTY * MIN_SCALING: a bound beyond it is infinite
comptime QP_MIN_SCALING = Float32(1.0e-4)
comptime QP_MAX_SCALING = Float32(1.0e4)
comptime QP_RHO_MIN = Float32(1.0e-6)
comptime QP_RHO_MAX = Float32(1.0e6)
comptime QP_RHO_TOL = Float32(1.0e-4)
comptime QP_RHO_EQ_OVER_INEQ = Float32(1.0e3)
comptime QP_DIVISION_TOL = Float32(1.0e-30)
# Q7
comptime QP_POLISH_DELTA = Float32(0.0009765625)  # 2^-10
comptime QP_POLISH_REFINE = 3
comptime QP_POLISH_ZERO = Float32(1.0e-10)

# the scalar slots at the end of a problem's scratch
comptime QS_C = 0       # the cost scaling c
comptime QS_RHO = 1     # the current rho
comptime QS_LEN = 8


@always_inline
def opt_qp_scratch(n: Int, m: Int) -> Int:
    """Float32 words of one problem's scratch: P and M (n x n), A (m x n), six n-vectors, nine m-vectors, slots."""
    return 2 * n * n + m * n + 6 * n + 9 * m + QS_LEN


@always_inline
def opt_qp_polish_scratch(n: Int, m: Int) -> Int:
    """`opt_qp_scratch` with what POLISH holds behind it: the system's lower triangle (w x w, w = n + m), its right-hand
    side, solution and residual (w each), the active rows' sides (m), and the unrefined x, z and y (n + 2 m)."""
    var w = n + m
    return opt_qp_scratch(n, m) + w * w + 3 * w + n + 3 * m


struct QpLayout(ImplicitlyCopyable, Movable):
    """Offsets of one problem's scratch (Float32 words)."""
    var p: Int
    var a: Int
    var mm: Int
    var q: Int
    var d: Int
    var x: Int
    var xt: Int
    var dx: Int
    var wn: Int
    var l: Int
    var u: Int
    var e: Int
    var rho: Int
    var z: Int
    var y: Int
    var zt: Int
    var dy: Int
    var wm: Int
    var s: Int

    @always_inline
    def __init__(out self, n: Int, m: Int):
        self.p = 0
        self.a = n * n
        self.mm = n * n + m * n
        self.q = 2 * n * n + m * n
        self.d = self.q + n
        self.x = self.d + n
        self.xt = self.x + n
        self.dx = self.xt + n
        self.wn = self.dx + n
        self.l = self.wn + n
        self.u = self.l + m
        self.e = self.u + m
        self.rho = self.e + m
        self.z = self.rho + m
        self.y = self.z + m
        self.zt = self.y + m
        self.dy = self.zt + m
        self.wm = self.dy + m
        self.s = self.wm + m


@always_inline
def _limit_scaling(v: Float32) -> Float32:
    """osqp scaling.c limit_scaling: below MIN_SCALING it is 1, above MAX_SCALING it is MAX_SCALING."""
    if v < QP_MIN_SCALING:
        return Float32(1)
    if v > QP_MAX_SCALING:
        return QP_MAX_SCALING
    return v


@always_inline
def _is_finite_bound(v: Float32) -> Bool:
    return opt_abs(v) < QP_INFTY_TEST


@always_inline
def _qp_scale(ws: PF, n: Int, m: Int, lay: QpLayout, passes: Int):
    """osqp scaling.c scale_data: `passes` Ruiz passes over [P A'; A 0] with the cost scaling, then l and u by E."""
    var Ps = ws.unsafe_offset(lay.p)
    var As = ws.unsafe_offset(lay.a)
    var q = ws.unsafe_offset(lay.q)
    var D = ws.unsafe_offset(lay.d)
    var E = ws.unsafe_offset(lay.e)
    var Dt = ws.unsafe_offset(lay.wn)
    var Et = ws.unsafe_offset(lay.wm)
    for j in range(n):  # small-loop(over the variables)
        D[unsafe_offset=j] = Float32(1)
    for i in range(m):  # small-loop(over the rows)
        E[unsafe_offset=i] = Float32(1)
    var c = Float32(1)
    for _ in range(passes):  # small-loop(over the scaling passes, a setting)
        # the KKT column norms: column j of [P; A], row i of A
        for j in range(n):  # small-loop(over the variables)
            var nrm = Float32(0)
            for k in range(n):  # small-loop(over P's column)
                nrm = opt_max(nrm, opt_abs(Ps[unsafe_offset=k * n + j]))
            for i in range(m):  # small-loop(over A's column)
                nrm = opt_max(nrm, opt_abs(As[unsafe_offset=i * n + j]))
            Dt[unsafe_offset=j] = _nd_div(Float32(1), opt_sqrt(_limit_scaling(nrm)))
        for i in range(m):  # small-loop(over the rows)
            var nrm = Float32(0)
            for j in range(n):  # small-loop(over A's row)
                nrm = opt_max(nrm, opt_abs(As[unsafe_offset=i * n + j]))
            Et[unsafe_offset=i] = _nd_div(Float32(1), opt_sqrt(_limit_scaling(nrm)))
        for j in range(n):  # small-loop(over P's rows)
            for k in range(n):  # small-loop(over P's columns)
                Ps[unsafe_offset=j * n + k] = _nd_mul(_nd_mul(Dt[unsafe_offset=j], Ps[unsafe_offset=j * n + k]), Dt[unsafe_offset=k])
        for i in range(m):  # small-loop(over A's rows)
            for j in range(n):  # small-loop(over A's columns)
                As[unsafe_offset=i * n + j] = _nd_mul(_nd_mul(Et[unsafe_offset=i], As[unsafe_offset=i * n + j]), Dt[unsafe_offset=j])
        for j in range(n):  # small-loop(over the variables)
            D[unsafe_offset=j] = _nd_mul(D[unsafe_offset=j], Dt[unsafe_offset=j])
            q[unsafe_offset=j] = _nd_mul(Dt[unsafe_offset=j], q[unsafe_offset=j])
        for i in range(m):  # small-loop(over the rows)
            E[unsafe_offset=i] = _nd_mul(E[unsafe_offset=i], Et[unsafe_offset=i])
        # the cost scaling: the mean of P's column max-norms (ascending sum, then one division), against ||q||_inf
        var mean = Float32(0)
        for j in range(n):  # small-loop(over P's columns)
            var nrm = Float32(0)
            for k in range(n):  # small-loop(over P's column)
                nrm = opt_max(nrm, opt_abs(Ps[unsafe_offset=k * n + j]))
            mean = _nd_add(mean, nrm)
        mean = _nd_div(mean, Float32(n))
        var ct = _limit_scaling(opt_max(mean, opt_norm_inf(q, n)))
        ct = _nd_div(Float32(1), ct)
        for j in range(n * n):  # small-loop(over P's words)
            Ps[unsafe_offset=j] = _nd_mul(ct, Ps[unsafe_offset=j])
        for j in range(n):  # small-loop(over q)
            q[unsafe_offset=j] = _nd_mul(ct, q[unsafe_offset=j])
        c = _nd_mul(c, ct)
    var l = ws.unsafe_offset(lay.l)
    var u = ws.unsafe_offset(lay.u)
    for i in range(m):  # small-loop(over the rows): an infinite bound keeps its word (Q6)
        if _is_finite_bound(l[unsafe_offset=i]):
            l[unsafe_offset=i] = _nd_mul(E[unsafe_offset=i], l[unsafe_offset=i])
        if _is_finite_bound(u[unsafe_offset=i]):
            u[unsafe_offset=i] = _nd_mul(E[unsafe_offset=i], u[unsafe_offset=i])
    ws[unsafe_offset=lay.s + QS_C] = c


@always_inline
def _qp_rho_vec(ws: PF, m: Int, lay: QpLayout, rho: Float32):
    """osqp auxil.c set_rho_vec: RHO_MIN for a free row, rho * 1e3 for an equality row, else rho."""
    var l = ws.unsafe_offset(lay.l)
    var u = ws.unsafe_offset(lay.u)
    var rv = ws.unsafe_offset(lay.rho)
    for i in range(m):  # small-loop(over the rows)
        if l[unsafe_offset=i] < -QP_INFTY_TEST and u[unsafe_offset=i] > QP_INFTY_TEST:
            rv[unsafe_offset=i] = QP_RHO_MIN
        elif _nd_sub(u[unsafe_offset=i], l[unsafe_offset=i]) < QP_RHO_TOL:
            rv[unsafe_offset=i] = _nd_mul(QP_RHO_EQ_OVER_INEQ, rho)
        else:
            rv[unsafe_offset=i] = rho
    ws[unsafe_offset=lay.s + QS_RHO] = rho


@always_inline
def _qp_factor(ws: PF, n: Int, m: Int, lay: QpLayout, sigma: Float32) -> Bool:
    """M = P + sigma I + A' diag(rho) A (lower triangle: entry (j, k), k <= j, the fold over the rows ascending),
    then its Cholesky factor in place. False when a pivot is not positive (Q5)."""
    var Ps = ws.unsafe_offset(lay.p)
    var As = ws.unsafe_offset(lay.a)
    var rv = ws.unsafe_offset(lay.rho)
    var M = ws.unsafe_offset(lay.mm)
    var col = ws.unsafe_offset(lay.wm)  # (every reader of wm writes it first)
    for j in range(n):  # small-loop(over M's rows)
        for i in range(m):  # small-loop(over A's rows): column j times rho, once for the whole row of M
            col[unsafe_offset=i] = _nd_mul(As[unsafe_offset=i * n + j], rv[unsafe_offset=i])
        for k in range(j + 1):  # small-loop(over the lower triangle of row j)
            var acc = Float32(0)
            for i in range(m):  # small-loop(over A's rows, ascending)
                acc = _nd_add(acc, _nd_mul(col[unsafe_offset=i], As[unsafe_offset=i * n + k]))
            var v = _nd_add(Ps[unsafe_offset=j * n + k], acc)
            if j == k:
                v = _nd_add(v, sigma)
            M[unsafe_offset=j * n + k] = v
    return opt_cholesky(M, n)


struct QpResiduals(ImplicitlyCopyable, Movable):
    """The residuals of one check (unscaled, as OSQP reports them) and the scaled norms the rho estimate reads."""
    var pri: Float32
    var dua: Float32
    var eps_pri: Float32
    var eps_dua: Float32
    var s_pri_norm: Float32   # max(||z||, ||Ax||), scaled
    var s_dua_norm: Float32   # max(||q||, ||A'y||, ||Px||), scaled

    @always_inline
    def __init__(out self):
        self.pri = Float32(0)
        self.dua = Float32(0)
        self.eps_pri = Float32(0)
        self.eps_dua = Float32(0)
        self.s_pri_norm = Float32(0)
        self.s_dua_norm = Float32(0)


@always_inline
def _qp_residuals(ws: PF, n: Int, m: Int, lay: QpLayout, eps_abs: Float32, eps_rel: Float32) -> QpResiduals:
    """osqp auxil.c compute_pri_res / compute_dua_res / compute_pri_tol / compute_dua_tol (scaled_termination
    False). Uses wm (Ax), wn (Px) and zt (A'y over the n words it needs: zt has m >= 0 words, so A'y goes to xt)."""
    var r = QpResiduals()
    var Ps = ws.unsafe_offset(lay.p)
    var As = ws.unsafe_offset(lay.a)
    var q = ws.unsafe_offset(lay.q)
    var D = ws.unsafe_offset(lay.d)
    var E = ws.unsafe_offset(lay.e)
    var x = ws.unsafe_offset(lay.x)
    var z = ws.unsafe_offset(lay.z)
    var y = ws.unsafe_offset(lay.y)
    var Ax = ws.unsafe_offset(lay.wm)
    var Px = ws.unsafe_offset(lay.wn)
    var Aty = ws.unsafe_offset(lay.xt)
    var c = ws[unsafe_offset=lay.s + QS_C]
    for i in range(m):  # small-loop(over the rows)
        Ax[unsafe_offset=i] = opt_dot(As.unsafe_offset(i * n), x, n)
    var pri = Float32(0)
    var nax = Float32(0)
    var nz = Float32(0)
    var sax = Float32(0)
    var sz = Float32(0)
    for i in range(m):  # small-loop(over the rows): max-norms, exact in any order
        var ax_u = _nd_div(Ax[unsafe_offset=i], E[unsafe_offset=i])
        var z_u = _nd_div(z[unsafe_offset=i], E[unsafe_offset=i])
        pri = opt_max(pri, opt_abs(_nd_sub(ax_u, z_u)))
        nax = opt_max(nax, opt_abs(ax_u))
        nz = opt_max(nz, opt_abs(z_u))
        sax = opt_max(sax, opt_abs(Ax[unsafe_offset=i]))
        sz = opt_max(sz, opt_abs(z[unsafe_offset=i]))
        if opt_is_nan(Ax[unsafe_offset=i]) or opt_is_nan(z[unsafe_offset=i]):
            pri = _nd_nan()
    for j in range(n):  # small-loop(over the variables)
        Px[unsafe_offset=j] = opt_dot(Ps.unsafe_offset(j * n), x, n)
    for j in range(n):  # small-loop(over the variables): column j of A against y, ascending over the rows
        var acc = Float32(0)
        for i in range(m):  # small-loop(over the rows)
            acc = _nd_add(acc, _nd_mul(As[unsafe_offset=i * n + j], y[unsafe_offset=i]))
        Aty[unsafe_offset=j] = acc
    var dua = Float32(0)
    var npx = Float32(0)
    var naty = Float32(0)
    var nq = Float32(0)
    var spx = Float32(0)
    var saty = Float32(0)
    var sq = Float32(0)
    for j in range(n):  # small-loop(over the variables)
        var cd = _nd_mul(c, D[unsafe_offset=j])
        var g = _nd_add(_nd_add(Px[unsafe_offset=j], q[unsafe_offset=j]), Aty[unsafe_offset=j])
        dua = opt_max(dua, opt_abs(_nd_div(g, cd)))
        npx = opt_max(npx, opt_abs(_nd_div(Px[unsafe_offset=j], cd)))
        naty = opt_max(naty, opt_abs(_nd_div(Aty[unsafe_offset=j], cd)))
        nq = opt_max(nq, opt_abs(_nd_div(q[unsafe_offset=j], cd)))
        spx = opt_max(spx, opt_abs(Px[unsafe_offset=j]))
        saty = opt_max(saty, opt_abs(Aty[unsafe_offset=j]))
        sq = opt_max(sq, opt_abs(q[unsafe_offset=j]))
        if opt_is_nan(g):
            dua = _nd_nan()
    r.pri = pri
    r.dua = dua
    r.eps_pri = _nd_add(eps_abs, _nd_mul(eps_rel, opt_max(nax, nz)))
    r.eps_dua = _nd_add(eps_abs, _nd_mul(eps_rel, opt_max(opt_max(npx, naty), nq)))
    r.s_pri_norm = opt_max(sz, sax)
    r.s_dua_norm = opt_max(opt_max(sq, saty), spx)
    return r


@always_inline
def _qp_primal_infeasible(ws: PF, n: Int, m: Int, lay: QpLayout, eps: Float32) -> Bool:
    """osqp auxil.c is_primal_infeasible on the last delta y, projected on the normal cone of the infinite bounds."""
    var As = ws.unsafe_offset(lay.a)
    var D = ws.unsafe_offset(lay.d)
    var E = ws.unsafe_offset(lay.e)
    var l = ws.unsafe_offset(lay.l)
    var u = ws.unsafe_offset(lay.u)
    var dy = ws.unsafe_offset(lay.dy)
    var dyp = ws.unsafe_offset(lay.wm)
    var Atdy = ws.unsafe_offset(lay.xt)
    var norm_dy = Float32(0)
    for i in range(m):  # small-loop(over the rows)
        var v = dy[unsafe_offset=i]
        if not _is_finite_bound(u[unsafe_offset=i]):
            v = opt_min(v, Float32(0))
        if not _is_finite_bound(l[unsafe_offset=i]):
            v = opt_max(v, Float32(0))
        dyp[unsafe_offset=i] = v
        norm_dy = opt_max(norm_dy, opt_abs(_nd_mul(E[unsafe_offset=i], v)))
    if not (norm_dy > eps):
        return False
    # u' max(dy, 0) and l' min(dy, 0), each folded ascending, then added (an infinite bound meets a zero component)
    var up = Float32(0)
    var lo = Float32(0)
    for i in range(m):  # small-loop(over the rows)
        var v = dyp[unsafe_offset=i]
        if v > Float32(0):
            up = _nd_add(up, _nd_mul(u[unsafe_offset=i], v))
        if v < Float32(0):
            lo = _nd_add(lo, _nd_mul(l[unsafe_offset=i], v))
    var bound = _nd_mul(eps, norm_dy)
    if not (_nd_add(up, lo) < bound):
        return False
    for j in range(n):  # small-loop(over the variables)
        var acc = Float32(0)
        for i in range(m):  # small-loop(over the rows)
            acc = _nd_add(acc, _nd_mul(As[unsafe_offset=i * n + j], dyp[unsafe_offset=i]))
        Atdy[unsafe_offset=j] = _nd_div(acc, D[unsafe_offset=j])
    return opt_norm_inf(Atdy, n) < bound


@always_inline
def _qp_dual_infeasible(ws: PF, n: Int, m: Int, lay: QpLayout, eps: Float32) -> Bool:
    """osqp auxil.c is_dual_infeasible on the last delta x."""
    var Ps = ws.unsafe_offset(lay.p)
    var As = ws.unsafe_offset(lay.a)
    var q = ws.unsafe_offset(lay.q)
    var D = ws.unsafe_offset(lay.d)
    var E = ws.unsafe_offset(lay.e)
    var l = ws.unsafe_offset(lay.l)
    var u = ws.unsafe_offset(lay.u)
    var dx = ws.unsafe_offset(lay.dx)
    var Pdx = ws.unsafe_offset(lay.wn)
    var Adx = ws.unsafe_offset(lay.zt)
    var c = ws[unsafe_offset=lay.s + QS_C]
    var norm_dx = Float32(0)
    for j in range(n):  # small-loop(over the variables)
        norm_dx = opt_max(norm_dx, opt_abs(_nd_mul(D[unsafe_offset=j], dx[unsafe_offset=j])))
    if not (norm_dx > eps):
        return False
    var bound = _nd_mul(eps, norm_dx)
    var cbound = _nd_mul(c, bound)
    if not (opt_dot(q, dx, n) < -cbound):
        return False
    for j in range(n):  # small-loop(over the variables)
        Pdx[unsafe_offset=j] = _nd_div(opt_dot(Ps.unsafe_offset(j * n), dx, n), D[unsafe_offset=j])
    if not (opt_norm_inf(Pdx, n) < cbound):
        return False
    for i in range(m):  # small-loop(over the rows)
        var v = _nd_div(opt_dot(As.unsafe_offset(i * n), dx, n), E[unsafe_offset=i])
        Adx[unsafe_offset=i] = v
        if _is_finite_bound(u[unsafe_offset=i]) and v > bound:
            return False
        if _is_finite_bound(l[unsafe_offset=i]) and v < -bound:
            return False
    return True


@always_inline
def _qp_original_objective(P: PF, q: PF, x: PF, n: Int) -> Float32:
    """1/2 x'Px + q'x on the caller's data (P read from its upper triangle), every fold ascending: row j of the
    symmetric P against x, then x_j times it, then the half, then q'x."""
    var quad = Float32(0)
    for j in range(n):  # small-loop(over the rows of P)
        var acc = Float32(0)
        for k in range(n):  # small-loop(over row j of the symmetric P)
            var pjk = P[unsafe_offset=j * n + k] if j <= k else P[unsafe_offset=k * n + j]
            acc = _nd_add(acc, _nd_mul(pjk, x[unsafe_offset=k]))
        quad = _nd_add(quad, _nd_mul(x[unsafe_offset=j], acc))
    return _nd_add(_nd_mul(Float32(0.5), quad), opt_dot(q, x, n))


@always_inline
def _qp_ldl(K: PF, w: Int, n: Int) -> Bool:
    """In place: the lower triangle of a quasidefinite w x w matrix becomes L (unit diagonal, not held) and D on the
    diagonal. False where a pivot has not the sign its block has (positive for the first n, negative after them)."""
    for j in range(w):  # small-loop(over the columns)
        var d = K[unsafe_offset=j * w + j]
        for k in range(j):  # small-loop(over the columns before it, ascending)
            var ljk = K[unsafe_offset=j * w + k]
            d = _nd_sub(d, _nd_mul(_nd_mul(ljk, K[unsafe_offset=k * w + k]), ljk))
        if not (d > Float32(0) if j < n else d < Float32(0)):
            return False
        K[unsafe_offset=j * w + j] = d
        for i in range(j + 1, w):  # small-loop(over the rows below)
            var v = K[unsafe_offset=i * w + j]
            for k in range(j):  # small-loop(over the columns before it, ascending)
                v = _nd_sub(v, _nd_mul(_nd_mul(K[unsafe_offset=i * w + k], K[unsafe_offset=k * w + k]), K[unsafe_offset=j * w + k]))
            K[unsafe_offset=i * w + j] = _nd_div(v, d)
    return True


@always_inline
def _qp_ldl_solve(K: PF, w: Int, v: PF):
    """In place: v <- (L D L')^-1 v."""
    for i in range(w):  # small-loop(over the rows, forward)
        var acc = v[unsafe_offset=i]
        for k in range(i):  # small-loop(over the solved words, ascending)
            acc = _nd_sub(acc, _nd_mul(K[unsafe_offset=i * w + k], v[unsafe_offset=k]))
        v[unsafe_offset=i] = acc
    for i in range(w):  # small-loop(over the pivots)
        v[unsafe_offset=i] = _nd_div(v[unsafe_offset=i], K[unsafe_offset=i * w + i])
    for back in range(w):  # small-loop(over the rows, the last first)
        var i = w - 1 - back
        var acc = v[unsafe_offset=i]
        for k in range(i + 1, w):  # small-loop(over the solved words, ascending)
            acc = _nd_sub(acc, _nd_mul(K[unsafe_offset=k * w + i], v[unsafe_offset=k]))
        v[unsafe_offset=i] = acc


def _qp_polish(ws: PF, extra: PF, n: Int, m: Int, lay: QpLayout, eps_abs: Float32, eps_rel: Float32,
               mut res: QpResiduals) -> Int:
    """Q7 on the solved problem in `ws`: x, z, y and `res` become the refined ones, or stay; status_polish."""
    var Ps = ws.unsafe_offset(lay.p)
    var As = ws.unsafe_offset(lay.a)
    var q = ws.unsafe_offset(lay.q)
    var l = ws.unsafe_offset(lay.l)
    var u = ws.unsafe_offset(lay.u)
    var x = ws.unsafe_offset(lay.x)
    var z = ws.unsafe_offset(lay.z)
    var y = ws.unsafe_offset(lay.y)
    var most = n + m
    var K = extra
    var rhs = K.unsafe_offset(most * most)
    var sol = rhs.unsafe_offset(most)
    var r = sol.unsafe_offset(most)
    var side = r.unsafe_offset(most)
    var kept = side.unsafe_offset(m)
    var count = 0
    for i in range(m):  # small-loop(over the rows): the active ones, -1 at the lower bound, 1 at the upper one
        side[unsafe_offset=i] = Float32(0)
        if _nd_sub(z[unsafe_offset=i], l[unsafe_offset=i]) < -y[unsafe_offset=i]:
            side[unsafe_offset=i] = Float32(-1)
            count += 1
        elif _nd_sub(u[unsafe_offset=i], z[unsafe_offset=i]) < y[unsafe_offset=i]:
            side[unsafe_offset=i] = Float32(1)
            count += 1
    if count == 0:
        return QP_POLISH_NO_ACTIVE
    var w = n + count
    for j in range(n):  # small-loop(over the variables)
        for k in range(j + 1):  # small-loop(over the lower triangle of row j)
            K[unsafe_offset=j * w + k] = Ps[unsafe_offset=j * n + k]
        K[unsafe_offset=j * w + j] = _nd_add(K[unsafe_offset=j * w + j], QP_POLISH_DELTA)
        rhs[unsafe_offset=j] = -q[unsafe_offset=j]
    var at = n
    for i in range(m):  # small-loop(over the rows)
        if side[unsafe_offset=i] == Float32(0):
            continue
        for k in range(n):  # small-loop(over one row of A)
            K[unsafe_offset=at * w + k] = As[unsafe_offset=i * n + k]
        for k in range(n, at):  # small-loop(over the lower block's row)
            K[unsafe_offset=at * w + k] = Float32(0)
        K[unsafe_offset=at * w + at] = -QP_POLISH_DELTA
        rhs[unsafe_offset=at] = l[unsafe_offset=i] if side[unsafe_offset=i] < Float32(0) else u[unsafe_offset=i]
        at += 1
    if not _qp_ldl(K, w, n):
        return QP_POLISH_FAILED
    for t in range(w):  # small-loop(over the unknowns)
        sol[unsafe_offset=t] = rhs[unsafe_offset=t]
    _qp_ldl_solve(K, w, sol)
    for _ in range(QP_POLISH_REFINE):  # small-loop(over the refinements): r = rhs - [P A'; A 0] sol
        for j in range(n):  # small-loop(over the variables)
            var acc = opt_dot(Ps.unsafe_offset(j * n), sol, n)
            at = n
            for i in range(m):  # small-loop(over the active rows, ascending)
                if side[unsafe_offset=i] != Float32(0):
                    acc = _nd_add(acc, _nd_mul(As[unsafe_offset=i * n + j], sol[unsafe_offset=at]))
                    at += 1
            r[unsafe_offset=j] = _nd_sub(rhs[unsafe_offset=j], acc)
        at = n
        for i in range(m):  # small-loop(over the active rows)
            if side[unsafe_offset=i] != Float32(0):
                r[unsafe_offset=at] = _nd_sub(rhs[unsafe_offset=at], opt_dot(As.unsafe_offset(i * n), sol, n))
                at += 1
        _qp_ldl_solve(K, w, r)
        for t in range(w):  # small-loop(over the unknowns)
            sol[unsafe_offset=t] = _nd_add(sol[unsafe_offset=t], r[unsafe_offset=t])
    for j in range(n):  # small-loop(over the variables)
        kept[unsafe_offset=j] = x[unsafe_offset=j]
        x[unsafe_offset=j] = sol[unsafe_offset=j]
    at = n
    for i in range(m):  # small-loop(over the rows): A x and the multipliers, on the normal cone of [l, u]
        kept[unsafe_offset=n + i] = z[unsafe_offset=i]
        kept[unsafe_offset=n + m + i] = y[unsafe_offset=i]
        var v = Float32(0)
        if side[unsafe_offset=i] != Float32(0):
            v = sol[unsafe_offset=at]
            at += 1
        var ax = opt_dot(As.unsafe_offset(i * n), x, n)
        var on = opt_clamp(_nd_add(ax, v), l[unsafe_offset=i], u[unsafe_offset=i])
        z[unsafe_offset=i] = on
        y[unsafe_offset=i] = _nd_add(_nd_sub(ax, on), v)
    var after = _qp_residuals(ws, n, m, lay, eps_abs, eps_rel)
    if (after.pri < res.pri and after.dua < res.dua) or (after.pri < res.pri and res.dua < QP_POLISH_ZERO) or (
            after.dua < res.dua and res.pri < QP_POLISH_ZERO):
        res = after
        return QP_POLISH_DONE
    for j in range(n):  # small-loop(over the variables)
        x[unsafe_offset=j] = kept[unsafe_offset=j]
    for i in range(m):  # small-loop(over the rows)
        z[unsafe_offset=i] = kept[unsafe_offset=n + i]
        y[unsafe_offset=i] = kept[unsafe_offset=n + m + i]
    return QP_POLISH_FAILED


@always_inline
def opt_qp_problem[POLISH: Bool = False](b: Int, P: PF, q: PF, A: PF, l: PF, u: PF, xo: PF, yo: PF, info: PF, pi: PI,
                                         pf: PF, ws: PF):
    """Problem `b` of the batch: its inputs at b times each stride (optimize/words.mojo), its scratch at `ws`
    (`opt_qp_scratch` words, this problem's alone; POLISH, Q7: `opt_qp_polish_scratch`), its outputs x_out[b], y_out[b]
    and info[b]."""
    var n = Int(pi[unsafe_offset=QW_N])
    var m = Int(pi[unsafe_offset=QW_M])
    var max_iter = Int(pi[unsafe_offset=QW_MAX_ITER])
    var check = Int(pi[unsafe_offset=QW_CHECK])
    var scaling = Int(pi[unsafe_offset=QW_SCALING])
    var adapt = Int(pi[unsafe_offset=QW_ADAPT]) != 0
    var interval = Int(pi[unsafe_offset=QW_ADAPT_INTERVAL])
    var rho = pf[unsafe_offset=QF_RHO]
    var sigma = pf[unsafe_offset=QF_SIGMA]
    var alpha = pf[unsafe_offset=QF_ALPHA]
    var om = _nd_sub(Float32(1), alpha)
    var eps_abs = pf[unsafe_offset=QF_EPS_ABS]
    var eps_rel = pf[unsafe_offset=QF_EPS_REL]
    var eps_pinf = pf[unsafe_offset=QF_EPS_PINF]
    var eps_dinf = pf[unsafe_offset=QF_EPS_DINF]
    var tol = pf[unsafe_offset=QF_ADAPT_TOL]
    var Pb = P.unsafe_offset(b * Int(pi[unsafe_offset=QW_SP]))
    var qb = q.unsafe_offset(b * Int(pi[unsafe_offset=QW_SQ]))
    var Ab = A.unsafe_offset(b * Int(pi[unsafe_offset=QW_SA]))
    var lb = l.unsafe_offset(b * Int(pi[unsafe_offset=QW_SL]))
    var ub = u.unsafe_offset(b * Int(pi[unsafe_offset=QW_SU]))
    var xb = xo.unsafe_offset(b * n)
    var yb = yo.unsafe_offset(b * m)
    var ib = info.unsafe_offset(b * QI_LEN)
    var lay = QpLayout(n, m)
    # the problem's data into its scratch: P symmetric from its upper triangle, the bounds clamped to +-OSQP_INFTY
    var Ps = ws.unsafe_offset(lay.p)
    for j in range(n):  # small-loop(over P's rows)
        for k in range(n):  # small-loop(over P's columns)
            Ps[unsafe_offset=j * n + k] = Pb[unsafe_offset=j * n + k] if j <= k else Pb[unsafe_offset=k * n + j]
    var As = ws.unsafe_offset(lay.a)
    for t in range(m * n):  # small-loop(over A's words)
        As[unsafe_offset=t] = Ab[unsafe_offset=t]
    var qs = ws.unsafe_offset(lay.q)
    for j in range(n):  # small-loop(over q)
        qs[unsafe_offset=j] = qb[unsafe_offset=j]
    var ls = ws.unsafe_offset(lay.l)
    var us = ws.unsafe_offset(lay.u)
    for i in range(m):  # small-loop(over the bounds)
        ls[unsafe_offset=i] = opt_max(lb[unsafe_offset=i], -QP_INFTY)
        us[unsafe_offset=i] = opt_min(ub[unsafe_offset=i], QP_INFTY)
    if scaling > 0:
        _qp_scale(ws, n, m, lay, scaling)
    else:
        for j in range(n):  # small-loop(over the variables)
            ws[unsafe_offset=lay.d + j] = Float32(1)
        for i in range(m):  # small-loop(over the rows)
            ws[unsafe_offset=lay.e + i] = Float32(1)
        ws[unsafe_offset=lay.s + QS_C] = Float32(1)
    _qp_rho_vec(ws, m, lay, rho)
    var status = 0
    var iters = 0
    var res = QpResiduals()
    if not _qp_factor(ws, n, m, lay, sigma):
        status = QP_NON_CONVEX
    var x = ws.unsafe_offset(lay.x)
    var xt = ws.unsafe_offset(lay.xt)
    var dx = ws.unsafe_offset(lay.dx)
    var z = ws.unsafe_offset(lay.z)
    var y = ws.unsafe_offset(lay.y)
    var zt = ws.unsafe_offset(lay.zt)
    var dy = ws.unsafe_offset(lay.dy)
    var rv = ws.unsafe_offset(lay.rho)
    var wm = ws.unsafe_offset(lay.wm)
    var M = ws.unsafe_offset(lay.mm)
    for j in range(n):  # small-loop(over the variables): the cold start
        x[unsafe_offset=j] = Float32(0)
        dx[unsafe_offset=j] = Float32(0)
    for i in range(m):  # small-loop(over the rows)
        z[unsafe_offset=i] = Float32(0)
        y[unsafe_offset=i] = Float32(0)
        dy[unsafe_offset=i] = Float32(0)
    var k = 0
    while status == 0 and k < max_iter:  # small-loop(over the ADMM iterations, at most max_iter: a setting)
        k += 1
        # x~ = M^-1 (sigma x - q + A'(rho z - y))
        for i in range(m):  # small-loop(over the rows)
            wm[unsafe_offset=i] = _nd_sub(_nd_mul(rv[unsafe_offset=i], z[unsafe_offset=i]), y[unsafe_offset=i])
        for j in range(n):  # small-loop(over the variables)
            var acc = Float32(0)
            for i in range(m):  # small-loop(over the rows, ascending)
                acc = _nd_add(acc, _nd_mul(As[unsafe_offset=i * n + j], wm[unsafe_offset=i]))
            xt[unsafe_offset=j] = _nd_add(_nd_sub(_nd_mul(sigma, x[unsafe_offset=j]), qs[unsafe_offset=j]), acc)
        opt_cholesky_solve(M, n, xt)
        for i in range(m):  # small-loop(over the rows)
            zt[unsafe_offset=i] = opt_dot(As.unsafe_offset(i * n), xt, n)
        for j in range(n):  # small-loop(over the variables): the relaxed x and its step
            var xn = _nd_add(_nd_mul(alpha, xt[unsafe_offset=j]), _nd_mul(om, x[unsafe_offset=j]))
            dx[unsafe_offset=j] = _nd_sub(xn, x[unsafe_offset=j])
            x[unsafe_offset=j] = xn
        for i in range(m):  # small-loop(over the rows): the projection (Q6) and the dual step
            var zr = _nd_add(_nd_mul(alpha, zt[unsafe_offset=i]), _nd_mul(om, z[unsafe_offset=i]))
            var zn = opt_clamp(_nd_add(zr, _nd_div(y[unsafe_offset=i], rv[unsafe_offset=i])), ls[unsafe_offset=i], us[unsafe_offset=i])
            var d = _nd_mul(rv[unsafe_offset=i], _nd_sub(zr, zn))
            dy[unsafe_offset=i] = d
            y[unsafe_offset=i] = _nd_add(y[unsafe_offset=i], d)
            z[unsafe_offset=i] = zn
        var at_check = (check > 0 and k % check == 0) or k == max_iter
        var at_adapt = adapt and interval > 0 and k % interval == 0
        if at_check or at_adapt:
            res = _qp_residuals(ws, n, m, lay, eps_abs, eps_rel)
        if at_check:
            # Q2, Q3: solved, else primal infeasible, else dual infeasible
            var pri_ok = res.pri < res.eps_pri
            var dua_ok = res.dua < res.eps_dua
            var pinf = False
            var dinf = False
            if not pri_ok:
                pinf = _qp_primal_infeasible(ws, n, m, lay, eps_pinf)
            if not dua_ok:
                dinf = _qp_dual_infeasible(ws, n, m, lay, eps_dinf)
            if pri_ok and dua_ok:
                status = QP_SOLVED
            elif pinf:
                status = QP_PRIMAL_INFEASIBLE
            elif dinf:
                status = QP_DUAL_INFEASIBLE
        if status == 0 and at_adapt:
            # Q4: osqp auxil.c compute_rho_estimate and adapt_rho
            var pn = _nd_div(res.pri, _nd_add(res.s_pri_norm, QP_DIVISION_TOL))
            var dn = _nd_div(res.dua, _nd_add(res.s_dua_norm, QP_DIVISION_TOL))
            var est = _nd_mul(rho, opt_sqrt(_nd_div(pn, _nd_add(dn, QP_DIVISION_TOL))))
            est = opt_min(opt_max(est, QP_RHO_MIN), QP_RHO_MAX)
            if est > _nd_mul(rho, tol) or est < _nd_div(rho, tol):
                rho = est
                _qp_rho_vec(ws, m, lay, rho)
                if not _qp_factor(ws, n, m, lay, sigma):
                    status = QP_NON_CONVEX
    iters = k
    if status == 0:
        status = QP_MAX_ITER
    var polished = QP_POLISH_NONE
    comptime if POLISH:
        if status == QP_SOLVED:
            polished = _qp_polish(ws, ws.unsafe_offset(opt_qp_scratch(n, m)), n, m, lay, eps_abs, eps_rel, res)
    var D = ws.unsafe_offset(lay.d)
    var E = ws.unsafe_offset(lay.e)
    var c = ws[unsafe_offset=lay.s + QS_C]
    var nan = _nd_nan()
    if status == QP_SOLVED or status == QP_MAX_ITER:
        for j in range(n):  # small-loop(over the variables): x = D x
            xb[unsafe_offset=j] = _nd_mul(D[unsafe_offset=j], x[unsafe_offset=j])
        for i in range(m):  # small-loop(over the rows): y = E y / c
            yb[unsafe_offset=i] = _nd_div(_nd_mul(E[unsafe_offset=i], y[unsafe_offset=i]), c)
        ib[unsafe_offset=QI_OBJ] = _qp_original_objective(Pb, qb, xb, n)
    else:
        for j in range(n):  # small-loop(over the variables)
            xb[unsafe_offset=j] = nan
        for i in range(m):  # small-loop(over the rows)
            yb[unsafe_offset=i] = nan
        # osqp auxil.c check_termination: a primal infeasible problem's obj_val is OSQP_INFTY, a dual infeasible one's
        # -OSQP_INFTY; only a non-convex stop (osqp's OSQP_NAN) leaves it NaN. It was NaN for every unsolved status
        ib[unsafe_offset=QI_OBJ] = QP_INFTY if status == QP_PRIMAL_INFEASIBLE else (
            -QP_INFTY if status == QP_DUAL_INFEASIBLE else nan)
    ib[unsafe_offset=QI_STATUS] = Float32(status)
    ib[unsafe_offset=QI_ITER] = Float32(iters)
    ib[unsafe_offset=QI_PRI] = res.pri if iters > 0 else nan
    ib[unsafe_offset=QI_DUA] = res.dua if iters > 0 else nan
    ib[unsafe_offset=QI_RHO] = rho
    ib[unsafe_offset=QI_POLISH] = Float32(polished)
