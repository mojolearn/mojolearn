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
    QI_STATUS, QI_ITER, QI_OBJ, QI_PRI, QI_DUA, QI_RHO, QI_LEN,
    QP_SOLVED, QP_MAX_ITER, QP_PRIMAL_INFEASIBLE, QP_DUAL_INFEASIBLE, QP_NON_CONVEX,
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

# the scalar slots at the end of a problem's scratch
comptime QS_C = 0       # the cost scaling c
comptime QS_RHO = 1     # the current rho
comptime QS_LEN = 8


@always_inline
def opt_qp_scratch(n: Int, m: Int) -> Int:
    """Float32 words of one problem's scratch: P and M (n x n), A (m x n), six n-vectors, nine m-vectors, slots."""
    return 2 * n * n + m * n + 6 * n + 9 * m + QS_LEN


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
    var Ps = ws + lay.p
    var As = ws + lay.a
    var q = ws + lay.q
    var D = ws + lay.d
    var E = ws + lay.e
    var Dt = ws + lay.wn
    var Et = ws + lay.wm
    for j in range(n):  # small-loop(over the variables)
        D[j] = Float32(1)
    for i in range(m):  # small-loop(over the rows)
        E[i] = Float32(1)
    var c = Float32(1)
    for _ in range(passes):  # small-loop(over the scaling passes, a setting)
        # the KKT column norms: column j of [P; A], row i of A
        for j in range(n):  # small-loop(over the variables)
            var nrm = Float32(0)
            for k in range(n):  # small-loop(over P's column)
                nrm = opt_max(nrm, opt_abs(Ps[k * n + j]))
            for i in range(m):  # small-loop(over A's column)
                nrm = opt_max(nrm, opt_abs(As[i * n + j]))
            Dt[j] = _nd_div(Float32(1), opt_sqrt(_limit_scaling(nrm)))
        for i in range(m):  # small-loop(over the rows)
            var nrm = Float32(0)
            for j in range(n):  # small-loop(over A's row)
                nrm = opt_max(nrm, opt_abs(As[i * n + j]))
            Et[i] = _nd_div(Float32(1), opt_sqrt(_limit_scaling(nrm)))
        for j in range(n):  # small-loop(over P's rows)
            for k in range(n):  # small-loop(over P's columns)
                Ps[j * n + k] = _nd_mul(_nd_mul(Dt[j], Ps[j * n + k]), Dt[k])
        for i in range(m):  # small-loop(over A's rows)
            for j in range(n):  # small-loop(over A's columns)
                As[i * n + j] = _nd_mul(_nd_mul(Et[i], As[i * n + j]), Dt[j])
        for j in range(n):  # small-loop(over the variables)
            D[j] = _nd_mul(D[j], Dt[j])
            q[j] = _nd_mul(Dt[j], q[j])
        for i in range(m):  # small-loop(over the rows)
            E[i] = _nd_mul(E[i], Et[i])
        # the cost scaling: the mean of P's column max-norms (ascending sum, then one division), against ||q||_inf
        var mean = Float32(0)
        for j in range(n):  # small-loop(over P's columns)
            var nrm = Float32(0)
            for k in range(n):  # small-loop(over P's column)
                nrm = opt_max(nrm, opt_abs(Ps[k * n + j]))
            mean = _nd_add(mean, nrm)
        mean = _nd_div(mean, Float32(n))
        var ct = _limit_scaling(opt_max(mean, opt_norm_inf(q, n)))
        ct = _nd_div(Float32(1), ct)
        for j in range(n * n):  # small-loop(over P's words)
            Ps[j] = _nd_mul(ct, Ps[j])
        for j in range(n):  # small-loop(over q)
            q[j] = _nd_mul(ct, q[j])
        c = _nd_mul(c, ct)
    var l = ws + lay.l
    var u = ws + lay.u
    for i in range(m):  # small-loop(over the rows): an infinite bound keeps its word (Q6)
        if _is_finite_bound(l[i]):
            l[i] = _nd_mul(E[i], l[i])
        if _is_finite_bound(u[i]):
            u[i] = _nd_mul(E[i], u[i])
    ws[lay.s + QS_C] = c


@always_inline
def _qp_rho_vec(ws: PF, m: Int, lay: QpLayout, rho: Float32):
    """osqp auxil.c set_rho_vec: RHO_MIN for a free row, rho * 1e3 for an equality row, else rho."""
    var l = ws + lay.l
    var u = ws + lay.u
    var rv = ws + lay.rho
    for i in range(m):  # small-loop(over the rows)
        if l[i] < -QP_INFTY_TEST and u[i] > QP_INFTY_TEST:
            rv[i] = QP_RHO_MIN
        elif _nd_sub(u[i], l[i]) < QP_RHO_TOL:
            rv[i] = _nd_mul(QP_RHO_EQ_OVER_INEQ, rho)
        else:
            rv[i] = rho
    ws[lay.s + QS_RHO] = rho


@always_inline
def _qp_factor(ws: PF, n: Int, m: Int, lay: QpLayout, sigma: Float32) -> Bool:
    """M = P + sigma I + A' diag(rho) A (lower triangle: entry (j, k), k <= j, the fold over the rows ascending),
    then its Cholesky factor in place. False when a pivot is not positive (Q5)."""
    var Ps = ws + lay.p
    var As = ws + lay.a
    var rv = ws + lay.rho
    var M = ws + lay.mm
    for j in range(n):  # small-loop(over M's rows)
        for k in range(j + 1):  # small-loop(over the lower triangle of row j)
            var acc = Float32(0)
            for i in range(m):  # small-loop(over A's rows, ascending)
                acc = _nd_add(acc, _nd_mul(_nd_mul(As[i * n + j], rv[i]), As[i * n + k]))
            var v = _nd_add(Ps[j * n + k], acc)
            if j == k:
                v = _nd_add(v, sigma)
            M[j * n + k] = v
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
    var Ps = ws + lay.p
    var As = ws + lay.a
    var q = ws + lay.q
    var D = ws + lay.d
    var E = ws + lay.e
    var x = ws + lay.x
    var z = ws + lay.z
    var y = ws + lay.y
    var Ax = ws + lay.wm
    var Px = ws + lay.wn
    var Aty = ws + lay.xt
    var c = ws[lay.s + QS_C]
    for i in range(m):  # small-loop(over the rows)
        Ax[i] = opt_dot(As + i * n, x, n)
    var pri = Float32(0)
    var nax = Float32(0)
    var nz = Float32(0)
    var sax = Float32(0)
    var sz = Float32(0)
    for i in range(m):  # small-loop(over the rows): max-norms, exact in any order
        var ax_u = _nd_div(Ax[i], E[i])
        var z_u = _nd_div(z[i], E[i])
        pri = opt_max(pri, opt_abs(_nd_sub(ax_u, z_u)))
        nax = opt_max(nax, opt_abs(ax_u))
        nz = opt_max(nz, opt_abs(z_u))
        sax = opt_max(sax, opt_abs(Ax[i]))
        sz = opt_max(sz, opt_abs(z[i]))
        if opt_is_nan(Ax[i]) or opt_is_nan(z[i]):
            pri = _nd_nan()
    for j in range(n):  # small-loop(over the variables)
        Px[j] = opt_dot(Ps + j * n, x, n)
    for j in range(n):  # small-loop(over the variables): column j of A against y, ascending over the rows
        var acc = Float32(0)
        for i in range(m):  # small-loop(over the rows)
            acc = _nd_add(acc, _nd_mul(As[i * n + j], y[i]))
        Aty[j] = acc
    var dua = Float32(0)
    var npx = Float32(0)
    var naty = Float32(0)
    var nq = Float32(0)
    var spx = Float32(0)
    var saty = Float32(0)
    var sq = Float32(0)
    for j in range(n):  # small-loop(over the variables)
        var cd = _nd_mul(c, D[j])
        var g = _nd_add(_nd_add(Px[j], q[j]), Aty[j])
        dua = opt_max(dua, opt_abs(_nd_div(g, cd)))
        npx = opt_max(npx, opt_abs(_nd_div(Px[j], cd)))
        naty = opt_max(naty, opt_abs(_nd_div(Aty[j], cd)))
        nq = opt_max(nq, opt_abs(_nd_div(q[j], cd)))
        spx = opt_max(spx, opt_abs(Px[j]))
        saty = opt_max(saty, opt_abs(Aty[j]))
        sq = opt_max(sq, opt_abs(q[j]))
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
    var As = ws + lay.a
    var D = ws + lay.d
    var E = ws + lay.e
    var l = ws + lay.l
    var u = ws + lay.u
    var dy = ws + lay.dy
    var dyp = ws + lay.wm
    var Atdy = ws + lay.xt
    var norm_dy = Float32(0)
    for i in range(m):  # small-loop(over the rows)
        var v = dy[i]
        if not _is_finite_bound(u[i]):
            v = opt_min(v, Float32(0))
        if not _is_finite_bound(l[i]):
            v = opt_max(v, Float32(0))
        dyp[i] = v
        norm_dy = opt_max(norm_dy, opt_abs(_nd_mul(E[i], v)))
    if not (norm_dy > eps):
        return False
    # u' max(dy, 0) and l' min(dy, 0), each folded ascending, then added (an infinite bound meets a zero component)
    var up = Float32(0)
    var lo = Float32(0)
    for i in range(m):  # small-loop(over the rows)
        var v = dyp[i]
        if v > Float32(0):
            up = _nd_add(up, _nd_mul(u[i], v))
        if v < Float32(0):
            lo = _nd_add(lo, _nd_mul(l[i], v))
    var bound = _nd_mul(eps, norm_dy)
    if not (_nd_add(up, lo) < bound):
        return False
    for j in range(n):  # small-loop(over the variables)
        var acc = Float32(0)
        for i in range(m):  # small-loop(over the rows)
            acc = _nd_add(acc, _nd_mul(As[i * n + j], dyp[i]))
        Atdy[j] = _nd_div(acc, D[j])
    return opt_norm_inf(Atdy, n) < bound


@always_inline
def _qp_dual_infeasible(ws: PF, n: Int, m: Int, lay: QpLayout, eps: Float32) -> Bool:
    """osqp auxil.c is_dual_infeasible on the last delta x."""
    var Ps = ws + lay.p
    var As = ws + lay.a
    var q = ws + lay.q
    var D = ws + lay.d
    var E = ws + lay.e
    var l = ws + lay.l
    var u = ws + lay.u
    var dx = ws + lay.dx
    var Pdx = ws + lay.wn
    var Adx = ws + lay.zt
    var c = ws[lay.s + QS_C]
    var norm_dx = Float32(0)
    for j in range(n):  # small-loop(over the variables)
        norm_dx = opt_max(norm_dx, opt_abs(_nd_mul(D[j], dx[j])))
    if not (norm_dx > eps):
        return False
    var bound = _nd_mul(eps, norm_dx)
    var cbound = _nd_mul(c, bound)
    if not (opt_dot(q, dx, n) < -cbound):
        return False
    for j in range(n):  # small-loop(over the variables)
        Pdx[j] = _nd_div(opt_dot(Ps + j * n, dx, n), D[j])
    if not (opt_norm_inf(Pdx, n) < cbound):
        return False
    for i in range(m):  # small-loop(over the rows)
        var v = _nd_div(opt_dot(As + i * n, dx, n), E[i])
        Adx[i] = v
        if _is_finite_bound(u[i]) and v > bound:
            return False
        if _is_finite_bound(l[i]) and v < -bound:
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
            var pjk = P[j * n + k] if j <= k else P[k * n + j]
            acc = _nd_add(acc, _nd_mul(pjk, x[k]))
        quad = _nd_add(quad, _nd_mul(x[j], acc))
    return _nd_add(_nd_mul(Float32(0.5), quad), opt_dot(q, x, n))


@always_inline
def opt_qp_problem(b: Int, P: PF, q: PF, A: PF, l: PF, u: PF, xo: PF, yo: PF, info: PF, pi: PI, pf: PF, ws: PF):
    """Problem `b` of the batch: its inputs at b times each stride (optimize/words.mojo), its scratch at `ws`
    (`opt_qp_scratch` words, this problem's alone), its outputs x_out[b], y_out[b] and info[b]."""
    var n = Int(pi[QW_N])
    var m = Int(pi[QW_M])
    var max_iter = Int(pi[QW_MAX_ITER])
    var check = Int(pi[QW_CHECK])
    var scaling = Int(pi[QW_SCALING])
    var adapt = Int(pi[QW_ADAPT]) != 0
    var interval = Int(pi[QW_ADAPT_INTERVAL])
    var rho = pf[QF_RHO]
    var sigma = pf[QF_SIGMA]
    var alpha = pf[QF_ALPHA]
    var om = _nd_sub(Float32(1), alpha)
    var eps_abs = pf[QF_EPS_ABS]
    var eps_rel = pf[QF_EPS_REL]
    var eps_pinf = pf[QF_EPS_PINF]
    var eps_dinf = pf[QF_EPS_DINF]
    var tol = pf[QF_ADAPT_TOL]
    var Pb = P + b * Int(pi[QW_SP])
    var qb = q + b * Int(pi[QW_SQ])
    var Ab = A + b * Int(pi[QW_SA])
    var lb = l + b * Int(pi[QW_SL])
    var ub = u + b * Int(pi[QW_SU])
    var xb = xo + b * n
    var yb = yo + b * m
    var ib = info + b * QI_LEN
    var lay = QpLayout(n, m)
    # the problem's data into its scratch: P symmetric from its upper triangle, the bounds clamped to +-OSQP_INFTY
    var Ps = ws + lay.p
    for j in range(n):  # small-loop(over P's rows)
        for k in range(n):  # small-loop(over P's columns)
            Ps[j * n + k] = Pb[j * n + k] if j <= k else Pb[k * n + j]
    var As = ws + lay.a
    for t in range(m * n):  # small-loop(over A's words)
        As[t] = Ab[t]
    var qs = ws + lay.q
    for j in range(n):  # small-loop(over q)
        qs[j] = qb[j]
    var ls = ws + lay.l
    var us = ws + lay.u
    for i in range(m):  # small-loop(over the bounds)
        ls[i] = opt_max(lb[i], -QP_INFTY)
        us[i] = opt_min(ub[i], QP_INFTY)
    if scaling > 0:
        _qp_scale(ws, n, m, lay, scaling)
    else:
        for j in range(n):  # small-loop(over the variables)
            ws[lay.d + j] = Float32(1)
        for i in range(m):  # small-loop(over the rows)
            ws[lay.e + i] = Float32(1)
        ws[lay.s + QS_C] = Float32(1)
    _qp_rho_vec(ws, m, lay, rho)
    var status = 0
    var iters = 0
    var res = QpResiduals()
    if not _qp_factor(ws, n, m, lay, sigma):
        status = QP_NON_CONVEX
    var x = ws + lay.x
    var xt = ws + lay.xt
    var dx = ws + lay.dx
    var z = ws + lay.z
    var y = ws + lay.y
    var zt = ws + lay.zt
    var dy = ws + lay.dy
    var rv = ws + lay.rho
    var wm = ws + lay.wm
    var M = ws + lay.mm
    for j in range(n):  # small-loop(over the variables): the cold start
        x[j] = Float32(0)
        dx[j] = Float32(0)
    for i in range(m):  # small-loop(over the rows)
        z[i] = Float32(0)
        y[i] = Float32(0)
        dy[i] = Float32(0)
    var k = 0
    while status == 0 and k < max_iter:  # small-loop(over the ADMM iterations, at most max_iter: a setting)
        k += 1
        # x~ = M^-1 (sigma x - q + A'(rho z - y))
        for i in range(m):  # small-loop(over the rows)
            wm[i] = _nd_sub(_nd_mul(rv[i], z[i]), y[i])
        for j in range(n):  # small-loop(over the variables)
            var acc = Float32(0)
            for i in range(m):  # small-loop(over the rows, ascending)
                acc = _nd_add(acc, _nd_mul(As[i * n + j], wm[i]))
            xt[j] = _nd_add(_nd_sub(_nd_mul(sigma, x[j]), qs[j]), acc)
        opt_cholesky_solve(M, n, xt)
        for i in range(m):  # small-loop(over the rows)
            zt[i] = opt_dot(As + i * n, xt, n)
        for j in range(n):  # small-loop(over the variables): the relaxed x and its step
            var xn = _nd_add(_nd_mul(alpha, xt[j]), _nd_mul(om, x[j]))
            dx[j] = _nd_sub(xn, x[j])
            x[j] = xn
        for i in range(m):  # small-loop(over the rows): the projection (Q6) and the dual step
            var zr = _nd_add(_nd_mul(alpha, zt[i]), _nd_mul(om, z[i]))
            var zn = opt_clamp(_nd_add(zr, _nd_div(y[i], rv[i])), ls[i], us[i])
            var d = _nd_mul(rv[i], _nd_sub(zr, zn))
            dy[i] = d
            y[i] = _nd_add(y[i], d)
            z[i] = zn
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
    var D = ws + lay.d
    var E = ws + lay.e
    var c = ws[lay.s + QS_C]
    var nan = _nd_nan()
    if status == QP_SOLVED or status == QP_MAX_ITER:
        for j in range(n):  # small-loop(over the variables): x = D x
            xb[j] = _nd_mul(D[j], x[j])
        for i in range(m):  # small-loop(over the rows): y = E y / c
            yb[i] = _nd_div(_nd_mul(E[i], y[i]), c)
        ib[QI_OBJ] = _qp_original_objective(Pb, qb, xb, n)
    else:
        for j in range(n):  # small-loop(over the variables)
            xb[j] = nan
        for i in range(m):  # small-loop(over the rows)
            yb[i] = nan
        # osqp auxil.c check_termination: a primal infeasible problem's obj_val is OSQP_INFTY, a dual infeasible one's
        # -OSQP_INFTY; only a non-convex stop (osqp's OSQP_NAN) leaves it NaN. It was NaN for every unsolved status
        ib[QI_OBJ] = QP_INFTY if status == QP_PRIMAL_INFEASIBLE else (
            -QP_INFTY if status == QP_DUAL_INFEASIBLE else nan)
    ib[QI_STATUS] = Float32(status)
    ib[QI_ITER] = Float32(iters)
    ib[QI_PRI] = res.pri if iters > 0 else nan
    ib[QI_DUA] = res.dua if iters > 0 else nan
    ib[QI_RHO] = rho
