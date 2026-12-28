# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The linear program of one problem by PDLP (Applegate et al., "Practical large-scale linear programming using
primal-dual hybrid gradient", NeurIPS 2021; Lu and Yang, cuPDLP, 2023), written ONCE: the device kernel
(optimize/device.mojo, one thread per problem of a batch) and the host task (optimize/host/host.mojo) both call
`opt_pdlp_problem`, so the host column and every vendor write the same words.

    minimize c'x   subject to   A_ub x <= b_ub,  A_eq x = b_eq,  lb <= x <= ub          (scipy.optimize.linprog)

THE ALGORITHM (float32, the restarted average PDHG of PDLP with its fixed-frequency restart checks):
  * Ruiz equilibration of K = [A_ub; A_eq] (`scaling` passes of the row and column max-norms, simultaneous), the
    costs, right-hand sides and bounds scaled with it (an infinite bound, |v| >= 1e30, keeps its word).
  * A CONSTANT step eta = step / ||K||_2-bound, the bound min(sqrt(||K||_1 ||K||_inf), ||K||_F), which is never
    below ||K||_2: tau sigma ||K||^2 < 1 holds for step < 1 with no power iteration and no line search, so the step
    is a pure function of the data (PDLP's adaptive step size reads the iterates: not used).
  * tau = eta / omega, sigma = eta * omega, omega the primal weight (||c|| / ||b|| at the start, 1 when either is
    below 1e-10), smoothed at each restart: omega <- exp(theta log(dy / dx) + (1 - theta) log omega).
  * One PDHG step: x+ = proj_[lb,ub](x - tau (c + K'y)); y+ = y + sigma (K (2 x+ - x) - b), the inequality rows'
    multipliers projected on y >= 0. The running average of the iterates since the last restart.
  * Every `check` iterations and at the last one: the termination test on the current iterate, then on the average;
    else the restart test on the candidate (the one of the two with the smaller KKT error).

THE PINNED DECISIONS (the family's hazard rows; docs/families/optimize.md):
  L1 the schedule is fixed: checks at multiples of `check` and at the last iteration, never on a clock.
  L2 the termination test (cuPDLP's relative test, `<=` each): ||r_p||_2 <= eps_abs + eps_rel ||b||_2,
     ||r_d||_2 <= eps_abs + eps_rel ||c||_2 and |c'x - dual objective| <= eps_abs + eps_rel (|c'x| + |dual obj|),
     on UNSCALED residuals; the current iterate is tested first, then the average.
  L3 the candidate: the average when its KKT error is strictly smaller, else the current iterate (a tie keeps the
     current one).
  L4 the restart (PDLP's three conditions, in this order): KKT(cand) <= beta_sufficient KKT(last restart), or
     KKT(cand) <= beta_necessary KKT(last restart) and KKT(cand) > KKT(previous candidate), or the iterations since
     the last restart are at least beta_artificial times the iterations so far.
  L5 the projections: lb / ub as linalg_body.mojo `opt_clamp`, y >= 0 on the inequality rows (`opt_max` with 0).
Every product is `_nd_mul`, every sum an ascending fold from +0.0, every 2-norm the pinned square root of an
ascending sum of pinned squares.
"""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, identical_exp, identical_log, ftz
from optimize.linalg_body import PF, PI, opt_abs, opt_sqrt, opt_max, opt_min, opt_clamp, opt_dot
from optimize.words import (
    LW_N, LW_MUB, LW_MEQ, LW_MAX_ITER, LW_CHECK, LW_SCALING, LW_SC, LW_SAUB, LW_SBUB, LW_SAEQ, LW_SBEQ, LW_SL, LW_SU,
    LF_EPS_ABS, LF_EPS_REL, LF_STEP, LF_RESTART_SUFFICIENT, LF_RESTART_NECESSARY, LF_RESTART_ARTIFICIAL,
    LF_WEIGHT_SMOOTHING, LI_STATUS, LI_ITER, LI_FUN, LI_PRI, LI_DUA, LI_GAP, LI_RESTARTS, LI_LEN,
    LP_SUCCESS, LP_ITERATION_LIMIT,
)
from optimize.words import LI_SOLVER, LP_SOLVER_PDLP  # lane w747: the info row names the solver that ran

comptime LP_INF = Float32(1.0e30)
comptime LP_TINY = Float32(1.0e-10)


@always_inline
def opt_pdlp_scratch(n: Int, m: Int) -> Int:
    """Float32 words of one problem's scratch: K (m x n), ten n-vectors, seven m-vectors."""
    return m * n + 10 * n + 7 * m


struct LpLayout(ImplicitlyCopyable, Movable):
    var k: Int
    var c: Int
    var lo: Int
    var hi: Int
    var d: Int
    var x: Int
    var xs: Int
    var x0: Int
    var xa: Int
    var g: Int
    var xb: Int
    var b: Int
    var e: Int
    var y: Int
    var ys: Int
    var y0: Int
    var ya: Int
    var t: Int

    @always_inline
    def __init__(out self, n: Int, m: Int):
        self.k = 0
        self.c = m * n
        self.lo = self.c + n
        self.hi = self.lo + n
        self.d = self.hi + n
        self.x = self.d + n
        self.xs = self.x + n
        self.x0 = self.xs + n
        self.xa = self.x0 + n
        self.g = self.xa + n
        self.xb = self.g + n
        self.b = self.xb + n
        self.e = self.b + m
        self.y = self.e + m
        self.ys = self.y + m
        self.y0 = self.ys + m
        self.ya = self.y0 + m
        self.t = self.ya + m


@always_inline
def _finite(v: Float32) -> Bool:
    return opt_abs(v) < LP_INF


@always_inline
def _inv_sqrt_norm(v: Float32) -> Float32:
    """Ruiz's factor 1 / sqrt(norm); a zero row or column keeps factor 1."""
    if not (v > Float32(0)):
        return Float32(1)
    return _nd_div(Float32(1), opt_sqrt(v))


@always_inline
def _lp_scale(ws: PF, n: Int, m: Int, lay: LpLayout, passes: Int):
    """`passes` simultaneous Ruiz passes over K (row and column max-norms of the same K, then K = Et K Dt), then
    c = D c, b = E b and the finite bounds divided by D."""
    var K = ws.unsafe_offset(lay.k)
    var D = ws.unsafe_offset(lay.d)
    var E = ws.unsafe_offset(lay.e)
    var Dt = ws.unsafe_offset(lay.g)
    var Et = ws.unsafe_offset(lay.t)
    for j in range(n):  # small-loop(over the variables)
        D[unsafe_offset=j] = Float32(1)
    for i in range(m):  # small-loop(over the rows)
        E[unsafe_offset=i] = Float32(1)
    for _ in range(passes):  # small-loop(over the scaling passes, a setting)
        for j in range(n):  # small-loop(over the columns)
            var nrm = Float32(0)
            for i in range(m):  # small-loop(over column j)
                nrm = opt_max(nrm, opt_abs(K[unsafe_offset=i * n + j]))
            Dt[unsafe_offset=j] = _inv_sqrt_norm(nrm)
        for i in range(m):  # small-loop(over the rows)
            var nrm = Float32(0)
            for j in range(n):  # small-loop(over row i)
                nrm = opt_max(nrm, opt_abs(K[unsafe_offset=i * n + j]))
            Et[unsafe_offset=i] = _inv_sqrt_norm(nrm)
        for i in range(m):  # small-loop(over the rows)
            for j in range(n):  # small-loop(over the columns)
                K[unsafe_offset=i * n + j] = _nd_mul(_nd_mul(Et[unsafe_offset=i], K[unsafe_offset=i * n + j]), Dt[unsafe_offset=j])
        for j in range(n):  # small-loop(over the variables)
            D[unsafe_offset=j] = _nd_mul(D[unsafe_offset=j], Dt[unsafe_offset=j])
        for i in range(m):  # small-loop(over the rows)
            E[unsafe_offset=i] = _nd_mul(E[unsafe_offset=i], Et[unsafe_offset=i])
    var c = ws.unsafe_offset(lay.c)
    var lo = ws.unsafe_offset(lay.lo)
    var hi = ws.unsafe_offset(lay.hi)
    var b = ws.unsafe_offset(lay.b)
    for j in range(n):  # small-loop(over the variables)
        c[unsafe_offset=j] = _nd_mul(D[unsafe_offset=j], c[unsafe_offset=j])
        if _finite(lo[unsafe_offset=j]):
            lo[unsafe_offset=j] = _nd_div(lo[unsafe_offset=j], D[unsafe_offset=j])
        if _finite(hi[unsafe_offset=j]):
            hi[unsafe_offset=j] = _nd_div(hi[unsafe_offset=j], D[unsafe_offset=j])
    for i in range(m):  # small-loop(over the rows)
        b[unsafe_offset=i] = _nd_mul(E[unsafe_offset=i], b[unsafe_offset=i])


@always_inline
def _lp_norm_bound(K: PF, n: Int, m: Int) -> Float32:
    """min(sqrt(||K||_1 ||K||_inf), ||K||_F): an upper bound of ||K||_2 (both are). Column and row sums ascending."""
    var n1 = Float32(0)
    for j in range(n):  # small-loop(over the columns)
        var s = Float32(0)
        for i in range(m):  # small-loop(over column j)
            s = _nd_add(s, opt_abs(K[unsafe_offset=i * n + j]))
        n1 = opt_max(n1, s)
    var ninf = Float32(0)
    var fro = Float32(0)
    for i in range(m):  # small-loop(over the rows)
        var s = Float32(0)
        for j in range(n):  # small-loop(over row i)
            var v = K[unsafe_offset=i * n + j]
            s = _nd_add(s, opt_abs(v))
            fro = _nd_add(fro, _nd_mul(v, v))
        ninf = opt_max(ninf, s)
    return opt_min(opt_sqrt(_nd_mul(n1, ninf)), opt_sqrt(fro))


struct LpKkt(ImplicitlyCopyable, Movable):
    """One iterate's residuals: the unscaled 2-norms of the termination test and the scaled KKT error."""
    var pri: Float32
    var dua: Float32
    var pobj: Float32
    var dobj: Float32
    var gap: Float32
    var kkt: Float32

    @always_inline
    def __init__(out self):
        self.pri = Float32(0)
        self.dua = Float32(0)
        self.pobj = Float32(0)
        self.dobj = Float32(0)
        self.gap = Float32(0)
        self.kkt = Float32(0)


@always_inline
def _lp_kkt(ws: PF, n: Int, m: Int, mub: Int, lay: LpLayout, x: PF, y: PF, omega: Float32) -> LpKkt:
    """The residuals of (x, y) (scaled variables; t and g are this call's temporaries): primal K x - b (the violation
    max(0, .) on the inequality rows), dual g = c + K'y less its part the bounds explain, the objectives and the
    gap; every sum ascending (rows, then columns)."""
    var K = ws.unsafe_offset(lay.k)
    var c = ws.unsafe_offset(lay.c)
    var lo = ws.unsafe_offset(lay.lo)
    var hi = ws.unsafe_offset(lay.hi)
    var D = ws.unsafe_offset(lay.d)
    var b = ws.unsafe_offset(lay.b)
    var E = ws.unsafe_offset(lay.e)
    var g = ws.unsafe_offset(lay.g)
    var r = LpKkt()
    var pri_u = Float32(0)
    var pri_s = Float32(0)
    var by = Float32(0)
    for i in range(m):  # small-loop(over the rows)
        var v = _nd_sub(opt_dot(K.unsafe_offset(i * n), x, n), b[unsafe_offset=i])
        if i < mub:
            v = opt_max(v, Float32(0))
        pri_s = _nd_add(pri_s, _nd_mul(v, v))
        var vu = _nd_div(v, E[unsafe_offset=i])
        pri_u = _nd_add(pri_u, _nd_mul(vu, vu))
        by = _nd_add(by, _nd_mul(b[unsafe_offset=i], y[unsafe_offset=i]))
    var dua_u = Float32(0)
    var dua_s = Float32(0)
    var bnd = Float32(0)
    for j in range(n):  # small-loop(over the variables): g = c + K'y, column j folded over the rows
        var acc = Float32(0)
        for i in range(m):  # small-loop(over the rows)
            acc = _nd_add(acc, _nd_mul(K[unsafe_offset=i * n + j], y[unsafe_offset=i]))
        var gj = _nd_add(c[unsafe_offset=j], acc)
        g[unsafe_offset=j] = gj
        var lf = _finite(lo[unsafe_offset=j])
        var hf = _finite(hi[unsafe_offset=j])
        var res = Float32(0)
        if lf and hf:
            res = Float32(0)
        elif lf:
            res = opt_min(gj, Float32(0))
        elif hf:
            res = opt_max(gj, Float32(0))
        else:
            res = gj
        if lf and gj > Float32(0):
            bnd = _nd_add(bnd, _nd_mul(lo[unsafe_offset=j], gj))
        if hf and gj < Float32(0):
            bnd = _nd_add(bnd, _nd_mul(hi[unsafe_offset=j], gj))
        dua_s = _nd_add(dua_s, _nd_mul(res, res))
        var ru = _nd_div(res, D[unsafe_offset=j])
        dua_u = _nd_add(dua_u, _nd_mul(ru, ru))
    r.pobj = opt_dot(c, x, n)
    r.dobj = _nd_sub(bnd, by)
    r.gap = opt_abs(_nd_sub(r.pobj, r.dobj))
    r.pri = opt_sqrt(pri_u)
    r.dua = opt_sqrt(dua_u)
    # the scaled KKT error of the restart test: sqrt(omega^2 |r_p|^2 + |r_d|^2 / omega^2 + gap^2)
    var w2 = _nd_mul(omega, omega)
    var kk = _nd_add(_nd_add(_nd_mul(w2, pri_s), _nd_div(dua_s, w2)), _nd_mul(r.gap, r.gap))
    r.kkt = opt_sqrt(kk)
    return r


@always_inline
def _lp_scales(ws: PF, n: Int, m: Int, lay: LpLayout) -> Tuple[Float32, Float32]:
    """(||b||_2, ||c||_2) of the UNSCALED problem: b_i / E_i and c_j / D_j, ascending sums of pinned squares."""
    var b = ws.unsafe_offset(lay.b)
    var E = ws.unsafe_offset(lay.e)
    var c = ws.unsafe_offset(lay.c)
    var D = ws.unsafe_offset(lay.d)
    var bn = Float32(0)
    for i in range(m):  # small-loop(over the rows)
        var v = _nd_div(b[unsafe_offset=i], E[unsafe_offset=i])
        bn = _nd_add(bn, _nd_mul(v, v))
    var cn = Float32(0)
    for j in range(n):  # small-loop(over the variables)
        var v = _nd_div(c[unsafe_offset=j], D[unsafe_offset=j])
        cn = _nd_add(cn, _nd_mul(v, v))
    return (opt_sqrt(bn), opt_sqrt(cn))


@always_inline
def _lp_done(r: LpKkt, eps_abs: Float32, eps_rel: Float32, bnorm: Float32, cnorm: Float32) -> Bool:
    """L2: the three relative tests, `<=` each (a NaN is never <=)."""
    if not (r.pri <= _nd_add(eps_abs, _nd_mul(eps_rel, bnorm))):
        return False
    if not (r.dua <= _nd_add(eps_abs, _nd_mul(eps_rel, cnorm))):
        return False
    var scale = _nd_add(opt_abs(r.pobj), opt_abs(r.dobj))
    return r.gap <= _nd_add(eps_abs, _nd_mul(eps_rel, scale))


@always_inline
def _lp_dist(a: PF, b: PF, n: Int) -> Float32:
    """||a - b||_2, ascending."""
    var acc = Float32(0)
    for i in range(n):  # small-loop(over the words of one small vector)
        var d = _nd_sub(a[unsafe_offset=i], b[unsafe_offset=i])
        acc = _nd_add(acc, _nd_mul(d, d))
    return opt_sqrt(acc)


@always_inline
def opt_pdlp_problem(bidx: Int, c_in: PF, aub: PF, bub: PF, aeq: PF, beq: PF, lb: PF, ub: PF, xo: PF, dual: PF,
                     info: PF, pi: PI, pf: PF, ws: PF):
    """Problem `bidx` of the batch: inputs at bidx times each stride, scratch `ws` (`opt_pdlp_scratch` words),
    outputs x_out[bidx] (n), dual_out[bidx] (the marginals d fun / d b of the m_ub + m_eq rows, scipy's sign:
    minus the multiplier) and info[bidx]."""
    var n = Int(pi[unsafe_offset=LW_N])
    var mub = Int(pi[unsafe_offset=LW_MUB])
    var meq = Int(pi[unsafe_offset=LW_MEQ])
    var m = mub + meq
    var max_iter = Int(pi[unsafe_offset=LW_MAX_ITER])
    var check = Int(pi[unsafe_offset=LW_CHECK])
    var passes = Int(pi[unsafe_offset=LW_SCALING])
    var eps_abs = pf[unsafe_offset=LF_EPS_ABS]
    var eps_rel = pf[unsafe_offset=LF_EPS_REL]
    var step = pf[unsafe_offset=LF_STEP]
    var b_suff = pf[unsafe_offset=LF_RESTART_SUFFICIENT]
    var b_nec = pf[unsafe_offset=LF_RESTART_NECESSARY]
    var b_art = pf[unsafe_offset=LF_RESTART_ARTIFICIAL]
    var theta = pf[unsafe_offset=LF_WEIGHT_SMOOTHING]
    var cb = c_in.unsafe_offset(bidx * Int(pi[unsafe_offset=LW_SC]))
    var aubb = aub.unsafe_offset(bidx * Int(pi[unsafe_offset=LW_SAUB]))
    var bubb = bub.unsafe_offset(bidx * Int(pi[unsafe_offset=LW_SBUB]))
    var aeqb = aeq.unsafe_offset(bidx * Int(pi[unsafe_offset=LW_SAEQ]))
    var beqb = beq.unsafe_offset(bidx * Int(pi[unsafe_offset=LW_SBEQ]))
    var lbb = lb.unsafe_offset(bidx * Int(pi[unsafe_offset=LW_SL]))
    var ubb = ub.unsafe_offset(bidx * Int(pi[unsafe_offset=LW_SU]))
    var xob = xo.unsafe_offset(bidx * n)
    var db = dual.unsafe_offset(bidx * 2 * m)
    var ib = info.unsafe_offset(bidx * LI_LEN)
    var lay = LpLayout(n, m)
    var K = ws.unsafe_offset(lay.k)
    var c = ws.unsafe_offset(lay.c)
    var lo = ws.unsafe_offset(lay.lo)
    var hi = ws.unsafe_offset(lay.hi)
    var b = ws.unsafe_offset(lay.b)
    for i in range(mub):  # small-loop(over the inequality rows)
        for j in range(n):  # small-loop(over row i)
            K[unsafe_offset=i * n + j] = aubb[unsafe_offset=i * n + j]
        b[unsafe_offset=i] = bubb[unsafe_offset=i]
    for i in range(meq):  # small-loop(over the equality rows)
        for j in range(n):  # small-loop(over row i)
            K[unsafe_offset=(mub + i) * n + j] = aeqb[unsafe_offset=i * n + j]
        b[unsafe_offset=mub + i] = beqb[unsafe_offset=i]
    for j in range(n):  # small-loop(over the variables): an infinite bound is the word +-1e30
        c[unsafe_offset=j] = cb[unsafe_offset=j]
        lo[unsafe_offset=j] = opt_max(lbb[unsafe_offset=j], -LP_INF)
        hi[unsafe_offset=j] = opt_min(ubb[unsafe_offset=j], LP_INF)
    _lp_scale(ws, n, m, lay, passes)
    var scales = _lp_scales(ws, n, m, lay)
    var bnorm = scales[0]
    var cnorm = scales[1]
    var kb = _lp_norm_bound(K, n, m)
    var eta = _nd_div(step, kb) if kb > Float32(0) else step
    # the primal weight: ||c|| / ||b|| of the scaled problem, 1 when either is below 1e-10
    var sb = Float32(0)
    for i in range(m):  # small-loop(over the rows)
        sb = _nd_add(sb, _nd_mul(b[unsafe_offset=i], b[unsafe_offset=i]))
    var sc = Float32(0)
    for j in range(n):  # small-loop(over the variables)
        sc = _nd_add(sc, _nd_mul(c[unsafe_offset=j], c[unsafe_offset=j]))
    sb = opt_sqrt(sb)
    sc = opt_sqrt(sc)
    var omega = Float32(1)
    if sb > LP_TINY and sc > LP_TINY:
        omega = _nd_div(sc, sb)
    var x = ws.unsafe_offset(lay.x)
    var xs = ws.unsafe_offset(lay.xs)
    var x0 = ws.unsafe_offset(lay.x0)
    var xa = ws.unsafe_offset(lay.xa)
    var xb = ws.unsafe_offset(lay.xb)
    var y = ws.unsafe_offset(lay.y)
    var ys = ws.unsafe_offset(lay.ys)
    var y0 = ws.unsafe_offset(lay.y0)
    var ya = ws.unsafe_offset(lay.ya)
    for j in range(n):  # small-loop(over the variables): x = proj(0)
        x[unsafe_offset=j] = opt_clamp(Float32(0), lo[unsafe_offset=j], hi[unsafe_offset=j])
        xs[unsafe_offset=j] = Float32(0)
        x0[unsafe_offset=j] = x[unsafe_offset=j]
    for i in range(m):  # small-loop(over the rows)
        y[unsafe_offset=i] = Float32(0)
        ys[unsafe_offset=i] = Float32(0)
        y0[unsafe_offset=i] = Float32(0)
    var kkt_last = _lp_kkt(ws, n, m, mub, lay, x, y, omega).kkt
    var kkt_prev = kkt_last
    var k = 0
    var k_restart = 0
    var count = 0
    var restarts = 0
    var status = LP_ITERATION_LIMIT
    var final = LpKkt()
    var have_final = False
    while k < max_iter:  # small-loop(over the PDHG iterations, at most max_iter: a setting)
        k += 1
        var tau = _nd_div(eta, omega)
        var sigma = _nd_mul(eta, omega)
        # x+ = proj(x - tau (c + K'y)); xbar = 2 x+ - x
        for j in range(n):  # small-loop(over the variables)
            var acc = Float32(0)
            for i in range(m):  # small-loop(over the rows, ascending)
                acc = _nd_add(acc, _nd_mul(K[unsafe_offset=i * n + j], y[unsafe_offset=i]))
            var gj = _nd_add(c[unsafe_offset=j], acc)
            var xn = opt_clamp(_nd_sub(x[unsafe_offset=j], _nd_mul(tau, gj)), lo[unsafe_offset=j], hi[unsafe_offset=j])
            xb[unsafe_offset=j] = _nd_sub(_nd_add(xn, xn), x[unsafe_offset=j])
            x[unsafe_offset=j] = xn
        # y+ = y + sigma (K xbar - b), y >= 0 on the inequality rows (L5)
        for i in range(m):  # small-loop(over the rows)
            var v = _nd_add(y[unsafe_offset=i], _nd_mul(sigma, _nd_sub(opt_dot(K.unsafe_offset(i * n), xb, n), b[unsafe_offset=i])))
            if i < mub:
                v = opt_max(v, Float32(0))
            y[unsafe_offset=i] = v
        count += 1
        for j in range(n):  # small-loop(over the variables): the running sums of the average
            xs[unsafe_offset=j] = _nd_add(xs[unsafe_offset=j], x[unsafe_offset=j])
        for i in range(m):  # small-loop(over the rows)
            ys[unsafe_offset=i] = _nd_add(ys[unsafe_offset=i], y[unsafe_offset=i])
        if not ((check > 0 and k % check == 0) or k == max_iter):
            continue
        var cnt = Float32(count)
        for j in range(n):  # small-loop(over the variables)
            xa[unsafe_offset=j] = _nd_div(xs[unsafe_offset=j], cnt)
        for i in range(m):  # small-loop(over the rows)
            ya[unsafe_offset=i] = _nd_div(ys[unsafe_offset=i], cnt)
        var cur = _lp_kkt(ws, n, m, mub, lay, x, y, omega)
        var avg = _lp_kkt(ws, n, m, mub, lay, xa, ya, omega)
        # L2: the current iterate first, then the average
        if _lp_done(cur, eps_abs, eps_rel, bnorm, cnorm):
            status = LP_SUCCESS
            final = cur
            have_final = True
            break
        if _lp_done(avg, eps_abs, eps_rel, bnorm, cnorm):
            for j in range(n):  # small-loop(over the variables)
                x[unsafe_offset=j] = xa[unsafe_offset=j]
            for i in range(m):  # small-loop(over the rows)
                y[unsafe_offset=i] = ya[unsafe_offset=i]
            status = LP_SUCCESS
            final = avg
            have_final = True
            break
        if k == max_iter:
            final = cur
            have_final = True
            break
        # L3: the candidate
        var use_avg = avg.kkt < cur.kkt
        var kc = avg.kkt if use_avg else cur.kkt
        # L4: the restart conditions, in order
        var restart = kc <= _nd_mul(b_suff, kkt_last)
        if not restart and kc <= _nd_mul(b_nec, kkt_last) and kc > kkt_prev:
            restart = True
        if not restart and Float32(k - k_restart) >= _nd_mul(b_art, Float32(k)):
            restart = True
        kkt_prev = kc
        if restart:
            if use_avg:
                for j in range(n):  # small-loop(over the variables)
                    x[unsafe_offset=j] = xa[unsafe_offset=j]
                for i in range(m):  # small-loop(over the rows)
                    y[unsafe_offset=i] = ya[unsafe_offset=i]
            var dxn = _lp_dist(x, x0, n)
            var dyn = _lp_dist(y, y0, m)
            if dxn > LP_TINY and dyn > LP_TINY:
                # omega <- exp(theta log(dy / dx) + (1 - theta) log omega)
                var lr = identical_log(_nd_div(dyn, dxn))
                var lw = identical_log(omega)
                omega = ftz(identical_exp(_nd_add(_nd_mul(theta, lr), _nd_mul(_nd_sub(Float32(1), theta), lw))))
            for j in range(n):  # small-loop(over the variables)
                x0[unsafe_offset=j] = x[unsafe_offset=j]
                xs[unsafe_offset=j] = Float32(0)
            for i in range(m):  # small-loop(over the rows)
                y0[unsafe_offset=i] = y[unsafe_offset=i]
                ys[unsafe_offset=i] = Float32(0)
            count = 0
            k_restart = k
            restarts += 1
            kkt_last = kc
            kkt_prev = kc
    if not have_final:
        final = _lp_kkt(ws, n, m, mub, lay, x, y, omega)
    var D = ws.unsafe_offset(lay.d)
    var E = ws.unsafe_offset(lay.e)
    for j in range(n):  # small-loop(over the variables): x = D x~
        xob[unsafe_offset=j] = _nd_mul(D[unsafe_offset=j], x[unsafe_offset=j])
    for i in range(m):  # small-loop(over the rows): the marginal d fun / d b = -(E y~)
        db[unsafe_offset=i] = -_nd_mul(E[unsafe_offset=i], y[unsafe_offset=i])
    # the residuals b - A x on the caller's data (scipy's slack and con), each row folded ascending
    for i in range(mub):  # small-loop(over the inequality rows)
        db[unsafe_offset=m + i] = _nd_sub(bubb[unsafe_offset=i], opt_dot(aubb.unsafe_offset(i * n), xob, n))
    for i in range(meq):  # small-loop(over the equality rows)
        db[unsafe_offset=m + mub + i] = _nd_sub(beqb[unsafe_offset=i], opt_dot(aeqb.unsafe_offset(i * n), xob, n))
    ib[unsafe_offset=LI_STATUS] = Float32(status)
    ib[unsafe_offset=LI_ITER] = Float32(k)
    ib[unsafe_offset=LI_FUN] = opt_dot(cb, xob, n)
    ib[unsafe_offset=LI_PRI] = final.pri
    ib[unsafe_offset=LI_DUA] = final.dua
    ib[unsafe_offset=LI_GAP] = final.gap
    ib[unsafe_offset=LI_RESTARTS] = Float32(restarts)
    ib[unsafe_offset=LI_SOLVER] = Float32(LP_SOLVER_PDLP)
