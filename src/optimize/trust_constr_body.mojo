# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`minimize(method='trust-constr')` (lane w730a), written ONCE for one problem and called through
optimize/method_problem.mojo by the device kernels and the host task alike: scipy.optimize's trust-region method for
constraints (_trustregion_constr/), the Byrd-Omojokun sequential quadratic method (equality_constrained_sqp.py) on the
problem itself when no inequality is given, else on the barrier problems of the interior point method
(tr_interior_point.py). The Hessian is the objective's own (optimize/objective_body.mojo `opt_hessian_product`).

THE CONSTRAINTS are minimize's linear ones and the bounds, in SLSQP's block (optimize/slsqp_body.mojo `_rows`): row i's
value c_i = C_i x - r_i is 0 (kind 0) or at most 0 (kind 1; a slack s_i > 0 makes it c_i + s_i = 0). Being linear they
have no Hessian and C is formed once.

THE UNKNOWNS of a step are z = (x's n words, one word a row): an equality row's word is always 0 (its slack scale is
0), so one layout serves both kinds. The slack part is scaled by s, as scipy's: the constraints' matrix is
A = [C, diag(s)], the step x + d_x, s (1 + d_s), and d_s never falls below -0.995.

ONE STEP (scipy's): the multipliers v = -(A A')^-1 A c; the normal step towards c = 0 within 0.8 of the radius and half
the slack's room (`modified_dogleg`); the tangential step by conjugate gradients in A's null space
(`projected_cg`); the penalty, the ratio of the merit's fall f + penalty |c| to the predicted one, the radius.

THE PINNED DECISIONS:
  C1 every product `_nd_mul`, every sum an ascending fold; (A A') by linalg_body's Cholesky (scipy's
     NormalEquation), each projection done twice (its orthogonality refinement). Dependent rows: the diagonal is
     raised by 2^-20 of its largest entry, times 16 until a factor exists.
  C2 scipy's second-order correction is not computed: a linear constraint has no second-order error.
  C3 FLOAT32'S RESOLUTION. A tolerance is at least what float32 resolves: gtol 2^-20 of the largest gradient seen
     (N7 of optimize/min_methods_body.mojo), the violation 2^-20 of max(1, |r|, |C| |x|), xtol 2^-22 max(1, |x|),
     barrier_tol 1e-7. So scipy's defaults of 1e-8 end the solve there and not at maxiter.
  C4 with inequalities, status 1 (gtol) also asks for a barrier parameter at its tolerance: the Lagrangian's gradient
     in x is small at the minimum of every barrier problem, not of the last alone.
"""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf, identical_log, ftz
from optimize.linalg_body import (
    PF, opt_abs, opt_sqrt, opt_max, opt_min, opt_norm_inf, opt_dot, opt_dot_strided, opt_cholesky, opt_cholesky_solve,
)
from optimize.min_methods_body import _fg, _copy, _finish, GRAD_NOISE, WOLFE_NOISE
from optimize.objective_body import opt_hessian_product
from optimize.slsqp_body import _rows, opt_slsqp_rows
from optimize.words import (
    XF_GTOL, XF_XTOL, XF_RADIUS, XF_PENALTY, XF_BARRIER, XF_BARRIER_START, XF_BARRIER_TOL, XI_NHEV, XI_CG,
    XI_OPTIMALITY, XI_VIOLATION, XI_RADIUS, XI_PENALTY, XI_BARRIER, TC_MAXITER, TC_GTOL, TC_XTOL, TC_VIOLATED,
)

comptime BOUNDARY = Float32(0.995)       # the fraction of a slack one step may use
comptime BARRIER_DECAY = Float32(0.2)
comptime BARRIER_FLOOR = Float32(1.0e-7)  # C3: reasoned, not measured; it changes the answer the same on every column
comptime SUFFICIENT = Float32(1.0e-8)    # the smallest accepted ratio


@always_inline
def opt_trust_constr_scratch(n: Int, m: Int, meq: Int, mineq: Int) -> Int:
    """Float32 words of one problem's scratch : the matrix C, A A' and its factor, 11 words an unknown, 9 a
    row, 2 n-vectors, and three blocks of the objective's m words."""
    var rows = opt_slsqp_rows(n, meq, mineq)
    return rows * n + 2 * rows * rows + 11 * (n + rows) + 9 * rows + 2 * n + 3 * max(m, 1)


@always_inline
def _norm(v: PF, n: Int) -> Float32:
    return opt_sqrt(opt_dot(v, v, n))


@always_inline
def _apply(C: PF, s: PF, n: Int, rows: Int, v: PF, dst: PF):
    """dst = A v (a word a row)."""
    for i in range(rows):  # small-loop(over the rows)
        dst[i] = _nd_add(opt_dot(C + i * n, v, n), _nd_mul(s[i], v[n + i]))


@always_inline
def _apply_t(C: PF, s: PF, n: Int, rows: Int, y: PF, dst: PF):
    """dst = A'y (a word an unknown)."""
    for j in range(n):  # small-loop(over the variables)
        dst[j] = opt_dot_strided(C + j, n, y, rows)
    for i in range(rows):  # small-loop(over the slacks)
        dst[n + i] = _nd_mul(s[i], y[i])


def _factor(G: PF, s: PF, rows: Int, M: PF):
    """The Cholesky factor of A A' = C C' + diag(s^2) into M (C1); G holds C C'."""
    var top = Float32(0)
    for i in range(rows):  # small-loop(over the rows)
        top = opt_max(top, _nd_add(G[i * rows + i], _nd_mul(s[i], s[i])))
    var lift = Float32(0)
    for _ in range(12):  # small-loop(over the lifts of the diagonal)
        for i in range(rows):  # small-loop(over the rows)
            for j in range(rows):  # small-loop(over one row)
                M[i * rows + j] = G[i * rows + j]
            M[i * rows + i] = _nd_add(_nd_add(M[i * rows + i], _nd_mul(s[i], s[i])), lift)
        if opt_cholesky(M, rows):
            return
        lift = _nd_mul(Float32(16), lift) if lift > Float32(0) else _nd_mul(GRAD_NOISE, top)
    for i in range(rows):  # small-loop(over the rows): no finite matrix: the identity, so that no step divides by 0
        for j in range(rows):  # small-loop(over one row)
            M[i * rows + j] = Float32(1) if i == j else Float32(0)


@always_inline
def _project(C: PF, s: PF, M: PF, n: Int, rows: Int, v: PF, y: PF, back: PF):
    """v less its part in A's rows, in place (scipy's Z), done twice (C1). y: a word a row; back: a word an unknown."""
    if rows == 0:
        return
    for _ in range(2):  # small-loop(the projection and its refinement)
        _apply(C, s, n, rows, v, y)
        opt_cholesky_solve(M, rows, y)
        _apply_t(C, s, n, rows, y, back)
        for j in range(n + rows):  # small-loop(over the unknowns)
            v[j] = _nd_sub(v[j], back[j])


@always_inline
def _reach[USED: Bool](z: PF, d: PF, used: PF, n: Int, rows: Int, kind: PF, floor_: Float32, radius: Float32,
                       line: Bool, mut least: Float32, mut most: Float32) -> Bool:
    """scipy's `box_sphere_intersections`: the interval of t with |z + t d| <= radius and every slack word of z + t d
    (USED: of used + z + t d) at least `floor_`, within [0, 1] unless `line`. False: none."""
    var size = n + rows
    var a = opt_dot(d, d, size)
    if a == Float32(0):
        return False
    var b = opt_dot(z, d, size)
    var c = _nd_sub(opt_dot(z, z, size), _nd_mul(radius, radius))
    var disc = _nd_sub(_nd_mul(b, b), _nd_mul(a, c))
    if not (disc >= Float32(0)):
        return False
    var root = opt_sqrt(disc)
    var aux = -_nd_add(b, root if b >= Float32(0) else -root)
    var t1 = _nd_div(aux, a)
    var t2 = _nd_div(c, aux) if aux != Float32(0) else -t1
    least = opt_min(t1, t2)
    most = opt_max(t1, t2)
    for i in range(rows):  # small-loop(over the slacks)
        if kind[i] == Float32(0):
            continue
        var di = d[n + i]
        var room = _nd_sub(floor_, z[n + i])
        comptime if USED:
            room = _nd_sub(room, used[n + i])
        if di == Float32(0):
            if room > Float32(0):
                return False
        elif di > Float32(0):
            least = opt_max(least, _nd_div(room, di))
        else:
            most = opt_min(most, _nd_div(room, di))
    if not line:
        if most < Float32(0) or least > Float32(1):
            return False
        least = opt_max(least, Float32(0))
        most = opt_min(most, Float32(1))
    return least <= most


@always_inline
def _inside(v: PF, n: Int, rows: Int, kind: PF, used: PF, floor_: Float32) -> Bool:
    """Every slack word of used + v at least floor_."""
    for i in range(rows):  # small-loop(over the slacks)
        if kind[i] != Float32(0) and _nd_add(used[n + i], v[n + i]) < floor_:
            return False
    return True


def _normal_step(C: PF, s: PF, M: PF, n: Int, rows: Int, kind: PF, c: PF, radius: Float32, floor_: Float32, dn: PF,
                 newton: PF, cauchy: PF, y: PF, u: PF):
    """scipy's `modified_dogleg`: dn, the least |A d + c| along the two paths to the least-norm Newton point -A'(A
    A')^-1 c inside the ball and the slacks' floor."""
    var size = n + rows
    for i in range(rows):  # small-loop(over the rows)
        y[i] = -c[i]
    opt_cholesky_solve(M, rows, y)
    _apply_t(C, s, n, rows, y, newton)
    var low = True
    for i in range(rows):  # small-loop(over the slacks)
        if kind[i] != Float32(0) and newton[n + i] < floor_:
            low = False
    if low and _norm(newton, size) <= radius:
        _copy(dn, newton, size)
        return
    _apply_t(C, s, n, rows, c, cauchy)
    _apply(C, s, n, rows, cauchy, y)
    var t = _nd_div(-opt_dot(cauchy, cauchy, size), opt_dot(y, y, rows))
    for j in range(size):  # small-loop(over the unknowns)
        cauchy[j] = _nd_mul(t, cauchy[j])
        dn[j] = _nd_sub(newton[j], cauchy[j])  # the direction from the Cauchy point
    var least = Float32(0)
    var most = Float32(0)
    if _reach[False](cauchy, dn, dn, n, rows, kind, floor_, radius, False, least, most):
        for j in range(size):  # small-loop(over the unknowns)
            cauchy[j] = _nd_add(cauchy[j], _nd_mul(most, dn[j]))
    else:
        for j in range(size):  # small-loop(over the unknowns)
            dn[j] = Float32(0)
        if not _reach[False](dn, cauchy, dn, n, rows, kind, floor_, radius, False, least, most):
            most = Float32(0)
        for j in range(size):  # small-loop(over the unknowns)
            cauchy[j] = _nd_mul(most, cauchy[j])
    for j in range(size):  # small-loop(over the unknowns)
        dn[j] = Float32(0)
    if not _reach[False](dn, newton, dn, n, rows, kind, floor_, radius, False, least, most):
        most = Float32(0)
    for j in range(size):  # small-loop(over the unknowns)
        dn[j] = _nd_mul(most, newton[j])
    _apply(C, s, n, rows, cauchy, y)
    _apply(C, s, n, rows, dn, u)
    for i in range(rows):  # small-loop(over the rows)
        y[i] = _nd_add(y[i], c[i])
        u[i] = _nd_add(u[i], c[i])
    if _norm(y, rows) < _norm(u, rows):
        _copy(dn, cauchy, size)


def _barrier_value(f: Float32, mu: Float32, s: PF, kind: PF, rows: Int) -> Float32:
    """f - mu sum log s over the inequalities; inf when a slack is not positive."""
    var v = f
    for i in range(rows):  # small-loop(over the rows, ascending)
        if kind[i] != Float32(0):
            if not (s[i] > Float32(0)):
                return _nd_inf()
            v = _nd_sub(v, _nd_mul(mu, ftz(identical_log(s[i]))))
    return v


@always_inline
def _slack_curves(mu: Float32, s: PF, v: PF, kind: PF, rows: Int, hs: PF):
    """scipy's `lagrangian_hessian_s`: the scaled Hessian of the slacks, v s where v > 0, else mu."""
    for i in range(rows):  # small-loop(over the rows)
        hs[i] = Float32(0)
        if kind[i] != Float32(0):
            hs[i] = _nd_mul(v[i], s[i]) if v[i] > Float32(0) else mu


def opt_trust_constr(x: PF, n: Int, kind_: Int, A: PF, b: PF, m: Int, alpha: Float32, Cb: PF, meq: Int, mineq: Int,
                     maxiter: Int, pf: PF, ws: PF, jac: PF, info: PF):
    """The method from x (in place; module note); the objective's gradient at the result in jac."""
    var cap = opt_slsqp_rows(n, meq, mineq)
    var C = ws
    var G = C + cap * n
    var M = G + cap * cap
    var at = M + cap * cap
    var rb = at
    var kind = at + cap
    var c = at + 2 * cap     # the constraints' values (a slack added)
    var cn = at + 3 * cap
    var v = at + 4 * cap     # the multipliers
    var s = at + 5 * cap
    var sn = at + 6 * cap
    var hs = at + 7 * cap
    var y = at + 8 * cap
    var xt = at + 9 * cap
    var gt = xt + n
    var wide = n + cap
    var g = gt + n           # the scaled gradient of the barrier function
    var dn = g + wide
    var d = g + 2 * wide     # dt, then dn + dt
    var r = g + 3 * wide
    var p = g + 4 * wide
    var hp = g + 5 * wide
    var next = g + 6 * wide
    var held = g + 7 * wide  # the last tangential step inside the slacks' floor
    var u = g + 8 * wide
    var newton = g + 9 * wide
    var cauchy = g + 10 * wide
    var words = max(m, 1)
    var state = g + 11 * wide
    var other = state + words
    var work = state + 2 * words
    var rows = _rows[True](Cb, n, meq, mineq, C, rb, kind)
    var size = n + rows
    var inner = 0            # the inequalities
    var largest = Float32(1)
    for i in range(rows):  # small-loop(over the rows): C C', once
        if kind[i] != Float32(0):
            inner += 1
        largest = opt_max(largest, opt_abs(rb[i]))
        for j in range(rows):  # small-loop(over one row)
            G[i * rows + j] = opt_dot(C + i * n, C + j * n, n)
    var free = max(n + inner - rows, 0)  # the null space's dimension: scipy's n - m
    var f = _fg(kind_, x, n, A, b, m, alpha, jac, state)
    var nfev = 1
    var nhev = 0
    var steps = 0
    for i in range(rows):  # small-loop(over the rows): scipy's first slacks, max(-1.5 c, 1)
        var ci = _nd_sub(opt_dot(C + i * n, x, n), rb[i])
        s[i] = opt_max(_nd_mul(Float32(-1.5), ci), Float32(1)) if kind[i] != Float32(0) else Float32(0)
        c[i] = _nd_add(ci, s[i])
    var mu = pf[XF_BARRIER] if inner > 0 else Float32(0)
    var tolerance = pf[XF_BARRIER_START] if inner > 0 else Float32(0)
    var barrier_tol = opt_max(pf[XF_BARRIER_TOL], BARRIER_FLOOR)
    var radius = pf[XF_RADIUS]
    var penalty = pf[XF_PENALTY]
    var steepest = opt_norm_inf(jac, n)
    var value = _barrier_value(f, mu, s, kind, rows)
    var fresh = True  # x moved, or the barrier: the factor, the multipliers and the gradient are formed again
    var optimality = Float32(0)
    var violation = Float32(0)
    var sub_opt = Float32(0)
    var sub_viol = Float32(0)
    var it = 0
    var status = TC_MAXITER
    while True:  # small-loop(over the iterations, at most maxiter: a setting)
        it += 1
        if fresh:
            _copy(g, jac, n)
            for i in range(rows):  # small-loop(over the rows)
                g[n + i] = -mu if kind[i] != Float32(0) else Float32(0)
            if rows > 0:
                _factor(G, s, rows, M)
                _apply(C, s, n, rows, g, v)
                opt_cholesky_solve(M, rows, v)
            for i in range(rows):  # small-loop(over the rows)
                v[i] = -v[i]
            _slack_curves(mu, s, v, kind, rows, hs)
            _apply_t(C, s, n, rows, v, u)
            optimality = Float32(0)
            for j in range(n):  # small-loop(over the variables): the Lagrangian's gradient
                optimality = opt_max(optimality, opt_abs(_nd_add(g[j], u[j])))
            sub_opt = optimality
            violation = Float32(0)
            sub_viol = Float32(0)
            for i in range(rows):  # small-loop(over the rows)
                sub_opt = opt_max(sub_opt, opt_abs(_nd_add(g[n + i], u[n + i])))
                sub_viol = opt_max(sub_viol, opt_abs(c[i]))
                var ci = _nd_sub(opt_dot(C + i * n, x, n), rb[i])
                violation = opt_max(violation, opt_abs(ci) if kind[i] == Float32(0) else ci)
            fresh = False
        var xn = opt_norm_inf(x, n)
        var gtol = opt_max(pf[XF_GTOL], _nd_mul(GRAD_NOISE, steepest))                        # C3
        var vtol = opt_max(pf[XF_GTOL], _nd_mul(GRAD_NOISE, opt_max(largest, xn)))
        var xtol = opt_max(pf[XF_XTOL], _nd_mul(WOLFE_NOISE, opt_max(Float32(1), xn)))
        var last = mu <= barrier_tol
        if optimality < gtol and violation < vtol and last:
            status = TC_GTOL
            break
        if radius < xtol and last:
            status = TC_XTOL
            break
        if it >= maxiter:
            status = TC_MAXITER
            break
        if inner > 0 and not last and (radius < xtol or (sub_opt < opt_max(tolerance, gtol)
                                                         and sub_viol < opt_max(tolerance, vtol))):
            # the next barrier problem
            radius = opt_max(pf[XF_RADIUS], _nd_mul(Float32(5), radius))
            penalty = pf[XF_PENALTY]
            mu = _nd_mul(BARRIER_DECAY, mu)
            tolerance = _nd_mul(BARRIER_DECAY, tolerance)
            value = _barrier_value(f, mu, s, kind, rows)
            fresh = True
            it -= 1
            continue
        # the normal step
        var dn_size = Float32(0)
        for j in range(size):  # small-loop(over the unknowns)
            dn[j] = Float32(0)
        if rows > 0 and opt_norm_inf(c, rows) > Float32(0):
            _normal_step(C, s, M, n, rows, kind, c, _nd_mul(Float32(0.8), radius), _nd_mul(Float32(-0.5), BOUNDARY), dn,
                         newton, cauchy, y, u)
            dn_size = _norm(dn, size)
        # the tangential step: conjugate gradients on 1/2 d'H d + (H dn + g)'d in A's null space
        if dn_size > Float32(0):
            opt_hessian_product(kind_, x, n, A, b, m, alpha, state, dn, hp, work)
            nhev += 1
            for i in range(rows):  # small-loop(over the rows)
                hp[n + i] = _nd_mul(hs[i], dn[n + i])
        else:  # no normal step (no rows, or every one is met): H 0 is 0, and no product forms it
            for j in range(size):  # small-loop(over the unknowns)
                hp[j] = Float32(0)
        for j in range(size):  # small-loop(over the unknowns)
            r[j] = _nd_add(hp[j], g[j])
            d[j] = Float32(0)
            held[j] = Float32(0)
        _project(C, s, M, n, rows, r, y, u)
        for j in range(size):  # small-loop(over the unknowns)
            p[j] = -r[j]
        var reach = opt_sqrt(opt_max(Float32(0), _nd_sub(_nd_mul(radius, radius), _nd_mul(dn_size, dn_size))))
        var rr = opt_dot(r, r, size)
        var stop = opt_min(_nd_mul(Float32(0.01), opt_sqrt(rr)), _nd_mul(Float32(0.1), rr))
        var least = Float32(0)
        var most = Float32(0)
        for _ in range(free):  # small-loop(over the conjugate directions, at most the null space's dimension)
            if not (rr > stop) or rr == Float32(0):
                break
            steps += 1
            opt_hessian_product(kind_, x, n, A, b, m, alpha, state, p, hp, work)
            nhev += 1
            for i in range(rows):  # small-loop(over the rows)
                hp[n + i] = _nd_mul(hs[i], p[n + i])
            var curv = opt_dot(p, hp, size)
            if not (curv > Float32(0)):
                if _reach[True](d, p, dn, n, rows, kind, -BOUNDARY, reach, True, least, most):
                    for j in range(size):  # small-loop(over the unknowns)
                        d[j] = _nd_add(d[j], _nd_mul(most, p[j]))
                break
            var t = _nd_div(rr, curv)
            for j in range(size):  # small-loop(over the unknowns)
                u[j] = _nd_mul(t, p[j])
                next[j] = _nd_add(d[j], u[j])
            if _norm(next, size) >= reach:
                if _reach[True](d, u, dn, n, rows, kind, -BOUNDARY, reach, False, least, most):
                    for j in range(size):  # small-loop(over the unknowns)
                        d[j] = _nd_add(d[j], _nd_mul(most, u[j]))
                break
            if not _inside(next, n, rows, kind, dn, -BOUNDARY):
                if _reach[True](d, u, dn, n, rows, kind, -BOUNDARY, reach, False, least, most):
                    for j in range(size):  # small-loop(over the unknowns)
                        held[j] = _nd_add(d[j], _nd_mul(most, u[j]))
            _copy(d, next, size)
            for j in range(size):  # small-loop(over the unknowns)
                r[j] = _nd_add(r[j], _nd_mul(t, hp[j]))
            _project(C, s, M, n, rows, r, y, u)
            var after = opt_dot(r, r, size)
            var beta = _nd_div(after, rr)
            for j in range(size):  # small-loop(over the unknowns)
                p[j] = _nd_sub(_nd_mul(beta, p[j]), r[j])
            rr = after
        if not _inside(d, n, rows, kind, dn, -BOUNDARY):
            _copy(d, held, size)
        for j in range(size):  # small-loop(over the unknowns): the whole step
            d[j] = _nd_add(dn[j], d[j])
        for i in range(rows):  # small-loop(over the slacks): the rounding of the step to the floor
            d[n + i] = opt_max(d[n + i], -BOUNDARY)
        # the model's fall and the penalty
        opt_hessian_product(kind_, x, n, A, b, m, alpha, state, d, hp, work)
        nhev += 1
        for i in range(rows):  # small-loop(over the rows)
            hp[n + i] = _nd_mul(hs[i], d[n + i])
        var model = _nd_add(_nd_mul(Float32(0.5), opt_dot(d, hp, size)), opt_dot(g, d, size))
        _apply(C, s, n, rows, d, y)
        for i in range(rows):  # small-loop(over the rows)
            y[i] = _nd_add(y[i], c[i])
        var size_c = _norm(c, rows)
        var gain = opt_max(Float32(1.0e-16), _nd_sub(size_c, _norm(y, rows)))
        var previous = penalty
        if model > Float32(0):
            penalty = opt_max(penalty, _nd_div(model, _nd_mul(Float32(0.7), gain)))
        var predicted = _nd_add(-model, _nd_mul(penalty, gain))
        # the trial point
        for j in range(n):  # small-loop(over the variables)
            xt[j] = _nd_add(x[j], d[j])
        for i in range(rows):  # small-loop(over the rows)
            sn[i] = _nd_add(s[i], _nd_mul(s[i], d[n + i]))
            cn[i] = _nd_add(_nd_sub(opt_dot(C + i * n, xt, n), rb[i]), sn[i])
        var ft = _fg(kind_, xt, n, A, b, m, alpha, gt, other)
        nfev += 1
        var trial = _barrier_value(ft, mu, sn, kind, rows)
        var fallen = _nd_sub(_nd_add(value, _nd_mul(penalty, size_c)),
                             _nd_add(trial, _nd_mul(penalty, _norm(cn, rows))))
        var ratio = _nd_div(fallen, predicted)
        var length = _norm(d, size)
        if predicted <= _nd_mul(WOLFE_NOISE, opt_abs(value)) and opt_abs(fallen) <= _nd_mul(
                Float32(4), _nd_mul(WOLFE_NOISE, opt_abs(value))) and length > Float32(0):
            ratio = Float32(1)  # both falls are below float32's resolution of the value: the model is trusted
            radius = _nd_mul(Float32(0.5), radius)  # and the radius ends the solve if nothing else does
        elif ratio >= Float32(0.9):
            radius = opt_max(radius, _nd_mul(Float32(7), length))
        elif ratio >= Float32(0.3):
            radius = opt_max(radius, _nd_mul(Float32(2), length))
        elif not (ratio >= SUFFICIENT):
            var cut = _nd_mul(_nd_div(Float32(1), _nd_sub(Float32(1), ratio)), length)
            if cut >= _nd_mul(Float32(0.5), radius):
                radius = _nd_mul(Float32(0.5), radius)
            elif cut >= _nd_mul(Float32(0.1), radius):
                radius = cut
            else:
                radius = _nd_mul(Float32(0.1), radius)
        if ratio >= SUFFICIENT:
            _copy(x, xt, n)
            _copy(jac, gt, n)
            _copy(s, sn, rows)
            _copy(c, cn, rows)
            f = ft
            value = trial
            steepest = opt_max(steepest, opt_norm_inf(jac, n))
            fresh = True
            var swap = state
            state = other
            other = swap
        else:
            penalty = previous
    if status != TC_MAXITER:
        var vtol = opt_max(pf[XF_GTOL], _nd_mul(GRAD_NOISE, opt_max(largest, opt_norm_inf(x, n))))
        if violation > vtol:
            status = TC_VIOLATED
    _finish(info, status, it, nfev, nfev, f)
    info[XI_NHEV] = Float32(nhev)
    info[XI_CG] = Float32(steps)
    info[XI_OPTIMALITY] = optimality
    info[XI_VIOLATION] = violation
    info[XI_RADIUS] = radius
    info[XI_PENALTY] = penalty
    info[XI_BARRIER] = mu
