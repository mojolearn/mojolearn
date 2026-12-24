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
  C2 scipy's second-order correction is computed for RULES alone: a linear constraint has no second-order error.
  C3 FLOAT32'S RESOLUTION. A tolerance is at least what float32 resolves: gtol 2^-20 of the largest gradient seen
     (N7 of optimize/min_methods_body.mojo), the violation 2^-20 of max(1, |r|, |C| |x|), xtol 2^-22 max(1, |x|),
     barrier_tol 1e-7. So scipy's defaults of 1e-8 end the solve there and not at maxiter.
  C4 with inequalities, status 1 (gtol) also asks for a barrier parameter at its tolerance: the Lagrangian's gradient
     in x is small at the minimum of every barrier problem, not of the last alone.

THREE COMPILE-TIME WORDS (lane w813; minimize's linear problems with the exact Hessian have none of them, whose body is
what it was):
  RULES  constraints that are programs too, `eq` (every value 0) and `iq` (every value at least 0): rows after the linear
         ones. Their coefficients are the programs' exact Jacobians, formed again where x moved, with C C'; the
         Lagrangian's Hessian has their own, exact, by the programs' reverse sweep weighted by the multipliers
         (usermodel/eval.mojo `um_hessian_product`); and C2's correction is computed (scipy's, reference [2] p. 892).
         A value of iq that keep_feasible holds inside (kind 2, scipy's enforce_feasibility; Nocedal and Wright, p. 576) has
         the slack -c_i(x) itself at every point, so the barrier is infinite outside and no such step is accepted; x0
         outside one ends the solve before its first step (TC_OUTSIDE).
  DIFF   (lane w829) the objective's Hessian, or a program's Jacobian or second derivatives, are scipy's finite differences
         '2-point' and '3-point' (optimize/difference_body.mojo), each part by a scheme of its own.
  QUASI  the objective's Hessian is a matrix B kept by the BFGS or the SR1 formula (scipy's hess=BFGS(), hess=SR1()):
         `_quasi_update` after every accepted step, the formulas of optimize/quasi_newton_entry.mojo in float32 on a
         unit's own words: a problem of the call is one unit on the column asked for, so every problem's matrix is
         updated there, side by side. (That file updates ONE float64 matrix of a caller's own iteration, its rows side
         by side, by the steps of optimize/quasi_newton_run.mojo, lane w809; the two are one rule in two shapes of
         work, a unit's serial float32 words here and a call's float64 words there, and the rule's cases, the skip, the
         damping and the new start of an indefinite matrix, are stated once in SciPy's update, which both follow.)
"""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf, identical_log, ftz
from optimize.difference_body import (
    DF_EQ_HESS, DF_EQ_JAC, DF_HESS, DF_IQ_JAC, DIFF_EXACT, OBJ_WEIGHED, difference_column, difference_product, rule_weigh,
)
from optimize.linalg_body import (
    PF, opt_abs, opt_sqrt, opt_max, opt_min, opt_norm_inf, opt_dot, opt_dot_strided, opt_cholesky, opt_cholesky_solve,
)
from optimize.min_methods_body import _fg, _copy, _finish, GRAD_NOISE, WOLFE_NOISE
from optimize.objective_body import opt_hessian_product
from optimize.slsqp_body import _rows, opt_slsqp_rows
from optimize.words import (
    XF_GTOL, XF_XTOL, XF_RADIUS, XF_PENALTY, XF_BARRIER, XF_BARRIER_START, XF_BARRIER_TOL, XI_NHEV, XI_CG,
    XI_OPTIMALITY, XI_VIOLATION, XI_RADIUS, XI_PENALTY, XI_BARRIER, TC_MAXITER, TC_GTOL, TC_XTOL, TC_VIOLATED,
    TC_OUTSIDE,
)
from usermodel.eval import um_header, um_hessian_product, um_jacobian_column, um_outputs, um_read_inputs
from usermodel.words import UH_SLOTS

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


# ---------------------------------------------------------------- RULES and QUASI (module note)

# ---- QUASI's settings: these words, then the n x n matrix init_scale gives where QF_FORM is 2
comptime QF_SR1 = 0        # 1: the SR1 formula, else BFGS
comptime QF_FORM = 1       # init_scale: 0 'auto', 1 the number QF_SCALE, 2 a matrix
comptime QF_SCALE = 2
comptime QF_DAMP = 3       # BFGS: exception_strategy 'damp_update'
comptime QF_LEAST = 4      # BFGS: min_curvature; SR1: min_denominator
comptime QF_LEN = 5


@always_inline
def opt_trust_rules_scratch(n: Int, m: Int, meq: Int, mineq: Int, neq: Int, niq: Int, rule_words: Int) -> Int:
    """`opt_trust_constr_scratch` with the programs' rows (neq and niq values), then what RULES and QUASI hold.
    `rule_words`: 2 S of the larger program."""
    var rules = neq + niq
    var rows = opt_slsqp_rows(n, meq, mineq) + rules
    return (opt_trust_constr_scratch(n, m, meq, mineq + rules) + 2 * rows + 5 * rule_words + rules + n + n * n + 2 * n)


@always_inline
def _rule_raw(eq: PF, neq: Int, es: PF, iq: PF, niq: Int, iw: PF, x: PF, dst: PF):
    """The program rows' values at x, 0 or at most 0 where they hold; `es`, `iw`: each program's words, left as the
    evaluation at x."""
    if neq > 0:
        um_outputs(eq, es, x, dst)
    if niq > 0:
        um_outputs(iq, iw, x, dst + neq)
        for i in range(niq):  # small-loop(over the program's values)
            dst[neq + i] = -dst[neq + i]


@always_inline
def _rule_matrix[DIFF: Bool](plan: PF, count: Int, scr: PF, tan: PF, col: PF, n: Int, sign: Bool, C: PF, scheme: PF,
                             x: PF, spare: PF):
    """`count` rows of coefficients, the program's Jacobian at the point `scr` was evaluated at, x (`sign`: negated). DIFF:
    by the difference `scheme[0]`, unless that is DIFF_EXACT."""
    for k in range(n):  # small-loop(over the variables: a forward sweep each, or a difference's evaluations)
        comptime if DIFF:
            if scheme[0] != Float32(DIFF_EXACT):
                difference_column(Int(scheme[0]), plan, x, n, k, scr, tan, spare, col, count)
            else:
                um_jacobian_column(plan, scr, tan, k, col)
        else:
            um_jacobian_column(plan, scr, tan, k, col)
        for i in range(count):  # small-loop(over the program's values)
            C[i * n + k] = -col[i] if sign else col[i]


@always_inline
def _curved[RULES: Bool, QUASI: Bool, DIFF: Bool](
    kind_: Int, x: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32, state: PF, v: PF, hp: PF, work: PF, B: PF, eq: PF,
    neq: Int, es: PF, iq: PF, niq: Int, iw: PF, tan: PF, part: PF, g: PF, weights: PF, schemes: PF, spare: PF):
    """hp = the Lagrangian's Hessian in x times v: the objective's (exact, or QUASI's matrix) and the programs'. DIFF: the
    parts `schemes` (difference_body.mojo DF_*) names are differences of gradients; `weights`: the programs' multipliers."""
    comptime if QUASI:
        for j in range(n):  # small-loop(over the variables)
            hp[j] = opt_dot(B + j * n, v, n)
    else:
        comptime if DIFF:
            var scheme = Int(schemes[DF_HESS])
            if scheme != DIFF_EXACT:
                difference_product(scheme, kind_, x, n, A, b, m, alpha, g, v, hp, work, spare)
            else:
                opt_hessian_product(kind_, x, n, A, b, m, alpha, state, v, hp, work)
        else:
            opt_hessian_product(kind_, x, n, A, b, m, alpha, state, v, hp, work)
    comptime if RULES:
        for which in range(2):  # small-loop(the two programs)
            var count = neq if which == 0 else niq
            if count == 0:
                continue
            var plan = eq if which == 0 else iq
            var held = es if which == 0 else iw
            var exact = True
            comptime if DIFF:
                var scheme = Int(schemes[DF_EQ_HESS + which])
                if scheme != DIFF_EXACT:  # J(x)'w is the adjoints' part of `held` (rule_weigh)
                    exact = False
                    um_read_inputs(plan, held + um_header(plan, UH_SLOTS), spare + n)
                    difference_product(scheme, OBJ_WEIGHED, x, n, plan, weights + which * neq, count,
                                       Float32(1 if which == 0 else -1), spare + n, v, part, tan, spare)
            if exact:
                um_hessian_product(plan, held, tan, v, part)
            for j in range(n):  # small-loop(over the variables)
                hp[j] = _nd_add(hp[j], part[j])


@always_inline
def _add_outer(B: PF, n: Int, u: PF, w: PF, by: Float32):
    """B + by (u w' + w u') / 2, symmetric to the bit."""
    for i in range(n):  # small-loop(over the rows)
        for j in range(n):  # small-loop(over one row)
            var cross = _nd_add(_nd_mul(u[i], w[j]), _nd_mul(w[i], u[j]))
            B[i * n + j] = _nd_add(B[i * n + j], _nd_mul(by, _nd_mul(Float32(0.5), cross)))


@always_inline
def _unit_matrix(B: PF, n: Int, by: Float32):
    for i in range(n):  # small-loop(over the rows)
        for j in range(n):  # small-loop(over one row)
            B[i * n + j] = by if i == j else Float32(0)


@always_inline
def _guess(dx: PF, dg: PF, n: Int) -> Float32:
    """scipy's `_auto_scale` of a Hessian: y'y / |y's|, 1 where that is no number."""
    var yy = opt_dot(dg, dg, n)
    var ys = opt_abs(opt_dot(dg, dx, n))
    if ys == Float32(0) or yy == Float32(0) or opt_dot(dx, dx, n) == Float32(0):
        return Float32(1)
    return _nd_div(yy, ys)


@always_inline
def _quasi_update(B: PF, n: Int, dx: PF, dg: PF, qs: PF, mw: PF, mut first: Bool):
    """scipy's `HessianUpdateStrategy.update(delta_x, delta_grad)` of BFGS or SR1 (_hessian_update_strategy.py). dg is
    written over; mw: n words."""
    var still = True
    var linear = True
    for j in range(n):  # small-loop(over the variables)
        still = still and dx[j] == Float32(0)
        linear = linear and dg[j] == Float32(0)
    if still or linear:
        return
    if first:
        if qs[QF_FORM] == Float32(2):
            _copy(B, qs + QF_LEN, n * n)
        else:
            _unit_matrix(B, n, qs[QF_SCALE] if qs[QF_FORM] == Float32(1) else _guess(dx, dg, n))
        first = False
    for i in range(n):  # small-loop(over the rows): B dx
        mw[i] = opt_dot(B + i * n, dx, n)
    if qs[QF_SR1] != Float32(0):
        for j in range(n):  # small-loop(over the variables)
            dg[j] = _nd_sub(dg[j], mw[j])
        var below = opt_dot(dx, dg, n)
        if not (opt_abs(below) <= _nd_mul(qs[QF_LEAST], _nd_mul(_norm(dx, n), _norm(dg, n)))):
            _add_outer(B, n, dg, dg, _nd_div(Float32(1), below))
        return
    var wz = opt_dot(dx, dg, n)
    var wbw = opt_dot(mw, dx, n)
    if not (wbw > Float32(0)):  # a matrix that rounding made indefinite begins anew
        _unit_matrix(B, n, _guess(dx, dg, n))
        for i in range(n):  # small-loop(over the rows)
            mw[i] = opt_dot(B + i * n, dx, n)
        wbw = opt_dot(mw, dx, n)
    if wz <= _nd_mul(qs[QF_LEAST], wbw):
        if qs[QF_DAMP] == Float32(0):
            return
        var share = _nd_div(_nd_sub(Float32(1), qs[QF_LEAST]), _nd_sub(Float32(1), _nd_div(wz, wbw)))
        for j in range(n):  # small-loop(over the variables)
            dg[j] = _nd_add(_nd_mul(share, dg[j]), _nd_mul(_nd_sub(Float32(1), share), mw[j]))
        wz = opt_dot(dx, dg, n)
    _add_outer(B, n, dg, dg, _nd_div(Float32(1), wz))
    _add_outer(B, n, mw, mw, _nd_div(Float32(-1), wbw))


@always_inline
def opt_trust_constr(x: PF, n: Int, kind_: Int, A: PF, b: PF, m: Int, alpha: Float32, Cb: PF, meq: Int, mineq: Int,
                     maxiter: Int, pf: PF, ws: PF, jac: PF, info: PF):
    """`opt_trust_constr_ruled` with linear constraints and the objective's own Hessian: the rest is compiled out."""
    opt_trust_constr_ruled[False, False, False](x, n, kind_, A, b, m, alpha, Cb, meq, mineq, maxiter, pf, ws, jac, info, A,
                                                0, A, 0, 0, A, A, A)


def opt_trust_constr_ruled[RULES: Bool, QUASI: Bool, DIFF: Bool](
    x: PF, n: Int, kind_: Int, A: PF, b: PF, m: Int, alpha: Float32, Cb: PF, meq: Int, mineq: Int, maxiter: Int, pf: PF,
    ws: PF, jac: PF, info: PF, eq: PF, neq: Int, iq: PF, niq: Int, rule_words: Int, qs: PF, keep: PF, schemes: PF):
    """The method from x (in place; module note); the objective's gradient at the result in jac. RULES: the plans eq (neq
    values) and iq (niq), 2 S of the larger in `rule_words`, `keep` a word a value of iq (not 0: kept inside). QUASI: its
    settings `qs` (QF_*). DIFF: the derivatives that are finite differences, `schemes` (difference_body.mojo DF_*); their
    spare vectors are the trial point's (xt, then gt)."""
    var rules = neq + niq if RULES else 0
    var cap = opt_slsqp_rows(n, meq, mineq) + rules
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
    var raw = work + words   # RULES: the rows' values without slacks at x, and at the trial point
    var rawn = raw + cap
    var es = rawn + cap      # RULES: the programs' words at x, those at the trial point, one sweep's
    var iw = es + rule_words
    var est = iw + rule_words
    var iwt = est + rule_words
    var tan = iwt + rule_words
    var col = tan + rule_words
    var part = col + rules
    var B = part + n         # QUASI: the matrix, the change of x (and B's product), the change of the gradient
    var turn = B + n * n
    var rows = _rows[True](Cb, n, meq, mineq, C, rb, kind)
    var fixed = rows         # the linear rows; the programs' come after them
    comptime if RULES:
        for i in range(rules):  # small-loop(over the programs' values)
            kind[rows + i] = Float32(0) if i < neq else Float32(1)
            rb[rows + i] = Float32(0)
        for i in range(niq):  # small-loop(over the inequalities' values)
            if keep[i] != Float32(0):
                kind[rows + neq + i] = Float32(2)
        rows += rules
        _rule_raw(eq, neq, es, iq, niq, iw, x, raw + fixed)
        if neq > 0:
            _rule_matrix[DIFF](eq, neq, es, tan, col, n, False, C + fixed * n, schemes + DF_EQ_JAC, x, xt)
        if niq > 0:
            _rule_matrix[DIFF](iq, niq, iw, tan, col, n, True, C + (fixed + neq) * n, schemes + DF_IQ_JAC, x, xt)
    var first = True         # QUASI: no update yet
    comptime if QUASI:
        _unit_matrix(B, n, Float32(1))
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
        var ci: Float32
        comptime if RULES:
            if i < fixed:
                raw[i] = _nd_sub(opt_dot(C + i * n, x, n), rb[i])
            ci = raw[i]
        else:
            ci = _nd_sub(opt_dot(C + i * n, x, n), rb[i])
        s[i] = opt_max(_nd_mul(Float32(-1.5), ci), Float32(1)) if kind[i] != Float32(0) else Float32(0)
        comptime if RULES:
            if kind[i] == Float32(2):
                s[i] = -ci
                if not (ci <= Float32(0)):
                    _finish(info, TC_OUTSIDE, 0, nfev, nfev, f)
                    return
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
            comptime if RULES:  # the programs' part of the Lagrangian's Hessian, for `_curved`
                if neq > 0:
                    rule_weigh(eq, neq, es, v + fixed, False)
                if niq > 0:
                    rule_weigh(iq, niq, iw, v + fixed + neq, True)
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
                var ci: Float32
                comptime if RULES:
                    ci = raw[i]
                else:
                    ci = _nd_sub(opt_dot(C + i * n, x, n), rb[i])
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
            _curved[RULES, QUASI, DIFF](kind_, x, n, A, b, m, alpha, state, dn, hp, work, B, eq, neq, es, iq, niq, iw, tan,
                                        part, jac, v + fixed, schemes, xt)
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
            _curved[RULES, QUASI, DIFF](kind_, x, n, A, b, m, alpha, state, p, hp, work, B, eq, neq, es, iq, niq, iw, tan,
                                        part, jac, v + fixed, schemes, xt)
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
        _curved[RULES, QUASI, DIFF](kind_, x, n, A, b, m, alpha, state, d, hp, work, B, eq, neq, es, iq, niq, iw, tan, part,
                                    jac, v + fixed, schemes, xt)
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
            comptime if RULES:
                if i < fixed:
                    rawn[i] = _nd_sub(opt_dot(C + i * n, xt, n), rb[i])
            else:
                cn[i] = _nd_add(_nd_sub(opt_dot(C + i * n, xt, n), rb[i]), sn[i])
        comptime if RULES:
            _rule_raw(eq, neq, est, iq, niq, iwt, xt, rawn + fixed)
            for i in range(rows):  # small-loop(over the rows)
                if kind[i] == Float32(2):
                    sn[i] = -rawn[i]
                cn[i] = _nd_add(rawn[i], sn[i])
        var ft = _fg(kind_, xt, n, A, b, m, alpha, gt, other)
        nfev += 1
        var trial = _barrier_value(ft, mu, sn, kind, rows)
        var fallen = _nd_sub(_nd_add(value, _nd_mul(penalty, size_c)),
                             _nd_add(trial, _nd_mul(penalty, _norm(cn, rows))))
        var ratio = _nd_div(fallen, predicted)
        comptime if RULES:  # C2: a step refused for the constraints' curvature is tried again with its error taken back
            if rows > 0 and not (ratio >= SUFFICIENT):
                for j in range(size):  # small-loop(over the unknowns): the tangential part
                    u[j] = _nd_sub(d[j], dn[j])
                if dn_size <= _nd_mul(Float32(0.1), _norm(u, size)):
                    for i in range(rows):  # small-loop(over the rows)
                        y[i] = -cn[i]
                    opt_cholesky_solve(M, rows, y)
                    _apply_t(C, s, n, rows, y, newton)
                    var t = Float32(1)
                    for i in range(rows):  # small-loop(over the slacks): inside their floor
                        var di = newton[n + i]
                        if kind[i] != Float32(0) and di < Float32(0):
                            t = opt_min(t, opt_max(_nd_div(_nd_sub(-BOUNDARY, d[n + i]), di), Float32(0)))
                    for j in range(n):  # small-loop(over the variables)
                        xt[j] = _nd_add(x[j], _nd_add(d[j], _nd_mul(t, newton[j])))
                    _rule_raw(eq, neq, est, iq, niq, iwt, xt, rawn + fixed)
                    for i in range(rows):  # small-loop(over the rows)
                        sn[i] = _nd_add(s[i], _nd_mul(s[i], _nd_add(d[n + i], _nd_mul(t, newton[n + i]))))
                        if i < fixed:
                            rawn[i] = _nd_sub(opt_dot(C + i * n, xt, n), rb[i])
                        if kind[i] == Float32(2):
                            sn[i] = -rawn[i]
                        cn[i] = _nd_add(rawn[i], sn[i])
                    ft = _fg(kind_, xt, n, A, b, m, alpha, gt, other)
                    nfev += 1
                    trial = _barrier_value(ft, mu, sn, kind, rows)
                    var again = _nd_sub(_nd_add(value, _nd_mul(penalty, size_c)),
                                        _nd_add(trial, _nd_mul(penalty, _norm(cn, rows))))
                    if _nd_div(again, predicted) >= SUFFICIENT:
                        fallen = again
                        ratio = _nd_div(again, predicted)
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
            comptime if QUASI:
                for j in range(n):  # small-loop(over the variables)
                    turn[j] = _nd_sub(xt[j], x[j])
                    turn[n + j] = _nd_sub(gt[j], jac[j])
                _quasi_update(B, n, turn, turn + n, qs, u, first)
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
            comptime if RULES:  # the programs at the new point: their values, their words, the rows and C C'
                _copy(raw, rawn, rows)
                var moved = es
                es = est
                est = moved
                moved = iw
                iw = iwt
                iwt = moved
                if neq > 0:
                    _rule_matrix[DIFF](eq, neq, es, tan, col, n, False, C + fixed * n, schemes + DF_EQ_JAC, x, xt)
                if niq > 0:
                    _rule_matrix[DIFF](iq, niq, iw, tan, col, n, True, C + (fixed + neq) * n, schemes + DF_IQ_JAC, x, xt)
                for i in range(fixed, rows):  # small-loop(over the programs' rows)
                    for j in range(rows):  # small-loop(over the rows)
                        G[i * rows + j] = opt_dot(C + i * n, C + j * n, n)
                        G[j * rows + i] = G[i * rows + j]
        else:
            penalty = previous
    if status != TC_MAXITER:
        var vtol = opt_max(pf[XF_GTOL], _nd_mul(GRAD_NOISE, opt_max(largest, opt_norm_inf(x, n))))
        if violation > vtol:
            status = TC_VIOLATED
    _finish(info, status, it, nfev, nfev, f)
    info[XI_NHEV] = Float32(0 if QUASI else nhev)  # (scipy's: a kept matrix evaluates no Hessian)
    info[XI_CG] = Float32(steps)
    info[XI_OPTIMALITY] = optimality
    info[XI_VIOLATION] = violation
    info[XI_RADIUS] = radius
    info[XI_PENALTY] = penalty
    info[XI_BARRIER] = mu
