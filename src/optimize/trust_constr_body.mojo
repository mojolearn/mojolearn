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
  C1 every product `_nd_mul`, every sum an ascending fold; each projection done twice (scipy's orthogonality
     refinement). (A A')^-1 by linalg_body's Cholesky factor of A A' (scipy's NormalEquation), where dependent rows raise the
     diagonal by 2^-20 of its largest entry, times 16 until a factor exists: the choice for every problem but one whose rows
     are given as a sparse matrix. The words of scipy's factorization_method (XF_FACTOR) go by the kind of the constraints'
     matrix (optimize/optimize_fn_entry.mojo `_factor_of`). Of a sparse one: 'NormalEquation', and 'AugmentedSystem' (the
     choice for sparse rows) the factor of [[I, A'], [A, 0]] in trust_system.mojo.
     Of a dense one: 'QRFactorization' the triangle R of A' = Q R by Givens rotations, a row of A' at a time (W. Givens, J.
     SIAM 6, 1958), so that A A' = R'R without A A' being formed, its projections by R'R and their refinement (the
     corrected seminormal equations; A. Bjorck, Linear Algebra and its Applications 88/89, 1987); 'SVDFactorization'
     the singular values and left vectors, by one-sided Jacobi rotations of that triangle's columns (M. R. Hestenes, J.
     SIAM 6, 1958), a direction whose singular value is at most 2^-20 of the largest left out (scipy's rule, at its
     1e-15). A triangle with such a small pivot goes to the SVD, as scipy's does.
  C2 scipy's second-order correction is computed for RULES alone: a linear constraint has no second-order error.
  C3 FLOAT32'S RESOLUTION. A tolerance is at least what float32 resolves: gtol 2^-20 of the largest gradient seen
     (N7 of optimize/min_methods_body.mojo), the violation 2^-20 of max(1, |r|, |C| |x|), xtol 2^-22 max(1, |x|),
     barrier_tol 1e-7. So scipy's defaults of 1e-8 end the solve there and not at maxiter.
  C4 with inequalities, status 1 (gtol) also asks for a barrier parameter at its tolerance: the Lagrangian's gradient
     in x is small at the minimum of every barrier problem, not of the last alone.

FOUR COMPILE-TIME WORDS (lane w813; minimize's linear problems with the exact Hessian have none of them, whose body is
what it was):
  RULES  constraints that are programs too, `eq` (every value 0) and `iq` (every value at least 0): rows after the linear
         ones. Their coefficients are the programs' exact Jacobians, formed again where x moved, with C C'; the
         Lagrangian's Hessian has their own, exact, by the programs' reverse sweep weighted by the multipliers
         (usermodel/eval.mojo `um_hessian_product`); and C2's correction is computed (scipy's, reference [2] p. 892).
         A value of iq that keep_feasible holds inside (kind 2, scipy's enforce_feasibility; Nocedal and Wright, p. 576) has
         the slack -c_i(x) itself at every point, so the barrier is infinite outside and no such step is accepted; x0
         outside one ends the solve before its first step (TC_OUTSIDE). A linear inequality is held the same way (lane w838:
         LinearConstraint's keep_feasible), its word of `keep` behind the values of iq.
  DIFF  (lane w829) the objective's Hessian, or a program's Jacobian or second derivatives, are scipy's finite differences
         '2-point' and '3-point' (optimize/difference_body.mojo), each part by a scheme of its own. Its marks also carry
         the bounds that keep_feasible holds: a Jacobian's steps stay inside them, and their rows are kind 2.
  LEARN  (lane w835) a constraint's second derivatives, weighted by its multipliers, are a matrix R kept by BFGS or SR1
         (scipy's NonlinearConstraint: BFGS() by default), one for the constraint's equalities and inequalities together:
         the unit matrix until it learns, which it does where scipy's VectorFunction does: at every trial point, from the
         change of the rows since the point before weighted by the multipliers of that time, and again from the same
         change when new multipliers are made. The rows are formed at every trial for it, and taken over, not formed
         again, where the trial is accepted.
  QUASI  the objective's Hessian is a matrix B kept by the BFGS or the SR1 formula (scipy's hess=BFGS(), hess=SR1()):
         optimize/kept_body.mojo's `kept_learn` at every trial point, a refused one too, as scipy's objective does (lane
         w835: it was after an accepted step alone), the formulas of optimize/quasi_newton_entry.mojo in float32 on a
         unit's own words: a problem of the call is one unit on the column asked for, so every problem's matrix is
         updated there, side by side. (That file updates ONE float64 matrix of a caller's own iteration, its rows side
         by side, by the steps of optimize/quasi_newton_run.mojo, lane w809; the two are one rule in two shapes of
         work, a unit's serial float32 words here and a call's float64 words there, and the rule's cases, the skip, the
         damping and the new start of an indefinite matrix, are stated once in SciPy's update, which both follow.)
"""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf, identical_log, ftz
from optimize.difference_body import (
    DF_EQ_HESS, DF_EQ_JAC, DF_HESS, DF_IQ_HESS, DF_IQ_JAC, DF_LEN, DF_MARKS, DIFF_EXACT, DIFF_KEPT, HOW_DIFFERENCE,
    OBJ_WEIGHED, difference_column, difference_column_of, difference_gradients, difference_product, hessian_along, rule_weigh,
)
from optimize.kept_body import kept_learn, kept_point, kept_times, kept_unit, kept_update
from optimize.linalg_body import (
    PF, opt_abs, opt_sqrt, opt_max, opt_min, opt_norm_inf, opt_dot, opt_dot_strided, opt_cholesky, opt_cholesky_solve,
)
from optimize.linalg_body import opt_copy as _copy, opt_norm2 as _norm
from optimize.asked_rules import (  # lane w1254: ASKS
    ASKED_EQ, ASKED_IQ, ASKED_OBJECTIVE, AskedPrograms, ask_rule_slopes, ask_rule_values, rules_objective,
)
from optimize.min_methods_body import _fg, _finish, GRAD_NOISE, WOLFE_NOISE
from optimize.objective_body import opt_hessian_product
from optimize.slsqp_body import _no_bound, _rows, opt_slsqp_rows
from optimize.words import (
    XF_GTOL, XF_XTOL, XF_RADIUS, XF_PENALTY, XF_BARRIER, XF_BARRIER_START, XF_BARRIER_TOL, XI_NHEV, XI_CG,
    XI_NJEV, XI_OPTIMALITY, XI_VIOLATION, XI_RADIUS, XI_PENALTY, XI_BARRIER, TC_MAXITER, TC_GTOL, TC_XTOL, TC_VIOLATED,
    TC_OUTSIDE, TF_AUGMENTED, TF_NONE, TF_NORMAL, TF_QR, TF_SVD, XF_FACTOR,
)
from optimize.trust_system import system_factor, system_project, system_rows
from usermodel.eval import um_header, um_hessian_product, um_jacobian_column, um_outputs, um_read_inputs
from usermodel.asked import ASK_RUNNING, ask_load, ask_pending, ask_store
from usermodel.words import UH_SLOTS

comptime BOUNDARY = Float32(0.995)       # the fraction of a slack one step may use
comptime BARRIER_DECAY = Float32(0.2)
comptime BARRIER_FLOOR = Float32(1.0e-7)  # C3: reasoned, not measured; it changes the answer the same on every column
comptime SUFFICIENT = Float32(1.0e-8)    # the smallest accepted ratio
comptime SVD_SWEEPS = 24                 # Jacobi's sweeps converge quadratically: a few of them turn everything


@always_inline
def opt_trust_constr_scratch(n: Int, m: Int, meq: Int, mineq: Int) -> Int:
    """Float32 words of one problem's scratch : the matrix C, A A' and its factor, 11 words an unknown, 9 a
    row, 2 n-vectors, and three blocks of the objective's m words."""
    var rows = opt_slsqp_rows(n, meq, mineq)
    return rows * n + 2 * rows * rows + 11 * (n + rows) + 9 * rows + 2 * n + 3 * max(m, 1)


@always_inline
def _apply(C: PF, s: PF, n: Int, rows: Int, v: PF, dst: PF):
    """dst = A v (a word a row)."""
    for i in range(rows):  # small-loop(over the rows)
        dst[unsafe_offset=i] = _nd_add(opt_dot(C.unsafe_offset(i * n), v, n), _nd_mul(s[unsafe_offset=i], v[unsafe_offset=n + i]))


@always_inline
def _apply_t(C: PF, s: PF, n: Int, rows: Int, y: PF, dst: PF):
    """dst = A'y (a word an unknown)."""
    for j in range(n):  # small-loop(over the variables)
        dst[unsafe_offset=j] = opt_dot_strided(C.unsafe_offset(j), n, y, rows)
    for i in range(rows):  # small-loop(over the slacks)
        dst[unsafe_offset=n + i] = _nd_mul(s[unsafe_offset=i], y[unsafe_offset=i])


def _factor(G: PF, s: PF, rows: Int, M: PF):
    """The Cholesky factor of A A' = C C' + diag(s^2) into M (C1); G holds C C'."""
    var top = Float32(0)
    for i in range(rows):  # small-loop(over the rows)
        top = opt_max(top, _nd_add(G[unsafe_offset=i * rows + i], _nd_mul(s[unsafe_offset=i], s[unsafe_offset=i])))
    var lift = Float32(0)
    for _ in range(12):  # small-loop(over the lifts of the diagonal)
        for i in range(rows):  # small-loop(over the rows)
            for j in range(rows):  # small-loop(over one row)
                M[unsafe_offset=i * rows + j] = G[unsafe_offset=i * rows + j]
            M[unsafe_offset=i * rows + i] = _nd_add(_nd_add(M[unsafe_offset=i * rows + i], _nd_mul(s[unsafe_offset=i], s[unsafe_offset=i])), lift)
        if opt_cholesky(M, rows):
            return
        lift = _nd_mul(Float32(16), lift) if lift > Float32(0) else _nd_mul(GRAD_NOISE, top)
    for i in range(rows):  # small-loop(over the rows): no finite matrix: the identity, so that no step divides by 0
        for j in range(rows):  # small-loop(over one row)
            M[unsafe_offset=i * rows + j] = Float32(1) if i == j else Float32(0)


def _triangle(C: PF, s: PF, n: Int, rows: Int, M: PF, w: PF):
    """R' of A' = Q R into M's lower triangle (0 above it), its diagonal at least 0: the rows of A' = [C'; diag(s)]
    turned into R one after another, a rotation an entry. w: a word a row."""
    for k in range(rows * rows):  # small-loop(over the triangle's words)
        M[unsafe_offset=k] = Float32(0)
    for j in range(n + rows):  # small-loop(over the unknowns: the rows of A')
        var first = 0
        if j < n:
            for i in range(rows):  # small-loop(over one row)
                w[unsafe_offset=i] = C[unsafe_offset=i * n + j]
        else:
            first = j - n
            for i in range(first, rows):  # small-loop(over one row)
                w[unsafe_offset=i] = Float32(0)
            w[unsafe_offset=first] = s[unsafe_offset=first]
        for k in range(first, rows):  # small-loop(over the row's entries)
            var b = w[unsafe_offset=k]
            if b == Float32(0):
                continue
            var a = M[unsafe_offset=k * rows + k]
            var h = opt_sqrt(_nd_add(_nd_mul(a, a), _nd_mul(b, b)))
            if not (h > Float32(0)):
                continue  # (b^2 is below the smallest number)
            var co = _nd_div(a, h)
            var si = _nd_div(b, h)
            for i in range(k, rows):  # small-loop(over the two rows' remaining entries)
                var r = M[unsafe_offset=i * rows + k]
                var q = w[unsafe_offset=i]
                M[unsafe_offset=i * rows + k] = _nd_add(_nd_mul(co, r), _nd_mul(si, q))
                w[unsafe_offset=i] = _nd_sub(_nd_mul(co, q), _nd_mul(si, r))


def _singular(M: PF, rows: Int):
    """M = L becomes W with W W' = (L L')^+: the columns of L are turned until they are orthogonal, the columns u_k s_k of
    U S, and each is divided by s_k^2, or is 0 where s_k is at most 2^-20 of the largest."""
    for _ in range(SVD_SWEEPS):  # small-loop(over the sweeps, a fixed bound)
        var turned = False
        for p in range(rows - 1):  # small-loop(over the pairs of columns)
            for q in range(p + 1, rows):  # small-loop(over the later ones)
                var pp = Float32(0)
                var qq = Float32(0)
                var pq = Float32(0)
                for i in range(rows):  # small-loop(over the two columns)
                    var a = M[unsafe_offset=i * rows + p]
                    var b = M[unsafe_offset=i * rows + q]
                    pp = _nd_add(pp, _nd_mul(a, a))
                    qq = _nd_add(qq, _nd_mul(b, b))
                    pq = _nd_add(pq, _nd_mul(a, b))
                if not (opt_abs(pq) > _nd_mul(WOLFE_NOISE, _nd_mul(opt_sqrt(pp), opt_sqrt(qq)))):
                    continue
                turned = True
                var z = _nd_div(_nd_sub(qq, pp), _nd_mul(Float32(2), pq))
                var t = _nd_div(Float32(1), _nd_add(opt_abs(z), opt_sqrt(_nd_add(Float32(1), _nd_mul(z, z)))))
                if z < Float32(0):
                    t = -t
                var co = _nd_div(Float32(1), opt_sqrt(_nd_add(Float32(1), _nd_mul(t, t))))
                var si = _nd_mul(co, t)
                for i in range(rows):  # small-loop(over the two columns)
                    var a = M[unsafe_offset=i * rows + p]
                    var b = M[unsafe_offset=i * rows + q]
                    M[unsafe_offset=i * rows + p] = _nd_sub(_nd_mul(co, a), _nd_mul(si, b))
                    M[unsafe_offset=i * rows + q] = _nd_add(_nd_mul(si, a), _nd_mul(co, b))
        if not turned:
            break
    var top = Float32(0)
    for k in range(rows):  # small-loop(over the columns)
        top = opt_max(top, _column_squares(M, rows, k))
    var least = _nd_mul(_nd_mul(GRAD_NOISE, GRAD_NOISE), top)
    for k in range(rows):  # small-loop(over the columns)
        var ss = _column_squares(M, rows, k)
        for i in range(rows):  # small-loop(over one column)
            M[unsafe_offset=i * rows + k] = _nd_div(M[unsafe_offset=i * rows + k], ss) if ss > least else Float32(0)


@always_inline
def _column_squares(M: PF, rows: Int, k: Int) -> Float32:
    """The sum of the squares of column k."""
    var acc = Float32(0)
    for i in range(rows):  # small-loop(over one column)
        acc = _nd_add(acc, _nd_mul(M[unsafe_offset=i * rows + k], M[unsafe_offset=i * rows + k]))
    return acc


def _factor_by(asked: Int, C: PF, G: PF, s: PF, n: Int, rows: Int, M: PF, w: PF, plan: PF, own: PF) -> Int:
    """The factor factorization_method asks for into M (or `own`, by `plan`: trust_system.mojo), and the one that is there
    (TF_*). w: a word a row."""
    if asked == TF_NORMAL:
        _factor(G, s, rows, M)
        return TF_NORMAL
    if asked == TF_AUGMENTED and system_factor(plan, own, C, s, n):
        return TF_AUGMENTED
    _triangle(C, s, n, rows, M, w)
    if asked == TF_QR:
        var top = Float32(0)
        var low = _nd_inf()
        for k in range(rows):  # small-loop(over the pivots)
            top = opt_max(top, M[unsafe_offset=k * rows + k])
            low = opt_min(low, M[unsafe_offset=k * rows + k])
        if low > _nd_mul(GRAD_NOISE, top):
            return TF_QR
    _singular(M, rows)
    return TF_SVD


@always_inline
def _solve(how: Int, M: PF, n: Int, rows: Int, y: PF, spare: PF, plan: PF, own: PF):
    """In place: y <- (A A')^-1 y by the factor `how` (its pseudoinverse with TF_SVD). spare: a word a row."""
    if how >= TF_SVD:  # (one test for the other two)
        if how == TF_AUGMENTED:
            system_rows(plan, own, n, y)
            return
        for k in range(rows):  # small-loop(over the singular directions)
            spare[unsafe_offset=k] = opt_dot_strided(M.unsafe_offset(k), rows, y, rows)
        for i in range(rows):  # small-loop(over the rows)
            y[unsafe_offset=i] = opt_dot(M.unsafe_offset(i * rows), spare, rows)
        return
    opt_cholesky_solve(M, rows, y)


@always_inline
def _project(how: Int, C: PF, s: PF, M: PF, n: Int, rows: Int, v: PF, y: PF, back: PF, plan: PF, own: PF):
    """v less its part in A's rows, in place (scipy's Z), done twice (C1). y: a word a row; back: a word an unknown."""
    if how >= TF_AUGMENTED:  # (one test: TF_NONE, no row, leaves v as it is)
        if how == TF_AUGMENTED:
            system_project(plan, own, s, n, v)
        return
    for _ in range(2):  # small-loop(the projection and its refinement)
        _apply(C, s, n, rows, v, y)
        _solve(how, M, n, rows, y, back, plan, own)
        _apply_t(C, s, n, rows, y, back)
        for j in range(n + rows):  # small-loop(over the unknowns)
            v[unsafe_offset=j] = _nd_sub(v[unsafe_offset=j], back[unsafe_offset=j])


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
        if kind[unsafe_offset=i] == Float32(0):
            continue
        var di = d[unsafe_offset=n + i]
        var room = _nd_sub(floor_, z[unsafe_offset=n + i])
        comptime if USED:
            room = _nd_sub(room, used[unsafe_offset=n + i])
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
        if kind[unsafe_offset=i] != Float32(0) and _nd_add(used[unsafe_offset=n + i], v[unsafe_offset=n + i]) < floor_:
            return False
    return True


def _normal_step(how: Int, C: PF, s: PF, M: PF, n: Int, rows: Int, kind: PF, c: PF, radius: Float32, floor_: Float32, dn: PF,
                 newton: PF, cauchy: PF, y: PF, u: PF, plan: PF, own: PF):
    """scipy's `modified_dogleg`: dn, the least |A d + c| along the two paths to the least-norm Newton point -A'(A
    A')^-1 c inside the ball and the slacks' floor."""
    var size = n + rows
    for i in range(rows):  # small-loop(over the rows)
        y[unsafe_offset=i] = -c[unsafe_offset=i]
    _solve(how, M, n, rows, y, u, plan, own)
    _apply_t(C, s, n, rows, y, newton)
    var low = True
    for i in range(rows):  # small-loop(over the slacks)
        if kind[unsafe_offset=i] != Float32(0) and newton[unsafe_offset=n + i] < floor_:
            low = False
    if low and _norm(newton, size) <= radius:
        _copy(dn, newton, size)
        return
    _apply_t(C, s, n, rows, c, cauchy)
    _apply(C, s, n, rows, cauchy, y)
    var t = _nd_div(-opt_dot(cauchy, cauchy, size), opt_dot(y, y, rows))
    for j in range(size):  # small-loop(over the unknowns)
        cauchy[unsafe_offset=j] = _nd_mul(t, cauchy[unsafe_offset=j])
        dn[unsafe_offset=j] = _nd_sub(newton[unsafe_offset=j], cauchy[unsafe_offset=j])  # the direction from the Cauchy point
    var least = Float32(0)
    var most = Float32(0)
    if _reach[False](cauchy, dn, dn, n, rows, kind, floor_, radius, False, least, most):
        for j in range(size):  # small-loop(over the unknowns)
            cauchy[unsafe_offset=j] = _nd_add(cauchy[unsafe_offset=j], _nd_mul(most, dn[unsafe_offset=j]))
    else:
        for j in range(size):  # small-loop(over the unknowns)
            dn[unsafe_offset=j] = Float32(0)
        if not _reach[False](dn, cauchy, dn, n, rows, kind, floor_, radius, False, least, most):
            most = Float32(0)
        for j in range(size):  # small-loop(over the unknowns)
            cauchy[unsafe_offset=j] = _nd_mul(most, cauchy[unsafe_offset=j])
    for j in range(size):  # small-loop(over the unknowns)
        dn[unsafe_offset=j] = Float32(0)
    if not _reach[False](dn, newton, dn, n, rows, kind, floor_, radius, False, least, most):
        most = Float32(0)
    for j in range(size):  # small-loop(over the unknowns)
        dn[unsafe_offset=j] = _nd_mul(most, newton[unsafe_offset=j])
    _apply(C, s, n, rows, cauchy, y)
    _apply(C, s, n, rows, dn, u)
    for i in range(rows):  # small-loop(over the rows)
        y[unsafe_offset=i] = _nd_add(y[unsafe_offset=i], c[unsafe_offset=i])
        u[unsafe_offset=i] = _nd_add(u[unsafe_offset=i], c[unsafe_offset=i])
    if _norm(y, rows) < _norm(u, rows):
        _copy(dn, cauchy, size)


def _barrier_value(f: Float32, mu: Float32, s: PF, kind: PF, rows: Int) -> Float32:
    """f - mu sum log s over the inequalities; inf when a slack is not positive."""
    var v = f
    for i in range(rows):  # small-loop(over the rows, ascending)
        if kind[unsafe_offset=i] != Float32(0):
            if not (s[unsafe_offset=i] > Float32(0)):
                return _nd_inf()
            v = _nd_sub(v, _nd_mul(mu, ftz(identical_log(s[unsafe_offset=i]))))
    return v


@always_inline
def _slack_curves(mu: Float32, s: PF, v: PF, kind: PF, rows: Int, hs: PF):
    """scipy's `lagrangian_hessian_s`: the scaled Hessian of the slacks, v s where v > 0, else mu."""
    for i in range(rows):  # small-loop(over the rows)
        hs[unsafe_offset=i] = Float32(0)
        if kind[unsafe_offset=i] != Float32(0):
            hs[unsafe_offset=i] = _nd_mul(v[unsafe_offset=i], s[unsafe_offset=i]) if v[unsafe_offset=i] > Float32(0) else mu


# ---------------------------------------------------------------- RULES and QUASI (module note)


@always_inline
def opt_trust_rules_scratch(n: Int, m: Int, meq: Int, mineq: Int, neq: Int, niq: Int, rule_words: Int,
                            learned: Bool) -> Int:
    """`opt_trust_constr_scratch` with the programs' rows (neq and niq values), then what RULES and QUASI hold, and
    LEARN (`learned`). `rule_words`: 2 S of the larger program."""
    var rules = neq + niq
    var rows = opt_slsqp_rows(n, meq, mineq) + rules
    var words = (opt_trust_constr_scratch(n, m, meq, mineq + rules) + 2 * rows + 5 * rule_words + rules + n + n * n + 2 * n)
    if learned:
        words += n * n + 4 * n + 3 * rules * n
    return words


@always_inline
def _rule_raw(eq: PF, neq: Int, es: PF, iq: PF, niq: Int, iw: PF, x: PF, dst: PF):
    """The program rows' values at x, 0 or at most 0 where they hold; `es`, `iw`: each program's words, left as the
    evaluation at x."""
    if neq > 0:
        um_outputs(eq, es, x, dst)
    if niq > 0:
        um_outputs(iq, iw, x, dst.unsafe_offset(neq))
        for i in range(niq):  # small-loop(over the program's values)
            dst[unsafe_offset=neq + i] = -dst[unsafe_offset=neq + i]


@always_inline
def _rule_matrix[DIFF: Bool](plan: PF, count: Int, scr: PF, tan: PF, col: PF, n: Int, sign: Bool, C: PF, scheme: PF,
                             marks: PF, x: PF, spare: PF):
    """`count` rows of coefficients, the program's Jacobian at the point `scr` was evaluated at, x (`sign`: negated). DIFF:
    by the difference `scheme[0]`, unless that is DIFF_EXACT, its steps by `marks` (difference_body.mojo DF_MARKS)."""
    for k in range(n):  # small-loop(over the variables: a forward sweep each, or a difference's evaluations)
        comptime if DIFF:
            if scheme[unsafe_offset=0] != Float32(DIFF_EXACT):
                difference_column(Int(scheme[unsafe_offset=0]), plan, x, n, k, scr, tan, spare, col, count, marks[unsafe_offset=k], marks[unsafe_offset=n + k],
                                  marks[unsafe_offset=2 * n + k])
            else:
                um_jacobian_column(plan, scr, tan, k, col)
        else:
            um_jacobian_column(plan, scr, tan, k, col)
        for i in range(count):  # small-loop(over the program's values)
            C[unsafe_offset=i * n + k] = -col[unsafe_offset=i] if sign else col[unsafe_offset=i]


# ---------------------------------------------------------------- ASKS (lane w1254; usermodel/asked.mojo)
# The instance where the objective or a constraint's program calls the library. Such a constraint stands as its row table
# where its plan would (optimize/asked_rules.mojo) and its words (`es`, `iw`) are its rows' values. Its rows' coefficients are
# differences of its values, or its gradient where it answers one value; its second derivatives are a kept matrix (LEARN),
# for no replay gives them. The objective's Hessian is a difference of gradients (difference_body.mojo `asked_scheme`).
# The whole scratch is saved at every iteration, with the numbers of the loop behind it (TN_*).

comptime TN_LEN = 20


@always_inline
def _rule_raw_of[ASKS: Bool](eq: PF, neq: Int, es: PF, iq: PF, niq: Int, iw: PF, x: PF, n: Int, dst: PF, asks: AskedPrograms,
                             words: PF):
    """`_rule_raw`; ASKS: with programs that are asked, both before the caller leaves (the point is one)."""
    comptime if ASKS:
        if neq > 0:
            if asks.asks(ASKED_EQ):
                ask_rule_values(asks.tape_of(words, ASKED_EQ), asks.state_of(words, ASKED_EQ), eq, neq, x, n, es)
                _copy(dst, es, neq)
            else:
                um_outputs(eq, es, x, dst)
        if niq > 0:
            var under = dst.unsafe_offset(neq)
            if asks.asks(ASKED_IQ):
                ask_rule_values(asks.tape_of(words, ASKED_IQ), asks.state_of(words, ASKED_IQ), iq, niq, x, n, iw)
                _copy(under, iw, niq)
            else:
                um_outputs(iq, iw, x, under)
            for i in range(niq):  # small-loop(over the program's values)
                under[unsafe_offset=i] = -under[unsafe_offset=i]
    else:
        _rule_raw(eq, neq, es, iq, niq, iw, x, dst)


@always_inline
def _rule_matrix_of[DIFF: Bool, ASKS: Bool](
    which: Int, plan: PF, count: Int, scr: PF, tan: PF, col: PF, n: Int, sign: Bool, C: PF, scheme: PF, marks: PF, x: PF,
    spare: PF, asks: AskedPrograms, words: PF):
    """`_rule_matrix` of program `which`; ASKS: of one that is asked, `scr` its rows at x. It ends where one is pending."""
    comptime if ASKS:
        if asks.asks(which):
            var tape = asks.tape_of(words, which)
            var state = asks.state_of(words, which)
            if scheme[unsafe_offset=0] == Float32(DIFF_EXACT):  # (one value: optimize/value_objects.mojo `differ`)
                ask_rule_slopes(tape, state, plan, count, x, n, C)
                if sign:
                    for e in range(count * n):  # small-loop(over the rows' words)
                        C[unsafe_offset=e] = -C[unsafe_offset=e]
                return
            for k in range(n):  # small-loop(over the variables: a difference's evaluations)
                difference_column_of[True](Int(scheme[unsafe_offset=0]), tape, x, n, k, scr, tan, spare, col, count,
                                           marks[unsafe_offset=k], marks[unsafe_offset=n + k], marks[unsafe_offset=2 * n + k], state, plan)
                if ask_pending(state) != ASK_RUNNING:
                    return
                for i in range(count):  # small-loop(over the program's values)
                    C[unsafe_offset=i * n + k] = -col[unsafe_offset=i] if sign else col[unsafe_offset=i]
            return
    _rule_matrix[DIFF](plan, count, scr, tan, col, n, sign, C, scheme, marks, x, spare)


# ---------------------------------------------------------------- LEARN (module note)


@always_inline
def _rules_rows[ASKS: Bool](eq: PF, neq: Int, es: PF, iq: PF, niq: Int, iw: PF, tan: PF, col: PF, n: Int, J: PF, schemes: PF,
                            marks: PF, x: PF, spare: PF, asks: AskedPrograms, words: PF):
    """Both programs' rows at x, where `es` and `iw` were evaluated, into J."""
    if neq > 0:
        _rule_matrix_of[True, ASKS](ASKED_EQ, eq, neq, es, tan, col, n, False, J, schemes.unsafe_offset(DF_EQ_JAC), marks, x,
                                    spare, asks, words)
    if niq > 0:
        _rule_matrix_of[True, ASKS](ASKED_IQ, iq, niq, iw, tan, col, n, True, J.unsafe_offset(neq * n),
                                    schemes.unsafe_offset(DF_IQ_JAC), marks, x, spare, asks, words)


@always_inline
def _rules_visit(xl: PF, dx: PF, Jl: PF, dJ: PF, x: PF, J: PF, rules: Int, n: Int) -> Bool:
    """The programs were evaluated at x, where their rows are J: the change since the point before, `xl` and `Jl`, into dx
    and dJ, and that point is x then. False, and nothing, where x is that point."""
    var same = True
    for j in range(n):  # small-loop(over the variables)
        same = same and x[unsafe_offset=j] == xl[unsafe_offset=j]
    if same:
        return False
    for j in range(n):  # small-loop(over the variables)
        dx[unsafe_offset=j] = _nd_sub(x[unsafe_offset=j], xl[unsafe_offset=j])
        xl[unsafe_offset=j] = x[unsafe_offset=j]
    for e in range(rules * n):  # small-loop(over the rows)
        dJ[unsafe_offset=e] = _nd_sub(J[unsafe_offset=e], Jl[unsafe_offset=e])
        Jl[unsafe_offset=e] = J[unsafe_offset=e]
    return True


@always_inline
def _rules_teach(B: PF, n: Int, dx: PF, dJ: PF, v: PF, low: Int, high: Int, qs: PF, dg: PF, mw: PF, mut first: Bool):
    """The kept matrix of the rows low .. high - 1 learns the change dJ'v of their gradient's sum along dx."""
    for j in range(n):  # small-loop(over the variables)
        var acc = Float32(0)
        for i in range(low, high):  # small-loop(over the rows, ascending)
            acc = _nd_add(acc, _nd_mul(v[unsafe_offset=i], dJ[unsafe_offset=i * n + j]))
        dg[unsafe_offset=j] = acc
    kept_update(B, n, dx, dg, qs, mw, first)


@always_inline
def _curved[RULES: Bool, QUASI: Bool, DIFF: Bool, LEARN: Bool, ASKS: Bool](
    kind_: Int, x: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32, state: PF, v: PF, hp: PF, work: PF, B: PF, eq: PF,
    neq: Int, es: PF, iq: PF, niq: Int, iw: PF, tan: PF, part: PF, g: PF, weights: PF, schemes: PF, spare: PF, R: PF):
    """hp = the Lagrangian's Hessian in x times v: the objective's (exact, or QUASI's matrix) and the programs'. DIFF: the
    parts `schemes` (difference_body.mojo DF_*) names are differences of gradients; `weights`: the programs' multipliers.
    LEARN: the parts it calls DIFF_KEPT are R together. ASKS: of no use where a gradient is pending; the caller leaves."""
    comptime if QUASI:
        kept_times(B, v, n, hp)
    else:
        comptime if DIFF:
            hessian_along[HOW_DIFFERENCE, ASKS](Int(schemes[unsafe_offset=DF_HESS]), kind_, x, n, A, b, m, alpha, state, g, v, hp, work, spare)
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
                var scheme = Int(schemes[unsafe_offset=DF_EQ_HESS + which])
                if scheme == DIFF_KEPT:  # (R's product is below, once for both programs)
                    continue
                if scheme != DIFF_EXACT:  # J(x)'w is the adjoints' part of `held` (rule_weigh)
                    exact = False
                    um_read_inputs(plan, held.unsafe_offset(um_header(plan, UH_SLOTS)), spare.unsafe_offset(n))
                    difference_product(scheme, OBJ_WEIGHED, x, n, plan, weights.unsafe_offset(which * neq), count,
                                       Float32(1 if which == 0 else -1), spare.unsafe_offset(n), v, part, tan, spare,
                                       schemes[unsafe_offset=DF_LEN])
            if exact:
                um_hessian_product(plan, held, tan, v, part)
            for j in range(n):  # small-loop(over the variables)
                hp[unsafe_offset=j] = _nd_add(hp[unsafe_offset=j], part[unsafe_offset=j])
        comptime if LEARN:
            kept_times(R, v, n, part)
            for j in range(n):  # small-loop(over the variables)
                hp[unsafe_offset=j] = _nd_add(hp[unsafe_offset=j], part[unsafe_offset=j])


@always_inline
def opt_trust_constr(x: PF, n: Int, kind_: Int, A: PF, b: PF, m: Int, alpha: Float32, Cb: PF, meq: Int, mineq: Int,
                     maxiter: Int, pf: PF, ws: PF, jac: PF, info: PF, plan: PF, own: PF):
    """`opt_trust_constr_ruled` with linear constraints and the objective's own Hessian: the rest is compiled out."""
    opt_trust_constr_ruled[False, False, False](x, n, kind_, A, b, m, alpha, Cb, meq, mineq, maxiter, pf, ws, jac, info, A,
                                                0, A, 0, 0, A, A, A, plan, own, AskedPrograms(), A, 0)


def opt_trust_constr_ruled[RULES: Bool, QUASI: Bool, DIFF: Bool, LEARN: Bool = False, ASKS: Bool = False](
    x: PF, n: Int, kind_: Int, A: PF, b: PF, m: Int, alpha: Float32, Cb: PF, meq: Int, mineq: Int, maxiter: Int, pf: PF,
    ws: PF, jac: PF, info: PF, eq: PF, neq: Int, iq: PF, niq: Int, rule_words: Int, qs: PF, keep: PF, schemes: PF, plan: PF,
    own: PF, asks: AskedPrograms, words_: PF, whole: Int):
    """The method from x (in place; module note); the objective's gradient at the result in jac. `plan`, `own`: the augmented
    system's (trust_system.mojo), read for XF_FACTOR's TF_AUGMENTED alone. RULES: the plans eq (neq
    values) and iq (niq), 2 S of the larger in `rule_words`, `keep` a word a value of iq, then one a linear inequality (not 0: kept inside). QUASI: its
    settings `qs` (words.mojo KF_*). DIFF: the derivatives that are finite differences, `schemes` (difference_body.mojo DF_*, the
    marks behind them); their spare vectors are the trial point's (xt, then gt). LEARN (with DIFF): the second derivatives
    it calls DIFF_KEPT are a kept matrix, whose settings follow the marks. ASKS (with RULES and DIFF; the comment above
    `_rule_raw_of`): `asks`, the programs' states and tapes among `words_`, read by no other instance; `whole`: the words of
    the scratch, the factor's room (`own`) their last and TN_LEN before it for the loop's numbers. A round asks again one
    iteration's products (two gradients each, at most n + 2), its one or two trial points and the rows' differences there."""
    var rules = neq + niq if RULES else 0
    var cap = opt_slsqp_rows(n, meq, mineq) + rules
    var C = ws
    var G = C.unsafe_offset(cap * n)
    var M = G.unsafe_offset(cap * cap)
    var at = M.unsafe_offset(cap * cap)
    var rb = at
    var kind = at.unsafe_offset(cap)
    var c = at.unsafe_offset(2 * cap)     # the constraints' values (a slack added)
    var cn = at.unsafe_offset(3 * cap)
    var v = at.unsafe_offset(4 * cap)     # the multipliers
    var s = at.unsafe_offset(5 * cap)
    var sn = at.unsafe_offset(6 * cap)
    var hs = at.unsafe_offset(7 * cap)
    var y = at.unsafe_offset(8 * cap)
    var xt = at.unsafe_offset(9 * cap)
    var gt = xt.unsafe_offset(n)
    var wide = n + cap
    var g = gt.unsafe_offset(n)           # the scaled gradient of the barrier function
    var dn = g.unsafe_offset(wide)
    var d = g.unsafe_offset(2 * wide)     # dt, then dn + dt
    var r = g.unsafe_offset(3 * wide)
    var p = g.unsafe_offset(4 * wide)
    var hp = g.unsafe_offset(5 * wide)
    var next = g.unsafe_offset(6 * wide)
    var held = g.unsafe_offset(7 * wide)  # the last tangential step inside the slacks' floor
    var u = g.unsafe_offset(8 * wide)
    var newton = g.unsafe_offset(9 * wide)
    var cauchy = g.unsafe_offset(10 * wide)
    var words = max(m, 1)
    var state = g.unsafe_offset(11 * wide)
    var other = state.unsafe_offset(words)
    var work = state.unsafe_offset(2 * words)
    var raw = work.unsafe_offset(words)   # RULES: the rows' values without slacks at x, and at the trial point
    var rawn = raw.unsafe_offset(cap)
    var es = rawn.unsafe_offset(cap)      # RULES: the programs' words at x, those at the trial point, one sweep's
    var iw = es.unsafe_offset(rule_words)
    var est = iw.unsafe_offset(rule_words)
    var iwt = est.unsafe_offset(rule_words)
    var tan = iwt.unsafe_offset(rule_words)
    var col = tan.unsafe_offset(rule_words)
    var part = col.unsafe_offset(rules)
    var B = part.unsafe_offset(n)         # QUASI: the matrix, then the point evaluated last and its gradient
    var turn = B.unsafe_offset(n * n)
    var R = turn.unsafe_offset(2 * n)     # LEARN: the programs' matrix, the point evaluated last and the change to it, the change of the
    var xl = R.unsafe_offset(n * n)       # gradient and a product; then the programs' rows at that point, their change, the trial's
    var dx = xl.unsafe_offset(n)
    var dg = dx.unsafe_offset(n)
    var mw = dg.unsafe_offset(n)
    var Jl = mw.unsafe_offset(n)
    var dJ = Jl.unsafe_offset(rules * n)
    var Jt = dJ.unsafe_offset(rules * n)
    var marks = schemes.unsafe_offset(DF_LEN)
    var rs = marks.unsafe_offset(DF_MARKS * n)
    var low = 0              # LEARN: the rows whose Hessian is R's
    var high = 0
    var untaught = True      # LEARN: no update yet
    var paired = False       # LEARN: two points were evaluated
    var f = Float32(0)
    var begun = False        # ASKS: this run goes on from a saved iteration, whose scratch it loads before its loop
    comptime if ASKS:
        begun = asks.resumes(words_)
    var rows = _rows[True](Cb, n, meq, mineq, C, rb, kind)
    var fixed = rows         # the linear rows; the programs' come after them
    comptime if DIFF:  # the bounds that keep_feasible holds are the sides of the marks
        var at_row = meq + mineq
        var sides = Cb.unsafe_offset((meq + mineq) * (n + 1))
        for j in range(n):  # small-loop(over the variables, as `_rows` lays their rows)
            if not _no_bound(sides[unsafe_offset=n + j]):
                if sides[unsafe_offset=j] != sides[unsafe_offset=n + j] and not _no_bound(marks[unsafe_offset=2 * n + j]):
                    kind[unsafe_offset=at_row] = Float32(2)
                at_row += 1
                if sides[unsafe_offset=j] == sides[unsafe_offset=n + j]:
                    continue
            if not _no_bound(sides[unsafe_offset=j]):
                if not _no_bound(marks[unsafe_offset=n + j]):
                    kind[unsafe_offset=at_row] = Float32(2)
                at_row += 1
    comptime if RULES:
        for i in range(rules):  # small-loop(over the programs' values)
            kind[unsafe_offset=rows + i] = Float32(0) if i < neq else Float32(1)
            rb[unsafe_offset=rows + i] = Float32(0)
        for i in range(niq):  # small-loop(over the inequalities' values)
            if keep[unsafe_offset=i] != Float32(0):
                kind[unsafe_offset=rows + neq + i] = Float32(2)
        for i in range(mineq):  # small-loop(over the linear inequalities, which `_rows` lays after the equalities)
            if keep[unsafe_offset=niq + i] != Float32(0):
                kind[unsafe_offset=meq + i] = Float32(2)
        rows += rules
        comptime if ASKS:
            if not begun:
                _rule_raw_of[True](eq, neq, es, iq, niq, iw, x, n, raw.unsafe_offset(fixed), asks, words_)
                f = rules_objective[True](kind_, x, n, A, b, m, alpha, jac, True, state)
                if asks.ended(words_):
                    return
                _rules_rows[True](eq, neq, es, iq, niq, iw, tan, col, n, C.unsafe_offset(fixed * n), schemes, marks, x, xt,
                                  asks, words_)
                if asks.ended(words_):
                    return
        else:
            _rule_raw(eq, neq, es, iq, niq, iw, x, raw.unsafe_offset(fixed))
            if neq > 0:
                _rule_matrix[DIFF](eq, neq, es, tan, col, n, False, C.unsafe_offset(fixed * n), schemes.unsafe_offset(DF_EQ_JAC), marks, x, xt)
            if niq > 0:
                _rule_matrix[DIFF](iq, niq, iw, tan, col, n, True, C.unsafe_offset((fixed + neq) * n), schemes.unsafe_offset(DF_IQ_JAC), marks, x, xt)
        comptime if LEARN:
            low = 0 if schemes[unsafe_offset=DF_EQ_HESS] == Float32(DIFF_KEPT) else neq
            high = rules if schemes[unsafe_offset=DF_IQ_HESS] == Float32(DIFF_KEPT) else neq
            kept_unit(R, n, Float32(1))
            _copy(xl, x, n)
            _copy(Jl, C.unsafe_offset(fixed * n), rules * n)
    var first = True         # QUASI: no update yet
    comptime if QUASI:
        kept_unit(B, n, Float32(1))
    var size = n + rows
    var inner = 0            # the inequalities
    var largest = Float32(1)
    var asked = Int(pf[unsafe_offset=XF_FACTOR])
    for i in range(rows):  # small-loop(over the rows)
        if kind[unsafe_offset=i] != Float32(0):
            inner += 1
        largest = opt_max(largest, opt_abs(rb[unsafe_offset=i]))
    if asked == TF_NORMAL:  # C C', once, for its one reader
        for i in range(rows):  # small-loop(over the rows)
            for j in range(i + 1):  # small-loop(over one row up to the diagonal: the other half is the same products)
                G[unsafe_offset=i * rows + j] = opt_dot(C.unsafe_offset(i * n), C.unsafe_offset(j * n), n)
                G[unsafe_offset=j * rows + i] = G[unsafe_offset=i * rows + j]
    var free = max(n + inner - rows, 0)  # the null space's dimension: scipy's n - m
    comptime if not ASKS:
        f = _fg(kind_, x, n, A, b, m, alpha, jac, state)
    comptime if QUASI:
        kept_point(turn, x, jac, n)
    var nfev = 1
    var nhev = 0
    var steps = 0
    for i in range(rows):  # small-loop(over the rows): scipy's first slacks, max(-1.5 c, 1)
        comptime if ASKS:
            if begun:
                break  # (the saved iteration's are loaded below)
        var ci: Float32
        comptime if RULES:
            if i < fixed:
                raw[unsafe_offset=i] = _nd_sub(opt_dot(C.unsafe_offset(i * n), x, n), rb[unsafe_offset=i])
            ci = raw[unsafe_offset=i]
        else:
            ci = _nd_sub(opt_dot(C.unsafe_offset(i * n), x, n), rb[unsafe_offset=i])
        s[unsafe_offset=i] = opt_max(_nd_mul(Float32(-1.5), ci), Float32(1)) if kind[unsafe_offset=i] != Float32(0) else Float32(0)
        comptime if RULES:
            if kind[unsafe_offset=i] == Float32(2):
                s[unsafe_offset=i] = -ci
                if not (ci <= Float32(0)):
                    _finish(info, TC_OUTSIDE, 0, nfev, nfev, f)
                    return
        c[unsafe_offset=i] = _nd_add(ci, s[unsafe_offset=i])
    var mu = pf[unsafe_offset=XF_BARRIER] if inner > 0 else Float32(0)
    var tolerance = pf[unsafe_offset=XF_BARRIER_START] if inner > 0 else Float32(0)
    var barrier_tol = opt_max(pf[unsafe_offset=XF_BARRIER_TOL], BARRIER_FLOOR)
    var radius = pf[unsafe_offset=XF_RADIUS]
    var penalty = pf[unsafe_offset=XF_PENALTY]
    var steepest = opt_norm_inf(jac, n)
    var value = _barrier_value(f, mu, s, kind, rows)
    var how = TF_NORMAL if rows > 0 else TF_NONE  # the factor in M
    var fresh = True  # x moved, or the barrier: the factor, the multipliers and the gradient are formed again
    var optimality = Float32(0)
    var violation = Float32(0)
    var sub_opt = Float32(0)
    var sub_viol = Float32(0)
    var it = 0
    var status = TC_MAXITER
    var turned = False       # ASKS: the words of x and of the trial point have changed places an odd number of times
    comptime if ASKS:
        var held_at = asks.state_of(words_, ASKED_OBJECTIVE)
        var nums = own.unsafe_offset(-TN_LEN)
        if begun:
            ask_load(held_at, n, 0, x, n)
            ask_load(held_at, n, n, jac, n)
            ask_load(held_at, n, 2 * n, ws, whole)
            f = nums[unsafe_offset=0]
            mu = nums[unsafe_offset=1]
            tolerance = nums[unsafe_offset=2]
            radius = nums[unsafe_offset=3]
            penalty = nums[unsafe_offset=4]
            steepest = nums[unsafe_offset=5]
            value = nums[unsafe_offset=6]
            optimality = nums[unsafe_offset=7]
            violation = nums[unsafe_offset=8]
            sub_opt = nums[unsafe_offset=9]
            sub_viol = nums[unsafe_offset=10]
            nfev = Int(nums[unsafe_offset=11])
            nhev = Int(nums[unsafe_offset=12])
            steps = Int(nums[unsafe_offset=13])
            it = Int(nums[unsafe_offset=14])
            how = Int(nums[unsafe_offset=15])
            var flags = Int(nums[unsafe_offset=16])
            fresh = flags % 2 == 1
            first = flags // 2 % 2 == 1
            untaught = flags // 4 % 2 == 1
            paired = flags // 8 % 2 == 1
            turned = flags >= 16
            if turned:
                var from_x = state
                state = other
                other = from_x
                from_x = es
                es = est
                est = from_x
                from_x = iw
                iw = iwt
                iwt = from_x
    while True:  # small-loop(over the iterations, at most maxiter: a setting)
        comptime if ASKS:
            if asks.boundary(words_, nfev):
                var held_at = asks.state_of(words_, ASKED_OBJECTIVE)
                var nums = own.unsafe_offset(-TN_LEN)
                nums[unsafe_offset=0] = f
                nums[unsafe_offset=1] = mu
                nums[unsafe_offset=2] = tolerance
                nums[unsafe_offset=3] = radius
                nums[unsafe_offset=4] = penalty
                nums[unsafe_offset=5] = steepest
                nums[unsafe_offset=6] = value
                nums[unsafe_offset=7] = optimality
                nums[unsafe_offset=8] = violation
                nums[unsafe_offset=9] = sub_opt
                nums[unsafe_offset=10] = sub_viol
                nums[unsafe_offset=11] = Float32(nfev)
                nums[unsafe_offset=12] = Float32(nhev)
                nums[unsafe_offset=13] = Float32(steps)
                nums[unsafe_offset=14] = Float32(it)
                nums[unsafe_offset=15] = Float32(how)
                nums[unsafe_offset=16] = Float32((1 if fresh else 0) + (2 if first else 0) + (4 if untaught else 0)
                                                 + (8 if paired else 0) + (16 if turned else 0))
                ask_store(held_at, n, 0, x, n)
                ask_store(held_at, n, n, jac, n)
                ask_store(held_at, n, 2 * n, ws, whole)
        it += 1
        if fresh:
            _copy(g, jac, n)
            for i in range(rows):  # small-loop(over the rows)
                g[unsafe_offset=n + i] = -mu if kind[unsafe_offset=i] != Float32(0) else Float32(0)
            if rows > 0:
                how = _factor_by(asked, C, G, s, n, rows, M, u, plan, own)
                _apply(C, s, n, rows, g, v)
                _solve(how, M, n, rows, v, u, plan, own)
            for i in range(rows):  # small-loop(over the rows)
                v[unsafe_offset=i] = -v[unsafe_offset=i]
            comptime if RULES:  # the programs' part of the Lagrangian's Hessian, for `_curved`
                var weighs_eq = neq > 0
                var weighs_iq = niq > 0
                comptime if ASKS:  # (an asked program has no adjoints: its second derivatives are R's)
                    weighs_eq = weighs_eq and not asks.asks(ASKED_EQ)
                    weighs_iq = weighs_iq and not asks.asks(ASKED_IQ)
                if weighs_eq:
                    rule_weigh(eq, neq, es, v.unsafe_offset(fixed), False)
                if weighs_iq:
                    rule_weigh(iq, niq, iw, v.unsafe_offset(fixed).unsafe_offset(neq), True)
                comptime if LEARN:  # scipy's VectorFunction.hess(x, v): new multipliers teach it the last change again, or
                    # the way back to x from a refused trial
                    if _rules_visit(xl, dx, Jl, dJ, x, C.unsafe_offset(fixed * n), rules, n):
                        paired = True
                    if paired:
                        _rules_teach(R, n, dx, dJ, v.unsafe_offset(fixed), low, high, rs, dg, mw, untaught)
            _slack_curves(mu, s, v, kind, rows, hs)
            _apply_t(C, s, n, rows, v, u)
            optimality = Float32(0)
            for j in range(n):  # small-loop(over the variables): the Lagrangian's gradient
                optimality = opt_max(optimality, opt_abs(_nd_add(g[unsafe_offset=j], u[unsafe_offset=j])))
            sub_opt = optimality
            violation = Float32(0)
            sub_viol = Float32(0)
            for i in range(rows):  # small-loop(over the rows)
                sub_opt = opt_max(sub_opt, opt_abs(_nd_add(g[unsafe_offset=n + i], u[unsafe_offset=n + i])))
                sub_viol = opt_max(sub_viol, opt_abs(c[unsafe_offset=i]))
                var ci: Float32
                comptime if RULES:
                    ci = raw[unsafe_offset=i]
                else:
                    ci = _nd_sub(opt_dot(C.unsafe_offset(i * n), x, n), rb[unsafe_offset=i])
                violation = opt_max(violation, opt_abs(ci) if kind[unsafe_offset=i] == Float32(0) else ci)
            fresh = False
        var xn = opt_norm_inf(x, n)
        var gtol = opt_max(pf[unsafe_offset=XF_GTOL], _nd_mul(GRAD_NOISE, steepest))                        # C3
        var vtol = opt_max(pf[unsafe_offset=XF_GTOL], _nd_mul(GRAD_NOISE, opt_max(largest, xn)))
        var xtol = opt_max(pf[unsafe_offset=XF_XTOL], _nd_mul(WOLFE_NOISE, opt_max(Float32(1), xn)))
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
            radius = opt_max(pf[unsafe_offset=XF_RADIUS], _nd_mul(Float32(5), radius))
            penalty = pf[unsafe_offset=XF_PENALTY]
            mu = _nd_mul(BARRIER_DECAY, mu)
            tolerance = _nd_mul(BARRIER_DECAY, tolerance)
            value = _barrier_value(f, mu, s, kind, rows)
            comptime if QUASI:  # scipy's next solve asks for the Hessian at x, which goes back from a refused trial
                kept_learn(B, n, turn, x, jac, qs, u, first)
            fresh = True
            it -= 1
            continue
        # the normal step
        var dn_size = Float32(0)
        for j in range(size):  # small-loop(over the unknowns)
            dn[unsafe_offset=j] = Float32(0)
        if rows > 0 and opt_norm_inf(c, rows) > Float32(0):
            _normal_step(how, C, s, M, n, rows, kind, c, _nd_mul(Float32(0.8), radius), _nd_mul(Float32(-0.5), BOUNDARY), dn,
                         newton, cauchy, y, u, plan, own)
            dn_size = _norm(dn, size)
        # the tangential step: conjugate gradients on 1/2 d'H d + (H dn + g)'d in A's null space
        if dn_size > Float32(0):
            _curved[RULES, QUASI, DIFF, LEARN, ASKS](kind_, x, n, A, b, m, alpha, state, dn, hp, work, B, eq, neq, es, iq, niq, iw,
                                                     tan, part, jac, v.unsafe_offset(fixed), schemes, xt, R)
            comptime if ASKS:
                if asks.ended(words_):
                    return
            nhev += 1
            for i in range(rows):  # small-loop(over the rows)
                hp[unsafe_offset=n + i] = _nd_mul(hs[unsafe_offset=i], dn[unsafe_offset=n + i])
        else:  # no normal step (no rows, or every one is met): H 0 is 0, and no product forms it
            for j in range(size):  # small-loop(over the unknowns)
                hp[unsafe_offset=j] = Float32(0)
        for j in range(size):  # small-loop(over the unknowns)
            r[unsafe_offset=j] = _nd_add(hp[unsafe_offset=j], g[unsafe_offset=j])
            d[unsafe_offset=j] = Float32(0)
            held[unsafe_offset=j] = Float32(0)
        _project(how, C, s, M, n, rows, r, y, u, plan, own)
        for j in range(size):  # small-loop(over the unknowns)
            p[unsafe_offset=j] = -r[unsafe_offset=j]
        var reach = opt_sqrt(opt_max(Float32(0), _nd_sub(_nd_mul(radius, radius), _nd_mul(dn_size, dn_size))))
        var rr = opt_dot(r, r, size)
        var stop = opt_min(_nd_mul(Float32(0.01), opt_sqrt(rr)), _nd_mul(Float32(0.1), rr))
        var least = Float32(0)
        var most = Float32(0)
        for _ in range(free):  # small-loop(over the conjugate directions, at most the null space's dimension)
            if not (rr > stop) or rr == Float32(0):
                break
            steps += 1
            _curved[RULES, QUASI, DIFF, LEARN, ASKS](kind_, x, n, A, b, m, alpha, state, p, hp, work, B, eq, neq, es, iq, niq, iw,
                                                     tan, part, jac, v.unsafe_offset(fixed), schemes, xt, R)
            comptime if ASKS:
                if asks.ended(words_):
                    return
            nhev += 1
            for i in range(rows):  # small-loop(over the rows)
                hp[unsafe_offset=n + i] = _nd_mul(hs[unsafe_offset=i], p[unsafe_offset=n + i])
            var curv = opt_dot(p, hp, size)
            if not (curv > Float32(0)):
                if _reach[True](d, p, dn, n, rows, kind, -BOUNDARY, reach, True, least, most):
                    for j in range(size):  # small-loop(over the unknowns)
                        d[unsafe_offset=j] = _nd_add(d[unsafe_offset=j], _nd_mul(most, p[unsafe_offset=j]))
                break
            var t = _nd_div(rr, curv)
            for j in range(size):  # small-loop(over the unknowns)
                u[unsafe_offset=j] = _nd_mul(t, p[unsafe_offset=j])
                next[unsafe_offset=j] = _nd_add(d[unsafe_offset=j], u[unsafe_offset=j])
            if _norm(next, size) >= reach:
                if _reach[True](d, u, dn, n, rows, kind, -BOUNDARY, reach, False, least, most):
                    for j in range(size):  # small-loop(over the unknowns)
                        d[unsafe_offset=j] = _nd_add(d[unsafe_offset=j], _nd_mul(most, u[unsafe_offset=j]))
                break
            if not _inside(next, n, rows, kind, dn, -BOUNDARY):
                if _reach[True](d, u, dn, n, rows, kind, -BOUNDARY, reach, False, least, most):
                    for j in range(size):  # small-loop(over the unknowns)
                        held[unsafe_offset=j] = _nd_add(d[unsafe_offset=j], _nd_mul(most, u[unsafe_offset=j]))
            _copy(d, next, size)
            for j in range(size):  # small-loop(over the unknowns)
                r[unsafe_offset=j] = _nd_add(r[unsafe_offset=j], _nd_mul(t, hp[unsafe_offset=j]))
            _project(how, C, s, M, n, rows, r, y, u, plan, own)
            var after = opt_dot(r, r, size)
            var beta = _nd_div(after, rr)
            for j in range(size):  # small-loop(over the unknowns)
                p[unsafe_offset=j] = _nd_sub(_nd_mul(beta, p[unsafe_offset=j]), r[unsafe_offset=j])
            rr = after
        if not _inside(d, n, rows, kind, dn, -BOUNDARY):
            _copy(d, held, size)
        for j in range(size):  # small-loop(over the unknowns): the whole step
            d[unsafe_offset=j] = _nd_add(dn[unsafe_offset=j], d[unsafe_offset=j])
        for i in range(rows):  # small-loop(over the slacks): the rounding of the step to the floor
            d[unsafe_offset=n + i] = opt_max(d[unsafe_offset=n + i], -BOUNDARY)
        # the model's fall and the penalty
        _curved[RULES, QUASI, DIFF, LEARN, ASKS](kind_, x, n, A, b, m, alpha, state, d, hp, work, B, eq, neq, es, iq, niq, iw, tan,
                                                 part, jac, v.unsafe_offset(fixed), schemes, xt, R)
        comptime if ASKS:
            if asks.ended(words_):
                return
        nhev += 1
        for i in range(rows):  # small-loop(over the rows)
            hp[unsafe_offset=n + i] = _nd_mul(hs[unsafe_offset=i], d[unsafe_offset=n + i])
        var model = _nd_add(_nd_mul(Float32(0.5), opt_dot(d, hp, size)), opt_dot(g, d, size))
        _apply(C, s, n, rows, d, y)
        for i in range(rows):  # small-loop(over the rows)
            y[unsafe_offset=i] = _nd_add(y[unsafe_offset=i], c[unsafe_offset=i])
        var size_c = _norm(c, rows)
        var gain = opt_max(Float32(1.0e-16), _nd_sub(size_c, _norm(y, rows)))
        var previous = penalty
        if model > Float32(0):
            penalty = opt_max(penalty, _nd_div(model, _nd_mul(Float32(0.7), gain)))
        var predicted = _nd_add(-model, _nd_mul(penalty, gain))
        # the trial point
        for j in range(n):  # small-loop(over the variables)
            xt[unsafe_offset=j] = _nd_add(x[unsafe_offset=j], d[unsafe_offset=j])
        for i in range(rows):  # small-loop(over the rows)
            sn[unsafe_offset=i] = _nd_add(s[unsafe_offset=i], _nd_mul(s[unsafe_offset=i], d[unsafe_offset=n + i]))
            comptime if RULES:
                if i < fixed:
                    rawn[unsafe_offset=i] = _nd_sub(opt_dot(C.unsafe_offset(i * n), xt, n), rb[unsafe_offset=i])
            else:
                cn[unsafe_offset=i] = _nd_add(_nd_sub(opt_dot(C.unsafe_offset(i * n), xt, n), rb[unsafe_offset=i]), sn[unsafe_offset=i])
        comptime if RULES:
            _rule_raw_of[ASKS](eq, neq, est, iq, niq, iwt, xt, n, rawn.unsafe_offset(fixed), asks, words_)
            for i in range(rows):  # small-loop(over the rows)
                if kind[unsafe_offset=i] == Float32(2):
                    sn[unsafe_offset=i] = -rawn[unsafe_offset=i]
                cn[unsafe_offset=i] = _nd_add(rawn[unsafe_offset=i], sn[unsafe_offset=i])
        var ft = rules_objective[ASKS](kind_, xt, n, A, b, m, alpha, gt, True, other)
        comptime if ASKS:
            if asks.ended(words_):
                return
        nfev += 1
        comptime if QUASI:
            kept_learn(B, n, turn, xt, gt, qs, u, first)
        comptime if LEARN:  # (`next` is free: the conjugate gradients are done)
            _rules_rows[ASKS](eq, neq, est, iq, niq, iwt, tan, col, n, Jt, schemes, marks, xt, next, asks, words_)
            comptime if ASKS:
                if asks.ended(words_):
                    return
            if _rules_visit(xl, dx, Jl, dJ, xt, Jt, rules, n):
                paired = True
                _rules_teach(R, n, dx, dJ, v.unsafe_offset(fixed), low, high, rs, dg, mw, untaught)
        var trial = _barrier_value(ft, mu, sn, kind, rows)
        var fallen = _nd_sub(_nd_add(value, _nd_mul(penalty, size_c)),
                             _nd_add(trial, _nd_mul(penalty, _norm(cn, rows))))
        var ratio = _nd_div(fallen, predicted)
        comptime if RULES:  # C2: a step refused for the constraints' curvature is tried again with its error taken back
            if rows > 0 and not (ratio >= SUFFICIENT):
                for j in range(size):  # small-loop(over the unknowns): the tangential part
                    u[unsafe_offset=j] = _nd_sub(d[unsafe_offset=j], dn[unsafe_offset=j])
                if dn_size <= _nd_mul(Float32(0.1), _norm(u, size)):
                    for i in range(rows):  # small-loop(over the rows)
                        y[unsafe_offset=i] = -cn[unsafe_offset=i]
                    _solve(how, M, n, rows, y, newton, plan, own)
                    _apply_t(C, s, n, rows, y, newton)
                    var t = Float32(1)
                    for i in range(rows):  # small-loop(over the slacks): inside their floor
                        var di = newton[unsafe_offset=n + i]
                        if kind[unsafe_offset=i] != Float32(0) and di < Float32(0):
                            t = opt_min(t, opt_max(_nd_div(_nd_sub(-BOUNDARY, d[unsafe_offset=n + i]), di), Float32(0)))
                    for j in range(n):  # small-loop(over the variables)
                        xt[unsafe_offset=j] = _nd_add(x[unsafe_offset=j], _nd_add(d[unsafe_offset=j], _nd_mul(t, newton[unsafe_offset=j])))
                    _rule_raw_of[ASKS](eq, neq, est, iq, niq, iwt, xt, n, rawn.unsafe_offset(fixed), asks, words_)
                    for i in range(rows):  # small-loop(over the rows)
                        sn[unsafe_offset=i] = _nd_add(s[unsafe_offset=i], _nd_mul(s[unsafe_offset=i], _nd_add(d[unsafe_offset=n + i], _nd_mul(t, newton[unsafe_offset=n + i]))))
                        if i < fixed:
                            rawn[unsafe_offset=i] = _nd_sub(opt_dot(C.unsafe_offset(i * n), xt, n), rb[unsafe_offset=i])
                        if kind[unsafe_offset=i] == Float32(2):
                            sn[unsafe_offset=i] = -rawn[unsafe_offset=i]
                        cn[unsafe_offset=i] = _nd_add(rawn[unsafe_offset=i], sn[unsafe_offset=i])
                    ft = rules_objective[ASKS](kind_, xt, n, A, b, m, alpha, gt, True, other)
                    comptime if ASKS:
                        if asks.ended(words_):
                            return
                    nfev += 1
                    comptime if QUASI:
                        kept_learn(B, n, turn, xt, gt, qs, u, first)
                    comptime if LEARN:
                        _rules_rows[ASKS](eq, neq, est, iq, niq, iwt, tan, col, n, Jt, schemes, marks, xt, next, asks, words_)
                        comptime if ASKS:
                            if asks.ended(words_):
                                return
                        if _rules_visit(xl, dx, Jl, dJ, xt, Jt, rules, n):
                            paired = True
                            _rules_teach(R, n, dx, dJ, v.unsafe_offset(fixed), low, high, rs, dg, mw, untaught)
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
            comptime if ASKS:
                turned = not turned
            comptime if RULES:  # the programs at the new point: their values, their words, the rows and C C'
                _copy(raw, rawn, rows)
                var moved = es
                es = est
                est = moved
                moved = iw
                iw = iwt
                iwt = moved
                comptime if LEARN:
                    _copy(C.unsafe_offset(fixed * n), Jt, rules * n)  # (the rows of the last trial, which is this point)
                else:
                    if neq > 0:
                        _rule_matrix[DIFF](eq, neq, es, tan, col, n, False, C.unsafe_offset(fixed * n), schemes.unsafe_offset(DF_EQ_JAC), marks, x,
                                           xt)
                    if niq > 0:
                        _rule_matrix[DIFF](iq, niq, iw, tan, col, n, True, C.unsafe_offset((fixed + neq) * n), schemes.unsafe_offset(DF_IQ_JAC),
                                           marks, x, xt)
                if asked == TF_NORMAL:
                    for i in range(fixed, rows):  # small-loop(over the programs' rows)
                        for j in range(i + 1):  # small-loop(over the rows up to this one: each pair once)
                            G[unsafe_offset=i * rows + j] = opt_dot(C.unsafe_offset(i * n), C.unsafe_offset(j * n), n)
                            G[unsafe_offset=j * rows + i] = G[unsafe_offset=i * rows + j]
        else:
            penalty = previous
    if status != TC_MAXITER:
        var vtol = opt_max(pf[unsafe_offset=XF_GTOL], _nd_mul(GRAD_NOISE, opt_max(largest, opt_norm_inf(x, n))))
        if violation > vtol:
            status = TC_VIOLATED
    _finish(info, status, it, nfev, nfev, f)
    info[unsafe_offset=XI_NHEV] = Float32(0 if QUASI else nhev)  # (scipy's: a kept matrix evaluates no Hessian)
    comptime if DIFF and not QUASI:  # nor does a difference: its products are gradients
        var gradients = difference_gradients(Int(schemes[unsafe_offset=DF_HESS]))
        if gradients > 0:
            info[unsafe_offset=XI_NJEV] = Float32(nfev + nhev * gradients)
            info[unsafe_offset=XI_NHEV] = Float32(0)
    info[unsafe_offset=XI_CG] = Float32(steps)
    info[unsafe_offset=XI_OPTIMALITY] = optimality
    info[unsafe_offset=XI_VIOLATION] = violation
    info[unsafe_offset=XI_RADIUS] = radius
    info[unsafe_offset=XI_PENALTY] = penalty
    info[unsafe_offset=XI_BARRIER] = mu
