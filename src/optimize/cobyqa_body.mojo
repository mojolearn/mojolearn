# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""COBYQA (lane w787): Ragonneau's and Zhang's constrained optimization by quadratic approximations (Ragonneau's thesis,
2022), which scipy.optimize.minimize(method='COBYQA') runs (scipy/_external/cobyqa/{main,framework,models}.py), in
float32.

THE METHOD. The objective and each constraint that is a program are interpolated at 2 n + 1 points by quadratics; of
the many that fit, the one whose Hessian moves least from the last one's is taken (Powell's symmetric Broyden update).
Each iteration solves the trust-region subproblem of a sequential quadratic program around the best point: the
Lagrangian's Hessian, the constraints linearized, bounds always kept; its step in two parts (Byrd and Omojokun:
optimize/cobyqa_steps_body.mojo). The point is judged by the l2 merit function f + mu |violation|, takes the place of
an interpolation point, and the radius follows the ratio of what was gained to what the models said. Where the points
stand badly one of them is moved by a step that keeps the interpolation system far from singular; where steps are
short and the points stand well the resolution falls from initial_tr_radius to final_tr_radius, where the method ends.

THE INTERPOLATION SYSTEM, (3 n + 2) square, is symmetric: it is scaled and split by Jacobi's rotations
(pmx/words.mojo's cells) once for every change of the points, and every model, Lagrange polynomial and determinant is
read from that; an eigenvalue under float32's epsilon is left out, and the points are then improved.

WHERE IT DIFFERS FROM THE REFERENCE: float32 (its thresholds are float32's); the multipliers are taken at the best
point after the iteration (the reference adds the step to it once more) and are 0 when no constraint is active; the
points kept to choose the answer from are at most 200, the oldest leaving first.

A start is one unit (optimize/search_cells.mojo) on one thread or host task: every point after the first ones, which
are one launch of their own (optimize/free_body.mojo), depends on the one before. No allocation, no module state."""
from std.sys import is_defined
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf
from optimize.cobyqa_steps_body import (
    StepCurve, cauchy_step, line_step, normal_scratch, normal_step, span_out, tangent_scratch, tangent_space,
    tangent_step,
)
from optimize.free_body import (
    FI_FUN, FI_MAXCV, FI_NFEV, FI_NIT, FI_STATUS, FQ_EQUAL, FQ_EQ_COUNT, FQ_FREE, FQ_HELD, FQ_HI, FQ_IQ_COUNT,
    FQ_KEEP, FQ_LEN, FQ_LO, FQ_MAXFEV, FQ_MAXITER, FQ_N, FQ_ROWS, FQ_SHIFT, FQ_UNDER, FQ_VALUES, FQ_X0, FS_CTOL,
    FS_RHOBEG, FS_RHOEND, FS_TARGET, cobyqa_base, cobyqa_offset, free_eval_of, free_moderate, free_row,
)
from optimize.asked_rules import ASKED_OBJECTIVE, AskedPrograms  # lane w1254: ASKS
from usermodel.arith import int_word, word_int
from usermodel.asked import ask_keep, ask_kept, ask_load, ask_store
from optimize.linalg_body import PF, PI, opt_abs, opt_clamp, opt_dot, opt_max, opt_min, opt_sqrt, opt_sum_sq
from optimize.tools_body import SI_LEN, bounded_scratch, bounded_solve
from pmx.words import PMX_JACOBI_SWEEPS, pmx_jacobi_converged, pmx_jacobi_cs, pmx_jacobi_init, pmx_rotate_cols
from pmx.words import pmx_rotate_rows

comptime _EPS = Float32(1.1920928955078125e-07)
comptime _TINY = Float32(1.1754943508222875e-38)
comptime _BARRIER = Float32(9223372036854775808.0)  # 2^63, the reference's for this precision

#: OWED A/B (lane w1441; w1356 11): -D MOJOLEARN_OPTIMIZE_FAST_COBYQA_OPEN_ONCE, default off. An iteration that begins at the point
#: where the one before it ended, the base and the models as they were, takes the linearization that one left; the default
#: makes it again. The same words; nothing was run
comptime CQ_OPEN_ONCE = is_defined["MOJOLEARN_OPTIMIZE_FAST_COBYQA_OPEN_ONCE"]()

# ---- its status words, which are scipy's (cobyqa/settings.py ExitStatus)
comptime CQ_RADIUS = 0
comptime CQ_TARGET = 1
comptime CQ_FIXED = 2
comptime CQ_MAXFEV_ = 5
comptime CQ_MAXITER_ = 6
comptime CQ_LINALG = -2


@always_inline
def cobyqa_points(nf: Int) -> Int:
    return 2 * nf + 1


@always_inline
def cobyqa_scratch(n: Int, linear: Int, equal: Int, iq: Int, eq: Int, keep: Int, point: Int) -> Int:
    """The points and values, the models, the system, the linearized problem, the subproblems' own, the points kept,
    and one evaluation's (`point`) with its values."""
    var o = _Sqp(n, linear, equal, iq, eq)
    return o.end + keep * (n + 2) + o.nq + point


struct _Sqp(Movable):
    """The sizes and where each part stands in the scratch."""

    var n: Int
    var np: Int      # the interpolation points
    var nn: Int      # the order of the interpolation system
    var linear: Int  # the rows g z <= h and g z = h
    var equal: Int
    var iq: Int      # the programs' values, c <= 0 and c = 0
    var eq: Int
    var mu: Int      # all inequalities, all equalities
    var me: Int
    var nq: Int      # the models: the objective, the iq, the eq
    var qw: Int      # the words of one: constant, gradient, implicit Hessian (np), explicit Hessian (n x n)
    var base: Int
    var xpt: Int     # the points less the base, n words each
    var vals: Int    # nq values a point
    var quad: Int
    var sys: Int
    var vec: Int
    var inv: Int
    var rs: Int
    var sol: Int
    var tmp: Int
    var g: Int       # the objective's gradient at the best point; the Lagrangian's Hessian
    var hess: Int
    var jub: Int     # the constraints linearized at the best point: J d <= b, J d = b
    var bub: Int
    var jeq: Int
    var beq: Int
    var lub: Int     # their multipliers
    var leq: Int
    var lo: Int      # the bounds less the best point
    var hi: Int
    var normal: Int
    var tangent: Int
    var step: Int
    var other: Int
    var trial: Int
    var lag: Int     # a Lagrange polynomial's gradient at the best point, and its implicit Hessian
    var own: Int     # the subproblems' scratch
    var end: Int

    @always_inline
    def __init__(out self, n: Int, linear: Int, equal: Int, iq: Int, eq: Int):
        self.n = n
        self.np = cobyqa_points(n)
        self.nn = self.np + n + 1
        self.linear = linear
        self.equal = equal
        self.iq = iq
        self.eq = eq
        self.mu = linear + iq
        self.me = equal + eq
        self.nq = 1 + iq + eq
        self.qw = 1 + n + self.np + n * n
        self.base = 0
        self.xpt = n
        self.vals = self.xpt + n * self.np
        self.quad = self.vals + self.np * self.nq
        self.sys = self.quad + self.nq * self.qw
        self.vec = self.sys + self.nn * self.nn
        self.inv = self.vec + self.nn * self.nn
        self.rs = self.inv + self.nn
        self.sol = self.rs + self.nn
        self.tmp = self.sol + self.nn
        self.g = self.tmp + self.nn
        self.hess = self.g + n
        self.jub = self.hess + n * n
        self.bub = self.jub + self.mu * n
        self.jeq = self.bub + self.mu
        self.beq = self.jeq + self.me * n
        self.lub = self.beq + self.me
        self.leq = self.lub + self.mu
        self.lo = self.leq + self.me
        self.hi = self.lo + n
        self.normal = self.hi + n
        self.tangent = self.normal + n
        self.step = self.tangent + n
        self.other = self.step + n
        self.trial = self.other + n
        self.lag = self.trial + n
        self.own = self.lag + n + self.np
        # the largest of the subproblems': the two steps', and the multipliers' least squares over at most k columns
        var k = n + self.mu + self.me
        var most = max(normal_scratch(n, self.mu, self.me), tangent_scratch(n, self.mu) + self.mu)
        most = max(most, 1 + n * k + n + 2 * k + 3 * k + n + SI_LEN + bounded_scratch(n, k))
        self.end = self.own + max(most, n * n + 3 * n + 3 * self.mu)

    @always_inline
    def point(self, ws: PF, k: Int) -> PF:
        return ws.unsafe_offset(self.xpt + k * self.n)

    @always_inline
    def model(self, ws: PF, k: Int) -> PF:
        return ws.unsafe_offset(self.quad + k * self.qw)


struct _Lagrange(Movable, StepCurve):
    """d H d of the Lagrange polynomial whose implicit Hessian stands at `lag` + n (a struct field cannot expose
    AnyOrigin: the pointer is held untracked; the unit's scratch outlives every call)."""

    var ws: MutPointer[Float32, MutUntrackedOrigin]
    var xpt: Int
    var hess: Int
    var np: Int
    var n: Int

    def __init__(out self, o: _Sqp, ws: PF):
        self.ws = ws.unsafe_origin_cast[MutUntrackedOrigin]()
        self.xpt = o.xpt
        self.hess = o.lag + o.n
        self.np = o.np
        self.n = o.n

    @always_inline
    def curve(self, d: PF) -> Float32:
        var ws = self.ws.unsafe_origin_cast[MutAnyOrigin]()
        var acc = Float32(0)
        for k in range(self.np):  # small-loop(over the interpolation points)
            var v = opt_dot(ws.unsafe_offset(self.xpt + k * self.n), d, self.n)
            acc = _nd_add(acc, _nd_mul(ws[unsafe_offset=self.hess + k], _nd_mul(v, v)))
        return acc


# ---------------------------------------------------------------- the interpolation system


def _split(o: _Sqp, ws: PF, mut poor: Bool) -> Bool:
    """The system of the present points, scaled, as V diag(e) V^T: `inv` holds 1 / e, 0 where e is lost in rounding
    (`poor`). False when a word is not finite."""
    var n = o.n
    var np = o.np
    var nn = o.nn
    var scale = _EPS
    for k in range(np):  # small-loop(over the interpolation points)
        scale = opt_max(scale, opt_sqrt(opt_sum_sq(o.point(ws, k), n)))
    if not (scale < _nd_inf()):
        return False
    var a = ws.unsafe_offset(o.sys)
    for i in range(nn):  # small-loop(over the rows)
        for j in range(i, nn):  # small-loop(over the upper row)
            var v = Float32(0)
            if j < np:
                v = _nd_div(_nd_div(opt_dot(o.point(ws, i), o.point(ws, j), n), scale), scale)
                v = _nd_mul(Float32(0.5), _nd_mul(v, v))
            elif i < np:
                v = Float32(1) if j == np else _nd_div(ws[unsafe_offset=o.xpt + i * n + j - np - 1], scale)
            a[unsafe_offset=i * nn + j] = v
        ws[unsafe_offset=o.rs + i] = scale
        if i <= np:
            var sq = _nd_mul(scale, scale)
            ws[unsafe_offset=o.rs + i] = sq if i == np else _nd_div(Float32(1), sq)
    var p = ws.unsafe_offset(o.vec)
    for i in range(nn):  # small-loop(over the rows)
        for j in range(nn):  # small-loop(over the columns)
            pmx_jacobi_init(a, p, nn, i, j)
    for _ in range(PMX_JACOBI_SWEEPS):  # small-loop(over a fixed cap of Jacobi sweeps)
        if pmx_jacobi_converged(a, nn, nn):
            break
        for i in range(nn - 1):  # small-loop(over the rotation pairs, row order)
            for j in range(i + 1, nn):  # small-loop(over the rotation pairs, row order)
                var x = a[unsafe_offset=i * nn + j]
                if x == Float32(0):
                    continue
                var cs = pmx_jacobi_cs(a[unsafe_offset=i * nn + i], a[unsafe_offset=j * nn + j], x)
                for k in range(nn):  # small-loop(over one rotation's columns)
                    pmx_rotate_cols(a, nn, k, i, j, cs[0], cs[1])
                for k in range(nn):  # small-loop(over one rotation's rows)
                    pmx_rotate_rows(a, nn, k, i, j, cs[0], cs[1])
                for k in range(nn):  # small-loop(over one rotation of the eigenvectors)
                    pmx_rotate_cols(p, nn, k, i, j, cs[0], cs[1])
    poor = False
    for i in range(nn):  # small-loop(over the eigenvalues)
        var e = a[unsafe_offset=i * nn + i]
        if not (opt_abs(e) < _nd_inf()):
            return False
        ws[unsafe_offset=o.inv + i] = Float32(0)
        if opt_abs(e) > _EPS:
            ws[unsafe_offset=o.inv + i] = _nd_div(Float32(1), e)
        else:
            poor = True
    return True


def _solve(o: _Sqp, ws: PF, rhs: PF):
    """The system's solution for `rhs` (nn words, used up) at ws[o.sol ..]."""
    var nn = o.nn
    var p = ws.unsafe_offset(o.vec)
    for i in range(nn):  # small-loop(over the rows)
        rhs[unsafe_offset=i] = _nd_mul(rhs[unsafe_offset=i], ws[unsafe_offset=o.rs + i])
    for j in range(nn):  # small-loop(over the eigenvectors)
        var acc = Float32(0)
        for i in range(nn):  # small-loop(over the rows)
            acc = _nd_add(acc, _nd_mul(p[unsafe_offset=i * nn + j], rhs[unsafe_offset=i]))
        ws[unsafe_offset=o.sol + j] = _nd_mul(acc, ws[unsafe_offset=o.inv + j])
    for i in range(nn):  # small-loop(over the rows)
        rhs[unsafe_offset=i] = _nd_mul(opt_dot(p.unsafe_offset(i * nn), ws.unsafe_offset(o.sol), nn), ws[unsafe_offset=o.rs + i])
    for i in range(nn):  # small-loop(over the rows)
        ws[unsafe_offset=o.sol + i] = rhs[unsafe_offset=i]


@always_inline
def _solve_unit(o: _Sqp, ws: PF, k: Int):
    """The solution for the k-th unit vector: the k-th Lagrange polynomial's words."""
    for i in range(o.nn):  # small-loop(over the rows)
        ws[unsafe_offset=o.tmp + i] = Float32(1.0) if i == k else Float32(0.0)
    _solve(o, ws, ws.unsafe_offset(o.tmp))


def _determinants(o: _Sqp, ws: PF, at: PF, only: Int, dst: PF):
    """The system's determinant with point k moved to `at` (less the base), over its present one, for every k into
    dst, or for `only` into dst[0]: alpha_k beta + tau_k^2 (Powell, 2004, formula 2.12)."""
    var np = o.np
    var nn = o.nn
    var col = ws.unsafe_offset(o.tmp)
    var sq = opt_sum_sq(at, o.n)
    var beta = _nd_mul(Float32(0.5), _nd_mul(sq, sq))
    for turn in range(2):  # small-loop(the new column, then again, since the solution uses it up)
        for i in range(nn):  # small-loop(over the rows)
            var v = Float32(1)
            if i < np:
                v = opt_dot(o.point(ws, i), at, o.n)
                v = _nd_mul(Float32(0.5), _nd_mul(v, v))
            elif i > np:
                v = at[unsafe_offset=i - np - 1]
            if turn == 0:
                col[unsafe_offset=i] = v
            else:
                beta = _nd_sub(beta, _nd_mul(v, ws[unsafe_offset=o.sol + i]))
        if turn == 0:
            _solve(o, ws, col)
    for k in range(np):  # small-loop(over the interpolation points)
        if only >= 0 and k != only:
            continue
        var alpha = Float32(0)
        for j in range(nn):  # small-loop(over the eigenvectors)
            var v = _nd_mul(ws[unsafe_offset=o.vec + k * nn + j], ws[unsafe_offset=o.rs + k])
            alpha = _nd_add(alpha, _nd_mul(_nd_mul(v, v), ws[unsafe_offset=o.inv + j]))
        var tau = ws[unsafe_offset=o.sol + k]
        dst[unsafe_offset=0 if only >= 0 else k] = _nd_add(_nd_mul(alpha, beta), _nd_mul(tau, tau))


# ---------------------------------------------------------------- the models


def _model_at(o: _Sqp, ws: PF, k: Int, d: PF) -> Float32:
    """Model k at the base + d."""
    var c = o.model(ws, k)
    var n = o.n
    var acc = Float32(0)
    for i in range(o.np):  # small-loop(over the interpolation points)
        var v = opt_dot(o.point(ws, i), d, n)
        acc = _nd_add(acc, _nd_mul(c[unsafe_offset=1 + n + i], _nd_mul(v, v)))
    var e = c.unsafe_offset(1 + n + o.np)
    for i in range(n):  # small-loop(over the variables)
        acc = _nd_add(acc, _nd_mul(d[unsafe_offset=i], opt_dot(e.unsafe_offset(i * n), d, n)))
    return _nd_add(_nd_add(c[unsafe_offset=0], opt_dot(c.unsafe_offset(1), d, n)), _nd_mul(Float32(0.5), acc))


def _slope_at(o: _Sqp, ws: PF, c: PF, whole: Bool, d: PF, dst: PF):
    """The gradient of the model with the words c (`whole`: an explicit Hessian after the implicit one) at the base
    + d."""
    var n = o.n
    for j in range(n):  # small-loop(over the variables)
        dst[unsafe_offset=j] = c[unsafe_offset=1 + j]
        if whole:
            dst[unsafe_offset=j] = _nd_add(dst[unsafe_offset=j], opt_dot(c.unsafe_offset(1 + n + o.np + j * n), d, n))
    for i in range(o.np):  # small-loop(over the interpolation points)
        var x = o.point(ws, i)
        var v = _nd_mul(c[unsafe_offset=1 + n + i], opt_dot(x, d, n))
        for j in range(n):  # small-loop(over the variables)
            dst[unsafe_offset=j] = _nd_add(dst[unsafe_offset=j], _nd_mul(v, x[unsafe_offset=j]))


def _fit(o: _Sqp, ws: PF):
    """Every model made anew from the values at the points, its Hessian the least."""
    var n = o.n
    for k in range(o.nq):  # small-loop(over the models)
        for i in range(o.nn):  # small-loop(over the rows)
            ws[unsafe_offset=o.tmp + i] = ws[unsafe_offset=o.vals + i * o.nq + k] if i < o.np else Float32(0)
        _solve(o, ws, ws.unsafe_offset(o.tmp))
        var c = o.model(ws, k)
        c[unsafe_offset=0] = ws[unsafe_offset=o.sol + o.np]
        for i in range(n):  # small-loop(over the variables)
            c[unsafe_offset=1 + i] = ws[unsafe_offset=o.sol + o.np + 1 + i]
        for i in range(o.np):  # small-loop(over the interpolation points)
            c[unsafe_offset=1 + n + i] = ws[unsafe_offset=o.sol + i]
        for i in range(n * n):  # small-loop(over the explicit Hessian)
            c[unsafe_offset=1 + n + o.np + i] = Float32(0)


def _move_point(o: _Sqp, ws: PF, k: Int, at: PF, values: PF, mut poor: Bool) -> Bool:
    """Point k moves to the base + `at`, where the functions are `values` (nq words, used up); the models follow by the
    least change of their Hessians."""
    var n = o.n
    var np = o.np
    var x = o.point(ws, k)
    for m in range(o.nq):  # small-loop(over the models)
        var v = values[unsafe_offset=m]
        values[unsafe_offset=m] = _nd_sub(v, _model_at(o, ws, m, at))
        ws[unsafe_offset=o.vals + k * o.nq + m] = v
        var c = o.model(ws, m)
        var w = c[unsafe_offset=1 + n + k]
        c[unsafe_offset=1 + n + k] = Float32(0)
        for i in range(n):  # small-loop(over the rows)
            for j in range(n):  # small-loop(over the columns)
                var e = 1 + n + np + i * n + j
                c[unsafe_offset=e] = _nd_add(c[unsafe_offset=e], _nd_mul(w, _nd_mul(x[unsafe_offset=i], x[unsafe_offset=j])))
    for i in range(n):  # small-loop(over the variables)
        x[unsafe_offset=i] = at[unsafe_offset=i]
    if not _split(o, ws, poor):
        return False
    _solve_unit(o, ws, k)
    for m in range(o.nq):  # small-loop(over the models)
        var c = o.model(ws, m)
        var v = values[unsafe_offset=m]
        c[unsafe_offset=0] = _nd_add(c[unsafe_offset=0], _nd_mul(v, ws[unsafe_offset=o.sol + np]))
        for i in range(n):  # small-loop(over the variables)
            c[unsafe_offset=1 + i] = _nd_add(c[unsafe_offset=1 + i], _nd_mul(v, ws[unsafe_offset=o.sol + np + 1 + i]))
        for i in range(np):  # small-loop(over the interpolation points)
            c[unsafe_offset=1 + n + i] = _nd_add(c[unsafe_offset=1 + n + i], _nd_mul(v, ws[unsafe_offset=o.sol + i]))
    return True


def _move_base(o: _Sqp, ws: PF, best: Int) -> Bool:
    """The base moves to the best point; the models stay the same functions."""
    var n = o.n
    var np = o.np
    var d = ws.unsafe_offset(o.trial)
    var slope = ws.unsafe_offset(o.other)
    var middle = ws.unsafe_offset(o.normal)
    for i in range(n):  # small-loop(over the variables)
        d[unsafe_offset=i] = ws[unsafe_offset=o.xpt + best * n + i]
    for m in range(o.nq):  # small-loop(over the models)
        var c = o.model(ws, m)
        var value = _model_at(o, ws, m, d)
        _slope_at(o, ws, c, True, d, slope)
        for j in range(n):  # small-loop(over the variables)
            var acc = Float32(0)
            for k in range(np):  # small-loop(over the interpolation points)
                var x = _nd_sub(ws[unsafe_offset=o.xpt + k * n + j], _nd_mul(Float32(0.5), d[unsafe_offset=j]))
                acc = _nd_add(acc, _nd_mul(x, c[unsafe_offset=1 + n + k]))
            middle[unsafe_offset=j] = acc
        c[unsafe_offset=0] = value
        for i in range(n):  # small-loop(over the rows)
            c[unsafe_offset=1 + i] = slope[unsafe_offset=i]
            for j in range(n):  # small-loop(over the columns)
                var e = 1 + n + np + i * n + j
                c[unsafe_offset=e] = _nd_add(c[unsafe_offset=e], _nd_add(_nd_mul(d[unsafe_offset=i], middle[unsafe_offset=j]), _nd_mul(middle[unsafe_offset=i], d[unsafe_offset=j])))
    for i in range(n):  # small-loop(over the variables)
        ws[unsafe_offset=o.base + i] = _nd_add(ws[unsafe_offset=o.base + i], d[unsafe_offset=i])
        for k in range(np):  # small-loop(over the interpolation points)
            ws[unsafe_offset=o.xpt + k * n + i] = _nd_sub(ws[unsafe_offset=o.xpt + k * n + i], d[unsafe_offset=i])
    var poor = False
    return _split(o, ws, poor)


# ---------------------------------------------------------------- the merit


def _merit(o: _Sqp, ws: PF, rows: PF, d: PF, v: PF, mu: Float32, mut most: Float32) -> Float32:
    """f + mu |violation| at the base + d, where the functions are v; `most`: the largest violation."""
    var n = o.n
    var acc = Float32(0)
    most = Float32(0)
    for i in range(o.linear + o.equal + o.iq + o.eq):  # small-loop(over the constraints)
        var c: Float32
        if i < o.linear + o.equal:
            var row = rows.unsafe_offset(i * (n + 1))
            c = _nd_sub(_nd_add(opt_dot(row, ws.unsafe_offset(o.base), n), opt_dot(row, d, n)), row[unsafe_offset=n])
        else:
            c = v[unsafe_offset=1 + i - o.linear - o.equal]
        if i < o.linear or (i >= o.linear + o.equal and i < o.linear + o.equal + o.iq):
            c = opt_max(c, Float32(0))
        c = opt_abs(c)
        most = opt_max(most, c)
        acc = _nd_add(acc, _nd_mul(c, c))
    if mu > Float32(0) and acc > Float32(0):
        return _nd_add(v[unsafe_offset=0], _nd_mul(mu, opt_sqrt(acc)))
    return v[unsafe_offset=0]


def _best_point(o: _Sqp, ws: PF, rows: PF, mu: Float32, now: Int) -> Int:
    """The point of the least merit; the present one unless another is lower, or as low to rounding with less
    violation."""
    var best = now
    var r_best = Float32(0)
    var m_best = _merit(o, ws, rows, o.point(ws, now), ws.unsafe_offset(o.vals + now * o.nq), mu, r_best)
    var tol = _nd_mul(_nd_mul(Float32(10 * o.np), _EPS), opt_max(opt_abs(m_best), Float32(1)))
    for k in range(o.np):  # small-loop(over the interpolation points)
        if k == now:
            continue
        var r = Float32(0)
        var m = _merit(o, ws, rows, o.point(ws, k), ws.unsafe_offset(o.vals + k * o.nq), mu, r)
        if m < m_best or (m < _nd_add(m_best, tol) and r < r_best):
            best = k
            m_best = m
            r_best = r
    return best


def _linearized_miss(o: _Sqp, ws: PF, d: PF) -> Float32:
    """|violation| of the linearized constraints at the best point + d."""
    var acc = Float32(0)
    for i in range(o.mu + o.me):  # small-loop(over the constraints)
        var under = i < o.mu
        var row = ws.unsafe_offset(o.jub + i * o.n) if under else ws.unsafe_offset(o.jeq + (i - o.mu) * o.n)
        var r = _nd_sub(opt_dot(row, d, o.n), ws[unsafe_offset=o.bub + i] if under else ws[unsafe_offset=o.beq + i - o.mu])
        if under:
            r = opt_max(r, Float32(0))
        acc = _nd_add(acc, _nd_mul(r, r))
    return opt_sqrt(acc)


def _low_penalty(o: _Sqp, ws: PF, rows: PF) -> Float32:
    """What the objective changes by over the points to what a constraint does."""
    var n = o.n
    var least = _nd_inf()
    var parts = o.linear + 2 * o.equal + o.iq + 2 * o.eq
    for i in range(parts):  # small-loop(over the constraints, an equality as two)
        var at = i
        var sign = Float32(1)
        if i >= o.linear + 2 * o.equal:  # a program's value, at `at` of a point's values
            at = i - o.linear - 2 * o.equal
            if at >= o.iq:
                sign = Float32(1.0) if (at - o.iq) % 2 == 0 else Float32(-1.0)
                at = o.iq + (at - o.iq) // 2
        elif i >= o.linear:
            sign = Float32(1.0) if (i - o.linear) % 2 == 0 else Float32(-1.0)
            at = o.linear + (i - o.linear) // 2
        var low = _nd_inf()
        var high = -_nd_inf()
        for k in range(o.np):  # small-loop(over the interpolation points)
            var c: Float32
            if i < o.linear + 2 * o.equal:
                var row = rows.unsafe_offset(at * (n + 1))
                c = _nd_sub(_nd_add(opt_dot(row, ws.unsafe_offset(o.base), n), opt_dot(row, o.point(ws, k), n)), row[unsafe_offset=n])
            else:
                c = ws[unsafe_offset=o.vals + k * o.nq + 1 + at]
            c = _nd_mul(sign, c)
            low = opt_min(low, c)
            high = opt_max(high, c)
        if low < _nd_mul(Float32(2), high):
            least = opt_min(least, _nd_sub(high, opt_min(Float32(0), low)))
    if not (least < _nd_inf()):
        return Float32(0)
    var f_low = ws[unsafe_offset=o.vals]
    var f_high = ws[unsafe_offset=o.vals]
    for k in range(1, o.np):  # small-loop(over the interpolation points)
        f_low = opt_min(f_low, ws[unsafe_offset=o.vals + k * o.nq])
        f_high = opt_max(f_high, ws[unsafe_offset=o.vals + k * o.nq])
    if least > _nd_mul(_TINY, _nd_sub(f_high, f_low)):
        return _nd_div(_nd_sub(f_high, f_low), least)
    return _nd_inf()


# ---------------------------------------------------------------- the subproblem's words


def _open(o: _Sqp, ws: PF, rows: PF, lo: PF, hi: PF, best: Int):
    """The bounds, the constraints linearized and the objective's gradient, all at the best point."""
    var n = o.n
    var x = o.point(ws, best)
    for i in range(n):  # small-loop(over the variables)
        ws[unsafe_offset=o.lo + i] = opt_min(_nd_sub(_nd_sub(lo[unsafe_offset=i], ws[unsafe_offset=o.base + i]), x[unsafe_offset=i]), Float32(0))
        ws[unsafe_offset=o.hi + i] = opt_max(_nd_sub(_nd_sub(hi[unsafe_offset=i], ws[unsafe_offset=o.base + i]), x[unsafe_offset=i]), Float32(0))
    for i in range(o.linear + o.equal):  # small-loop(over the linear rows)
        var row = rows.unsafe_offset(i * (n + 1))
        var under = i < o.linear
        var dst = ws.unsafe_offset(o.jub + i * n) if under else ws.unsafe_offset(o.jeq + (i - o.linear) * n)
        for j in range(n):  # small-loop(over the variables)
            dst[unsafe_offset=j] = row[unsafe_offset=j]
        var b = _nd_sub(_nd_sub(row[unsafe_offset=n], opt_dot(row, ws.unsafe_offset(o.base), n)), opt_dot(row, x, n))
        if under:
            ws[unsafe_offset=o.bub + i] = b
        else:
            ws[unsafe_offset=o.beq + i - o.linear] = b
    for i in range(o.iq + o.eq):  # small-loop(over the programs' values)
        var under = i < o.iq
        var dst = ws.unsafe_offset(o.jub + (o.linear + i) * n) if under else ws.unsafe_offset(o.jeq + (o.equal + i - o.iq) * n)
        _slope_at(o, ws, o.model(ws, 1 + i), True, x, dst)
        var b = -ws[unsafe_offset=o.vals + best * o.nq + 1 + i]  # (the model's value there, without its rounding)
        if under:
            ws[unsafe_offset=o.bub + o.linear + i] = b
        else:
            ws[unsafe_offset=o.beq + o.equal + i - o.iq] = b
    _slope_at(o, ws, o.model(ws, 0), True, x, ws.unsafe_offset(o.g))


def _multipliers(o: _Sqp, ws: PF):
    """The multipliers of the constraints active at the best point, by least squares on the Lagrangian's gradient (the
    inequalities' and the bounds' nonnegative); 0 for the others."""
    var n = o.n
    for i in range(o.mu):  # small-loop(over the inequalities)
        ws[unsafe_offset=o.lub + i] = Float32(0)
    for i in range(o.me):  # small-loop(over the equalities)
        ws[unsafe_offset=o.leq + i] = Float32(0)
    var active = 0
    for i in range(o.mu):  # small-loop(over the inequalities)
        active += 1 if ws[unsafe_offset=o.bub + i] <= Float32(0) else 0
    if active + o.me == 0:
        return
    var a = ws.unsafe_offset(o.own)
    a[unsafe_offset=0] = Float32(0)
    var col = 0
    for pass_ in range(3):  # small-loop(the bounds, the inequalities, the equalities)
        for i in range(n if pass_ == 0 else (o.mu if pass_ == 1 else o.me)):  # small-loop(over one kind)
            if pass_ == 0:
                var down = ws[unsafe_offset=o.lo + i] >= Float32(0)
                if not down and ws[unsafe_offset=o.hi + i] > Float32(0):
                    continue
                for j in range(n):  # small-loop(over the variables)
                    a[unsafe_offset=1 + col * n + j] = Float32(0)
                a[unsafe_offset=1 + col * n + i] = Float32(-1.0) if down else Float32(1.0)
                col += 1
                continue
            if pass_ == 1 and ws[unsafe_offset=o.bub + i] > Float32(0):
                continue
            var row = ws.unsafe_offset((o.jub if pass_ == 1 else o.jeq) + i * n)
            for j in range(n):  # small-loop(over the variables)
                a[unsafe_offset=1 + col * n + j] = row[unsafe_offset=j]
            col += 1
    var b = a.unsafe_offset(1 + col * n)
    for j in range(n):  # small-loop(over the variables)
        b[unsafe_offset=j] = -ws[unsafe_offset=o.g + j]
    var lo = b.unsafe_offset(n)
    for i in range(col):  # small-loop(over the multipliers)
        lo[unsafe_offset=i] = -_nd_inf() if i >= col - o.me else Float32(0)
        lo[unsafe_offset=col + i] = _nd_inf()
    var x = lo.unsafe_offset(2 * col)
    bounded_solve(n, col, -1, a, x, x.unsafe_offset(3 * col + n + SI_LEN))
    var at = col - o.me
    for i in range(o.me):  # small-loop(over the equalities)
        ws[unsafe_offset=o.leq + i] = x[unsafe_offset=at + i]
    at -= active
    for i in range(o.mu):  # small-loop(over the inequalities)
        if ws[unsafe_offset=o.bub + i] <= Float32(0):
            ws[unsafe_offset=o.lub + i] = x[unsafe_offset=at]
            at += 1


def _lagrangian(o: _Sqp, ws: PF):
    """The Lagrangian's Hessian: the objective's model's and each program constraint's times its multiplier."""
    var n = o.n
    var h = ws.unsafe_offset(o.hess)
    for i in range(n * n):  # small-loop(over the Hessian)
        h[unsafe_offset=i] = Float32(0)
    for m in range(o.nq):  # small-loop(over the models)
        var w = Float32(1)
        if m > o.iq:
            w = ws[unsafe_offset=o.leq + o.equal + m - 1 - o.iq]
        elif m > 0:
            w = ws[unsafe_offset=o.lub + o.linear + m - 1]
        if w == Float32(0):
            continue
        var c = o.model(ws, m)
        for i in range(n * n):  # small-loop(over the Hessian)
            h[unsafe_offset=i] = _nd_add(h[unsafe_offset=i], _nd_mul(w, c[unsafe_offset=1 + n + o.np + i]))
        for k in range(o.np):  # small-loop(over the interpolation points)
            var x = o.point(ws, k)
            var v = _nd_mul(w, c[unsafe_offset=1 + n + k])
            for i in range(n):  # small-loop(over the rows)
                var vi = _nd_mul(v, x[unsafe_offset=i])
                for j in range(n):  # small-loop(over the columns)
                    h[unsafe_offset=i * n + j] = _nd_add(h[unsafe_offset=i * n + j], _nd_mul(vi, x[unsafe_offset=j]))


def _model_step(o: _Sqp, ws: PF, d: PF) -> Float32:
    """The subproblem's objective: g d + d H d / 2."""
    var acc = opt_dot(ws.unsafe_offset(o.g), d, o.n)
    for i in range(o.n):  # small-loop(over the variables)
        acc = _nd_add(acc, _nd_mul(_nd_mul(Float32(0.5), d[unsafe_offset=i]), opt_dot(ws.unsafe_offset(o.hess + i * o.n), d, o.n)))
    return acc


def _trust_step(o: _Sqp, ws: PF, radius: Float32):
    """The normal step, the tangential step, and their sum at ws[o.step ..]."""
    var n = o.n
    var own = ws.unsafe_offset(o.own)
    var lo = ws.unsafe_offset(o.trial)   # the bounds less the normal step
    var hi = ws.unsafe_offset(o.other)
    var normal = ws.unsafe_offset(o.normal)
    normal_step(ws.unsafe_offset(o.jub), ws.unsafe_offset(o.bub), o.mu, ws.unsafe_offset(o.jeq), ws.unsafe_offset(o.beq), o.me, ws.unsafe_offset(o.lo), ws.unsafe_offset(o.hi), n,
                _nd_mul(Float32(0.8), radius), normal, own)
    var rest = own.unsafe_offset(tangent_scratch(n, o.mu))  # the inequalities' room less the normal step
    for i in range(o.mu):  # small-loop(over the inequalities)
        rest[unsafe_offset=i] = opt_max(_nd_sub(ws[unsafe_offset=o.bub + i], opt_dot(ws.unsafe_offset(o.jub + i * n), normal, n)), Float32(0))
    var g = ws.unsafe_offset(o.lag)
    for i in range(n):  # small-loop(over the variables)
        lo[unsafe_offset=i] = opt_min(_nd_sub(ws[unsafe_offset=o.lo + i], normal[unsafe_offset=i]), Float32(0))
        hi[unsafe_offset=i] = opt_max(_nd_sub(ws[unsafe_offset=o.hi + i], normal[unsafe_offset=i]), Float32(0))
        g[unsafe_offset=i] = _nd_add(ws[unsafe_offset=o.g + i], opt_dot(ws.unsafe_offset(o.hess + i * n), normal, n))
    var room = opt_sqrt(opt_max(_nd_sub(_nd_mul(radius, radius), opt_sum_sq(normal, n)), Float32(0)))
    tangent_step(g, ws.unsafe_offset(o.hess), ws.unsafe_offset(o.jub), rest, o.mu, ws.unsafe_offset(o.jeq), o.me, lo, hi, n, room, ws.unsafe_offset(o.tangent), own)
    for i in range(n):  # small-loop(over the variables)
        ws[unsafe_offset=o.step + i] = _nd_add(normal[unsafe_offset=i], ws[unsafe_offset=o.tangent + i])


def _farthest(o: _Sqp, ws: PF, best: Int, mut dist: Float32) -> Int:
    """The interpolation point farthest from the best one."""
    var far = Float32(-1)
    var pick = 0
    for k in range(o.np):  # small-loop(over the interpolation points)
        var acc = Float32(0)
        for i in range(o.n):  # small-loop(over the variables)
            var e = _nd_sub(ws[unsafe_offset=o.xpt + k * o.n + i], ws[unsafe_offset=o.xpt + best * o.n + i])
            acc = _nd_add(acc, _nd_mul(e, e))
        if acc > far:
            far = acc
            pick = k
    dist = opt_sqrt(far)
    return pick


def _to_replace(o: _Sqp, ws: PF, best: Int, at: PF, radius: Float32, resolution: Float32) -> Int:
    """The point that gives way to the base + `at`: the largest determinant, weighted by the cube of the squared
    distance to the best point where that is long; never the best point."""
    var sigma = ws.unsafe_offset(o.own)
    _determinants(o, ws, at, -1, sigma)
    var unit = opt_max(_nd_mul(Float32(0.1), radius), resolution)
    unit = _nd_mul(unit, unit)
    var most = Float32(-1)
    var pick = 0 if best != 0 else 1
    for k in range(o.np):  # small-loop(over the interpolation points)
        if k == best:
            continue
        var acc = Float32(0)
        for i in range(o.n):  # small-loop(over the variables)
            var e = _nd_sub(ws[unsafe_offset=o.xpt + k * o.n + i], ws[unsafe_offset=o.xpt + best * o.n + i])
            acc = _nd_add(acc, _nd_mul(e, e))
        var w = opt_max(Float32(1), _nd_div(acc, unit))
        w = _nd_mul(_nd_mul(_nd_mul(w, w), w), opt_abs(sigma[unsafe_offset=k]))
        if w > most:
            most = w
            pick = k
    return pick


def _geometry_step(o: _Sqp, ws: PF, best: Int, k: Int, radius: Float32):
    """The step at ws[o.step ..] from the best point to where point k helps the interpolation system most: the largest
    determinant of a Cauchy step on point k's Lagrange polynomial, of steps along the lines to the other points, and,
    with constraints, of a Cauchy step along the active ones where it stays near the feasible points."""
    var n = o.n
    var x = o.point(ws, best)
    _solve_unit(o, ws, k)
    var g = ws.unsafe_offset(o.lag)
    for i in range(o.np):  # small-loop(over the interpolation points)
        ws[unsafe_offset=o.lag + n + i] = ws[unsafe_offset=o.sol + i]
    for j in range(n):  # small-loop(over the variables)
        var acc = ws[unsafe_offset=o.sol + o.np + 1 + j]
        for i in range(o.np):  # small-loop(over the interpolation points)
            acc = _nd_add(acc, _nd_mul(_nd_mul(ws[unsafe_offset=o.sol + i], opt_dot(o.point(ws, i), x, n)), ws[unsafe_offset=o.xpt + i * n + j]))
        g[unsafe_offset=j] = acc
    var curve = _Lagrange(o, ws)
    var lo = ws.unsafe_offset(o.lo)
    var hi = ws.unsafe_offset(o.hi)
    var step = ws.unsafe_offset(o.step)
    var other = ws.unsafe_offset(o.other)
    var own = ws.unsafe_offset(o.own)
    var at = ws.unsafe_offset(o.trial)
    var sigma = Float32(0)
    cauchy_step[_Lagrange](curve, g, lo, hi, n, radius, step, own)
    for i in range(n):  # small-loop(over the variables)
        at[unsafe_offset=i] = _nd_add(x[unsafe_offset=i], step[unsafe_offset=i])
    _determinants(o, ws, at, k, own)
    sigma = opt_abs(own[unsafe_offset=0])
    line_step[_Lagrange](curve, g, ws.unsafe_offset(o.xpt), o.np, best, lo, hi, n, radius, other, own)
    for i in range(n):  # small-loop(over the variables)
        at[unsafe_offset=i] = _nd_add(x[unsafe_offset=i], other[unsafe_offset=i])
    _determinants(o, ws, at, k, own)
    if opt_abs(own[unsafe_offset=0]) > sigma:
        sigma = opt_abs(own[unsafe_offset=0])
        for i in range(n):  # small-loop(over the variables)
            step[unsafe_offset=i] = other[unsafe_offset=i]
    if o.mu + o.me == 0:
        return
    var basis = own
    var free_lo = basis.unsafe_offset(n * n)
    var free_hi = free_lo.unsafe_offset(n)
    var v = free_hi.unsafe_offset(n)
    var free_ub = v.unsafe_offset(n)
    var size = Float32(1)
    for i in range(n):  # small-loop(over the variables)
        if opt_abs(lo[unsafe_offset=i]) < _nd_inf():
            size = opt_max(size, opt_abs(lo[unsafe_offset=i]))
        if opt_abs(hi[unsafe_offset=i]) < _nd_inf():
            size = opt_max(size, opt_abs(hi[unsafe_offset=i]))
    var near = _nd_mul(_nd_mul(Float32(10 * n), _EPS), size)
    for i in range(n):  # small-loop(over the variables)
        free_lo[unsafe_offset=i] = Float32(1.0) if lo[unsafe_offset=i] <= -near else Float32(0.0)
        free_hi[unsafe_offset=i] = Float32(1.0) if hi[unsafe_offset=i] >= near else Float32(0.0)
    size = Float32(1)
    for i in range(o.mu):  # small-loop(over the inequalities)
        size = opt_max(size, opt_abs(ws[unsafe_offset=o.bub + i]))
    near = _nd_mul(_nd_mul(Float32(10 * max(o.mu, 1)), _EPS), size)
    for i in range(o.mu):  # small-loop(over the inequalities)
        free_ub[unsafe_offset=i] = Float32(1.0) if ws[unsafe_offset=o.bub + i] >= near else Float32(0.0)
    var active = tangent_space(ws.unsafe_offset(o.jub), o.mu, ws.unsafe_offset(o.jeq), o.me, n, free_lo, free_hi, free_ub, basis, v)
    span_out(basis, active, g, n, other)
    var length = opt_sqrt(opt_sum_sq(other, n))
    if active == 0 or active >= n or not (length > _nd_mul(_TINY, radius)):
        return
    var c = _nd_div(radius, length)
    for i in range(n):  # small-loop(over the variables)
        other[unsafe_offset=i] = _nd_mul(c, other[unsafe_offset=i])
    if curve.curve(other) < Float32(0):
        for i in range(n):  # small-loop(over the variables)
            other[unsafe_offset=i] = -other[unsafe_offset=i]
    var miss = Float32(0)
    var held = Float32(0)
    for i in range(n):  # small-loop(over the variables)
        miss = opt_max(miss, opt_max(_nd_sub(lo[unsafe_offset=i], other[unsafe_offset=i]), _nd_sub(other[unsafe_offset=i], hi[unsafe_offset=i])))
        if free_lo[unsafe_offset=i] == Float32(0) or free_hi[unsafe_offset=i] == Float32(0):
            held = opt_max(held, opt_abs(other[unsafe_offset=i]))
    for i in range(o.mu):  # small-loop(over the inequalities)
        var r = opt_dot(ws.unsafe_offset(o.jub + i * n), other, n)
        miss = opt_max(miss, _nd_sub(r, ws[unsafe_offset=o.bub + i]))
        if free_ub[unsafe_offset=i] == Float32(0):
            held = opt_max(held, opt_abs(r))
    for i in range(o.me):  # small-loop(over the equalities)
        miss = opt_max(miss, opt_abs(_nd_sub(opt_dot(ws.unsafe_offset(o.jeq + i * n), other, n), ws[unsafe_offset=o.beq + i])))
    if miss > opt_min(_nd_mul(Float32(10), held), _nd_mul(Float32(1e-2), radius)):
        return
    for i in range(n):  # small-loop(over the variables)
        other[unsafe_offset=i] = opt_clamp(other[unsafe_offset=i], lo[unsafe_offset=i], hi[unsafe_offset=i])
        at[unsafe_offset=i] = _nd_add(x[unsafe_offset=i], other[unsafe_offset=i])
    _determinants(o, ws, at, k, own)
    if opt_abs(own[unsafe_offset=0]) >= _nd_mul(Float32(0.1), sigma):
        for i in range(n):  # small-loop(over the variables)
            step[unsafe_offset=i] = other[unsafe_offset=i]


# ---------------------------------------------------------------- the points kept


def _keep(ws: PF, at: Int, n: Int, most: Int, held: Int, z: PF, f: Float32, c: Float32) -> Int:
    """The point z joins the ones kept unless one of them has no larger value and no larger violation; those for which
    z has neither leave, and the oldest where there is no room. How many are kept. A point: f, c, z."""
    var row = n + 2
    var count = 0
    for k in range(held):  # small-loop(over the points kept)
        if ws[unsafe_offset=at + k * row] <= f and ws[unsafe_offset=at + k * row + 1] <= c:
            return held
    for k in range(held):  # small-loop(over the points kept)
        if f <= ws[unsafe_offset=at + k * row] and c <= ws[unsafe_offset=at + k * row + 1]:
            continue
        if count != k:
            for i in range(row):  # small-loop(over a point's words)
                ws[unsafe_offset=at + count * row + i] = ws[unsafe_offset=at + k * row + i]
        count += 1
    if count == most:
        for i in range((most - 1) * row):  # small-loop(over the points behind the oldest)
            ws[unsafe_offset=at + i] = ws[unsafe_offset=at + row + i]
        count -= 1
    ws[unsafe_offset=at + count * row] = f
    ws[unsafe_offset=at + count * row + 1] = c
    for i in range(n):  # small-loop(over the variables)
        ws[unsafe_offset=at + count * row + 2 + i] = z[unsafe_offset=i]
    return count + 1


def _choose(ws: PF, at: Int, n: Int, held: Int, mu: Float32, ctol: Float32) -> Int:
    """Among the points whose violation is at most ctol the one of the least value, else the one of the least
    f + mu c; of equals the one of less violation, then the later one."""
    var row = n + 2
    var best = -1
    var best_f = Float32(0)
    var best_c = Float32(0)
    for within in range(2):  # small-loop(the feasible points, then all)
        for k in range(held):  # small-loop(over the points kept)
            var c = ws[unsafe_offset=at + k * row + 1]
            if within == 0 and not (c <= ctol):
                continue
            var f = ws[unsafe_offset=at + k * row]
            if within == 1:
                f = _nd_add(f, _nd_mul(mu, c))
            if best < 0 or f < best_f or (f == best_f and c <= best_c):
                best = k
                best_f = f
                best_c = c
        if best >= 0:
            return best
    return 0


# ---------------------------------------------------------------- the solve


@always_inline
def cobyqa_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Start t by COBYQA from the values of its first points (`free_point_unit`)."""
    var n = Int(q[unsafe_offset=FQ_FREE])
    var row = 1 + Int(q[unsafe_offset=FQ_IQ_COUNT]) + Int(q[unsafe_offset=FQ_EQ_COUNT])
    cobyqa_solve(t, a.unsafe_offset(Int(q[unsafe_offset=FQ_X0]) + t * n), s.unsafe_offset(Int(q[unsafe_offset=FQ_VALUES]) + t * cobyqa_points(n) * row), a, q,
                 s.unsafe_offset(t * free_row(Int(q[unsafe_offset=FQ_N]))), ws, AskedPrograms(), s)


@always_inline
def cobyqa_saved_words(n: Int, linear: Int, equal: Int, iq: Int, eq: Int, keep: Int) -> Int:
    """The words an asking instance saves of an iteration: the scratch before one evaluation's (at most)."""
    return cobyqa_scratch(n, linear, equal, iq, eq, keep, 0)


@always_inline
def cobyqa_solve[ASKS: Bool = False](t: Int, x0: PF, first: PF, a: PF, q: PI, dst: PF, ws: PF, asks: AskedPrograms, words: PF):
    """Problem t from x0, whose first points' values are at `first`, 1 + iq + eq words each; the answer into dst (x and
    the FI_* words). ASKS (lane w1254; usermodel/asked.mojo): a program calls the library: `asks`, the states and tapes among
    `words`, read by no other instance. Saved at every iteration (the points, the models, the system, the points kept): a
    round asks again at most three points."""
    var full = Int(q[unsafe_offset=FQ_N])
    var n = Int(q[unsafe_offset=FQ_FREE])
    var o = _Sqp(n, Int(q[unsafe_offset=FQ_UNDER]), Int(q[unsafe_offset=FQ_EQUAL]), Int(q[unsafe_offset=FQ_IQ_COUNT]), Int(q[unsafe_offset=FQ_EQ_COUNT]))
    var rows = a.unsafe_offset(Int(q[unsafe_offset=FQ_ROWS]))
    var lo = a.unsafe_offset(Int(q[unsafe_offset=FQ_LO]))
    var hi = a.unsafe_offset(Int(q[unsafe_offset=FQ_HI]))
    var maxfev = Int(q[unsafe_offset=FQ_MAXFEV])
    var maxiter = Int(q[unsafe_offset=FQ_MAXITER])
    var end = a[unsafe_offset=FS_RHOEND]
    var ctol = a[unsafe_offset=FS_CTOL]
    var target = a[unsafe_offset=FS_TARGET]
    var radius = a[unsafe_offset=FS_RHOBEG]
    var resolution = radius
    var kept = o.end
    var most_kept = Int(q[unsafe_offset=FQ_KEEP])
    var values = ws.unsafe_offset(kept + most_kept * (n + 2))  # one point's: the objective's place, then the programs'
    var scr = values.unsafe_offset(o.nq)
    var trial = ws.unsafe_offset(o.trial)
    var step = ws.unsafe_offset(o.step)
    var status = CQ_MAXITER_
    var over = False
    var held = 0
    var nf = min(o.np, maxfev)
    var bad = False
    for i in range(n):  # small-loop(over the variables)
        var side = 0
        ws[unsafe_offset=o.base + i] = cobyqa_base(x0[unsafe_offset=i], lo[unsafe_offset=i], hi[unsafe_offset=i], radius, side)
        for k in range(o.np):  # small-loop(over the first points)
            ws[unsafe_offset=o.xpt + k * n + i] = cobyqa_offset(k, n, i, side, radius)
    for k in range(o.np):  # small-loop(over the first points)
        var src = first.unsafe_offset(k * o.nq)
        for m in range(o.nq):  # small-loop(over the functions)
            ws[unsafe_offset=o.vals + k * o.nq + m] = free_moderate(src[unsafe_offset=m], _BARRIER)
        if k >= nf:
            continue
        var c = Float32(0)
        _ = _merit(o, ws, rows, o.point(ws, k), ws.unsafe_offset(o.vals + k * o.nq), Float32(0), c)
        for i in range(n):  # small-loop(over the variables)
            trial[unsafe_offset=i] = _nd_add(ws[unsafe_offset=o.base + i], ws[unsafe_offset=o.xpt + k * n + i])
        held = _keep(ws, kept, n, most_kept, held, trial, ws[unsafe_offset=o.vals + k * o.nq], c)
        if ws[unsafe_offset=o.vals + k * o.nq] <= target and c <= ctol:
            status = CQ_TARGET
            over = True
    if not over and nf < o.np:
        status = CQ_MAXFEV_
        over = True
    var mu = Float32(0)
    var best = 0
    var opens = not over
    comptime if ASKS:
        opens = opens and not asks.resumes(words)  # (what a run that resumes loads below)
    if opens:
        if _split(o, ws, bad):
            _fit(o, ws)
            best = _best_point(o, ws, rows, mu, 0)
            _open(o, ws, rows, lo, hi, best)
            _multipliers(o, ws)
        else:
            status = CQ_LINALG
            over = True
    var it = 0
    var short = 0
    var very_short = 0
    var weak = 0
    var stands = -1  # CQ_OPEN_ONCE: the point whose linearization the scratch holds
    var saved = kept + most_kept * (n + 2)  # ASKS: the scratch before the values
    comptime if ASKS:
        if asks.resumes(words):
            var state = asks.state_of(words, ASKED_OBJECTIVE)
            ask_load(state, full, 0, ws, saved)
            radius = ask_kept(state, 0)
            resolution = ask_kept(state, 1)
            mu = ask_kept(state, 2)
            best = word_int(ask_kept(state, 3))
            it = word_int(ask_kept(state, 4))
            held = word_int(ask_kept(state, 5))
            nf = word_int(ask_kept(state, 6))
            var counts = word_int(ask_kept(state, 7))  # (three counts under 8 and a flag)
            short = counts % 8
            very_short = counts // 8 % 8
            weak = counts // 64 % 8
            bad = counts >= 512
    while not over:  # small-loop(over the iterations: a setting)
        comptime if ASKS:
            if asks.boundary(words, nf):
                var state = asks.state_of(words, ASKED_OBJECTIVE)
                ask_store(state, full, 0, ws, saved)
                ask_keep(state, 0, radius)
                ask_keep(state, 1, resolution)
                ask_keep(state, 2, mu)
                ask_keep(state, 3, int_word(best))
                ask_keep(state, 4, int_word(it))
                ask_keep(state, 5, int_word(held))
                ask_keep(state, 6, int_word(nf))
                ask_keep(state, 7, int_word(short + 8 * very_short + 64 * weak + (512 if bad else 0)))
        if it >= maxiter:
            status = CQ_MAXITER_
            break
        it += 1
        if opt_sqrt(opt_sum_sq(o.point(ws, best), n)) >= _nd_mul(Float32(10), radius):
            stands = -1
            if not _move_base(o, ws, best):
                status = CQ_LINALG
                break
        if not CQ_OPEN_ONCE or stands != best:
            _open(o, ws, rows, lo, hi, best)
        stands = -1  # (the iteration uses the words up)
        _lagrangian(o, ws)
        var before = radius
        _trust_step(o, ws, radius)
        var size = opt_sqrt(opt_sum_sq(step, n))
        var enhance = False
        var improve = False
        var pick = 0
        var dist = Float32(0)
        if not (size > _nd_mul(Float32(0.5), resolution)):  # too short to tell anything of the objective
            radius = _nd_mul(Float32(0.1), radius)
            if radius <= _nd_mul(Float32(1.4), resolution):
                radius = resolution
            if before > resolution:
                short = 0
                very_short = 0
            else:
                short += 1
                very_short += 1
                if size > _nd_mul(Float32(0.1), resolution):
                    very_short = 0
            if short >= 5 or very_short >= 3:
                short = 0
                very_short = 0
                enhance = True
            else:
                pick = _farthest(o, ws, best, dist)
                improve = dist > opt_max(radius, _nd_mul(Float32(2), resolution))
        else:
            # the weight mu large enough that the step lessens the merit's model
            var miss = _linearized_miss(o, ws, step)
            for i in range(n):  # small-loop(over the variables)
                trial[unsafe_offset=i] = Float32(0)
            var miss_now = _linearized_miss(o, ws, trial)
            var relief = opt_max(_nd_sub(miss_now, miss), Float32(0))
            var fall = _model_step(o, ws, step)
            var needed = opt_sqrt(_nd_add(opt_sum_sq(ws.unsafe_offset(o.lub), o.mu), opt_sum_sq(ws.unsafe_offset(o.leq), o.me)))
            if relief > _nd_mul(_TINY, opt_abs(fall)):
                needed = opt_max(needed, _nd_div(fall, relief))
            var same = True
            if mu <= _nd_mul(Float32(1.5), needed):
                mu = opt_max(_nd_mul(Float32(2), needed), Float32(1))
                var now = _best_point(o, ws, rows, mu, best)
                same = now == best
                best = now
            if same:
                var merit_new = Float32(0)
                var c = Float32(0)
                var tried = 0
                while True:  # small-loop(the step, then once more with a correction of the constraints' curvature)
                    if nf >= maxfev:
                        status = CQ_MAXFEV_
                        over = True
                        break
                    var f = _evaluate[ASKS](o, t, a, q, ws, best, lo, hi, values, scr, asks, words)
                    comptime if ASKS:
                        if asks.ended(words):
                            return
                    nf += 1
                    for i in range(n):  # small-loop(over the variables)
                        trial[unsafe_offset=i] = _nd_add(ws[unsafe_offset=o.xpt + best * n + i], step[unsafe_offset=i])
                    merit_new = _merit(o, ws, rows, trial, values, mu, c)
                    held = _keep(ws, kept, n, most_kept, held, ws.unsafe_offset(o.other), f, c)
                    if f <= target and c <= ctol:
                        status = CQ_TARGET
                        over = True
                        break
                    var unused = Float32(0)
                    var merit_old = _merit(o, ws, rows, o.point(ws, best), ws.unsafe_offset(o.vals + best * o.nq), mu, unused)
                    if tried > 0 or o.iq + o.eq == 0 or not (merit_new > merit_old) or not (
                            opt_sqrt(opt_sum_sq(ws.unsafe_offset(o.normal), n)) > _nd_mul(Float32(0.64), radius)):
                        break
                    tried = 1
                    normal_step(ws.unsafe_offset(o.jub), ws.unsafe_offset(o.bub), o.mu, ws.unsafe_offset(o.jeq), ws.unsafe_offset(o.beq), o.me, ws.unsafe_offset(o.lo), ws.unsafe_offset(o.hi), n,
                                size, ws.unsafe_offset(o.tangent), ws.unsafe_offset(o.own))
                    if not (opt_sum_sq(ws.unsafe_offset(o.tangent), n) > Float32(0)):
                        break
                    for i in range(n):  # small-loop(over the variables)
                        step[unsafe_offset=i] = opt_clamp(_nd_add(step[unsafe_offset=i], ws[unsafe_offset=o.tangent + i]), ws[unsafe_offset=o.lo + i], ws[unsafe_offset=o.hi + i])
                if over:
                    break
                var unused = Float32(0)
                var merit_old = _merit(o, ws, rows, o.point(ws, best), ws.unsafe_offset(o.vals + best * o.nq), mu, unused)
                var foreseen = _nd_sub(_nd_mul(mu, _nd_sub(miss_now, _linearized_miss(o, ws, step))),
                                       _model_step(o, ws, step))
                var gain = _nd_sub(merit_old, merit_new)
                var ratio = Float32(-1)
                if opt_abs(foreseen) > _nd_mul(_TINY, opt_abs(gain)):
                    ratio = _nd_div(gain, opt_abs(foreseen))
                size = opt_sqrt(opt_sum_sq(step, n))
                pick = _to_replace(o, ws, best, trial, radius, resolution)
                bad = False
                if not _move_point(o, ws, pick, trial, values, bad):
                    status = CQ_LINALG
                    break
                best = _best_point(o, ws, rows, mu, best)
                var half = _nd_mul(Float32(0.5), radius)
                if ratio <= Float32(0.1):
                    radius = half
                elif ratio <= Float32(0.7):
                    radius = opt_max(half, size)
                else:
                    radius = opt_min(_nd_mul(Float32(1.4142135), radius), opt_max(half, _nd_mul(Float32(2), size)))
                if radius <= _nd_mul(Float32(1.4), resolution):
                    radius = resolution
                if radius <= resolution:  # where the steps keep failing: the models of the least Hessians instead
                    if ratio >= Float32(0.01):
                        weak = 0
                    else:
                        weak += 1
                        _slope_at(o, ws, o.model(ws, 0), True, o.point(ws, best), ws.unsafe_offset(o.g))
                        for i in range(o.nn):  # small-loop(over the rows)
                            ws[unsafe_offset=o.tmp + i] = ws[unsafe_offset=o.vals + i * o.nq] if i < o.np else Float32(0)
                        _solve(o, ws, ws.unsafe_offset(o.tmp))
                        var least = ws.unsafe_offset(o.own)  # the least Hessian's model, as `_slope_at` reads one
                        least[unsafe_offset=0] = ws[unsafe_offset=o.sol + o.np]
                        for i in range(n):  # small-loop(over the variables)
                            least[unsafe_offset=1 + i] = ws[unsafe_offset=o.sol + o.np + 1 + i]
                        for i in range(o.np):  # small-loop(over the interpolation points)
                            least[unsafe_offset=1 + n + i] = ws[unsafe_offset=o.sol + i]
                        _slope_at(o, ws, least, False, o.point(ws, best), ws.unsafe_offset(o.other))
                        if opt_sqrt(opt_sum_sq(ws.unsafe_offset(o.g), n)) < _nd_mul(
                                Float32(10), opt_sqrt(opt_sum_sq(ws.unsafe_offset(o.other), n))):
                            weak = 0
                        if weak >= 3:
                            _fit(o, ws)
                            weak = 0
                _open(o, ws, rows, lo, hi, best)
                _multipliers(o, ws)
                pick = _farthest(o, ws, best, dist)
                improve = bad or (ratio <= Float32(0.1)
                                  and dist > opt_max(radius, _nd_mul(Float32(2), resolution)))
                enhance = before <= resolution and ratio <= Float32(0.1) and not improve
                if not enhance and not improve:
                    stands = best
        if enhance:
            if resolution <= end:
                status = CQ_RADIUS
                break
            if _nd_mul(Float32(250), end) < resolution:
                resolution = _nd_mul(Float32(0.1), resolution)
            elif _nd_mul(Float32(16), end) < resolution:
                resolution = _nd_mul(opt_sqrt(resolution), opt_sqrt(end))
            else:
                resolution = end
            radius = opt_max(_nd_mul(Float32(0.5), radius), resolution)
            mu = opt_min(mu, _low_penalty(o, ws, rows))
            best = _best_point(o, ws, rows, mu, best)
        if improve and pick != best:
            _open(o, ws, rows, lo, hi, best)
            _geometry_step(o, ws, best, pick, radius)
            if nf >= maxfev:
                status = CQ_MAXFEV_
                break
            var f = _evaluate[ASKS](o, t, a, q, ws, best, lo, hi, values, scr, asks, words)
            comptime if ASKS:
                if asks.ended(words):
                    return
            nf += 1
            for i in range(n):  # small-loop(over the variables)
                trial[unsafe_offset=i] = _nd_add(ws[unsafe_offset=o.xpt + best * n + i], step[unsafe_offset=i])
            var c = Float32(0)
            _ = _merit(o, ws, rows, trial, values, mu, c)
            held = _keep(ws, kept, n, most_kept, held, ws.unsafe_offset(o.other), f, c)
            if f <= target and c <= ctol:
                status = CQ_TARGET
                break
            if not _move_point(o, ws, pick, trial, values, bad):
                status = CQ_LINALG
                break
            best = _best_point(o, ws, rows, mu, best)
    var answer = ws.unsafe_offset(kept + _choose(ws, kept, n, held, mu, ctol) * (n + 2))
    var shift = a.unsafe_offset(Int(q[unsafe_offset=FQ_SHIFT]))
    for j in range(full):  # small-loop(over the variables)
        dst[unsafe_offset=j] = a[unsafe_offset=Int(q[unsafe_offset=FQ_HELD]) + j]
    for k in range(n):  # small-loop(over the free variables)
        var z = opt_clamp(answer[unsafe_offset=2 + k], lo[unsafe_offset=k], hi[unsafe_offset=k])
        dst[unsafe_offset=Int(q[unsafe_offset=FQ_LEN + k])] = _nd_add(shift[unsafe_offset=k], _nd_mul(shift[unsafe_offset=n + k], z))
    dst[unsafe_offset=full + FI_STATUS] = Float32(status)
    dst[unsafe_offset=full + FI_FUN] = answer[unsafe_offset=0]
    dst[unsafe_offset=full + FI_MAXCV] = answer[unsafe_offset=1]
    dst[unsafe_offset=full + FI_NFEV] = Float32(nf)
    dst[unsafe_offset=full + FI_NIT] = Float32(it)


@always_inline
def _evaluate[ASKS: Bool](o: _Sqp, t: Int, a: PF, q: PI, ws: PF, best: Int, lo: PF, hi: PF, values: PF, scr: PF,
                          asks: AskedPrograms, words: PF) -> Float32:
    """The functions at the best point + the step, inside the bounds, into `values` (the objective's first); the point
    itself at ws[o.other ..]."""
    var z = ws.unsafe_offset(o.other)
    for i in range(o.n):  # small-loop(over the variables)
        z[unsafe_offset=i] = _nd_add(_nd_add(ws[unsafe_offset=o.base + i], ws[unsafe_offset=o.xpt + best * o.n + i]), ws[unsafe_offset=o.step + i])
        z[unsafe_offset=i] = opt_clamp(z[unsafe_offset=i], lo[unsafe_offset=i], hi[unsafe_offset=i])
    values[unsafe_offset=0] = free_moderate(free_eval_of[ASKS](t, z, a, q, values.unsafe_offset(1), scr, asks, words), _BARRIER)
    for m in range(1, o.nq):  # small-loop(over the programs' values)
        values[unsafe_offset=m] = free_moderate(values[unsafe_offset=m], _BARRIER)
    return values[unsafe_offset=0]
