# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""COBYLA (lane w787): Powell's constrained optimization by linear approximation (1994), in the form of Zhang's PRIMA,
which scipy.optimize.minimize(method='COBYLA') runs (scipy/_external/pyprima/cobyla/*.py), in float32.

THE METHOD. The objective and the constraints c_i(z) <= 0 are interpolated by linear functions on a simplex of n + 1
points, whose best vertex by the merit function f + mu max(c_i, 0) is the pole. A step d with |d| <= delta first makes
the largest linearized violation least, then the linearized objective, without a larger violation (`_trstlp`, an
active-set method on the Givens QR of the active gradients). The step's point replaces a vertex; where the step was
poor and an edge is longer than 2 delta, a point across from that vertex's opposite face replaces it instead; where the
step was poor and the simplex is good, the resolution rho falls, from rhobeg to rhoend, where the method ends. The
answer is chosen among the points kept as not dominated in value and violation (`_better`, `_choose`).

WHERE IT DIFFERS FROM PRIMA, each for float32 or for the device: the n + 1 first points all stand around x0 (one launch
evaluates them side by side: optimize/free_body.mojo), where PRIMA moves the later ones to the best so far; the
objective's gradient is scaled to about 1 before the step's second stage, which it does not change; a search direction
is too short under EPS^2 of the radius, not EPS (float32's EPS would drop gradients above 3000); the points kept are at
most 200.

A start is one unit (optimize/search_cells.mojo) on one thread or host task: every point after the first ones depends on
the one before. The simplex, the matrices and the filter are the unit's scratch. No allocation, no module state."""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf
from cholesky.trsm_cell import trsm_pivot, trsm_term
from optimize.free_body import (
    FI_FUN, FI_MAXCV, FI_NFEV, FI_NIT, FI_STATUS, FQ_EQ_COUNT, FQ_FREE, FQ_HELD, FQ_IQ_COUNT, FQ_KEEP, FQ_LEN,
    FQ_MAXFEV, FQ_N, FQ_ROWS, FQ_UNDER, FQ_VALUES, FQ_X0, FS_CTOL, FS_RHOBEG, FS_RHOEND, FS_TARGET, free_eval,
    free_moderate, free_row,
)
from optimize.linalg_body import PF, PI, opt_abs, opt_dot, opt_max, opt_min, opt_sqrt, opt_sum_sq
from optimize.min_methods_body import _power_of_two
from optimize.roots_body import _factor, _givens, _turn

comptime _EPS = Float32(1.1920928955078125e-07)
comptime _EPS2 = _EPS * _EPS
comptime _MOST = Float32(1e30)     # PRIMA's FUNCMAX and CONSTRMAX
comptime _WEIGHT = Float32(1e8)    # its cweight: the violation's weight where a point must be given up
comptime _HUGE = Float32(3.4e38)
comptime _LARGE = Float32(1e12)    # a constraint's gradient over this is scaled for the step

# ---- its status words, which are PRIMA's and scipy's (pyprima/common/infos.py)
comptime CB_SMALL_RADIUS = 0
comptime CB_TARGET = 1
comptime CB_MAXFEV = 3
comptime CB_ROUNDING = 7
comptime CB_MAXTR = 20
comptime CB_NAN_X = -1


@always_inline
def cobyla_constraints(under: Int, iq: Int, eq: Int) -> Int:
    """The inequalities c <= 0: the linear rows, the first program's values, the second's twice."""
    return under + iq + 2 * eq


@always_inline
def cobyla_scratch(n: Int, m: Int, keep: Int, point: Int) -> Int:
    """The simplex and what is known on it, the gradients, the step's matrices and vectors, the inverse's, the points
    kept, and one evaluation's (`point`) with its values."""
    return ((n + 1) * (n + m + 2) + n * n + (n + 1) * (m + 1) + n * n + 5 * (m + 1) + 9 * n + 1
            + 3 * n * n + n + keep * (n + 2) + m + point)


@always_inline
def _minor(x: Float32, ref_: Float32) -> Bool:
    """Whether x is lost in the rounding of ref_ (Powell's test)."""
    var r = opt_abs(ref_)
    var u = opt_abs(x)
    var first = _nd_add(r, _nd_mul(Float32(0.1), u))
    return r >= first or first >= _nd_add(r, _nd_mul(Float32(0.2), u))


@always_inline
def _dot_abs(x: PF, y: PF, n: Int) -> Float32:
    var acc = Float32(0)
    for i in range(n):  # small-loop(over the variables)
        acc = _nd_add(acc, opt_abs(_nd_mul(x[i], y[i])))
    return acc


# ---------------------------------------------------------------- the step


struct _Step(Movable):
    """Where one trust-region subproblem's words stand in the scratch."""

    var n: Int
    var grad: Int   # the constraints' gradients, a column each (n words), then the objective's
    var b: Int      # their right-hand sides, then 0
    var d: Int
    var z: Int      # the orthogonal matrix, a column each
    var rd: Int     # the diagonal of the active gradients' R
    var saved: Int
    var vc: Int     # the multipliers, then the residuals
    var vd: Int
    var act: Int    # the active set, then the others (whole numbers)
    var scale: Int  # what each gradient was divided by; 0: nothing
    var sdir: Int
    var dnew: Int
    var cq: Int

    @always_inline
    def __init__(out self, n: Int, m: Int, at: Int):
        self.n = n
        self.grad = at
        self.b = self.grad + n * (m + 1)
        self.vc = self.b + m + 1
        self.vd = self.vc + m + 1
        self.act = self.vd + m + 1
        self.scale = self.act + m + 1
        self.d = self.scale + m + 1
        self.rd = self.d + n
        self.saved = self.rd + n
        self.sdir = self.saved + n
        self.dnew = self.sdir + n
        self.cq = self.dnew + n
        self.z = self.cq + n

    @always_inline
    def words(self) -> Int:
        return self.z + self.n * self.n - self.grad

    @always_inline
    def column(self, ws: PF, k: Int) -> PF:
        """The gradient of constraint k of the active order."""
        return ws + (self.grad + Int(ws[self.act + k]) * self.n)

    @always_inline
    def basis(self, ws: PF, k: Int) -> PF:
        return ws + (self.z + k * self.n)


@always_inline
def _swap(p: PF, i: Int, k: Int):
    var held = p[i]
    p[i] = p[k]
    p[k] = held


def _take_in(o: _Step, ws: PF, c: PF, active: Int) -> Int:
    """The gradient c as the last column of the active QR; the new count, or the same one when c is in the span of the
    active ones (R's last diagonal word is then c's)."""
    var n = o.n
    var cq = ws + o.cq
    var size = Float32(0)
    for j in range(n):  # small-loop(over the basis)
        var v = opt_dot(c, o.basis(ws, j), n)
        var most = _dot_abs(c, o.basis(ws, j), n)
        cq[j] = Float32(0) if _minor(v, most) else v
        if j == active:
            size = most
    var co = Float32(0)
    var si = Float32(0)
    for k in range(n - 2, active - 1, -1):  # small-loop(over the free basis vectors, last first)
        if cq[k + 1] != Float32(0):
            cq[k] = _givens(cq[k], cq[k + 1], co, si)
            for i in range(n):  # small-loop(over the variables)
                _turn(ws, o.z + k * n + i, o.z + (k + 1) * n + i, co, si)
    var count = active
    if count < n and opt_abs(cq[count]) > _EPS2 and not _minor(cq[count], size):
        count += 1
    if count > 0:
        ws[o.rd + count - 1] = cq[count - 1]
    return count


def _to_last(o: _Step, ws: PF, active: Int, first: Int):
    """The QR of the active gradients with column `first` moved behind the others."""
    var n = o.n
    var co = Float32(0)
    var si = Float32(0)
    for k in range(first, active - 1):  # small-loop(over the active gradients)
        _ = _givens(ws[o.rd + k + 1], opt_dot(o.basis(ws, k), o.column(ws, k + 1), n), co, si)
        for i in range(n):  # small-loop(over the variables)
            _swap(ws, o.z + k * n + i, o.z + (k + 1) * n + i)
            _turn(ws, o.z + k * n + i, o.z + (k + 1) * n + i, co, si)
    for k in range(first, active - 1):  # small-loop(over the active gradients)
        ws[o.rd + k] = opt_dot(o.basis(ws, k), o.column(ws, k + 1), n)
    ws[o.rd + active - 1] = opt_dot(o.basis(ws, active - 1), o.column(ws, first), n)


def _multipliers(o: _Step, ws: PF, active: Int, rhs: PF, rd: Int, negated: Bool):
    """The least-squares solution of (active gradients) v = rhs into the first words of vd; `rhs` is used up."""
    var n = o.n
    for i in range(active - 1, -1, -1):  # small-loop(over the active gradients, last first)
        var v = opt_dot(rhs, o.basis(ws, i), n)
        if _minor(v, _dot_abs(rhs, o.basis(ws, i), n)):
            v = Float32(0)
        else:
            v = _nd_div(v, ws[rd + i])
            var col = o.column(ws, i)
            for j in range(n):  # small-loop(over the variables)
                rhs[j] = _nd_sub(rhs[j], _nd_mul(v, col[j]))
        ws[o.vd + i] = -v if negated else v


@always_inline
def _violation(o: _Step, ws: PF, d: PF, count: Int) -> Float32:
    """The largest A_k . d - b_k over the first `count` constraints of the active order, at least 0."""
    var most = Float32(0)
    for k in range(count):  # small-loop(over the constraints)
        most = opt_max(most, _nd_sub(opt_dot(d, o.column(ws, k), o.n), ws[o.b + Int(ws[o.act + k])]))
    return most


@always_inline
def _vanished(v: Float32) -> Bool:
    return not (opt_abs(v) > _EPS2)


def _stage(o: _Step, ws: PF, first: Bool, m: Int, delta: Float32, active_in: Int) -> Int:
    """PRIMA's `trstlp_sub`: stage one (`first`) makes the largest violation of the m constraints least, stage two the
    objective, constraint m of the arrays, without a larger one. The number of active constraints at the end."""
    var n = o.n
    var count = m if first else m + 1
    var d = ws + o.d
    var sdir = ws + o.sdir
    var dnew = ws + o.dnew
    var active = active_in
    var worst = Float32(0)
    var pick = 0
    if first:
        active = 0
        for k in range(m):  # small-loop(over the constraints)
            ws[o.act + k] = Float32(k)
            if -ws[o.b + k] > worst:
                worst = -ws[o.b + k]
                pick = k
        for k in range(m):  # small-loop(over the constraints)
            ws[o.vc + k] = _nd_add(worst, ws[o.b + k])
        for i in range(n):  # small-loop(over the variables)
            d[i] = Float32(0)
            sdir[i] = Float32(0)
            for j in range(n):  # small-loop(over the variables)
                ws[o.z + j * n + i] = Float32(1) if i == j else Float32(0)
        if m == 0 or worst <= Float32(0):
            return 0
    else:
        if opt_sum_sq(d, n) >= _nd_mul(delta, delta):
            return active
        ws[o.act + m] = Float32(m)
        ws[o.vc + m] = Float32(0)
        pick = m
        worst = _violation(o, ws, d, m)
    for k in range(active):  # small-loop(over the active constraints)
        ws[o.rd + k] = opt_dot(o.basis(ws, k), o.column(ws, k), n)
    var best = _HUGE
    var best_active = active
    var fails = 0
    for _ in range(min(10000, 100 * max(m, n))):  # small-loop(a cap: the loop ends when nothing improves)
        var now = worst if first else opt_dot(d, ws + (o.grad + m * n), n)
        if now < best or active > best_active:
            best_active = active
            fails = 0
        else:
            fails += 1
        best = opt_min(best, now)
        if fails == 3:
            break
        if pick >= active:  # the constraint joins the active ones
            for k in range(active):  # small-loop(over the active constraints)
                ws[o.saved + k] = ws[o.rd + k]
            var joined = o.column(ws, pick)
            var before = active
            active = _take_in(o, ws, joined, active)
            if active == before + 1:
                var left = ws[o.vc + active - 1]
                ws[o.vc + pick] = left
                ws[o.vc + active - 1] = Float32(0)
                _swap(ws, o.act + pick, o.act + active - 1)
            else:  # it takes the place of one of them
                for i in range(n):  # small-loop(over the variables)
                    dnew[i] = joined[i]
                _multipliers(o, ws, active, dnew, o.saved, False)
                var share = _HUGE
                for k in range(active):  # small-loop(over the active constraints)
                    if ws[o.vd + k] > Float32(0) and Int(ws[o.act + k]) < m:
                        share = opt_min(share, _nd_div(ws[o.vc + k], ws[o.vd + k]))
                if share == _HUGE:
                    break
                for k in range(active):  # small-loop(over the active constraints)
                    ws[o.vc + k] = opt_max(Float32(0), _nd_sub(ws[o.vc + k], _nd_mul(share, ws[o.vd + k])))
                if _vanished(ws[o.rd + active - 1]):
                    break
                ws[o.vc + pick] = Float32(0)
                ws[o.vc + active - 1] = share
                _swap(ws, o.act + pick, o.act + active - 1)
            if not first and Int(ws[o.act + active - 1]) != m:  # the objective stays the last active one
                if active <= 1:
                    break
                _to_last(o, ws, active, active - 2)
                _swap(ws, o.act + active - 2, o.act + active - 1)
                _swap(ws, o.vc + active - 2, o.vc + active - 1)
            var last = ws[o.rd + active - 1]
            if _vanished(last):
                break
            var q = o.basis(ws, active - 1)
            var c = _nd_div(Float32(-1), last)
            if first:
                c = _nd_div(-_nd_add(opt_dot(sdir, o.column(ws, active - 1), n), Float32(1)), last)
            for i in range(n):  # small-loop(over the variables)
                sdir[i] = _nd_add(sdir[i] if first else Float32(0), _nd_mul(c, q[i]))
        else:  # the active constraint leaves
            _to_last(o, ws, active, pick)
            for k in range(pick, active - 1):  # small-loop(over the active constraints behind it)
                _swap(ws, o.act + k, o.act + k + 1)
                _swap(ws, o.vc + k, o.vc + k + 1)
            active -= 1
            if active == 0 and not first:
                break
            if active > 0 and _vanished(ws[o.rd + active - 1]):
                break
            var q = o.basis(ws, active if first else active - 1)
            var c = -opt_dot(sdir, q, n) if first else _nd_div(Float32(-1), ws[o.rd + active - 1])
            for i in range(n):  # small-loop(over the variables)
                sdir[i] = _nd_add(sdir[i] if first else Float32(0), _nd_mul(c, q[i]))
        # the step to the region's border, or to no violation
        var room = _nd_sub(_nd_mul(delta, delta), opt_sum_sq(d, n))
        var ss = opt_sum_sq(sdir, n)
        var sd = opt_dot(sdir, d, n)
        if not (room > Float32(0)) or not (ss > _nd_mul(_EPS2, _nd_mul(delta, delta))) or sd != sd:
            break
        var root = opt_sqrt(_nd_mul(ss, room))
        root = opt_max(opt_max(opt_sqrt(_nd_add(_nd_mul(ss, room), _nd_mul(sd, sd))), opt_abs(sd)), root)
        var step = _nd_div(room, _nd_add(root, sd)) if sd > Float32(0) else _nd_div(_nd_sub(root, sd), ss)
        if not (step > Float32(0)) or not (step < _HUGE):
            break
        if first:
            if _minor(worst, step):
                break
            step = opt_min(step, worst)
        for i in range(n):  # small-loop(over the variables)
            dnew[i] = _nd_add(d[i], _nd_mul(step, sdir[i]))
        if first:
            worst = _violation(o, ws, dnew, active)
        # the multipliers and the residuals there
        for i in range(n):  # small-loop(over the variables)
            ws[o.cq + i] = dnew[i]
        _multipliers(o, ws, active, ws + o.cq, o.rd, True)
        if not first:
            ws[o.vd + active - 1] = opt_max(Float32(0), ws[o.vd + active - 1])
        for k in range(active, count):  # small-loop(over the other constraints)
            var col = o.column(ws, k)
            var b = ws[o.b + Int(ws[o.act + k])]
            var gap = _nd_sub(worst, _nd_sub(opt_dot(dnew, col, n), b))
            var sizes = _nd_add(_nd_add(_dot_abs(dnew, col, n), opt_abs(b)), worst)
            ws[o.vd + k] = Float32(0) if _minor(gap, sizes) else gap
        # the part of the step that keeps all of them nonnegative
        var part = Float32(1)
        pick = -1
        for k in range(count):  # small-loop(over the constraints)
            if ws[o.vd + k] < Float32(0):
                var reach = _nd_div(ws[o.vc + k], _nd_sub(ws[o.vc + k], ws[o.vd + k]))
                if reach < part:
                    part = reach
                    pick = k
        var rest = _nd_sub(Float32(1), part)
        var sizes = Float32(0)
        for i in range(n):  # small-loop(over the variables)
            dnew[i] = _nd_add(_nd_mul(rest, d[i]), _nd_mul(part, dnew[i]))
            sizes = _nd_add(sizes, opt_abs(dnew[i]))
        for k in range(count):  # small-loop(over the constraints)
            ws[o.vc + k] = opt_max(Float32(0), _nd_add(_nd_mul(rest, ws[o.vc + k]), _nd_mul(part, ws[o.vd + k])))
            sizes = _nd_add(sizes, ws[o.vc + k])
        if not (sizes < _HUGE):
            break
        for i in range(n):  # small-loop(over the variables)
            d[i] = dnew[i]
        if first:
            worst = _violation(o, ws, d, m)
        if pick < 0:
            break
    return active


def _trstlp(o: _Step, ws: PF, m: Int, delta: Float32):
    """The trust-region step at ws[o.d ..]. The objective's gradient is taken over its size, and so is a constraint
    with its b where the gradient passes 1e12 (PRIMA's own scaling, which keeps the products finite); each size is a
    power of two, divided out and put back exactly."""
    var n = o.n
    for k in range(m + 1):  # small-loop(over the constraints, then the objective)
        var g = ws + (o.grad + k * n)
        var most = Float32(0)
        for i in range(n):  # small-loop(over the variables)
            most = opt_max(most, opt_abs(g[i]))
        var size = Float32(0)  # 0: as it is
        if most < _HUGE and (most > _LARGE or (k == m and most > Float32(0))):
            size = _power_of_two(most)
        ws[o.scale + k] = size
        if size > Float32(0):
            for i in range(n):  # small-loop(over the variables)
                g[i] = _nd_div(g[i], size)
            ws[o.b + k] = _nd_div(ws[o.b + k], size)
    var active = _stage(o, ws, True, m, delta, 0)
    _ = _stage(o, ws, False, m, delta, active)
    for k in range(m + 1):  # small-loop(over the constraints, then the objective)
        var size = ws[o.scale + k]
        if size > Float32(0):
            for i in range(n):  # small-loop(over the variables)
                ws[o.grad + k * n + i] = _nd_mul(ws[o.grad + k * n + i], size)


# ---------------------------------------------------------------- the simplex


struct _Simplex(Movable):
    """Where the simplex's words stand in the scratch."""

    var n: Int
    var m: Int
    var sim: Int    # vertex j less the pole, a column each (n words); the pole itself last
    var simi: Int   # the inverse of the first n columns, a row each
    var f: Int      # on each vertex: the objective, the largest violation, the constraints (m words)
    var c: Int
    var con: Int
    var alt: Int    # the inverse's workspace: an inverse, R, Q^T and a vector
    var r: Int
    var qt: Int
    var v: Int

    @always_inline
    def __init__(out self, n: Int, m: Int, at: Int):
        self.n = n
        self.m = m
        self.sim = at
        self.simi = self.sim + n * (n + 1)
        self.f = self.simi + n * n
        self.c = self.f + n + 1
        self.con = self.c + n + 1
        self.alt = self.con + m * (n + 1)
        self.r = self.alt + n * n
        self.qt = self.r + n * n
        self.v = self.qt + n * n

    @always_inline
    def words(self) -> Int:
        return self.v + self.n - self.sim

    @always_inline
    def edge(self, ws: PF, j: Int) -> PF:
        return ws + (self.sim + j * self.n)

    @always_inline
    def face(self, ws: PF, j: Int) -> PF:
        """Row j of the inverse: the normal of the face across from vertex j."""
        return ws + (self.simi + j * self.n)


def _inverse_error(x: _Simplex, ws: PF, inverse: Int) -> Float32:
    """The largest element of (the inverse at `inverse`) times the edges, less I; a NaN counts as the largest number."""
    var n = x.n
    var most = Float32(0)
    for i in range(n):  # small-loop(over the rows)
        for j in range(n):  # small-loop(over the vertices)
            var e = opt_dot(ws + (inverse + i * n), x.edge(ws, j), n)
            e = opt_abs(_nd_sub(e, Float32(1.0) if i == j else Float32(0.0)))
            if not (e <= most):
                most = e if e == e else _HUGE
    return most


def _inverse_holds(x: _Simplex, ws: PF) -> Bool:
    """Whether the inverse is one, made anew from the edges where its rounding has passed 0.1."""
    var n = x.n
    var error = _inverse_error(x, ws, x.simi)
    if error > Float32(0.1):
        for i in range(n):  # small-loop(over the variables)
            for j in range(n):  # small-loop(over the vertices)
                ws[x.r + i * n + j] = ws[x.sim + j * n + i]
            ws[x.v + i] = Float32(0)
        _factor(ws + x.r, ws + x.qt, ws + x.v, n)
        for c in range(n):  # small-loop(over the inverse's columns)
            for i in range(n - 1, -1, -1):  # small-loop(over the rows, last first)
                var acc = ws[x.qt + i * n + c]
                for k in range(i + 1, n):  # small-loop(over the solved rows)
                    acc = trsm_term(ws[x.r + i * n + k], ws[x.alt + k * n + c], acc)
                ws[x.alt + i * n + c] = trsm_pivot(acc, ws[x.r + i * n + i])
        var again = _inverse_error(x, ws, x.alt)
        if again < error:
            error = again
            for i in range(n * n):  # small-loop(over the inverse)
                ws[x.simi + i] = ws[x.alt + i]
    return error <= Float32(1)


def _best_vertex(x: _Simplex, ws: PF, mu: Float32) -> Int:
    """The vertex of the least merit f + mu c; the pole unless another is strictly better, or as good with less
    violation. Among equals the one of the least violation."""
    var n = x.n
    var pole = _nd_add(ws[x.f + n], _nd_mul(mu, ws[x.c + n]))
    var least = pole
    var other = False
    for j in range(n):  # small-loop(over the vertices)
        var phi = _nd_add(ws[x.f + j], _nd_mul(mu, ws[x.c + j]))
        least = opt_min(least, phi)
        other = other or (ws[x.c + j] < ws[x.c + n] and phi <= pole)
    if not (least < pole) and not other:
        return n
    var best = n
    var least_c = _HUGE
    for j in range(n + 1):  # small-loop(over the vertices)
        if _nd_add(ws[x.f + j], _nd_mul(mu, ws[x.c + j])) <= least and ws[x.c + j] < least_c:
            least_c = ws[x.c + j]
            best = j
    return best


def _to_pole(x: _Simplex, ws: PF, mu: Float32) -> Bool:
    """The best vertex becomes the pole; False when the simplex is flat to rounding."""
    var n = x.n
    var j = _best_vertex(x, ws, mu)
    if j < n:
        var e = x.edge(ws, j)
        var pole = x.edge(ws, n)
        for i in range(n):  # small-loop(over the variables)
            var v = e[i]
            pole[i] = _nd_add(pole[i], v)
            e[i] = Float32(0)
            for k in range(n):  # small-loop(over the vertices)
                ws[x.sim + k * n + i] = _nd_sub(ws[x.sim + k * n + i], v)
            var acc = Float32(0)
            for k in range(n):  # small-loop(over the faces)
                acc = _nd_add(acc, ws[x.simi + k * n + i])
            ws[x.simi + j * n + i] = -acc
    if not _inverse_holds(x, ws):
        return False
    if j < n:
        _swap(ws, x.f + j, x.f + n)
        _swap(ws, x.c + j, x.c + n)
        for i in range(x.m):  # small-loop(over the constraints)
            _swap(ws, x.con + j * x.m + i, x.con + n * x.m + i)
    return True


def _replace(x: _Simplex, ws: PF, j: Int, d: PF, f: Float32, c: Float32, con: PF, mu: Float32) -> Bool:
    """Vertex j gives way to the pole + d, where the objective is f and the constraints con; then `_to_pole`."""
    var n = x.n
    if j < n:
        var face = x.face(ws, j)
        var e = x.edge(ws, j)
        var along = opt_dot(face, d, n)
        for i in range(n):  # small-loop(over the variables)
            face[i] = _nd_div(face[i], along)
            e[i] = d[i]
        for k in range(n):  # small-loop(over the other faces)
            if k == j:
                continue
            var row = x.face(ws, k)
            var w = opt_dot(row, d, n)
            for i in range(n):  # small-loop(over the variables)
                row[i] = _nd_sub(row[i], _nd_mul(w, face[i]))
    else:
        var total = Float32(0)
        for k in range(n):  # small-loop(over the faces)
            ws[x.v + k] = opt_dot(x.face(ws, k), d, n)
            total = _nd_add(total, ws[x.v + k])
        var rest = _nd_sub(Float32(1), total)
        var pole = x.edge(ws, n)
        for i in range(n):  # small-loop(over the variables)
            pole[i] = _nd_add(pole[i], d[i])
            var acc = Float32(0)
            for k in range(n):  # small-loop(over the vertices)
                ws[x.sim + k * n + i] = _nd_sub(ws[x.sim + k * n + i], d[i])
                acc = _nd_add(acc, ws[x.simi + k * n + i])
            acc = _nd_div(acc, rest)
            for k in range(n):  # small-loop(over the faces)
                ws[x.simi + k * n + i] = _nd_add(ws[x.simi + k * n + i], _nd_mul(ws[x.v + k], acc))
    if not _inverse_holds(x, ws):
        return False
    ws[x.f + j] = f
    ws[x.c + j] = c
    for i in range(x.m):  # small-loop(over the constraints)
        ws[x.con + j * x.m + i] = con[i]
    return _to_pole(x, ws, mu)


def _models(x: _Simplex, o: _Step, ws: PF, rows: PF, linear: Int):
    """The gradients of the linear interpolants (the linear rows' are their own) and the subproblem's b."""
    var n = x.n
    var m = x.m
    for k in range(m + 1):  # small-loop(over the constraints, then the objective)
        var g = ws + (o.grad + k * n)
        if k < linear:
            for i in range(n):  # small-loop(over the variables)
                g[i] = rows[k * (n + 1) + i]
            continue
        for i in range(n):  # small-loop(over the variables)
            var acc = Float32(0)
            for j in range(n):  # small-loop(over the vertices)
                var rise = _nd_sub(ws[x.con + j * m + k], ws[x.con + n * m + k]) if k < m else _nd_sub(
                    ws[x.f + j], ws[x.f + n])
                acc = _nd_add(acc, _nd_mul(rise, ws[x.simi + j * n + i]))
            g[i] = acc
    for k in range(m):  # small-loop(over the constraints)
        ws[o.b + k] = -ws[x.con + n * m + k]
    ws[o.b + m] = Float32(0)


def _predicted(x: _Simplex, o: _Step, ws: PF, d: PF, sign: Float32) -> Float32:
    """The largest violation the linear models give at the pole + sign d."""
    var most = Float32(0)
    for k in range(x.m):  # small-loop(over the constraints)
        var rise = _nd_mul(sign, opt_dot(d, ws + (o.grad + k * x.n), x.n))
        most = opt_max(most, _nd_add(ws[x.con + x.n * x.m + k], rise))
    return most


def _spread(x: _Simplex, ws: PF) -> Float32:
    """The ratio of what the objective changes by over the simplex to what a constraint does (the paper's (12))."""
    var n = x.n
    var low = ws[x.f]
    var high = ws[x.f]
    for j in range(1, n + 1):  # small-loop(over the vertices)
        low = opt_min(low, ws[x.f + j])
        high = opt_max(high, ws[x.f + j])
    var least = _HUGE
    for k in range(x.m):  # small-loop(over the constraints)
        var lo = -ws[x.con + k]
        var hi = lo
        for j in range(1, n + 1):  # small-loop(over the vertices)
            lo = opt_min(lo, -ws[x.con + j * x.m + k])
            hi = opt_max(hi, -ws[x.con + j * x.m + k])
        if lo < _nd_mul(Float32(0.5), hi):
            least = opt_min(least, _nd_sub(opt_max(hi, Float32(0)), lo))
    if least == _HUGE or not (low < high):
        return Float32(0)
    return _nd_div(_nd_sub(high, low), least)


# ---------------------------------------------------------------- the points kept


@always_inline
def _better(f1: Float32, c1: Float32, f2: Float32, c2: Float32, ctol: Float32) -> Bool:
    """Whether (f1, c1) is strictly better than (f2, c2)."""
    if (f1 < f2 and c1 <= c2) or (f1 <= f2 and c1 < c2):
        return True
    return c1 <= ctol and c2 > opt_max(ctol, _nd_mul(Float32(10), opt_max(_EPS, ctol)))


def _keep(ws: PF, at: Int, n: Int, most: Int, held: Int, z: PF, f: Float32, c: Float32, ctol: Float32) -> Int:
    """The point z joins the ones kept unless one of them is as good; those it betters leave, or the worst by
    f + 1e8 c where none does and there is no room. How many are kept. A point: f, c, z."""
    var row = n + 2
    for k in range(held):  # small-loop(over the points kept)
        var fk = ws[at + k * row]
        var ck = ws[at + k * row + 1]
        if (fk <= f and ck <= c) or _better(fk, ck, f, c, ctol):
            return held
    var count = 0
    var worst = -1
    var worst_phi = Float32(0)
    for k in range(held):  # small-loop(over the points kept)
        var fk = ws[at + k * row]
        var ck = ws[at + k * row + 1]
        if _better(f, c, fk, ck, ctol):
            continue
        var phi = _nd_add(fk, _nd_mul(_WEIGHT, opt_max(_nd_sub(ck, ctol), Float32(0))))
        if worst < 0 or phi > worst_phi:
            worst = count
            worst_phi = phi
        if count != k:
            for i in range(row):  # small-loop(over a point's words)
                ws[at + count * row + i] = ws[at + k * row + i]
        count += 1
    if count == most:
        for k in range(worst, count - 1):  # small-loop(over the points behind the worst)
            for i in range(row):  # small-loop(over a point's words)
                ws[at + k * row + i] = ws[at + (k + 1) * row + i]
        count -= 1
    ws[at + count * row] = f
    ws[at + count * row + 1] = c
    for i in range(n):  # small-loop(over the variables)
        ws[at + count * row + 2 + i] = z[i]
    return count + 1


def _choose(ws: PF, at: Int, n: Int, held: Int, weight: Float32, ctol: Float32) -> Int:
    """PRIMA's `selectx`: among the points of at most twice the least violation over ctol, the one of the least
    f + weight times it."""
    var row = n + 2
    var least = _HUGE
    for k in range(held):  # small-loop(over the points kept)
        least = opt_min(least, opt_max(_nd_sub(ws[at + k * row + 1], ctol), Float32(0)))
    var allowed = opt_max(_EPS, _nd_mul(Float32(2), least))
    var best = held - 1
    var best_phi = _HUGE
    var best_c = _HUGE
    for k in range(held):  # small-loop(over the points kept)
        var over = opt_max(_nd_sub(ws[at + k * row + 1], ctol), Float32(0))
        if over > allowed:
            continue
        var phi = _nd_add(ws[at + k * row], _nd_mul(weight, over))
        if phi < best_phi or (phi == best_phi and ws[at + k * row + 1] < best_c):
            best = k
            best_phi = phi
            best_c = ws[at + k * row + 1]
    return best


# ---------------------------------------------------------------- the solve


@always_inline
def _constraints(v: PF, z: PF, n: Int, rows: PF, linear: Int, iq: Int, eq: Int, con: PF) -> Float32:
    """The constraints c <= 0 at z from the programs' values v (`free_eval`'s order); their largest violation."""
    var most = Float32(0)
    for k in range(linear):  # small-loop(over the linear rows)
        con[k] = _nd_sub(opt_dot(rows + k * (n + 1), z, n), rows[k * (n + 1) + n])
    for k in range(iq):  # small-loop(over the first program's values)
        con[linear + k] = free_moderate(v[k], _MOST)
    for k in range(eq):  # small-loop(over the second's)
        con[linear + iq + 2 * k] = free_moderate(v[iq + k], _MOST)
        con[linear + iq + 2 * k + 1] = free_moderate(-v[iq + k], _MOST)
    for k in range(linear + iq + 2 * eq):  # small-loop(over the constraints)
        most = opt_max(most, con[k])
    return most


@always_inline
def _next_rho(rho: Float32, end: Float32) -> Float32:
    var ratio = _nd_div(rho, end)
    if ratio > Float32(250):
        return _nd_mul(Float32(0.1), rho)
    if ratio <= Float32(16):
        return end
    return _nd_mul(opt_sqrt(ratio), end)


@always_inline
def cobyla_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Start t by COBYLA from the values of its first points (`free_point_unit`)."""
    var n = Int(q[FQ_FREE])
    var row = 1 + Int(q[FQ_IQ_COUNT]) + Int(q[FQ_EQ_COUNT])
    cobyla_solve(t, a + (Int(q[FQ_X0]) + t * n), s + (Int(q[FQ_VALUES]) + t * (n + 1) * row), a, q,
                 s + t * free_row(Int(q[FQ_N])), ws)


@always_inline
def cobyla_solve(t: Int, x0: PF, first: PF, a: PF, q: PI, dst: PF, ws: PF):
    """Problem t from x0, whose first points' values are at `first`, 1 + iq + eq words each; the answer into dst (x and
    the FI_* words)."""
    var full = Int(q[FQ_N])
    var n = Int(q[FQ_FREE])
    var linear = Int(q[FQ_UNDER])
    var iq = Int(q[FQ_IQ_COUNT])
    var eq = Int(q[FQ_EQ_COUNT])
    var m = cobyla_constraints(linear, iq, eq)
    var maxfev = Int(q[FQ_MAXFEV])
    var rows = a + Int(q[FQ_ROWS])
    var ctol = a[FS_CTOL]
    var target = a[FS_TARGET]
    var rho = a[FS_RHOBEG]
    var end = a[FS_RHOEND]
    var x = _Simplex(n, m, 0)
    var o = _Step(n, m, x.words())
    var trial = ws + (x.words() + o.words())  # the point tried and its constraints
    var con = trial + n
    var kept = x.words() + o.words() + n + m
    var most_kept = Int(q[FQ_KEEP])
    var values = ws + (kept + most_kept * (n + 2))
    var scr = values + iq + eq
    # the first simplex: the start is the pole, vertex j a step rho along variable j
    for i in range(n):  # small-loop(over the variables)
        for j in range(n):  # small-loop(over the vertices)
            ws[x.sim + j * n + i] = rho if i == j else Float32(0)
            ws[x.simi + j * n + i] = _nd_div(Float32(1), rho) if i == j else Float32(0)
        ws[x.sim + n * n + i] = x0[i]
    var held = 0
    var nf = n + 1
    var status = CB_MAXTR
    var over = False
    for k in range(n + 1):  # small-loop(over the first points)
        var src = first + k * (1 + iq + eq)
        for i in range(n):  # small-loop(over the variables)
            trial[i] = _nd_add(x0[i], rho) if k == i + 1 else x0[i]
        var c = _constraints(src + 1, trial, n, rows, linear, iq, eq, con)
        var f = free_moderate(src[0], _MOST)
        var j = n if k == 0 else k - 1
        ws[x.f + j] = f
        ws[x.c + j] = c
        for i in range(m):  # small-loop(over the constraints)
            ws[x.con + j * m + i] = con[i]
        held = _keep(ws, kept, n, most_kept, held, trial, f, c, ctol)
        if c <= ctol and f <= target:
            status = CB_TARGET
            over = True
    if not over and nf >= maxfev:
        status = CB_MAXFEV
        over = True
    var delta = rho
    var mu = opt_max(_EPS, opt_min(Float32(1000), _spread(x, ws)))
    var d = ws + o.d
    var short = False
    var ratio = Float32(-1)
    var tr = 0
    while not over and tr < 10 * maxfev:  # small-loop(over the trust-region iterations: a setting)
        tr += 1
        # the weight mu large enough that the step lessens the merit; the pole and the step that go with it
        var fine = True
        var g = ws + (o.grad + m * n)
        var fall = Float32(0)     # what the models say the step takes off the objective and the violation
        var relief = Float32(0)
        for tries in range(n + 2):  # small-loop(over the vertices: a round moves the pole to one of less violation)
            fine = _to_pole(x, ws, mu)
            if not fine:
                break
            _models(x, o, ws, rows, linear)
            _trstlp(o, ws, m, delta)
            fall = -opt_dot(d, g, n)
            relief = _nd_sub(ws[x.c + n], _predicted(x, o, ws, d, Float32(1)))
            if tries == n + 1 or not (relief > Float32(0) and fall < Float32(0)):
                break  # (PRIMA's n + 1 rounds may raise mu; the last step is made with the mu they left)
            mu = opt_max(mu, opt_min(_nd_div(_nd_mul(Float32(-2), fall), relief), _MOST))
            if _best_vertex(x, ws, mu) == n:
                break
        if not fine:
            status = CB_ROUNDING
            break
        var longest = 0
        var edge = Float32(-1)
        for j in range(n):  # small-loop(over the vertices)
            var e = opt_sum_sq(x.edge(ws, j), n)
            if e > edge:
                edge = e
                longest = j
        var good = edge <= _nd_mul(Float32(4), _nd_mul(delta, delta))
        var size = opt_min(delta, opt_sqrt(opt_sum_sq(d, n)))
        short = size <= _nd_mul(Float32(0.1), rho)
        var foreseen = _nd_add(fall, _nd_mul(mu, relief))
        var failed = not (foreseen > _nd_mul(_nd_mul(Float32(1e-6), opt_min(mu, Float32(1))), rho))
        var dropped = True
        if short or failed:
            delta = _nd_mul(Float32(0.1), delta)
            if delta <= _nd_mul(Float32(1.5), rho):
                delta = rho
        else:
            var f = Float32(0)
            var c = Float32(0)
            var near = _nearest(x, ws, d, trial, end)
            if near >= 0:
                f = ws[x.f + near]
                c = ws[x.c + near]
                for i in range(m):  # small-loop(over the constraints)
                    con[i] = ws[x.con + near * m + i]
            else:
                f = free_moderate(free_eval(t, trial, a, q, values, scr), _MOST)
                c = _constraints(values, trial, n, rows, linear, iq, eq, con)
                nf += 1
                held = _keep(ws, kept, n, most_kept, held, trial, f, c, ctol)
            var gain = _nd_sub(_nd_add(ws[x.f + n], _nd_mul(mu, ws[x.c + n])), _nd_add(f, _nd_mul(mu, c)))
            ratio = _nd_div(gain, foreseen)
            if ratio != ratio:  # two infinite merits: no gain (PRIMA's redrat)
                ratio = Float32(-1)
            var half = _nd_mul(Float32(0.5), delta)
            if ratio <= Float32(0.1):
                delta = _nd_mul(Float32(0.5), size)
            elif ratio <= Float32(0.7):
                delta = opt_max(half, size)
            else:
                delta = opt_max(half, _nd_mul(Float32(2), size))
            if delta <= _nd_mul(Float32(1.5), rho):
                delta = rho
            var j = _vertex_to_drop(x, ws, d, gain > Float32(0), delta, rho)
            dropped = j >= 0
            if dropped and not _replace(x, ws, j, d, f, c, con, mu):
                status = CB_ROUNDING
                break
            if c <= ctol and f <= target:
                status = CB_TARGET
                break
            if nf >= maxfev:
                status = CB_MAXFEV
                break
        var poor = short or failed or ratio <= Float32(0) or not dropped
        if poor and not good:
            edge = Float32(-1)
            for j in range(n):  # small-loop(over the vertices)
                var e = opt_sum_sq(x.edge(ws, j), n)
                if e > edge:
                    edge = e
                    longest = j
            if edge > _nd_mul(Float32(4), _nd_mul(delta, delta)):
                # a point delta / 2 off the face across from the farthest vertex, on the side of the less merit
                var face = x.face(ws, longest)
                var length = _nd_div(_nd_mul(Float32(0.5), delta), opt_sqrt(opt_sum_sq(face, n)))
                _models(x, o, ws, rows, linear)
                for i in range(n):  # small-loop(over the variables)
                    d[i] = _nd_mul(length, face[i])
                var rise = opt_dot(d, g, n)
                if _nd_add(-rise, _nd_mul(mu, _predicted(x, o, ws, d, Float32(-1)))) < _nd_add(
                    rise, _nd_mul(mu, _predicted(x, o, ws, d, Float32(1)))):
                    for i in range(n):  # small-loop(over the variables)
                        d[i] = -d[i]
                var f = Float32(0)
                var c = Float32(0)
                var near = _nearest(x, ws, d, trial, end)
                if near >= 0:
                    f = ws[x.f + near]
                    c = ws[x.c + near]
                    for i in range(m):  # small-loop(over the constraints)
                        con[i] = ws[x.con + near * m + i]
                else:
                    f = free_moderate(free_eval(t, trial, a, q, values, scr), _MOST)
                    c = _constraints(values, trial, n, rows, linear, iq, eq, con)
                    nf += 1
                    held = _keep(ws, kept, n, most_kept, held, trial, f, c, ctol)
                short = False  # (d is no trust-region step any more: the end must not try it again)
                if not _replace(x, ws, longest, d, f, c, con, mu):
                    status = CB_ROUNDING
                    break
                if c <= ctol and f <= target:
                    status = CB_TARGET
                    break
                if nf >= maxfev:
                    status = CB_MAXFEV
                    break
        elif poor and opt_max(delta, size) <= rho:
            if rho <= end:
                status = CB_SMALL_RADIUS
                break
            var next_rho = _next_rho(rho, end)
            delta = opt_max(_nd_mul(Float32(0.5), rho), next_rho)
            rho = next_rho
            mu = opt_max(_EPS, opt_min(mu, _spread(x, ws)))
            if not _to_pole(x, ws, mu):
                status = CB_ROUNDING
                break
    if status == CB_SMALL_RADIUS and short and nf < maxfev and (
            opt_sqrt(opt_sum_sq(d, n)) > _nd_mul(Float32(1e-3), end)):  # the last step was too short to try before
        for i in range(n):  # small-loop(over the variables)
            trial[i] = _nd_add(ws[x.sim + n * n + i], d[i])
        var f = free_moderate(free_eval(t, trial, a, q, values, scr), _MOST)
        var c = _constraints(values, trial, n, rows, linear, iq, eq, con)
        nf += 1
        held = _keep(ws, kept, n, most_kept, held, trial, f, c, ctol)
    var best = ws + (kept + _choose(ws, kept, n, held, opt_max(mu, _WEIGHT), ctol) * (n + 2))
    for j in range(full):  # small-loop(over the variables)
        dst[j] = a[Int(q[FQ_HELD]) + j]
    for k in range(n):  # small-loop(over the free variables)
        dst[Int(q[FQ_LEN + k])] = best[2 + k]
    dst[full + FI_STATUS] = Float32(status)
    dst[full + FI_FUN] = best[0]
    dst[full + FI_MAXCV] = best[1]
    dst[full + FI_NFEV] = Float32(nf)
    dst[full + FI_NIT] = Float32(tr)


@always_inline
def _nearest(x: _Simplex, ws: PF, d: PF, trial: PF, end: Float32) -> Int:
    """trial = the pole + d; the vertex it lies on to 1e-4 of the last radius, whose values are then taken, or -1."""
    var n = x.n
    var pole = x.edge(ws, n)
    for i in range(n):  # small-loop(over the variables)
        trial[i] = _nd_add(pole[i], d[i])
    var least = Float32(0)
    for i in range(n):  # small-loop(over the variables)
        var e = _nd_sub(trial[i], pole[i])
        least = _nd_add(least, _nd_mul(e, e))
    var near = n
    for j in range(n):  # small-loop(over the vertices)
        var acc = Float32(0)
        for i in range(n):  # small-loop(over the variables)
            var e = _nd_sub(trial[i], _nd_add(pole[i], ws[x.sim + j * n + i]))
            acc = _nd_add(acc, _nd_mul(e, e))
        if acc < least or (acc == least and near == n):
            least = acc
            near = j
    var close = _nd_mul(Float32(1e-4), end)
    return near if least <= _nd_mul(close, close) else -1


def _vertex_to_drop(x: _Simplex, ws: PF, d: PF, improved: Bool, delta: Float32, rho: Float32) -> Int:
    """The vertex the step's point replaces: the largest |Lagrange function at d| weighted by the distance from the
    best point; -1 for none (never the pole unless d is better than it)."""
    var n = x.n
    var unit = opt_max(rho, _nd_mul(Float32(0.1), delta))
    unit = _nd_mul(unit, unit)
    var best = -1
    var score = Float32(0)
    var farthest = 0
    var far = Float32(-1)
    var total = Float32(0)
    for j in range(n + 1):  # small-loop(over the vertices)
        var away = Float32(0)
        for i in range(n):  # small-loop(over the variables)
            var e = ws[x.sim + j * n + i] if j < n else Float32(0)
            if improved:
                e = _nd_sub(e, d[i])
            away = _nd_add(away, _nd_mul(e, e))
        if away > far:
            far = away
            farthest = j
        var value = Float32(0)
        if j < n:
            value = opt_dot(x.face(ws, j), d, n)
            total = _nd_add(total, value)
        elif improved:
            value = _nd_sub(Float32(1), total)
        value = _nd_mul(opt_max(Float32(1), _nd_div(away, unit)), opt_abs(value))
        if value > score:
            score = value
            best = j
    return farthest if best < 0 and improved else best
