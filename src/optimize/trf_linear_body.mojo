# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""lsq_linear(method='trf') (lane w750a, 2026-12-23): scipy's `trf_linear` (scipy/optimize/_lsq/trf_linear.py), the
trust-region reflective method of Branch, Coleman and Li for min 1/2 |A x - b|^2 with lb <= x <= ub, one body on both
columns (optimize/search_cells.mojo), float32. The model of a linear problem is the problem, so there is no radius.

Each iteration's step is a regularized least-squares problem, [A d; diag(c^1/2)] p = -[r; 0], solved by the word given:
    lsq_solver='exact'   the least-squares family's QR (optimize/lsq_body.mojo `_free_newton`)
    lsq_solver='lsmr'    LSMR on the two products with A (spectral/krylov_unit.mojo `unit_lsmr`)
as is the free solution before the iterations.

THE PINNED DECISIONS:
  T1 every sum is an ascending fold.
  T2 a coordinate on a bound moves inside by one float32 (optimize/lsq_body.mojo `lsq_make_feasible`).
  T3 a step that the backtracking shortened is taken (scipy's `backtracking` returns the point it started from, so its
     iteration repeats: a slip of the reference).
  T4 a rank-deficient exact step takes `_free_newton`'s small ridge where scipy leaves the small pivots out.
  T5 a fall of the cost below one float32 rounding of its residuals ends the solve as scipy's `cost_change < tol * cost`
     does (status 2): beside a bound the two tests at float64's tol never held, and the solve ran to max_iter."""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf
from optimize.hops_body import _rest
from optimize.linalg_body import PF, PI, opt_abs, opt_dot, opt_max, opt_min, opt_norm_inf, opt_sqrt
from optimize.lsq_body import _free_newton, _least_on, _to_bound, lsq_make_feasible
from optimize.lsq_cells import LSQ_EPS  # lane w749b: its one definition moved beside the per-point cells
from spectral.krylov_unit import KrylovPair, unit_lsmr, unit_lsmr_scratch

# ---- the ints; `a`: tol, lsmr_tol, then A by columns (m words each), b (m), lb (n), ub (n)
comptime ZQ_M = 0
comptime ZQ_N = 1
comptime ZQ_MAXITER = 2
comptime ZQ_LSMR_MAXITER = 3
comptime ZQ_LSMR_AUTO = 4   # 1: lsmr_tol='auto'
comptime ZQ_LEN = 5
comptime ZF_TOL = 0
comptime ZF_LSMR_TOL = 1    # of the free solution, and of every step without 'auto'
comptime ZF_LEN = 2
# ---- `s`: x (n), the free solution (n), A x - b (m), scipy's active_mask (n), these words
comptime ZI_COST = 0
comptime ZI_OPTIMALITY = 1
comptime ZI_NIT = 2
comptime ZI_STATUS = 3
comptime ZI_SOLVER = 4      # the solver that ran: 0 exact, 1 lsmr
comptime ZI_LEN = 5

comptime _UPF = MutPointer[Float32, MutUntrackedOrigin]


@always_inline
def trf_linear_scratch(m: Int, n: Int, lsmr: Bool) -> Int:
    var rows = m + n
    var solve = unit_lsmr_scratch(rows, n) if lsmr else rows * n + (rows + n) * (n + 1) + 3 * n
    return 14 * n + 2 * m + rows + solve


@fieldwise_init
struct _Augmented(Copyable, KrylovPair, Movable):
    """[A diag(d); diag(c)] by its products. (A struct field cannot expose AnyOrigin: the unit's own words, held
    untracked for the inner solve.)"""

    var A: _UPF
    var d: _UPF
    var c: _UPF
    var m: Int
    var n: Int

    @always_inline
    def apply(self, v: PF, dst: PF):
        _image(self.A.unsafe_origin_cast[MutAnyOrigin](), self.d.unsafe_origin_cast[MutAnyOrigin](), v, self.m, self.n,
               dst)
        for k in range(self.n):  # small-loop(over the variables)
            dst[self.m + k] = _nd_mul(self.c[k], v[k])

    @always_inline
    def apply_t(self, u: PF, dst: PF):
        for k in range(self.n):  # small-loop(over the variables)
            var acc = Float32(0)
            for i in range(self.m):  # native data loop (over the rows, ascending)
                acc = _nd_add(acc, _nd_mul(self.A[k * self.m + i], u[i]))
            dst[k] = _nd_add(_nd_mul(self.d[k], acc), _nd_mul(self.c[k], u[self.m + k]))


@always_inline
def _image(A: PF, d: PF, s: PF, m: Int, n: Int, dst: PF):
    """dst = A (d s), each word's fold over the variables ascending, formed a column of A at a time."""
    for i in range(m):  # native data loop (over the rows)
        dst[i] = Float32(0)
    for k in range(n):  # small-loop(over the variables, ascending)
        var col = A + k * m
        var v = _nd_mul(d[k], s[k])
        for i in range(m):  # native data loop (over the rows)
            dst[i] = _nd_add(dst[i], _nd_mul(col[i], v))


@always_inline
def _weighted(u: PF, c: PF, v: PF, n: Int) -> Float32:
    """u^T diag(c) v."""
    var acc = Float32(0)
    for k in range(n):  # small-loop(over the variables, ascending)
        acc = _nd_add(acc, _nd_mul(c[k], _nd_mul(u[k], v[k])))
    return acc


@always_inline
def _model(As: PF, m: Int, g: PF, s: PF, n: Int) -> Float32:
    """1/2 |A s|^2 + g . s: the change of the cost."""
    return _nd_add(_nd_mul(Float32(0.5), opt_dot(As, As, m)), opt_dot(g, s, n))


@always_inline
def _side(x: Float32, lo: Float32, hi: Float32, rtol: Float32) -> Float32:
    """scipy's `find_active_constraints` of one coordinate: -1, 0 or 1."""
    var below = _nd_sub(x, lo)
    var above = _nd_sub(hi, x)
    var side = Float32(0)
    if opt_abs(lo) < _nd_inf() and below <= opt_min(above, _nd_mul(rtol, opt_max(Float32(1), opt_abs(lo)))):
        side = Float32(-1)
    if opt_abs(hi) < _nd_inf() and above <= opt_min(below, _nd_mul(rtol, opt_max(Float32(1), opt_abs(hi)))):
        side = Float32(1)
    return side


@always_inline
def _reflected(y: Float32, lo: Float32, hi: Float32) -> Float32:
    """scipy's `reflective_transformation` of one coordinate."""
    if y >= lo and y <= hi:
        return y
    var low = opt_abs(lo) < _nd_inf()
    var high = opt_abs(hi) < _nd_inf()
    if low and high:
        var turn = _nd_mul(Float32(2), _nd_sub(hi, lo))
        var t = _rest(_nd_sub(y, lo), turn)
        if t < Float32(0):
            t = _nd_add(t, turn)
        return _nd_add(lo, opt_min(t, _nd_sub(turn, t)))
    if low:
        return opt_max(y, _nd_sub(_nd_mul(Float32(2), lo), y))
    return opt_min(y, _nd_sub(_nd_mul(Float32(2), hi), y))


@always_inline
def _select(A: PF, x: PF, m: Int, n: Int, gh: PF, c: PF, p: PF, ph: PF, d: PF, lo: PF, hi: PF, theta: Float32,
            r: PF, rh: PF, on: PF, ju: PF, jv: PF, step: PF):
    """trf_linear.py's `select_step`: the best of the step p pulled back from the bound, its reflection there and the
    scaled steepest descent step, into `step`; p (ph: the same in the scaled variables) stays the pulled-back one."""
    var inside = True
    for k in range(n):  # small-loop(over the variables)
        var v = _nd_add(x[k], p[k])
        inside = inside and v >= lo[k] and v <= hi[k]
        step[k] = p[k]
    if inside:
        return
    var half = Float32(0.5)
    var stride = _to_bound(x, p, lo, hi, n)
    for k in range(n):  # small-loop(over the variables)
        var hit = p[k] != Float32(0) and opt_max(_nd_div(_nd_sub(lo[k], x[k]), p[k]),
                                                 _nd_div(_nd_sub(hi[k], x[k]), p[k])) == stride
        rh[k] = -ph[k] if hit else ph[k]
        r[k] = _nd_mul(d[k], rh[k])
        p[k] = _nd_mul(stride, p[k])
        ph[k] = _nd_mul(stride, ph[k])
        on[k] = _nd_add(x[k], p[k])
    var most = _to_bound(on, r, lo, hi, n)
    var least = _nd_mul(_nd_sub(Float32(1), theta), most)
    most = _nd_mul(theta, most)
    var r_value = _nd_inf()
    _image(A, d, ph, m, n, ju)
    if most > Float32(0):
        _image(A, d, rh, m, n, jv)
        var qa = _nd_mul(half, _nd_add(opt_dot(jv, jv, m), _weighted(rh, c, rh, n)))
        var qb = _nd_add(_nd_add(opt_dot(gh, rh, n), opt_dot(ju, jv, m)), _weighted(ph, c, rh, n))
        var qc = _nd_add(_nd_mul(half, _nd_add(opt_dot(ju, ju, m), _weighted(ph, c, ph, n))), opt_dot(gh, ph, n))
        var t = _least_on(qa, qb, least, most, qc, r_value)
        for k in range(n):  # small-loop(over the variables)
            r[k] = _nd_mul(d[k], _nd_add(ph[k], _nd_mul(rh[k], t)))
    for k in range(n):  # small-loop(over the variables): strictly inside
        ph[k] = _nd_mul(theta, ph[k])
        p[k] = _nd_mul(theta, p[k])
    _image(A, d, ph, m, n, ju)
    var p_value = _nd_add(_nd_mul(half, _nd_add(opt_dot(ju, ju, m), _weighted(ph, c, ph, n))), opt_dot(gh, ph, n))
    for k in range(n):  # small-loop(over the variables): the scaled steepest descent direction
        rh[k] = -gh[k]
        on[k] = _nd_mul(d[k], rh[k])
    _image(A, d, rh, m, n, jv)
    var a_value = Float32(0)
    var t = _least_on(_nd_mul(half, _nd_add(opt_dot(jv, jv, m), _weighted(rh, c, rh, n))), opt_dot(gh, rh, n),
                      Float32(0), _nd_mul(theta, _to_bound(x, on, lo, hi, n)), Float32(0), a_value)
    var pulled = p_value < r_value and p_value < a_value
    var reflected = r_value < p_value and r_value < a_value
    for k in range(n):  # small-loop(over the variables)
        step[k] = p[k] if pulled else (r[k] if reflected else _nd_mul(t, on[k]))


@always_inline
def trf_linear_unit[LSMR: Bool](t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The whole solve (module note)."""
    var m = Int(q[ZQ_M])
    var n = Int(q[ZQ_N])
    var rows = m + n
    var tol = opt_max(a[ZF_TOL], LSQ_EPS)
    var A = a + ZF_LEN
    var b = A + m * n
    var lo = b + m
    var hi = lo + n
    var x = s
    var free = x + n
    var r = free + n
    var held = r + m
    var info = held + n
    var g = ws
    var v = g + n
    var c = v + n        # g dv, the diagonal the bounds add
    var root = c + n
    var d = root + n
    var gh = d + n
    var ph = gh + n
    var p = ph + n
    var re = p + n
    var rh = re + n
    var on = rh + n
    var ones = on + n
    var step = ones + n
    var none = step + n
    var ju = none + n
    var jv = ju + m
    var rhs = jv + m     # rows
    var own = rhs + rows
    for k in range(n):  # small-loop(over the variables)
        ones[k] = Float32(1)
        none[k] = Float32(0)
        held[k] = Float32(0)
    for i in range(rows):  # native data loop (over the rows)
        rhs[i] = b[i] if i < m else Float32(0)
    comptime if LSMR:
        var whole = _Augmented(A.unsafe_origin_cast[MutUntrackedOrigin](), ones.unsafe_origin_cast[MutUntrackedOrigin](),
                               none.unsafe_origin_cast[MutUntrackedOrigin](), m, n)
        _ = unit_lsmr(whole, rhs, rows, n, a[ZF_LSMR_TOL], a[ZF_LSMR_TOL], Float32(1.0e8), Int(q[ZQ_LSMR_MAXITER]),
                      free, own)
    else:
        for i in range(m):  # native data loop (over the rows)
            rhs[i] = -b[i]
        _free_newton(A, rhs, m, n, none, own, free)
    info[ZI_SOLVER] = Float32(1 if LSMR else 0)
    var inside = True
    for k in range(n):  # small-loop(over the variables)
        inside = inside and free[k] >= lo[k] and free[k] <= hi[k]
        x[k] = free[k]
    if not inside:
        for k in range(n):  # small-loop(over the variables): a tenth of the bound's size away from it
            x[k] = _reflected(free[k], lo[k], hi[k])
            var side = _side(x[k], lo[k], hi[k], Float32(0.1))
            if side < Float32(0):
                x[k] = _nd_add(lo[k], _nd_mul(Float32(0.1), opt_max(Float32(1), opt_abs(lo[k]))))
            elif side > Float32(0):
                x[k] = _nd_sub(hi[k], _nd_mul(Float32(0.1), opt_max(Float32(1), opt_abs(hi[k]))))
            if x[k] < lo[k] or x[k] > hi[k]:
                x[k] = _nd_mul(Float32(0.5), _nd_add(lo[k], hi[k]))
    _residual_at(A, b, x, ones, m, n, r)
    for k in range(n):  # small-loop(over the variables)
        g[k] = opt_dot(A + k * m, r, m)
    var cost = _nd_mul(Float32(0.5), opt_dot(r, r, m))
    if inside:
        info[ZI_COST] = cost
        info[ZI_OPTIMALITY] = opt_norm_inf(g, n)
        info[ZI_NIT] = Float32(0)
        info[ZI_STATUS] = Float32(3)
        return
    var most = Int(q[ZQ_MAXITER])
    var going = 9  # no reason to stop yet
    var status = going
    var made = 0
    var gn = Float32(0)
    for _ in range(most):  # small-loop(over the iterations, at most max_iter: a setting)
        made += 1
        # the Coleman-Li factors
        gn = Float32(0)
        for k in range(n):  # small-loop(over the variables)
            v[k] = Float32(1)
            c[k] = Float32(0)
            if g[k] < Float32(0) and hi[k] < _nd_inf():
                v[k] = _nd_sub(hi[k], x[k])
                c[k] = -g[k]
            elif g[k] > Float32(0) and lo[k] > -_nd_inf():
                v[k] = _nd_sub(x[k], lo[k])
                c[k] = g[k]
            gn = opt_max(gn, opt_abs(_nd_mul(g[k], v[k])))
            root[k] = opt_sqrt(c[k])
            d[k] = opt_sqrt(v[k])
            gh[k] = _nd_mul(d[k], g[k])
        if gn < tol:
            status = 1
        if status != going:
            break
        for i in range(rows):  # native data loop (over the rows)
            rhs[i] = r[i] if i < m else Float32(0)
        comptime if LSMR:
            var part = _Augmented(A.unsafe_origin_cast[MutUntrackedOrigin](), d.unsafe_origin_cast[MutUntrackedOrigin](),
                                  root.unsafe_origin_cast[MutUntrackedOrigin](), m, n)
            var small = a[ZF_LSMR_TOL]
            if q[ZQ_LSMR_AUTO] != Int32(0):
                var eta = _nd_mul(Float32(0.01), opt_min(Float32(0.5), gn))
                small = opt_max(LSQ_EPS, opt_min(Float32(0.1), _nd_mul(eta, gn)))
            _ = unit_lsmr(part, rhs, rows, n, small, small, Float32(1.0e8), Int(q[ZQ_LSMR_MAXITER]), ph, own)
            for k in range(n):  # small-loop(over the variables)
                ph[k] = -ph[k]
        else:
            for k in range(n):  # native data loop (over the columns)
                var col = own + k * rows
                for i in range(m):  # native data loop (over one column)
                    col[i] = _nd_mul(A[k * m + i], d[k])
                for i in range(m, rows):  # small-loop(over the diagonal block)
                    col[i] = Float32(0)
                col[m + k] = root[k]
            _free_newton(own, rhs, rows, n, none, own + rows * n, ph)
        for k in range(n):  # small-loop(over the variables)
            p[k] = _nd_mul(d[k], ph[k])
        var pg = opt_dot(p, g, n)
        if pg > Float32(0):
            status = -1
        var theta = _nd_sub(Float32(1), opt_min(Float32(0.005), gn))
        _select(A, x, m, n, gh, c, p, ph, d, lo, hi, theta, re, rh, on, ju, jv, step)
        _image(A, ones, step, m, n, ju)
        var fallen = -_model(ju, m, g, step, n)
        if fallen < Float32(0):
            # scipy's `backtracking` (T3)
            var alpha = Float32(1)
            for _ in range(60):  # small-loop(over the halvings)
                fallen = _walked(A, x, p, alpha, ones, lo, hi, m, n, g, on, step, ju)
                if fallen > _nd_mul(_nd_mul(Float32(-0.1), alpha), pg):
                    break
                alpha = _nd_mul(Float32(0.5), alpha)
            var touches = False
            for k in range(n):  # small-loop(over the variables)
                touches = touches or _side(on[k], lo[k], hi[k], LSQ_EPS) != Float32(0)
            if touches:
                fallen = _walked(A, x, p, _nd_mul(theta, alpha), ones, lo, hi, m, n, g, on, step, ju)
            for k in range(n):  # small-loop(over the variables)
                x[k] = on[k]
        else:
            for k in range(n):  # small-loop(over the variables)
                x[k] = _nd_add(x[k], step[k])
        lsq_make_feasible(x, lo, hi, n, True)
        _residual_at(A, b, x, ones, m, n, r)
        for k in range(n):  # small-loop(over the variables)
            g[k] = opt_dot(A + k * m, r, m)
        # a fall below what float32 resolves of the cost, one rounding of (A x)_i and b_i in each residual, is no change
        # either: beside a bound neither of scipy's two tests can hold (the nearest word inside it is already too far)
        var grain = Float32(0)
        for i in range(m):  # native data loop (over the rows)
            grain = _nd_add(grain, _nd_mul(opt_abs(r[i]), _nd_add(opt_abs(b[i]), opt_abs(_nd_add(b[i], r[i])))))
        if fallen < opt_max(_nd_mul(tol, cost), _nd_mul(LSQ_EPS, grain)):
            status = 2
        cost = _nd_mul(Float32(0.5), opt_dot(r, r, m))
    for k in range(n):  # small-loop(over the variables)
        held[k] = _side(x[k], lo[k], hi[k], tol)
    info[ZI_COST] = cost
    info[ZI_OPTIMALITY] = gn
    info[ZI_NIT] = Float32(made)
    info[ZI_STATUS] = Float32(status if status != going else 0)


@always_inline
def _residual_at(A: PF, b: PF, x: PF, ones: PF, m: Int, n: Int, r: PF):
    """r = A x - b."""
    _image(A, ones, x, m, n, r)
    for i in range(m):  # native data loop (over the rows)
        r[i] = _nd_sub(r[i], b[i])


@always_inline
def _walked(A: PF, x: PF, p: PF, alpha: Float32, ones: PF, lo: PF, hi: PF, m: Int, n: Int, g: PF, to: PF, step: PF,
            ju: PF) -> Float32:
    """to = x + alpha p reflected into the box, step the way there; the fall of the cost."""
    for k in range(n):  # small-loop(over the variables)
        to[k] = _reflected(_nd_add(x[k], _nd_mul(alpha, p[k])), lo[k], hi[k])
        step[k] = _nd_sub(to[k], x[k])
    _image(A, ones, step, m, n, ju)
    return -_model(ju, m, g, step, n)
