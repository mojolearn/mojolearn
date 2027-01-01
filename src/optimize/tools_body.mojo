# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.optimize's smaller operations (lane w750, 2026-12-23), one body per unit on both columns
(optimize/search_cells.mojo), float32:

    search_line_unit   `line_search`: a step that meets the strong Wolfe conditions, on minimize's own search
                       (optimize/min_methods_body.mojo `opt_wolfe`)
    difference_unit    `approx_fprime`: column k of the forward-difference Jacobian of a program (one unit a variable)
    slope_unit         `check_grad`: a program's exact gradient, or a second program's values
    rosen_unit         `rosen`, `rosen_der`, `rosen_hess`, `rosen_hess_prod`: one point (a column of x) or one column of
                       the Hessian, by the built-in objective's own value, gradient and Hessian product
                       (optimize/objective_body.mojo)
    bounded_unit       `lsq_linear(method='bvls')`: the active-set method of Stark and Parker (scipy/optimize/_lsq/bvls.py,
                       statement for statement), the free columns' QR updated as one enters or leaves
                       (optimize/passive_qr.mojo; `_free_newton`'s ridge where they have no full rank). Method 'trf' is optimize/trf_linear_body.mojo

THE PINNED DECISION: the step of a forward difference is what it is in float32, (x + h) - x, as scipy's; where that is 0,
sqrt(eps) max(1, |x|), as scipy's too."""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf
from optimize.linalg_body import PF, PI, opt_abs, opt_dot, opt_max
from optimize.lsq_body import LSQ_ROOT_EPS, _free_newton
from optimize.lsq_cells import LSQ_EPS  # lane w749b: its one definition moved beside the per-point cells
from optimize.min_methods_body import ST_LEN, ST_EVALS, ST_F, ST_SLOPE, ST_STEP, WOLFE_AMAX, _first_step, opt_wolfe
from optimize.objective_body import opt_hessian_product, opt_objective
from optimize.passive_qr import pq_at, pq_enter, pq_leave, pq_solve, pq_sound, pq_turn
from optimize.usermodel_objective import OBJ_USER, asked_objective
from optimize.words import OBJ_ROSENBROCK
from usermodel.asked import ASK_RUNNING, ask_pending  # lane w1264: `search_line[True]`
from usermodel.eval import um_outputs, um_read_inputs, um_swept_back, um_value, um_value_grad

# ---- line_search's ints
comptime LQ_N = 0
comptime LQ_PLAN = 1
comptime LQ_SLOTS = 2
comptime LQ_X = 3            # in `a`: x (n), p (n), then the caller's gradient (n) when LQ_SLOPE
comptime LQ_SLOPE = 4
comptime LQ_VALUE = 5        # 1: old_fval was given
comptime LQ_OLDER = 6        # 1: old_old_fval was given
comptime LQ_BRACKETS = 7     # maxiter
comptime LQ_LEN = 8
# ---- its floats, the first words of `a`
comptime LF_C1 = 0
comptime LF_C2 = 1
comptime LF_AMAX = 2         # 0: none
comptime LF_VALUE = 3
comptime LF_OLDER = 4
comptime LF_LEN = 5
# ---- its answer, then the gradient at the new point (n)
comptime LI_OK = 0
comptime LI_STEP = 1
comptime LI_CALLS = 2
comptime LI_NEW = 3
comptime LI_OLD = 4
comptime LI_SLOPE = 5
comptime LI_LEN = 6


@always_inline
def line_scratch(n: Int, slots: Int) -> Int:
    return 2 * n + ST_LEN + 2 * slots


@always_inline
def search_line_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    var plan = a.unsafe_offset(Int(q[unsafe_offset=LQ_PLAN]))
    search_line[False](a, q, s, ws, plan, plan)


@always_inline
def search_line[ASKS: Bool](a: PF, q: PI, s: PF, ws: PF, plan: PF, state: PF):
    """The search of the function `plan`. ASKS (lane w1264; usermodel/asked.mojo THE ASKING EVALUATOR): one run of the search of a
    function whose program calls the library: `plan` its tape, `state` its ask state. No step is saved: a run asks the earlier trials
    again, from the tape."""
    var n = Int(q[unsafe_offset=LQ_N])
    var m = 2 * Int(q[unsafe_offset=LQ_SLOTS])
    var x = a.unsafe_offset(Int(q[unsafe_offset=LQ_X]))
    var p = x.unsafe_offset(n)
    var g = ws
    var xt = ws.unsafe_offset(n)
    var st = xt.unsafe_offset(n)
    var tmp = st.unsafe_offset(ST_LEN)
    var gt = s.unsafe_offset(LI_LEN)
    var f0 = Float32(0)
    var sweeps = q[unsafe_offset=LQ_SLOPE] == Int32(0)
    if sweeps or q[unsafe_offset=LQ_VALUE] == Int32(0):  # (with both given, the start is not evaluated; scipy's rule)
        comptime if ASKS:
            f0 = asked_objective(plan, state, x, g, True)
            if ask_pending(state) != ASK_RUNNING:
                return
        else:
            f0 = um_value(plan, tmp, x)
            if sweeps:
                um_read_inputs(plan, um_swept_back(plan, tmp, 0), g)
    if q[unsafe_offset=LQ_VALUE] != Int32(0):
        f0 = a[unsafe_offset=LF_VALUE]
    if not sweeps:
        for j in range(n):  # small-loop(over the variables)
            g[unsafe_offset=j] = p[unsafe_offset=n + j]
    var gd = opt_dot(g, p, n)
    var older = a[unsafe_offset=LF_OLDER] if q[unsafe_offset=LQ_OLDER] != Int32(0) else f0
    var amax = a[unsafe_offset=LF_AMAX] if a[unsafe_offset=LF_AMAX] > Float32(0) else WOLFE_AMAX
    st[unsafe_offset=ST_EVALS] = Float32(0)
    var ok = False
    if gd < Float32(0):
        ok = opt_wolfe[False, ASKS](OBJ_USER, x, n, plan, state, m, Float32(0), p, f0, gd, _first_step(f0, older, gd), amax,
                                    a[unsafe_offset=LF_C1], a[unsafe_offset=LF_C2], g, Float32(0), Float32(0), _nd_inf(), xt, gt, tmp, st,
                                    Int(q[unsafe_offset=LQ_BRACKETS]))
        comptime if ASKS:
            if ask_pending(state) != ASK_RUNNING:
                return
    s[unsafe_offset=LI_OK] = Float32(1 if ok else 0)
    s[unsafe_offset=LI_STEP] = st[unsafe_offset=ST_STEP] if ok else Float32(0)
    s[unsafe_offset=LI_CALLS] = _nd_add(st[unsafe_offset=ST_EVALS], Float32(1 if q[unsafe_offset=LQ_VALUE] == Int32(0) else 0))
    s[unsafe_offset=LI_NEW] = st[unsafe_offset=ST_F] if ok else f0
    s[unsafe_offset=LI_OLD] = f0
    s[unsafe_offset=LI_SLOPE] = st[unsafe_offset=ST_SLOPE] if ok else gd


# ---------------------------------------------------------------- differences

# ---- the ints; `a`: x (n), the steps (n), the program
comptime EQ_N = 0
comptime EQ_PLAN = 1
comptime EQ_SLOTS = 2
comptime EQ_COUNT = 3   # the values the program answers
comptime EQ_ALONG = 4   # a direction (n words) in `a`: the difference along it, one unit (0: along each variable)
comptime EQ_LEN = 5
# ---- `s`: f(x) (count words), then the Jacobian by rows (count of them, a word a unit)


@always_inline
def difference_scratch(n: Int, slots: Int, count: Int) -> Int:
    return n + count + 2 * slots


@always_inline
def difference_base_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """f(x), once for all the differences (one unit, launched before them); of several points, one behind another in `a`, f of
    the t-th (optimize/rules_fn_run.mojo `starts_held`)."""
    um_outputs(a.unsafe_offset(Int(q[unsafe_offset=EQ_PLAN])), ws, a.unsafe_offset(t * Int(q[unsafe_offset=EQ_N])), s.unsafe_offset(t * Int(q[unsafe_offset=EQ_COUNT])))


@always_inline
def difference_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """(f(x + h e_t) - f(x)) / h, or (f(x + h v) - f(x)) / h."""
    var n = Int(q[unsafe_offset=EQ_N])
    var count = Int(q[unsafe_offset=EQ_COUNT])
    var plan = a.unsafe_offset(Int(q[unsafe_offset=EQ_PLAN]))
    var dst = ws.unsafe_offset(n)
    var h = difference_point(t, a, q, ws)
    um_outputs(plan, dst.unsafe_offset(count), ws, dst)
    difference_column(t, q, s, dst, h)


@always_inline
def difference_column(t: Int, q: PI, s: PF, dst: PF, h: Float32):
    """Column t of the differences, from the values dst at its stepped point and the step h it took."""
    var n = Int(q[unsafe_offset=EQ_N])
    var count = Int(q[unsafe_offset=EQ_COUNT])
    var f0 = s
    var units = 1 if q[unsafe_offset=EQ_ALONG] != Int32(0) else n
    var column = s.unsafe_offset(count).unsafe_offset(t)
    for e in range(count):  # small-loop(over the program's values)
        column[unsafe_offset=e * units] = _nd_div(_nd_sub(dst[unsafe_offset=e], f0[unsafe_offset=e]), h)


@always_inline
def difference_point(t: Int, a: PF, q: PI, x: PF) -> Float32:
    """The stepped point of unit t, into x; the step it is from x0 (module note)."""
    var n = Int(q[unsafe_offset=EQ_N])
    for j in range(n):  # small-loop(over the variables)
        x[unsafe_offset=j] = a[unsafe_offset=j]
    var h = a[unsafe_offset=n]
    if q[unsafe_offset=EQ_ALONG] != Int32(0):
        var v = a.unsafe_offset(Int(q[unsafe_offset=EQ_ALONG]))
        for j in range(n):  # small-loop(over the variables)
            x[unsafe_offset=j] = _nd_add(a[unsafe_offset=j], _nd_mul(h, v[unsafe_offset=j]))
    else:
        x[unsafe_offset=t] = _nd_add(a[unsafe_offset=t], a[unsafe_offset=n + t])
        h = _nd_sub(x[unsafe_offset=t], a[unsafe_offset=t])
        if h == Float32(0):
            # a step below x's spacing: scipy's relative one (approx_derivative), away from 0
            var by = _nd_mul(LSQ_ROOT_EPS, opt_max(Float32(1), opt_abs(a[unsafe_offset=t])))
            x[unsafe_offset=t] = _nd_add(a[unsafe_offset=t], by if a[unsafe_offset=t] >= Float32(0) else -by)
            h = _nd_sub(x[unsafe_offset=t], a[unsafe_offset=t])
    return h


@always_inline
def slope_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The gradient at x into s: the program's own (EQ_COUNT 1), or the n values of a program of the gradient."""
    var plan = a.unsafe_offset(Int(q[unsafe_offset=EQ_PLAN]))
    if q[unsafe_offset=EQ_COUNT] == Int32(1):
        _ = um_value_grad(plan, ws, a, s)
    else:
        um_outputs(plan, ws, a, s)


# ---------------------------------------------------------------- Rosenbrock's function

comptime ROSEN_VALUE = 0
comptime ROSEN_SLOPE = 1
comptime ROSEN_HESSIAN = 2
comptime ROSEN_PRODUCT = 3
# ---- the ints; `a`: x (n x points, a point a column), then p (n)
comptime VQ_N = 0
comptime VQ_POINTS = 1
comptime VQ_KIND = 2
comptime VQ_LEN = 3


@always_inline
def rosen_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Point t's value (s[t]) or gradient (s[j points + t]); column t of the Hessian (row t: it is symmetric); or the
    Hessian's product with p."""
    var n = Int(q[unsafe_offset=VQ_N])
    var points = Int(q[unsafe_offset=VQ_POINTS])
    var kind = Int(q[unsafe_offset=VQ_KIND])
    var x = ws
    var g = ws.unsafe_offset(n)
    if kind == ROSEN_PRODUCT:
        opt_hessian_product(OBJ_ROSENBROCK, a, n, a, a, 0, Float32(0), ws, a.unsafe_offset(n), s, ws)
        return
    if kind == ROSEN_HESSIAN:
        for j in range(n):  # small-loop(over the variables)
            x[unsafe_offset=j] = Float32(1) if j == t else Float32(0)
        opt_hessian_product(OBJ_ROSENBROCK, a, n, a, a, 0, Float32(0), ws, x, s.unsafe_offset(t * n), ws)
        return
    for j in range(n):  # small-loop(over the variables)
        x[unsafe_offset=j] = a[unsafe_offset=j * points + t]
    var f = opt_objective(OBJ_ROSENBROCK, x, n, a, a, 0, Float32(0), g, kind == ROSEN_SLOPE, g)
    if kind == ROSEN_VALUE:
        s[unsafe_offset=t] = f
        return
    for j in range(n):  # small-loop(over the variables)
        s[unsafe_offset=j * points + t] = g[unsafe_offset=j]


# ---------------------------------------------------------------- lsq_linear, method 'bvls'

# ---- the ints; `a`: tol, then A by columns (m words each), b (m), lb (n), ub (n)
comptime SQ_M = 0
comptime SQ_N = 1
comptime SQ_MAXITER = 2     # -1: n
comptime SQ_LEN = 3
# ---- `s`: x (n), the free solution (n), A x - b (m), scipy's active_mask (n), these words
comptime SI_COST = 0
comptime SI_OPTIMALITY = 1
comptime SI_NIT = 2
comptime SI_STATUS = 3
comptime SI_LEN = 4


@always_inline
def bounded_scratch(m: Int, n: Int) -> Int:
    """A x_held - b (m), the gradient and the free solution (n each), the factor's columns, its z, R and Q (`_free_step`),
    and `_free_newton`'s own."""
    return m + 4 * n + pq_at(n) + m * min(m, n) + (m + n) * (n + 1) + 2 * n


def _free_step(A: PF, f: PF, m: Int, n: Int, held: PF, order: PF, own: PF, mut k: Int, dst: PF):
    """The least-squares solution of A_free p = -f over the columns with held[j] = 0 into dst (0 elsewhere). The factor of
    the k columns whose numbers stand in `order` (n words; then z, n; R; Q: optimize/passive_qr.mojo) is the last call's:
    the columns that went onto a bound leave it and the ones that came off one enter, ascending. Columns of less than full
    rank, or more of them than rows, have none (k = 0 then, and the next call begins from nothing): `_free_newton`'s ridge.
    `own`: its workspace."""
    var z = order.unsafe_offset(n)
    var R = z.unsafe_offset(n)
    var Q = R.unsafe_offset(pq_at(n))
    var free = 0
    for j in range(n):  # small-loop(over the variables)
        dst[unsafe_offset=j] = Float32(0)
        free += 1 if held[unsafe_offset=j] == Float32(0) else 0
    if free == 0:
        return
    if free <= m:
        var before = k
        for back in range(before):  # small-loop(over the factor's columns, the last first)
            var p = before - 1 - back
            var j = Int(order[unsafe_offset=p])
            if held[unsafe_offset=j] == Float32(0):
                dst[unsafe_offset=j] = Float32(1)  # (for the loop below: it is in)
                continue
            var count = pq_leave(R, z, k, p, own)
            pq_turn(Q, own, count, m, 0, m)
            for t in range(p + 1, k):  # small-loop(over the columns behind it)
                order[unsafe_offset=t - 1] = order[unsafe_offset=t]
            k -= 1
        for j in range(n):  # small-loop(over the variables)
            if held[unsafe_offset=j] == Float32(0) and dst[unsafe_offset=j] == Float32(0):
                pq_enter(A.unsafe_offset(j * m), 1, f, Q, R, z, own, k, m)
                order[unsafe_offset=k] = Float32(j)
                k += 1
            dst[unsafe_offset=j] = Float32(0)
        if pq_sound(R, k, m):
            for t in range(k):  # small-loop(over the factor's columns)
                z[unsafe_offset=t] = -opt_dot(Q.unsafe_offset(t * m), f, m)
            pq_solve(R, z, k, own)
            for t in range(k):  # small-loop(over the factor's columns)
                dst[unsafe_offset=Int(order[unsafe_offset=t])] = own[unsafe_offset=t]
            return
        k = 0
    _free_newton(A, f, m, n, held, own, dst, -1, 1)


@always_inline
def _residual(A: PF, b: PF, x: PF, m: Int, n: Int, r: PF, held: PF, only_held: Bool):
    """r = A x - b, over the variables on a bound alone with `only_held`."""
    for i in range(m):  # native data loop (over the rows)
        r[unsafe_offset=i] = -b[unsafe_offset=i]
    for k in range(n):  # small-loop(over the variables, ascending: a column of A at a time)
        if only_held and held[unsafe_offset=k] == Float32(0):
            continue
        var col = A.unsafe_offset(k * m)
        var v = x[unsafe_offset=k]
        for i in range(m):  # native data loop (over the rows)
            r[unsafe_offset=i] = _nd_add(r[unsafe_offset=i], _nd_mul(col[unsafe_offset=i], v))


@always_inline
def _state(A: PF, r: PF, m: Int, n: Int, held: PF, g: PF, mut cost: Float32) -> Float32:
    """The gradient A^T r and the cost; scipy's `compute_kkt_optimality`."""
    cost = _nd_mul(Float32(0.5), opt_dot(r, r, m))
    var worst = -_nd_inf()
    for k in range(n):  # small-loop(over the variables)
        g[unsafe_offset=k] = opt_dot(A.unsafe_offset(k * m), r, m)
        worst = opt_max(worst, opt_abs(g[unsafe_offset=k]) if held[unsafe_offset=k] == Float32(0) else _nd_mul(g[unsafe_offset=k], held[unsafe_offset=k]))
    return worst


@always_inline
def bounded_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    bounded_solve(Int(q[unsafe_offset=SQ_M]), Int(q[unsafe_offset=SQ_N]), Int(q[unsafe_offset=SQ_MAXITER]), a, s, ws)


@always_inline
def bounded_solve(m: Int, n: Int, maxiter: Int, a: PF, s: PF, ws: PF):
    """The method over its words (lane w787: COBYQA's multipliers, optimize/cobyqa_body.mojo, are such a problem)."""
    var tol = opt_max(a[unsafe_offset=0], LSQ_EPS)
    var A = a.unsafe_offset(1)
    var b = A.unsafe_offset(m * n)
    var lo = b.unsafe_offset(m)
    var hi = lo.unsafe_offset(n)
    var x = s
    var free = x.unsafe_offset(n)
    var r = free.unsafe_offset(n)
    var held = r.unsafe_offset(m)       # -1 on the lower bound, 1 on the upper, 0 free
    var info = held.unsafe_offset(n)
    var f = ws             # A x_held - b
    var g = f.unsafe_offset(m)
    var z = g.unsafe_offset(n)
    var order = z.unsafe_offset(n)  # the free columns' factor (`_free_step`)
    var qr = order.unsafe_offset(2 * n + pq_at(n) + m * min(m, n))
    var inn = 0                     # how many columns it holds
    for k in range(n):  # small-loop(over the variables)
        held[unsafe_offset=k] = Float32(0)
        x[unsafe_offset=k] = Float32(0)
    for i in range(m):  # native data loop (over the rows)
        f[unsafe_offset=i] = -b[unsafe_offset=i]
    _free_step(A, f, m, n, held, order, qr, inn, free)
    var inside = True
    for k in range(n):  # small-loop(over the variables)
        inside = inside and free[unsafe_offset=k] >= lo[unsafe_offset=k] and free[unsafe_offset=k] <= hi[unsafe_offset=k]
        x[unsafe_offset=k] = free[unsafe_offset=k]
    var cost = Float32(0)
    if inside:
        _residual(A, b, x, m, n, r, held, False)
        info[unsafe_offset=SI_OPTIMALITY] = _state(A, r, m, n, held, g, cost)
        info[unsafe_offset=SI_COST] = cost
        info[unsafe_offset=SI_NIT] = Float32(0)
        info[unsafe_offset=SI_STATUS] = Float32(3)
        return
    for k in range(n):  # small-loop(over the variables)
        if x[unsafe_offset=k] <= lo[unsafe_offset=k]:
            x[unsafe_offset=k] = lo[unsafe_offset=k]
            held[unsafe_offset=k] = Float32(-1)
        elif x[unsafe_offset=k] >= hi[unsafe_offset=k]:
            x[unsafe_offset=k] = hi[unsafe_offset=k]
            held[unsafe_offset=k] = Float32(1)
    var it = 0
    # scipy's first loop: the free problem solved, its variables out of the bounds put on them, until none is
    for _ in range(n + 1):  # small-loop(each round holds one variable more, or is the last)
        var count = 0
        for k in range(n):  # small-loop(over the variables)
            count += 1 if held[unsafe_offset=k] == Float32(0) else 0
        if count == 0:
            break
        it += 1
        _residual(A, b, x, m, n, f, held, True)
        _free_step(A, f, m, n, held, order, qr, inn, z)
        var out_ = False
        for k in range(n):  # small-loop(over the variables)
            if held[unsafe_offset=k] != Float32(0):
                continue
            x[unsafe_offset=k] = z[unsafe_offset=k]
            if z[unsafe_offset=k] < lo[unsafe_offset=k]:
                x[unsafe_offset=k] = lo[unsafe_offset=k]
                held[unsafe_offset=k] = Float32(-1)
                out_ = True
            elif z[unsafe_offset=k] > hi[unsafe_offset=k]:
                x[unsafe_offset=k] = hi[unsafe_offset=k]
                held[unsafe_offset=k] = Float32(1)
                out_ = True
        if not out_:
            break
    _residual(A, b, x, m, n, r, held, False)
    var worst = _state(A, r, m, n, held, g, cost)
    var most = it + (maxiter if maxiter >= 0 else n)
    var status = -1
    var last = it
    while it < most:  # small-loop(over the iterations: a setting)
        last = it
        if worst < tol:
            status = 1
        if status >= 0:
            break
        var pick = 0
        var gain = _nd_mul(g[unsafe_offset=0], held[unsafe_offset=0])
        for k in range(1, n):  # small-loop(over the variables)
            var v = _nd_mul(g[unsafe_offset=k], held[unsafe_offset=k])
            if v > gain:
                pick = k
                gain = v
        held[unsafe_offset=pick] = Float32(0)
        for _ in range(n + 1):  # small-loop(each round holds one variable more, or is the last)
            _residual(A, b, x, m, n, f, held, True)
            _free_step(A, f, m, n, held, order, qr, inn, z)
            var alpha = _nd_inf()
            var stop = -1
            var side = Float32(0)
            for pass_ in range(2):  # small-loop(the lower bounds, then the upper ones: scipy's order of ties)
                for k in range(n):  # small-loop(over the variables)
                    if held[unsafe_offset=k] != Float32(0) or not (z[unsafe_offset=k] < lo[unsafe_offset=k] if pass_ == 0 else z[unsafe_offset=k] > hi[unsafe_offset=k]):
                        continue
                    var bound = lo[unsafe_offset=k] if pass_ == 0 else hi[unsafe_offset=k]
                    var reach = _nd_div(_nd_sub(bound, x[unsafe_offset=k]), _nd_sub(z[unsafe_offset=k], x[unsafe_offset=k]))
                    if stop < 0 or reach < alpha:
                        alpha = reach
                        stop = k
                        side = Float32(-1) if pass_ == 0 else Float32(1)
            for k in range(n):  # small-loop(over the variables)
                if held[unsafe_offset=k] == Float32(0):
                    x[unsafe_offset=k] = z[unsafe_offset=k] if stop < 0 else _nd_add(x[unsafe_offset=k], _nd_mul(alpha, _nd_sub(z[unsafe_offset=k], x[unsafe_offset=k])))
            if stop < 0:
                break
            held[unsafe_offset=stop] = side
            x[unsafe_offset=stop] = lo[unsafe_offset=stop] if side < Float32(0) else hi[unsafe_offset=stop]
        var before = cost
        _residual(A, b, x, m, n, r, held, False)
        worst = _state(A, r, m, n, held, g, cost)
        if _nd_sub(before, cost) < _nd_mul(tol, before):
            status = 2
        it += 1
    info[unsafe_offset=SI_COST] = cost
    info[unsafe_offset=SI_OPTIMALITY] = worst
    info[unsafe_offset=SI_NIT] = Float32(last + 1)
    info[unsafe_offset=SI_STATUS] = Float32(status if status >= 0 else 0)
