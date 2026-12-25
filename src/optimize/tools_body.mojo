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
                       statement for statement), each free problem by the least-squares family's QR (optimize/lsq_body.mojo
                       `_free_newton`). Method 'trf' is optimize/trf_linear_body.mojo

THE PINNED DECISION: the step of a forward difference is what it is in float32, (x + h) - x, as scipy's; where that is 0,
sqrt(eps) max(1, |x|), as scipy's too."""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf
from optimize.linalg_body import PF, PI, opt_abs, opt_dot, opt_max
from optimize.lsq_body import LSQ_ROOT_EPS, _free_newton
from optimize.lsq_cells import LSQ_EPS  # lane w749b: its one definition moved beside the per-point cells
from optimize.min_methods_body import ST_LEN, ST_EVALS, ST_F, ST_SLOPE, ST_STEP, WOLFE_AMAX, _first_step, opt_wolfe
from optimize.objective_body import opt_hessian_product, opt_objective
from optimize.usermodel_objective import OBJ_USER
from optimize.words import OBJ_ROSENBROCK
from usermodel.eval import um_outputs, um_value_grad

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
    var n = Int(q[LQ_N])
    var m = 2 * Int(q[LQ_SLOTS])
    var plan = a + Int(q[LQ_PLAN])
    var x = a + Int(q[LQ_X])
    var p = x + n
    var g = ws
    var xt = ws + n
    var st = xt + n
    var tmp = st + ST_LEN
    var gt = s + LI_LEN
    var f0 = um_value_grad(plan, tmp, x, g)
    if q[LQ_VALUE] != Int32(0):
        f0 = a[LF_VALUE]
    if q[LQ_SLOPE] != Int32(0):
        for j in range(n):  # small-loop(over the variables)
            g[j] = p[n + j]
    var gd = opt_dot(g, p, n)
    var older = a[LF_OLDER] if q[LQ_OLDER] != Int32(0) else f0
    var amax = a[LF_AMAX] if a[LF_AMAX] > Float32(0) else WOLFE_AMAX
    st[ST_EVALS] = Float32(0)
    var ok = False
    if gd < Float32(0):
        ok = opt_wolfe[False](OBJ_USER, x, n, plan, plan, m, Float32(0), p, f0, gd, _first_step(f0, older, gd), amax,
                              a[LF_C1], a[LF_C2], g, Float32(0), Float32(0), _nd_inf(), xt, gt, tmp, st,
                              Int(q[LQ_BRACKETS]))
    s[LI_OK] = Float32(1 if ok else 0)
    s[LI_STEP] = st[ST_STEP] if ok else Float32(0)
    s[LI_CALLS] = _nd_add(st[ST_EVALS], Float32(1 if q[LQ_VALUE] == Int32(0) else 0))
    s[LI_NEW] = st[ST_F] if ok else f0
    s[LI_OLD] = f0
    s[LI_SLOPE] = st[ST_SLOPE] if ok else gd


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
    um_outputs(a + Int(q[EQ_PLAN]), ws, a + t * Int(q[EQ_N]), s + t * Int(q[EQ_COUNT]))


@always_inline
def difference_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """(f(x + h e_t) - f(x)) / h, or (f(x + h v) - f(x)) / h."""
    var n = Int(q[EQ_N])
    var count = Int(q[EQ_COUNT])
    var plan = a + Int(q[EQ_PLAN])
    var x = ws
    var dst = ws + n
    var scr = dst + count
    var f0 = s
    var units = 1 if q[EQ_ALONG] != Int32(0) else n
    var column = s + count + t
    for j in range(n):  # small-loop(over the variables)
        x[j] = a[j]
    var h = a[n]
    if q[EQ_ALONG] != Int32(0):
        var v = a + Int(q[EQ_ALONG])
        for j in range(n):  # small-loop(over the variables)
            x[j] = _nd_add(a[j], _nd_mul(h, v[j]))
    else:
        x[t] = _nd_add(a[t], a[n + t])
        h = _nd_sub(x[t], a[t])
        if h == Float32(0):
            # a step below x's spacing: scipy's relative one (approx_derivative), away from 0
            var by = _nd_mul(LSQ_ROOT_EPS, opt_max(Float32(1), opt_abs(a[t])))
            x[t] = _nd_add(a[t], by if a[t] >= Float32(0) else -by)
            h = _nd_sub(x[t], a[t])
    um_outputs(plan, scr, x, dst)
    for e in range(count):  # small-loop(over the program's values)
        column[e * units] = _nd_div(_nd_sub(dst[e], f0[e]), h)


@always_inline
def slope_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The gradient at x into s: the program's own (EQ_COUNT 1), or the n values of a program of the gradient."""
    var plan = a + Int(q[EQ_PLAN])
    if q[EQ_COUNT] == Int32(1):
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
    var n = Int(q[VQ_N])
    var points = Int(q[VQ_POINTS])
    var kind = Int(q[VQ_KIND])
    var x = ws
    var g = ws + n
    if kind == ROSEN_PRODUCT:
        opt_hessian_product(OBJ_ROSENBROCK, a, n, a, a, 0, Float32(0), ws, a + n, s, ws)
        return
    if kind == ROSEN_HESSIAN:
        for j in range(n):  # small-loop(over the variables)
            x[j] = Float32(1) if j == t else Float32(0)
        opt_hessian_product(OBJ_ROSENBROCK, a, n, a, a, 0, Float32(0), ws, x, s + t * n, ws)
        return
    for j in range(n):  # small-loop(over the variables)
        x[j] = a[j * points + t]
    var f = opt_objective(OBJ_ROSENBROCK, x, n, a, a, 0, Float32(0), g, kind == ROSEN_SLOPE, g)
    if kind == ROSEN_VALUE:
        s[t] = f
        return
    for j in range(n):  # small-loop(over the variables)
        s[j * points + t] = g[j]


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
    return m + 3 * n + (m + n) * (n + 1) + 2 * n


@always_inline
def _residual(A: PF, b: PF, x: PF, m: Int, n: Int, r: PF, held: PF, only_held: Bool):
    """r = A x - b, over the variables on a bound alone with `only_held`."""
    for i in range(m):  # native data loop (over the rows)
        r[i] = -b[i]
    for k in range(n):  # small-loop(over the variables, ascending: a column of A at a time)
        if only_held and held[k] == Float32(0):
            continue
        var col = A + k * m
        var v = x[k]
        for i in range(m):  # native data loop (over the rows)
            r[i] = _nd_add(r[i], _nd_mul(col[i], v))


@always_inline
def _state(A: PF, r: PF, m: Int, n: Int, held: PF, g: PF, mut cost: Float32) -> Float32:
    """The gradient A^T r and the cost; scipy's `compute_kkt_optimality`."""
    cost = _nd_mul(Float32(0.5), opt_dot(r, r, m))
    var worst = -_nd_inf()
    for k in range(n):  # small-loop(over the variables)
        g[k] = opt_dot(A + k * m, r, m)
        worst = opt_max(worst, opt_abs(g[k]) if held[k] == Float32(0) else _nd_mul(g[k], held[k]))
    return worst


@always_inline
def bounded_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    bounded_solve(Int(q[SQ_M]), Int(q[SQ_N]), Int(q[SQ_MAXITER]), a, s, ws)


@always_inline
def bounded_solve(m: Int, n: Int, maxiter: Int, a: PF, s: PF, ws: PF):
    """The method over its words (lane w787: COBYQA's multipliers, optimize/cobyqa_body.mojo, are such a problem)."""
    var tol = opt_max(a[0], LSQ_EPS)
    var A = a + 1
    var b = A + m * n
    var lo = b + m
    var hi = lo + n
    var x = s
    var free = x + n
    var r = free + n
    var held = r + m       # -1 on the lower bound, 1 on the upper, 0 free
    var info = held + n
    var f = ws             # A x_held - b
    var g = f + m
    var z = g + n
    var keep = z + n
    var qr = keep + n
    for k in range(n):  # small-loop(over the variables)
        held[k] = Float32(0)
        x[k] = Float32(0)
    for i in range(m):  # native data loop (over the rows)
        f[i] = -b[i]
    _free_newton(A, f, m, n, held, qr, free)
    var inside = True
    for k in range(n):  # small-loop(over the variables)
        inside = inside and free[k] >= lo[k] and free[k] <= hi[k]
        x[k] = free[k]
    var cost = Float32(0)
    if inside:
        _residual(A, b, x, m, n, r, held, False)
        info[SI_OPTIMALITY] = _state(A, r, m, n, held, g, cost)
        info[SI_COST] = cost
        info[SI_NIT] = Float32(0)
        info[SI_STATUS] = Float32(3)
        return
    for k in range(n):  # small-loop(over the variables)
        if x[k] <= lo[k]:
            x[k] = lo[k]
            held[k] = Float32(-1)
        elif x[k] >= hi[k]:
            x[k] = hi[k]
            held[k] = Float32(1)
    var it = 0
    # scipy's first loop: the free problem solved, its variables out of the bounds put on them, until none is
    for _ in range(n + 1):  # small-loop(each round holds one variable more, or is the last)
        var count = 0
        for k in range(n):  # small-loop(over the variables)
            count += 1 if held[k] == Float32(0) else 0
        if count == 0:
            break
        it += 1
        _residual(A, b, x, m, n, f, held, True)
        _free_newton(A, f, m, n, held, qr, z)
        var out_ = False
        for k in range(n):  # small-loop(over the variables)
            if held[k] != Float32(0):
                continue
            x[k] = z[k]
            if z[k] < lo[k]:
                x[k] = lo[k]
                held[k] = Float32(-1)
                out_ = True
            elif z[k] > hi[k]:
                x[k] = hi[k]
                held[k] = Float32(1)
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
        var gain = _nd_mul(g[0], held[0])
        for k in range(1, n):  # small-loop(over the variables)
            var v = _nd_mul(g[k], held[k])
            if v > gain:
                pick = k
                gain = v
        held[pick] = Float32(0)
        for _ in range(n + 1):  # small-loop(each round holds one variable more, or is the last)
            _residual(A, b, x, m, n, f, held, True)
            _free_newton(A, f, m, n, held, qr, z)
            var alpha = _nd_inf()
            var stop = -1
            var side = Float32(0)
            for pass_ in range(2):  # small-loop(the lower bounds, then the upper ones: scipy's order of ties)
                for k in range(n):  # small-loop(over the variables)
                    if held[k] != Float32(0) or not (z[k] < lo[k] if pass_ == 0 else z[k] > hi[k]):
                        continue
                    var bound = lo[k] if pass_ == 0 else hi[k]
                    var reach = _nd_div(_nd_sub(bound, x[k]), _nd_sub(z[k], x[k]))
                    if stop < 0 or reach < alpha:
                        alpha = reach
                        stop = k
                        side = Float32(-1) if pass_ == 0 else Float32(1)
            for k in range(n):  # small-loop(over the variables)
                if held[k] == Float32(0):
                    x[k] = z[k] if stop < 0 else _nd_add(x[k], _nd_mul(alpha, _nd_sub(z[k], x[k])))
            if stop < 0:
                break
            held[stop] = side
            x[stop] = lo[stop] if side < Float32(0) else hi[stop]
        var before = cost
        _residual(A, b, x, m, n, r, held, False)
        worst = _state(A, r, m, n, held, g, cost)
        if _nd_sub(before, cost) < _nd_mul(tol, before):
            status = 2
        it += 1
    info[SI_COST] = cost
    info[SI_OPTIMALITY] = worst
    info[SI_NIT] = Float32(last + 1)
    info[SI_STATUS] = Float32(status if status >= 0 else 0)
