# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.optimize's `direct` and the minimizer pool of its `shgo` (lane w750, 2026-12-23), one body per unit on both
columns (optimize/search_cells.mojo). Float32. The function is a program (usermodel/eval.mojo).

`direct_unit`, DIRECT (Jones, Perttunen and Stuckman 1993), or Gablonsky and Kelley's locally biased form, as scipy's
library runs them: the unit cube is cut in thirds; in every iteration the rectangles that some rate of change K > 0 makes
the most promising (the lower right hull of the least value per size, with the eps test) are divided along their longest
sides, the side of the best new value first. The size of a rectangle whose longest sides are 3^-k, p of its n sides
longer cut once more, is half its diagonal, and with locally_biased half its longest side, one rectangle a size. One
whole search per unit: an iteration reads every rectangle the ones before it made.

`pool_unit`, one sampled point of shgo: whether its value is less than the value at every point it shares an edge of the
Delaunay complex with (scipy's `Vertex.minimiser`). THE EDGE TEST needs no triangulation: p and q share an edge when some
sphere through both holds no other point. The inversion y = (x - p) / |x - p|^2 turns the spheres through p into planes,
so the edge exists when a plane through q's image has every other image on one side, and by Farkas' lemma it does not when
that image lies in the cone of the differences of the other images from it. The cone is tested by Lawson and Hanson's
nonnegative least squares, and a residual under POOL_IN_CONE of the target's length is inside. It holds for any n.

THE PINNED DECISIONS:
  D1 a value that is not finite counts as 1e30, above every value a search compares it with.
  D2 a side is cut at most DIRECT_LEVELS times: a float32 centre cannot show a finer cut.
  D3 ties go to the smaller index (rectangles, sides, points)."""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf
from optimize.linalg_body import PF, PI, opt_abs, opt_cholesky, opt_cholesky_solve, opt_dot, opt_sqrt
from usermodel.eval import um_value

comptime DIRECT_LEVELS = 14
comptime _FAR = Float32(1.0e30)

# ---- direct's ints
comptime TQ_N = 0
comptime TQ_PLAN = 1
comptime TQ_SLOTS = 2
comptime TQ_MAXFUN = 3
comptime TQ_MAXITER = 4
comptime TQ_BIASED = 5
comptime TQ_LEN = 6
# ---- its floats, then lb (n) and ub (n)
comptime TF_EPS = 0
comptime TF_FMIN = 1      # -inf: not known
comptime TF_FMIN_RTOL = 2
comptime TF_VOL = 3
comptime TF_SIDE = 4
comptime TF_LEN = 5
# ---- its answer: x (n), these words; the codes are scipy's
comptime TI_FUN = 0
comptime TI_NFEV = 1
comptime TI_NIT = 2
comptime TI_CODE = 3
comptime TI_LEN = 4
comptime DIRECT_MAXFUN = 1
comptime DIRECT_MAXITER = 2
comptime DIRECT_FMIN = 3
comptime DIRECT_VOLUME = 4
comptime DIRECT_SIDE = 5
comptime DIRECT_LEVEL = -6


@always_inline
def direct_capacity(n: Int, maxfun: Int) -> Int:
    """The rectangles a search can hold: the last one divided may pass maxfun by its 2 n."""
    return maxfun + 2 * n + 1


@always_inline
def _sizes(n: Int) -> Int:
    return (DIRECT_LEVELS + 1) * n


@always_inline
def direct_scratch(n: Int, slots: Int, maxfun: Int) -> Int:
    """The rectangles (centre n, cuts n, value, size class), the classes (best, value, size, chosen), a point, the new
    values, the thirds, the program's words."""
    return direct_capacity(n, maxfun) * (2 * n + 2) + 4 * _sizes(n) + 4 * n + DIRECT_LEVELS + 2 + 2 * slots


@always_inline
def _class_of(cuts: PF, n: Int, biased: Bool) -> Int:
    """A rectangle's size class, the largest first: k n + p, k the cuts of its longest sides, p the sides cut once more
    (with the bias, k n)."""
    var k = Int(cuts[0])
    for i in range(1, n):  # small-loop(over the sides)
        k = min(k, Int(cuts[i]))
    if biased:
        return k * n
    var p = 0
    for i in range(n):  # small-loop(over the sides)
        if Int(cuts[i]) > k:
            p += 1
    return k * n + p


@always_inline
def _at(plan: PF, scr: PF, c: PF, lo: PF, hi: PF, x: PF, n: Int) -> Float32:
    """The value at a centre (D1); x the point."""
    for i in range(n):  # small-loop(over the variables)
        x[i] = _nd_add(lo[i], _nd_mul(c[i], _nd_sub(hi[i], lo[i])))
    var f = um_value(plan, scr, x)
    return f if opt_abs(f) < _nd_inf() else _FAR


@always_inline
def direct_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The whole search (module note)."""
    var n = Int(q[TQ_N])
    var slots = Int(q[TQ_SLOTS])
    var plan = a + Int(q[TQ_PLAN])
    var lo = a + TF_LEN
    var hi = lo + n
    var maxfun = Int(q[TQ_MAXFUN])
    var maxiter = Int(q[TQ_MAXITER])
    var biased = q[TQ_BIASED] != Int32(0)
    var size = 2 * n + 2
    var classes = _sizes(n)
    var rect = ws
    var best = ws + direct_capacity(n, maxfun) * size
    var least = best + classes
    var radius = least + classes
    var chosen = radius + classes
    var x = chosen + classes
    var up = x + n        # the values at the centre plus and minus a third along each side
    var down = up + n
    var order = down + n
    var third = order + n
    var scr = third + DIRECT_LEVELS + 2
    third[0] = Float32(1)
    for k in range(1, DIRECT_LEVELS + 2):  # small-loop(over the cuts)
        third[k] = _nd_div(third[k - 1], Float32(3))
    for c in range(classes):  # small-loop(over the size classes)
        var k = c // n
        var p = c - k * n
        if biased:
            radius[c] = _nd_mul(Float32(0.5), third[k])
        else:
            var sides = _nd_add(Float32(n - p), _nd_div(Float32(p), Float32(9)))
            radius[c] = _nd_mul(_nd_mul(Float32(0.5), third[k]), opt_sqrt(sides))
    for i in range(n):  # small-loop(over the variables)
        rect[i] = Float32(0.5)
        rect[n + i] = Float32(0)
    rect[2 * n] = _at(plan, scr, rect, lo, hi, x, n)
    rect[2 * n + 1] = Float32(0)
    var count = 1
    var nfev = 1
    var top = 0           # the best rectangle
    var f_top = rect[2 * n]
    var it = 0
    var code = DIRECT_MAXITER
    var known = a[TF_FMIN]
    while it < maxiter:  # small-loop(over the iterations: a setting)
        if nfev >= maxfun:
            code = DIRECT_MAXFUN
            break
        it += 1
        for c in range(classes):  # small-loop(over the size classes)
            best[c] = Float32(-1)
            chosen[c] = Float32(0)
        for r in range(count):  # small-loop(over the rectangles)
            var c = Int(rect[r * size + 2 * n + 1])
            if best[c] < Float32(0) or rect[r * size + 2 * n] < least[c]:
                best[c] = Float32(r)
                least[c] = rect[r * size + 2 * n]
        var wanted = _nd_sub(f_top, _nd_mul(a[TF_EPS], opt_abs(f_top)))
        for c in range(classes):  # small-loop(over the size classes)
            if best[c] < Float32(0):
                continue
            var low = Float32(0)
            var high = _nd_inf()
            for e in range(classes):  # small-loop(over the other classes)
                if e == c or best[e] < Float32(0) or radius[e] == radius[c]:
                    continue
                var slope = _nd_div(_nd_sub(least[c], least[e]), _nd_sub(radius[c], radius[e]))
                if radius[e] < radius[c]:
                    low = slope if slope > low else low
                else:
                    high = slope if slope < high else high
            if not (high > Float32(0)) or low > high:
                continue
            if high < _nd_inf() and not (_nd_sub(least[c], _nd_mul(high, radius[c])) <= wanted):
                continue
            chosen[c] = Float32(1)
        var before = count
        var divided = False
        for r in range(before):  # small-loop(over the rectangles of this iteration's start)
            var me = rect + r * size
            var c = Int(me[2 * n + 1])
            if chosen[c] == Float32(0):
                continue
            if (Int(best[c]) != r) if biased else (me[2 * n] != least[c]):
                continue
            if nfev >= maxfun:
                break
            var cuts = me + n
            var k = Int(cuts[0])
            for i in range(1, n):  # small-loop(over the sides)
                k = min(k, Int(cuts[i]))
            if k >= DIRECT_LEVELS:
                continue  # D2
            divided = True
            var held = 0
            for i in range(n):  # small-loop(over the longest sides)
                if Int(cuts[i]) != k:
                    continue
                for side in range(2):  # small-loop(the two new centres)
                    var child = rect + count * size
                    for j in range(n):  # small-loop(over the variables)
                        child[j] = me[j]
                    child[i] = _nd_add(me[i], third[k + 1]) if side == 0 else _nd_sub(me[i], third[k + 1])
                    var f = _at(plan, scr, child, lo, hi, x, n)
                    child[2 * n] = f
                    nfev += 1
                    if f < f_top:
                        f_top = f
                        top = count
                    if side == 0:
                        up[held] = f
                    else:
                        down[held] = f
                    count += 1
                order[held] = Float32(i)
                held += 1
            # the sides in the order of their better value; each cut is shared by the sides cut after it
            var first = count - 2 * held
            for _ in range(held):  # small-loop(over the longest sides)
                var pick = -1
                var value = Float32(0)
                for h in range(held):  # small-loop(over the longest sides)
                    if order[h] < Float32(0):
                        continue
                    var w = up[h] if up[h] < down[h] else down[h]
                    if pick < 0 or w < value:
                        pick = h
                        value = w
                var i = Int(order[pick])
                order[pick] = Float32(-1)
                cuts[i] = Float32(k + 1)
                for side in range(2):  # small-loop(the two new rectangles)
                    var child = rect + (first + 2 * pick + side) * size
                    for j in range(n):  # small-loop(over the sides)
                        child[n + j] = cuts[j]
                    child[2 * n + 1] = Float32(_class_of(cuts, n, biased))
            me[2 * n + 1] = Float32(_class_of(cuts, n, biased))
        var mine = rect + top * size
        if known > -_nd_inf():
            var span = opt_abs(known) if known != Float32(0) else Float32(1)
            if _nd_div(_nd_sub(f_top, known), span) <= a[TF_FMIN_RTOL]:
                code = DIRECT_FMIN
                break
        var volume = Float32(1)
        for i in range(n):  # small-loop(over the sides)
            volume = _nd_mul(volume, third[Int(mine[n + i])])
        if volume <= a[TF_VOL]:
            code = DIRECT_VOLUME
            break
        if radius[Int(mine[2 * n + 1])] <= a[TF_SIDE]:
            code = DIRECT_SIDE
            break
        if not divided:
            code = DIRECT_LEVEL
            break
    _ = _at(plan, scr, rect + top * size, lo, hi, s, n)
    var info = s + n
    info[TI_FUN] = f_top
    info[TI_NFEV] = Float32(nfev)
    info[TI_NIT] = Float32(it)
    info[TI_CODE] = Float32(code)


# ---------------------------------------------------------------- shgo's pool

# ---- its ints; the bounds, lb (n) then ub (n), are the first words of `a`
comptime PQ_N = 0
comptime PQ_PLAN = 1
comptime PQ_SLOTS = 2
comptime PQ_POINTS = 3     # the points sampled so far
comptime PQ_ROOM = 4       # the points `s` has room for
comptime PQ_LEN = 5
# ---- `s`: the points in the unit cube (room x n), the values (room), the flags (room)

comptime POOL_IN_CONE = Float32(1.0e-3)


@always_inline
def pool_scratch(n: Int, slots: Int, points: Int) -> Int:
    """The images and the cone's generators (points x n each), the cone test's words, or a point's evaluation."""
    return 2 * points * n + 5 * n + n * n + 4 + n + 2 * slots


@always_inline
def pool_value_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The value at sampled point t."""
    var n = Int(q[PQ_N])
    var p = s + t * n
    s[Int(q[PQ_ROOM]) * n + t] = _at(a + Int(q[PQ_PLAN]), ws + n, p, a, a + n, ws, n)


@always_inline
def _outside_cone(D: PF, count: Int, skip: Int, b: PF, n: Int, own: PF) -> Bool:
    """Whether the unit vector b is farther than POOL_IN_CONE from the cone of the unit vectors D (row `skip` and rows of
    zeros left out). own: the passive rows and their weights (2 x (n + 1)), two n-vectors and an n x n matrix."""
    var held = own
    var x = own + n + 1
    var r = x + n + 1
    var z = r + n
    var G = z + n
    var size = 0
    for j in range(n):  # small-loop(over the variables)
        r[j] = b[j]
    for _ in range(4 * n + 8):  # small-loop(over the rows that enter)
        if opt_dot(r, r, n) <= _nd_mul(POOL_IN_CONE, POOL_IN_CONE):
            return False
        if size >= n:
            return True
        var pick = -1
        var most = Float32(1.0e-6)
        for i in range(count):  # native data loop (over the generators)
            if i == skip:
                continue
            var w = opt_dot(D + i * n, r, n)
            if w > most:
                most = w
                pick = i
        if pick < 0:
            return True
        for k in range(size):  # small-loop(over the passive rows: a row that enters twice has no further to go)
            if Int(held[k]) == pick:
                return True
        held[size] = Float32(pick)
        x[size] = Float32(0)
        size += 1
        while size > 0:  # small-loop(over the rows that leave)
            for i in range(size):  # small-loop(the passive rows' normal equations)
                var di = D + Int(held[i]) * n
                for k in range(i + 1):  # small-loop(one row)
                    G[i * size + k] = opt_dot(di, D + Int(held[k]) * n, n)
                    G[k * size + i] = G[i * size + k]
                z[i] = opt_dot(di, b, n)
            if not opt_cholesky(G, size):
                return True  # dependent rows: no closer point
            opt_cholesky_solve(G, size, z)
            var worst = Float32(1)
            var stays = True
            for i in range(size):  # small-loop(over the passive rows)
                if not (z[i] > Float32(0)):
                    stays = False
                    var reach = _nd_div(x[i], _nd_sub(x[i], z[i]))
                    worst = reach if reach < worst else worst
            if stays:
                for i in range(size):  # small-loop(over the passive rows)
                    x[i] = z[i]
                break
            var kept = 0
            for i in range(size):  # small-loop(over the passive rows)
                var v = _nd_add(x[i], _nd_mul(worst, _nd_sub(z[i], x[i])))
                if v > Float32(0) and (z[i] > Float32(0) or _nd_div(x[i], _nd_sub(x[i], z[i])) > worst):
                    x[kept] = v
                    held[kept] = held[i]
                    kept += 1
            size = kept
        for j in range(n):  # small-loop(over the variables)
            var acc = b[j]
            for i in range(size):  # small-loop(over the passive rows)
                acc = _nd_sub(acc, _nd_mul(x[i], D[Int(held[i]) * n + j]))
            r[j] = acc
    return True


@always_inline
def pool_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The flag of sampled point t: 1 when its value is less than every neighbour's."""
    var n = Int(q[PQ_N])
    var count = Int(q[PQ_POINTS])
    var room = Int(q[PQ_ROOM])
    var p = s + t * n
    var f = s + room * n
    var flag = f + room + t
    var Y = ws
    var D = ws + count * n
    var b = D + count * n
    var own = b + n
    flag[0] = Float32(0)
    if not (f[t] < _FAR):
        return
    for i in range(count):  # native data loop (over the sampled points: their images)
        var y = Y + i * n
        var dd = Float32(0)
        for j in range(n):  # small-loop(over the variables)
            y[j] = _nd_sub(s[i * n + j], p[j])
            dd = _nd_add(dd, _nd_mul(y[j], y[j]))
        for j in range(n):  # small-loop(over the variables)
            y[j] = _nd_div(y[j], dd) if dd > Float32(0) else Float32(0)
    for c in range(count):  # native data loop (over the points that are not above it)
        if c == t or f[c] > f[t]:
            continue
        var image = Y + c * n
        var size = opt_sqrt(opt_dot(image, image, n))
        if not (size > Float32(0)):
            continue  # the same point
        for j in range(n):  # small-loop(over the variables)
            b[j] = _nd_div(image[j], size)
        for i in range(count):  # native data loop (over the sampled points: the cone's generators)
            var y = Y + i * n
            var d = D + i * n
            var own_size = opt_dot(y, y, n)
            for j in range(n):  # small-loop(over the variables)
                d[j] = _nd_sub(y[j], image[j]) if own_size > Float32(0) else Float32(0)
            var length = opt_sqrt(opt_dot(d, d, n))
            for j in range(n):  # small-loop(over the variables)
                d[j] = _nd_div(d[j], length) if length > Float32(0) else Float32(0)
        if _outside_cone(D, count, c, b, n, own):
            return  # a neighbour that is not above it
    flag[0] = Float32(1)
