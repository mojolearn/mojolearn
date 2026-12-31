# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.optimize's `direct` and the minimizer pool of its `shgo` (lane w750, 2026-12-23), one body per unit on both
columns (optimize/search_cells.mojo). Float32. The function is a program (usermodel/eval.mojo).

`direct_*_unit`, DIRECT (Jones, Perttunen and Stuckman 1993), or Gablonsky and Kelley's locally biased form, as scipy's
library runs them: the unit cube is cut in thirds; in every iteration the rectangles that some rate of change K > 0 makes
the most promising (the lower right hull of the least value per size, with the eps test) are divided along their longest
sides, the side of the best new value first. The size of a rectangle whose longest sides are 3^-k, p of its n sides
longer cut once more, is half its diagonal, and with locally_biased half its longest side, one rectangle a size.

ONE ITERATION is eight launches and one read of a few words: scan (a chunk of the rectangles: the best of each size),
choose (one unit: the hull), mark (a chunk: its rectangles to divide), plan (one unit: their order and places, scipy's
soft limit maxfun; its words say how many units follow), place (a divided rectangle: its new centres), value (a new
centre: EVERY EVALUATION OF AN ITERATION IN ONE LAUNCH), split (a divided rectangle: its cuts), end (one unit: the tests).
A launch after the code is set does nothing. The chunks are DE_CHUNKS whatever the device.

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
from optimize.evolve_body import DE_CHUNKS, _chunk
from optimize.linalg_body import PF, PI, opt_abs, opt_cholesky, opt_cholesky_solve, opt_dot, opt_sqrt
from usermodel.eval import um_outputs, um_value

comptime DIRECT_LEVELS = 14
comptime _FAR = Float32(1.0e30)

# ---- direct's ints
comptime TQ_N = 0
comptime TQ_PLAN = 1
comptime TQ_MAXFUN = 2
comptime TQ_BIASED = 3
comptime TQ_LEN = 4
# ---- its floats, then lb (n) and ub (n)
comptime TF_EPS = 0
comptime TF_FMIN = 1      # -inf: not known
comptime TF_FMIN_RTOL = 2
comptime TF_VOL = 3
comptime TF_SIDE = 4
comptime TF_LEN = 5
# ---- the state `s`: the answer x (n), these words, then the parts of the search; the codes are scipy's (0: going on)
comptime TI_FUN = 0
comptime TI_NFEV = 1
comptime TI_NIT = 2
comptime TI_CODE = 3
comptime TI_DIVIDED = 4   # this iteration's divided rectangles and new ones
comptime TI_NEW = 5
comptime TI_COUNT = 6     # the rectangles
comptime TI_TOP = 7       # the best one
comptime TI_LEN = 8
# ---- a divided rectangle's line: its index, the cuts of its longest sides, its first new one, the best new one, its value
comptime TP_RECT = 0
comptime TP_CUTS = 1
comptime TP_FIRST = 2
comptime TP_TOP = 3
comptime TP_VALUE = 4
comptime TP_LEN = 5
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


# ---- where the parts of `s` start
@always_inline
def _tables(n: Int) -> Int:
    """The chunks' tables: the best rectangle and the least value of every class."""
    return n + TI_LEN


@always_inline
def _merged(n: Int) -> Int:
    """The same of all chunks, and the chosen classes."""
    return _tables(n) + 2 * DE_CHUNKS * _sizes(n)


@always_inline
def _counts(n: Int) -> Int:
    """The rectangles each chunk marked."""
    return _merged(n) + 3 * _sizes(n)


@always_inline
def _rectangles(n: Int) -> Int:
    """The rectangles: centre (n), cuts (n), value, size class."""
    return _counts(n) + DE_CHUNKS


@always_inline
def _marks(n: Int, maxfun: Int) -> Int:
    """The rectangles marked, a word a rectangle."""
    return _rectangles(n) + direct_capacity(n, maxfun) * (2 * n + 2)


@always_inline
def _plans(n: Int, maxfun: Int) -> Int:
    """The rectangles divided, TP_LEN words each."""
    return _marks(n, maxfun) + direct_capacity(n, maxfun)


@always_inline
def direct_state(n: Int, maxfun: Int) -> Int:
    """The words of `s`."""
    return _plans(n, maxfun) + direct_capacity(n, maxfun) * TP_LEN


@always_inline
def direct_scratch(n: Int, slots: Int) -> Int:
    """The most words a unit needs: a point and the program's, or the classes' sizes."""
    return max(n + 2 * slots, _sizes(n))


@always_inline
def _class_of(cuts: PF, n: Int, biased: Bool) -> Int:
    """A rectangle's size class, the largest first: k n + p, k the cuts of its longest sides, p the sides cut once more
    (with the bias, k n)."""
    var k = Int(cuts[unsafe_offset=0])
    for i in range(1, n):  # small-loop(over the sides)
        k = min(k, Int(cuts[unsafe_offset=i]))
    if biased:
        return k * n
    var p = 0
    for i in range(n):  # small-loop(over the sides)
        if Int(cuts[unsafe_offset=i]) > k:
            p += 1
    return k * n + p


@always_inline
def _place(c: PF, lo: PF, hi: PF, x: PF, n: Int):
    """The point x of the box at c in the unit cube."""
    for i in range(n):  # small-loop(over the variables)
        x[unsafe_offset=i] = _nd_add(lo[unsafe_offset=i], _nd_mul(c[unsafe_offset=i], _nd_sub(hi[unsafe_offset=i], lo[unsafe_offset=i])))


@always_inline
def _at(plan: PF, scr: PF, c: PF, lo: PF, hi: PF, x: PF, n: Int) -> Float32:
    """The value at a centre (D1); x the point. (Of a program that calls the library: optimize/many_asked_cells.mojo.)"""
    _place(c, lo, hi, x, n)
    return direct_worth(um_value(plan, scr, x))


@always_inline
def direct_worth(f: Float32) -> Float32:
    """D1."""
    return f if opt_abs(f) < _nd_inf() else _FAR


@always_inline
def _third(k: Int) -> Float32:
    """3^-k, by k divisions."""
    var v = Float32(1)
    for _ in range(k):  # small-loop(over the cuts, at most DIRECT_LEVELS + 1)
        v = _nd_div(v, Float32(3))
    return v


@always_inline
def _radius(c: Int, n: Int, biased: Bool) -> Float32:
    """The size of a rectangle of class c (module note)."""
    var k = c // n
    var p = c - k * n
    var half = _nd_mul(Float32(0.5), _third(k))
    if biased:
        return half
    return _nd_mul(half, opt_sqrt(_nd_add(Float32(n - p), _nd_div(Float32(p), Float32(9)))))


@always_inline
def direct_open_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The whole box, one rectangle, and the value at its centre."""
    var n = Int(q[unsafe_offset=TQ_N])
    direct_box(s, n)
    direct_opened(s, n, _at(a.unsafe_offset(Int(q[unsafe_offset=TQ_PLAN])), ws.unsafe_offset(n), s.unsafe_offset(_rectangles(n)), a.unsafe_offset(TF_LEN), a.unsafe_offset(TF_LEN).unsafe_offset(n), ws, n))


@always_inline
def direct_box(s: PF, n: Int):
    """The whole box: its centre, no side cut."""
    var rect = s.unsafe_offset(_rectangles(n))
    for i in range(n):  # small-loop(over the variables)
        rect[unsafe_offset=i] = Float32(0.5)
        rect[unsafe_offset=n + i] = Float32(0)


@always_inline
def direct_opened(s: PF, n: Int, f: Float32):
    """The search's first words, f the value at the centre of the whole box."""
    var rect = s.unsafe_offset(_rectangles(n))
    rect[unsafe_offset=2 * n] = f
    rect[unsafe_offset=2 * n + 1] = Float32(0)
    var info = s.unsafe_offset(n)
    info[unsafe_offset=TI_FUN] = f
    info[unsafe_offset=TI_NFEV] = Float32(1)
    info[unsafe_offset=TI_NIT] = Float32(0)
    info[unsafe_offset=TI_CODE] = Float32(0)
    info[unsafe_offset=TI_COUNT] = Float32(1)
    info[unsafe_offset=TI_TOP] = Float32(0)


@always_inline
def direct_scan_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Chunk t of the rectangles: the first of least value in each size class."""
    var n = Int(q[unsafe_offset=TQ_N])
    var info = s.unsafe_offset(n)
    if info[unsafe_offset=TI_CODE] != Float32(0):
        return
    var size = 2 * n + 2
    var classes = _sizes(n)
    var rect = s.unsafe_offset(_rectangles(n))
    var best = s.unsafe_offset(_tables(n)).unsafe_offset(2 * t * classes)
    var least = best.unsafe_offset(classes)
    for c in range(classes):  # small-loop(over the size classes)
        best[unsafe_offset=c] = Float32(-1)
    var first = 0
    var last = 0
    _chunk(t, Int(info[unsafe_offset=TI_COUNT]), first, last)
    for r in range(first, last):  # native data loop (one chunk's rectangles)
        var me = rect.unsafe_offset(r * size)
        var c = Int(me[unsafe_offset=2 * n + 1])
        if best[unsafe_offset=c] < Float32(0) or me[unsafe_offset=2 * n] < least[unsafe_offset=c]:
            best[unsafe_offset=c] = Float32(r)
            least[unsafe_offset=c] = me[unsafe_offset=2 * n]


@always_inline
def direct_choose_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """An iteration opens: the chunks put together, and the classes on the lower right hull that pass the eps test."""
    var n = Int(q[unsafe_offset=TQ_N])
    var info = s.unsafe_offset(n)
    if info[unsafe_offset=TI_CODE] != Float32(0):
        return
    if Int(info[unsafe_offset=TI_NFEV]) >= Int(q[unsafe_offset=TQ_MAXFUN]):
        info[unsafe_offset=TI_CODE] = Float32(DIRECT_MAXFUN)
        return
    info[unsafe_offset=TI_NIT] = info[unsafe_offset=TI_NIT] + Float32(1)
    var biased = q[unsafe_offset=TQ_BIASED] != Int32(0)
    var classes = _sizes(n)
    var best = s.unsafe_offset(_merged(n))
    var least = best.unsafe_offset(classes)
    var chosen = least.unsafe_offset(classes)
    var radius = ws
    for c in range(classes):  # small-loop(over the size classes)
        best[unsafe_offset=c] = Float32(-1)
        chosen[unsafe_offset=c] = Float32(0)
        radius[unsafe_offset=c] = _radius(c, n, biased)
    for part in range(DE_CHUNKS):  # small-loop(the chunks, in order)
        var b = s.unsafe_offset(_tables(n)).unsafe_offset(2 * part * classes)
        for c in range(classes):  # small-loop(over the size classes)
            if b[unsafe_offset=c] >= Float32(0) and (best[unsafe_offset=c] < Float32(0) or b[unsafe_offset=classes + c] < least[unsafe_offset=c]):
                best[unsafe_offset=c] = b[unsafe_offset=c]
                least[unsafe_offset=c] = b[unsafe_offset=classes + c]
    var wanted = _nd_sub(info[unsafe_offset=TI_FUN], _nd_mul(a[unsafe_offset=TF_EPS], opt_abs(info[unsafe_offset=TI_FUN])))
    for c in range(classes):  # small-loop(over the size classes)
        if best[unsafe_offset=c] < Float32(0):
            continue
        var low = Float32(0)
        var high = _nd_inf()
        for e in range(classes):  # small-loop(over the other classes)
            if e == c or best[unsafe_offset=e] < Float32(0) or radius[unsafe_offset=e] == radius[unsafe_offset=c]:
                continue
            var slope = _nd_div(_nd_sub(least[unsafe_offset=c], least[unsafe_offset=e]), _nd_sub(radius[unsafe_offset=c], radius[unsafe_offset=e]))
            if radius[unsafe_offset=e] < radius[unsafe_offset=c]:
                low = slope if slope > low else low
            else:
                high = slope if slope < high else high
        if not (high > Float32(0)) or low > high:
            continue
        if high < _nd_inf() and not (_nd_sub(least[unsafe_offset=c], _nd_mul(high, radius[unsafe_offset=c])) <= wanted):
            continue
        chosen[unsafe_offset=c] = Float32(1)


@always_inline
def direct_mark_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Chunk t's rectangles to divide, in order, at the chunk's own place in the list: of a chosen class the best one
    (locally biased), or every one with the least value."""
    var n = Int(q[unsafe_offset=TQ_N])
    var info = s.unsafe_offset(n)
    if info[unsafe_offset=TI_CODE] != Float32(0):
        return
    var size = 2 * n + 2
    var classes = _sizes(n)
    var biased = q[unsafe_offset=TQ_BIASED] != Int32(0)
    var rect = s.unsafe_offset(_rectangles(n))
    var best = s.unsafe_offset(_merged(n))
    var least = best.unsafe_offset(classes)
    var chosen = least.unsafe_offset(classes)
    var marked = s.unsafe_offset(_marks(n, Int(q[unsafe_offset=TQ_MAXFUN])))
    var first = 0
    var last = 0
    _chunk(t, Int(info[unsafe_offset=TI_COUNT]), first, last)
    var held = 0
    for r in range(first, last):  # native data loop (one chunk's rectangles)
        var me = rect.unsafe_offset(r * size)
        var c = Int(me[unsafe_offset=2 * n + 1])
        if chosen[unsafe_offset=c] == Float32(0):
            continue
        if (Int(best[unsafe_offset=c]) != r) if biased else (me[unsafe_offset=2 * n] != least[unsafe_offset=c]):
            continue
        marked[unsafe_offset=first + held] = Float32(r)
        held += 1
    s[unsafe_offset=_counts(n) + t] = Float32(held)


@always_inline
def direct_plan_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The marked rectangles in order while evaluations are left: each one's cuts and where its new rectangles go."""
    var n = Int(q[unsafe_offset=TQ_N])
    var info = s.unsafe_offset(n)
    if info[unsafe_offset=TI_CODE] != Float32(0):
        return
    var size = 2 * n + 2
    var maxfun = Int(q[unsafe_offset=TQ_MAXFUN])
    var rect = s.unsafe_offset(_rectangles(n))
    var marked = s.unsafe_offset(_marks(n, maxfun))
    var plan = s.unsafe_offset(_plans(n, maxfun))
    var count = Int(info[unsafe_offset=TI_COUNT])
    var room = maxfun - Int(info[unsafe_offset=TI_NFEV])  # a division starts while an evaluation is left
    var divided = 0
    var made = 0
    for part in range(DE_CHUNKS):  # small-loop(the chunks, in order)
        var first = 0
        var last = 0
        _chunk(part, count, first, last)
        for h in range(Int(s[unsafe_offset=_counts(n) + part])):  # small-loop(over a chunk's marked rectangles)
            if made >= room:
                break
            var r = Int(marked[unsafe_offset=first + h])
            var cuts = rect.unsafe_offset(r * size).unsafe_offset(n)
            var k = Int(cuts[unsafe_offset=0])
            for i in range(1, n):  # small-loop(over the sides)
                k = min(k, Int(cuts[unsafe_offset=i]))
            if k >= DIRECT_LEVELS:
                continue  # D2
            var longest = 0
            for i in range(n):  # small-loop(over the sides)
                longest += 1 if Int(cuts[unsafe_offset=i]) == k else 0
            var line = plan.unsafe_offset(divided * TP_LEN)
            line[unsafe_offset=TP_RECT] = Float32(r)
            line[unsafe_offset=TP_CUTS] = Float32(k)
            line[unsafe_offset=TP_FIRST] = Float32(count + made)
            made += 2 * longest
            divided += 1
    info[unsafe_offset=TI_DIVIDED] = Float32(divided)
    info[unsafe_offset=TI_NEW] = Float32(made)


@always_inline
def direct_place_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The new centres of divided rectangle t: a third along each of its longest sides, both ways."""
    var n = Int(q[unsafe_offset=TQ_N])
    var size = 2 * n + 2
    var rect = s.unsafe_offset(_rectangles(n))
    var line = s.unsafe_offset(_plans(n, Int(q[unsafe_offset=TQ_MAXFUN]))).unsafe_offset(t * TP_LEN)
    var me = rect.unsafe_offset(Int(line[unsafe_offset=TP_RECT]) * size)
    var k = Int(line[unsafe_offset=TP_CUTS])
    var third = _third(k + 1)
    var child = rect.unsafe_offset(Int(line[unsafe_offset=TP_FIRST]) * size)
    for i in range(n):  # small-loop(over the longest sides)
        if Int(me[unsafe_offset=n + i]) != k:
            continue
        for side in range(2):  # small-loop(the two new centres)
            for j in range(n):  # small-loop(over the variables)
                child[unsafe_offset=j] = me[unsafe_offset=j]
            child[unsafe_offset=i] = _nd_add(me[unsafe_offset=i], third) if side == 0 else _nd_sub(me[unsafe_offset=i], third)
            child = child.unsafe_offset(size)


@always_inline
def direct_child(s: PF, n: Int, t: Int) -> PF:
    """New rectangle t of the iteration."""
    return s.unsafe_offset(_rectangles(n)).unsafe_offset((Int(s[unsafe_offset=n + TI_COUNT]) + t) * (2 * n + 2))


@always_inline
def direct_value_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The value at new centre t: all of an iteration's in one launch."""
    var n = Int(q[unsafe_offset=TQ_N])
    var child = direct_child(s, n, t)
    child[unsafe_offset=2 * n] = _at(a.unsafe_offset(Int(q[unsafe_offset=TQ_PLAN])), ws.unsafe_offset(n), child, a.unsafe_offset(TF_LEN), a.unsafe_offset(TF_LEN).unsafe_offset(n), ws, n)


@always_inline
def direct_split_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Divided rectangle t: its longest sides cut in the order of their better value, each cut shared by the sides cut
    after it; and the best of its new rectangles."""
    var n = Int(q[unsafe_offset=TQ_N])
    var size = 2 * n + 2
    var biased = q[unsafe_offset=TQ_BIASED] != Int32(0)
    var rect = s.unsafe_offset(_rectangles(n))
    var line = s.unsafe_offset(_plans(n, Int(q[unsafe_offset=TQ_MAXFUN]))).unsafe_offset(t * TP_LEN)
    var me = rect.unsafe_offset(Int(line[unsafe_offset=TP_RECT]) * size)
    var cuts = me.unsafe_offset(n)
    var k = Int(line[unsafe_offset=TP_CUTS])
    var first = Int(line[unsafe_offset=TP_FIRST])
    var better = ws       # the better of a side's two values
    var order = ws.unsafe_offset(n)    # the sides, -1 once cut
    var held = 0
    var top = first
    var f_top = rect[unsafe_offset=first * size + 2 * n]
    for i in range(n):  # small-loop(over the longest sides)
        if Int(cuts[unsafe_offset=i]) != k:
            continue
        for side in range(2):  # small-loop(the two new rectangles)
            var f = rect[unsafe_offset=(first + 2 * held + side) * size + 2 * n]
            if side == 0 or f < better[unsafe_offset=held]:
                better[unsafe_offset=held] = f
            if f < f_top:
                f_top = f
                top = first + 2 * held + side
        order[unsafe_offset=held] = Float32(i)
        held += 1
    line[unsafe_offset=TP_TOP] = Float32(top)
    line[unsafe_offset=TP_VALUE] = f_top
    for _ in range(held):  # small-loop(over the longest sides)
        var pick = -1
        for h in range(held):  # small-loop(over the longest sides)
            if order[unsafe_offset=h] >= Float32(0) and (pick < 0 or better[unsafe_offset=h] < better[unsafe_offset=pick]):
                pick = h
        cuts[unsafe_offset=Int(order[unsafe_offset=pick])] = Float32(k + 1)
        order[unsafe_offset=pick] = Float32(-1)
        for side in range(2):  # small-loop(the two new rectangles)
            var child = rect.unsafe_offset((first + 2 * pick + side) * size)
            for j in range(n):  # small-loop(over the sides)
                child[unsafe_offset=n + j] = cuts[unsafe_offset=j]
            child[unsafe_offset=2 * n + 1] = Float32(_class_of(cuts, n, biased))
    me[unsafe_offset=2 * n + 1] = Float32(_class_of(cuts, n, biased))


@always_inline
def direct_end_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """An iteration closes: the counts, the best rectangle and scipy's four tests of it."""
    var n = Int(q[unsafe_offset=TQ_N])
    var info = s.unsafe_offset(n)
    if info[unsafe_offset=TI_CODE] != Float32(0):
        return
    var plan = s.unsafe_offset(_plans(n, Int(q[unsafe_offset=TQ_MAXFUN])))
    var divided = Int(info[unsafe_offset=TI_DIVIDED])
    info[unsafe_offset=TI_COUNT] = info[unsafe_offset=TI_COUNT] + info[unsafe_offset=TI_NEW]
    info[unsafe_offset=TI_NFEV] = info[unsafe_offset=TI_NFEV] + info[unsafe_offset=TI_NEW]
    for d in range(divided):  # native data loop (over the divided rectangles, in order)
        var line = plan.unsafe_offset(d * TP_LEN)
        if line[unsafe_offset=TP_VALUE] < info[unsafe_offset=TI_FUN]:
            info[unsafe_offset=TI_FUN] = line[unsafe_offset=TP_VALUE]
            info[unsafe_offset=TI_TOP] = line[unsafe_offset=TP_TOP]
    var mine = s.unsafe_offset(_rectangles(n)).unsafe_offset(Int(info[unsafe_offset=TI_TOP]) * (2 * n + 2))
    var known = a[unsafe_offset=TF_FMIN]
    if known > -_nd_inf():
        var span = opt_abs(known) if known != Float32(0) else Float32(1)
        if _nd_div(_nd_sub(info[unsafe_offset=TI_FUN], known), span) <= a[unsafe_offset=TF_FMIN_RTOL]:
            info[unsafe_offset=TI_CODE] = Float32(DIRECT_FMIN)
            return
    var volume = Float32(1)
    for i in range(n):  # small-loop(over the sides)
        volume = _nd_mul(volume, _third(Int(mine[unsafe_offset=n + i])))
    if volume <= a[unsafe_offset=TF_VOL]:
        info[unsafe_offset=TI_CODE] = Float32(DIRECT_VOLUME)
    elif _radius(Int(mine[unsafe_offset=2 * n + 1]), n, q[unsafe_offset=TQ_BIASED] != Int32(0)) <= a[unsafe_offset=TF_SIDE]:
        info[unsafe_offset=TI_CODE] = Float32(DIRECT_SIDE)
    elif divided == 0:
        info[unsafe_offset=TI_CODE] = Float32(DIRECT_LEVEL)


@always_inline
def direct_close_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The centre of the best rectangle as a point, and the code of a search that maxiter ended."""
    var n = Int(q[unsafe_offset=TQ_N])
    var info = s.unsafe_offset(n)
    var c = s.unsafe_offset(_rectangles(n)).unsafe_offset(Int(info[unsafe_offset=TI_TOP]) * (2 * n + 2))
    _place(c, a.unsafe_offset(TF_LEN), a.unsafe_offset(TF_LEN).unsafe_offset(n), s, n)
    if info[unsafe_offset=TI_CODE] == Float32(0):
        info[unsafe_offset=TI_CODE] = Float32(DIRECT_MAXITER)


# ---------------------------------------------------------------- shgo's pool

# ---- its ints; the bounds, lb (n) then ub (n), are the first words of `a`
comptime PQ_N = 0
comptime PQ_PLAN = 1
comptime PQ_SLOTS = 2
comptime PQ_ROOM = 3       # the points `s` has room for
comptime PQ_RULES = 4      # shgo's constraints (lane w795): their program, how many values it answers (0: none), and
comptime PQ_RULE_COUNT = 5
comptime PQ_SIDES = 6      # what these must lie between, lb then ub
comptime PQ_DROP = 7       # 1: a point the constraints forbid (the one infinite value) leaves the triangulation, as with
#                            scipy's infty_constraints=False; 0: it stays, above every neighbour
comptime PQ_LEN = 8
# ---- `s`: the points in the unit cube (room x n), the values (room), the flags (room), then the round's two words: the
# first point it samples (the ones before keep their values) and the points sampled with it
comptime PS_FIRST = 0
comptime PS_POINTS = 1
comptime PS_LEN = 2

comptime POOL_IN_CONE = Float32(1.0e-3)


@always_inline
def pool_scratch(n: Int, slots: Int, points: Int) -> Int:
    """The images and the cone's generators (points x n each), a word a point, the cone test's words, or a point's
    evaluation."""
    return 2 * points * n + points + 5 * n + n * n + 4 + n + 2 * slots


@always_inline
def pool_value_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The value at the round's new point t."""
    var n = Int(q[unsafe_offset=PQ_N])
    var room = Int(q[unsafe_offset=PQ_ROOM])
    var i = Int(s[unsafe_offset=room * (n + 2) + PS_FIRST]) + t
    var p = s.unsafe_offset(i * n)
    s[unsafe_offset=room * n + i] = _at(a.unsafe_offset(Int(q[unsafe_offset=PQ_PLAN])), ws.unsafe_offset(n), p, a, a.unsafe_offset(n), ws, n)


@always_inline
def pool_rules_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The round's new point t has an infinite value where a constraint forbids it. An equality (lb = ub) forbids none, as
    in scipy: hardly any sampled point would meet it, and the local searches hold it."""
    var n = Int(q[unsafe_offset=PQ_N])
    var room = Int(q[unsafe_offset=PQ_ROOM])
    var i = Int(s[unsafe_offset=room * (n + 2) + PS_FIRST]) + t
    var count = Int(q[unsafe_offset=PQ_RULE_COUNT])
    var v = ws.unsafe_offset(n)
    _place(s.unsafe_offset(i * n), a, a.unsafe_offset(n), ws, n)
    um_outputs(a.unsafe_offset(Int(q[unsafe_offset=PQ_RULES])), v.unsafe_offset(count), ws, v)
    pool_forbid(i, v, a, q, s)


@always_inline
def pool_forbid(i: Int, v: PF, a: PF, q: PI, s: PF):
    """Sampled point i's value made infinite where the constraint's values v there lie outside its limits."""
    var n = Int(q[unsafe_offset=PQ_N])
    var room = Int(q[unsafe_offset=PQ_ROOM])
    var count = Int(q[unsafe_offset=PQ_RULE_COUNT])
    var sides = a.unsafe_offset(Int(q[unsafe_offset=PQ_SIDES]))
    for k in range(count):  # small-loop(over the constraint's values)
        if sides[unsafe_offset=k] != sides[unsafe_offset=count + k] and not (v[unsafe_offset=k] >= sides[unsafe_offset=k] and v[unsafe_offset=k] <= sides[unsafe_offset=count + k]):
            s[unsafe_offset=room * n + i] = _nd_inf()
            return


@always_inline
def _outside_cone(D: PF, count: Int, skip: Int, b: PF, n: Int, own: PF) -> Bool:
    """Whether the unit vector b is farther than POOL_IN_CONE from the cone of the unit vectors D (row `skip` and rows of
    zeros left out). own: the passive rows and their weights (2 x (n + 1)), two n-vectors and an n x n matrix."""
    var held = own
    var x = own.unsafe_offset(n).unsafe_offset(1)
    var r = x.unsafe_offset(n).unsafe_offset(1)
    var z = r.unsafe_offset(n)
    var G = z.unsafe_offset(n)
    var size = 0
    for j in range(n):  # small-loop(over the variables)
        r[unsafe_offset=j] = b[unsafe_offset=j]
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
            var w = opt_dot(D.unsafe_offset(i * n), r, n)
            if w > most:
                most = w
                pick = i
        if pick < 0:
            return True
        for k in range(size):  # small-loop(over the passive rows: a row that enters twice has no further to go)
            if Int(held[unsafe_offset=k]) == pick:
                return True
        held[unsafe_offset=size] = Float32(pick)
        x[unsafe_offset=size] = Float32(0)
        size += 1
        while size > 0:  # small-loop(over the rows that leave)
            for i in range(size):  # small-loop(the passive rows' normal equations)
                var di = D.unsafe_offset(Int(held[unsafe_offset=i]) * n)
                for k in range(i + 1):  # small-loop(one row)
                    G[unsafe_offset=i * size + k] = opt_dot(di, D.unsafe_offset(Int(held[unsafe_offset=k]) * n), n)
                    G[unsafe_offset=k * size + i] = G[unsafe_offset=i * size + k]
                z[unsafe_offset=i] = opt_dot(di, b, n)
            if not opt_cholesky(G, size):
                return True  # dependent rows: no closer point
            opt_cholesky_solve(G, size, z)
            var worst = Float32(1)
            var stays = True
            for i in range(size):  # small-loop(over the passive rows)
                if not (z[unsafe_offset=i] > Float32(0)):
                    stays = False
                    var reach = _nd_div(x[unsafe_offset=i], _nd_sub(x[unsafe_offset=i], z[unsafe_offset=i]))
                    worst = reach if reach < worst else worst
            if stays:
                for i in range(size):  # small-loop(over the passive rows)
                    x[unsafe_offset=i] = z[unsafe_offset=i]
                break
            var kept = 0
            for i in range(size):  # small-loop(over the passive rows)
                var v = _nd_add(x[unsafe_offset=i], _nd_mul(worst, _nd_sub(z[unsafe_offset=i], x[unsafe_offset=i])))
                if v > Float32(0) and (z[unsafe_offset=i] > Float32(0) or _nd_div(x[unsafe_offset=i], _nd_sub(x[unsafe_offset=i], z[unsafe_offset=i])) > worst):
                    x[unsafe_offset=kept] = v
                    held[unsafe_offset=kept] = held[unsafe_offset=i]
                    kept += 1
            size = kept
        for j in range(n):  # small-loop(over the variables)
            var acc = b[unsafe_offset=j]
            for i in range(size):  # small-loop(over the passive rows)
                acc = _nd_sub(acc, _nd_mul(x[unsafe_offset=i], D[unsafe_offset=Int(held[unsafe_offset=i]) * n + j]))
            r[unsafe_offset=j] = acc
    return True


@always_inline
def pool_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The flag of sampled point t: 1 when its value is less than every neighbour's."""
    var n = Int(q[unsafe_offset=PQ_N])
    var room = Int(q[unsafe_offset=PQ_ROOM])
    var count = Int(s[unsafe_offset=room * (n + 2) + PS_POINTS])
    var p = s.unsafe_offset(t * n)
    var f = s.unsafe_offset(room * n)
    var flag = f.unsafe_offset(room).unsafe_offset(t)
    var Y = ws
    var D = ws.unsafe_offset(count * n)
    var there = D.unsafe_offset(count * n)  # 0 for a point at p itself, whose image is no point
    var b = there.unsafe_offset(count)
    var own = b.unsafe_offset(n)
    flag[unsafe_offset=0] = Float32(0)
    if not (f[unsafe_offset=t] < _FAR):
        return
    for i in range(count):  # native data loop (over the sampled points: their images)
        var y = Y.unsafe_offset(i * n)
        var dd = Float32(0)
        for j in range(n):  # small-loop(over the variables)
            y[unsafe_offset=j] = _nd_sub(s[unsafe_offset=i * n + j], p[unsafe_offset=j])
            dd = _nd_add(dd, _nd_mul(y[unsafe_offset=j], y[unsafe_offset=j]))
        for j in range(n):  # small-loop(over the variables)
            y[unsafe_offset=j] = _nd_div(y[unsafe_offset=j], dd) if dd > Float32(0) else Float32(0)
        there[unsafe_offset=i] = opt_dot(y, y, n)
    if Int(q[unsafe_offset=PQ_DROP]) != 0:
        for i in range(count):  # native data loop (over the sampled points: a forbidden one is no point)
            if f[unsafe_offset=i] == _nd_inf():
                there[unsafe_offset=i] = Float32(0)
    for c in range(count):  # native data loop (over the points that are not above it)
        if c == t or f[unsafe_offset=c] > f[unsafe_offset=t]:
            continue
        var image = Y.unsafe_offset(c * n)
        var size = opt_sqrt(there[unsafe_offset=c])
        if not (size > Float32(0)):
            continue  # the same point
        for j in range(n):  # small-loop(over the variables)
            b[unsafe_offset=j] = _nd_div(image[unsafe_offset=j], size)
        for i in range(count):  # native data loop (over the sampled points: the cone's generators)
            var y = Y.unsafe_offset(i * n)
            var d = D.unsafe_offset(i * n)
            if not (there[unsafe_offset=i] > Float32(0)):
                for j in range(n):  # small-loop(over the variables)
                    d[unsafe_offset=j] = Float32(0)
                continue
            for j in range(n):  # small-loop(over the variables)
                d[unsafe_offset=j] = _nd_sub(y[unsafe_offset=j], image[unsafe_offset=j])
            var length = opt_sqrt(opt_dot(d, d, n))
            for j in range(n):  # small-loop(over the variables)
                d[unsafe_offset=j] = _nd_div(d[unsafe_offset=j], length) if length > Float32(0) else Float32(0)
        if _outside_cone(D, count, c, b, n, own):
            return  # a neighbour that is not above it
    flag[unsafe_offset=0] = Float32(1)
