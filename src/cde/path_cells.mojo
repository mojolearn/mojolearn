# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CONTROL PATHS: from a series with missing values to a path's coefficients, the transposes of that, and a path at given times. One item
is one channel of one series (the fits) or one value asked for: channels do not depend on one another, a recurrence along a series is
one item's.

THE COEFFICIENTS. A path of values: (rows, c). A cubic path: (pieces, 4 c), of piece i its a, b, 2c and 3d one behind another, c numbers each:
    X = a + (b + (2c / 2 + 3d / 3 f) f) f,   X' = b + (2c + 3d f) f,   f the time since knot i.

MISSING VALUES (NaN). A value between two observed ones is on the line between them, one before the first or after the last observed one is
that one, and a channel with none is 0. The natural spline is the one through the observed values alone, read at every knot.

THE LAUNCH: a the series (b, l, c), b the knots' times since the first (l), c a gradient (or a path's coefficients), h the answer, g the items'
scratch, p the ints PP_*, then the times asked for (their pieces), d those times since their pieces' starts.

THE WORD W (lane S10b; pkpd/width_steps.mojo): a fit and a path's values, and their transposes (lane w1464), are of float32 or of a binary64
in 64 bits. The pinned operations; one thread; no allocation, no state."""
from cde.column import WordCell
from core.width_words import uisnan, uneg
from optimize.stepper_field import stepper_int
from pkpd.bodies import IPtr
from pkpd.width_steps import WPtr, oa, ofma, oint, om, onum, oq, os
from usermodel.arith import word_int

comptime PP_L = 0       # the knots
comptime PP_C = 1       # the channels
comptime PP_LINEAR = 2  # 1: a path of values
comptime PP_TIME = 3    # the channel that holds the times of a rectilinear path
comptime PP_ASKED = 4   # the times asked for
comptime PP_NU = 5      # 0: the value there; 1: the derivative
comptime PP_LEN = 6

#: the scratch words of one item, a knot
comptime PATH_SCRATCH = 4

# what a cell makes
comptime FIT_LINEAR = 0
comptime FIT_RECTILINEAR = 1
comptime FIT_HERMITE = 2
comptime FIT_NATURAL = 3


@always_inline
def _missing[W: DType = DType.float32](v: Scalar[W]) -> Bool:
    return uisnan[W](v)


@always_inline
def _part[W: DType = DType.float32](t: WPtr[W], low: Int, i: Int, high: Int) -> Scalar[W]:
    """How far knot i is from `low` to `high`."""
    return oq(os(t[unsafe_offset=i], t[unsafe_offset=low]), os(t[unsafe_offset=high], t[unsafe_offset=low]))


def path_fill[W: DType = DType.float32](x: WPtr[W], xs: Int, t: WPtr[W], l: Int, dst: WPtr[W], ds: Int):
    """One channel with its missing values filled (module note): value i at x[i xs], the answer at dst[i ds]."""
    var last = -1
    for i in range(l):
        var v = x[unsafe_offset=i * xs]
        if _missing[W](v):
            continue
        for q in range(last + 1, i):
            var made = v
            if last >= 0:
                var low = x[unsafe_offset=last * xs]
                made = ofma(os(v, low), _part[W](t, last, q, i), low)
            dst[unsafe_offset=q * ds] = made
        dst[unsafe_offset=i * ds] = v
        last = i
    var end = x[unsafe_offset=last * xs] if last >= 0 else Scalar[W](0)
    for q in range(last + 1, l):
        dst[unsafe_offset=q * ds] = end


def path_fill_back[W: DType = DType.float32](x: WPtr[W], xs: Int, t: WPtr[W], l: Int, given: WPtr[W], gs: Int, dst: WPtr[W], ds: Int):
    """`path_fill` transposed: the gradient `given` in the filled channel as that in the given values, 0 at a missing one."""
    var last = -1
    for i in range(l):
        dst[unsafe_offset=i * ds] = Scalar[W](0)
        if _missing[W](x[unsafe_offset=i * xs]):
            continue
        var own = given[unsafe_offset=i * gs]
        var before = Scalar[W](0)
        for q in range(last + 1, i):
            var part = given[unsafe_offset=q * gs]
            if last < 0:
                own = oa(own, part)
                continue
            var w = _part[W](t, last, q, i)
            own = ofma(w, part, own)
            before = ofma(os(onum[W, 1.0](), w), part, before)
        dst[unsafe_offset=i * ds] = own
        if last >= 0:
            dst[unsafe_offset=last * ds] = oa(dst[unsafe_offset=last * ds], before)
        last = i
    if last < 0:
        return
    var end = dst[unsafe_offset=last * ds]
    for q in range(last + 1, l):
        end = oa(end, given[unsafe_offset=q * gs])
    dst[unsafe_offset=last * ds] = end


# ---------------------------------------------------------------- the rectilinear path
@always_inline
def _first_observed[W: DType = DType.float32](x: WPtr[W], xs: Int, l: Int) -> Int:
    for i in range(l):
        if not _missing[W](x[unsafe_offset=i * xs]):
            return i
    return l


def _rectilinear[W: DType](x: WPtr[W], xs: Int, l: Int, times: Bool, dst: WPtr[W], ds: Int):
    """One channel of the path that moves in time first and in the values after: rows 2 i and 2 i + 1 have value i, the last observed one,
    and the channel of the times has times i and i + 1."""
    if times:
        for r in range(2 * l - 1):
            dst[unsafe_offset=r * ds] = x[unsafe_offset=((r + 1) // 2) * xs]
        return
    var first = _first_observed[W](x, xs, l)
    var now = x[unsafe_offset=first * xs] if first < l else Scalar[W](0)
    for r in range(2 * l - 1):
        var v = x[unsafe_offset=(r // 2) * xs]
        if not _missing[W](v):
            now = v
        dst[unsafe_offset=r * ds] = now


def _rectilinear_back[W: DType](x: WPtr[W], xs: Int, l: Int, times: Bool, given: WPtr[W], gs: Int, dst: WPtr[W], ds: Int):
    for i in range(l):
        dst[unsafe_offset=i * ds] = Scalar[W](0)
    if times:
        for r in range(2 * l - 1):
            var at = ((r + 1) // 2) * ds
            dst[unsafe_offset=at] = oa(dst[unsafe_offset=at], given[unsafe_offset=r * gs])
        return
    var now = _first_observed[W](x, xs, l)
    if now == l:
        return
    for r in range(2 * l - 1):
        if not _missing[W](x[unsafe_offset=(r // 2) * xs]):
            now = r // 2
        dst[unsafe_offset=now * ds] = oa(dst[unsafe_offset=now * ds], given[unsafe_offset=r * gs])


# ---------------------------------------------------------------- the cubic with backward differences
def _hermite[W: DType](x: WPtr[W], xs: Int, t: WPtr[W], l: Int, dst: WPtr[W], ds: Int, c: Int, own: WPtr[W]):
    """Piece i from knot i with the slope of the piece before it (the first piece: its own) to knot i + 1 with its own slope."""
    path_fill[W](x, xs, t, l, own, 1)
    var before = Scalar[W](0)
    for i in range(l - 1):
        var h = os(t[unsafe_offset=i + 1], t[unsafe_offset=i])
        var m = oq(os(own[unsafe_offset=i + 1], own[unsafe_offset=i]), h)
        if i == 0:
            before = m
        var bend = oq(os(m, before), h)
        var at = i * ds
        dst[unsafe_offset=at] = own[unsafe_offset=i]
        dst[unsafe_offset=at + c] = before
        dst[unsafe_offset=at + 2 * c] = om(onum[W, 4.0](), bend)
        dst[unsafe_offset=at + 3 * c] = oq(om(onum[W, -3.0](), bend), h)
        before = m


def _hermite_back[W: DType](x: WPtr[W], xs: Int, t: WPtr[W], l: Int, given: WPtr[W], gs: Int, c: Int, dst: WPtr[W], ds: Int, own: WPtr[W]):
    for i in range(l):
        own[unsafe_offset=i] = Scalar[W](0)
    var later = Scalar[W](0)  # the gradient in this piece's slope from the piece after it, whose b it is
    for back in range(l - 1):
        var i = l - 2 - back
        var h = os(t[unsafe_offset=i + 1], t[unsafe_offset=i])
        var at = i * gs
        # b = s; 2c = 4 (m - s) / h; 3d = -3 (m - s) / h^2
        var bend = oq(os(om(onum[W, 4.0](), given[unsafe_offset=at + 2 * c]), oq(om(onum[W, 3.0](), given[unsafe_offset=at + 3 * c]), h)), h)
        var slope = oa(later, bend)
        later = os(given[unsafe_offset=at + c], bend)
        if i == 0:  # (the first piece's s is its own slope)
            slope = oa(slope, later)
        var part = oq(slope, h)
        own[unsafe_offset=i] = oa(os(own[unsafe_offset=i], part), given[unsafe_offset=at])
        own[unsafe_offset=i + 1] = oa(own[unsafe_offset=i + 1], part)
    path_fill_back[W](x, xs, t, l, own, 1, dst, ds)


# ---------------------------------------------------------------- the natural cubic spline
@always_inline
def _wide[W: DType = DType.float32](t: WPtr[W], knots: WPtr[W], s: Int) -> Scalar[W]:
    """The length of the spline's own piece s, from its knot s to the next."""
    return os(t[unsafe_offset=word_int(knots[unsafe_offset=s + 1])], t[unsafe_offset=word_int(knots[unsafe_offset=s])])


def _own_knots[W: DType = DType.float32](x: WPtr[W], xs: Int, l: Int, knots: WPtr[W]) -> Int:
    """The spline's own knots: the observed ones and the two ends. How many; 0 for a channel with no value."""
    if _first_observed[W](x, xs, l) == l:
        return 0
    var m = 0
    for i in range(l):
        if i == 0 or i == l - 1 or not _missing[W](x[unsafe_offset=i * xs]):
            knots[unsafe_offset=m] = stepper_int[W](i)
            m += 1
    return m


def _bends[W: DType = DType.float32](t: WPtr[W], knots: WPtr[W], m: Int, rhs: WPtr[W], spare: WPtr[W]):
    """The spline's equations h_(s-1) M_(s-1) + 2 (h_(s-1) + h_s) M_s + h_s M_(s+1) = rhs_s of its inner knots, M = 0 at the ends, solved in
    place by elimination (the matrix is its own transpose and each diagonal is above its row's rest: no pivot)."""
    rhs[unsafe_offset=0] = Scalar[W](0)
    rhs[unsafe_offset=m - 1] = Scalar[W](0)
    spare[unsafe_offset=0] = Scalar[W](0)
    for s in range(1, m - 1):
        var low = _wide[W](t, knots, s - 1)
        var high = _wide[W](t, knots, s)
        var pivot = ofma(uneg(low), spare[unsafe_offset=s - 1], om(onum[W, 2.0](), oa(low, high)))
        spare[unsafe_offset=s] = oq(high, pivot)
        rhs[unsafe_offset=s] = oq(ofma(uneg(low), rhs[unsafe_offset=s - 1], rhs[unsafe_offset=s]), pivot)
    for back in range(2, m):
        var s = m - back
        rhs[unsafe_offset=s] = ofma(uneg(spare[unsafe_offset=s]), rhs[unsafe_offset=s + 1], rhs[unsafe_offset=s])


def _natural[W: DType](x: WPtr[W], xs: Int, t: WPtr[W], l: Int, dst: WPtr[W], ds: Int, c: Int, own: WPtr[W]):
    var knots = own
    var v = own.unsafe_offset(l)
    var bend = own.unsafe_offset(2 * l)
    var spare = own.unsafe_offset(3 * l)
    var m = _own_knots[W](x, xs, l, knots)
    if m == 0:
        for i in range(l - 1):
            for part in range(4):  # small-loop(a, b, 2c, 3d)
                dst[unsafe_offset=i * ds + part * c] = Scalar[W](0)
        return
    for s in range(m):  # (an end without a value has that of the observed knot beside it)
        var at = word_int(knots[unsafe_offset=s])
        if _missing[W](x[unsafe_offset=at * xs]):
            at = word_int(knots[unsafe_offset=1 if s == 0 else m - 2])
            if _missing[W](x[unsafe_offset=at * xs]):  # (two knots alone: the other end's)
                at = _first_observed[W](x, xs, l)
        v[unsafe_offset=s] = x[unsafe_offset=at * xs]
    var before = Scalar[W](0)
    for s in range(m - 1):
        var slope = oq(os(v[unsafe_offset=s + 1], v[unsafe_offset=s]), _wide[W](t, knots, s))
        bend[unsafe_offset=s] = om(onum[W, 6.0](), os(slope, before))
        before = slope
    _bends[W](t, knots, m, bend, spare)
    var s = 0
    for i in range(l - 1):
        while word_int(knots[unsafe_offset=s + 1]) <= i:
            s += 1
        var h = _wide[W](t, knots, s)
        var low = bend[unsafe_offset=s]
        var rise = os(bend[unsafe_offset=s + 1], low)
        var slope = oq(os(v[unsafe_offset=s + 1], v[unsafe_offset=s]), h)
        var b0 = os(slope, oq(om(h, oa(om(onum[W, 2.0](), low), bend[unsafe_offset=s + 1])), onum[W, 6.0]()))
        var d3 = oq(rise, om(onum[W, 2.0](), h))
        var f = os(t[unsafe_offset=i], t[unsafe_offset=word_int(knots[unsafe_offset=s])])
        var at = i * ds
        var c2 = ofma(om(onum[W, 2.0](), d3), f, low)  # (the spline's second derivative at knot i)
        dst[unsafe_offset=at] = ofma(ofma(ofma(oq(d3, onum[W, 3.0]()), f, om(onum[W, 0.5](), low)), f, b0), f, v[unsafe_offset=s])
        dst[unsafe_offset=at + c] = ofma(ofma(d3, f, low), f, b0)
        dst[unsafe_offset=at + 2 * c] = c2
        dst[unsafe_offset=at + 3 * c] = d3


def _natural_back[W: DType](x: WPtr[W], xs: Int, t: WPtr[W], l: Int, given: WPtr[W], gs: Int, c: Int, dst: WPtr[W], ds: Int, own: WPtr[W]):
    """`_natural` transposed: the coefficients are linear in the spline's own values v and bends M, M = A^-1 R v, A its own transpose."""
    var knots = own
    var v_bar = own.unsafe_offset(l)
    var bend = own.unsafe_offset(2 * l)
    var spare = own.unsafe_offset(3 * l)
    for i in range(l):
        dst[unsafe_offset=i * ds] = Scalar[W](0)
    var m = _own_knots[W](x, xs, l, knots)
    if m == 0:
        return
    for s in range(m):
        v_bar[unsafe_offset=s] = Scalar[W](0)
        bend[unsafe_offset=s] = Scalar[W](0)
    var i = 0
    for s in range(m - 1):
        var h = _wide[W](t, knots, s)
        var end = word_int(knots[unsafe_offset=s + 1])
        var in_v = Scalar[W](0)
        var in_b = Scalar[W](0)
        var in_low = Scalar[W](0)
        var in_d = Scalar[W](0)
        while i < end:
            var f = os(t[unsafe_offset=i], t[unsafe_offset=word_int(knots[unsafe_offset=s])])
            var at = i * gs
            var ga = given[unsafe_offset=at]
            var gb = given[unsafe_offset=at + c]
            var gc = given[unsafe_offset=at + 2 * c]
            in_v = oa(in_v, ga)
            in_b = oa(in_b, ofma(f, ga, gb))
            in_low = oa(in_low, ofma(f, ofma(om(onum[W, 0.5](), f), ga, gb), gc))
            var deep = ofma(f, ofma(oq(f, onum[W, 3.0]()), ga, gb), om(onum[W, 2.0](), gc))
            in_d = oa(in_d, ofma(f, deep, given[unsafe_offset=at + 3 * c]))
            i += 1
        # b0 = (v' - v) / h - h (2 M + M') / 6; d3 = (M' - M) / (2 h)
        var turn = oq(in_b, h)
        var rise = oq(in_d, om(onum[W, 2.0](), h))
        var drop = oq(om(h, in_b), onum[W, 6.0]())
        v_bar[unsafe_offset=s] = oa(v_bar[unsafe_offset=s], os(in_v, turn))
        v_bar[unsafe_offset=s + 1] = oa(v_bar[unsafe_offset=s + 1], turn)
        bend[unsafe_offset=s] = oa(bend[unsafe_offset=s], os(os(in_low, rise), om(onum[W, 2.0](), drop)))
        bend[unsafe_offset=s + 1] = oa(bend[unsafe_offset=s + 1], os(rise, drop))
    _bends[W](t, knots, m, bend, spare)
    for s in range(m - 1):  # rhs_s = 6 (slope_s - slope_(s-1)): slope s is in the equations of knots s and s + 1
        var both = om(onum[W, 6.0](), os(bend[unsafe_offset=s], bend[unsafe_offset=s + 1]))
        var part = oq(both, _wide[W](t, knots, s))
        v_bar[unsafe_offset=s] = os(v_bar[unsafe_offset=s], part)
        v_bar[unsafe_offset=s + 1] = oa(v_bar[unsafe_offset=s + 1], part)
    for s in range(m):
        var at = word_int(knots[unsafe_offset=s])
        if _missing[W](x[unsafe_offset=at * xs]):
            at = word_int(knots[unsafe_offset=1 if s == 0 else m - 2])
            if _missing[W](x[unsafe_offset=at * xs]):
                at = _first_observed[W](x, xs, l)
        dst[unsafe_offset=at * ds] = oa(dst[unsafe_offset=at * ds], v_bar[unsafe_offset=s])


# ---------------------------------------------------------------- the launches' items
struct PathFit[KIND: Int, WORD: DType = DType.float32](WordCell):
    """Channel item % c of series item // c: its coefficients (FIT_*)."""

    comptime W = Self.WORD

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: WPtr[Self.W], b: WPtr[Self.W], c: WPtr[Self.W], d: WPtr[Self.W], e: WPtr[Self.W], f: WPtr[Self.W],
            g: WPtr[Self.W], h: WPtr[Self.W], p: IPtr, q: IPtr):
        var l = Int(p[unsafe_offset=PP_L])
        var channels = Int(p[unsafe_offset=PP_C])
        var series = item // channels
        var j = item - series * channels
        var x = a.unsafe_offset(series * l * channels + j)
        comptime if Self.KIND == FIT_LINEAR:
            path_fill[Self.W](x, channels, b, l, h.unsafe_offset(series * l * channels + j), channels)
        elif Self.KIND == FIT_RECTILINEAR:
            _rectilinear[Self.W](x, channels, l, j == Int(p[unsafe_offset=PP_TIME]), h.unsafe_offset(series * (2 * l - 1) * channels + j), channels)
        elif Self.KIND == FIT_HERMITE:
            _hermite[Self.W](x, channels, b, l, h.unsafe_offset(series * (l - 1) * 4 * channels + j), 4 * channels, channels,
                             g.unsafe_offset(slot * PATH_SCRATCH * l))
        else:
            _natural[Self.W](x, channels, b, l, h.unsafe_offset(series * (l - 1) * 4 * channels + j), 4 * channels, channels,
                             g.unsafe_offset(slot * PATH_SCRATCH * l))


struct PathBegins[WORD: DType](WordCell):
    """Whether channel item % c of series item // c, its times apart, begins with a missing value: then 1 in the first word of q (words that
    start at 0; 1 is all that is stored, so the items' order does not matter)."""

    comptime W = Self.WORD

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: WPtr[Self.W], b: WPtr[Self.W], c: WPtr[Self.W], d: WPtr[Self.W], e: WPtr[Self.W], f: WPtr[Self.W],
            g: WPtr[Self.W], h: WPtr[Self.W], p: IPtr, q: IPtr):
        var l = Int(p[unsafe_offset=PP_L])
        var channels = Int(p[unsafe_offset=PP_C])
        var series = item // channels
        var j = item - series * channels
        if j != Int(p[unsafe_offset=PP_TIME]) and _missing[Self.W](a[unsafe_offset=series * l * channels + j]):
            q[unsafe_offset=0] = Int32(1)


struct PathFitBack[KIND: Int, WORD: DType = DType.float32](WordCell):
    """`PathFit` transposed: c the gradient in the coefficients, h that in the series."""

    comptime W = Self.WORD

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: WPtr[Self.W], b: WPtr[Self.W], c: WPtr[Self.W], d: WPtr[Self.W], e: WPtr[Self.W], f: WPtr[Self.W],
            g: WPtr[Self.W], h: WPtr[Self.W], p: IPtr, q: IPtr):
        var l = Int(p[unsafe_offset=PP_L])
        var channels = Int(p[unsafe_offset=PP_C])
        var series = item // channels
        var j = item - series * channels
        var x = a.unsafe_offset(series * l * channels + j)
        var dst = h.unsafe_offset(series * l * channels + j)
        comptime if Self.KIND == FIT_LINEAR:
            path_fill_back[Self.W](x, channels, b, l, c.unsafe_offset(series * l * channels + j), channels, dst, channels)
        elif Self.KIND == FIT_RECTILINEAR:
            _rectilinear_back[Self.W](x, channels, l, j == Int(p[unsafe_offset=PP_TIME]), c.unsafe_offset(series * (2 * l - 1) * channels + j),
                                      channels, dst, channels)
        elif Self.KIND == FIT_HERMITE:
            _hermite_back[Self.W](x, channels, b, l, c.unsafe_offset(series * (l - 1) * 4 * channels + j), 4 * channels, channels, dst, channels,
                                  g.unsafe_offset(slot * PATH_SCRATCH * l))
        else:
            _natural_back[Self.W](x, channels, b, l, c.unsafe_offset(series * (l - 1) * 4 * channels + j), 4 * channels, channels, dst, channels,
                                  g.unsafe_offset(slot * PATH_SCRATCH * l))


@always_inline
def path_words(p: IPtr) -> Int:
    """The words of one series' coefficients."""
    var l = Int(p[unsafe_offset=PP_L])
    var c = Int(p[unsafe_offset=PP_C])
    return l * c if Int(p[unsafe_offset=PP_LINEAR]) != 0 else (l - 1) * 4 * c


struct PathValue[WORD: DType](WordCell):
    """Value item of (series, times, c): the path, or its derivative, at a time. a the coefficients, b the pieces' lengths."""

    comptime W = Self.WORD

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: WPtr[Self.W], b: WPtr[Self.W], c: WPtr[Self.W], d: WPtr[Self.W], e: WPtr[Self.W], f: WPtr[Self.W],
            g: WPtr[Self.W], h: WPtr[Self.W], p: IPtr, q: IPtr):
        var channels = Int(p[unsafe_offset=PP_C])
        var asked = Int(p[unsafe_offset=PP_ASKED])
        var row = item // channels
        var j = item - row * channels
        var series = row // asked
        var time = row - series * asked
        var piece = Int(p[unsafe_offset=PP_LEN + time])
        var since = d[unsafe_offset=time]
        var x = a.unsafe_offset(series * path_words(p))
        var slope = Int(p[unsafe_offset=PP_NU]) != 0
        if Int(p[unsafe_offset=PP_LINEAR]) != 0:
            var low = x[unsafe_offset=piece * channels + j]
            var rise = oq(os(x[unsafe_offset=(piece + 1) * channels + j], low), b[unsafe_offset=piece])
            h[unsafe_offset=item] = rise if slope else ofma(rise, since, low)
            return
        var at = 4 * piece * channels + j
        var b1 = x[unsafe_offset=at + channels]
        var c2 = x[unsafe_offset=at + 2 * channels]
        var d3 = x[unsafe_offset=at + 3 * channels]
        if slope:
            h[unsafe_offset=item] = ofma(ofma(d3, since, c2), since, b1)
            return
        var inner = ofma(oq(d3, onum[Self.W, 3.0]()), since, om(onum[Self.W, 0.5](), c2))
        h[unsafe_offset=item] = ofma(ofma(inner, since, b1), since, x[unsafe_offset=at])


struct PathValueBack[WORD: DType](WordCell):
    """`PathValue` transposed: channel item % c of series item // c; c the gradient in the values, h that in the coefficients."""

    comptime W = Self.WORD

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: WPtr[Self.W], b: WPtr[Self.W], c: WPtr[Self.W], d: WPtr[Self.W], e: WPtr[Self.W], f: WPtr[Self.W],
            g: WPtr[Self.W], h: WPtr[Self.W], p: IPtr, q: IPtr):
        var channels = Int(p[unsafe_offset=PP_C])
        var asked = Int(p[unsafe_offset=PP_ASKED])
        var linear = Int(p[unsafe_offset=PP_LINEAR]) != 0
        var slope = Int(p[unsafe_offset=PP_NU]) != 0
        var series = item // channels
        var j = item - series * channels
        var words = path_words(p)
        var dst = h.unsafe_offset(series * words + j)
        for r in range(words // channels):
            dst[unsafe_offset=r * channels] = Scalar[Self.W](0)
        for time in range(asked):
            var piece = Int(p[unsafe_offset=PP_LEN + time])
            var since = d[unsafe_offset=time]
            var own = c[unsafe_offset=(series * asked + time) * channels + j]
            if linear:
                var w = oq(onum[Self.W, 1.0]() if slope else since, b[unsafe_offset=piece])
                var low = piece * channels
                var part = om(w, own)
                dst[unsafe_offset=low + channels] = oa(dst[unsafe_offset=low + channels], part)
                dst[unsafe_offset=low] = oa(dst[unsafe_offset=low], uneg(part) if slope else os(own, part))
                continue
            var power = own
            if not slope:
                dst[unsafe_offset=4 * piece * channels] = oa(dst[unsafe_offset=4 * piece * channels], own)
                power = om(own, since)
            for part in range(1, 4):  # small-loop(b, 2c, 3d)
                var at = (4 * piece + part) * channels
                var w = power
                if not slope and part > 1:  # (the value has 2c / 2 and 3d / 3)
                    w = oq(power, oint[Self.W](part))
                dst[unsafe_offset=at] = oa(dst[unsafe_offset=at], w)
                power = om(power, since)


struct PathCopy[WORD: DType](WordCell):
    """Word item of a into h."""

    comptime W = Self.WORD

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: WPtr[Self.W], b: WPtr[Self.W], c: WPtr[Self.W], d: WPtr[Self.W], e: WPtr[Self.W], f: WPtr[Self.W],
            g: WPtr[Self.W], h: WPtr[Self.W], p: IPtr, q: IPtr):
        var word = a[unsafe_offset=item]
        h[unsafe_offset=item] = word


#: the rows one item of `Fold` adds
comptime FOLD_ROWS = 256


struct Fold[WORD: DType](WordCell):
    """Sums of rows: a has k >> 32 rows of k & 0xFFFFFFFF words; row r of h is the sum of rows 256 r .. 256 r + 255 of a, in their order."""

    comptime W = Self.WORD

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: WPtr[Self.W], b: WPtr[Self.W], c: WPtr[Self.W], d: WPtr[Self.W], e: WPtr[Self.W], f: WPtr[Self.W],
            g: WPtr[Self.W], h: WPtr[Self.W], p: IPtr, q: IPtr):
        var wide = k & 0xFFFFFFFF
        var rows = k >> 32
        var block = item // wide
        var at = item - block * wide
        var acc = Scalar[Self.W](0)
        for r in range(block * FOLD_ROWS, min(rows, (block + 1) * FOLD_ROWS)):
            acc = oa(acc, a[unsafe_offset=r * wide + at])
        h[unsafe_offset=item] = acc
