# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ARITHMETIC OF THE QUADRATURE FUNCTIONS (lane w751), written once: one function a launch, one thread or one step of
a host task a unit (`quad_cell`), called by the device kernel (optimize/device_quad.mojo) and the host column
(optimize/host/host_quad.mojo). The words it reads and writes are optimize/quad_words.mojo's.

THE INTEGRAND is a saved program (usermodel/eval.mojo), float32: its abscissa is computed in float64 and rounded once to
the program's input, its value widened and every sum taken in float64 words (core/d64_words.mojo: the double unit on the
host, NVIDIA and AMD, the correctly rounded integer arithmetic on Apple), each sum in one fixed order.

No allocation, no module state."""
from core.d64_math import dsinpi
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_TWO, D64_HALF, D64_NAN, D64_INF, dadd, dsub, dmul, ddiv, dabs, dneg, dlt, dle, dgt, dge,
    deq, dexp, dlog, dfloor, disnan, dfrom_f32, dfrom_int, dto_int,
)
from core.special_d64 import sd_round_f32
from optimize.bvp_cells import BV_FIRST, bvp_cell
from optimize.linalg_body import PF
from optimize.quad_words import (
    CELL_DIM, QT_NONE, QT_UP, QT_DOWN, QT_FOLD, QR_TABLE, QR_PRODUCT, QR_CELL, QUAD_RUN, RUN_WORDS, SUM_WORDS, QuadArgs,
    QC_POINTS, QC_AT, QC_SAMPLE, QC_RUN, QC_SUM, QC_LEGENDRE, QC_SPREAD, QC_TS_PAIR, QC_TS_BEGIN, QC_TS_POINT, QC_TS_RUN,
    QC_TS_STEP, QC_NS_BEGIN, QC_NS_VALUE, QC_NS_PICK, QC_NS_FOLD, QC_NS_GATHER, QC_NS_END, QC_PPOLY,
    TS_STATUS, TS_A, TS_B, TS_A0, TS_FORM, TS_FLIP, TS_MODE, TS_XR, TS_FR, TS_WR, TS_XL, TS_FL, TS_WL, TS_S1, TS_S2,
    TS_ERR, TS_NFEV, TS_NIT, TS_LEN, TSS_DONE, TSS_GOES_ON, TSS_LIMIT, TSS_VALUE, TSS_IDLE, TSF_PLAIN, TSF_LINE, TSF_UP,
    TSF_DOWN, TSM_PLAIN, TSM_NEGATED, TSM_EVEN, TS_RUN, NS_KIND, NS_A, NS_B, NS_STEP, NS_COUNT, NS_TOL, NS_FK,
    NS_FB, NS_SUM, NS_ERR, NS_STATUS, NS_NFEV, NS_SHORT, NS_MODE, NSK_INVALID, NSK_EMPTY, NSK_DIRECT, NSK_BOUND,
    ts_level_count, quad_runs,
)
from usermodel.eval import um_forward, um_header, um_ref
from usermodel.words import UH_OUT

comptime PW = MutPointer[UInt64, MutAnyOrigin]

#: sqrt of the smallest normal double: below it scipy takes the value of an infinite range's integrand as 0
comptime _T_MIN = UInt64(0x2000000000000000)
comptime _PI_2 = UInt64(0x3FF921FB54442D18)
comptime _EPS = UInt64(0x3E80000000000000)  # float32's epsilon, 2^-23: the values' own
comptime _FOUR = UInt64(0x4010000000000000)
#: The Newton steps of one Gauss-Legendre node: the start is right to 1e-3 of the nodes' spacing, each step doubles the
#: digits.
comptime _LEGENDRE_STEPS = 6


@always_inline
def _finite(x: D64) -> Bool:
    return dlt(dabs(x), D64_INF)


@always_inline
def _infinite(x: D64) -> Bool:
    return dabs(x) == D64_INF


@always_inline
def _int(word: UInt64) -> Int:
    """A word that holds an integer."""
    return Int(word)


@always_inline
def _load_tail(scr: PF, at: Int, tail: PW, count: Int):
    """The program's inputs after the abscissas: its inputs hold the first scratch words in order (usermodel/lower.mojo
    allocates them first), and no instruction writes them."""
    for k in range(count):  # the program's other inputs
        scr[at + k] = sd_round_f32(tail[k])


# ---------------------------------------------------------------- a rule's values and sums


@always_inline
def _point(u: Int, a: QuadArgs, plan: PF, w: PW, scr: PF):
    """QC_POINTS. i0 the cells, i1 the values (n m words a cell), i2 d, i3 the tail's words, i4 n, i5 m, i6 the rule's
    kind, i7 n1, i8 the rule's words, i9 the plan's place. Unit c n + j: the m outputs at node j of cell c."""
    var d = a.i2
    var n = a.i4
    var m = a.i5
    var c = u // n
    var cell = w + (a.i0 + c * (CELL_DIM * d + a.i3))
    var rule = w + a.i8
    var node = u - c * n
    var rest = node
    var factor = D64_ONE
    var fold = False
    var zero = False
    var i = d - 1
    while i >= 0:  # the dimensions, last first (a product rule's lowest digit)
        var at = node * d + i
        if a.i6 == QR_PRODUCT:
            var up = rest // a.i7
            at = rest - up * a.i7
            rest = up
        var own = cell + CELL_DIM * i
        var t = dadd(own[0], dmul(own[1], rule[at]))
        var x = t
        var change = _int(own[3])
        if change != QT_NONE:
            if dlt(dabs(t), _T_MIN):
                zero = True
            else:
                var y: D64
                if change == QT_UP or change == QT_DOWN or change == QT_FOLD:
                    y = ddiv(dsub(D64_ONE, t), t)
                else:
                    y = ddiv(dsub(D64_ONE, dabs(t)), t)
                x = y
                if change == QT_UP:
                    x = dadd(own[2], y)
                elif change == QT_DOWN:
                    x = dsub(own[2], y)
                factor = ddiv(ddiv(factor, t), t)
                fold = change == QT_FOLD
        scr[i] = sd_round_f32(x)
        i -= 1
    var dst = w + (a.i1 + u * m)
    if zero:
        for e in range(m):  # the outputs
            dst[e] = D64_ZERO
        return
    _load_tail(scr, d, cell + CELL_DIM * d, a.i3)
    var pl = plan + a.i9
    var y = um_ref(pl, scr, um_header(pl, UH_OUT))
    um_forward(pl, scr)
    for e in range(m):  # the outputs
        dst[e] = dfrom_f32(y[e])
    if fold:
        scr[0] = -scr[0]
        um_forward(pl, scr)
        for e in range(m):  # the outputs
            dst[e] = dadd(dst[e], dfrom_f32(y[e]))
    if factor != D64_ONE:
        for e in range(m):  # the outputs
            dst[e] = dmul(dst[e], factor)


@always_inline
def _at(u: Int, a: QuadArgs, plan: PF, w: PW, scr: PF):
    """QC_AT. i0 the inputs (i3 words a unit), i1 the values (i5 a unit), i9 the plan's place."""
    _load_tail(scr, 0, w + (a.i0 + u * a.i3), a.i3)
    var pl = plan + a.i9
    um_forward(pl, scr)
    var y = um_ref(pl, scr, um_header(pl, UH_OUT))
    for e in range(a.i5):  # the outputs
        w[a.i1 + u * a.i5 + e] = dfrom_f32(y[e])


@always_inline
def _sample(u: Int, a: QuadArgs, plan: PF, w: PW, x: PF, scr: PF):
    """QC_SAMPLE. The sample's point u, d float32 numbers of [0, 1): i0 the lower limits (d words), then the widths (d),
    then the tail (i3 words); i1 the values, i2 d, i9 the plan's place."""
    var d = a.i2
    var box = w + a.i0
    for i in range(d):  # the variables
        scr[i] = sd_round_f32(dadd(dmul(dfrom_f32(x[u * d + i]), box[d + i]), box[i]))
    _load_tail(scr, d, box + 2 * d, a.i3)
    var pl = plan + a.i9
    um_forward(pl, scr)
    w[a.i1 + u] = dfrom_f32(um_ref(pl, scr, um_header(pl, UH_OUT))[0])


@always_inline
def _weight(a: QuadArgs, w: PW, c: Int, j: Int, lower: Bool) -> D64:
    """Node j's weight, or its lower rule's."""
    var n = a.i4
    if a.i6 == QR_TABLE:
        return w[a.i8 + n * a.i2 + (n if lower else 0) + j]
    if a.i6 == QR_PRODUCT:
        var own = w + (a.i8 + (2 * a.i7 if lower else a.i7))
        var rest = j
        var v = D64_ONE
        for _ in range(a.i2):  # the dimensions, last first
            var up = rest // a.i7
            v = dmul(v, own[rest - up * a.i7])
            rest = up
        return v
    if a.i6 == QR_CELL:
        return w[a.i11 + (3 * c + (2 if lower else 1)) * n + j]
    return D64_ZERO if lower else D64_ONE


@always_inline
def _weighted(a: QuadArgs, w: PW, c: Int, e: Int, j: Int) -> D64:
    """The value the sums take at node j of output e of cell c."""
    var v = w[a.i1 + (c * a.i4 + j) * a.i5 + e]
    if a.i6 == QR_CELL:
        return dmul(v, w[a.i11 + 3 * c * a.i4 + j])
    return v


@always_inline
def _fold(a: QuadArgs, w: PW, c: Int, e: Int, r: Int, dst: PW):
    """Run r of output e of cell c, ascending: RUN_WORDS sums."""
    var high = D64_ZERO
    var low = D64_ZERO
    var size = D64_ZERO
    for j in range(r * QUAD_RUN, min((r + 1) * QUAD_RUN, a.i4)):  # the run's nodes
        var v = _weighted(a, w, c, e, j)
        var l = _weight(a, w, c, j, True)
        var term = dmul(_weight(a, w, c, j, False), v)
        high = dadd(high, term)
        if l != D64_ZERO:
            low = dadd(low, dmul(l, v))
        size = dadd(size, dabs(term))
    dst[0] = high
    dst[1] = low
    dst[2] = size


@always_inline
def _run(u: Int, a: QuadArgs, w: PW):
    """QC_RUN. QC_POINTS's words, i10 the runs' words, i11 the cells' own weights. Unit (c m + e) runs + r."""
    var runs = quad_runs(a.i4)
    var o = u // runs
    var c = o // a.i5
    _fold(a, w, c, o - c * a.i5, u - o * runs, w + (a.i10 + u * RUN_WORDS))


@always_inline
def _sum(u: Int, a: QuadArgs, w: PW):
    """QC_SUM. QC_RUN's words, i12 the answers. Unit c m + e: the runs met ascending; one run is summed here."""
    var c = u // a.i5
    var e = u - c * a.i5
    var dst = w + (a.i12 + u * SUM_WORDS)
    var runs = quad_runs(a.i4)
    if runs > 1:
        var src = w + (a.i10 + u * runs * RUN_WORDS)
        for k in range(RUN_WORDS):  # the three sums
            var s = D64_ZERO
            for r in range(runs):  # the runs, ascending
                s = dadd(s, src[r * RUN_WORDS + k])
            dst[k] = s
        dst[3] = D64_ZERO
        return
    _fold(a, w, c, e, 0, dst)
    var middle = dmul(dst[0], D64_HALF)
    var spread = D64_ZERO
    for j in range(a.i4):  # the nodes, ascending
        spread = dadd(spread, dmul(_weight(a, w, c, j, False), dabs(dsub(_weighted(a, w, c, e, j), middle))))
    dst[3] = spread


@always_inline
def _legendre_slope(n: Int, x: D64, mut p: Array[UInt64, 2]):
    """P_n(x) into p[0] and (1 - x^2) P_n'(x) into p[1], by the three-term recurrence."""
    var low = D64_ONE
    var high = x
    for j in range(2, n + 1):  # the recurrence
        var next = ddiv(dsub(dmul(dmul(dfrom_int(2 * j - 1), x), high), dmul(dfrom_int(j - 1), low)), dfrom_int(j))
        low = high
        high = next
    p[0] = high
    p[1] = dmul(dfrom_int(n), dsub(low, dmul(x, high)))


@always_inline
def _legendre(u: Int, a: QuadArgs, w: PW):
    """QC_LEGENDRE. i0 n, i1 the nodes, i2 the weights (n words each). Node u of the Gauss-Legendre rule of n nodes,
    ascending: Newton's steps from cos(pi (4 k - 1) / (4 n + 2)), k counted from the nearer end, its mirror negated.
    ACCURACY (by rounding analysis, not measured): the recurrence of P_n loses a few units in the last place of a float64 a node, growing like sqrt(n) for the
    node and like n for the weight (it squares P_n'), so 1e-15 at n = 100 and about 1e-12 at n = 1e6; the work is n
    steps a node, n^2 in all, on every column."""
    var n = a.i0
    var k = min(u, n - 1 - u) + 1
    var x = D64_ZERO
    var p = Array[UInt64, 2](fill=UInt64(0))
    if 2 * k - 1 != n:  # the middle node of an odd rule is 0
        var s = dsinpi(ddiv(dfrom_int(4 * k - 1), dfrom_int(8 * n + 4)))
        x = dsub(D64_ONE, dmul(D64_TWO, dmul(s, s)))
        for _ in range(_LEGENDRE_STEPS):  # Newton's steps, a fixed count
            _legendre_slope(n, x, p)
            var gap = dmul(dsub(D64_ONE, x), dadd(D64_ONE, x))
            x = dsub(x, dmul(p[0], ddiv(gap, p[1])))
    _legendre_slope(n, x, p)
    var gap = dmul(dsub(D64_ONE, x), dadd(D64_ONE, x))
    w[a.i2 + u] = ddiv(dmul(D64_TWO, gap), dmul(p[1], p[1]))
    if x == D64_ZERO:
        w[a.i1 + u] = x
    else:
        w[a.i1 + u] = dneg(x) if u < n - 1 - u else x


@always_inline
def _spread(u: Int, a: QuadArgs, w: PW):
    """QC_SPREAD. i0 the geometry (integers): the answer's rank, its 8 extents, then 9 words a source: its place and its
    strides, 0 along an axis it repeats on; i1 the sources, i2 the elements' words, i3 their count an element, i4 the
    first element. Element i4 + u takes one word of each source."""
    var g = w + a.i0
    var rank = _int(g[0])
    for s in range(a.i1):  # the sources
        var own = g + (9 + 9 * s)
        var at = _int(own[0])
        var rest = a.i4 + u
        var k = rank - 1
        while k >= 0:  # the axes, last first
            var up = rest // _int(g[1 + k])
            at += (rest - up * _int(g[1 + k])) * _int(own[1 + k])
            rest = up
            k -= 1
        w[a.i2 + u * a.i3 + s] = w[at]


# ---------------------------------------------------------------- tanhsinh


@always_inline
def _value(plan: PF, scr: PF, x: D64, mode: Int) -> D64:
    """The program at x by the element's mode (TSM_*); its other inputs are loaded."""
    var x32 = sd_round_f32(x)
    var y = um_ref(plan, scr, um_header(plan, UH_OUT))
    scr[0] = -x32 if mode == TSM_NEGATED else x32
    um_forward(plan, scr)
    var v = dfrom_f32(y[0])
    if mode == TSM_EVEN:
        scr[0] = -x32
        um_forward(plan, scr)
        v = dadd(v, dfrom_f32(y[0]))
        if x32 == Float32(0):
            v = dmul(v, D64_HALF)
    return v


@always_inline
def _ts_pair(u: Int, a: QuadArgs, w: PW):
    """QC_TS_PAIR. i0 the pairs, i1 the level, i2 the base step's word. scipy's `_compute_pair`: the complement of the
    abscissa 1 - tanh(pi/2 sinh(j h)) and its weight, for the j that the level adds; level 0's j = 0 is taken from both
    sides, so half its weight."""
    var k = a.i1
    var j = u if k == 0 else 2 * u + 1
    var h = dmul(w[a.i2], UInt64(1023 - k) << 52)
    var e = dexp(dmul(dfrom_int(j), h))
    var back = ddiv(D64_ONE, e)
    var u1 = dmul(_PI_2, dmul(D64_HALF, dadd(e, back)))
    var u2 = dmul(_PI_2, dmul(D64_HALF, dsub(e, back)))
    var e2 = dexp(u2)
    var ch = dmul(D64_HALF, dadd(e2, ddiv(D64_ONE, e2)))
    var weight = ddiv(ddiv(u1, ch), ch)
    if k == 0 and u == 0:
        weight = dmul(weight, D64_HALF)
    w[a.i0 + 2 * u] = ddiv(D64_ONE, dmul(e2, ch))
    w[a.i0 + 2 * u + 1] = weight


@always_inline
def _ts_begin(st: PW, a_in: D64, b_in: D64, mode: Int, tail: PW, count: Int, plan: PF, scr: PF):
    """scipy's `_transform_integrals` and the state before the first estimate: the value at the middle is asked for
    first (scipy's `eim._initialize`), a NaN there ends the element."""
    var a = a_in
    var b = b_in
    var middle = dmul(dadd(a, b), D64_HALF)
    if _infinite(a) and _infinite(b):
        middle = D64_ZERO
    elif _infinite(a):
        middle = dsub(b, D64_ONE)
    elif _infinite(b):
        middle = dadd(a, D64_ONE)
    _load_tail(scr, 1, tail, count)
    var bad = disnan(a) or disnan(b) or disnan(_value(plan, scr, middle, mode))
    var form = TSF_PLAIN
    var flip = 0
    var status = TSS_VALUE if bad else TSS_GOES_ON
    var sum = D64_NAN if bad else D64_ZERO
    var error = D64_NAN
    if deq(a, b):
        a = D64_ONE
        b = D64_ONE
        status = TSS_DONE
        error = sum
    if dlt(b, a):
        var held = a
        a = b
        b = held
        flip = 1
    st[TS_A0] = D64_ZERO
    if _infinite(a) and _infinite(b):
        form = TSF_LINE
        a = dneg(D64_ONE)
        b = D64_ONE
    elif _infinite(a):
        form = TSF_DOWN
        st[TS_A0] = dneg(b)
        a = D64_ZERO
        b = D64_ONE
    elif _infinite(b):
        form = TSF_UP
        st[TS_A0] = a
        a = D64_ZERO
        b = D64_ONE
    st[TS_STATUS] = UInt64(status)
    st[TS_A] = a
    st[TS_B] = b
    st[TS_FORM] = UInt64(form)
    st[TS_FLIP] = UInt64(flip)
    st[TS_MODE] = UInt64(mode)
    st[TS_XR] = dneg(D64_INF)
    st[TS_FR] = D64_NAN
    st[TS_WR] = D64_ZERO
    st[TS_XL] = D64_INF
    st[TS_FL] = D64_NAN
    st[TS_WL] = D64_ZERO
    st[TS_S1] = sum
    st[TS_S2] = D64_ZERO
    st[TS_ERR] = error
    st[TS_NFEV] = UInt64(1)
    st[TS_NIT] = UInt64(0)


@always_inline
def _ts_abscissa(st: PW, side: Int, complement: D64) -> D64:
    """Side 0 the right one, counted from b, side 1 the left one, from a."""
    var part = dmul(dmul(dsub(st[TS_B], st[TS_A]), D64_HALF), complement)
    return dsub(st[TS_B], part) if side == 0 else dadd(st[TS_A], part)


@always_inline
def _ts_inside(st: PW, x: D64) -> Bool:
    """Whether x, as the program will read it, is strictly inside the limits: a limit itself is no abscissa."""
    if _int(st[TS_FORM]) == TSF_PLAIN:
        var x32 = sd_round_f32(x)
        return x32 > sd_round_f32(st[TS_A]) and x32 < sd_round_f32(st[TS_B])
    return dgt(x, st[TS_A]) and dlt(x, st[TS_B])


@always_inline
def _ts_point(u: Int, a: QuadArgs, plan: PF, w: PW, scr: PF):
    """QC_TS_POINT. i0 the states, i1 their stride, i2 the elements' other inputs, i3 their stride, i4 their count,
    i5 the level's pairs, i6 the abscissas of a side n, i7 the values, i9 the plan's place. Unit (2 e + side) n + j."""
    var n = a.i6
    var o = u // n
    var e = o // 2
    var st = w + (a.i0 + e * a.i1)
    if _int(st[TS_STATUS]) != TSS_GOES_ON:
        return
    var x = _ts_abscissa(st, o - 2 * e, w[a.i5 + 2 * (u - o * n)])
    if not _ts_inside(st, x):
        return
    var form = _int(st[TS_FORM])
    var factor = D64_ONE
    var at = x
    if form == TSF_LINE:
        var gap = dmul(dsub(D64_ONE, x), dadd(D64_ONE, x))
        at = ddiv(x, gap)
        factor = ddiv(ddiv(dadd(D64_ONE, dmul(x, x)), gap), gap)
    elif form != TSF_PLAIN:
        at = dadd(dsub(ddiv(D64_ONE, x), D64_ONE), st[TS_A0])
        if form == TSF_DOWN:
            at = dneg(at)
        factor = ddiv(ddiv(D64_ONE, x), x)
    _load_tail(scr, 1, w + (a.i2 + e * a.i3), a.i4)
    var v = _value(plan + a.i9, scr, at, _int(st[TS_MODE]))
    w[a.i7 + u] = dmul(v, factor) if form != TSF_PLAIN else v


@always_inline
def _ts_run(u: Int, a: QuadArgs, w: PW):
    """QC_TS_RUN. QC_TS_POINT's words, i8 the runs' words. Unit (2 e + side) runs + r: TS_RUN words. The abscissas go
    outward with j, so a run's last valid one is its outermost."""
    var n = a.i6
    var runs = quad_runs(n)
    var o = u // runs
    var e = o // 2
    var st = w + (a.i0 + e * a.i1)
    if _int(st[TS_STATUS]) != TSS_GOES_ON:
        return
    var r = u - o * runs
    var alpha = dmul(dsub(st[TS_B], st[TS_A]), D64_HALF)
    var last_x = D64_NAN
    var last_f = D64_NAN
    var last_w = D64_ZERO
    var total = D64_ZERO
    var lost = D64_ZERO
    var peak = D64_ZERO
    var lost_peak = D64_ZERO
    for j in range(r * QUAD_RUN, min((r + 1) * QUAD_RUN, n)):  # the run's abscissas
        var x = _ts_abscissa(st, o - 2 * e, w[a.i5 + 2 * j])
        var weight = dmul(w[a.i5 + 2 * j + 1], alpha)
        if weight == D64_ZERO or not _ts_inside(st, x):
            continue
        var f = w[a.i7 + o * n + j]
        if _finite(f):
            var term = dmul(f, weight)
            total = dadd(total, term)
            if dgt(dabs(term), peak):
                peak = dabs(term)
            last_x = x
            last_f = f
            last_w = weight
        else:
            lost = dadd(lost, weight)
            if dgt(weight, lost_peak):
                lost_peak = weight
    var dst = w + (a.i8 + u * TS_RUN)
    dst[0] = last_x
    dst[1] = last_f
    dst[2] = last_w
    dst[3] = total
    dst[4] = lost
    dst[5] = peak
    dst[6] = lost_peak


@always_inline
def _larger(x: D64, y: D64) -> D64:
    """numpy's `maximum`: a NaN stays."""
    if disnan(x) or disnan(y):
        return D64_NAN
    return y if dlt(x, y) else x


@always_inline
def _ts_step(u: Int, a: QuadArgs, w: PW):
    """QC_TS_STEP. i0 the states, i1 their stride, i2 the runs' words of the levels i3 .. i4, one after another, i5 the
    elements, i6 the settings: the base step, atol, rtol. scipy's `_euler_maclaurin_sum`, `_estimate_error` and
    `check_termination` for element u: a value that is not finite is taken as the outermost finite one of its side; the
    first estimate, made of levels 0 .. i4 at once, brings the two before it."""
    var st = w + (a.i0 + u * a.i1)
    if _int(st[TS_STATUS]) != TSS_GOES_ON:
        return
    var at = a.i2
    for k in range(a.i3, a.i4 + 1):  # the levels
        var runs = quad_runs(ts_level_count(k))
        for side in range(2):
            var own = w + (at + (2 * u + side) * runs * TS_RUN)
            var r = runs - 1
            while r >= 0 and disnan(own[r * TS_RUN]):  # the outermost run that holds a valid abscissa
                r -= 1
            if r < 0:
                continue
            own = own + r * TS_RUN
            if side == 0 and dgt(own[0], st[TS_XR]):
                st[TS_XR] = own[0]
                st[TS_FR] = own[1]
                st[TS_WR] = own[2]
            elif side == 1 and dlt(own[0], st[TS_XL]):
                st[TS_XL] = own[0]
                st[TS_FL] = own[1]
                st[TS_WL] = own[2]
        at += a.i5 * 2 * runs * TS_RUN
    var total = D64_ZERO
    var before = D64_ZERO  # without the last level, and without the last two
    var before2 = D64_ZERO
    var peak = D64_ZERO
    var made = 0
    at = a.i2
    for k in range(a.i3, a.i4 + 1):  # the levels, ascending
        var runs = quad_runs(ts_level_count(k))
        before2 = before
        before = total
        for side in range(2):
            var edge = st[TS_FR] if side == 0 else st[TS_FL]
            var own = w + (at + (2 * u + side) * runs * TS_RUN)
            for _ in range(runs):  # the runs, ascending
                total = dadd(total, own[3])
                peak = _larger(peak, own[5])
                if own[4] != D64_ZERO:
                    total = dadd(total, dmul(edge, own[4]))
                    peak = _larger(peak, dmul(dabs(edge), own[6]))
                own = own + TS_RUN
        made += 2 * ts_level_count(k)
        at += a.i5 * 2 * runs * TS_RUN
    var level = a.i4
    var h = dmul(w[a.i6], UInt64(1023 - level) << 52)
    var s = dmul(total, h)
    var s1 = st[TS_S1]
    var s2 = st[TS_S2]
    if _int(st[TS_NIT]) == 0:
        s1 = dmul(before, dmul(D64_TWO, h))
        s2 = dmul(before2, dmul(_FOUR, h))
    else:
        s = dadd(dmul(s1, D64_HALF), s)
    var error = D64_NAN
    var status = TSS_GOES_ON
    if level >= 2:
        var d1 = dabs(dsub(s, s1))
        var d2 = dabs(dsub(s, s2))
        var power = D64_ZERO  # d1 ** (log d1 / log d2)
        if dgt(d1, D64_ZERO):
            power = D64_ONE
            if d2 != D64_ZERO:
                var l = dlog(d1)
                power = dexp(ddiv(dmul(l, l), dlog(d2)))
        elif disnan(d1):
            power = D64_NAN
        var edge = _larger(dabs(dmul(st[TS_FL], st[TS_WL])), dabs(dmul(st[TS_FR], st[TS_WR])))
        error = _larger(_larger(power, dmul(d1, d1)), _larger(dmul(_EPS, peak), edge))
        error = _larger(error, dmul(_EPS, dabs(s)))
        if dlt(d1, error):
            error = d1
        if dlt(error, w[a.i6 + 1]) or dlt(ddiv(error, dabs(s)), w[a.i6 + 2]):
            status = TSS_DONE
    if status != TSS_DONE and not _finite(s):
        status = TSS_VALUE
    st[TS_STATUS] = UInt64(status)
    st[TS_S2] = s1
    st[TS_S1] = s
    st[TS_ERR] = error
    st[TS_NIT] += UInt64(1)
    st[TS_NFEV] += UInt64(made)


# ---------------------------------------------------------------- nsum


@always_inline
def _ns_begin(u: Int, a: QuadArgs, w: PW):
    """QC_NS_BEGIN. i0 the states, i1 their stride, i2 the elements' words (a, b, step, then the program's other inputs),
    i3 their stride, i5 maxterms. scipy's `nsum` up to its four branches; QC_TS_BEGIN starts the integral of the one that
    takes one."""
    var src = w + (a.i2 + u * a.i3)
    var lo = src[0]
    var hi = src[1]
    var step = src[2]
    var st = w + (a.i0 + u * a.i1)
    var ns = st + TS_LEN
    var valid = dge(hi, lo) and _finite(step) and dgt(step, D64_ZERO)
    var terms = ddiv(dsub(hi, lo), step)
    if _finite(terms):
        terms = dfloor(terms)
        hi = dadd(lo, dmul(terms, step))
    var kind = NSK_BOUND
    var mode = TSM_PLAIN
    var count = 0
    if not valid:
        kind = NSK_EMPTY if dlt(hi, lo) else NSK_INVALID
    elif dle(dadd(terms, D64_ONE), dfrom_int(a.i5)):
        kind = NSK_DIRECT
        count = dto_int(terms) + 1
    elif not _finite(lo):
        if _finite(hi):  # toward -inf: the mirrored sum
            mode = TSM_NEGATED
            var held = lo
            lo = dneg(hi)
            hi = dneg(held)
        else:
            mode = TSM_EVEN
            lo = D64_ZERO
    ns[NS_KIND] = UInt64(kind)
    ns[NS_A] = lo
    ns[NS_B] = hi
    ns[NS_STEP] = step
    ns[NS_COUNT] = UInt64(count)
    ns[NS_TOL] = D64_ZERO
    ns[NS_FK] = D64_ZERO
    ns[NS_FB] = D64_ZERO
    ns[NS_SUM] = D64_ZERO
    ns[NS_ERR] = D64_ZERO
    ns[NS_STATUS] = UInt64(0)
    ns[NS_NFEV] = UInt64(0)
    ns[NS_SHORT] = UInt64(0)
    ns[NS_MODE] = UInt64(mode)
    st[TS_STATUS] = UInt64(TSS_IDLE)


@always_inline
def _ns_steps(q: Int, count: Int, most: Int) -> Int:
    """The q-th of scipy's `n_steps`: 1, 2, 4, .., then maxterms."""
    return most if q == count - 1 else 1 << q


@always_inline
def _ns_value(u: Int, a: QuadArgs, plan: PF, w: PW, scr: PF):
    """QC_NS_VALUE. QC_NS_BEGIN's words, i4 the program's other inputs' count, i6 the values of an element n, i7 the
    values, i9 the plan's place. Unit e n + i. i11 1, a block of the sum: term i8 + i, i8 the block's first; i11 0, the
    search for the last term summed: the terms n / 2 places away, then the ones after them."""
    var n = a.i6
    var e = u // n
    var ns = w + (a.i0 + e * a.i1 + TS_LEN)
    var i = u - e * n
    var after = False
    if a.i11 != 0:
        i += a.i8
        if i >= _int(ns[NS_COUNT]):
            return
    else:
        if _int(ns[NS_KIND]) != NSK_BOUND:
            return
        after = i >= n // 2
        i = _ns_steps(i - n // 2 if after else i, n // 2, a.i5)
    var x = dadd(ns[NS_A], dmul(dfrom_int(i), ns[NS_STEP]))
    if after:
        x = dadd(x, ns[NS_STEP])
    _load_tail(scr, 1, w + (a.i2 + e * a.i3 + 3), a.i4)
    w[a.i7 + u] = _value(plan + a.i9, scr, x, _int(ns[NS_MODE]))


@always_inline
def _ns_pick(u: Int, a: QuadArgs, plan: PF, w: PW, scr: PF):
    """QC_NS_PICK. QC_NS_VALUE's words, i6 the places searched, i8 the settings (the base step, atol, rtol). scipy's `_integral_bound` from the
    lower bound of the sum to the term the integral starts at."""
    var st = w + (a.i0 + u * a.i1)
    var ns = st + TS_LEN
    if _int(ns[NS_KIND]) != NSK_BOUND:
        return
    var status = _int(st[TS_STATUS])
    if status == TSS_GOES_ON:
        status = TSS_LIMIT
    var tol = dadd(w[a.i8 + 1], dmul(w[a.i8 + 2], st[TS_S1]))
    if status == TSS_VALUE:
        tol = D64_NAN
    var own = w + (a.i7 + u * 2 * a.i6)
    var early = 0
    for q in range(a.i6):  # the places searched
        if dgt(own[q], tol) or dgt(own[a.i6 + q], own[q]):
            early += 1
    var at = min(early, a.i6 - 1)
    var count = _ns_steps(at, a.i6, a.i5)
    var made = _int(st[TS_NFEV]) + 2 * a.i6
    ns[NS_FB] = D64_ZERO
    if _finite(ns[NS_B]):
        _load_tail(scr, 1, w + (a.i2 + u * a.i3 + 3), a.i4)
        ns[NS_FB] = _value(plan + a.i9, scr, ns[NS_B], _int(ns[NS_MODE]))
        made += 1
    ns[NS_TOL] = tol
    ns[NS_FK] = own[at]
    ns[NS_COUNT] = UInt64(count)
    ns[NS_STATUS] = UInt64(status)
    ns[NS_SHORT] = UInt64(1 if early == a.i6 else 0)
    ns[NS_NFEV] = UInt64(made)
    st[TS_STATUS] = UInt64(TSS_IDLE)


@always_inline
def _ns_fold(u: Int, a: QuadArgs, w: PW):
    """QC_NS_FOLD. QC_NS_VALUE's words of a block, i10 the runs' sums. Unit e runs + r."""
    var runs = quad_runs(a.i6)
    var e = u // runs
    var ns = w + (a.i0 + e * a.i1 + TS_LEN)
    var r = u - e * runs
    var total = D64_ZERO
    var stop = min(min((r + 1) * QUAD_RUN, a.i6), _int(ns[NS_COUNT]) - a.i8)
    for i in range(r * QUAD_RUN, stop):  # the run's terms, ascending
        total = dadd(total, w[a.i7 + e * a.i6 + i])
    w[a.i10 + u] = total


@always_inline
def _ns_gather(u: Int, a: QuadArgs, w: PW):
    """QC_NS_GATHER. QC_NS_FOLD's words. Element u's runs, ascending, into its sum."""
    var ns = w + (a.i0 + u * a.i1 + TS_LEN)
    var runs = quad_runs(a.i6)
    var left = _int(ns[NS_COUNT]) - a.i8
    if left <= 0:
        return
    var total = ns[NS_SUM]
    for r in range(min(runs, quad_runs(left))):  # the runs, ascending
        total = dadd(total, w[a.i10 + u * runs + r])
    ns[NS_SUM] = total


@always_inline
def _ts_start(u: Int, a: QuadArgs, plan: PF, w: PW, scr: PF):
    """QC_TS_BEGIN. i0 the states, i1 their stride, i2 the elements' words (a, b, nsum's step, then the program's other
    inputs), i3 their stride, i4 those inputs' count, i9 the plan's place. i5 0: tanhsinh's integral from a to b. i5 1:
    nsum's over the whole of a series, the lower bound of its sum. i5 2: nsum's from the first term left out; none when
    the lower bound or the sum is not finite (scipy's NaN limit)."""
    var st = w + (a.i0 + u * a.i1)
    var src = w + (a.i2 + u * a.i3)
    var lo = src[0]
    var hi = src[1]
    var mode = TSM_PLAIN
    var tail = src + 2
    if a.i5 != 0:
        var ns = st + TS_LEN
        if _int(ns[NS_KIND]) != NSK_BOUND:
            return
        lo = ns[NS_A]
        hi = ns[NS_B]
        mode = _int(ns[NS_MODE])
        tail = src + 3
        if a.i5 == 2:
            if ns[NS_SUM] == D64_INF:
                ns[NS_STATUS] = UInt64(TSS_VALUE)
            lo = dadd(lo, dmul(dfrom_int(_int(ns[NS_COUNT])), ns[NS_STEP]))
            if _int(ns[NS_STATUS]) == TSS_VALUE:
                lo = D64_NAN
    _ts_begin(st, lo, hi, mode, tail, a.i4, plan + a.i9, scr)


@always_inline
def _ns_end(u: Int, a: QuadArgs, w: PW):
    """QC_NS_END. i0 the states, i1 their stride. scipy's answers of its branches."""
    var st = w + (a.i0 + u * a.i1)
    var ns = st + TS_LEN
    var kind = _int(ns[NS_KIND])
    var made = 1
    if kind == NSK_INVALID:
        ns[NS_SUM] = D64_NAN
        ns[NS_ERR] = D64_NAN
        ns[NS_STATUS] = UInt64(1)
    elif kind == NSK_DIRECT:
        made += _int(ns[NS_COUNT])
        ns[NS_ERR] = dmul(_EPS, dabs(ns[NS_SUM]))
        if not _finite(ns[NS_SUM]):
            ns[NS_STATUS] = UInt64(TSS_VALUE)
    elif kind == NSK_BOUND:
        var left = ns[NS_SUM]
        var half_k = dmul(ns[NS_FK], D64_HALF)
        var half_b = dmul(ns[NS_FB], D64_HALF)
        ns[NS_SUM] = dadd(dadd(dadd(left, ddiv(st[TS_S1], ns[NS_STEP])), half_k), half_b)
        ns[NS_ERR] = dsub(dadd(dadd(dmul(_EPS, dabs(left)), ddiv(st[TS_ERR], ns[NS_STEP])), half_k), half_b)
        var own = _int(ns[NS_NFEV]) + _int(ns[NS_COUNT]) + _int(st[TS_NFEV])
        made += 2 * own if _int(ns[NS_MODE]) == TSM_EVEN else own
        if _int(ns[NS_STATUS]) != TSS_VALUE:
            var status = _int(st[TS_STATUS])
            if status == TSS_GOES_ON:
                status = TSS_LIMIT
            if status == TSS_DONE and _int(ns[NS_SHORT]) != 0:
                status = 4
            ns[NS_STATUS] = UInt64(status)
    ns[NS_NFEV] = UInt64(made)


# ---------------------------------------------------------------- a piecewise polynomial


@always_inline
def _ppoly(u: Int, a: QuadArgs, w: PW):
    """QC_PPOLY. scipy's PPoly at one x for one of the values a piece holds. i0 the coefficients, (i4, i5, i6): the
    powers, the highest first, the pieces, the values; i1 the i5 + 1 breakpoints, ascending, i2 the x, i3 the answers;
    i7 the order of the derivative; i8 what an x outside takes: 1 the end piece, 0 NaN, 2 its place in the period.
    Unit q i6 + v."""
    var q = u // a.i6
    var x = w[a.i2 + q]
    var breaks = w + a.i1
    var first = breaks[0]
    var last = breaks[a.i5]
    if a.i8 == 2:
        var span = dsub(last, first)
        var away = dsub(x, first)
        x = dadd(first, dsub(away, dmul(dfloor(ddiv(away, span)), span)))
    if disnan(x) or (a.i8 == 0 and (dlt(x, first) or dgt(x, last))):
        w[a.i3 + u] = D64_NAN
        return
    var low = 0  # the last piece that begins at or before x, the first or the last one for an x outside
    var high = a.i5
    while high - low > 1:  # the halvings of the pieces
        var middle = (low + high) // 2
        if dle(breaks[middle], x):
            low = middle
        else:
            high = middle
    var z = dsub(x, breaks[low])
    var own = w + (a.i0 + low * a.i6 + (u - q * a.i6))
    var v = D64_ZERO
    for which in range(a.i4 - a.i7):  # Horner's steps
        var power = a.i4 - 1 - which
        var c = own[which * a.i5 * a.i6]
        for k in range(a.i7):  # the derivative's factor of this power
            c = dmul(c, dfrom_int(power - k))
        v = dadd(dmul(v, z), c)
    w[a.i3 + u] = v


# ---------------------------------------------------------------- the one function a launch runs


@always_inline
def quad_cell[CELL: Int](u: Int, a: QuadArgs, plan: PF, w: PW, x: PF, scr: PF):
    """Unit u of the launch CELL (optimize/quad_words.mojo QC_*): plan the programs, w the column's work words, x its
    sample, scr the words one evaluation holds."""
    comptime if CELL == QC_POINTS:
        _point(u, a, plan, w, scr)
    elif CELL == QC_AT:
        _at(u, a, plan, w, scr)
    elif CELL == QC_SAMPLE:
        _sample(u, a, plan, w, x, scr)
    elif CELL == QC_RUN:
        _run(u, a, w)
    elif CELL == QC_SUM:
        _sum(u, a, w)
    elif CELL == QC_LEGENDRE:
        _legendre(u, a, w)
    elif CELL == QC_SPREAD:
        _spread(u, a, w)
    elif CELL == QC_TS_PAIR:
        _ts_pair(u, a, w)
    elif CELL == QC_TS_BEGIN:
        _ts_start(u, a, plan, w, scr)
    elif CELL == QC_TS_POINT:
        _ts_point(u, a, plan, w, scr)
    elif CELL == QC_TS_RUN:
        _ts_run(u, a, w)
    elif CELL == QC_TS_STEP:
        _ts_step(u, a, w)
    elif CELL == QC_NS_BEGIN:
        _ns_begin(u, a, w)
    elif CELL == QC_NS_VALUE:
        _ns_value(u, a, plan, w, scr)
    elif CELL == QC_NS_PICK:
        _ns_pick(u, a, plan, w, scr)
    elif CELL == QC_NS_FOLD:
        _ns_fold(u, a, w)
    elif CELL == QC_NS_GATHER:
        _ns_gather(u, a, w)
    elif CELL == QC_NS_END:
        _ns_end(u, a, w)
    elif CELL == QC_PPOLY:
        _ppoly(u, a, w)
    elif CELL >= BV_FIRST:
        bvp_cell[CELL](u, a, plan, w, scr)
    else:
        # QC_FIELD: rows of i3 words (0: one), written from i2 on, one after another; word c of row r is read at
        # i0 + r i1 + c i4
        var row = u // max(a.i3, 1)
        w[a.i2 + u] = w[a.i0 + row * a.i1 + (u - row * max(a.i3, 1)) * a.i4]
