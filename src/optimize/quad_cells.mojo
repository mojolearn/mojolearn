# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ARITHMETIC OF THE QUADRATURE FUNCTIONS (lane w751), written once: one function a launch, one thread or one step of
a host task a unit (`quad_cell`), called by the device kernel (optimize/device_quad.mojo) and the host column
(optimize/host/host_quad.mojo). The words it reads and writes are optimize/quad_words.mojo's.

THE INTEGRAND is a saved program evaluated in binary64 (usermodel/eval.mojo over 64-bit words, lane w763): the abscissas,
the program's operations, the weights and the sums are all float64 words (core/d64_words.mojo: the double unit on the
host, NVIDIA and AMD, the correctly rounded integer arithmetic on Apple), each sum in one fixed order.

A PROGRAM THAT CALLS THE LIBRARY has no such evaluation: the launches that evaluate one are then run twice, EV_ASK and EV_TAKE
(optimize/points_asked_cells.mojo; the columns that do it: optimize/quad_asked.mojo). The first pass of a body ends at its evaluations.

No allocation, no module state."""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_TWO, D64_HALF, D64_NAN, D64_INF, dadd, dsub, dmul, ddiv, dabs, dneg, dlt, dle, dgt, dge,
    deq, dexp, dlog, dfloor, disnan, dfrom_int, dto_int,
)
from core.special_orth_d64 import sx_nodes_legendre
from core.spline_cells import pw_axis_word, pw_horner, pw_segment
from optimize.bvp_cells import BV_FIRST, BV_JAC, bvp_cell
from core.special_d64 import sd_logaddexp
from optimize.quad_answer_cells import (  # lane w1318
    answer_numbers_unit, answer_qmc_unit, answer_scaled_unit, answer_wholes_unit,
)
from optimize.points_asked_cells import EV_ASK, EV_PLAN, pa_begin, pa_forward
from optimize.quad_log_cells import (
    LOG_EPS, LOG_HALF, LOG_ZERO, LogSum, log_gap, log_lift_unit, log_peak_unit,
)
from optimize.quad_words import (
    CELL_DIM, QT_NONE, QT_UP, QT_DOWN, QT_FOLD, QR_TABLE, QR_PRODUCT, QR_CELL, QUAD_RUN, RUN_WORDS, SUM_WORDS, QuadArgs,
    QC_POINTS, QC_AT, QC_SAMPLE, QC_RUN, QC_SUM, QC_LEGENDRE, QC_SPREAD, QC_TS_PAIR, QC_TS_BEGIN, QC_TS_POINT, QC_TS_RUN,
    QC_TS_STEP, QC_NS_BEGIN, QC_NS_VALUE, QC_NS_PICK, QC_NS_FOLD, QC_NS_GATHER, QC_NS_END, QC_PPOLY, QC_LOG_LIFT,
    QC_LOG_PEAK, QC_LOGS, QC_KEPT_WEIGHT, QC_MEETS, QC_PICKS, QC_RISING, QUAD_KEPT_NODES, QUAD_MEETS_RUN, QUAD_PRODUCT_KEPT, QC_ANSWER_NUMBERS, QC_ANSWER_QMC, QC_ANSWER_SCALED, QC_ANSWER_WHOLES,
    QC_AXIS, TS_STATUS, TS_A, TS_B, TS_A0, TS_FORM, TS_FLIP, TS_MODE, TS_XR, TS_FR, TS_WR, TS_XL, TS_FL, TS_WL, TS_S1, TS_S2,
    TS_ERR, TS_NFEV, TS_NIT, TS_LEN, TSS_DONE, TSS_GOES_ON, TSS_LIMIT, TSS_VALUE, TSS_IDLE, TSF_PLAIN, TSF_LINE, TSF_UP,
    TSF_DOWN, TSM_PLAIN, TSM_NEGATED, TSM_EVEN, TS_RUN, NS_KIND, NS_A, NS_B, NS_STEP, NS_COUNT, NS_TOL, NS_FK,
    NS_FB, NS_SUM, NS_ERR, NS_STATUS, NS_NFEV, NS_SHORT, NS_MODE, NSK_INVALID, NSK_EMPTY, NSK_DIRECT, NSK_BOUND,
    ts_level_count, quad_runs,
)
from usermodel.eval import um_header, um_ref
from usermodel.words import UH_OUT

comptime PW = MutPointer[UInt64, MutAnyOrigin]

#: sqrt of the smallest normal double: below it scipy takes the value of an infinite range's integrand as 0
comptime _T_MIN = UInt64(0x2000000000000000)
comptime _PI_2 = UInt64(0x3FF921FB54442D18)
comptime _EPS = UInt64(0x3CB0000000000000)  # 2^-52, the epsilon of the values' float64
comptime _FOUR = UInt64(0x4010000000000000)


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
def _load_tail(scr: PW, at: Int, tail: PW, count: Int):
    """The program's inputs after the abscissas: its inputs hold the first scratch words in order (usermodel/lower.mojo
    allocates them first), and no instruction writes them."""
    for k in range(count):  # the program's other inputs
        scr[unsafe_offset=at + k] = tail[unsafe_offset=k]


# ---------------------------------------------------------------- a rule's values and sums


@always_inline
def _point[EV: Int](u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """QC_POINTS. i0 the cells, i1 the values (n m words a cell), i2 d, i3 the tail's words, i4 n, i5 m, i6 the rule's
    kind, i7 n1, i8 the rule's words, i9 the plan's place. Unit c n + j: the m outputs at node j of cell c."""
    var d = a.i2
    var n = a.i4
    var m = a.i5
    var c = u // n
    var cell = w.unsafe_offset(a.i0 + c * (CELL_DIM * d + a.i3))
    var rule = w.unsafe_offset(a.i8)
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
        var own = cell.unsafe_offset(CELL_DIM * i)
        var t = dadd(own[unsafe_offset=0], dmul(own[unsafe_offset=1], rule[unsafe_offset=at]))
        var x = t
        var change = _int(own[unsafe_offset=3])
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
                    x = dadd(own[unsafe_offset=2], y)
                elif change == QT_DOWN:
                    x = dsub(own[unsafe_offset=2], y)
                factor = ddiv(ddiv(factor, t), t)
                fold = change == QT_FOLD
        scr[unsafe_offset=i] = x
        i -= 1
    var dst = w.unsafe_offset(a.i1 + u * m)
    if zero:
        for e in range(m):  # the outputs
            dst[unsafe_offset=e] = D64_ZERO
        return
    _load_tail(scr, d, cell.unsafe_offset(CELL_DIM * d), a.i3)
    var pl = plan.unsafe_offset(a.i9)
    var y = um_ref[DType.uint64](pl, scr, um_header[DType.uint64](pl, UH_OUT))
    for side in range(2 if fold else 1):  # x, then -x (one copy of the evaluator in the kernel)
        if side == 1:
            scr[unsafe_offset=0] = dneg(scr[unsafe_offset=0])
        pa_forward[EV, DType.uint64](pl, scr, side)
        comptime if EV == EV_ASK:
            continue
        if side == 0:
            for e in range(m):  # the outputs
                dst[unsafe_offset=e] = y[unsafe_offset=e]
        else:
            for e in range(m):  # the outputs
                dst[unsafe_offset=e] = dadd(dst[unsafe_offset=e], y[unsafe_offset=e])
    comptime if EV == EV_ASK:
        return
    if factor != D64_ONE:
        for e in range(m):  # the outputs
            dst[unsafe_offset=e] = dmul(dst[unsafe_offset=e], factor)


@always_inline
def _at[EV: Int](u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """QC_AT. i0 the inputs (i3 words a unit), i1 the values (i5 a unit), i9 the plan's place."""
    _load_tail(scr, 0, w.unsafe_offset(a.i0 + u * a.i3), a.i3)
    var pl = plan.unsafe_offset(a.i9)
    pa_forward[EV, DType.uint64](pl, scr, 0)
    comptime if EV == EV_ASK:
        return
    var y = um_ref[DType.uint64](pl, scr, um_header[DType.uint64](pl, UH_OUT))
    for e in range(a.i5):  # the outputs
        w[unsafe_offset=a.i1 + u * a.i5 + e] = y[unsafe_offset=e]


@always_inline
def _sample[EV: Int](u: Int, a: QuadArgs, plan: PW, w: PW, x: PW, scr: PW):
    """QC_SAMPLE. The sample's point u, d numbers of [0, 1): i0 the lower limits (d words), then the widths (d), then the
    tail (i3 words); i1 the values, i2 d, i9 the plan's place."""
    var d = a.i2
    var box = w.unsafe_offset(a.i0)
    for i in range(d):  # the variables
        scr[unsafe_offset=i] = dadd(dmul(x[unsafe_offset=u * d + i], box[unsafe_offset=d + i]), box[unsafe_offset=i])
    _load_tail(scr, d, box.unsafe_offset(2 * d), a.i3)
    var pl = plan.unsafe_offset(a.i9)
    pa_forward[EV, DType.uint64](pl, scr, 0)
    comptime if EV == EV_ASK:
        return
    w[unsafe_offset=a.i1 + u] = um_ref[DType.uint64](pl, scr, um_header[DType.uint64](pl, UH_OUT))[unsafe_offset=0]


@always_inline
def _weight[MAKES: Bool = False](a: QuadArgs, w: PW, c: Int, j: Int, lower: Bool) -> D64:
    """Node j's weight, or its lower rule's. MAKES: of a product rule the product itself, where it is kept too."""
    var n = a.i4
    if a.i6 == QR_TABLE:
        return w[unsafe_offset=a.i8 + n * a.i2 + (n if lower else 0) + j]
    if a.i6 == QR_PRODUCT:
        comptime if QUAD_PRODUCT_KEPT and not MAKES:
            if n <= QUAD_KEPT_NODES:
                return w[unsafe_offset=a.i8 + 3 * a.i7 + (n if lower else 0) + j]
        var own = w.unsafe_offset(a.i8 + (2 * a.i7 if lower else a.i7))
        var rest = j
        var v = D64_ONE
        for _ in range(a.i2):  # the dimensions, last first
            var up = rest // a.i7
            v = dmul(v, own[unsafe_offset=rest - up * a.i7])
            rest = up
        return v
    if a.i6 == QR_CELL:
        return w[unsafe_offset=a.i11 + (3 * c + (2 if lower else 1)) * n + j]
    return D64_ZERO if lower else D64_ONE


@always_inline
def _kept_weight(u: Int, a: QuadArgs, w: PW):
    """QC_KEPT_WEIGHT. A rule's words as QC_POINTS has them (i2, i4, i6, i7, i8). Unit u < n: node u's weight; n + u: its lower
    rule's; behind the rule's own words, where `_weight` reads them."""
    w[unsafe_offset=a.i8 + 3 * a.i7 + u] = _weight[True](a, w, 0, u % a.i4, u >= a.i4)


@always_inline
def _weighted(a: QuadArgs, w: PW, c: Int, e: Int, j: Int) -> D64:
    """The value the sums take at node j of output e of cell c."""
    var v = w[unsafe_offset=a.i1 + (c * a.i4 + j) * a.i5 + e]
    if a.i6 == QR_CELL:
        return dmul(v, w[unsafe_offset=a.i11 + 3 * c * a.i4 + j])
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
    dst[unsafe_offset=0] = high
    dst[unsafe_offset=1] = low
    dst[unsafe_offset=2] = size


@always_inline
def _run(u: Int, a: QuadArgs, w: PW):
    """QC_RUN. QC_POINTS's words, i10 the runs' words, i11 the cells' own weights. Unit (c m + e) runs + r."""
    var runs = quad_runs(a.i4)
    var o = u // runs
    var c = o // a.i5
    _fold(a, w, c, o - c * a.i5, u - o * runs, w.unsafe_offset(a.i10 + u * RUN_WORDS))


@always_inline
def _sum(u: Int, a: QuadArgs, w: PW):
    """QC_SUM. QC_RUN's words, i12 the answers. Unit c m + e: the runs met ascending; one run is summed here."""
    var c = u // a.i5
    var e = u - c * a.i5
    var dst = w.unsafe_offset(a.i12 + u * SUM_WORDS)
    var runs = quad_runs(a.i4)
    if runs > 1:
        var src = w.unsafe_offset(a.i10 + u * runs * RUN_WORDS)
        for k in range(RUN_WORDS):  # the three sums
            var s = D64_ZERO
            for r in range(runs):  # the runs, ascending
                s = dadd(s, src[unsafe_offset=r * RUN_WORDS + k])
            dst[unsafe_offset=k] = s
        dst[unsafe_offset=3] = D64_ZERO
        return
    _fold(a, w, c, e, 0, dst)
    var middle = dmul(dst[unsafe_offset=0], D64_HALF)
    var spread = D64_ZERO
    for j in range(a.i4):  # the nodes, ascending
        spread = dadd(spread, dmul(_weight(a, w, c, j, False), dabs(dsub(_weighted(a, w, c, e, j), middle))))
    dst[unsafe_offset=3] = spread


@always_inline
def _legendre(u: Int, a: QuadArgs, w: PW):
    """QC_LEGENDRE. i0 n, i1 the nodes, i2 the weights (n words each). Node u of the Gauss-Legendre rule of n nodes, ascending:
    core/special_orth_d64.mojo's, the one body of these nodes."""
    var node = sx_nodes_legendre(a.i0, u, D64_ONE)
    w[unsafe_offset=a.i1 + u] = node[0]
    w[unsafe_offset=a.i2 + u] = node[1]


@always_inline
def _spread(u: Int, a: QuadArgs, w: PW):
    """QC_SPREAD. i0 the geometry (integers): the answer's rank, its 8 extents, then 9 words a source: its place and its
    strides, 0 along an axis it repeats on; i1 the sources, i2 the elements' words, i3 their count an element, i4 the
    first element. Element i4 + u takes one word of each source."""
    var g = w.unsafe_offset(a.i0)
    var rank = _int(g[unsafe_offset=0])
    for s in range(a.i1):  # the sources
        var own = g.unsafe_offset(9 + 9 * s)
        var at = _int(own[unsafe_offset=0])
        var rest = a.i4 + u
        var k = rank - 1
        while k >= 0:  # the axes, last first
            var up = rest // _int(g[unsafe_offset=1 + k])
            at += (rest - up * _int(g[unsafe_offset=1 + k])) * _int(own[unsafe_offset=1 + k])
            rest = up
            k -= 1
        w[unsafe_offset=a.i2 + u * a.i3 + s] = w[unsafe_offset=at]


# ---------------------------------------------------------------- tanhsinh


@always_inline
def _value[LOG: Bool = False, EV: Int = EV_PLAN](plan: PW, scr: PW, x: D64, mode: Int, which: Int = 0) -> D64:
    """The program at x by the element's mode (TSM_*), its value `which`; its other inputs are loaded. LOG: the program
    answers logarithms, and so does this. EV_ASK: no value; the caller leaves."""
    var y = um_ref[DType.uint64](plan, scr, um_header[DType.uint64](plan, UH_OUT)).unsafe_offset(which)
    var v = D64_ZERO
    for side in range(2 if mode == TSM_EVEN else 1):  # x or -x, or both (one copy of the evaluator in the kernel)
        scr[unsafe_offset=0] = dneg(x) if side == 1 or mode == TSM_NEGATED else x
        pa_forward[EV, DType.uint64](plan, scr, side)
        comptime if EV == EV_ASK:
            continue
        v = y[unsafe_offset=0] if side == 0 else _plus[LOG](v, y[unsafe_offset=0])
    if mode == TSM_EVEN and deq(x, D64_ZERO):
        v = _times[LOG](v, D64_HALF, LOG_HALF)
    return v


# LOG (tanhsinh and nsum with log=True, lane w829): every value, sum and error is held as its logarithm


@always_inline
def _zero[LOG: Bool]() -> D64:
    return LOG_ZERO if LOG else D64_ZERO


@always_inline
def _plus[LOG: Bool](x: D64, y: D64) -> D64:
    """x + y."""
    comptime if LOG:
        return sd_logaddexp(x, y)
    else:
        return dadd(x, y)


@always_inline
def _times[LOG: Bool](x: D64, by: D64, log_by: D64) -> D64:
    """x by, whose logarithm is `log_by`."""
    comptime if LOG:
        return dadd(x, log_by)
    else:
        return dmul(x, by)


@always_inline
def _weigh[LOG: Bool](x: D64, by: D64) -> D64:
    """x by, a positive number that is not held as its logarithm."""
    comptime if LOG:
        return dadd(x, dlog(by))
    else:
        return dmul(x, by)


@always_inline
def _apart[LOG: Bool](x: D64, y: D64) -> D64:
    """|x - y|."""
    comptime if LOG:
        return log_gap(x, y)
    else:
        return dabs(dsub(x, y))


@always_inline
def _size[LOG: Bool](x: D64) -> D64:
    """|x| (what a logarithm stands for is positive)."""
    comptime if LOG:
        return x
    else:
        return dabs(x)


@always_inline
def _is_number[LOG: Bool](x: D64) -> Bool:
    """Whether x stands for a finite number (a logarithm of -inf is 0's)."""
    comptime if LOG:
        return dlt(x, D64_INF)
    else:
        return _finite(x)


@always_inline
def _ts_pair(u: Int, a: QuadArgs, w: PW):
    """QC_TS_PAIR. i0 the pairs, i1 the level, i2 the base step's word. scipy's `_compute_pair`: the complement of the
    abscissa 1 - tanh(pi/2 sinh(j h)) and its weight, for the j that the level adds; level 0's j = 0 is taken from both
    sides, so half its weight."""
    var k = a.i1
    var j = u if k == 0 else 2 * u + 1
    var h = dmul(w[unsafe_offset=a.i2], UInt64(1023 - k) << 52)
    var e = dexp(dmul(dfrom_int(j), h))
    var back = ddiv(D64_ONE, e)
    var u1 = dmul(_PI_2, dmul(D64_HALF, dadd(e, back)))
    var u2 = dmul(_PI_2, dmul(D64_HALF, dsub(e, back)))
    var e2 = dexp(u2)
    var ch = dmul(D64_HALF, dadd(e2, ddiv(D64_ONE, e2)))
    var weight = ddiv(ddiv(u1, ch), ch)
    if k == 0 and u == 0:
        weight = dmul(weight, D64_HALF)
    w[unsafe_offset=a.i0 + 2 * u] = ddiv(D64_ONE, dmul(e2, ch))
    w[unsafe_offset=a.i0 + 2 * u + 1] = weight


@always_inline
def _ts_begin[LOG: Bool = False, EV: Int = EV_PLAN](st: PW, a_in: D64, b_in: D64, mode: Int, tail: PW, count: Int, plan: PW,
                                                    scr: PW, which: Int = 0):
    """scipy's `_transform_integrals` and the state before the first estimate: the value at the middle is asked for
    first (scipy's `eim._initialize`), a NaN there ends the element. `which`: the program's value that is integrated."""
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
    var bad = disnan(a) or disnan(b) or disnan(_value[LOG, EV](plan, scr, middle, mode, which))
    comptime if EV == EV_ASK:
        return
    var form = TSF_PLAIN
    var flip = 0
    var status = TSS_VALUE if bad else TSS_GOES_ON
    var sum = D64_NAN if bad else _zero[LOG]()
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
    st[unsafe_offset=TS_A0] = D64_ZERO
    if _infinite(a) and _infinite(b):
        form = TSF_LINE
        a = dneg(D64_ONE)
        b = D64_ONE
    elif _infinite(a):
        form = TSF_DOWN
        st[unsafe_offset=TS_A0] = dneg(b)
        a = D64_ZERO
        b = D64_ONE
    elif _infinite(b):
        form = TSF_UP
        st[unsafe_offset=TS_A0] = a
        a = D64_ZERO
        b = D64_ONE
    st[unsafe_offset=TS_STATUS] = UInt64(status)
    st[unsafe_offset=TS_A] = a
    st[unsafe_offset=TS_B] = b
    st[unsafe_offset=TS_FORM] = UInt64(form)
    st[unsafe_offset=TS_FLIP] = UInt64(flip)
    st[unsafe_offset=TS_MODE] = UInt64(mode)
    st[unsafe_offset=TS_XR] = dneg(D64_INF)
    st[unsafe_offset=TS_FR] = D64_NAN
    st[unsafe_offset=TS_WR] = D64_ZERO
    st[unsafe_offset=TS_XL] = D64_INF
    st[unsafe_offset=TS_FL] = D64_NAN
    st[unsafe_offset=TS_WL] = D64_ZERO
    st[unsafe_offset=TS_S1] = sum
    st[unsafe_offset=TS_S2] = _zero[LOG]()
    st[unsafe_offset=TS_ERR] = error
    st[unsafe_offset=TS_NFEV] = UInt64(1)
    st[unsafe_offset=TS_NIT] = UInt64(0)


@always_inline
def _ts_abscissa(st: PW, side: Int, complement: D64) -> D64:
    """Side 0 the right one, counted from b, side 1 the left one, from a."""
    var part = dmul(dmul(dsub(st[unsafe_offset=TS_B], st[unsafe_offset=TS_A]), D64_HALF), complement)
    return dsub(st[unsafe_offset=TS_B], part) if side == 0 else dadd(st[unsafe_offset=TS_A], part)


@always_inline
def _ts_inside(st: PW, x: D64) -> Bool:
    """Whether x is strictly inside the limits: a limit itself is no abscissa."""
    return dgt(x, st[unsafe_offset=TS_A]) and dlt(x, st[unsafe_offset=TS_B])


@always_inline
def _ts_change(st: PW, form: Int, x: D64, mut at: D64, mut factor: D64):
    """Where the integrand is taken for abscissa x of an infinite range, and what multiplies it there (TSF_PLAIN: x itself,
    as `at` and `factor` hold)."""
    if form == TSF_LINE:
        var gap = dmul(dsub(D64_ONE, x), dadd(D64_ONE, x))
        at = ddiv(x, gap)
        factor = ddiv(ddiv(dadd(D64_ONE, dmul(x, x)), gap), gap)
    elif form != TSF_PLAIN:
        at = dadd(dsub(ddiv(D64_ONE, x), D64_ONE), st[unsafe_offset=TS_A0])
        if form == TSF_DOWN:
            at = dneg(at)
        factor = ddiv(ddiv(D64_ONE, x), x)


@always_inline
def _ts_point[LOG: Bool, PICK: Bool, EV: Int](u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """QC_TS_POINT. i0 the states, i1 their stride, i2 the elements' other inputs, i3 their stride, i4 their count,
    i5 the level's pairs, i6 the abscissas of a side n, i7 the values, i9 the plan's place. Unit (2 e + side) n + j.
    PICK: the word after an element's other inputs is the number of its value of the program (a float64)."""
    var n = a.i6
    var o = u // n
    var e = o // 2
    var st = w.unsafe_offset(a.i0 + e * a.i1)
    if _int(st[unsafe_offset=TS_STATUS]) != TSS_GOES_ON:
        return
    var x = _ts_abscissa(st, o - 2 * e, w[unsafe_offset=a.i5 + 2 * (u - o * n)])
    if not _ts_inside(st, x):
        return
    var form = _int(st[unsafe_offset=TS_FORM])
    var factor = D64_ONE
    var at = x
    _ts_change(st, form, x, at, factor)
    var tail = w.unsafe_offset(a.i2 + e * a.i3)
    _load_tail(scr, 1, tail, a.i4)
    var which = 0
    comptime if PICK:
        which = dto_int(tail[unsafe_offset=a.i4])
    var v = _value[LOG, EV](plan.unsafe_offset(a.i9), scr, at, _int(st[unsafe_offset=TS_MODE]), which)
    comptime if EV == EV_ASK:
        return
    w[unsafe_offset=a.i7 + u] = _weigh[LOG](v, factor) if form != TSF_PLAIN else v


@always_inline
def _ts_run[LOG: Bool](u: Int, a: QuadArgs, w: PW):
    """QC_TS_RUN. QC_TS_POINT's words, i8 the runs' words. Unit (2 e + side) runs + r: TS_RUN words. The abscissas go
    outward with j, so a run's last valid one is its outermost."""
    var n = a.i6
    var runs = quad_runs(n)
    var o = u // runs
    var e = o // 2
    var st = w.unsafe_offset(a.i0 + e * a.i1)
    if _int(st[unsafe_offset=TS_STATUS]) != TSS_GOES_ON:
        return
    var r = u - o * runs
    var alpha = dmul(dsub(st[unsafe_offset=TS_B], st[unsafe_offset=TS_A]), D64_HALF)
    var last_x = D64_NAN
    var last_f = D64_NAN
    var last_w = D64_ZERO
    var total = D64_ZERO
    var logs = LogSum()  # LOG: the total
    var lost = D64_ZERO
    var peak = _zero[LOG]()
    var lost_peak = D64_ZERO
    for j in range(r * QUAD_RUN, min((r + 1) * QUAD_RUN, n)):  # the run's abscissas
        var x = _ts_abscissa(st, o - 2 * e, w[unsafe_offset=a.i5 + 2 * j])
        var weight = dmul(w[unsafe_offset=a.i5 + 2 * j + 1], alpha)
        if weight == D64_ZERO or not _ts_inside(st, x):
            continue
        var f = w[unsafe_offset=a.i7 + o * n + j]
        if _is_number[LOG](f):
            var term = _weigh[LOG](f, weight)
            comptime if LOG:
                logs.add(term)
            else:
                total = dadd(total, term)
            if dgt(_size[LOG](term), peak):
                peak = _size[LOG](term)
            last_x = x
            last_f = f
            last_w = weight
        else:
            lost = dadd(lost, weight)
            if dgt(weight, lost_peak):
                lost_peak = weight
    var dst = w.unsafe_offset(a.i8 + u * TS_RUN)
    dst[unsafe_offset=0] = last_x
    dst[unsafe_offset=1] = last_f
    dst[unsafe_offset=2] = last_w
    dst[unsafe_offset=3] = logs.value() if LOG else total
    dst[unsafe_offset=4] = lost
    dst[unsafe_offset=5] = peak
    dst[unsafe_offset=6] = lost_peak


@always_inline
def _larger(x: D64, y: D64) -> D64:
    """numpy's `maximum`: a NaN stays."""
    if disnan(x) or disnan(y):
        return D64_NAN
    return y if dlt(x, y) else x


@always_inline
def _ts_step[LOG: Bool](u: Int, a: QuadArgs, w: PW):
    """QC_TS_STEP. i0 the states, i1 their stride, i2 the runs' words of the levels i3 .. i4, one after another, i5 the
    elements, i6 the settings: the base step, atol, rtol. scipy's `_euler_maclaurin_sum`, `_estimate_error` and
    `check_termination` for element u: a value that is not finite is taken as the outermost finite one of its side; the
    first estimate, made of levels 0 .. i4 at once, brings the two before it. LOG: atol, rtol and what the state holds of
    sums and errors are logarithms."""
    var st = w.unsafe_offset(a.i0 + u * a.i1)
    if _int(st[unsafe_offset=TS_STATUS]) != TSS_GOES_ON:
        return
    var at = a.i2
    for k in range(a.i3, a.i4 + 1):  # the levels
        var runs = quad_runs(ts_level_count(k))
        for side in range(2):
            var own = w.unsafe_offset(at + (2 * u + side) * runs * TS_RUN)
            var r = runs - 1
            while r >= 0 and disnan(own[unsafe_offset=r * TS_RUN]):  # the outermost run that holds a valid abscissa
                r -= 1
            if r < 0:
                continue
            own = own.unsafe_offset(r * TS_RUN)
            if side == 0 and dgt(own[unsafe_offset=0], st[unsafe_offset=TS_XR]):
                st[unsafe_offset=TS_XR] = own[unsafe_offset=0]
                st[unsafe_offset=TS_FR] = own[unsafe_offset=1]
                st[unsafe_offset=TS_WR] = own[unsafe_offset=2]
            elif side == 1 and dlt(own[unsafe_offset=0], st[unsafe_offset=TS_XL]):
                st[unsafe_offset=TS_XL] = own[unsafe_offset=0]
                st[unsafe_offset=TS_FL] = own[unsafe_offset=1]
                st[unsafe_offset=TS_WL] = own[unsafe_offset=2]
        at += a.i5 * 2 * runs * TS_RUN
    var total = _zero[LOG]()
    var before = _zero[LOG]()  # without the last level, and without the last two
    var before2 = _zero[LOG]()
    var peak = _zero[LOG]()
    var made = 0
    at = a.i2
    for k in range(a.i3, a.i4 + 1):  # the levels, ascending
        var runs = quad_runs(ts_level_count(k))
        before2 = before
        before = total
        for side in range(2):
            var edge = st[unsafe_offset=TS_FR] if side == 0 else st[unsafe_offset=TS_FL]
            var own = w.unsafe_offset(at + (2 * u + side) * runs * TS_RUN)
            for _ in range(runs):  # the runs, ascending
                total = _plus[LOG](total, own[unsafe_offset=3])
                peak = _larger(peak, own[unsafe_offset=5])
                if own[unsafe_offset=4] != D64_ZERO:
                    total = _plus[LOG](total, _weigh[LOG](edge, own[unsafe_offset=4]))
                    peak = _larger(peak, _weigh[LOG](_size[LOG](edge), own[unsafe_offset=6]))
                own = own.unsafe_offset(TS_RUN)
        made += 2 * ts_level_count(k)
        at += a.i5 * 2 * runs * TS_RUN
    var level = a.i4
    var h = dmul(w[unsafe_offset=a.i6], UInt64(1023 - level) << 52)
    var s = _weigh[LOG](total, h)
    var s1 = st[unsafe_offset=TS_S1]
    var s2 = st[unsafe_offset=TS_S2]
    if _int(st[unsafe_offset=TS_NIT]) == 0:
        s1 = _weigh[LOG](before, dmul(D64_TWO, h))
        s2 = _weigh[LOG](before2, dmul(_FOUR, h))
    else:
        s = _plus[LOG](_times[LOG](s1, D64_HALF, LOG_HALF), s)
    var error = D64_NAN
    var status = TSS_GOES_ON
    if level >= 2:
        var d1 = _apart[LOG](s, s1)
        var d2 = _apart[LOG](s, s2)
        var power = _zero[LOG]()  # d1 ** (log d1 / log d2)
        var square = d1           # d1 ** 2
        comptime if LOG:
            if dgt(d1, LOG_ZERO):
                power = ddiv(dmul(d1, d1), d2)
            elif disnan(d1):
                power = D64_NAN
            square = dadd(d1, d1)
        else:
            if dgt(d1, D64_ZERO):
                power = D64_ONE
                if d2 != D64_ZERO:
                    var l = dlog(d1)
                    power = dexp(ddiv(dmul(l, l), dlog(d2)))
            elif disnan(d1):
                power = D64_NAN
            square = dmul(d1, d1)
        var edge = _larger(_size[LOG](_weigh[LOG](st[unsafe_offset=TS_FL], st[unsafe_offset=TS_WL])), _size[LOG](_weigh[LOG](st[unsafe_offset=TS_FR], st[unsafe_offset=TS_WR])))
        error = _larger(_larger(power, square), _larger(_times[LOG](peak, _EPS, LOG_EPS), edge))
        error = _larger(error, _times[LOG](_size[LOG](s), _EPS, LOG_EPS))
        if dlt(d1, error):
            error = d1
        var part = dsub(error, s) if LOG else ddiv(error, dabs(s))  # of the sum
        if dlt(error, w[unsafe_offset=a.i6 + 1]) or dlt(part, w[unsafe_offset=a.i6 + 2]):
            status = TSS_DONE
    if status != TSS_DONE and not _is_number[LOG](s):
        status = TSS_VALUE
    st[unsafe_offset=TS_STATUS] = UInt64(status)
    st[unsafe_offset=TS_S2] = s1
    st[unsafe_offset=TS_S1] = s
    st[unsafe_offset=TS_ERR] = error
    st[unsafe_offset=TS_NIT] += UInt64(1)
    st[unsafe_offset=TS_NFEV] += UInt64(made)


# ---------------------------------------------------------------- nsum


@always_inline
def _ns_begin[LOG: Bool](u: Int, a: QuadArgs, w: PW):
    """QC_NS_BEGIN. i0 the states, i1 their stride, i2 the elements' words (a, b, step, then the program's other inputs),
    i3 their stride, i5 maxterms. scipy's `nsum` up to its four branches; QC_TS_BEGIN starts the integral of the one that
    takes one."""
    var src = w.unsafe_offset(a.i2 + u * a.i3)
    var lo = src[unsafe_offset=0]
    var hi = src[unsafe_offset=1]
    var step = src[unsafe_offset=2]
    var st = w.unsafe_offset(a.i0 + u * a.i1)
    var ns = st.unsafe_offset(TS_LEN)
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
    ns[unsafe_offset=NS_KIND] = UInt64(kind)
    ns[unsafe_offset=NS_A] = lo
    ns[unsafe_offset=NS_B] = hi
    ns[unsafe_offset=NS_STEP] = step
    ns[unsafe_offset=NS_COUNT] = UInt64(count)
    ns[unsafe_offset=NS_TOL] = _zero[LOG]()
    ns[unsafe_offset=NS_FK] = _zero[LOG]()
    ns[unsafe_offset=NS_FB] = _zero[LOG]()
    ns[unsafe_offset=NS_SUM] = _zero[LOG]()
    ns[unsafe_offset=NS_ERR] = _zero[LOG]()
    ns[unsafe_offset=NS_STATUS] = UInt64(0)
    ns[unsafe_offset=NS_NFEV] = UInt64(0)
    ns[unsafe_offset=NS_SHORT] = UInt64(0)
    ns[unsafe_offset=NS_MODE] = UInt64(mode)
    st[unsafe_offset=TS_STATUS] = UInt64(TSS_IDLE)


@always_inline
def _ns_steps(q: Int, count: Int, most: Int) -> Int:
    """The q-th of scipy's `n_steps`: 1, 2, 4, .., then maxterms."""
    return most if q == count - 1 else 1 << q


@always_inline
def _ns_value[LOG: Bool, EV: Int](u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """QC_NS_VALUE. QC_NS_BEGIN's words, i4 the program's other inputs' count, i6 the values of an element n, i7 the
    values, i9 the plan's place. Unit e n + i. i11 1, a block of the sum: term i8 + i, i8 the block's first; i11 0, the
    search for the last term summed: the terms n / 2 places away, then the ones after them."""
    var n = a.i6
    var e = u // n
    var ns = w.unsafe_offset(a.i0 + e * a.i1 + TS_LEN)
    var i = u - e * n
    var after = False
    if a.i11 != 0:
        i += a.i8
        if i >= _int(ns[unsafe_offset=NS_COUNT]):
            return
    else:
        if _int(ns[unsafe_offset=NS_KIND]) != NSK_BOUND:
            return
        after = i >= n // 2
        i = _ns_steps(i - n // 2 if after else i, n // 2, a.i5)
    var x = dadd(ns[unsafe_offset=NS_A], dmul(dfrom_int(i), ns[unsafe_offset=NS_STEP]))
    if after:
        x = dadd(x, ns[unsafe_offset=NS_STEP])
    _load_tail(scr, 1, w.unsafe_offset(a.i2 + e * a.i3 + 3), a.i4)
    var v = _value[LOG, EV](plan.unsafe_offset(a.i9), scr, x, _int(ns[unsafe_offset=NS_MODE]))
    comptime if EV == EV_ASK:
        return
    w[unsafe_offset=a.i7 + u] = v


@always_inline
def _ns_pick[LOG: Bool, EV: Int](u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """QC_NS_PICK. QC_NS_VALUE's words, i6 the places searched, i8 the settings (the base step, atol, rtol). scipy's
    `_integral_bound` from the lower bound of the sum to the term the integral starts at."""
    var st = w.unsafe_offset(a.i0 + u * a.i1)
    var ns = st.unsafe_offset(TS_LEN)
    if _int(ns[unsafe_offset=NS_KIND]) != NSK_BOUND:
        return
    var status = _int(st[unsafe_offset=TS_STATUS])
    if status == TSS_GOES_ON:
        status = TSS_LIMIT
    var tol = _plus[LOG](w[unsafe_offset=a.i8 + 1], _times[LOG](st[unsafe_offset=TS_S1], w[unsafe_offset=a.i8 + 2], w[unsafe_offset=a.i8 + 2]))
    if status == TSS_VALUE:
        tol = D64_NAN
    var own = w.unsafe_offset(a.i7 + u * 2 * a.i6)
    var early = 0
    for q in range(a.i6):  # the places searched
        if dgt(own[unsafe_offset=q], tol) or dgt(own[unsafe_offset=a.i6 + q], own[unsafe_offset=q]):
            early += 1
    var at = min(early, a.i6 - 1)
    var count = _ns_steps(at, a.i6, a.i5)
    var made = _int(st[unsafe_offset=TS_NFEV]) + 2 * a.i6
    ns[unsafe_offset=NS_FB] = _zero[LOG]()
    if _finite(ns[unsafe_offset=NS_B]):
        _load_tail(scr, 1, w.unsafe_offset(a.i2 + u * a.i3 + 3), a.i4)
        ns[unsafe_offset=NS_FB] = _value[LOG, EV](plan.unsafe_offset(a.i9), scr, ns[unsafe_offset=NS_B], _int(ns[unsafe_offset=NS_MODE]))
        made += 1
    comptime if EV == EV_ASK:
        return  # (NS_FB alone is written, and the second pass writes it again)
    ns[unsafe_offset=NS_TOL] = tol
    ns[unsafe_offset=NS_FK] = own[unsafe_offset=at]
    ns[unsafe_offset=NS_COUNT] = UInt64(count)
    ns[unsafe_offset=NS_STATUS] = UInt64(status)
    ns[unsafe_offset=NS_SHORT] = UInt64(1 if early == a.i6 else 0)
    ns[unsafe_offset=NS_NFEV] = UInt64(made)
    st[unsafe_offset=TS_STATUS] = UInt64(TSS_IDLE)


@always_inline
def _ns_fold[LOG: Bool](u: Int, a: QuadArgs, w: PW):
    """QC_NS_FOLD. QC_NS_VALUE's words of a block, i10 the runs' sums. Unit e runs + r."""
    var runs = quad_runs(a.i6)
    var e = u // runs
    var ns = w.unsafe_offset(a.i0 + e * a.i1 + TS_LEN)
    var r = u - e * runs
    var total = D64_ZERO
    var stop = min(min((r + 1) * QUAD_RUN, a.i6), _int(ns[unsafe_offset=NS_COUNT]) - a.i8)
    var logs = LogSum()  # LOG: the total
    for i in range(r * QUAD_RUN, stop):  # the run's terms, ascending
        comptime if LOG:
            logs.add(w[unsafe_offset=a.i7 + e * a.i6 + i])
        else:
            total = dadd(total, w[unsafe_offset=a.i7 + e * a.i6 + i])
    w[unsafe_offset=a.i10 + u] = logs.value() if LOG else total


@always_inline
def _ns_gather[LOG: Bool](u: Int, a: QuadArgs, w: PW):
    """QC_NS_GATHER. QC_NS_FOLD's words. Element u's runs, ascending, into its sum."""
    var ns = w.unsafe_offset(a.i0 + u * a.i1 + TS_LEN)
    var runs = quad_runs(a.i6)
    var left = _int(ns[unsafe_offset=NS_COUNT]) - a.i8
    if left <= 0:
        return
    var total = ns[unsafe_offset=NS_SUM]
    for r in range(min(runs, quad_runs(left))):  # the runs, ascending
        total = _plus[LOG](total, w[unsafe_offset=a.i10 + u * runs + r])
    ns[unsafe_offset=NS_SUM] = total


@always_inline
def _ts_start[LOG: Bool, PICK: Bool, EV: Int](u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """QC_TS_BEGIN. i0 the states, i1 their stride, i2 the elements' words (a, b, nsum's step, then the program's other
    inputs), i3 their stride, i4 those inputs' count, i9 the plan's place. i5 0: tanhsinh's integral from a to b. i5 1:
    nsum's over the whole of a series, the lower bound of its sum. i5 2: nsum's from the first term left out; none when
    the lower bound or the sum is not finite (scipy's NaN limit)."""
    var st = w.unsafe_offset(a.i0 + u * a.i1)
    var src = w.unsafe_offset(a.i2 + u * a.i3)
    var lo = src[unsafe_offset=0]
    var hi = src[unsafe_offset=1]
    var mode = TSM_PLAIN
    var tail = src.unsafe_offset(2)
    if a.i5 != 0:
        var ns = st.unsafe_offset(TS_LEN)
        if _int(ns[unsafe_offset=NS_KIND]) != NSK_BOUND:
            return
        lo = ns[unsafe_offset=NS_A]
        hi = ns[unsafe_offset=NS_B]
        mode = _int(ns[unsafe_offset=NS_MODE])
        tail = src.unsafe_offset(3)
        if a.i5 == 2:
            if ns[unsafe_offset=NS_SUM] == D64_INF:
                ns[unsafe_offset=NS_STATUS] = UInt64(TSS_VALUE)
            lo = dadd(lo, dmul(dfrom_int(_int(ns[unsafe_offset=NS_COUNT])), ns[unsafe_offset=NS_STEP]))
            if _int(ns[unsafe_offset=NS_STATUS]) == TSS_VALUE:
                lo = D64_NAN
    var which = 0
    comptime if PICK:  # (QC_TS_POINT's)
        which = dto_int(tail[unsafe_offset=a.i4])
    _ts_begin[LOG, EV](st, lo, hi, mode, tail, a.i4, plan.unsafe_offset(a.i9), scr, which)


@always_inline
def _ns_end[LOG: Bool](u: Int, a: QuadArgs, w: PW):
    """QC_NS_END. i0 the states, i1 their stride. scipy's answers of its branches."""
    var st = w.unsafe_offset(a.i0 + u * a.i1)
    var ns = st.unsafe_offset(TS_LEN)
    var kind = _int(ns[unsafe_offset=NS_KIND])
    var made = 1
    if kind == NSK_INVALID:
        ns[unsafe_offset=NS_SUM] = D64_NAN
        ns[unsafe_offset=NS_ERR] = D64_NAN
        ns[unsafe_offset=NS_STATUS] = UInt64(1)
    elif kind == NSK_DIRECT:
        made += _int(ns[unsafe_offset=NS_COUNT])
        ns[unsafe_offset=NS_ERR] = _times[LOG](_size[LOG](ns[unsafe_offset=NS_SUM]), _EPS, LOG_EPS)
        if not _is_number[LOG](ns[unsafe_offset=NS_SUM]):
            ns[unsafe_offset=NS_STATUS] = UInt64(TSS_VALUE)
    elif kind == NSK_BOUND:
        var left = ns[unsafe_offset=NS_SUM]
        var half_k = _times[LOG](ns[unsafe_offset=NS_FK], D64_HALF, LOG_HALF)
        var half_b = _times[LOG](ns[unsafe_offset=NS_FB], D64_HALF, LOG_HALF)
        comptime if LOG:
            var step = dlog(ns[unsafe_offset=NS_STEP])
            ns[unsafe_offset=NS_SUM] = sd_logaddexp(sd_logaddexp(sd_logaddexp(left, dsub(st[unsafe_offset=TS_S1], step)), half_k), half_b)
            ns[unsafe_offset=NS_ERR] = log_gap(sd_logaddexp(sd_logaddexp(dadd(LOG_EPS, left), dsub(st[unsafe_offset=TS_ERR], step)), half_k), half_b)
        else:
            ns[unsafe_offset=NS_SUM] = dadd(dadd(dadd(left, ddiv(st[unsafe_offset=TS_S1], ns[unsafe_offset=NS_STEP])), half_k), half_b)
            ns[unsafe_offset=NS_ERR] = dsub(dadd(dadd(dmul(_EPS, dabs(left)), ddiv(st[unsafe_offset=TS_ERR], ns[unsafe_offset=NS_STEP])), half_k), half_b)
        var own = _int(ns[unsafe_offset=NS_NFEV]) + _int(ns[unsafe_offset=NS_COUNT]) + _int(st[unsafe_offset=TS_NFEV])
        made += 2 * own if _int(ns[unsafe_offset=NS_MODE]) == TSM_EVEN else own
        if _int(ns[unsafe_offset=NS_STATUS]) != TSS_VALUE:
            var status = _int(st[unsafe_offset=TS_STATUS])
            if status == TSS_GOES_ON:
                status = TSS_LIMIT
            if status == TSS_DONE and _int(ns[unsafe_offset=NS_SHORT]) != 0:
                status = 4
            ns[unsafe_offset=NS_STATUS] = UInt64(status)
    ns[unsafe_offset=NS_NFEV] = UInt64(made)


# ---------------------------------------------------------------- a piecewise polynomial


@always_inline
def _ppoly(u: Int, a: QuadArgs, w: PW):
    """QC_PPOLY. scipy's PPoly at one x for one of the values a piece holds. i0 the coefficients, (i4, i5, i6): the
    powers, the highest first, the pieces, the values; i1 the i5 + 1 breakpoints, ascending, i2 the x, i3 the answers;
    i7 the order of the derivative; i8 what an x outside takes: 1 the end piece, 0 NaN, 2 its place in the period.
    Unit q i6 + v. The search and Horner's steps are core/spline_cells.mojo's, as mojolearn.interpolate's are."""
    var q = u // a.i6
    var x = w[unsafe_offset=a.i2 + q]
    var breaks = w.unsafe_offset(a.i1)
    var first = breaks[unsafe_offset=0]
    var last = breaks[unsafe_offset=a.i5]
    if a.i8 == 2:
        var span = dsub(last, first)
        var away = dsub(x, first)
        x = dadd(first, dsub(away, dmul(dfloor(ddiv(away, span)), span)))
    if disnan(x) or (a.i8 == 0 and (dlt(x, first) or dgt(x, last))):
        w[unsafe_offset=a.i3 + u] = D64_NAN
        return
    # the last piece that begins at or before x, the first or the last one for an x outside
    var low = pw_segment(breaks, a.i5, x)
    var own = w.unsafe_offset(a.i0 + low * a.i6 + (u - q * a.i6))
    w[unsafe_offset=a.i3 + u] = pw_horner(own, a.i5 * a.i6, a.i4, dsub(x, breaks[unsafe_offset=low]), a.i7)


@always_inline
def _rising(u: Int, a: QuadArgs, w: PW):
    """QC_RISING (lane w1281). Run u, of QUAD_RUN, of the i1 breakpoints at i0: 1 at i2 where each is finite and above the one before
    it (the last of the run before, for the first), else 0."""
    var rises = UInt64(1)
    for k in range(u * QUAD_RUN, min((u + 1) * QUAD_RUN, a.i1)):  # the run's breakpoints
        var x = w[unsafe_offset=a.i0 + k]
        if not dlt(dabs(x), D64_INF) or (k > 0 and not dgt(x, w[unsafe_offset=a.i0 + k - 1])):
            rises = 0
    w[unsafe_offset=a.i2 + u] = rises


@always_inline
def _meets(u: Int, a: QuadArgs, w: PW):
    """QC_MEETS (lane w1433). Run u, of QUAD_MEETS_RUN, of the i3 elements whose words stand at i0, i1 apart: 1 at i2 + u where
    the word of one is i4 (i5 1) or is not (i5 0), else 0."""
    var met = UInt64(0)
    for e in range(u * QUAD_MEETS_RUN, min((u + 1) * QUAD_MEETS_RUN, a.i3)):  # the run's elements
        if (w[unsafe_offset=a.i0 + e * a.i1] == UInt64(a.i4)) == (a.i5 == 1):
            met = 1
    w[unsafe_offset=a.i2 + u] = met


# ---------------------------------------------------------------- the one function a launch runs


def quad_evaluates(cell: Int) -> Bool:
    """Whether the launch `cell` evaluates the program at QuadArgs.i9 through the evaluator EV."""
    if cell == QC_POINTS or cell == QC_AT or cell == QC_SAMPLE or cell == BV_JAC:
        return True
    var one = cell % QC_LOGS
    return cell < 256 and (one == QC_TS_BEGIN or one == QC_TS_POINT or one == QC_NS_VALUE or one == QC_NS_PICK)


@always_inline
def quad_cell[CELL: Int, EV: Int = EV_PLAN](u: Int, a: QuadArgs, plan: PW, w: PW, x: PW, scr: PW):
    """Unit u of the launch CELL (optimize/quad_words.mojo QC_*): plan the programs, w the column's work words, x its
    sample, scr the words one evaluation holds. EV: the evaluator (module note), of the launches that `quad_evaluates`."""
    comptime ONE = CELL % QC_LOGS  # the launch without what QC_LOGS and QC_PICKS add to it
    comptime LOG = (CELL // QC_LOGS) % 2 == 1
    comptime PICK = CELL >= QC_PICKS
    comptime if EV == EV_ASK:
        pa_begin[DType.uint64](plan.unsafe_offset(a.i9), scr, 2)  # (at x, and at -x)
    comptime if CELL == QC_POINTS:
        _point[EV](u, a, plan, w, scr)
    elif CELL == QC_AT:
        _at[EV](u, a, plan, w, scr)
    elif CELL == QC_SAMPLE:
        _sample[EV](u, a, plan, w, x, scr)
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
    elif ONE == QC_TS_BEGIN:
        _ts_start[LOG, PICK, EV](u, a, plan, w, scr)
    elif ONE == QC_TS_POINT:
        _ts_point[LOG, PICK, EV](u, a, plan, w, scr)
    elif ONE == QC_TS_RUN:
        _ts_run[LOG](u, a, w)
    elif ONE == QC_TS_STEP:
        _ts_step[LOG](u, a, w)
    elif ONE == QC_NS_BEGIN:
        _ns_begin[LOG](u, a, w)
    elif ONE == QC_NS_VALUE:
        _ns_value[LOG, EV](u, a, plan, w, scr)
    elif ONE == QC_NS_PICK:
        _ns_pick[LOG, EV](u, a, plan, w, scr)
    elif ONE == QC_NS_FOLD:
        _ns_fold[LOG](u, a, w)
    elif ONE == QC_NS_GATHER:
        _ns_gather[LOG](u, a, w)
    elif ONE == QC_NS_END:
        _ns_end[LOG](u, a, w)
    elif CELL == QC_PPOLY:
        _ppoly(u, a, w)
    elif CELL == QC_AXIS:
        # the answer (i5, i4, i6) at i1 from the same one with its i4 points in front at i0
        w[unsafe_offset=a.i1 + u] = w[unsafe_offset=a.i0 + pw_axis_word(u, a.i4, a.i5, a.i6)]
    elif CELL == QC_LOG_PEAK:
        log_peak_unit(u, a, w)
    elif CELL == QC_LOG_LIFT:
        log_lift_unit(u, a, w)
    elif CELL == QC_RISING:
        _rising(u, a, w)
    elif CELL == QC_MEETS:
        _meets(u, a, w)
    elif CELL == QC_KEPT_WEIGHT:
        _kept_weight(u, a, w)
    elif CELL == QC_ANSWER_NUMBERS:
        answer_numbers_unit(u, a, w)
    elif CELL == QC_ANSWER_WHOLES:
        answer_wholes_unit(u, a, w)
    elif CELL == QC_ANSWER_SCALED:
        answer_scaled_unit(u, a, w)
    elif CELL == QC_ANSWER_QMC:
        answer_qmc_unit(u, a, w)
    elif CELL >= BV_FIRST:
        bvp_cell[CELL, EV](u, a, plan, w, scr)
    else:
        # QC_FIELD: rows of i3 words (0: one), written from i2 on, one after another; word c of row r is read at
        # i0 + r i1 + c i4
        var row = u // max(a.i3, 1)
        w[unsafe_offset=a.i2 + u] = w[unsafe_offset=a.i0 + row * a.i1 + (u - row * max(a.i3, 1)) * a.i4]
