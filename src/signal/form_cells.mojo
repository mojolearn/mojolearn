# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FORMS OF A FILTER AND OF A LINEAR SYSTEM, ONE BODY FOR THE HOST AND THE DEVICE (lane w1281, 2026-12-31): scipy.signal
1.18.1's normalize, tf2zpk, tf2sos, sos2zpk, tf2ss, ss2tf, ss2zpk, zpk2ss, the changes of band and the bilinear transform,
residue, residuez, invres, invresz, unique_roots, lfiltic and findfreqs, as steps over one run of float64 words
(signal/design_run.mojo `DesignRun`, which runs `form_cell[CELL]` for element e on the host's cores or on one GPU thread each).
Before, they were host code over lists of numbers, so a filter that lay on the device came to the host and went back.

THE POLYNOMIALS are highest power first, as numpy's; a number is a pair of words (its real and imaginary part) but where a step
says "words". THE ROOTS (`form_roots`): numpy takes the eigenvalues of the companion matrix; here Laguerre's method finds one
root at a time, from zero, of the polynomial divided by the roots before it, and then steps on the whole polynomial, so an
earlier root's error does not reach a later one. A real polynomial stays real: a complex root is taken with its conjugate, the
two exactly conjugate, and divided out as one real quadratic. The roots come in the order of numpy's `sort_complex`. A root of
multiplicity m is found to about the m-th root of float64's precision, as numpy's.

WHY A POLYNOMIAL'S ROOTS ARE ONE CHAIN, a thread for each polynomial (the zeros', the poles', every section's) and no more: a root is
searched for in what the roots before it leave. The methods that move all the roots at once (Ehrlich's and Aberth's, Weierstrass')
give each its own rounding: a conjugate pair is then no longer exactly conjugate, and the roots of a cluster can not be told into
pairs, while `zpk2sos`, a real polynomial made of its roots and the real parts of an answer all rest on exact pairs. The chain is a
few thousand operations for a filter's degree; a launch of it holds as many threads as there are polynomials.

A CHARACTERISTIC POLYNOMIAL (det(s I - A)) is read off the matrix brought to Hessenberg form by elimination with the largest
pivot, by the recurrence of its leading blocks, a row and a coefficient a thread (signal/form_steps.mojo); numpy multiplies out the
eigenvalues. A controller canonical form, tf2ss's, is Hessenberg already, so its coefficients come back exactly.

THE HEAD: the first FORM_HEAD words of a run hold what the host decides by, a status and the counts (FH_*); a call takes them home
once, after its steps. A step after a refused one finds counts of 0 and does nothing.

A step of one element is a chain (a root) or a pass over a filter's few numbers. The numbers of `StepArgs` each cell reads are named
at the cell. Nothing here allocates, launches or keeps state."""
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dfloor, dfrom_int, dgt, dle, dlog, dlt, dmax, dmul,
    dneg, dpow, dsqrt, dsub,
)
from signal.design_cells import StepArgs
from signal.design_words import (
    BT_BANDSTOP, BT_HIGHPASS, BT_LOWPASS, CW, DW, cw_abs, cw_add, cw_conj, cw_div, cw_mul, cw_neg, cw_scale, cw_sqrt, cw_sub,
    iir_change_band, iir_to_digital, zpk2sos_words, zpk2tf_unit,
)

comptime FORM_HEAD = 24

#: the head's words
comptime FH_STATUS = 0  # FS_*
comptime FH_COLS = 1  # the numerator's coefficients a row
comptime FH_DEN = 2  # the denominator's coefficients
comptime FH_BAD = 3  # 1: the numerator's leading columns were below 1e-14
comptime FH_ROOTS = 4  # the zeros, 5: the poles
comptime FH_ROOTS_STATUS = 6  # and 7
comptime FH_SECTIONS = 8
comptime FH_PAIRING = 9  # zpk2sos's status (signal/design_words.mojo DS_*)
comptime FH_STATES = 10
comptime FH_GAIN = 11  # a pair of words
comptime FH_BY = 13  # the time's scale, a word: 1 but where a system's coefficients leave the range
comptime FH_REAL = 14  # 1: every number of the answer is real
comptime FH_K = 15  # the polynomial part's coefficients
comptime FH_GROUPS = 16
comptime FH_NORM = 17

#: a form's status
comptime FS_OK = 0
comptime FS_NO_DENOMINATOR = 1
comptime FS_NOT_FINITE = 2
comptime FS_ZERO_DENOMINATOR = 3
comptime FS_FIRST_ZERO = 4
comptime FS_IMPROPER = 5
comptime FS_SINGULAR = 6

#: what a group of equal roots is replaced by
comptime REDUCE_MIN = 0
comptime REDUCE_MAX = 1
comptime REDUCE_MEAN = 2

#: FC_CHANGE's and FC_CHANGE_ROOTS' transform beside signal/design_words.mojo's BT_*
comptime FORM_BILINEAR = 4

comptime FC_FIRST = 192
comptime FC_PAIR = 192
comptime FC_REAL = 193
comptime FC_NORMAL = 194
comptime FC_ROOTS = 195
comptime FC_SECTION_ROOTS = 196
comptime FC_SECTION_GAIN = 197
comptime FC_SECTIONS = 198
comptime FC_STATES = 199
comptime FC_POLYNOMIALS = 200
comptime FC_WITHIN = 201
comptime FC_UNSLOW = 202
comptime FC_CHANGE = 203
comptime FC_CHANGE_ROOTS = 204
comptime FC_TRIM = 205
comptime FC_FRACTIONS = 206
comptime FC_WHOLE = 207
comptime FC_GROUPS = 208
comptime FC_STATE = 209
comptime FC_SPAN = 210
comptime FC_SPACED = 211
# the steps of signal/form_steps.mojo's sequences (and FC_WITHIN)
comptime FC_BLOCK_PIVOT = 212
comptime FC_BLOCK_BELOW = 213
comptime FC_BLOCK_ACROSS = 214
comptime FC_BLOCK_COEFFICIENT = 215
comptime FC_SYSTEM_SCALED = 216
comptime FC_NUMERATOR_START = 217
comptime FC_NUMERATOR_TERM = 218
comptime FC_NUMERATOR_NEXT = 219

comptime _ZERO = CW(D64_ZERO, D64_ZERO)
comptime _ONE = CW(D64_ONE, D64_ZERO)
comptime _EPS = UInt64(0x3CB0000000000000)  # 2.220446049250313e-16
comptime _EIGHT_EPS = UInt64(0x3CE0000000000000)  # 8 times it
comptime _NEG_TWO = UInt64(0xC000000000000000)
comptime _SMALL = UInt64(0x3D06849B86A12B9B)  # 1e-14
comptime _COS_ONE = UInt64(0x3FE14A280FB5068C)  # 0.5403023058681398
comptime _SIN_ONE = UInt64(0x3FEAED548F090CEE)  # 0.8414709848078965
comptime _CUT = UInt64(0x3FD851EB851EB852)  # 0.38
comptime _TEN = UInt64(0x4024000000000000)
comptime _TENTH = UInt64(0x3FB999999999999A)
comptime _LN10 = UInt64(0x40026BB1BBB55516)  # log(10)
comptime _NEAR_DECADE = UInt64(0x3D719799812DEA11)  # 1e-12
comptime _AT_ORIGIN = UInt64(0x3DDB7CDFD9D7BDBB)  # 1e-10
comptime _FAR_ZERO = UInt64(0x40F86A0000000000)  # 1e5
comptime _THREE = UInt64(0x4008000000000000)
comptime _THREE_HALVES = UInt64(0x3FF8000000000000)
comptime _NEG_THOUSAND = UInt64(0xC08F400000000000)
#: the largest coefficient whose polynomial's values can be squared in float64, as the search for its roots does (2^450)
comptime _ROOTS_MOST = UInt64(0x5C10000000000000)


# ---------------------------------------------------------------- pairs


@always_inline
def _c(w: DW, at: Int, i: Int) -> CW:
    """Pair i of the array whose first word is `at`."""
    return CW(w[unsafe_offset=at + 2 * i], w[unsafe_offset=at + 2 * i + 1])


@always_inline
def _put(w: DW, at: Int, i: Int, c: CW):
    w[unsafe_offset=at + 2 * i] = c.re
    w[unsafe_offset=at + 2 * i + 1] = c.im


@always_inline
def _is_zero(c: CW) -> Bool:
    return deq(c.re, D64_ZERO) and deq(c.im, D64_ZERO)


@always_inline
def _held(w: DW, at: Int) -> Int:
    return Int(w[unsafe_offset=at])


@always_inline
def _tell(w: DW, at: Int, value: Int):
    w[unsafe_offset=at] = UInt64(value)


@always_inline
def _finite(v: D64) -> Bool:
    return (v >> 52) & 0x7FF != 0x7FF


# ---------------------------------------------------------------- the roots of a polynomial


def form_laguerre(w: DW, p: Int, count: Int, start: CW, steps: Int) -> CW:
    """Laguerre's method on the `count` coefficients at p (degree at least 1) from `start`, until a step or the value is below
    rounding."""
    var degree = count - 1
    var n = dfrom_int(degree)
    var x = start
    for step in range(steps):  # at most `steps` corrections; a few in practice
        var v = _c(w, p, 0)
        var d = _ZERO
        var f = _ZERO
        var bound = cw_abs(v)
        var size = cw_abs(x)
        for i in range(1, degree + 1):  # the coefficients
            f = cw_add(cw_mul(x, f), d)
            d = cw_add(cw_mul(x, d), v)
            v = cw_add(cw_mul(x, v), _c(w, p, i))
            bound = dadd(dmul(size, bound), cw_abs(v))
        if dle(cw_abs(v), dmul(bound, _EPS)):
            return x
        var g = cw_div(d, v)
        var g2 = cw_mul(g, g)
        var h = cw_sub(g2, cw_scale(cw_div(f, v), D64_TWO))
        var root = cw_sqrt(cw_scale(cw_sub(cw_scale(h, n), g2), dsub(n, D64_ONE)))
        var up = cw_add(g, root)
        var down = cw_sub(g, root)
        var pick = up
        if not dle(cw_abs(down), cw_abs(up)):
            pick = down
        var move: CW
        if dgt(cw_abs(pick), D64_ZERO):
            move = cw_div(CW(n, D64_ZERO), pick)
        else:
            # a stationary point: a step off it, around the circle of the root's size
            move = CW(dmul(dadd(D64_ONE, size), _COS_ONE), dmul(dadd(D64_ONE, size), _SIN_ONE))
        # every tenth step is cut, which breaks a cycle
        if step % 10 == 9:
            move = cw_scale(move, _CUT)
        var after = cw_sub(x, move)
        if deq(after.re, x.re) and deq(after.im, x.im):
            return x
        x = after
    return x


@always_inline
def form_divide(w: DW, work: Int, count: Int, den: Int, d: Int) -> Int:
    """numpy.polydiv of the `count` >= d coefficients at `work` by the d at `den`, whose first is not zero: the quotient's count;
    the quotient in the place of the first ones, the remainder's d - 1 behind it."""
    var steps = count - d + 1
    for i in range(steps):  # the quotient's coefficients
        var c = cw_div(_c(w, work, i), _c(w, den, 0))
        _put(w, work, i, c)
        for j in range(1, d):  # the divisor's coefficients
            _put(w, work, i + j, cw_sub(_c(w, work, i + j), cw_mul(c, _c(w, den, j))))
    return steps


@always_inline
def _comes_before(a: CW, b: CW) -> Bool:
    return dlt(a.re, b.re) or (deq(a.re, b.re) and dlt(a.im, b.im))


@always_inline
def form_in_order(w: DW, roots: Int, count: Int):
    """The roots in the order of numpy's `sort_complex`: an insertion sort, a filter has a few dozen."""
    for i in range(1, count):  # the roots
        var x = _c(w, roots, i)
        var j = i - 1
        while j >= 0 and _comes_before(x, _c(w, roots, j)):  # the roots before it
            _put(w, roots, j + 1, _c(w, roots, j))
            j -= 1
        _put(w, roots, j + 1, x)


@always_inline
def form_roots_words(count: Int) -> Int:
    """The words of its own that `form_roots` of `count` coefficients writes."""
    return 2 * count + 6


def form_roots(w: DW, given: Int, count: Int, dst: Int, own: Int, mut found: Int) -> Int:
    """The roots of the `count` coefficients at `given`, leading zeros left out, as numpy.roots, into the pairs at `dst` (`count` of
    them), `found` how many; the status."""
    found = 0
    var start = 0
    while start < count and _is_zero(_c(w, given, start)):  # the leading zeros
        start += 1
    var p = given + 2 * start
    var n = count - start
    if n < 1:
        return FS_OK
    while n > 0 and _is_zero(_c(w, p, n - 1)):  # the roots at zero
        n -= 1
        _put(w, dst, found, _ZERO)
        found += 1
    var real = True
    for i in range(n):  # the coefficients
        var c = _c(w, p, i)
        if not _finite(dadd(c.re, c.im)):
            found = 0
            return FS_NOT_FINITE
        real = real and deq(c.im, D64_ZERO)
        _put(w, own, i, c)
    var line = own + 2 * count
    var left = n
    while left > 1:  # the roots
        var x = _ZERO
        for turn in range(2):  # on what is left, then on the whole polynomial
            if turn == 0 and left == 2:
                x = cw_neg(cw_div(_c(w, own, 1), _c(w, own, 0)))
                continue
            x = form_laguerre(w, own if turn == 0 else p, left if turn == 0 else n, x, 200 if turn == 0 else 20)
        var by = 2
        _put(w, line, 0, _ONE)
        if real and (left == 2 or dle(dabs(x.im), dmul(_EIGHT_EPS, cw_abs(x)))):
            x = CW(x.re, D64_ZERO)
            _put(w, line, 1, cw_neg(x))
        elif real:
            _put(w, line, 1, CW(dmul(_NEG_TWO, x.re), D64_ZERO))
            _put(w, line, 2, CW(dadd(dmul(x.re, x.re), dmul(x.im, x.im)), D64_ZERO))
            by = 3
        else:
            _put(w, line, 1, cw_neg(x))
        _put(w, dst, found, x)
        found += 1
        if by == 3:
            _put(w, dst, found, cw_conj(x))
            found += 1
        left = form_divide(w, own, left, line, by)
    form_in_order(w, dst, found)
    return FS_OK


@always_inline
def _roots(which: Int, w: DW, a: StepArgs):
    """FC_ROOTS, element 0 the roots of the FH_COLS coefficients at i0 into i2, element 1 those of the FH_DEN at i1 into i3; i4 the
    room of both, i5 words each; i6: 1 where the second is the one asked for."""
    var e = which + a.i6
    var found = 0
    var status = form_roots(w, a.i0 if e == 0 else a.i1, _held(w, FH_COLS + e), a.i2 if e == 0 else a.i3, a.i4 + e * a.i5, found)
    _tell(w, FH_ROOTS + e, found)
    _tell(w, FH_ROOTS_STATUS + e, status)


# ---------------------------------------------------------------- normalize


@always_inline
def _over(v: CW, lead: CW) -> CW:
    """v / lead, one division a part where lead is real: a real filter's words are those of real arithmetic."""
    if deq(lead.im, D64_ZERO):
        return CW(ddiv(v.re, lead.re), ddiv(v.im, lead.re))
    return cw_div(v, lead)


@always_inline
def _size(v: CW) -> D64:
    return dabs(v.re) if deq(v.im, D64_ZERO) else cw_abs(v)


def form_normal(w: DW, b: Int, rows: Int, cols: Int, a: Int, count: Int, num: Int, den: Int, own: Bool, mut kept: Int,
                mut size: Int, mut bad: Bool) -> Int:
    """scipy's normalize: `rows` numerators of `cols` coefficients at b, one a row, over the denominator of `count` at a, into `num`
    (`kept` a row) and `den` (`size`), of leading one; `bad`: leading columns of the numerator were left out. own: a numerator that a
    change of form made, whose leading coefficients are 0 to 1e-14 of its largest where that is below 1 (lane w834): a fast
    sampling's lies below SciPy's 1e-14 whole, and all of it but its last number was dropped."""
    kept = 0
    size = 0
    bad = False
    var start = 0
    while start < count and _is_zero(_c(w, a, start)):  # the denominator's leading zeros
        start += 1
    if start == count:
        return FS_NO_DENOMINATOR
    var lead = _c(w, a, start)
    for i in range(start, count):  # the denominator's coefficients
        _put(w, den, i - start, _over(_c(w, a, i), lead))
    size = count - start
    # the numerator's leading columns that are zero to 1e-14, all but the last one
    var least = _SMALL
    if own:
        var most = D64_ZERO
        for i in range(rows * cols):  # the numerator's coefficients
            most = dmax(most, _size(_over(_c(w, b, i), lead)))
        least = dmul(least, D64_ONE if dlt(D64_ONE, most) else most)
    var drop = 0
    var small = True
    while drop < cols and small:  # the numerator's columns
        for r in range(rows):  # the outputs
            if not dle(_size(_over(_c(w, b, r * cols + drop), lead)), least):
                small = False
        if small:
            drop += 1
    bad = drop > 0
    if drop == cols and cols > 0:
        drop -= 1
    kept = cols - drop
    for r in range(rows):  # the outputs
        for j in range(drop, cols):  # the numerator's coefficients
            _put(w, num, r * kept + j - drop, _over(_c(w, b, r * cols + j), lead))
    return FS_OK


@always_inline
def _normal(w: DW, a: StepArgs):
    """FC_NORMAL: i0 the numerators, i1 rows of i2 (below 0: of FH_COLS), i3 the denominator's i4 (FH_DEN), i5 and i6 the answers, i7
    own; and the gain, the numerator's first coefficient."""
    var cols = a.i2 if a.i2 >= 0 else _held(w, FH_COLS)
    var count = a.i4 if a.i2 >= 0 else _held(w, FH_DEN)
    var kept = 0
    var size = 0
    var bad = False
    _tell(w, FH_STATUS, form_normal(w, a.i0, a.i1, cols, a.i3, count, a.i5, a.i6, a.i7 != 0, kept, size, bad))
    _tell(w, FH_COLS, kept)
    _tell(w, FH_DEN, size)
    _tell(w, FH_BAD, 1 if bad else 0)
    var gain = _ZERO
    if kept > 0:
        gain = _c(w, a.i5, 0)
    w[unsafe_offset=FH_GAIN] = gain.re
    w[unsafe_offset=FH_GAIN + 1] = gain.im


@always_inline
def _section_roots(e: Int, w: DW, a: StepArgs):
    """FC_SECTION_ROOTS, section e of sos2zpk: i0 the sections, six words each, i1 the zeros, i2 the poles, two each, zeros where a
    section has fewer; i3 its gain, then its status and whether it is bad (three words a section); i4 its room (SECTION_ROOM)."""
    var room = a.i4 + e * SECTION_ROOM
    for i in range(6):  # b, then a
        _put(w, room, i, CW(w[unsafe_offset=a.i0 + 6 * e + i], D64_ZERO))
    var num = room + 12
    var den = room + 18
    var kept = 0
    var size = 0
    var bad = False
    var status = form_normal(w, room, 1, 3, room + 6, 3, num, den, False, kept, size, bad)
    var gain = _ZERO
    if kept > 0:
        gain = _c(w, num, 0)
    for side in range(2):  # the zeros, then the poles
        var found = 0
        var one = form_roots(w, num if side == 0 else den, kept if side == 0 else size, room + 24, room + 30, found)
        if status == FS_OK:
            status = one
        for i in range(2):  # a section's two roots
            var root = _ZERO
            if i < found:
                root = _c(w, room + 24, i)
            _put(w, a.i1 if side == 0 else a.i2, 2 * e + i, root)
    w[unsafe_offset=a.i3 + 3 * e] = gain.re
    _tell(w, a.i3 + 3 * e + 1, status)
    _tell(w, a.i3 + 3 * e + 2, 1 if bad else 0)


#: a section's room: b and a (6 pairs), the two normal ones (6), the roots (3), form_roots' own of 3 coefficients
comptime SECTION_ROOM = 42


@always_inline
def _section_gain(w: DW, a: StepArgs):
    """FC_SECTION_GAIN: the i1 sections' gains at i0 multiplied in order, and the first status that is not 0."""
    var k = D64_ONE
    var status = FS_OK
    var bad = 0
    for s in range(a.i1):  # the sections
        k = dmul(k, w[unsafe_offset=a.i0 + 3 * s])
        if status == FS_OK:
            status = _held(w, a.i0 + 3 * s + 1)
        bad |= _held(w, a.i0 + 3 * s + 2)
    _tell(w, FH_STATUS, status)
    _tell(w, FH_BAD, bad)
    w[unsafe_offset=FH_GAIN] = k
    w[unsafe_offset=FH_GAIN + 1] = D64_ZERO


@always_inline
def _sections(w: DW, a: StepArgs):
    """FC_SECTIONS, zpk2sos of the roots FC_ROOTS found: i0 the zeros and i1 the poles, i5 slots each, i3 the sections, i4 the room
    (`form_sections_words`), i6 the pairing, i7 analog; the gain of the head."""
    var made = 0
    var status = zpk2sos_words(w.unsafe_offset(a.i0), _held(w, FH_ROOTS), w.unsafe_offset(a.i1), _held(w, FH_ROOTS + 1),
                               w[unsafe_offset=FH_GAIN], w.unsafe_offset(a.i3), a.i5, w.unsafe_offset(a.i4), made, a.i6, a.i7 != 0)
    _tell(w, FH_SECTIONS, made)
    _tell(w, FH_PAIRING, status)


@always_inline
def form_sections_words(slots: Int) -> Int:
    return 8 * slots + 2 * (slots + 1) + 16


# ---------------------------------------------------------------- state space


@always_inline
def _states(w: DW, a: StepArgs):
    """FC_STATES, tf2ss of FC_NORMAL's answer: the controller canonical form. i0 the numerators, i1 rows, i2 the denominator, i3 the
    pairs of A (n x n), B (n), C (rows x n) and D (rows), one after another, n the head's FH_STATES."""
    var rows = a.i1
    var cols = _held(w, FH_COLS)
    var k = _held(w, FH_DEN)
    _tell(w, FH_STATES, 0)
    if k == 0:  # (refused before)
        return
    if cols > k:
        _tell(w, FH_STATUS, FS_IMPROPER)
        return
    # no state: SciPy's one zero state
    var n = k - 1 if k > 1 else 1
    _tell(w, FH_STATES, n)
    for i in range(n * n + n + rows * n + rows):  # the matrices
        _put(w, a.i3, i, _ZERO)
    var bm = a.i3 + 2 * n * n
    var cm = bm + 2 * n
    var dm = cm + 2 * rows * n
    if k == 1:
        for r in range(rows):  # the outputs
            _put(w, dm, r, _c(w, a.i0, r * cols))
        return
    for j in range(n):  # the states
        _put(w, a.i3, j, cw_neg(_c(w, a.i2, j + 1)))
        if j < n - 1:
            _put(w, a.i3, (j + 1) * n + j, _ONE)
    _put(w, bm, 0, _ONE)
    var pad = k - cols
    for r in range(rows):  # the outputs
        var d = _ZERO
        if pad == 0:
            d = _c(w, a.i0, r * cols)
        _put(w, dm, r, d)
        for j in range(n):  # the states
            var v = _ZERO
            if j + 1 >= pad:
                v = _c(w, a.i0, r * cols + j + 1 - pad)
            _put(w, cm, r * n + j, cw_sub(v, cw_mul(d, _c(w, a.i2, j + 1))))


@always_inline
def _polynomials(e: Int, w: DW, a: StepArgs):
    """FC_POLYNOMIALS, zpk2tf's element e (signal/design_words.mojo `zpk2tf_unit` of one numerator): i0 the zeros, the poles and the
    gain one after another, i1 zeros, i2 poles, i3 the answer (two flags, then the pairs of b and of a), i4 the room."""
    zpk2tf_unit(e, w.unsafe_offset(a.i0), 1, a.i1, a.i2, 1, w.unsafe_offset(a.i3), w.unsafe_offset(a.i4))


@always_inline
def _exchanged(w: DW, i: Int, j: Int):
    var t = w[unsafe_offset=i]
    w[unsafe_offset=i] = w[unsafe_offset=j]
    w[unsafe_offset=j] = t


@always_inline
def _block_pivot(w: DW, a: StepArgs):
    """FC_BLOCK_PIVOT, step i4 = m of the reduction to Hessenberg form (signal/form_steps.mojo FQ_HESSENBERG): the row at or below m
    with the largest entry in column m - 1 comes to m, and the column of its number with it. i0 the matrix (i1 x i1), i2 and i3 B's
    column and C's row, which go along (i2 = 0: none)."""
    var n = a.i1
    var m = a.i4
    var best = m
    for i in range(m, n):  # the rows below
        if dgt(dabs(w[unsafe_offset=a.i0 + i * n + m - 1]), dabs(w[unsafe_offset=a.i0 + best * n + m - 1])):
            best = i
    if best == m:
        return
    for j in range(n):  # a row
        _exchanged(w, a.i0 + best * n + j, a.i0 + m * n + j)
    for i in range(n):  # a column
        _exchanged(w, a.i0 + i * n + best, a.i0 + i * n + m)
    if a.i2 != 0:
        _exchanged(w, a.i2 + best, a.i2 + m)
        _exchanged(w, a.i3 + best, a.i3 + m)


@always_inline
def _block_below(e: Int, w: DW, a: StepArgs):
    """FC_BLOCK_BELOW, row m + 1 + e of the same step: less its multiple of row m, which is kept in the place of the zero it makes
    (0 where the pivot is 0: the column is zero below m already)."""
    var n = a.i1
    var m = a.i4
    var row = a.i0 + (m + 1 + e) * n
    var top = a.i0 + m * n
    var pivot = w[unsafe_offset=top + m - 1]
    var y = D64_ZERO
    if not deq(pivot, D64_ZERO):
        y = ddiv(w[unsafe_offset=row + m - 1], pivot)
    w[unsafe_offset=row + m - 1] = y
    if deq(y, D64_ZERO):
        return
    for j in range(m, n):  # a row
        w[unsafe_offset=row + j] = dsub(w[unsafe_offset=row + j], dmul(y, w[unsafe_offset=top + j]))
    if a.i2 != 0:
        w[unsafe_offset=a.i2 + m + 1 + e] = dsub(w[unsafe_offset=a.i2 + m + 1 + e], dmul(y, w[unsafe_offset=a.i2 + m]))


@always_inline
def _block_across(e: Int, w: DW, a: StepArgs):
    """FC_BLOCK_ACROSS, the same step's inverse from the right: entry m of row e (of C's row for e = i1) and the multiples kept in column
    m - 1 of the entries after it."""
    var n = a.i1
    var m = a.i4
    var row = a.i0 + e * n if e < n else a.i3
    var v = w[unsafe_offset=row + m]
    for i in range(m + 1, n):  # the columns after it
        v = dadd(v, dmul(w[unsafe_offset=a.i0 + i * n + m - 1], w[unsafe_offset=row + i]))
    w[unsafe_offset=row + m] = v


@always_inline
def _block_coefficient(e: Int, w: DW, a: StepArgs):
    """FC_BLOCK_COEFFICIENT, coefficient e of det(s I - H_k), highest power first, H_k the leading block of size i3 = k of the Hessenberg
    matrix at i0 (i1 x i1), of the smaller blocks' coefficients: block k's k + 1 words lie at i2 + k (k + 1) / 2."""
    var n = a.i1
    var k = a.i3
    var place = a.i2 + k * (k + 1) // 2 + e
    if k == 0:
        w[unsafe_offset=place] = D64_ONE
        return
    var last = a.i2 + (k - 1) * k // 2
    var v = D64_ZERO
    if e > 0:
        v = dsub(v, dmul(w[unsafe_offset=a.i0 + (k - 1) * n + k - 1], w[unsafe_offset=last + e - 1]))
    if e < k:
        v = dadd(v, w[unsafe_offset=last + e])
    var chain = D64_ONE
    for i in range(1, min(k, e)):  # the column above the diagonal: block k - i - 1 has a coefficient e - i - 1
        chain = dmul(chain, w[unsafe_offset=a.i0 + (k - i) * n + k - i - 1])
        var c = dmul(chain, w[unsafe_offset=a.i0 + (k - i - 1) * n + k - 1])
        v = dsub(v, dmul(c, w[unsafe_offset=a.i2 + (k - i - 1) * (k - i) // 2 + e - i - 1]))
    w[unsafe_offset=place] = v


@always_inline
def form_transfer_words(n: Int, outputs: Int) -> Int:
    """The room of a transfer function (signal/form_steps.mojo FQ_TRANSFER): the matrix, D's column, the blocks' polynomials, two
    vectors."""
    return n * n + outputs + (n + 1) * (n + 2) // 2 + 2 * n


@always_inline
def _slowing(w: DW, m: Int, n: Int) -> D64:
    """A power of two at most 1 that brings the matrix's largest row sum under 1."""
    var norm = D64_ZERO
    for i in range(n):  # the rows
        var s = D64_ZERO
        for j in range(n):  # a row
            s = dadd(s, dabs(w[unsafe_offset=m + i * n + j]))
        norm = dmax(norm, s)
    var by = D64_ONE
    while _finite(norm) and dgt(dmul(norm, by), D64_ONE):  # the halvings: at most 1100
        by = dmul(by, D64_HALF)
    return by


@always_inline
def _system_scaled(e: Int, w: DW, a: StepArgs):
    """FC_SYSTEM_SCALED, word e of the i1 x i1 matrix at i0 times d0, at i2, and behind it, for each output, D's entry of the input over
    d0 (D's first at i4, i5 words a row)."""
    var size = a.i1 * a.i1
    if e < size:
        w[unsafe_offset=a.i2 + e] = dmul(w[unsafe_offset=a.i0 + e], a.d0)
    else:
        w[unsafe_offset=a.i2 + e] = dmul(w[unsafe_offset=a.i4 + (e - size) * a.i5], ddiv(D64_ONE, a.d0))


@always_inline
def _numerator_start(e: Int, w: DW, a: StepArgs):
    """FC_NUMERATOR_START, the first vector, B's column (its first word at i0, i1 words a row, i3 rows), at i2; then each output's first
    coefficient, its word at i4, at i5, i6 words a row."""
    if e < a.i3:
        w[unsafe_offset=a.i2 + e] = w[unsafe_offset=a.i0 + e * a.i1]
    else:
        w[unsafe_offset=a.i5 + (e - a.i3) * a.i6] = w[unsafe_offset=a.i4 + e - a.i3]


@always_inline
def _numerator_term(r: Int, w: DW, a: StepArgs):
    """FC_NUMERATOR_TERM, output r's coefficient of the vector at i2: C's row (i0, i1 words) times it, and D's word (i3) times the
    denominator's coefficient at i6; into i4 + r i5."""
    var sum = dmul(w[unsafe_offset=a.i3 + r], w[unsafe_offset=a.i6])
    for i in range(a.i1):  # the states
        sum = dadd(sum, dmul(w[unsafe_offset=a.i0 + r * a.i1 + i], w[unsafe_offset=a.i2 + i]))
    w[unsafe_offset=a.i4 + r * a.i5] = sum


@always_inline
def _numerator_next(i: Int, w: DW, a: StepArgs):
    """FC_NUMERATOR_NEXT, word i of the vector after the one at i2, at i3: the matrix at i0 (i1 x i1) by d0 times it, and B's column (i4,
    i5 words a row) times the denominator's coefficient at i6."""
    var sum = dmul(w[unsafe_offset=a.i6], w[unsafe_offset=a.i4 + i * a.i5])
    for l in range(a.i1):  # the states
        sum = dadd(sum, dmul(dmul(w[unsafe_offset=a.i0 + i * a.i1 + l], a.d0), w[unsafe_offset=a.i2 + l]))
    w[unsafe_offset=a.i3 + i] = sum


@always_inline
def _within(w: DW, a: StepArgs):
    """FC_WITHIN: FH_BY is 1 where the i1 coefficients at i0 are small enough for the search for their roots, else what slows the
    matrix at i2 (i3 x i3)."""
    var within = True
    for i in range(a.i1):  # the coefficients
        within = within and dle(dabs(w[unsafe_offset=a.i0 + i]), _ROOTS_MOST)
    w[unsafe_offset=FH_BY] = D64_ONE if within else _slowing(w, a.i2, a.i3)


@always_inline
def _unslow(w: DW, a: StepArgs):
    """FC_UNSLOW: the zeros at i0, the poles at i1 and the gain of a system whose time was scaled by FH_BY, as the system's own."""
    var by = w[unsafe_offset=FH_BY]
    if deq(by, D64_ONE):
        return
    var zeros = _held(w, FH_ROOTS)
    var poles = _held(w, FH_ROOTS + 1)
    var k = dmul(w[unsafe_offset=FH_GAIN], by)
    for i in range(poles):  # the poles
        var p = _c(w, a.i1, i)
        _put(w, a.i1, i, CW(ddiv(p.re, by), ddiv(p.im, by)))
    for i in range(zeros):  # the zeros
        var z = _c(w, a.i0, i)
        _put(w, a.i0, i, CW(ddiv(z.re, by), ddiv(z.im, by)))
    for _ in range(poles - zeros):  # the poles past the zeros: each a factor of the gain
        k = ddiv(k, by)
    w[unsafe_offset=FH_GAIN] = k


# ---------------------------------------------------------------- the changes of band of coefficients


@always_inline
def _powers(w: DW, at: Int, x: D64, n: Int):
    """x^0 .. x^n, each the one before times x."""
    var v = D64_ONE
    w[unsafe_offset=at] = v
    for i in range(n):  # the powers: at most the order
        v = dmul(v, x)
        w[unsafe_offset=at + i + 1] = v


@always_inline
def _leading(w: DW, at: Int, count: Int) -> Int:
    """How many zeros the `count` words at `at` begin with."""
    var start = 0
    while start < count and deq(w[unsafe_offset=at + start], D64_ZERO):  # the coefficients
        start += 1
    return start


@always_inline
def form_change_length(longer: Int) -> Int:
    """The most coefficients a side has after FC_CHANGE, of two of at most `longer`."""
    return 2 * longer + 1


@always_inline
def form_change_words(longer: Int) -> Int:
    """One side's room of FC_CHANGE: two tables of powers, or a term."""
    return 2 * (longer + 1) + form_change_length(longer)


@always_inline
def _change(e: Int, w: DW, a: StepArgs):
    """FC_CHANGE, side e (0 the numerator, 1 the denominator) of lp2lp, lp2hp, lp2bp, lp2bs or bilinear, before its normalize: i0 and
    i2 the words of b and a, i1 and i3 their counts, i4 and i5 the pairs made, how many the head's FH_COLS and FH_DEN; i6 the room, i7
    the change (BT_*, FORM_BILINEAR); d0 wo, or the square root of 2 fs, d1 bw."""
    var longer = a.i1 if a.i1 > a.i3 else a.i3
    var src = a.i0 if e == 0 else a.i2
    var count = a.i1 if e == 0 else a.i3
    var dst = a.i4 if e == 0 else a.i5
    var room = a.i6 + e * form_change_words(longer)
    var made = count
    if a.i7 == BT_LOWPASS:
        # the coefficient of s^k over wo^k, times wo to the denominator's degree
        _powers(w, room, a.d0, longer)
        var top = w[unsafe_offset=room + a.i3 - 1]
        for i in range(count):  # the coefficients
            _put(w, dst, i, CW(ddiv(dmul(w[unsafe_offset=src + i], top), w[unsafe_offset=room + count - 1 - i]), D64_ZERO))
    elif a.i7 == BT_HIGHPASS:
        # s becomes wo / s
        _powers(w, room, a.d0, longer)
        made = longer
        for i in range(longer):  # the coefficients
            var v = D64_ZERO
            if i < count:
                v = dmul(w[unsafe_offset=src + count - 1 - i], w[unsafe_offset=room + i])
            _put(w, dst, i, CW(v, D64_ZERO))
    elif a.i7 == FORM_BILINEAR:
        # sum_q c_q ((z + 1) / fac)^(n - q) ((z - 1) fac)^q over the powers q of s
        var lead_b = _leading(w, a.i0, a.i1)
        var lead_a = _leading(w, a.i2, a.i3)
        var left = count - (lead_b if e == 0 else lead_a)
        var n = a.i1 - lead_b if a.i1 - lead_b > a.i3 - lead_a else a.i3 - lead_a
        n = n - 1 if n > 0 else 0
        made = n + 1
        for j in range(n + 1):  # the sum's coefficients
            _put(w, dst, j, _ZERO)
        for q in range(left):  # the coefficients
            for j in range(n + 1):  # the term's coefficients
                w[unsafe_offset=room + j] = D64_ZERO
            w[unsafe_offset=room] = w[unsafe_offset=src + count - 1 - q]
            for i in range(n):  # the factors
                var minus = i >= n - q
                var lead = a.d0 if minus else ddiv(D64_ONE, a.d0)
                for j in range(i + 1, 0, -1):  # the product's coefficients, from the last
                    var before = dmul(w[unsafe_offset=room + j - 1], lead)
                    w[unsafe_offset=room + j] = dadd(dmul(w[unsafe_offset=room + j], lead), dneg(before) if minus else before)
                w[unsafe_offset=room] = dmul(w[unsafe_offset=room], lead)
            for j in range(n + 1):  # the sum's coefficients
                w[unsafe_offset=dst + 2 * j] = dadd(w[unsafe_offset=dst + 2 * j], w[unsafe_offset=room + j])
    else:
        # s becomes (s^2 + wo^2) / (bw s), or its inverse, times s^m, m the larger degree
        var stop = a.i7 == BT_BANDSTOP
        var m = longer - 1
        var degree = count - 1
        var length = 2 * m if stop else degree + m
        made = length + 1
        for i in range(made):  # the coefficients
            _put(w, dst, i, _ZERO)
        var width = room + m + 1
        _powers(w, room, dmul(a.d0, a.d0), m)
        _powers(w, width, a.d1, m)
        for i in range(degree + 1):  # the coefficients
            var powers = m - i if stop else i
            var choose = D64_ONE  # powers over k: exact while below 2^53
            for k in range(powers + 1):  # a power's binomial terms
                var j = i + 2 * k if stop else m - i + 2 * k
                var term = dmul(dmul(choose, w[unsafe_offset=src + degree - i]), w[unsafe_offset=room + powers - k])
                term = dmul(term, w[unsafe_offset=width + i]) if stop else ddiv(term, w[unsafe_offset=width + i])
                w[unsafe_offset=dst + 2 * (length - j)] = dadd(w[unsafe_offset=dst + 2 * (length - j)], term)
                choose = dfloor(dadd(ddiv(dmul(choose, dfrom_int(powers - k)), dfrom_int(k + 1)), D64_HALF))
    _tell(w, FH_COLS + e, made)


@always_inline
def _change_roots(w: DW, a: StepArgs):
    """FC_CHANGE_ROOTS, lp2lp_zpk, lp2hp_zpk, lp2bp_zpk, lp2bs_zpk or bilinear_zpk in place: i0 the zeros, i1 of them, i2 the poles, i3
    of them, 2 i3 + 2 pairs' room each, i4 two more tables of as many, i7 the change; d0 wo or fs, d1 bw, d2 the gain."""
    var nz = a.i1
    var np = a.i3
    var k = a.d2
    var z = w.unsafe_offset(a.i0)
    var p = w.unsafe_offset(a.i2)
    if a.i7 == FORM_BILINEAR:
        iir_to_digital(a.d0, z, p, nz, np, k)
    else:
        iir_change_band(a.i7, a.d0, a.d1, z, p, w.unsafe_offset(a.i4), w.unsafe_offset(a.i4 + 4 * a.i3 + 4), nz, np, k)
    _tell(w, FH_ROOTS, nz)
    _tell(w, FH_ROOTS + 1, np)
    w[unsafe_offset=FH_GAIN] = k


# ---------------------------------------------------------------- the groups of equal roots


@always_inline
def _above(a: CW, b: CW) -> Bool:
    """numpy's order of complex numbers."""
    return dgt(a.re, b.re) or (deq(a.re, b.re) and dgt(a.im, b.im))


@always_inline
def _taken_in(v: CW, c: CW, how: Int) -> CW:
    """What stands for a group so far, v, and one more root of it."""
    if how == REDUCE_MEAN:
        return cw_add(v, c)
    if how == REDUCE_MAX:
        if _above(c, v):
            return c
        return v
    if _above(v, c):
        return c
    return v


@always_inline
def _stands(v: CW, count: Int, how: Int) -> CW:
    if how == REDUCE_MEAN:
        return CW(ddiv(v.re, dfrom_int(count)), ddiv(v.im, dfrom_int(count)))
    return v


@always_inline
def form_unique(w: DW, p: Int, n: Int, tol: D64, how: Int, dst: Int, counts: Int, used: Int) -> Int:
    """unique_roots: each root not yet in a group takes every such root within tol of it. The groups' values into the pairs at `dst`,
    their counts into the words at `counts`; `used`: n words."""
    for i in range(n):  # the roots
        w[unsafe_offset=used + i] = 0
    var found = 0
    for i in range(n):  # the roots
        if w[unsafe_offset=used + i] != 0:
            continue
        var first = _c(w, p, i)
        var v = first
        var count = 1
        for j in range(i, n):  # the roots after it
            if w[unsafe_offset=used + j] == 0 and dle(cw_abs(cw_sub(_c(w, p, j), first)), tol):
                w[unsafe_offset=used + j] = 1
                if j > i:
                    v = _taken_in(v, _c(w, p, j), how)
                    count += 1
        _put(w, dst, found, _stands(v, count, how))
        _tell(w, counts + found, count)
        found += 1
    return found


@always_inline
def form_neighbours(w: DW, p: Int, n: Int, tol: D64, how: Int, dst: Int, counts: Int) -> Int:
    """scipy's _group_poles: neighbours in the list within tol of a group's first root, and `how` of them stands for the group.
    (SciPy 1.18.1 fills a group with copies of its first root, so its rtype changes nothing: a defect, not copied; lane w777.)"""
    var found = 0
    var at = 0
    while at < n:  # the groups
        var first = _c(w, p, at)
        var v = first
        var count = 1
        while at + count < n and not dgt(cw_abs(cw_sub(_c(w, p, at + count), first)), tol):  # its poles
            v = _taken_in(v, _c(w, p, at + count), how)
            count += 1
        _put(w, dst, found, _stands(v, count, how))
        _tell(w, counts + found, count)
        found += 1
        at += count
    return found


@always_inline
def form_by_size(w: DW, roots: Int, counts: Int, n: Int):
    """The groups by ascending |root|, ties in their order."""
    for i in range(1, n):  # the groups
        var x = _c(w, roots, i)
        var c = w[unsafe_offset=counts + i]
        var size = cw_abs(x)
        var j = i - 1
        while j >= 0 and dlt(size, cw_abs(_c(w, roots, j))):  # the groups before it
            _put(w, roots, j + 1, _c(w, roots, j))
            w[unsafe_offset=counts + j + 1] = w[unsafe_offset=counts + j]
            j -= 1
        _put(w, roots, j + 1, x)
        w[unsafe_offset=counts + j + 1] = c


@always_inline
def _all_real(w: DW, at: Int, count: Int) -> Bool:
    for i in range(count):  # a filter's numbers
        if not deq(w[unsafe_offset=at + 2 * i + 1], D64_ZERO):
            return False
    return True


@always_inline
def _groups(w: DW, a: StepArgs):
    """FC_GROUPS, unique_roots: i0 the roots, i1 of them, i2 the values, i3 the counts, i4 a room of i1 words, i5 how; d0 tol."""
    var found = form_unique(w, a.i0, a.i1, a.d0, a.i5, a.i2, a.i3, a.i4)
    _tell(w, FH_GROUPS, found)
    _tell(w, FH_REAL, 1 if _all_real(w, a.i2, found) else 0)


# ---------------------------------------------------------------- partial fractions


@always_inline
def _trim(w: DW, a: StepArgs):
    """FC_TRIM, the first step of residue and residuez: i0 b, i1 of them, i2 a, i3 of them, without their leading zeros, into i4 and
    i5, FH_COLS and FH_DEN of them; i6: residuez, whose polynomials are read backwards, so that its trailing zeros are leading ones
    here, and a turned round again into i7, whose roots are the poles (i7 is a's copy for residue)."""
    _tell(w, FH_STATUS, FS_OK)
    for side in range(2):  # b, then a
        var src = a.i0 if side == 0 else a.i2
        var count = a.i1 if side == 0 else a.i3
        var dst = a.i4 if side == 0 else a.i5
        var kept = 0
        for i in range(count):  # the coefficients
            var c = _c(w, src, count - 1 - i if a.i6 != 0 else i)
            if kept > 0 or not _is_zero(c):
                _put(w, dst, kept, c)
                kept += 1
        _tell(w, FH_COLS + side, kept)
    var n = _held(w, FH_DEN)
    if n == 0:
        _tell(w, FH_STATUS, FS_ZERO_DENOMINATOR)
    elif a.i6 != 0 and _is_zero(_c(w, a.i5, n - 1)):
        _tell(w, FH_STATUS, FS_FIRST_ZERO)
        _tell(w, FH_DEN, 0)
        n = 0
    for i in range(n):  # the denominator
        _put(w, a.i7, i, _c(w, a.i5, n - 1 - i if a.i6 != 0 else i))


@always_inline
def form_fractions_words(nb: Int, na: Int) -> Int:
    """FC_FRACTIONS' room: the groups' values (turned too), their counts, a group's product and terms, the numerator twice."""
    return 10 * na + 4 * max(nb, na) + 8


@always_inline
def _fractions(w: DW, a: StepArgs):
    """FC_FRACTIONS, residue and residuez: i0 b (FH_COLS) and i1 a (FH_DEN) as FC_TRIM left them, i2 the poles (FH_ROOTS + 1 of them:
    FC_ROOTS' element 1), i3 the residues made, i4 the poles in their order, i5 the polynomial part (FH_K), i6 the room, i7 how, and 4
    more for residuez; d0 tol.

    THE RESIDUES of a group, (s - p)^1 first: with t = s - p, N(p + t) over the product of the other poles' (t + p - p_j) as a
    series in t: its first m terms are the residues, the one of (s - p)^m first. The product is made of the poles' differences; SciPy
    multiplies the factors out and evaluates that polynomial at the pole, where it cancels (lane w831)."""
    var how = a.i7 % 4
    var z_form = a.i7 >= 4
    var nb = _held(w, FH_COLS)
    var na = _held(w, FH_DEN)
    var np = _held(w, FH_ROOTS + 1)
    _tell(w, FH_K, 0)
    _tell(w, FH_REAL, 1)
    if na == 0:  # (refused before)
        return
    var groups = a.i6
    var turned = groups + 2 * na
    var counts = turned + 2 * na
    var used = counts + na
    var low = used + na
    var block = low + 2 * na
    var numer = block + 2 * na
    if nb == 0:
        for i in range(np):  # the poles
            _put(w, a.i4, i, _c(w, a.i2, i))
            _put(w, a.i3, i, _ZERO)
            _tell(w, counts + i, 1)
        form_by_size(w, a.i4, counts, np)
        _tell(w, FH_REAL, 1 if _all_real(w, a.i4, np) else 0)
        return
    var first = 0
    if nb >= na:
        var steps = form_divide(w, a.i0, nb, a.i1, na)
        for i in range(steps):  # the quotient
            _put(w, a.i5, i, _c(w, a.i0, steps - 1 - i if z_form else i))
        _tell(w, FH_K, steps)
        first = steps
        nb = na - 1
    var real = _all_real(w, a.i5, _held(w, FH_K))
    if np > 0:
        var many = form_unique(w, a.i2, np, a.d0, how, groups, counts, used)
        form_by_size(w, groups, counts, many)
        for i in range(many):  # the groups
            var root = _c(w, groups, i)
            _put(w, turned, i, cw_div(_ONE, root) if z_form else root)
        var last = _c(w, a.i1, 0)
        var next = 0
        for i in range(many):  # the groups
            var pole = _c(w, turned, i)
            var m = _held(w, counts + i)
            # the product's first m coefficients, the constant first
            for l in range(m):  # a root's multiplicity
                _put(w, low, l, _ZERO)
            _put(w, low, 0, _ONE)
            for j in range(many):  # the other groups
                if j == i:
                    continue
                var gap = cw_sub(pole, _c(w, turned, j))
                for _ in range(_held(w, counts + j)):  # a root's multiplicity
                    for l in range(m - 1, 0, -1):  # the coefficients
                        _put(w, low, l, cw_add(cw_mul(_c(w, low, l), gap), _c(w, low, l - 1)))
                    _put(w, low, 0, cw_mul(_c(w, low, 0), gap))
            # the numerator's: what repeated divisions by s - p leave
            for l in range(nb):  # the coefficients
                _put(w, numer, l, _c(w, a.i0, first + l))
            for l in range(m):  # a root's multiplicity
                var held = _ZERO
                for e in range(nb - l):  # the coefficients
                    held = cw_add(cw_mul(held, pole), _c(w, numer, e))
                    _put(w, numer, e, held)
                var r = held
                for e in range(l):  # the terms before it
                    r = cw_sub(r, cw_mul(_c(w, low, l - e), _c(w, block, e)))
                _put(w, block, l, cw_div(r, _c(w, low, 0)))
            var power = _ONE
            var value = _c(w, groups, i)
            for l in range(m):  # a root's multiplicity
                _put(w, a.i4, next, value)
                var r = _c(w, block, m - 1 - l)
                if z_form:
                    power = cw_mul(power, cw_neg(value))
                    r = cw_mul(r, power)
                _put(w, a.i3, next, cw_div(r, last))
                next += 1
        real = real and _all_real(w, a.i3, np) and _all_real(w, a.i4, np)
    _tell(w, FH_REAL, 1 if real else 0)


@always_inline
def _times_monomial(w: DW, at: Int, count: Int, root: CW):
    """The `count` coefficients at `at` times s - root, in place."""
    var c = cw_neg(root)
    _put(w, at, count, _ZERO)
    for i in range(count, 0, -1):  # the coefficients, from the last
        _put(w, at, i, cw_add(_c(w, at, i), cw_mul(_c(w, at, i - 1), c)))


@always_inline
def form_whole_words(np: Int) -> Int:
    """FC_WHOLE's room: the groups' values and counts, a factor."""
    return 3 * np + 2 * (np + 1)


@always_inline
def _whole(w: DW, a: StepArgs):
    """FC_WHOLE, invres and invresz: i0 the residues, i1 of them, i2 the poles, i3 of them, i4 the polynomial part, whose count is
    the whole number d1; i5 the denominator made (i3 + 1 pairs), then the numerator (as many and the part's more), i6 the room, i7
    how, and 4 more for invresz; d0 tol. Each fraction's own denominator divides the product of all the poles' factors: what is left
    of it is the product of the others' and of the group's own factors past its power (scipy's _compute_factors)."""
    var how = a.i7 % 4
    var z_form = a.i7 >= 4
    var np = a.i3
    var nr = a.i1
    var given = Int(a.d1)
    var groups = a.i6
    var counts = groups + 2 * np
    var factor = counts + np
    var many = form_neighbours(w, a.i2, np, a.d0, how, groups, counts)
    var length = 1
    _put(w, a.i5, 0, _ONE)
    for i in range(many):  # the groups
        for _ in range(_held(w, counts + i)):  # a root's multiplicity
            _times_monomial(w, a.i5, length, _c(w, groups, i))
            length += 1
    # the polynomial part without its leading zeros (invresz: read backwards)
    var lead = 0
    while lead < given and _is_zero(_c(w, a.i4, given - 1 - lead if z_form else lead)):  # the part's leading zeros
        lead += 1
    var nk = given - lead
    var size = np + nk if nk > 0 else 1
    var num = a.i5 + 2 * (np + 1)
    # how many the fractions have: the first factor is the longest
    var reach = 1
    if (nr if nr < np else np) > 0:
        reach = np
    if reach > size:
        size = reach
    for i in range(size):  # the numerator's coefficients
        _put(w, num, i, _ZERO)
    # the numerator is summed highest power first; invresz's terms are read backwards and stand at the end all the same
    for i in range(nk):  # the part's coefficients
        var c = _c(w, a.i4, given - 1 - (lead + i) if z_form else lead + i)
        for j in range(np + 1):  # the denominator's
            var at = size - (np + nk) + i + j
            _put(w, num, at, cw_add(_c(w, num, at), cw_mul(c, _c(w, a.i5, np - j if z_form else j))))
    var next = 0
    for i in range(many):  # the groups
        var m = _held(w, counts + i)
        for l in range(m):  # its powers, the first with m - 1 of its own factors left
            if next >= nr:
                break
            var count = 1
            _put(w, factor, 0, _ONE)
            for j in range(many):  # every pole's factor but the ones divided out
                var times = _held(w, counts + j)
                if j == i:
                    times = m - 1 - l
                for _ in range(times):  # a root's multiplicity
                    _times_monomial(w, factor, count, _c(w, groups, j))
                    count += 1
            var r = _c(w, a.i0, next)
            for j in range(count):  # the coefficients
                var at = size - count + j
                _put(w, num, at, cw_add(_c(w, num, at), cw_mul(r, _c(w, factor, count - 1 - j if z_form else j))))
            next += 1
    if z_form:  # in ascending powers of z^-1
        for i in range(size // 2):  # the coefficients
            var c = _c(w, num, i)
            _put(w, num, i, _c(w, num, size - 1 - i))
            _put(w, num, size - 1 - i, c)
    _tell(w, FH_COLS, size)
    _tell(w, FH_REAL, 1 if _all_real(w, num, size) and _all_real(w, a.i5, np + 1) else 0)


# ---------------------------------------------------------------- a filter's state, and its frequencies


@always_inline
def _state(e: Int, w: DW, a: StepArgs):
    """FC_STATE, element e of lfiltic: the state that left the outputs y and the inputs x, the most recent first; zeros past their
    ends. i0 b, i1 of them, i2 a, i3 of them, i4 y, i5 of them, i6 the answer; x, d0 of them as a whole number, behind y."""
    var m = a.i1 - 1
    var n = a.i3 - 1
    var given = Int(a.d0)
    var x = a.i4 + a.i5
    var zi = D64_ZERO
    if e < m:
        for j in range(m - e):  # the inputs before
            if j < given:
                zi = dadd(zi, dmul(w[unsafe_offset=a.i0 + e + 1 + j], w[unsafe_offset=x + j]))
    if e < n:
        var s = D64_ZERO
        for j in range(n - e):  # the outputs before
            if j < a.i5:
                s = dadd(s, dmul(w[unsafe_offset=a.i2 + e + 1 + j], w[unsafe_offset=a.i4 + j]))
        zi = dsub(zi, s)
    var lead = w[unsafe_offset=a.i2]
    if not deq(lead, D64_ONE):
        zi = ddiv(zi, lead)
    w[unsafe_offset=a.i6 + e] = zi


@always_inline
def _even(x: D64) -> D64:
    """To the nearest whole number, a tie to the even one."""
    var near = dfloor(dadd(x, D64_HALF))
    if deq(dsub(near, x), D64_HALF) and not deq(dmul(dfloor(dmul(near, D64_HALF)), D64_TWO), near):
        near = dsub(near, D64_ONE)
    return near


@always_inline
def _decades(x: D64) -> D64:
    """log10 x, exact at the powers of ten."""
    var v = ddiv(dlog(x), _LN10)
    var near = _even(v)
    if dlt(dabs(dsub(v, near)), _NEAR_DECADE):
        return near
    return v


@always_inline
def _span(w: DW, a: StepArgs):
    """FC_SPAN, findfreqs' ends: i0 the FH_ROOTS zeros, i1 the FH_ROOTS + 1 poles, i2 the logarithms of the first and the last
    frequency. Powers of ten: a decade's edge is a matter of the logarithm's last digit, so it is taken from the exact decades."""
    var zeros = _held(w, FH_ROOTS)
    var poles = _held(w, FH_ROOTS + 1)
    var most = D64_ZERO
    var least = D64_ZERO
    var seen = 0
    var shift = poles if poles > 0 else 1
    for k in range(zeros + shift):  # a filter's roots
        var r = CW(_NEG_THOUSAND, D64_ZERO)
        if poles > 0 or k > 0:
            var pole = k < poles
            r = _c(w, a.i1, k) if pole else _c(w, a.i0, k - shift)
            if dlt(r.im, D64_ZERO) or (not pole and dle(_FAR_ZERO, cw_abs(r))):
                continue
        var zero = D64_ONE if dlt(cw_abs(r), _AT_ORIGIN) else D64_ZERO
        var size = dabs(dadd(r.re, zero))
        var high = dadd(dmul(_THREE, size), dmul(_THREE_HALVES, r.im))
        var low = dadd(size, dmul(D64_TWO, r.im))
        if seen == 0 or dgt(high, most):
            most = high
        if seen == 0 or dlt(low, least):
            least = low
        seen += 1
    w[unsafe_offset=a.i2 + 1] = _even(dadd(_decades(most), D64_HALF))
    w[unsafe_offset=a.i2] = _even(dsub(_decades(dmul(_TENTH, least)), D64_HALF))


@always_inline
def form_spaced(e: Int, count: Int, low: D64, high: D64) -> D64:
    """Frequency e of `count`, equally spaced by their logarithms between 10^low and 10^high."""
    var share = ddiv(dfrom_int(e), dfrom_int(count - 1 if count > 1 else 1))
    return dpow(_TEN, dadd(low, dmul(dsub(high, low), share)))


# ---------------------------------------------------------------- the dispatch


@always_inline
def form_cell[CELL: Int](e: Int, w: DW, a: StepArgs):
    """Element e of the step CELL (module note)."""
    comptime if CELL == FC_PAIR:
        # word e at i0 as the pair e at i1
        _put(w, a.i1, e, CW(w[unsafe_offset=a.i0 + e], D64_ZERO))
    elif CELL == FC_REAL:
        # the real part of the pair e at i0 as the word e at i1
        w[unsafe_offset=a.i1 + e] = w[unsafe_offset=a.i0 + 2 * e]
    elif CELL == FC_NORMAL:
        _normal(w, a)
    elif CELL == FC_ROOTS:
        _roots(e, w, a)
    elif CELL == FC_SECTION_ROOTS:
        _section_roots(e, w, a)
    elif CELL == FC_SECTION_GAIN:
        _section_gain(w, a)
    elif CELL == FC_SECTIONS:
        _sections(w, a)
    elif CELL == FC_STATES:
        _states(w, a)
    elif CELL == FC_POLYNOMIALS:
        _polynomials(e, w, a)
    elif CELL == FC_BLOCK_PIVOT:
        _block_pivot(w, a)
    elif CELL == FC_BLOCK_BELOW:
        _block_below(e, w, a)
    elif CELL == FC_BLOCK_ACROSS:
        _block_across(e, w, a)
    elif CELL == FC_BLOCK_COEFFICIENT:
        _block_coefficient(e, w, a)
    elif CELL == FC_SYSTEM_SCALED:
        _system_scaled(e, w, a)
    elif CELL == FC_NUMERATOR_START:
        _numerator_start(e, w, a)
    elif CELL == FC_NUMERATOR_TERM:
        _numerator_term(e, w, a)
    elif CELL == FC_NUMERATOR_NEXT:
        _numerator_next(e, w, a)
    elif CELL == FC_WITHIN:
        _within(w, a)
    elif CELL == FC_UNSLOW:
        _unslow(w, a)
    elif CELL == FC_CHANGE:
        _change(e, w, a)
    elif CELL == FC_CHANGE_ROOTS:
        _change_roots(w, a)
    elif CELL == FC_TRIM:
        _trim(w, a)
    elif CELL == FC_FRACTIONS:
        _fractions(w, a)
    elif CELL == FC_WHOLE:
        _whole(w, a)
    elif CELL == FC_GROUPS:
        _groups(w, a)
    elif CELL == FC_STATE:
        _state(e, w, a)
    elif CELL == FC_SPAN:
        _span(w, a)
    else:
        comptime assert CELL == FC_SPACED, "signal/form_cells.mojo: no such step"
        # frequency e of i2 between the two logarithms at i0, into i1
        w[unsafe_offset=a.i1 + e] = form_spaced(e, a.i2, w[unsafe_offset=a.i0], w[unsafe_offset=a.i0 + 1])
