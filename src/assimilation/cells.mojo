# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE UNIT OF A LAUNCH of the ensemble Kalman methods, over the words of optimize/word_column.mojo, whose two columns run it: the host's cores and
one GPU thread a unit. Every number is a float64 in its 64-bit word; a sum is folded in ascending order by one fused step a term, so the words are
the same on every column. A unit writes words that no other unit of its launch reads or writes. No allocation, no state.

Each function names the integers of its launch (QuadArgs i0 ..)."""
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, dcanon, ddiv, dfma, dfrom_f32, dfrom_int, dgt, disnan, dle, dlt, dmax, dmul, dneg, dsqrt,
    dsub, dw,
)
from assimilation.words import (
    EB_AVERAGE, EB_REST, EB_SPREAD, EC_CLEAN, EC_DRAW, EC_GASPARI_COHN, EC_JUDGE, EC_LAY, EC_LENGTH_PULL, EC_MISFIT, EC_MISFIT_PULL, EC_MIX,
    EC_PEAK, EC_PRODUCT, EC_PULL, EC_RESIDUE, EC_RIDGE, EC_ROOT_BEGIN, EC_ROOT_END, EC_SEEN, EC_SPREAD, EC_SPREAD_PULL, EC_SUM, EC_SWEEP, EC_TAKEN,
    EC_TAPER, EC_TIMES, EC_TRACE, EC_VALUE, ED_A, ED_B, ED_DST, ED_EXTENTS, ED_FIRST, ED_KEEP, ED_NONE, ED_SCALE, ED_W, EJ_AVERAGE, EJ_MEAN,
    EJ_SPREAD, EL_AVERAGE, EL_REST, EP_ONE, EP_STEP, EP_STEP_TWO, EP_TWO,
)
from optimize.quad_words import QuadArgs
from optimize.word_column import IntegerP, SingleP, TableP, WordBody, WordDevice, WordHost, WordP
from randstreams.stream import rs_normal_at, rs_stream_words
from usermodel.eval import um_adjoints_zeroed, um_backward, um_forward, um_header, um_load_three, um_read_inputs, um_ref
from usermodel.words import UH_D, UH_OUT, UH_OUTN, UH_SLOTS

comptime _W = DType.uint64
comptime _THREE_HALVES = UInt64(0x3FF8000000000000)
comptime _LESS_HALF = UInt64(0xBFE0000000000000)
# Gaspari and Cohn's coefficients (each a word at compile time: an Apple kernel holds no Float64)
comptime _LESS_QUARTER = dw(-0.25)
comptime _FIVE_EIGHTHS = dw(0.625)
comptime _FIVE_THIRDS = dw(1.6666666666666667)
comptime _LESS_FIVE_THIRDS = dw(-1.6666666666666667)
comptime _TWELFTH = dw(0.08333333333333333)
comptime _LESS_FIVE = dw(-5.0)
comptime _FOUR = dw(4.0)
comptime _TWO_THIRDS = dw(0.6666666666666666)


# ---------------------------------------------------------------- described sums


@always_inline
def _whole(w: WordP, at: Int) -> Int:
    return Int(w[unsafe_offset=at])


@always_inline
def _begins(w: WordP, row: Int, shift: Int, first: Int, o0: Int, o1: Int, o2: Int, o3: Int) -> Int:
    """Where an array (its eight words at `row`) stands for the outer places."""
    return (_whole(w, row) + shift + first * _whole(w, row + ED_FIRST) + o0 * _whole(w, row + 1) + o1 * _whole(w, row + 2)
            + o2 * _whole(w, row + 3) + o3 * _whole(w, row + 4))


@always_inline
def _extent(w: WordP, row: Int, axis: Int, count: Int) -> Int:
    var n = _whole(w, row + ED_EXTENTS + axis)
    return n if n > 0 else count


@always_inline
def ensemble_sum[WEIGHTED: Bool](u: Int, a: QuadArgs, w: WordP):
    """EC_SUM (assimilation/words.mojo). i0 the row, i1 the first local analysis, i2 their count, i3 .. i6 the shifts of dst, a, b and w."""
    var row = a.i0
    var n3 = _extent(w, row, 3, a.i2)
    var n2 = _extent(w, row, 2, a.i2)
    var n1 = _extent(w, row, 1, a.i2)
    var rest = u // n3
    var o3 = u - rest * n3
    var o1 = rest // n2
    var o2 = rest - o1 * n2
    var o0 = o1 // n1
    o1 -= o0 * n1
    var pa = _begins(w, row + ED_A, a.i4, a.i1, o0, o1, o2, o3)
    var pb = _begins(w, row + ED_B, a.i5, a.i1, o0, o1, o2, o3)
    var a0 = _whole(w, row + ED_A + 5)
    var a1 = _whole(w, row + ED_A + 6)
    var b0 = _whole(w, row + ED_B + 5)
    var b1 = _whole(w, row + ED_B + 6)
    var pw = 0
    var w0 = 0
    var w1 = 0
    comptime if WEIGHTED:
        pw = _begins(w, row + ED_W, a.i6, a.i1, o0, o1, o2, o3)
        w0 = _whole(w, row + ED_W + 5)
        w1 = _whole(w, row + ED_W + 6)
    var m1 = _extent(w, row, 5, a.i2)
    var total = D64_ZERO
    for f0 in range(_extent(w, row, 4, a.i2)):  # the outer sum
        var qa = pa + f0 * a0
        var qb = pb + f0 * b0
        var qw = pw + f0 * w0
        for f1 in range(m1):  # the inner one
            comptime if WEIGHTED:
                total = dfma(dmul(w[unsafe_offset=qa + f1 * a1], w[unsafe_offset=qb + f1 * b1]), w[unsafe_offset=qw + f1 * w1], total)
            else:
                total = dfma(w[unsafe_offset=qa + f1 * a1], w[unsafe_offset=qb + f1 * b1], total)
    total = dmul(total, w[unsafe_offset=row + ED_SCALE])
    var to = _begins(w, row + ED_DST, a.i3, a.i1, o0, o1, o2, o3)
    if w[unsafe_offset=row + ED_KEEP] != UInt64(0):
        total = dadd(w[unsafe_offset=to], total)
    w[unsafe_offset=to] = total


@always_inline
def ensemble_mix(u: Int, a: QuadArgs, w: WordP):
    """EC_MIX, with EC_SUM's integers."""
    var row = a.i0
    var n3 = _extent(w, row, 3, a.i2)
    var n2 = _extent(w, row, 2, a.i2)
    var n1 = _extent(w, row, 1, a.i2)
    var rest = u // n3
    var o3 = u - rest * n3
    var o1 = rest // n2
    var o2 = rest - o1 * n2
    var o0 = o1 // n1
    o1 -= o0 * n1
    var made = D64_ZERO
    if w[unsafe_offset=row + ED_A] != ED_NONE:
        made = dmul(w[unsafe_offset=row + ED_SCALE], w[unsafe_offset=_begins(w, row + ED_A, a.i4, a.i1, o0, o1, o2, o3)])
    if w[unsafe_offset=row + ED_B] != ED_NONE:
        made = dfma(w[unsafe_offset=row + ED_SCALE + 1], w[unsafe_offset=_begins(w, row + ED_B, a.i5, a.i1, o0, o1, o2, o3)], made)
    if w[unsafe_offset=row + ED_W] != ED_NONE:
        made = dfma(w[unsafe_offset=row + ED_SCALE + 2], w[unsafe_offset=_begins(w, row + ED_W, a.i6, a.i1, o0, o1, o2, o3)], made)
    var to = _begins(w, row + ED_DST, a.i3, a.i1, o0, o1, o2, o3)
    if w[unsafe_offset=row + ED_KEEP] != UInt64(0):
        made = dadd(w[unsafe_offset=to], made)
    w[unsafe_offset=to] = made


# ---------------------------------------------------------------- square matrices, many at once


@always_inline
def ensemble_product[KIND: Int](u: Int, a: QuadArgs, w: WordP):
    """EC_PRODUCT. Element u of matrices of N rows one behind another. i0 dst, i1 a, i2 b, i3 c, i4 d, i5 N."""
    var n = a.i5
    var q = u // (n * n)
    var i = (u - q * n * n) // n
    var j = u - q * n * n - i * n
    var base = q * n * n
    var total = D64_ZERO
    for k in range(n):  # the inner index
        total = dfma(w[unsafe_offset=a.i1 + base + i * n + k], w[unsafe_offset=a.i2 + base + k * n + j], total)
    comptime if KIND == EP_TWO or KIND == EP_STEP_TWO:
        for k in range(n):  # and of the second product
            total = dfma(w[unsafe_offset=a.i3 + base + i * n + k], w[unsafe_offset=a.i4 + base + k * n + j], total)
    comptime if KIND == EP_STEP or KIND == EP_STEP_TWO:
        total = dmul(_LESS_HALF, total)
    comptime if KIND == EP_STEP:
        if i == j:
            total = dadd(_THREE_HALVES, total)
    w[unsafe_offset=a.i0 + u] = total


@always_inline
def ensemble_trace(q: Int, a: QuadArgs, w: WordP):
    """EC_TRACE. The trace of matrix q of N rows; 1 of a matrix of zeros. i0 the matrices, i1 N, i2 the traces."""
    var n = a.i1
    var total = D64_ZERO
    for i in range(n):  # the diagonal
        total = dadd(total, w[unsafe_offset=a.i0 + q * n * n + i * (n + 1)])
    w[unsafe_offset=a.i2 + q] = D64_ONE if total == D64_ZERO else total


@always_inline
def ensemble_root_begin[DIRECTED: Bool](u: Int, a: QuadArgs, w: WordP):
    """EC_ROOT_BEGIN. Element u of the coupled iteration's start: y = A / trace, z = I. i0 A, i1 N, i2 the traces, i3 y, i4 z; DIRECTED: i5 a direction
    E, i6 its dy = E / trace, i7 dz = 0."""
    var n = a.i1
    var q = u // (n * n)
    var at = u - q * n * n
    var size = w[unsafe_offset=a.i2 + q]
    w[unsafe_offset=a.i3 + u] = ddiv(w[unsafe_offset=a.i0 + u], size)
    w[unsafe_offset=a.i4 + u] = D64_ONE if at % (n + 1) == 0 else D64_ZERO
    comptime if DIRECTED:
        w[unsafe_offset=a.i6 + u] = ddiv(w[unsafe_offset=a.i5 + u], size)
        w[unsafe_offset=a.i7 + u] = D64_ZERO


@always_inline
def ensemble_root_end[ROOT: Bool](u: Int, a: QuadArgs, w: WordP):
    """EC_ROOT_END. The root y sqrt(trace), or the inverse root z / sqrt(trace), times the number at i4. i0 y or z, i1 N, i2 the traces, i3 dst."""
    var size = dsqrt(w[unsafe_offset=a.i2 + u // (a.i1 * a.i1)])
    var made = w[unsafe_offset=a.i0 + u]
    comptime if ROOT:
        made = dmul(made, size)
    else:
        made = ddiv(made, size)
    w[unsafe_offset=a.i3 + u] = dmul(made, w[unsafe_offset=a.i4])


@always_inline
def ensemble_peak(u: Int, a: QuadArgs, w: WordP):
    """EC_PEAK. The largest of run u, of i3 numbers, of i1 numbers from i0 on, to i2 + u; a number that is no number is the answer."""
    var first = u * a.i3
    var most = w[unsafe_offset=a.i0 + first]
    for k in range(first + 1, min(first + a.i3, a.i1)):  # (one number a matrix, or a row)
        var x = w[unsafe_offset=a.i0 + k]
        if disnan(x) or dgt(x, most):
            most = x
        if disnan(most):
            break
    w[unsafe_offset=a.i2 + u] = most


@always_inline
def ensemble_residue[OF_INVERSE: Bool](i: Int, a: QuadArgs, w: WordP):
    """EC_RESIDUE. Row i's largest of |I - z y|, or of |y y - A / trace|. i0 y, i1 z or A, i2 N, i3 the trace, i4 dst."""
    var n = a.i2
    var most = D64_ZERO
    for j in range(n):  # the row's elements
        var total = D64_ZERO
        var due: D64
        comptime if OF_INVERSE:
            for k in range(n):
                total = dfma(w[unsafe_offset=a.i1 + i * n + k], w[unsafe_offset=a.i0 + k * n + j], total)
            due = D64_ONE if i == j else D64_ZERO
        else:
            for k in range(n):
                total = dfma(w[unsafe_offset=a.i0 + i * n + k], w[unsafe_offset=a.i0 + k * n + j], total)
            due = ddiv(w[unsafe_offset=a.i1 + i * n + j], w[unsafe_offset=a.i3])
        var off = dabs(dsub(total, due))
        if disnan(off) or dgt(off, most):
            most = off
        if disnan(most):
            break
    w[unsafe_offset=a.i4 + i] = most


@always_inline
def ensemble_sweep(u: Int, a: QuadArgs, w: WordP):
    """EC_SWEEP. Element u after the turn of pivot k, Gauss and Jordan's elimination in place: after N turns the matrix is its inverse. No pivot is
    sought: the matrices are (N - 1) I and a sum of squares. i0 src, i1 dst, i2 N, i3 k."""
    var n = a.i2
    var k = a.i3
    var base = u // (n * n) * n * n
    var i = (u - base) // n
    var j = u - base - i * n
    var pivot = ddiv(D64_ONE, w[unsafe_offset=a.i0 + base + k * (n + 1)])
    var made: D64
    if i == k:
        made = pivot if j == k else dmul(pivot, w[unsafe_offset=a.i0 + u])
    else:
        var below = w[unsafe_offset=a.i0 + base + i * n + k]
        if j == k:
            made = dneg(dmul(below, pivot))
        else:
            made = dfma(dneg(below), dmul(pivot, w[unsafe_offset=a.i0 + base + k * n + j]), w[unsafe_offset=a.i0 + u])
    w[unsafe_offset=a.i1 + u] = made


@always_inline
def ensemble_ridge(u: Int, a: QuadArgs, w: WordP):
    """EC_RIDGE. The number at i2 added to diagonal element u of matrices of i1 rows at i0."""
    var n = a.i1
    var q = u // n
    var at = a.i0 + q * n * n + (u - q * n) * (n + 1)
    w[unsafe_offset=at] = dadd(w[unsafe_offset=at], w[unsafe_offset=a.i2])


# ---------------------------------------------------------------- the observations and the draws


@always_inline
def ensemble_seen(b: Int, a: QuadArgs, w: WordP):
    """EC_SEEN. 1 where filter b's observation holds no NaN, 0 where it is missing. i0 the observations, i1 a filter's step, i2 m, i3 dst."""
    var live = D64_ONE
    for k in range(a.i2):  # the observation's numbers
        if disnan(w[unsafe_offset=a.i0 + b * a.i1 + k]):
            live = D64_ZERO
            break
    w[unsafe_offset=a.i3 + b] = live


@always_inline
def ensemble_clean(u: Int, a: QuadArgs, w: WordP):
    """EC_CLEAN. Number u of the observations with 0 for a NaN (a missing one counts for nothing). i0 .. i2 as EC_SEEN's, i3 dst."""
    var b = u // a.i2
    var x = w[unsafe_offset=a.i0 + b * a.i1 + u - b * a.i2]
    w[unsafe_offset=a.i3 + u] = D64_ZERO if disnan(x) else x


@always_inline
def ensemble_draw(u: Int, a: QuadArgs, w: WordP):
    """EC_DRAW. A standard normal number: of filter b, member i, place j, at a step. i0 dst, i1 N, i2 the width, i3 the stream's upper word, i4 and i5
    the seed's halves, i6 a factor a filter (-1: none)."""
    var each = a.i1 * a.i2
    var b = u // each
    var z = dfrom_f32(rs_normal_at(rs_stream_words(UInt32(a.i4), UInt32(a.i5), UInt32(b), UInt32(a.i3)), UInt64(u - b * each), Float32(0), Float32(1)))
    if a.i6 >= 0:
        z = dmul(z, w[unsafe_offset=a.i6 + b])
    w[unsafe_offset=a.i0 + u] = z


# ---------------------------------------------------------------- the caller's programs


@always_inline
def ensemble_value(u: Int, a: QuadArgs, plans: WordP, w: WordP, own: WordP):
    """EC_VALUE. A program at member u. i0 its plan, i1 the states, i2 the words from a filter's to the next's, i3 N, i4 n, i5 args, i6 their count,
    i7 dst."""
    var plan = plans.unsafe_offset(a.i0)
    var b = u // a.i3
    var x = w.unsafe_offset(a.i1 + b * a.i2 + (u - b * a.i3) * a.i4)
    var args = w.unsafe_offset(a.i5)
    um_load_three[_W](plan, own, x, a.i4, args, a.i6, args)
    um_forward[_W](plan, own)
    var values = um_ref[_W](plan, own, um_header[_W](plan, UH_OUT))
    var m = um_header[_W](plan, UH_OUTN)
    for e in range(m):  # the program's values
        w[unsafe_offset=a.i7 + u * m + e] = values[unsafe_offset=e]


@always_inline
def ensemble_pull(u: Int, a: QuadArgs, plans: WordP, w: WordP, own: WordP):
    """EC_PULL. The gradient given in a program's values at member u back to its inputs, by one sweep: added to the member's state, and args' written
    beside. i0 .. i6 as EC_VALUE's, i7 the gradients given, i8 the states' (strided as the states are by i9), i10 args' rows (-1: none)."""
    var plan = plans.unsafe_offset(a.i0)
    var b = u // a.i3
    var i = u - b * a.i3
    var x = w.unsafe_offset(a.i1 + b * a.i2 + i * a.i4)
    var args = w.unsafe_offset(a.i5)
    um_load_three[_W](plan, own, x, a.i4, args, a.i6, args)
    um_forward[_W](plan, own)
    var bars = um_adjoints_zeroed[_W](plan, own)
    var m = um_header[_W](plan, UH_OUTN)
    var place = um_header[_W](plan, UH_OUT)
    if place >= 0:  # (an answer that is a constant moves with nothing)
        for e in range(m):  # the program's values
            bars[unsafe_offset=place + e] = w[unsafe_offset=a.i7 + u * m + e]
        um_backward[_W](plan, own)
    var back = own.unsafe_offset(2 * um_header[_W](plan, UH_SLOTS))
    um_read_inputs[_W](plan, bars, back)
    var to = a.i8 + b * a.i9 + i * a.i4
    for j in range(a.i4):  # the state
        w[unsafe_offset=to + j] = dadd(w[unsafe_offset=to + j], back[unsafe_offset=j])
    if a.i10 >= 0:
        for j in range(a.i6):  # args
            w[unsafe_offset=a.i10 + u * a.i6 + j] = back[unsafe_offset=a.i4 + j]


@always_inline
def ensemble_lay(u: Int, a: QuadArgs, w: WordP):
    """EC_LAY. Number u of what a replay reads: with one replay for every member (i8 1) the states of all of them and then args once; else a member's
    state and args behind it, member after member. i0 .. as EC_VALUE's i1 .. i6, then i7 dst; i8 the form, i9 the members."""
    var n = a.i3
    var member = u // (n + a.i5)
    var j = u - member * (n + a.i5)
    if a.i8 != 0:
        member = u // n
        j = u - member * n
        if u >= a.i9 * n:
            j = n + u - a.i9 * n
    var x: D64
    if j >= n:
        x = w[unsafe_offset=a.i4 + j - n]
    else:
        var b = member // a.i2
        x = w[unsafe_offset=a.i0 + b * a.i1 + (member - b * a.i2) * n + j]
    w[unsafe_offset=a.i7 + u] = x


@always_inline
def ensemble_taken(u: Int, a: QuadArgs, w: WordP):
    """EC_TAKEN. Number u of the gradients a replay made, laid as EC_LAY lays the inputs, where EC_PULL writes them: u below i6 n of the states, added;
    behind them args' rows, of which one replay for all answers the sum, kept in the first. i0 the numbers, i1 N, i2 n, i3 args' count, i4 the
    states' gradients, i5 from a filter's to the next's, i6 the members, i7 args' rows, i8 the form."""
    var n = a.i2
    var count = a.i3
    if u < a.i6 * n:
        var member = u // n
        var j = u - member * n
        var b = member // a.i1
        var to = a.i4 + b * a.i5 + (member - b * a.i1) * n + j
        var src = a.i0 + (u if a.i8 != 0 else member * (n + count) + j)
        w[unsafe_offset=to] = dadd(w[unsafe_offset=to], w[unsafe_offset=src])
        return
    var k = u - a.i6 * n
    if a.i8 != 0:
        w[unsafe_offset=a.i7 + k] = w[unsafe_offset=a.i0 + u] if k < count else D64_ZERO
    else:
        var member = k // count
        w[unsafe_offset=a.i7 + k] = w[unsafe_offset=a.i0 + member * (n + count) + n + k - member * count]


# ---------------------------------------------------------------- the taper, the misfits, the variances


@always_inline
def _horner3(r: D64, c5: D64, c4: D64, c3: D64, c2: D64) -> D64:
    """r^2 (c2 + r (c3 + r (c4 + r c5)))."""
    return dmul(dmul(r, r), dfma(r, dfma(r, dfma(r, c5, c4), c3), c2))


@always_inline
def gaspari_cohn_word(x: D64) -> D64:
    """Gaspari and Cohn's compactly supported correlation (1999, equation 4.10) at the distance |x| in units of the radius: 1 at 0, 0 from 2 on."""
    var r = dabs(x)
    if disnan(r):
        return r
    if not dlt(r, D64_TWO):
        return D64_ZERO
    if dle(r, D64_ONE):
        # 1 - 5/3 r^2 + 5/8 r^3 + 1/2 r^4 - 1/4 r^5
        return dadd(_horner3(r, _LESS_QUARTER, D64_HALF, _FIVE_EIGHTHS, _LESS_FIVE_THIRDS), D64_ONE)
    # 4 - 5 r + 5/3 r^2 + 5/8 r^3 - 1/2 r^4 + 1/12 r^5 - 2 / (3 r)
    var made = dadd(_horner3(r, _TWELFTH, _LESS_HALF, _FIVE_EIGHTHS, _FIVE_THIRDS), dfma(_LESS_FIVE, r, _FOUR))
    return dmax(dsub(made, ddiv(_TWO_THIRDS, r)), D64_ZERO)


@always_inline
def ensemble_taper(u: Int, a: QuadArgs, w: WordP):
    """EC_TAPER. The weight of an observation in a state's analysis, and its root. i0 the distances, i1 the radius, i2 the weights, i3 the roots."""
    var v = gaspari_cohn_word(ddiv(w[unsafe_offset=a.i0 + u], w[unsafe_offset=a.i1]))
    w[unsafe_offset=a.i2 + u] = v
    w[unsafe_offset=a.i3 + u] = dsqrt(v)


@always_inline
def ensemble_misfit(i: Int, a: QuadArgs, w: WordP):
    """EC_MISFIT. Member i's data misfit, half the square of its whitened residual; behind the i4 members' the mean's own. i0 the deviations, i1 the mean's
    residual, i2 m, i3 dst."""
    var total = D64_ZERO
    for k in range(a.i2):  # the observations
        var r = w[unsafe_offset=a.i1 + k]
        if i < a.i4:
            r = dsub(r, w[unsafe_offset=a.i0 + i * a.i2 + k])
        total = dfma(r, r, total)
    w[unsafe_offset=a.i3 + i] = dmul(D64_HALF, total)


@always_inline
def ensemble_judge(a: QuadArgs, w: WordP):
    """EC_JUDGE. EJ_* of the members' misfits and of the mean's, which stands behind them. i0 the misfits, i1 N, i3 m, i4 dst."""
    w[unsafe_offset=a.i4 + EJ_MEAN] = ddiv(dmul(D64_TWO, w[unsafe_offset=a.i0 + a.i1]), dfrom_int(a.i3))
    var total = D64_ZERO
    for i in range(a.i1):  # the members
        total = dadd(total, w[unsafe_offset=a.i0 + i])
    var mean = ddiv(total, dfrom_int(a.i1))
    w[unsafe_offset=a.i4 + EJ_AVERAGE] = mean
    total = D64_ZERO
    for i in range(a.i1):  # the members
        var off = dsub(w[unsafe_offset=a.i0 + i], mean)
        total = dfma(off, off, total)
    w[unsafe_offset=a.i4 + EJ_SPREAD] = ddiv(total, dfrom_int(a.i1 - 1))


@always_inline
def ensemble_spread[INVERSE: Bool](u: Int, a: QuadArgs, w: WordP):
    """EC_SPREAD. The root of variance u, or one over it. i0 the variances, i1 dst."""
    var root = dsqrt(w[unsafe_offset=a.i0 + u])
    comptime if INVERSE:
        root = ddiv(D64_ONE, root)
    w[unsafe_offset=a.i1 + u] = root


@always_inline
def ensemble_spread_pull[INVERSE: Bool](u: Int, a: QuadArgs, w: WordP):
    """EC_SPREAD_PULL. The gradient in variance u, of the one given in what EC_SPREAD made of it: g / (2 s), infinite at the variance 0 as the root's slope is
    (0 where g is), or -g v^3 / 2. i0 what was made, i1 the gradient given, i2 dst."""
    var s = w[unsafe_offset=a.i0 + u]
    var g = w[unsafe_offset=a.i1 + u]
    comptime if INVERSE:
        w[unsafe_offset=a.i2 + u] = dmul(dmul(_LESS_HALF, g), dmul(s, dmul(s, s)))
    else:
        w[unsafe_offset=a.i2 + u] = D64_ZERO if dabs(g) == D64_ZERO else ddiv(dmul(D64_HALF, g), s)


# ---------------------------------------------------------------- back through a length the misfits chose


@always_inline
def ensemble_length_pull(a: QuadArgs, w: WordP):
    """EC_LENGTH_PULL. A step's length h enters as the factor sqrt(h) of the whitened numbers, so the gradient in h is the sum of each times its own
    gradient, over 2 h. i0 those sums (a member each, then the observation's), i1 their count, i2 the step's EJ_* words, i3 the step's constants
    (sqrt(h), h, what chose it: EL_*), i4 dst (EB_*), whose EB_REST holds what the lengths after this one left."""
    var total = D64_ZERO
    for k in range(a.i1):  # the members, and the observation
        total = dadd(total, w[unsafe_offset=a.i0 + k])
    var h = w[unsafe_offset=a.i3 + 1]
    var chosen = Int(w[unsafe_offset=a.i3 + 2])
    var g = dadd(ddiv(total, dmul(D64_TWO, h)), w[unsafe_offset=a.i4 + EB_REST])
    var average = D64_ZERO
    var spread = D64_ZERO
    if chosen == EL_REST:
        w[unsafe_offset=a.i4 + EB_REST] = dneg(g)
    else:
        # h = m / (2 average) has the slope -h / average, and sqrt(m / (2 variance)) the slope -h / (2 variance)
        var moved = dneg(ddiv(dmul(g, h), w[unsafe_offset=a.i3]))
        if chosen == EL_AVERAGE:
            average = ddiv(moved, w[unsafe_offset=a.i2 + EJ_AVERAGE])
        else:
            spread = ddiv(moved, dmul(D64_TWO, w[unsafe_offset=a.i2 + EJ_SPREAD]))
    w[unsafe_offset=a.i4 + EB_AVERAGE] = average
    w[unsafe_offset=a.i4 + EB_SPREAD] = spread


@always_inline
def ensemble_misfit_pull(i: Int, a: QuadArgs, w: WordP):
    """EC_MISFIT_PULL. The gradient in member i's data misfit, over sqrt(h): average / N + 2 spread (misfit - mean) / (N - 1). i0 the misfits, i1 N, i2 the
    step's EJ_* words, i3 the EB_* words, i4 dst."""
    var off = dsub(w[unsafe_offset=a.i0 + i], w[unsafe_offset=a.i2 + EJ_AVERAGE])
    var mean = ddiv(w[unsafe_offset=a.i3 + EB_AVERAGE], dfrom_int(a.i1))
    w[unsafe_offset=a.i4 + i] = dfma(ddiv(dmul(D64_TWO, w[unsafe_offset=a.i3 + EB_SPREAD]), dfrom_int(a.i1 - 1)), off, mean)


# ---------------------------------------------------------------- the launch's body


struct EnsembleBody(WordBody):
    @staticmethod
    @always_inline
    def unit[CELL: Int, KIND: Int](u: Int, a: QuadArgs, plans: WordP, singles: SingleP, words: WordP, integers: IntegerP, table: TableP, own: WordP,
                                   own_singles: SingleP):
        """Unit u of the launch CELL; KIND: what assimilation/words.mojo says beside the launch."""
        comptime if CELL == EC_SUM:
            ensemble_sum[KIND == 1](u, a, words)
        elif CELL == EC_MIX:
            ensemble_mix(u, a, words)
        elif CELL == EC_PRODUCT:
            ensemble_product[KIND](u, a, words)
        elif CELL == EC_TRACE:
            ensemble_trace(u, a, words)
        elif CELL == EC_ROOT_BEGIN:
            ensemble_root_begin[KIND == 1](u, a, words)
        elif CELL == EC_ROOT_END:
            ensemble_root_end[KIND == 1](u, a, words)
        elif CELL == EC_PEAK:
            ensemble_peak(u, a, words)
        elif CELL == EC_RESIDUE:
            ensemble_residue[KIND == 1](u, a, words)
        elif CELL == EC_SWEEP:
            ensemble_sweep(u, a, words)
        elif CELL == EC_RIDGE:
            ensemble_ridge(u, a, words)
        elif CELL == EC_DRAW:
            ensemble_draw(u, a, words)
        elif CELL == EC_SEEN:
            ensemble_seen(u, a, words)
        elif CELL == EC_CLEAN:
            ensemble_clean(u, a, words)
        elif CELL == EC_VALUE:
            ensemble_value(u, a, plans, words, own)
        elif CELL == EC_PULL:
            ensemble_pull(u, a, plans, words, own)
        elif CELL == EC_LAY:
            ensemble_lay(u, a, words)
        elif CELL == EC_TAKEN:
            ensemble_taken(u, a, words)
        elif CELL == EC_TAPER:
            ensemble_taper(u, a, words)
        elif CELL == EC_MISFIT:
            ensemble_misfit(u, a, words)
        elif CELL == EC_JUDGE:
            ensemble_judge(a, words)
        elif CELL == EC_TIMES:
            words[unsafe_offset=a.i0 + u] = dmul(words[unsafe_offset=a.i0 + u], words[unsafe_offset=a.i1])
        elif CELL == EC_SPREAD:
            ensemble_spread[KIND == 1](u, a, words)
        elif CELL == EC_SPREAD_PULL:
            ensemble_spread_pull[KIND == 1](u, a, words)
        elif CELL == EC_LENGTH_PULL:
            ensemble_length_pull(a, words)
        elif CELL == EC_MISFIT_PULL:
            ensemble_misfit_pull(u, a, words)
        elif CELL == EC_GASPARI_COHN:
            words[unsafe_offset=a.i2 + u] = dcanon(gaspari_cohn_word(ddiv(words[unsafe_offset=a.i0 + u], words[unsafe_offset=a.i1])))


comptime EnsembleHost = WordHost[EnsembleBody]
comptime EnsembleDevice = WordDevice[EnsembleBody]
