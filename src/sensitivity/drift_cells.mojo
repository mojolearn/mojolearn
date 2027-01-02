# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE UNIT OF EACH STEP OF integrate.invariant_drift AND OF ITS TRANSPOSE (sensitivity/drift.mojo), over float64 words, called alike by the host's loop and
by the kernel (core/cell_call.mojo), so every column makes the same words.

THE TRAJECTORIES. y holds B trajectories of T times of C numbers, each number on G cells of a grid (1: no grid); `dr_at` is where one of them lies,
whatever the order of y's axes. A POINT is one cell of one time of one trajectory: point (b T + t) G + g. K quantities; a ROW of the answers is
(b T + t) K + e.

  DR_PROGRAM   a point: the caller's program of (t, the C numbers, args), its K values
  DR_TERMS     a row and a block: a part of the sum that a quantity is, and of the sum of its terms' magnitudes. KIND: the terms are weights times
               the numbers (DR_LINEAR), the program's values on the cells (DR_VALUES), or number e itself (DR_OWN)
  DR_FOLD      the parts of a sum added, times a factor; KIND 1: of two arrays at once
  DR_PEAK      a quantity of a trajectory and a block of times: the largest finite number; then of the blocks (one block of all of them)
  DR_DRIFT     a row: the value less the first time's, and that over the quantity's size
  DR_WORST     a quantity and a block of times: the largest magnitude, and the first time that is beyond tol; then of the blocks
  DR_FIRST     a block of the quantities: the first that has such a time; then of the blocks
  DR_PULL      the transpose of DR_PROGRAM: a point's numbers and its args get the gradients of its values
  DR_PULL_Y    a number of y: the gradient that the weights (DR_LINEAR) or the quantity itself (DR_OWN) hand it
  DR_SUMS      a part of a sum of the gradients of an arg over its points (DS_ARGS), of a weight over every time and cell (DS_WEIGHTS), or of a
               quantity's rows over its times (DS_TIMES)
  DR_SHARED    a row: the gradient in `relative` as one in the drift and a part of one in the quantity's size
  DR_REACHED   a quantity and a block of times: the first time at which it has its largest number; then of the blocks
  DR_TURNED    a row: the gradient in the value and that in the sum of the magnitudes, from one in another answer (KIND: DT_*)

THE TRANSPOSE OF THE OTHER ANSWERS. Of a quantity v_t are its values, m_t the sums of its terms' magnitudes, g what is given for an answer:
  drift      d_t = v_t - v_0       g_t to v_t, and the sum of g off v_0
  relative   d_t / s               g_t / s to d_t, and from there as above; - sum g_t d_t / s^2 to s
  max_drift  |d_u|                 g sign(d_u) to d_u, and from there as above
  scale      s = m_u               g to m_u
with u the first time at which the largest number stands. m_t = sum |x_i| hands each of its terms sign(x_i) of its own, 0 where x_i is 0 (the
DR_SIGNED steps).

SUMS are taken in blocks of `dr_width` terms, and the blocks' sums after one another: one order on every column, and as many terms a thread as
threads a sum. A maximum is the same in any order. Among the drifts a NaN is larger than every number, and the first time it stands at counts as beyond
any tol. A SIZE is the largest over the times at which it is finite: so the times before a solution broke off are measured as they are, and the first one
that is not finite is the one a refusal names.

No state, no allocation, no launch."""
from core.cell_call import CellBody
from core.d64_words import D64, D64_INF, D64_NAN, D64_ZERO, dabs, dadd, dcanon, ddiv, deq, dfrom_int, disnan, dle, dlt, dmul, dneg, dsub
from core.words_up import TailsP
from usermodel.eval import um_forward, um_header, um_load_three, um_read_inputs, um_ref, um_swept_back
from usermodel.words import UH_OUT

comptime DR_PROGRAM = 0
comptime DR_TERMS = 1
comptime DR_FOLD = 2
comptime DR_PEAK = 3
comptime DR_DRIFT = 4
comptime DR_WORST = 5
comptime DR_FIRST = 6
comptime DR_PULL = 7
comptime DR_PULL_Y = 8
comptime DR_SUMS = 9
comptime DR_PEAK_LAST = 10
comptime DR_WORST_LAST = 11
comptime DR_FIRST_LAST = 12
comptime DR_SHARED = 13
comptime DR_REACHED = 14
comptime DR_REACHED_LAST = 15
comptime DR_TURNED = 16

comptime DR_LINEAR = 0
comptime DR_VALUES = 1
comptime DR_OWN = 2
#: added to the kind of a pull: the gradients in the sums of the magnitudes stand behind those in the values
comptime DR_SIGNED = 4

comptime DS_ARGS = 0
comptime DS_WEIGHTS = 1
comptime DS_TIMES = 2

#: the answer a gradient is given for
comptime DT_VALUES = 0
comptime DT_DRIFT = 1
comptime DT_RELATIVE = 2
comptime DT_MAX_DRIFT = 3
comptime DT_SCALE = 4

# ---- a step's numbers
comptime DP_FIRST = 0    # the first unit of a range
comptime DP_T = 1
comptime DP_G = 2
comptime DP_C = 3
comptime DP_K = 4
comptime DP_SB = 5       # y's strides: of a trajectory, a time, a number
comptime DP_ST = 6
comptime DP_SC = 7
comptime DP_M = 8        # the numbers of args
comptime DP_EACH = 9     # 1: args has a row a trajectory
comptime DP_WORDS = 10   # a unit's scratch
comptime DP_SLOTS = 11   # a program's
comptime DP_N = 12       # a sum's terms, a block's, and the blocks
comptime DP_WIDTH = 13
comptime DP_BLOCKS = 14
comptime DP_FACTOR = 15  # float64: what a whole sum is multiplied by, the grid's cell
comptime DP_TOL = 16     # float64
comptime DP_SCRATCH = 17 # where the scratch begins in its array (behind the gradients in args)
comptime DP_MANY = 18    # the quantities of all trajectories
comptime DP_TIMES = 20   # the times from here on (float64), then the program's plan


def dr_width(n: Int) -> Int:
    """The terms a block of a sum of n: the first power of 2 whose square is at least n."""
    var made = 1
    while made * made < n:  # small-loop(the bits of the count)
        made *= 2
    return made


@always_inline
def _n(p: TailsP, k: Int) -> Int:
    return Int(p[unsafe_offset=k])


@always_inline
def dr_at(p: TailsP, b: Int, t: Int, j: Int, g: Int) -> Int:
    """Where number j of trajectory b at time t on cell g lies in y."""
    return b * _n(p, DP_SB) + t * _n(p, DP_ST) + j * _n(p, DP_SC) + g


@always_inline
def _larger(a: D64, b: D64) -> D64:
    """The larger one; a NaN where one is."""
    if disnan(a) or disnan(b):
        return D64_NAN
    return a if dle(b, a) else b


# ---------------------------------------------------------------- the values


@always_inline
def _evaluated(point: Int, p: TailsP, y: TailsP, args: TailsP, ws: TailsP, own: TailsP, plan: TailsP):
    """The program at a point, its values in `ws`; `own`: C words of the unit's, the point's numbers side by side."""
    var cells = _n(p, DP_G)
    var row = point // cells
    var g = point - row * cells
    var b = row // _n(p, DP_T)
    var t = row - b * _n(p, DP_T)
    var c = _n(p, DP_C)
    for j in range(c):  # the point's numbers
        own[unsafe_offset=j] = y[unsafe_offset=dr_at(p, b, t, j, g)]
    um_load_three[DType.uint64](plan, ws, p.unsafe_offset(DP_TIMES + t), 1, own, c, args.unsafe_offset(b * _n(p, DP_EACH) * _n(p, DP_M)))
    um_forward[DType.uint64](plan, ws)


@always_inline
def _program(i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP, d1: TailsP):
    var point = _n(p, DP_FIRST) + i
    var k = _n(p, DP_K)
    var ws = d1.unsafe_offset(i * _n(p, DP_WORDS))
    var plan = p.unsafe_offset(DP_TIMES + _n(p, DP_T))
    _evaluated(point, p, a, b, ws, ws.unsafe_offset(_n(p, DP_SLOTS)), plan)
    var values = um_ref[DType.uint64](plan, ws, um_header[DType.uint64](plan, UH_OUT))
    for e in range(k):  # the program's values
        d0[unsafe_offset=point * k + e] = dcanon(values[unsafe_offset=e])


@always_inline
def _terms[KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP, d1: TailsP):
    """`a`: y, or the program's values at the points; `b`: the weights."""
    var blocks = _n(p, DP_BLOCKS)
    var k = _n(p, DP_K)
    var line = i // blocks
    var block = i - line * blocks
    var row = line // k
    var e = line - row * k
    var which = row // _n(p, DP_T)
    var t = row - which * _n(p, DP_T)
    var cells = _n(p, DP_G)
    var c = _n(p, DP_C)
    var total = D64_ZERO
    var size = D64_ZERO
    var first = block * _n(p, DP_WIDTH)
    for term in range(first, min(first + _n(p, DP_WIDTH), _n(p, DP_N))):  # the block's terms
        var x: D64
        comptime if KIND == DR_VALUES:
            x = a[unsafe_offset=(row * cells + term) * k + e]
        elif KIND == DR_OWN:
            x = a[unsafe_offset=dr_at(p, which, t, e, term)]
        else:
            var j = term // cells
            x = dmul(b[unsafe_offset=e * c + j], a[unsafe_offset=dr_at(p, which, t, j, term - j * cells)])
        total = dadd(total, x)
        size = dadd(size, dabs(x))
    if blocks == 1:
        total = dmul(total, p[unsafe_offset=DP_FACTOR])
        size = dabs(dmul(size, p[unsafe_offset=DP_FACTOR]))
    d0[unsafe_offset=i] = dcanon(total)
    d1[unsafe_offset=i] = dcanon(size)


@always_inline
def _fold(i: Int, blocks: Int, factor: D64, parts: TailsP) -> D64:
    var total = D64_ZERO
    for z in range(blocks):  # the parts of one sum
        total = dadd(total, parts[unsafe_offset=i * blocks + z])
    return dcanon(dmul(total, factor))


# ---------------------------------------------------------------- over the times


@always_inline
def _times_of(i: Int, p: TailsP, mut line: Int, mut first: Int, mut last: Int):
    """Unit i as a quantity of a trajectory, `line` = b K + e, and a block of its times."""
    var blocks = _n(p, DP_BLOCKS)
    line = i // blocks
    first = (i - line * blocks) * _n(p, DP_WIDTH)
    last = min(first + _n(p, DP_WIDTH), _n(p, DP_T))


@always_inline
def _row_of(line: Int, t: Int, p: TailsP) -> Int:
    """The row of quantity `line` at time t."""
    var k = _n(p, DP_K)
    var b = line // k
    return (b * _n(p, DP_T) + t) * k + (line - b * k)


@always_inline
def _peak(i: Int, p: TailsP, a: TailsP, d0: TailsP):
    var line = 0
    var first = 0
    var last = 0
    _times_of(i, p, line, first, last)
    var most = D64_ZERO
    for t in range(first, last):  # the block's times
        var size = a[unsafe_offset=_row_of(line, t, p)]
        if dlt(most, size) and dlt(size, D64_INF):
            most = size
    d0[unsafe_offset=i] = most


@always_inline
def _peak_last(i: Int, p: TailsP, a: TailsP, d0: TailsP):
    var blocks = _n(p, DP_BLOCKS)
    var most = D64_ZERO
    for z in range(blocks):  # the blocks' largest
        most = _larger(most, a[unsafe_offset=i * blocks + z])
    d0[unsafe_offset=i] = most


@always_inline
def _drift(i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP, d1: TailsP):
    """`a`: the values, `b`: the sizes of the quantities."""
    var k = _n(p, DP_K)
    var row = i // k
    var which = row // _n(p, DP_T)
    var e = i - row * k
    var moved = dsub(a[unsafe_offset=i], a[unsafe_offset=which * _n(p, DP_T) * k + e])
    d0[unsafe_offset=i] = dcanon(moved)
    # (a quantity that is 0 throughout has not moved: no 0 over 0)
    d1[unsafe_offset=i] = D64_ZERO if deq(moved, D64_ZERO) else dcanon(ddiv(moved, b[unsafe_offset=which * k + e]))


@always_inline
def _worst(i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP, d1: TailsP):
    """`a`: the drifts, `b`: the relative ones. The first time beyond tol is a whole number, T for none."""
    var line = 0
    var first = 0
    var last = 0
    _times_of(i, p, line, first, last)
    var most = D64_ZERO
    var beyond = _n(p, DP_T)
    for t in range(first, last):  # the block's times
        var row = _row_of(line, t, p)
        most = _larger(most, dabs(a[unsafe_offset=row]))
        if beyond == _n(p, DP_T) and not dle(dabs(b[unsafe_offset=row]), p[unsafe_offset=DP_TOL]):
            beyond = t
    d0[unsafe_offset=i] = most
    d1[unsafe_offset=i] = UInt64(beyond)


@always_inline
def _worst_last(i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP, d1: TailsP):
    _peak_last(i, p, a, d0)
    d1[unsafe_offset=i] = _earliest(i, p, b)


@always_inline
def _earliest(i: Int, p: TailsP, times: TailsP) -> UInt64:
    """The least of the times that the blocks of quantity i found, T where none found one."""
    var blocks = _n(p, DP_BLOCKS)
    var found = _n(p, DP_T)
    for z in range(blocks):  # the blocks' first times
        found = min(found, Int(times[unsafe_offset=i * blocks + z]))
    return UInt64(found)


@always_inline
def _first(i: Int, p: TailsP, a: TailsP, d0: TailsP):
    """The first of a block of the quantities that has a time beyond tol, DP_MANY for none."""
    var many = _n(p, DP_MANY)
    var width = _n(p, DP_WIDTH)
    var found = many
    for line in range(i * width, min((i + 1) * width, many)):  # the block's quantities
        if found == many and Int(a[unsafe_offset=line]) < _n(p, DP_T):
            found = line
    d0[unsafe_offset=i] = UInt64(found)


@always_inline
def _first_last(p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """`a`: what the blocks found; `b`: the first times; `c`: the relative drifts. Three numbers: the quantity, its time, how far it is there."""
    var many = _n(p, DP_MANY)
    var found = many
    for z in range(_n(p, DP_BLOCKS)):  # the blocks
        found = min(found, Int(a[unsafe_offset=z]))
    d0[unsafe_offset=0] = dfrom_int(found)
    d0[unsafe_offset=1] = D64_ZERO
    d0[unsafe_offset=2] = D64_ZERO
    if found < many:
        var t = Int(b[unsafe_offset=found])
        d0[unsafe_offset=1] = dfrom_int(t)
        d0[unsafe_offset=2] = c[unsafe_offset=_row_of(found, t, p)]


# ---------------------------------------------------------------- the transpose


@always_inline
def _signed(by: D64, x: D64) -> D64:
    """by sign(x), 0 where x is 0."""
    if dlt(D64_ZERO, x):
        return by
    return dneg(by) if dlt(x, D64_ZERO) else D64_ZERO


@always_inline
def _shared(i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """`a`: the gradient in the relative drift, `b`: the sizes, `c`: the relative drifts. That in the drift, and the row's part of that in the size."""
    var k = _n(p, DP_K)
    var row = i // k
    var to_drift = D64_ZERO
    var to_size = D64_ZERO
    if not deq(a[unsafe_offset=i], D64_ZERO):  # (what nothing is asked of needs no size)
        to_drift = ddiv(a[unsafe_offset=i], b[unsafe_offset=(row // _n(p, DP_T)) * k + (i - row * k)])
        to_size = dneg(dmul(to_drift, c[unsafe_offset=i]))
    d0[unsafe_offset=i] = dcanon(to_drift)
    d1[unsafe_offset=i] = dcanon(to_size)


@always_inline
def _reached(i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """`a`: a number a row, `b`: the largest magnitude of each quantity's. The first time that has it, T for none."""
    var line = 0
    var first = 0
    var last = 0
    _times_of(i, p, line, first, last)
    var found = _n(p, DP_T)
    for t in range(first, last):  # the block's times
        if found == _n(p, DP_T) and deq(dabs(a[unsafe_offset=_row_of(line, t, p)]), b[unsafe_offset=line]):
            found = t
    d0[unsafe_offset=i] = UInt64(found)


@always_inline
def _turned[OF: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """Row i of the gradients in the values, `d0`, and, of DT_RELATIVE and DT_SCALE, as many rows further of those in the sums of the magnitudes (module note THE
    TRANSPOSE OF THE OTHER ANSWERS). `a`: the gradients in the drifts, or of DT_MAX_DRIFT the drifts; `b`: the sums of the first over the times; `c`: a
    quantity's gradient in its largest number; `d1`, which is read: the time at which it has that."""
    var k = _n(p, DP_K)
    var row = i // k
    var which = row // _n(p, DP_T)
    var t = row - which * _n(p, DP_T)
    var line = which * k + (i - row * k)
    var to_value = D64_ZERO
    comptime if OF == DT_DRIFT or OF == DT_RELATIVE:
        to_value = a[unsafe_offset=i]
        if t == 0:
            to_value = dsub(to_value, b[unsafe_offset=line])
    elif OF == DT_MAX_DRIFT:
        var at = Int(d1[unsafe_offset=line])
        if at == _n(p, DP_T):  # (the largest is no number: it has no derivative)
            to_value = D64_NAN
        else:
            var given = _signed(c[unsafe_offset=line], a[unsafe_offset=_row_of(line, at, p)])
            if t == at:
                to_value = given
            if t == 0:
                to_value = dsub(to_value, given)
    d0[unsafe_offset=i] = dcanon(to_value)
    comptime if OF == DT_RELATIVE or OF == DT_SCALE:
        var to_size = D64_ZERO
        if t == Int(d1[unsafe_offset=line]):
            to_size = c[unsafe_offset=line]
        d0[unsafe_offset=_n(p, DP_MANY) * _n(p, DP_T) + i] = dcanon(to_size)


@always_inline
def _pull[SIGNED: Bool](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """`c`: the gradients in the values, a row each. A point's gradient in its numbers goes where they lie in y, `d0`; that in its args into row `point` of
    `d1`, whose scratch begins behind those rows."""
    var point = _n(p, DP_FIRST) + i
    var k = _n(p, DP_K)
    var m = _n(p, DP_M)
    var many = _n(p, DP_C)
    var slots = _n(p, DP_SLOTS)
    var ws = d1.unsafe_offset(_n(p, DP_SCRATCH) + i * _n(p, DP_WORDS))
    var plan = p.unsafe_offset(DP_TIMES + _n(p, DP_T))
    _evaluated(point, p, a, b, ws, ws.unsafe_offset(2 * slots), plan)
    var slopes = ws.unsafe_offset(2 * slots + many)
    var row = point // _n(p, DP_G)
    var g = point - row * _n(p, DP_G)
    var which = row // _n(p, DP_T)
    var t = row - which * _n(p, DP_T)
    for j in range(many):  # the point's numbers
        d0[unsafe_offset=dr_at(p, which, t, j, g)] = D64_ZERO
    for j in range(m):  # its args
        d1[unsafe_offset=point * m + j] = D64_ZERO
    for e in range(k):  # the program's values, a reverse sweep each
        var given = c[unsafe_offset=row * k + e]
        comptime if SIGNED:
            var values = um_ref[DType.uint64](plan, ws, um_header[DType.uint64](plan, UH_OUT))
            given = dadd(given, _signed(c[unsafe_offset=_n(p, DP_MANY) * _n(p, DP_T) + row * k + e], values[unsafe_offset=e]))
        given = dmul(given, p[unsafe_offset=DP_FACTOR])
        if deq(given, D64_ZERO):
            continue
        um_read_inputs[DType.uint64](plan, um_swept_back[DType.uint64](plan, ws, e), slopes)
        for j in range(many):  # the point's numbers
            var at = dr_at(p, which, t, j, g)
            d0[unsafe_offset=at] = dcanon(dadd(d0[unsafe_offset=at], dmul(given, slopes[unsafe_offset=1 + j])))
        for j in range(m):  # its args
            d1[unsafe_offset=point * m + j] = dcanon(dadd(d1[unsafe_offset=point * m + j], dmul(given, slopes[unsafe_offset=1 + many + j])))


@always_inline
def _pull_y[KIND: Int, SIGNED: Bool](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """`a`: y, which the signed steps alone read, `b`: the weights, `c`: the gradients in the values. Unit i is a number of a point."""
    var cells = _n(p, DP_G)
    var many = _n(p, DP_C)
    var k = _n(p, DP_K)
    var point = i // many
    var j = i - point * many
    var row = point // cells
    var which = row // _n(p, DP_T)
    var at = dr_at(p, which, row - which * _n(p, DP_T), j, point - row * cells)
    var total = D64_ZERO
    comptime if KIND == DR_OWN:
        total = c[unsafe_offset=row * k + j]
        comptime if SIGNED:
            total = dadd(total, _signed(c[unsafe_offset=_n(p, DP_MANY) * _n(p, DP_T) + row * k + j], a[unsafe_offset=at]))
    else:
        for e in range(k):  # the quantities
            var given = c[unsafe_offset=row * k + e]
            comptime if SIGNED:
                var term = dmul(b[unsafe_offset=e * many + j], a[unsafe_offset=at])
                given = dadd(given, _signed(c[unsafe_offset=_n(p, DP_MANY) * _n(p, DP_T) + row * k + e], term))
            total = dadd(total, dmul(given, b[unsafe_offset=e * many + j]))
    d0[unsafe_offset=at] = dcanon(dmul(total, p[unsafe_offset=DP_FACTOR]))


@always_inline
def _sums[KIND: Int, SIGNED: Bool](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """DS_ARGS: `a` the gradients in args, a row a point, and line = a trajectory (one where all share args) and an arg. DS_WEIGHTS: `a` y, `b` the gradients
    in the values, `c` the weights, which the signed steps alone read, and line = a quantity and a number. DS_TIMES: `a` a number a row, and line = a quantity
    of a trajectory."""
    var blocks = _n(p, DP_BLOCKS)
    var line = i // blocks
    var first = (i - line * blocks) * _n(p, DP_WIDTH)
    var cells = _n(p, DP_G)
    var total = D64_ZERO
    for term in range(first, min(first + _n(p, DP_WIDTH), _n(p, DP_N))):  # the block's terms
        comptime if KIND == DS_TIMES:
            total = dadd(total, a[unsafe_offset=_row_of(line, term, p)])
        elif KIND == DS_ARGS:
            var m = _n(p, DP_M)
            var own = line // m
            total = dadd(total, a[unsafe_offset=(own * _n(p, DP_N) + term) * m + (line - own * m)])
        else:
            var many = _n(p, DP_C)
            var e = line // many
            var row = term // cells
            var which = row // _n(p, DP_T)
            var at = dr_at(p, which, row - which * _n(p, DP_T), line - e * many, term - row * cells)
            var given = b[unsafe_offset=row * _n(p, DP_K) + e]
            comptime if SIGNED:
                var size = b[unsafe_offset=_n(p, DP_MANY) * _n(p, DP_T) + row * _n(p, DP_K) + e]
                given = dadd(given, _signed(size, dmul(c[unsafe_offset=line], a[unsafe_offset=at])))
            total = dadd(total, dmul(given, a[unsafe_offset=at]))
    if blocks == 1:
        total = dmul(total, p[unsafe_offset=DP_FACTOR])
    d0[unsafe_offset=i] = dcanon(total)


struct DriftCells(CellBody):
    """The steps as the body that core/cell_call.mojo `CellCall` runs."""

    @staticmethod
    @always_inline
    def cell[CELL: Int, KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
        comptime if CELL == DR_PROGRAM:
            _program(i, p, a, b, d0, d1)
        elif CELL == DR_TERMS:
            _terms[KIND](i, p, a, b, d0, d1)
        elif CELL == DR_FOLD:
            d0[unsafe_offset=i] = _fold(i, _n(p, DP_BLOCKS), p[unsafe_offset=DP_FACTOR], a)
            comptime if KIND == 1:
                d1[unsafe_offset=i] = dabs(_fold(i, _n(p, DP_BLOCKS), p[unsafe_offset=DP_FACTOR], b))
        elif CELL == DR_PEAK:
            _peak(i, p, a, d0)
        elif CELL == DR_PEAK_LAST:
            _peak_last(i, p, a, d0)
        elif CELL == DR_DRIFT:
            _drift(i, p, a, b, d0, d1)
        elif CELL == DR_WORST:
            _worst(i, p, a, b, d0, d1)
        elif CELL == DR_WORST_LAST:
            _worst_last(i, p, a, b, d0, d1)
        elif CELL == DR_FIRST:
            _first(i, p, a, d0)
        elif CELL == DR_FIRST_LAST:
            _first_last(p, a, b, c, d0)
        elif CELL == DR_PULL:
            _pull[KIND >= DR_SIGNED](i, p, a, b, c, d0, d1)
        elif CELL == DR_PULL_Y:
            _pull_y[KIND % DR_SIGNED, KIND >= DR_SIGNED](i, p, a, b, c, d0)
        elif CELL == DR_SHARED:
            _shared(i, p, a, b, c, d0, d1)
        elif CELL == DR_REACHED:
            _reached(i, p, a, b, d0)
        elif CELL == DR_REACHED_LAST:
            d0[unsafe_offset=i] = _earliest(i, p, a)
        elif CELL == DR_TURNED:
            _turned[KIND](i, p, a, b, c, d0, d1)
        else:
            comptime assert CELL == DR_SUMS, "sensitivity/drift_cells.mojo: unknown step"
            _sums[KIND % DR_SIGNED, KIND >= DR_SIGNED](i, p, a, b, c, d0)
