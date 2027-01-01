# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MULTIPLE SHOOTING, A WORD AT A TIME (integrate.multiple_shooting; optimize/shooting_model.mojo runs these on the library's column, a
thread or a host task's item a word). H. G. Bock, 1983; H. G. Bock and K. J. Plitt, 1984.

THE PROBLEM. The time is cut at b_0 < b_1 < .. < b_K. Segment k starts at b_k from a state s_k of its own, an unknown, and y_k(t) is its
solution with the numbers q. With data d_ij at the times t_j, each in one segment k(j):

    model words   y_k(j)(t_j)_i            i < n, j < m, by rows i           (n m words)
    gaps          y_k(b_(k+1))_i - s_(k+1),i     k < K - 1, by segments         ((K - 1) n words)

THE UNKNOWNS x = [q (p) | s_0 | .. | s_(K-1)], s_0 left out where the first state is given (`skip` 1).

THE STATES. A segment integrates z = [y | S by rows], S the (n, C) derivative of y in (s_k, q), C = n + p (optimize/sensitivity_program.mojo),
N = n (1 + C) words; at `depth` 2, for the second derivative, [z | dz/d(z_0, q) by rows], N (1 + N + p) words. They are read at `states`:
segment, time of the segment, word.

THE JACOBIAN'S BLOCKS. A word of segment k moves with q and with s_k alone, a gap with s_(k+1) too, by -1. So one integration of the
segments side by side holds all K n + p columns in its n + p; and a ROW IN BLOCKS holds all that a row has, whatever K is, in n + p + 2
words: the slopes in s_k (n), in q (p), in the one component of s_(k+1) a gap has, and the residual. The products of the Jacobian with a
vector (`shoot_row_along`) and of its transpose (`shoot_column_place`) read those words alone.

No launch, no allocation, no state. The sums are in the order stated; the arithmetic is checks/numerics.mojo's."""
from checks.numerics import _nd_add, _nd_div, _nd_inf, _nd_mul, _nd_sub
from optimize.linalg_body import PF, PI, opt_abs, opt_max
from optimize.lsq_cells import LSQ_HAS_W, LSQ_HAS_Y
from optimize.lsq_whole import whole_residual_cell

# ---- the description, int32 words: SH_*, then the segment of each time of the data (m), its place among the segment's times (m), the
# ---- place of each segment's end (K), the first time of the data in each segment and m behind them (K + 1), and how many times of the
# ---- data lie at or before each segment's start (K)
comptime SH_N = 0
comptime SH_P = 1
comptime SH_K = 2
comptime SH_M = 3
comptime SH_SKIP = 4
comptime SH_TIMES = 5     # the times a segment answers at most
comptime SH_WIDE = 6      # the words of a state at one time
comptime SH_X = 7         # the unknowns
comptime SH_ARGS = 8      # where q stands in a segment's float block
comptime SH_STRIDE = 9    # the words of a block
comptime SH_CLOCK = 10    # where LSODA's two words of the clock stand in it (optimize/words.mojo LO_SCALE, LO_FIRST_TIME); 0: another method
comptime SH_WORDS = 11

# ---- a segment's row of `clocks`: t0, the span, LSODA's two words, then the SH_TIMES times to answer
comptime SC_HEAD = 4

# ---- what laying the data finds, a flag each: they start at 0 and only 1 is ever stored
comptime SF_ERROR = 0     # an error of sigma is not a positive finite number
comptime SF_INFINITE = 1  # an observation is infinite
comptime SF_SEEN = 2      # an observation was made
comptime SF_START = 3     # a number of the first guess is not finite
comptime SF_COUNT = 4

# ---- the forms of sigma
comptime SE_NONE = 0
comptime SE_ONE = 1
comptime SE_COMPONENT = 2
comptime SE_EACH = 3

# ---- the answers (`shoot_answer_cell`)
comptime SA_ARGS = 0
comptime SA_STATES = 1
comptime SA_Y = 2
comptime SA_GAPS = 3
comptime SA_FUN = 4
comptime SA_JAC = 5
comptime SA_MULTIPLIERS = 6
comptime SA_KEPT = 7      # the word put by behind the unknowns


@always_inline
def sh(h: PI, k: Int) -> Int:
    return Int(h[unsafe_offset=k])


@always_inline
def shoot_data(h: PI) -> Int:
    """The data's words; the gaps' stand behind them."""
    return sh(h, SH_N) * sh(h, SH_M)


@always_inline
def shoot_total(h: PI) -> Int:
    return shoot_data(h) + (sh(h, SH_K) - 1) * sh(h, SH_N)


@always_inline
def shoot_first(h: PI, k: Int) -> Int:
    """The first time of the data in segment k; k = K: m."""
    return sh(h, SH_WORDS + 2 * sh(h, SH_M) + sh(h, SH_K) + k)


@always_inline
def shoot_cut(h: PI, k: Int) -> Int:
    """How many times of the data lie at or before segment k's start."""
    return sh(h, SH_WORDS + 2 * sh(h, SH_M) + 2 * sh(h, SH_K) + 1 + k)


@always_inline
def shoot_state(h: PI, k: Int, i: Int) -> Int:
    """The unknown that is component i of segment k's start; negative for a given first state."""
    if k < sh(h, SH_SKIP):
        return -1
    return sh(h, SH_P) + (k - sh(h, SH_SKIP)) * sh(h, SH_N) + i


@always_inline
def shoot_start_cell(h: PI, x: PF, y0: PF, starts: PF, blocks: PF, t: Int):
    """Word t of what an evaluation sends the integrations: each segment's start (y, then the identity and zeros of its derivatives), then q
    into the segment's own float block."""
    var wide = sh(h, SH_WIDE)
    var p = sh(h, SH_P)
    var each = wide + p
    var k = t // each
    var e = t - k * each
    if e >= wide:
        blocks[unsafe_offset=k * sh(h, SH_STRIDE) + sh(h, SH_ARGS) + e - wide] = x[unsafe_offset=e - wide]
        return
    var n = sh(h, SH_N)
    var columns = n + p
    var own = n * (1 + columns)
    var value = Float32(0)
    if e < n:
        var place = shoot_state(h, k, e)
        value = y0[unsafe_offset=e] if place < 0 else x[unsafe_offset=place]
    elif e < own:
        var r = (e - n) // columns
        if e - n - r * columns == r:
            value = Float32(1)
    else:
        var r = (e - own) // (own + p)
        if e - own - r * (own + p) == r:
            value = Float32(1)
    starts[unsafe_offset=k * wide + e] = value


@always_inline
def shoot_segment(h: PI, e: Int, mut i: Int) -> Int:
    """The segment of model word or gap e, and its component."""
    var n = sh(h, SH_N)
    var m = sh(h, SH_M)
    if e < n * m:
        i = e // m
        return sh(h, SH_WORDS + e - i * m)
    var k = (e - n * m) // n
    i = e - n * m - k * n
    return k


@always_inline
def shoot_place(h: PI, e: Int, mut k: Int, mut i: Int) -> Int:
    """Model word or gap e: its segment, its component, and the word of `states` its segment's row begins at."""
    var m = sh(h, SH_M)
    k = shoot_segment(h, e, i)
    var at = 0
    if e < sh(h, SH_N) * m:
        at = sh(h, SH_WORDS + m + e - i * m)
    else:
        at = sh(h, SH_WORDS + 2 * m + k)
    return (k * sh(h, SH_TIMES) + at) * sh(h, SH_WIDE)


@always_inline
def shoot_value_cell(h: PI, x: PF, states: PF, e: Int) -> Float32:
    """Model word or gap e."""
    var k = 0
    var i = 0
    var row = shoot_place(h, e, k, i)
    var value = states[unsafe_offset=row + i]
    if e >= shoot_data(h):
        return _nd_sub(value, x[unsafe_offset=shoot_state(h, k + 1, i)])
    return value


@always_inline
def shoot_column(h: PI, k: Int, a: Int) -> Int:
    """The column of S that unknown a is in segment k: s_k's components first, then q's numbers; -1 where the segment does not read it."""
    var n = sh(h, SH_N)
    var p = sh(h, SH_P)
    if a < p:
        return n + a
    var c = a - p - (k - sh(h, SH_SKIP)) * n
    return c if c >= 0 and c < n else -1


@always_inline
def shoot_slope_cell(h: PI, states: PF, e: Int, a: Int) -> Float32:
    """The derivative of model word or gap e in unknown a. (`states` of depth 2 holds the same words first.)"""
    var k = 0
    var i = 0
    var row = shoot_place(h, e, k, i)
    var column = shoot_column(h, k, a)
    if column >= 0:
        var n = sh(h, SH_N)
        return states[unsafe_offset=row + n + i * (n + sh(h, SH_P)) + column]
    if e >= shoot_data(h) and a == shoot_state(h, k + 1, i):
        return Float32(-1)
    return Float32(0)


# ---------------------------------------------------------------- the rows in blocks


@always_inline
def shoot_row_words(h: PI) -> Int:
    """The words of a row in blocks, its residual the last."""
    return sh(h, SH_N) + sh(h, SH_P) + 2


@always_inline
def shoot_row_cell(h: PI, states: PF, e: Int, slot: Int) -> Float32:
    """Word `slot` of row e in blocks, but for the residual: 0 in the place of a first state that is given."""
    var n = sh(h, SH_N)
    var columns = n + sh(h, SH_P)
    if slot == columns:
        return Float32(-1) if e >= shoot_data(h) else Float32(0)
    var k = 0
    var i = 0
    var row = shoot_place(h, e, k, i)
    if slot < n and k < sh(h, SH_SKIP):
        return Float32(0)
    return states[unsafe_offset=row + n + i * columns + slot]


@always_inline
def shoot_row_along[SCALED: Bool](h: PI, rows: PF, u: PF, d: PF, e: Int) -> Float32:
    """Row e of the Jacobian times u, or (SCALED) times d u by components: s_k's terms, then q's, then the one of s_(k+1), from +0."""
    var n = sh(h, SH_N)
    var columns = n + sh(h, SH_P)
    var row = rows.unsafe_offset(e * (columns + 2))
    var i = 0
    var k = shoot_segment(h, e, i)
    var own = shoot_state(h, k, 0)
    var acc = Float32(0)
    for slot in range(0 if own >= 0 else n, columns + (1 if e >= shoot_data(h) else 0)):  # the row's words
        var a = slot - n
        if slot < n:
            a = own + slot
        elif slot == columns:
            a = shoot_state(h, k + 1, i)
        var v = u[unsafe_offset=a]
        comptime if SCALED:
            v = _nd_mul(d[unsafe_offset=a], v)
        acc = _nd_add(acc, _nd_mul(row[unsafe_offset=slot], v))
    return acc


@always_inline
def shoot_column_count(h: PI, a: Int) -> Int:
    """The rows that hold something of unknown a: all of them for a number of q; for a component of s_k those of segment k, then its gap's,
    then the one of the gap before it."""
    var p = sh(h, SH_P)
    if a < p:
        return shoot_total(h)
    var n = sh(h, SH_N)
    var k = sh(h, SH_SKIP) + (a - p) // n
    return n * (shoot_first(h, k + 1) - shoot_first(h, k)) + (n if k < sh(h, SH_K) - 1 else 0) + (1 if k > 0 else 0)


@always_inline
def shoot_column_place(h: PI, a: Int, t: Int, mut slot: Int) -> Int:
    """The t-th of those rows, and the word of it that unknown a has."""
    var n = sh(h, SH_N)
    var p = sh(h, SH_P)
    if a < p:
        slot = n + a
        return t
    var k = sh(h, SH_SKIP) + (a - p) // n
    slot = (a - p) % n
    var first = shoot_first(h, k)
    var seen = shoot_first(h, k + 1) - first
    if t < n * seen:
        var i = t // seen
        return i * sh(h, SH_M) + first + t - i * seen
    var behind = t - n * seen
    if k < sh(h, SH_K) - 1 and behind < n:
        return shoot_data(h) + k * n + behind
    var row = shoot_data(h) + (k - 1) * n + slot
    slot = n + p
    return row


@always_inline
def shoot_column_along(h: PI, rows: PF, u: PF, stride: Int, a: Int) -> Float32:
    """Column a of the Jacobian times the vector whose word e stands at u[e stride], in `shoot_column_place`'s order from +0."""
    var wide = shoot_row_words(h)
    var acc = Float32(0)
    for t in range(shoot_column_count(h, a)):  # the column's rows
        var slot = 0
        var e = shoot_column_place(h, a, t, slot)
        acc = _nd_add(acc, _nd_mul(rows[unsafe_offset=e * wide + slot], u[unsafe_offset=e * stride]))
    return acc


@always_inline
def shoot_column_square(h: PI, rows: PF, a: Int) -> Float32:
    """Column a of the Jacobian times itself, in the same order."""
    var wide = shoot_row_words(h)
    var acc = Float32(0)
    for t in range(shoot_column_count(h, a)):  # the column's rows
        var slot = 0
        var e = shoot_column_place(h, a, t, slot)
        var v = rows[unsafe_offset=e * wide + slot]
        acc = _nd_add(acc, _nd_mul(v, v))
    return acc


# ---------------------------------------------------------------- the second derivative


@always_inline
def shoot_curve_cell(h: PI, states: PF, e: Int, a: Int, b: Int) -> Float32:
    """The second derivative of model word or gap e in the unknowns a and b (`states` of depth 2): 0 where the segment does not read one."""
    var k = 0
    var i = 0
    var row = shoot_place(h, e, k, i)
    var first = shoot_column(h, k, a)
    var second = shoot_column(h, k, b)
    if first < 0 or second < 0:
        return Float32(0)
    var n = sh(h, SH_N)
    var columns = n + sh(h, SH_P)
    var own = n * (1 + columns)
    # (behind z its derivatives by rows: in the n starts of y, in the rest of z_0, which are constants, then in q)
    var across = second if second < n else own + second - n
    return states[unsafe_offset=row + own + (n + i * columns + first) * (own + columns - n) + across]


@always_inline
def shoot_hessian_cell(h: PI, states: PF, values: PF, y: PF, w: PF, multipliers: PF, constrained: Bool, t: Int) -> Float32:
    """Entry t of the (X, X) second derivative of the cost at the unknowns the states (of depth 2) and the model's words `values` were made at;
    of a constrained fit, of the Lagrangian, the data's cost and the multipliers' share of the gaps. Taken below the diagonal in both
    triangles, so that the matrix is symmetric to the bit."""
    var size = sh(h, SH_X)
    var a = max(t // size, t % size)
    var b = min(t // size, t % size)
    var data = shoot_data(h)
    var acc = Float32(0)
    for e in range(shoot_total(h)):  # the residuals, ascending
        var pull = Float32(0)
        if constrained and e >= data:
            pull = multipliers[unsafe_offset=e - data]
        else:
            var factor = w[unsafe_offset=e]
            acc = _nd_add(acc, _nd_mul(_nd_mul(factor, shoot_slope_cell(h, states, e, a)), _nd_mul(factor, shoot_slope_cell(h, states, e, b))))
            pull = _nd_mul(factor, whole_residual_cell(values[unsafe_offset=e], e, y, w, LSQ_HAS_Y | LSQ_HAS_W))
        acc = _nd_add(acc, _nd_mul(pull, shoot_curve_cell(h, states, e, a, b)))
    return acc


# ---------------------------------------------------------------- the equality constraints, by the augmented Lagrangian


@always_inline
def shoot_gap_cell(h: PI, values: PF, x: PF, dst: PF):
    """The largest gap into dst[0], and into dst[1] the largest size of a segment's start, 1 at least: what a gap is small against. A gap that
    is not a number gives a NaN. One thread: a few words a segment, once a multiplier step."""
    var n = sh(h, SH_N)
    var data = shoot_data(h)
    var worst = Float32(0)
    var size = Float32(1)
    for e in range((sh(h, SH_K) - 1) * n):  # the gaps
        var gap = opt_abs(values[unsafe_offset=data + e])
        if not (gap <= worst):
            worst = gap
            if gap != gap:
                break
        size = opt_max(size, opt_abs(x[unsafe_offset=shoot_state(h, 1, 0) + e]))
    dst[unsafe_offset=0] = worst
    dst[unsafe_offset=1] = size


@always_inline
def shoot_shift_cell(values: PF, multipliers: PF, y: PF, w: PF, data: Int, mu: Float32, over: Float32, root: Float32, e: Int):
    """Gap e's multiplier moved on, l + mu c, and the shift and the factor it is penalized with next: sqrt(mu') (c + l / mu'), so that
    (mu' / 2) |c + l / mu'|^2 is the Lagrangian's l c and the penalty, up to a constant. `over`: 1 / mu', `root`: sqrt(mu')."""
    var moved = _nd_add(multipliers[unsafe_offset=e], _nd_mul(mu, values[unsafe_offset=data + e]))
    multipliers[unsafe_offset=e] = moved
    y[unsafe_offset=data + e] = -_nd_mul(moved, over)
    w[unsafe_offset=data + e] = root


@always_inline
def shoot_plain_cell(y: PF, w: PF, data: Int, e: Int):
    """Gap e as itself: no shift, the factor 1 (a constrained fit's answer)."""
    y[unsafe_offset=data + e] = Float32(0)
    w[unsafe_offset=data + e] = Float32(1)


# ---------------------------------------------------------------- what is laid once a fit


@always_inline
def shoot_block_cell(h: PI, base: PF, clocks: PF, blocks: PF, times_at: Int, t: Int):
    """Word t of the segments' float blocks: the call's own block but for the clock's words (the first, the third and LSODA's two) and the
    times to answer, which `clocks` holds a row a segment (SC_HEAD words, then the times)."""
    var stride = sh(h, SH_STRIDE)
    var count = sh(h, SH_TIMES)
    var at = sh(h, SH_CLOCK)
    var k = t // stride
    var e = t - k * stride
    var own = clocks.unsafe_offset(k * (SC_HEAD + count))
    var value = base[unsafe_offset=e]
    if e == 0:
        value = own[unsafe_offset=0]
    elif e == 2:
        value = own[unsafe_offset=1]
    elif at > 0 and (e == at or e == at + 1):
        value = own[unsafe_offset=2 + e - at]
    elif e >= times_at and e < times_at + count:
        value = own[unsafe_offset=SC_HEAD + e - times_at]
    blocks[unsafe_offset=t] = value


@always_inline
def shoot_side_cell(h: PI, seen: PF, sigma: PF, form: Int, root: Float32, y: PF, w: PF, flags: PI, e: Int):
    """Word e of the data's side: the observation and its factor 1 / sigma, one that was not made (NaN) with the factor 0; a gap's are 0 and
    `root`, sqrt(continuity_weight)."""
    if e >= shoot_data(h):
        y[unsafe_offset=e] = Float32(0)
        w[unsafe_offset=e] = root
        return
    var factor = Float32(1)
    if form != SE_NONE:
        var which = e
        if form == SE_ONE:
            which = 0
        elif form == SE_COMPONENT:
            which = e // sh(h, SH_M)
        var s = sigma[unsafe_offset=which]
        if not (s > Float32(0)) or not (s < _nd_inf()):
            flags[unsafe_offset=SF_ERROR] = Int32(1)
        factor = _nd_div(Float32(1), s)
    var v = seen[unsafe_offset=e]
    if v != v:
        v = Float32(0)
        factor = Float32(0)
    elif opt_abs(v) < _nd_inf():
        flags[unsafe_offset=SF_SEEN] = Int32(1)
    else:
        flags[unsafe_offset=SF_INFINITE] = Int32(1)
    y[unsafe_offset=e] = v
    w[unsafe_offset=e] = factor


@always_inline
def shoot_guess(h: PI, y0: PF, seen: PF, since: PF, k: Int, i: Int) -> Float32:
    """Where component i of segment k starts without states0: y0 for the first segment; else the observations at its start, on the line between
    the nearest two that were made; y0's value for a component that was never observed. `since`: the m times of the data, then the K
    starts, since the first time."""
    var v = y0[unsafe_offset=i]
    if k == 0:
        return v
    var m = sh(h, SH_M)
    var row = seen.unsafe_offset(i * m)
    var before = shoot_cut(h, k) - 1  # the last observation at or before the start (-1: none)
    while before >= 0 and row[unsafe_offset=before] != row[unsafe_offset=before]:  # over the times not observed
        before -= 1
    var after = shoot_cut(h, k)       # the first one past it (m: none)
    while after < m and row[unsafe_offset=after] != row[unsafe_offset=after]:  # over the times not observed
        after += 1
    if before < 0:
        return row[unsafe_offset=after] if after < m else v
    v = row[unsafe_offset=before]
    if after == m:
        return v
    var room = _nd_sub(since[unsafe_offset=after], since[unsafe_offset=before])
    if not (room > Float32(0)):  # (two times that are one float32 number)
        return v
    var share = _nd_div(_nd_sub(since[unsafe_offset=m + k], since[unsafe_offset=before]), room)
    return _nd_add(v, _nd_mul(share, _nd_sub(row[unsafe_offset=after], v)))


@always_inline
def shoot_first_cell(h: PI, args: PF, y0: PF, states0: PF, given: Bool, seen: PF, since: PF, x: PF, own: PF, flags: PI, t: Int):
    """Word t of the first guess: the unknowns into x, then y0 into the fit's own words. `given`: states0 was."""
    var size = sh(h, SH_X)
    var v = Float32(0)
    if t >= size:
        v = y0[unsafe_offset=t - size]
        own[unsafe_offset=t - size] = v
    else:
        var p = sh(h, SH_P)
        if t < p:
            v = args[unsafe_offset=t]
        else:
            var n = sh(h, SH_N)
            var k = sh(h, SH_SKIP) + (t - p) // n
            var i = (t - p) % n
            v = states0[unsafe_offset=k * n + i] if given else shoot_guess(h, y0, seen, since, k, i)
        x[unsafe_offset=t] = v
    if not (opt_abs(v) < _nd_inf()):
        flags[unsafe_offset=SF_START] = Int32(1)


# ---------------------------------------------------------------- the answers


@always_inline
def shoot_answer_cell[WHICH: Int](h: PI, x: PF, y0: PF, states: PF, values: PF, y: PF, w: PF, multipliers: PF, e: Int) -> Float32:
    """Word e of answer WHICH (SA_*) at the unknowns x, where the states and the model's words `values` were made."""
    comptime if WHICH == SA_ARGS:
        return x[unsafe_offset=e]
    elif WHICH == SA_STATES:
        var n = sh(h, SH_N)
        var k = e // n
        var place = shoot_state(h, k, e - k * n)
        return y0[unsafe_offset=e] if place < 0 else x[unsafe_offset=place]
    elif WHICH == SA_Y:
        return values[unsafe_offset=e]
    elif WHICH == SA_GAPS:
        return values[unsafe_offset=shoot_data(h) + e]
    elif WHICH == SA_FUN:
        return whole_residual_cell(values[unsafe_offset=e], e, y, w, LSQ_HAS_Y | LSQ_HAS_W)
    elif WHICH == SA_JAC:
        var size = sh(h, SH_X)
        var row = e // size
        return _nd_mul(w[unsafe_offset=row], shoot_slope_cell(h, states, row, e - row * size))
    elif WHICH == SA_MULTIPLIERS:
        return multipliers[unsafe_offset=e]
    else:
        return x[unsafe_offset=sh(h, SH_X)]
