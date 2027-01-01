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
segments side by side holds all K n + p columns in its n + p.

No launch, no allocation, no state. The sums are ascending; the arithmetic is checks/numerics.mojo's."""
from checks.numerics import _nd_add, _nd_mul, _nd_sub
from optimize.linalg_body import PF, PI, opt_abs, opt_max

# ---- the description, int32 words: SH_*, then the segment of each time of the data (m), its place among the segment's times (m), and the
# ---- place of each segment's end (K)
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
comptime SH_WORDS = 10


@always_inline
def sh(h: PI, k: Int) -> Int:
    return Int(h[unsafe_offset=k])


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
def shoot_place(h: PI, e: Int, mut k: Int, mut i: Int) -> Int:
    """Model word or gap e: its segment, its component, and the word of `states` its segment's row begins at."""
    var n = sh(h, SH_N)
    var m = sh(h, SH_M)
    var at = 0
    if e < n * m:
        i = e // m
        var j = e - i * m
        k = sh(h, SH_WORDS + j)
        at = sh(h, SH_WORDS + m + j)
    else:
        k = (e - n * m) // n
        i = e - n * m - k * n
        at = sh(h, SH_WORDS + 2 * m + k)
    return (k * sh(h, SH_TIMES) + at) * sh(h, SH_WIDE)


@always_inline
def shoot_value_cell(h: PI, x: PF, states: PF, e: Int) -> Float32:
    """Model word or gap e."""
    var k = 0
    var i = 0
    var row = shoot_place(h, e, k, i)
    var value = states[unsafe_offset=row + i]
    if e >= sh(h, SH_N) * sh(h, SH_M):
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
    """The derivative of model word or gap e in unknown a."""
    var k = 0
    var i = 0
    var row = shoot_place(h, e, k, i)
    var column = shoot_column(h, k, a)
    if column >= 0:
        var n = sh(h, SH_N)
        return states[unsafe_offset=row + n + i * (n + sh(h, SH_P)) + column]
    if e >= sh(h, SH_N) * sh(h, SH_M) and a == shoot_state(h, k + 1, i):
        return Float32(-1)
    return Float32(0)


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
def shoot_hessian_cell(h: PI, states: PF, rows: PF, w: PF, multipliers: PF, constrained: Bool, t: Int) -> Float32:
    """Entry t of the (X, X) second derivative of the cost at the unknowns the states were made at; of a constrained fit, of the Lagrangian,
    the data's cost and the multipliers' share of the gaps. `rows`: [J | r], weighted, X + 1 words a row. Taken below the diagonal in both
    triangles, so that the matrix is symmetric to the bit."""
    var size = sh(h, SH_X)
    var a = max(t // size, t % size)
    var b = min(t // size, t % size)
    var data = sh(h, SH_N) * sh(h, SH_M)
    var total = data + (sh(h, SH_K) - 1) * sh(h, SH_N)
    var acc = Float32(0)
    for e in range(total):  # the residuals, ascending
        var row = rows.unsafe_offset(e * (size + 1))
        var pull = Float32(0)
        if constrained and e >= data:
            pull = multipliers[unsafe_offset=e - data]
        else:
            acc = _nd_add(acc, _nd_mul(row[unsafe_offset=a], row[unsafe_offset=b]))
            pull = _nd_mul(w[unsafe_offset=e], row[unsafe_offset=size])
        acc = _nd_add(acc, _nd_mul(pull, shoot_curve_cell(h, states, e, a, b)))
    return acc


# ---------------------------------------------------------------- the equality constraints, by the augmented Lagrangian


@always_inline
def shoot_gap_cell(h: PI, values: PF, x: PF, dst: PF):
    """The largest gap into dst[0], and into dst[1] the largest size of a segment's start, 1 at least: what a gap is small against. A gap that
    is not a number gives a NaN. One thread: a few words a segment, once a multiplier step."""
    var n = sh(h, SH_N)
    var data = n * sh(h, SH_M)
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


@always_inline
def shoot_block_cell(h: PI, base: PF, clocks: PF, blocks: PF, times_at: Int, t: Int):
    """Word t of the segments' float blocks: the call's own block but for the clock's first and third words and the times to answer, which
    `clocks` holds a row a segment: t0, the span, the times."""
    var stride = sh(h, SH_STRIDE)
    var count = sh(h, SH_TIMES)
    var k = t // stride
    var e = t - k * stride
    var own = clocks.unsafe_offset(k * (2 + count))
    var value = base[unsafe_offset=e]
    if e == 0:
        value = own[unsafe_offset=0]
    elif e == 2:
        value = own[unsafe_offset=1]
    elif e >= times_at and e < times_at + count:
        value = own[unsafe_offset=2 + e - times_at]
    blocks[unsafe_offset=t] = value
