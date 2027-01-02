# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MULTIPLE SHOOTING, A WORD AT A TIME (integrate.multiple_shooting; optimize/shooting_model.mojo runs these on the library's column, a
thread or a host task's item a word). H. G. Bock, 1983; H. G. Bock and K. J. Plitt, 1984.

THE PROBLEM. The time is cut at b_0 < b_1 < .. < b_K. Segment k starts at b_k from a state s_k of its own, an unknown, and y_k(t) is its
solution with the numbers q. With data d_ij at the times t_j, each in one segment k(j):

    model words   y_k(j)(t_j)_i            i < n, j < m, by rows i           (n m words)
    gaps          y_k(b_(k+1))_i - s_(k+1),i     k < K - 1, by segments         ((K - 1) n words)

THE UNKNOWNS x = [q (p) | s_0 | .. | s_(K-1)], s_0 left out where the first state is given (`skip` 1).

SEVERAL TRAJECTORIES, B of them, are cut at the same times, so a batch is B S segments, S of them a trajectory: segment g is the (g % S)-th of
trajectory g // S. Nothing joins the last segment of one trajectory to the first of the next. The model words are a trajectory's behind another's,
and so are the gaps, S - 1 a trajectory; the unknowns are q, then the B first states, then the other starts, a trajectory's behind another's:
with one trajectory the order above.

WHAT IS OBSERVED. Without a program of it the state itself. With one, h(t, y, q) of c numbers, the model words are h_i(y(t_j)), c m a
trajectory, and a gap stays a gap of states. Behind each integration h and its slopes, d h / d(s_k, q) = h_y S + [0 | h_q], are made once a time of
the data (`shoot_observe_cell`, by the program sensitivity_program.mojo writes of h as it writes f's) into `seen`: a time's [h | slopes by
rows], and at depth 2 [those | their derivatives in (z_0, q) by rows], laid as the states are. So every cell below reads a data word's slopes
from one of two places that differ in where a row begins and in how many values stand before its slopes.

THE STATES. A segment integrates z = [y | S by rows], S the (n, C) derivative of y in (s_k, q), C = n + p (optimize/sensitivity_program.mojo),
N = n (1 + C) words; at `depth` 2, for the second derivative, [z | dz/d(z_0, q) by rows], N (1 + N + p) words. They are read at `states`:
segment, time of the segment, word.

THE JACOBIAN'S BLOCKS. A word of segment k moves with q and with s_k alone, a gap with s_(k+1) too, by -1. So one integration of the
segments side by side holds all K n + p columns in its n + p; and a ROW IN BLOCKS holds all that a row has, whatever K is, in n + p + 2
words: the slopes in s_k (n), in q (p), in the one component of s_(k+1) a gap has, and the residual. The products of the Jacobian with a
vector (`shoot_row_along`) and of its transpose (`shoot_column_place`) read those words alone.

No launch, no allocation, no state. The sums are in the order stated; the arithmetic is pkpd/width_steps.mojo's over the fit's word W (lane S10e):
float32, whose operations are checks/numerics.mojo's, or binary64 in 64 bits."""
from core.width_words import uabs, ugt, uisnan, ule, ult, uneg, upos_inf
from optimize.linalg_body import PI
from optimize.lsq_cells import LSQ_HAS_W, LSQ_HAS_Y
from optimize.lsq_whole import whole_residual_cell
from optimize.width_vectors import wmax, wzero
from pkpd.width_steps import WPtr, oa, oint, om, oq, os, osqrt
from usermodel.eval import um_forward, um_header, um_load_three, um_ref
from usermodel.words import UH_OUT, UH_OUTN, UH_SLOTS

# ---- the description, int32 words: SH_*, then of ONE trajectory the segment of each time of the data (m), its place among the segment's
# ---- times (m), the place of each segment's end (S), the first time of the data in each segment and m behind them (S + 1), and how many
# ---- times of the data lie at or before each segment's start (S)
comptime SH_N = 0
comptime SH_P = 1
comptime SH_K = 2         # the segments of all the trajectories, B S
comptime SH_M = 3         # the times of a trajectory
comptime SH_SKIP = 4
comptime SH_TIMES = 5     # the times a segment answers at most
comptime SH_WIDE = 6      # the words of a state at one time
comptime SH_X = 7         # the unknowns
comptime SH_ARGS = 8      # where q stands in a segment's float block
comptime SH_STRIDE = 9    # the words of a block
comptime SH_CLOCK = 10    # where LSODA's two words of the clock stand in it (optimize/words.mojo LO_SCALE, LO_FIRST_TIME); 0: another method
comptime SH_B = 11        # the trajectories
comptime SH_S = 12        # the segments of one
comptime SH_Q = 13        # the numbers observed at a time: n without a program of them
comptime SH_SEEN = 14     # the words of `seen` a time of a trajectory; 0: the states are what is observed
comptime SH_WORDS = 15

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
comptime SA_GRAD = 8      # jac^T fun, and the lengths of jac's columns
comptime SA_LENGTHS = 9
comptime SA_ALONG = 10    # jac times the vector handed in the unknowns' place


@always_inline
def sh(h: PI, k: Int) -> Int:
    return Int(h[unsafe_offset=k])


@always_inline
def shoot_data(h: PI) -> Int:
    """The data's words; the gaps' stand behind them."""
    return sh(h, SH_B) * sh(h, SH_Q) * sh(h, SH_M)


@always_inline
def shoot_gaps(h: PI) -> Int:
    return (sh(h, SH_K) - sh(h, SH_B)) * sh(h, SH_N)


@always_inline
def shoot_total(h: PI) -> Int:
    return shoot_data(h) + shoot_gaps(h)


@always_inline
def shoot_first(h: PI, k: Int) -> Int:
    """The first time of the data in a trajectory's segment k; k = S: m."""
    return sh(h, SH_WORDS + 2 * sh(h, SH_M) + sh(h, SH_S) + k)


@always_inline
def shoot_cut(h: PI, k: Int) -> Int:
    """How many times of the data lie at or before the start of a trajectory's segment k."""
    return sh(h, SH_WORDS + 2 * sh(h, SH_M) + 2 * sh(h, SH_S) + 1 + k)


@always_inline
def shoot_trajectory(h: PI, mut g: Int) -> Int:
    """The trajectory of segment g, which becomes its place among that one's segments. (One trajectory: one comparison.)"""
    var each = sh(h, SH_S)
    if g < each:
        return 0
    var b = g // each
    g -= b * each
    return b


@always_inline
def shoot_state(h: PI, g: Int, i: Int) -> Int:
    """The unknown that is component i of segment g's start; negative for a given first state."""
    var k = g
    var b = shoot_trajectory(h, k)
    var n = sh(h, SH_N)
    if k == 0:
        return -1 if sh(h, SH_SKIP) != 0 else sh(h, SH_P) + b * n + i
    var firsts = 0 if sh(h, SH_SKIP) != 0 else sh(h, SH_B)
    return sh(h, SH_P) + (firsts + b * (sh(h, SH_S) - 1) + k - 1) * n + i


@always_inline
def shoot_start_of(h: PI, a: Int, mut i: Int) -> Int:
    """The segment whose start unknown a, behind q, is a component of, and that component: `shoot_state` turned round."""
    var n = sh(h, SH_N)
    var line = (a - sh(h, SH_P)) // n
    i = a - sh(h, SH_P) - line * n
    var each = sh(h, SH_S)
    if sh(h, SH_SKIP) == 0:
        if line < sh(h, SH_B):
            return line * each
        line -= sh(h, SH_B)
    if line < each - 1:  # (the first trajectory)
        return line + 1
    var b = line // (each - 1)  # (a start that is no first one: a trajectory has two segments or more)
    return b * each + line - b * (each - 1) + 1


@always_inline
def shoot_start_cell[W: DType](h: PI, x: WPtr[W], y0: WPtr[W], starts: WPtr[W], blocks: WPtr[W], t: Int):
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
    var value = oint[W](0)
    if e < n:
        var place = shoot_state(h, k, e)
        if place < 0:  # (the first segment of its trajectory)
            value = y0[unsafe_offset=(k // sh(h, SH_S)) * n + e]
        else:
            value = x[unsafe_offset=place]
    elif e < own:
        var r = (e - n) // columns
        if e - n - r * columns == r:
            value = oint[W](1)
    else:
        var r = (e - own) // (own + p)
        if e - own - r * (own + p) == r:
            value = oint[W](1)
    starts[unsafe_offset=k * wide + e] = value


@always_inline
def shoot_line(h: PI, line: Int, mut i: Int) -> Int:
    """The trajectory of a row of observations, and which number observed it is. (One trajectory: one comparison.)"""
    i = line
    if line < sh(h, SH_Q):
        return 0
    var b = line // sh(h, SH_Q)
    i = line - b * sh(h, SH_Q)
    return b


@always_inline
def shoot_segment(h: PI, e: Int, mut i: Int) -> Int:
    """The segment of model word or gap e, and its component (of a model word, the number observed)."""
    var m = sh(h, SH_M)
    var data = shoot_data(h)
    if e < data:
        var line = e // m
        return shoot_line(h, line, i) * sh(h, SH_S) + sh(h, SH_WORDS + e - line * m)
    var n = sh(h, SH_N)
    var k = (e - data) // n
    i = e - data - k * n
    var joins = sh(h, SH_S) - 1
    return k if k < joins else k + k // joins  # (a trajectory has one gap fewer than it has segments)


@always_inline
def shoot_place(h: PI, e: Int, mut k: Int, mut i: Int) -> Int:
    """Model word or gap e: its segment, its component, and the word its row begins at: of `seen` for a model word where a program says what is
    observed, else of `states`."""
    var m = sh(h, SH_M)
    var at = 0
    if e < shoot_data(h):
        var line = e // m
        var j = e - line * m
        var b = shoot_line(h, line, i)
        k = b * sh(h, SH_S) + sh(h, SH_WORDS + j)
        if sh(h, SH_SEEN) > 0:
            return (b * m + j) * sh(h, SH_SEEN)
        at = sh(h, SH_WORDS + m + j)
    else:
        k = shoot_segment(h, e, i)
        var place = k
        _ = shoot_trajectory(h, place)
        at = sh(h, SH_WORDS + 2 * m + place)
    return (k * sh(h, SH_TIMES) + at) * sh(h, SH_WIDE)


@always_inline
def shoot_is_seen(h: PI, e: Int) -> Bool:
    """Whether word e's row stands in `seen`."""
    return sh(h, SH_SEEN) > 0 and e < shoot_data(h)


@always_inline
def shoot_value_cell[W: DType](h: PI, x: WPtr[W], states: WPtr[W], seen: WPtr[W], e: Int) -> Scalar[W]:
    """Model word or gap e."""
    var k = 0
    var i = 0
    var row = shoot_place(h, e, k, i)
    if shoot_is_seen(h, e):
        return seen[unsafe_offset=row + i]
    var value = states[unsafe_offset=row + i]
    if e >= shoot_data(h):
        return os(value, x[unsafe_offset=shoot_state(h, k + 1, i)])
    return value


@always_inline
def shoot_column(h: PI, k: Int, a: Int) -> Int:
    """The column of S that unknown a is in segment k: s_k's components first, then q's numbers; -1 where the segment does not read it."""
    var n = sh(h, SH_N)
    var p = sh(h, SH_P)
    if a < p:
        return n + a
    var first = shoot_state(h, k, 0)
    if first < 0:
        return -1
    var c = a - first
    return c if c >= 0 and c < n else -1


@always_inline
def shoot_slope_cell[W: DType](h: PI, states: WPtr[W], seen: WPtr[W], e: Int, a: Int) -> Scalar[W]:
    """The derivative of model word or gap e in unknown a. (`states` and `seen` of depth 2 hold the same words first.)"""
    var k = 0
    var i = 0
    var row = shoot_place(h, e, k, i)
    var column = shoot_column(h, k, a)
    if column >= 0:
        var n = sh(h, SH_N)
        if shoot_is_seen(h, e):
            return seen[unsafe_offset=row + sh(h, SH_Q) + i * (n + sh(h, SH_P)) + column]
        return states[unsafe_offset=row + n + i * (n + sh(h, SH_P)) + column]
    if e >= shoot_data(h) and a == shoot_state(h, k + 1, i):
        return oint[W](-1)
    return oint[W](0)


# ---------------------------------------------------------------- the rows in blocks


@always_inline
def shoot_row_words(h: PI) -> Int:
    """The words of a row in blocks, its residual the last."""
    return sh(h, SH_N) + sh(h, SH_P) + 2


@always_inline
def shoot_row_cell[W: DType](h: PI, states: WPtr[W], seen: WPtr[W], e: Int, slot: Int) -> Scalar[W]:
    """Word `slot` of row e in blocks, but for the residual: 0 in the place of a first state that is given."""
    var n = sh(h, SH_N)
    var columns = n + sh(h, SH_P)
    if slot == columns:
        return oint[W](-1) if e >= shoot_data(h) else oint[W](0)
    var k = 0
    var i = 0
    var row = shoot_place(h, e, k, i)
    if slot < n and shoot_state(h, k, 0) < 0:
        return oint[W](0)
    if shoot_is_seen(h, e):
        return seen[unsafe_offset=row + sh(h, SH_Q) + i * columns + slot]
    return states[unsafe_offset=row + n + i * columns + slot]


@always_inline
def shoot_row_along[W: DType, //, SCALED: Bool](h: PI, rows: WPtr[W], u: WPtr[W], d: WPtr[W], e: Int) -> Scalar[W]:
    """Row e of the Jacobian times u, or (SCALED) times d u by components: s_k's terms, then q's, then the one of s_(k+1), from +0."""
    var n = sh(h, SH_N)
    var columns = n + sh(h, SH_P)
    var row = rows.unsafe_offset(e * (columns + 2))
    var i = 0
    var k = shoot_segment(h, e, i)
    var own = shoot_state(h, k, 0)
    var acc = wzero[W]()
    for slot in range(0 if own >= 0 else n, columns + (1 if e >= shoot_data(h) else 0)):  # the row's words
        var a = slot - n
        if slot < n:
            a = own + slot
        elif slot == columns:
            a = shoot_state(h, k + 1, i)
        var v = u[unsafe_offset=a]
        comptime if SCALED:
            v = om(d[unsafe_offset=a], v)
        acc = oa(acc, om(row[unsafe_offset=slot], v))
    return acc


@always_inline
def shoot_column_count(h: PI, a: Int) -> Int:
    """The rows that hold something of unknown a: all of them for a number of q; for a component of s_k those of segment k, then its gap's,
    then the one of the gap before it."""
    var p = sh(h, SH_P)
    if a < p:
        return shoot_total(h)
    var n = sh(h, SH_N)
    var i = 0
    var k = shoot_start_of(h, a, i)
    _ = shoot_trajectory(h, k)
    return sh(h, SH_Q) * (shoot_first(h, k + 1) - shoot_first(h, k)) + (n if k < sh(h, SH_S) - 1 else 0) + (1 if k > 0 else 0)


@always_inline
def shoot_column_place(h: PI, a: Int, t: Int, mut slot: Int) -> Int:
    """The t-th of those rows, and the word of it that unknown a has."""
    var n = sh(h, SH_N)
    var p = sh(h, SH_P)
    if a < p:
        slot = n + a
        return t
    var k = shoot_start_of(h, a, slot)
    var b = shoot_trajectory(h, k)
    var first = shoot_first(h, k)
    var seen = shoot_first(h, k + 1) - first
    if t < sh(h, SH_Q) * seen:
        var i = t // seen
        return (b * sh(h, SH_Q) + i) * sh(h, SH_M) + first + t - i * seen
    var behind = t - sh(h, SH_Q) * seen
    var own = b * (sh(h, SH_S) - 1) + k  # (the gap behind the segment)
    if k < sh(h, SH_S) - 1 and behind < n:
        return shoot_data(h) + own * n + behind
    var row = shoot_data(h) + (own - 1) * n + slot
    slot = n + p
    return row


@always_inline
def shoot_column_along[W: DType, //](h: PI, rows: WPtr[W], u: WPtr[W], stride: Int, a: Int) -> Scalar[W]:
    """Column a of the Jacobian times the vector whose word e stands at u[e stride], in `shoot_column_place`'s order from +0."""
    var wide = shoot_row_words(h)
    var acc = wzero[W]()
    for t in range(shoot_column_count(h, a)):  # the column's rows
        var slot = 0
        var e = shoot_column_place(h, a, t, slot)
        acc = oa(acc, om(rows[unsafe_offset=e * wide + slot], u[unsafe_offset=e * stride]))
    return acc


@always_inline
def shoot_column_square[W: DType, //](h: PI, rows: WPtr[W], a: Int) -> Scalar[W]:
    """Column a of the Jacobian times itself, in the same order."""
    var wide = shoot_row_words(h)
    var acc = wzero[W]()
    for t in range(shoot_column_count(h, a)):  # the column's rows
        var slot = 0
        var e = shoot_column_place(h, a, t, slot)
        var v = rows[unsafe_offset=e * wide + slot]
        acc = oa(acc, om(v, v))
    return acc


# ---------------------------------------------------------------- the second derivative


@always_inline
def shoot_curve_cell[W: DType](h: PI, states: WPtr[W], seen: WPtr[W], e: Int, a: Int, b: Int) -> Scalar[W]:
    """The second derivative of model word or gap e in the unknowns a and b (`states` and `seen` of depth 2): 0 where the segment does not read
    one."""
    var k = 0
    var i = 0
    var row = shoot_place(h, e, k, i)
    var first = shoot_column(h, k, a)
    var second = shoot_column(h, k, b)
    if first < 0 or second < 0:
        return oint[W](0)
    var n = sh(h, SH_N)
    var columns = n + sh(h, SH_P)
    var own = n * (1 + columns)
    # (behind z its derivatives by rows: in the n starts of y, in the rest of z_0, which are constants, then in q)
    var across = second if second < n else own + second - n
    if shoot_is_seen(h, e):
        var q = sh(h, SH_Q)
        return seen[unsafe_offset=row + q * (1 + columns) + (q + i * columns + first) * (own + columns - n) + across]
    return states[unsafe_offset=row + own + (n + i * columns + first) * (own + columns - n) + across]


@always_inline
def shoot_hessian_term[W: DType](h: PI, states: WPtr[W], seen: WPtr[W], values: WPtr[W], y: WPtr[W], w: WPtr[W], e: Int, a: Int, b: Int, acc: Scalar[W]) -> Scalar[W]:
    """acc and what residual e has in the second derivative of half the sum of the residuals' squares, in the unknowns a and b: its slopes' product, then
    itself times its own second derivative."""
    var factor = w[unsafe_offset=e]
    var sum = oa(acc, om(om(factor, shoot_slope_cell(h, states, seen, e, a)), om(factor, shoot_slope_cell(h, states, seen, e, b))))
    var pull = om(factor, whole_residual_cell(values[unsafe_offset=e], e, y, w, LSQ_HAS_Y | LSQ_HAS_W))
    return oa(sum, om(pull, shoot_curve_cell(h, states, seen, e, a, b)))


@always_inline
def shoot_hessian_cell[W: DType](h: PI, states: WPtr[W], seen: WPtr[W], values: WPtr[W], y: WPtr[W], w: WPtr[W], multipliers: WPtr[W], constrained: Bool, t: Int) -> Scalar[W]:
    """Entry t of the (X, X) second derivative of the cost at the unknowns the states (of depth 2) and the model's words `values` were made at;
    of a constrained fit, of the Lagrangian, the data's cost and the multipliers' share of the gaps. Taken below the diagonal in both
    triangles, so that the matrix is symmetric to the bit."""
    var size = sh(h, SH_X)
    var a = max(t // size, t % size)
    var b = min(t // size, t % size)
    var data = shoot_data(h)
    var acc = oint[W](0)
    for e in range(shoot_total(h)):  # the residuals, ascending
        if constrained and e >= data:
            acc = oa(acc, om(multipliers[unsafe_offset=e - data], shoot_curve_cell(h, states, seen, e, a, b)))
        else:
            acc = shoot_hessian_term(h, states, seen, values, y, w, e, a, b, acc)
    return acc


# ---------------------------------------------------------------- the equality constraints, by the augmented Lagrangian


@always_inline
def shoot_gap_cell[W: DType](h: PI, values: WPtr[W], x: WPtr[W], dst: WPtr[W]):
    """The largest gap into dst[0], and into dst[1] the largest size of a segment's start, 1 at least: what a gap is small against. A gap that
    is not a number gives a NaN. One thread: a few words a segment, once a multiplier step."""
    var starts = shoot_state(h, 1, 0)
    var data = shoot_data(h)
    var worst = oint[W](0)
    var size = oint[W](1)
    for e in range(shoot_gaps(h)):  # the gaps (the starts they end at stand in their order, behind the first ones)
        var gap = uabs(values[unsafe_offset=data + e])
        if not ule(gap, worst):
            worst = gap
            if uisnan(gap):
                break
        size = wmax(size, uabs(x[unsafe_offset=starts + e]))
    dst[unsafe_offset=0] = worst
    dst[unsafe_offset=1] = size


@always_inline
def shoot_shift_cell[W: DType](values: WPtr[W], multipliers: WPtr[W], y: WPtr[W], w: WPtr[W], data: Int, mu: Scalar[W], over: Scalar[W], root: Scalar[W], e: Int):
    """Gap e's multiplier moved on, l + mu c, and the shift and the factor it is penalized with next: sqrt(mu') (c + l / mu'), so that
    (mu' / 2) |c + l / mu'|^2 is the Lagrangian's l c and the penalty, up to a constant. `over`: 1 / mu', `root`: sqrt(mu')."""
    var moved = oa(multipliers[unsafe_offset=e], om(mu, values[unsafe_offset=data + e]))
    multipliers[unsafe_offset=e] = moved
    y[unsafe_offset=data + e] = uneg(om(moved, over))
    w[unsafe_offset=data + e] = root


@always_inline
def shoot_plain_cell[W: DType](y: WPtr[W], w: WPtr[W], data: Int, e: Int):
    """Gap e as itself: no shift, the factor 1 (a constrained fit's answer)."""
    y[unsafe_offset=data + e] = oint[W](0)
    w[unsafe_offset=data + e] = oint[W](1)


# ---------------------------------------------------------------- what is laid once a fit


@always_inline
def shoot_block_cell[W: DType](h: PI, base: WPtr[W], clocks: WPtr[W], blocks: WPtr[W], times_at: Int, t: Int):
    """Word t of the segments' float blocks: the call's own block but for the clock's words (the first, the third and LSODA's two) and the
    times to answer, which `clocks` holds a row a segment of a trajectory (SC_HEAD words, then the times)."""
    var stride = sh(h, SH_STRIDE)
    var count = sh(h, SH_TIMES)
    var at = sh(h, SH_CLOCK)
    var k = t // stride
    var e = t - k * stride
    _ = shoot_trajectory(h, k)  # (every trajectory is cut at the same times)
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
def shoot_side_cell[W: DType](h: PI, seen: WPtr[W], sigma: WPtr[W], form: Int, root: Scalar[W], y: WPtr[W], w: WPtr[W], flags: PI, e: Int):
    """Word e of the data's side: the observation and its factor 1 / sigma, one that was not made (NaN) with the factor 0; a gap's are 0 and
    `root`, sqrt(continuity_weight)."""
    if e >= shoot_data(h):
        y[unsafe_offset=e] = oint[W](0)
        w[unsafe_offset=e] = root
        return
    var factor = oint[W](1)
    if form != SE_NONE:
        var which = e
        if form == SE_ONE:
            which = 0
        elif form == SE_COMPONENT:
            _ = shoot_line(h, e // sh(h, SH_M), which)
        var s = sigma[unsafe_offset=which]
        if not ugt(s, oint[W](0)) or not ult(s, upos_inf[W]()):
            flags[unsafe_offset=SF_ERROR] = Int32(1)
        factor = oq(oint[W](1), s)
    var v = seen[unsafe_offset=e]
    if uisnan(v):
        v = oint[W](0)
        factor = oint[W](0)
    elif ult(uabs(v), upos_inf[W]()):
        flags[unsafe_offset=SF_SEEN] = Int32(1)
    else:
        flags[unsafe_offset=SF_INFINITE] = Int32(1)
    y[unsafe_offset=e] = v
    w[unsafe_offset=e] = factor


@always_inline
def shoot_guess[W: DType](h: PI, y0: WPtr[W], seen: WPtr[W], since: WPtr[W], g: Int, i: Int) -> Scalar[W]:
    """Where component i of segment g starts without states0: its trajectory's y0 for the first segment, and where a program says what is
    observed, for the observations are no states then; else the observations at its start, on the line between the nearest two that were made;
    y0's value for a component that was never observed. `since`: the m times of the data, then the S starts, since the first time."""
    var k = g
    var b = shoot_trajectory(h, k)
    var v = y0[unsafe_offset=b * sh(h, SH_N) + i]
    if k == 0 or sh(h, SH_SEEN) > 0:
        return v
    var m = sh(h, SH_M)
    var row = seen.unsafe_offset((b * sh(h, SH_Q) + i) * m)
    var before = shoot_cut(h, k) - 1  # the last observation at or before the start (-1: none)
    while before >= 0 and uisnan(row[unsafe_offset=before]):  # over the times not observed
        before -= 1
    var after = shoot_cut(h, k)       # the first one past it (m: none)
    while after < m and uisnan(row[unsafe_offset=after]):  # over the times not observed
        after += 1
    if before < 0:
        return row[unsafe_offset=after] if after < m else v
    v = row[unsafe_offset=before]
    if after == m:
        return v
    var room = os(since[unsafe_offset=after], since[unsafe_offset=before])
    if not ugt(room, oint[W](0)):  # (two times that are one number of the word)
        return v
    var share = oq(os(since[unsafe_offset=m + k], since[unsafe_offset=before]), room)
    return oa(v, om(share, os(row[unsafe_offset=after], v)))


@always_inline
def shoot_first_cell[W: DType](h: PI, args: WPtr[W], y0: WPtr[W], states0: WPtr[W], given: Bool, seen: WPtr[W], since: WPtr[W], x: WPtr[W], own: WPtr[W], flags: PI, t: Int):
    """Word t of the first guess: the unknowns into x, then y0 into the fit's own words. `given`: states0 was."""
    var size = sh(h, SH_X)
    var v = oint[W](0)
    if t >= size:
        v = y0[unsafe_offset=t - size]
        own[unsafe_offset=t - size] = v
    else:
        var p = sh(h, SH_P)
        if t < p:
            v = args[unsafe_offset=t]
        else:
            var i = 0
            var k = shoot_start_of(h, t, i)
            v = states0[unsafe_offset=k * sh(h, SH_N) + i] if given else shoot_guess(h, y0, seen, since, k, i)
        x[unsafe_offset=t] = v
    if not ult(uabs(v), upos_inf[W]()):
        flags[unsafe_offset=SF_START] = Int32(1)


# ---------------------------------------------------------------- what is observed


@always_inline
def shoot_tape_words(slots: Int) -> Int:
    """The words one point's evaluation keeps: the program's values, and the time behind them."""
    return slots + 1


@always_inline
def shoot_observe_cell[W: DType](h: PI, plan: WPtr[W], blocks: WPtr[W], states: WPtr[W], seen: WPtr[W], tape: WPtr[W], times_at: Int, t: Int):
    """Row t of `seen` (module note WHAT IS OBSERVED): the program's answer at time t % m of trajectory t // m, from the state its segment answered
    there and the segment's own numbers. `tape`: `shoot_tape_words` words of the thread's own."""
    var m = sh(h, SH_M)
    var b = t // m
    var j = t - b * m
    var g = b * sh(h, SH_S) + sh(h, SH_WORDS + j)
    var at = sh(h, SH_WORDS + m + j)
    var block = blocks.unsafe_offset(g * sh(h, SH_STRIDE))
    var wide = sh(h, SH_WIDE)
    var clock = tape.unsafe_offset(um_header[W](plan, UH_SLOTS))
    clock[unsafe_offset=0] = oa(block[unsafe_offset=0], block[unsafe_offset=times_at + at])
    um_load_three[W](plan, tape, clock, 1, states.unsafe_offset((g * sh(h, SH_TIMES) + at) * wide), wide, block.unsafe_offset(sh(h, SH_ARGS)))
    um_forward[W](plan, tape)
    var answer = um_ref[W](plan, tape, um_header[W](plan, UH_OUT))
    var row = seen.unsafe_offset(t * sh(h, SH_SEEN))
    for e in range(um_header[W](plan, UH_OUTN)):  # a time's values and their slopes
        row[unsafe_offset=e] = answer[unsafe_offset=e]


# ---------------------------------------------------------------- the answers


@always_inline
def shoot_gradient_cell[LENGTH: Bool, W: DType](h: PI, states: WPtr[W], seen: WPtr[W], values: WPtr[W], y: WPtr[W], w: WPtr[W], a: Int) -> Scalar[W]:
    """Word a of jac^T fun, or (LENGTH) the length of jac's column a, over the rows that hold something of it, in `shoot_column_place`'s order."""
    var acc = oint[W](0)
    for t in range(shoot_column_count(h, a)):  # the column's rows
        var slot = 0
        var e = shoot_column_place(h, a, t, slot)
        var v = om(w[unsafe_offset=e], shoot_row_cell(h, states, seen, e, slot))
        comptime if LENGTH:
            acc = oa(acc, om(v, v))
        else:
            acc = oa(acc, om(v, whole_residual_cell(values[unsafe_offset=e], e, y, w, LSQ_HAS_Y | LSQ_HAS_W)))
    comptime if LENGTH:
        acc = osqrt(acc)
    return acc


@always_inline
def shoot_along_cell[W: DType](h: PI, states: WPtr[W], seen: WPtr[W], w: WPtr[W], v: WPtr[W], e: Int) -> Scalar[W]:
    """Row e of jac times v, a word an unknown: s_k's terms, then q's, then the one of s_(k+1), from +0."""
    var n = sh(h, SH_N)
    var p = sh(h, SH_P)
    var k = 0
    var i = 0
    var row = shoot_place(h, e, k, i)
    var there = shoot_is_seen(h, e)
    var at = row + (sh(h, SH_Q) if there else n) + i * (n + p)
    var own = shoot_state(h, k, 0)
    var acc = oint[W](0)
    for slot in range(0 if own >= 0 else n, n + p):  # the row's words
        var slope = seen[unsafe_offset=at + slot] if there else states[unsafe_offset=at + slot]
        acc = oa(acc, om(slope, v[unsafe_offset=own + slot if slot < n else slot - n]))
    if e >= shoot_data(h):
        acc = os(acc, v[unsafe_offset=shoot_state(h, k + 1, i)])
    return om(w[unsafe_offset=e], acc)


@always_inline
def shoot_answer_cell[WHICH: Int, W: DType](h: PI, x: WPtr[W], y0: WPtr[W], states: WPtr[W], seen: WPtr[W], values: WPtr[W], y: WPtr[W], w: WPtr[W], multipliers: WPtr[W], e: Int) -> Scalar[W]:
    """Word e of answer WHICH (SA_*) at the unknowns x, where the states and the model's words `values` were made."""
    comptime if WHICH == SA_ARGS:
        return x[unsafe_offset=e]
    elif WHICH == SA_STATES:
        var n = sh(h, SH_N)
        var k = e // n
        var place = shoot_state(h, k, e - k * n)
        if place < 0:  # (the first segment of its trajectory)
            return y0[unsafe_offset=(k // sh(h, SH_S)) * n + e - k * n]
        return x[unsafe_offset=place]
    elif WHICH == SA_Y:
        return values[unsafe_offset=e]
    elif WHICH == SA_GAPS:
        return values[unsafe_offset=shoot_data(h) + e]
    elif WHICH == SA_FUN:
        return whole_residual_cell(values[unsafe_offset=e], e, y, w, LSQ_HAS_Y | LSQ_HAS_W)
    elif WHICH == SA_JAC:
        var size = sh(h, SH_X)
        var row = e // size
        return om(w[unsafe_offset=row], shoot_slope_cell(h, states, seen, row, e - row * size))
    elif WHICH == SA_MULTIPLIERS:
        return multipliers[unsafe_offset=e]
    elif WHICH == SA_GRAD:
        return shoot_gradient_cell[False, W](h, states, seen, values, y, w, e)
    elif WHICH == SA_LENGTHS:
        return shoot_gradient_cell[True, W](h, states, seen, values, y, w, e)
    elif WHICH == SA_ALONG:
        return shoot_along_cell(h, states, seen, w, x, e)
    else:
        return x[unsafe_offset=sh(h, SH_X)]
