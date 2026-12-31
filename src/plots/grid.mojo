# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRID AT WHICH A DECISION BOUNDARY IS DRAWN (inspection.decision_boundary_grid): the least and the greatest of X's two columns,
moved out by eps, and the m by m points between them, as numpy.linspace and numpy.meshgrid make them; one body of the host's loops
and of the kernels, over binary64 words (core/d64_words.mojo).

THE BOX. `Extent` of a run of rows, a run a thread, then of a run of extents, until one is left. Least and greatest do not depend on
how the rows are cut, so every column has the same box; a value that is not finite is found on the way and refused.

THE POINTS. Coordinate k of a side is low + k step, step = (high - low) / (m - 1), and the last one is high itself.

LIFETIMES. The rows are the caller's words, read where they lie (a view on the device where a session has them, else one upload); an
answer is written where it stays, or downloaded once. The call waits twice: for the box, which it reads to refuse, and at its end.
The context is the special functions' (core/session_queue.mojo SPECIAL_TABLES_CTX_SLOT), the session's own queue. No state."""
from core.d64_words import D64, D64_INF, D64_ZERO, dadd, ddiv, dfrom_int, dgt, dlt, dmul, dsub, dw
from core.device_lent import answer_land, answer_words, lent_words
from core.fn_entry_kit import fn_lent
from core.host_column import host_items
from core.member_dtypes import MEMBER_F64
from core.neural_context import process_ctx
from core.session_queue import SPECIAL_TABLES_CTX_SLOT, on_session_queue
from core.words_up import TailsP
from max.gpu import block_dim, block_idx, grid_dim, thread_idx

comptime _TPB = 128
comptime _MAX_BLOCKS = 65535
#: the rows, or the extents, one thread folds
comptime _RUN = 64
#: the rows of one task on the host
comptime _PART = 4096
#: the words of an extent
comptime _WORDS = 5


struct Extent(TrivialRegisterPassable):
    """The least and the greatest of the two columns of some rows; `bad` is not 0 where one of their values is not finite."""
    var low0: D64
    var high0: D64
    var low1: D64
    var high1: D64
    var bad: D64

    @always_inline
    def __init__(out self, x: D64, y: D64):
        """One row's."""
        self.low0 = x
        self.high0 = x
        self.low1 = y
        self.high1 = y
        self.bad = D64(1) if (x & D64_INF) == D64_INF or (y & D64_INF) == D64_INF else D64(0)

    @always_inline
    def meet(mut self, low0: D64, high0: D64, low1: D64, high1: D64, bad: D64):
        """Those of more rows taken in."""
        self.low0 = low0 if dlt(low0, self.low0) else self.low0
        self.high0 = high0 if dgt(high0, self.high0) else self.high0
        self.low1 = low1 if dlt(low1, self.low1) else self.low1
        self.high1 = high1 if dgt(high1, self.high1) else self.high1
        self.bad |= bad

    @always_inline
    def meet_row(mut self, x: D64, y: D64):
        var row = Extent(x, y)
        self.meet(row.low0, row.high0, row.low1, row.high1, row.bad)


@always_inline
def side_point(low: D64, high: D64, step: D64, k: Int, m: Int) -> D64:
    """Coordinate k of a side of m points."""
    return high if k == m - 1 else dadd(dmul(dfrom_int(k), step), low)


@always_inline
def _put(held: TailsP, at: Int, e: Extent):
    held[unsafe_offset=_WORDS * at] = e.low0
    held[unsafe_offset=_WORDS * at + 1] = e.high0
    held[unsafe_offset=_WORDS * at + 2] = e.low1
    held[unsafe_offset=_WORDS * at + 3] = e.high1
    held[unsafe_offset=_WORDS * at + 4] = e.bad


def k_extent_rows(x: TailsP, held: TailsP, n: Int64):
    """A run of rows a thread: extent i of the first level."""
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i * _RUN < Int(n):
        var e = Extent(x[unsafe_offset=2 * i * _RUN], x[unsafe_offset=2 * i * _RUN + 1])
        for r in range(i * _RUN + 1, min((i + 1) * _RUN, Int(n))):
            e.meet_row(x[unsafe_offset=2 * r], x[unsafe_offset=2 * r + 1])
        _put(held, i, e)
        i += stride


def k_extent_join(held: TailsP, first: Int64, count: Int64):
    """A run of the `count` extents that begin at `first` a thread: extent i of the next level, which begins behind them."""
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i * _RUN < Int(count):
        var at = _WORDS * (Int(first) + i * _RUN)
        var e = Extent(held[unsafe_offset=at], held[unsafe_offset=at + 2])
        for _ in range(i * _RUN, min((i + 1) * _RUN, Int(count))):
            e.meet(held[unsafe_offset=at], held[unsafe_offset=at + 1], held[unsafe_offset=at + 2], held[unsafe_offset=at + 3],
                   held[unsafe_offset=at + 4])
            at += _WORDS
        _put(held, Int(first) + Int(count) + i, e)
        i += stride


def k_grid_points(xx0: TailsP, xx1: TailsP, points: TailsP, low0: D64, high0: D64, step0: D64, low1: D64, high1: D64, step1: D64,
                  m: Int64):
    """A point a thread, grid-stride."""
    var side = Int(m)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < side * side:
        var x = side_point(low0, high0, step0, i % side, side)
        var y = side_point(low1, high1, step1, i // side, side)
        xx0[unsafe_offset=i] = x
        xx1[unsafe_offset=i] = y
        points[unsafe_offset=2 * i] = x
        points[unsafe_offset=2 * i + 1] = y
        i += stride


@always_inline
def _blocks(threads: Int) -> Int:
    return max(1, min(_MAX_BLOCKS, (threads + _TPB - 1) // _TPB))


def _moved_out(e: Extent, eps: Float64) raises -> Extent:
    """The box moved out by eps on every side; refused where a row is not finite."""
    if e.bad != D64_ZERO:
        raise Error("ValueError: Input X contains NaN or infinity.")
    var out = Extent(dsub(e.low0, dw(eps)), dsub(e.low1, dw(eps)))
    out.high0 = dadd(e.high0, dw(eps))
    out.high1 = dadd(e.high1, dw(eps))
    return out


def grid_points[DEVICE: Bool](x: Int, x_there: Bool, n: Int, eps: Float64, m: Int, xx0: Int, xx1: Int, points: Int, there: Bool) raises:
    """The m by m grid over the n rows of two float64 at `x`: the coordinates into `xx0` and `xx1`, (m, m), and the points into
    `points`, (m m, 2). `_there`, `there`: the addresses are device memory."""
    if n < 1:
        raise Error("ValueError: mojolearn: X has no points")
    comptime if DEVICE:
        comptime assert on_session_queue(SPECIAL_TABLES_CTX_SLOT), "a lent array is read on the session's queue"
        var ctx = process_ctx[SPECIAL_TABLES_CTX_SLOT]()
        var rows = lent_words[DType.uint64](ctx, x, 2 * n, x_there)
        var count = (n + _RUN - 1) // _RUN
        var whole = count
        var level = count
        while level > 1:  # small-loop(the levels: at most ten)
            level = (level + _RUN - 1) // _RUN
            whole += level
        var held = ctx.enqueue_create_buffer[DType.uint64](_WORDS * whole)
        var from_ = rows.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        var held_at = held.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        ctx.enqueue_function[k_extent_rows](from_, held_at, Int64(n), grid_dim=_blocks(count), block_dim=_TPB)
        var first = 0
        while count > 1:  # driver-loop: over the levels
            ctx.enqueue_function[k_extent_join](held_at, Int64(first), Int64(count), grid_dim=_blocks((count + _RUN - 1) // _RUN),
                                                block_dim=_TPB)
            first += count
            count = (count + _RUN - 1) // _RUN
        var home = List[D64](length=_WORDS, fill=D64_ZERO)
        var last = held.create_sub_buffer[DType.uint64](_WORDS * first, _WORDS)
        ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=last)
        ctx.synchronize()
        _ = last^  # read by the copy above
        _ = held^  # written and read by the launches above
        _ = rows^
        var e = Extent(home[0], home[2])
        e.meet(home[0], home[1], home[2], home[3], home[4])
        var box = _moved_out(e, eps)
        var a = answer_words[DType.uint64](ctx, xx0, m * m, there)
        var b = answer_words[DType.uint64](ctx, xx1, m * m, there)
        var c = answer_words[DType.uint64](ctx, points, 2 * m * m, there)
        var a_at = a.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        var b_at = b.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        var c_at = c.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        ctx.enqueue_function[k_grid_points](
            a_at, b_at, c_at, box.low0, box.high0, ddiv(dsub(box.high0, box.low0), dfrom_int(m - 1)), box.low1, box.high1,
            ddiv(dsub(box.high1, box.low1), dfrom_int(m - 1)), Int64(m), grid_dim=_blocks(m * m), block_dim=_TPB,
        )
        answer_land(ctx, a, xx0, m * m, there, MEMBER_F64)
        answer_land(ctx, b, xx1, m * m, there, MEMBER_F64)
        answer_land(ctx, c, points, 2 * m * m, there, MEMBER_F64)
        ctx.synchronize()
        _ = a^  # written by the launch above
        _ = b^
        _ = c^
    else:
        var rows = fn_lent[DType.uint64](x, 2 * n)
        var parts = (n + _PART - 1) // _PART
        var extents = List[Extent](length=parts, fill=Extent(rows[0], rows[1]))

        def fold(t: Int) {mut extents, imm rows, imm n}:
            var e = Extent(rows[2 * t * _PART], rows[2 * t * _PART + 1])
            for r in range(t * _PART + 1, min((t + 1) * _PART, n)):  # this part's rows
                e.meet_row(rows[2 * r], rows[2 * r + 1])
            extents[t] = e

        host_items(fold, parts, 8 * n)
        var all = extents[0]
        for t in range(1, parts):  # small-loop(an extent a part of 4096 rows)
            all.meet(extents[t].low0, extents[t].high0, extents[t].low1, extents[t].high1, extents[t].bad)
        var box = _moved_out(all, eps)
        var step0 = ddiv(dsub(box.high0, box.low0), dfrom_int(m - 1))
        var step1 = ddiv(dsub(box.high1, box.low1), dfrom_int(m - 1))
        var a = fn_lent[DType.uint64](xx0, m * m)
        var b = fn_lent[DType.uint64](xx1, m * m)
        var c = fn_lent[DType.uint64](points, 2 * m * m)

        def row(i: Int) {imm a, imm b, imm c, imm box, imm step0, imm step1, imm m}:
            var y_here = side_point(box.low1, box.high1, step1, i, m)
            for j in range(m):  # row i
                var x_here = side_point(box.low0, box.high0, step0, j, m)
                a[i * m + j] = x_here
                b[i * m + j] = y_here
                c[2 * (i * m + j)] = x_here
                c[2 * (i * m + j) + 1] = y_here

        host_items(row, m, 8 * m * m)
