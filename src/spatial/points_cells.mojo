# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MINKOWSKI DISTANCE OF BROADCAST POINTS, ONE BODY FOR BOTH COLUMNS (lane w807, 2026-12-23): what
scipy.spatial's `minkowski_distance_p`, `minkowski_distance` and `Rectangle`'s distances to points compute
(scipy/spatial/_kdtree.py), for spatial/points_fn_entry.mojo.

Until this lane the entry computed them in float64 on the host's cores whatever the library, and a GPU library said so in
a notice. They are one independent fold a pair of points: a GPU column now runs a thread a pair, the CPU column the same
item over its cores. A number is its float64 word and every operation core/d64_words.mojo's (the correctly rounded
IEEE-754 result of the one operation on every processor, no product fused into a sum; the power is `dpow`, one function
statement for statement on the host and in a kernel), in the coordinates' order: the same words on every column.

THE FORMS (compile-time: a kernel holds one formula, AGENTS.md part 6).
  FORM 0  a point of x against a point of y: |y - x| a coordinate
  FORM 1  a point of x against a box (ys: its lows, then its highs): max(0, max(low - x, x - high)), the nearest it comes
  FORM 2  the same, the farthest: max(high - x, x - low)
  MODE 0  p infinite: the greatest; 1: the sum; 2: the sum of squares (root: its square root); 3: the sum of p-th powers
          (root: its 1/p-th power, 1/p made once by the caller)
A NaN coordinate gives NaN, as NumPy's maximum and sum do.

ALSO HERE, moved to the library's column the same way: `directed_hausdorff`'s rows, blocks and last step
(`hausdorff_fold`) and `geometric_slerp`'s points (`slerp_fold`); their notes stand at their cells.

THE PLAN, int32 words the caller makes once: the broadcast shape (rank words; the last is the number of coordinates for
FORM 0 and the box's own number of them for the others, where its highs begin), then the step of x along each axis and
the step of y (0 where an array has one value for the whole axis). No state."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer
from core.atan_d64 import datan2_words
from core.cast_in import f32_to_f64_bits, f64_to_f32_bits
from core.d64_words import (
    D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, dcanon, ddiv, deq, dfrom_int, dgt, disnan, dle, dlt, dmax, dmul, dpow, dsqrt, dsub, dw,
)
from core.device_lent import answer_land, answer_words, lent_words
from core.fn_entry_kit import fn_lent
from core.host_column import host_items
from core.member_dtypes import MEMBER_F64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.neural_context import process_ctx
from core.session_queue import DISTANCE_CTX_SLOT  # (one device context a family and mode)
from core.special_elem_d64 import sx_sincos
from core.transfer import transfer_download_list, transfer_upload_list

comptime POINTS_PAIR = 0
comptime POINTS_BOX_NEAR = 1
comptime POINTS_BOX_FAR = 2
comptime POINTS_GREATEST = 0
comptime POINTS_SUM = 1
comptime POINTS_SQUARES = 2
comptime POINTS_POWERS = 3
comptime _TPB = 256
comptime _U64P = MutPointer[UInt64, MutAnyOrigin]
comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _HostU64 = MutPointer[UInt64, MutUntrackedOrigin]


@always_inline
def _greater(a: UInt64, b: UInt64) -> UInt64:
    """NumPy's maximum: the greater, a NaN when either is one."""
    if disnan(a) or disnan(b):
        return D64_NAN
    return dmax(a, b)


@always_inline
def points_item[op: Origin, ox: Origin, oy: Origin, //, FORM: Int, MODE: Int](
    i: Int, rank: Int, d: Int, p: UInt64, inverse: UInt64, root: Bool, plan: Pointer[Int32, op],
    xs: Pointer[UInt64, ox], ys: Pointer[UInt64, oy],
) -> UInt64:
    """Pair i of the broadcast (row-major over the axes but the last): its fold over the d coordinates (module note)."""
    var left = i
    var atx = 0
    var aty = 0
    for back in range(rank - 1):  # the axes but the last, the last of them first (at most 7)
        var k = rank - 2 - back
        var extent = Int(plan[unsafe_offset=k])
        var at = left % extent
        left //= extent
        atx += at * Int(plan[unsafe_offset=rank + k])
        aty += at * Int(plan[unsafe_offset=2 * rank + k])
    var stepx = Int(plan[unsafe_offset=2 * rank - 1])
    var stepy = Int(plan[unsafe_offset=3 * rank - 1])
    var total = D64_ZERO
    for k in range(d):  # the coordinates, in order
        var x = xs[unsafe_offset=atx + k * stepx]
        var gap = D64_ZERO
        comptime if FORM == POINTS_PAIR:
            gap = dabs(dsub(ys[unsafe_offset=aty + k * stepy], x))
        elif FORM == POINTS_BOX_NEAR:
            gap = dabs(_greater(D64_ZERO, _greater(dsub(ys[unsafe_offset=k * stepy], x), dsub(x, ys[unsafe_offset=Int(plan[unsafe_offset=rank - 1]) + k * stepy]))))
        else:
            gap = dabs(_greater(dsub(ys[unsafe_offset=Int(plan[unsafe_offset=rank - 1]) + k * stepy], x), dsub(x, ys[unsafe_offset=k * stepy])))
        comptime if MODE == POINTS_GREATEST:
            if dgt(gap, total) or disnan(gap):
                total = gap
        elif MODE == POINTS_SUM:
            total = dadd(total, gap)
        elif MODE == POINTS_SQUARES:
            total = dadd(total, dmul(gap, gap))
        else:
            total = dadd(total, dpow(gap, p))
    if root:
        comptime if MODE == POINTS_SQUARES:
            total = dsqrt(total)
        elif MODE == POINTS_POWERS:
            total = dpow(total, inverse)
    return dcanon(total)


def points_kernel[FORM: Int, MODE: Int](
    count: Int64, rank: Int32, d: Int32, p: UInt64, inverse: UInt64, root: Int32, plan: _I32P, xs: _U64P, ys: _U64P,
    dst: _U64P,
):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(count):
        dst[unsafe_offset=i] = points_item[FORM, MODE](i, Int(rank), Int(d), p, inverse, root != 0, plan, xs, ys)


#: which of a run's words are device memory (lane w891; core/device_lent.mojo): the first array, the second, the answer
comptime POINTS_X_LENT = 1
comptime POINTS_Y_LENT = 2
comptime POINTS_ANSWER_STAYS = 4


def _points_run[FORM: Int, MODE: Int](
    count: Int, rank: Int, d: Int, p: UInt64, inverse: UInt64, root: Bool, plan: List[Int32], x: Int, nx: Int, y: Int,
    ny: Int, dst: Int, lent: Int,
) raises:
    """The `count` folds into the float64 words at `dst`: x and y are the addresses of nx and ny float64 words. `lent`: the
    POINTS_* words that are device memory (0 on the CPU column)."""
    if count <= 0:
        return
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var ctx = process_ctx[DISTANCE_CTX_SLOT]()
        var stays = (lent & POINTS_ANSWER_STAYS) != 0
        var dx = lent_words[DType.uint64](ctx, x, nx, (lent & POINTS_X_LENT) != 0)
        var dy = lent_words[DType.uint64](ctx, y, ny, (lent & POINTS_Y_LENT) != 0)
        var dplan = transfer_upload_list[DType.int32](ctx, plan, len(plan), len(plan))
        var found = answer_words[DType.uint64](ctx, dst, count, stays)
        ctx.enqueue_function[points_kernel[FORM, MODE]](
            Int64(count), Int32(rank), Int32(d), p, inverse, Int32(1) if root else Int32(0), dplan.unsafe_ptr(),
            dx.unsafe_ptr(), dy.unsafe_ptr(), found.unsafe_ptr(), grid_dim=(count + _TPB - 1) // _TPB, block_dim=_TPB)
        answer_land(ctx, found, dst, count, stays, MEMBER_F64)
        ctx.synchronize()
        _ = dx^  # read by the launch: named after the wait (AGENTS.md part 6)
        _ = dy^
        _ = dplan^
        _ = found^
    else:
        var pp = plan.unsafe_ptr()
        var px = _HostU64(unsafe_from_address=x)
        var py = _HostU64(unsafe_from_address=y)
        var pd = _HostU64(unsafe_from_address=dst)

        def one(i: Int) {imm pp, imm px, imm py, imm pd, imm rank, imm d, imm p, imm inverse, imm root}:
            pd[unsafe_offset=i] = points_item[FORM, MODE](i, rank, d, p, inverse, root, pp, px, py)

        host_items(one, count, count * max(d, 1) * 4)


def _points_by_mode[FORM: Int](
    mode: Int, count: Int, rank: Int, d: Int, p: UInt64, inverse: UInt64, root: Bool, plan: List[Int32], x: Int, nx: Int,
    y: Int, ny: Int, dst: Int, lent: Int,
) raises:
    if mode == POINTS_GREATEST:
        _points_run[FORM, POINTS_GREATEST](count, rank, d, p, inverse, root, plan, x, nx, y, ny, dst, lent)
    elif mode == POINTS_SUM:
        _points_run[FORM, POINTS_SUM](count, rank, d, p, inverse, root, plan, x, nx, y, ny, dst, lent)
    elif mode == POINTS_SQUARES:
        _points_run[FORM, POINTS_SQUARES](count, rank, d, p, inverse, root, plan, x, nx, y, ny, dst, lent)
    else:
        _points_run[FORM, POINTS_POWERS](count, rank, d, p, inverse, root, plan, x, nx, y, ny, dst, lent)


def points_fold(
    form: Int, mode: Int, count: Int, rank: Int, d: Int, p: UInt64, inverse: UInt64, root: Bool, plan: List[Int32],
    x: Int, nx: Int, y: Int, ny: Int, dst: Int, lent: Int,
) raises:
    """`count` Minkowski folds of form `form` and mode `mode` (module note) on this library's column: x and y are the
    addresses of nx and ny float64 words, `dst` that of the `count` answers, `lent` which of them are device memory
    (POINTS_*). One launch (a GPU column) or one pass over the host's cores; the form and the mode are chosen here, once a
    call."""
    if form == POINTS_PAIR:
        _points_by_mode[POINTS_PAIR](mode, count, rank, d, p, inverse, root, plan, x, nx, y, ny, dst, lent)
    elif form == POINTS_BOX_NEAR:
        _points_by_mode[POINTS_BOX_NEAR](mode, count, rank, d, p, inverse, root, plan, x, nx, y, ny, dst, lent)
    else:
        _points_by_mode[POINTS_BOX_FAR](mode, count, rank, d, p, inverse, root, plan, x, nx, y, ny, dst, lent)


# ---------------------------------------------------------------- the directed Hausdorff distance
# scipy.spatial.distance.directed_hausdorff: the row of u farthest from its nearest row of v. Three steps, each the same
# item on both columns: a row of u (its nearest row of v, the lowest on a tie), a block of HAUSDORFF_BLOCK rows (the
# farthest of them, the lowest on a tie), then the blocks. SciPy's early break and its shuffle change the order the pairs
# are read in, not this answer.

comptime HAUSDORFF_BLOCK = 1024


@always_inline
def hausdorff_row[ou: Origin, ov: Origin, on: MutOrigin, ow: MutOrigin, //](
    i: Int, m: Int, d: Int, u: Pointer[UInt64, ou], v: Pointer[UInt64, ov], nearest: MutPointer[UInt64, on],
    which: MutPointer[Int32, ow],
):
    """Row i of u: the square of its distance to its nearest row of v, and that row."""
    var least = D64_ZERO
    var at = 0
    for j in range(m):  # the rows of v
        var total = D64_ZERO
        for k in range(d):
            var gap = dsub(u[unsafe_offset=i * d + k], v[unsafe_offset=j * d + k])
            total = dadd(total, dmul(gap, gap))
        if j == 0 or dlt(total, least):
            least = total
            at = j
    nearest[unsafe_offset=i] = least
    which[unsafe_offset=i] = Int32(at)


@always_inline
def hausdorff_part[on: Origin, ob: MutOrigin, //](
    b: Int, n: Int, nearest: Pointer[UInt64, on], best: MutPointer[Int32, ob]
):
    """Block b of u's rows: the one farthest from its nearest row of v."""
    var far = b * HAUSDORFF_BLOCK
    for i in range(far + 1, min(n, (b + 1) * HAUSDORFF_BLOCK)):  # the block's rows
        if dgt(nearest[unsafe_offset=i], nearest[unsafe_offset=far]):
            far = i
    best[unsafe_offset=b] = Int32(far)


@always_inline
def hausdorff_last[on: Origin, ow: Origin, ob: MutOrigin, oa: MutOrigin, //](
    blocks: Int, nearest: Pointer[UInt64, on], which: Pointer[Int32, ow], best: MutPointer[Int32, ob],
    answer: MutPointer[UInt64, oa],
):
    """The blocks' rows: the farthest of all. `answer`: the square of its distance; best[blocks], best[blocks + 1]: the
    row of u and its nearest row of v."""
    var far = Int(best[unsafe_offset=0])
    for b in range(1, blocks):  # the blocks, in order
        var other = Int(best[unsafe_offset=b])
        if dgt(nearest[unsafe_offset=other], nearest[unsafe_offset=far]):
            far = other
    answer[unsafe_offset=0] = dcanon(nearest[unsafe_offset=far])
    best[unsafe_offset=blocks] = Int32(far)
    best[unsafe_offset=blocks + 1] = which[unsafe_offset=far]


def hausdorff_row_kernel(n: Int64, m: Int64, d: Int32, u: _U64P, v: _U64P, nearest: _U64P, which: _I32P):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        hausdorff_row(i, Int(m), Int(d), u, v, nearest, which)


def hausdorff_part_kernel(blocks: Int64, n: Int64, nearest: _U64P, best: _I32P):
    var b = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if b < Int(blocks):
        hausdorff_part(b, Int(n), nearest, best)


def hausdorff_last_kernel(blocks: Int64, nearest: _U64P, which: _I32P, best: _I32P, answer: _U64P):
    if Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x) == 0:
        hausdorff_last(Int(blocks), nearest, which, best, answer)


def hausdorff_fold(n: Int, m: Int, d: Int, u: Int, v: Int, lent: Int, mut rows: List[Int32]) raises -> UInt64:
    """The directed Hausdorff distance of the n rows at `u` to the m rows at `v` (float64 words, d a row), squared, as
    its word; `rows`: the row of u and the row of v it is between; `lent`: POINTS_X_LENT for u, POINTS_Y_LENT for v. On this
    library's column."""
    var blocks = (n + HAUSDORFF_BLOCK - 1) // HAUSDORFF_BLOCK
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var ctx = process_ctx[DISTANCE_CTX_SLOT]()
        var du = lent_words[DType.uint64](ctx, u, n * d, (lent & POINTS_X_LENT) != 0)
        var dv = lent_words[DType.uint64](ctx, v, m * d, (lent & POINTS_Y_LENT) != 0)
        var nearest = ctx.enqueue_create_buffer[DType.uint64](n)
        var which = ctx.enqueue_create_buffer[DType.int32](n)
        var best = ctx.enqueue_create_buffer[DType.int32](blocks + 2)
        var answer = ctx.enqueue_create_buffer[DType.uint64](1)
        ctx.enqueue_function[hausdorff_row_kernel](
            Int64(n), Int64(m), Int32(d), du.unsafe_ptr(), dv.unsafe_ptr(), nearest.unsafe_ptr(), which.unsafe_ptr(),
            grid_dim=(n + _TPB - 1) // _TPB, block_dim=_TPB)
        ctx.enqueue_function[hausdorff_part_kernel](
            Int64(blocks), Int64(n), nearest.unsafe_ptr(), best.unsafe_ptr(), grid_dim=(blocks + _TPB - 1) // _TPB,
            block_dim=_TPB)
        ctx.enqueue_function[hausdorff_last_kernel](
            Int64(blocks), nearest.unsafe_ptr(), which.unsafe_ptr(), best.unsafe_ptr(), answer.unsafe_ptr(), grid_dim=1,
            block_dim=_TPB)
        var found = transfer_download_list[DType.int32](ctx, best, blocks + 2)  # (waits)
        var square = transfer_download_list[DType.uint64](ctx, answer, 1)
        _ = du^  # read by the launches: named after the wait (AGENTS.md part 6)
        _ = dv^
        _ = nearest^
        _ = which^
        rows = [found[blocks], found[blocks + 1]]
        return square[0]
    else:
        var nearest = List[UInt64](length=n, fill=UInt64(0))
        var which = List[Int32](length=n, fill=Int32(0))
        var best = List[Int32](length=blocks + 2, fill=Int32(0))
        var answer: List[UInt64] = [UInt64(0)]
        var pu = _HostU64(unsafe_from_address=u)
        var pv = _HostU64(unsafe_from_address=v)
        var pn = nearest.unsafe_ptr()
        var pw = which.unsafe_ptr()
        var pb = best.unsafe_ptr()

        def row(i: Int) {imm pu, imm pv, imm pn, imm pw, imm m, imm d}:
            hausdorff_row(i, m, d, pu, pv, pn, pw)

        host_items(row, n, n * m * d)

        def part(b: Int) {imm pn, imm pb, imm n}:
            hausdorff_part(b, n, pn, pb)

        host_items(part, blocks, n)
        hausdorff_last(blocks, pn, pw, pb, answer.unsafe_ptr())
        _ = len(nearest)  # (the lists are read and written through their addresses until here)
        _ = len(which)
        rows = [best[blocks], best[blocks + 1]]
        return answer[0]


# ---------------------------------------------------------------- the points of an arc
# scipy.spatial.geometric_slerp: point i of the arc is first cos(t_i angle) + across sin(t_i angle) / size, of two unit
# directions made once from the arc's ends (`arc_ends`: a loop over one point's coordinates, not over data). One item a
# point on both columns.
#
# THE ARC'S WORDS (`ArcEnds`): the start (d), the end (d), the two directions first and across (d each), then what
# `arc_ends` says of them: ARC_* marks as a whole number, the arc's angle, the size of `across`. Ends that lie on the device
# are read there and the directions stay there; of the ends themselves nothing comes home but those three words. Ends the host
# has are worked out by the same body on the host.

comptime ARC_SAME = UInt64(1)  # the two ends are one point
comptime ARC_OFF = UInt64(2)  # an end is not on the unit sphere
comptime ARC_ANTIPODES = UInt64(4)  # they are opposite, within the tolerance
comptime _ARC_TOLD = 3
comptime _ONE_E_MINUS_9 = dw(1e-9)
comptime _TWO_POW_MINUS_24 = dw(5.9604644775390625e-08)


@always_inline
def _arc_dot[ow: MutOrigin, //](d: Int, w: MutPointer[UInt64, ow], u: Int, v: Int) -> UInt64:
    var total = D64_ZERO
    for k in range(d):  # one point's coordinates
        total = dadd(total, dmul(w[unsafe_offset=u + k], w[unsafe_offset=v + k]))
    return total


@always_inline
def _arc_less[ow: MutOrigin, //](d: Int, w: MutPointer[UInt64, ow], v: Int, q: Int):
    """The d words at v without their part along the unit vector at q, taken away twice."""
    for _ in range(2):
        var along = _arc_dot(d, w, v, q)
        for k in range(d):  # one point's coordinates
            w[unsafe_offset=v + k] = dsub(w[unsafe_offset=v + k], dmul(along, w[unsafe_offset=q + k]))


@always_inline
def _on_sphere[ow: MutOrigin, //](d: Int, w: MutPointer[UInt64, ow], v: Int, norm: UInt64) -> Bool:
    """Whether a point of length `norm` is taken for one of the unit sphere: SciPy's test, 1e-9 of 1; and of a point whose
    coordinates are all float32 numbers the distance that rounding alone leaves (audit w1097a: SciPy converts to float64
    first and then refuses nearly every unit vector that was normalized in float32, which is every one a session has). In
    float32, u = 2^-24, the sum of d squares, its root and a division are each right to a factor (1 +- u) a step: the length
    is within (d / 2 + 2) u of 1, and twice that is taken. Only a point past SciPy's test is looked at."""
    var off = dabs(dsub(norm, D64_ONE))
    if dle(off, _ONE_E_MINUS_9):
        return True
    for k in range(d):  # one point's coordinates
        if f32_to_f64_bits(UInt64(f64_to_f32_bits(w[unsafe_offset=v + k]))) != w[unsafe_offset=v + k]:
            return False
    return dle(off, dmul(dfrom_int(d + 4), _TWO_POW_MINUS_24))


@always_inline
def arc_ends[ow: MutOrigin, //](d: Int, tol: UInt64, w: MutPointer[UInt64, ow]):
    """The arc's directions and its three words of the two ends in `w` (THE ARC'S WORDS)."""
    var first = 2 * d
    var across = 3 * d
    var told = 4 * d
    var same = True
    for k in range(d):  # one point's coordinates
        same = same and deq(w[unsafe_offset=k], w[unsafe_offset=d + k])
        w[unsafe_offset=first + k] = w[unsafe_offset=k]
        w[unsafe_offset=across + k] = D64_ZERO
    w[unsafe_offset=told] = ARC_SAME
    w[unsafe_offset=told + 1] = D64_ZERO
    w[unsafe_offset=told + 2] = D64_ONE
    if same:  # (the point itself for every t: no angle is read)
        return
    var n1 = dsqrt(_arc_dot(d, w, 0, 0))
    var n2 = dsqrt(_arc_dot(d, w, d, d))
    if not (_on_sphere(d, w, 0, n1) and _on_sphere(d, w, d, n2)):
        w[unsafe_offset=told] = ARC_OFF
        return
    var gap = D64_ZERO
    for k in range(d):  # one point's coordinates
        var between = dsub(w[unsafe_offset=k], w[unsafe_offset=d + k])
        gap = dadd(gap, dmul(between, between))
    var opposite = dle(dabs(dsub(dsqrt(gap), D64_TWO)), tol)
    w[unsafe_offset=told] = ARC_ANTIPODES if opposite else UInt64(0)
    for k in range(d):  # one point's coordinates
        w[unsafe_offset=first + k] = ddiv(w[unsafe_offset=k], n1)
        w[unsafe_offset=across + k] = w[unsafe_offset=d + k]
    _arc_less(d, w, across, first)
    var size = dsqrt(_arc_dot(d, w, across, across))
    # the angle from the end's parts along the start and across it
    w[unsafe_offset=told + 1] = datan2_words(dmul(n1, size), _arc_dot(d, w, 0, d))
    if deq(size, D64_ZERO):
        # opposite points: the path goes by the axis on which the start is smallest
        var axis = 0
        for k in range(d):  # one point's coordinates
            if dlt(dabs(w[unsafe_offset=first + k]), dabs(w[unsafe_offset=first + axis])):
                axis = k
        for k in range(d):  # one point's coordinates
            w[unsafe_offset=across + k] = D64_ONE if k == axis else D64_ZERO
        _arc_less(d, w, across, first)
        size = dsqrt(_arc_dot(d, w, across, across))
    w[unsafe_offset=told + 2] = size


def arc_kernel(d: Int32, tol: UInt64, w: _U64P):
    """One thread: an arc has one pair of ends."""
    if Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x) == 0:
        arc_ends(Int(d), tol, w)


struct ArcEnds(Movable):
    """The words of one arc, on the device where an end lies there, else on the host, and the three `arc_ends` tells."""
    var d: Int
    var words: List[UInt64]
    var there: List[DeviceBuffer[DType.uint64]]  # one, where an end lies on the device
    var marks: UInt64
    var angle: UInt64
    var size: UInt64

    def __init__(out self, d: Int, tol: UInt64, start: Int, start_there: Bool, end: Int, end_there: Bool) raises:
        """The ends' d words at the addresses `start` and `end`. Waits where one lies on the device."""
        self.d = d
        self.words = List[UInt64]()
        self.there = List[DeviceBuffer[DType.uint64]]()
        var told: List[UInt64]
        if start_there or end_there:
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
            else:
                var ctx = process_ctx[DISTANCE_CTX_SLOT]()
                var w = ctx.enqueue_create_buffer[DType.uint64](4 * d + _ARC_TOLD)
                var one = lent_words[DType.uint64](ctx, start, d, start_there)
                var other = lent_words[DType.uint64](ctx, end, d, end_there)
                var one_place = w.create_sub_buffer[DType.uint64](0, d)
                var other_place = w.create_sub_buffer[DType.uint64](d, d)
                ctx.enqueue_copy(dst_buf=one_place, src_buf=one)
                ctx.enqueue_copy(dst_buf=other_place, src_buf=other)
                ctx.enqueue_function[arc_kernel](Int32(d), tol, w.unsafe_ptr(), grid_dim=1, block_dim=1)
                var part = w.create_sub_buffer[DType.uint64](4 * d, _ARC_TOLD)
                told = transfer_download_list[DType.uint64](ctx, part, _ARC_TOLD)
                _ = one^  # read by the copies the wait above ended
                _ = other^
                _ = one_place^
                _ = other_place^
                _ = part^
                self.there.append(w^)
        else:
            self.words.extend(fn_lent[DType.uint64](start, d))
            self.words.extend(fn_lent[DType.uint64](end, d))
            self.words.resize(4 * d + _ARC_TOLD, UInt64(0))
            arc_ends(d, tol, self.words.unsafe_ptr())
            told = [self.words[4 * d], self.words[4 * d + 1], self.words[4 * d + 2]]
        self.marks = told[0]
        self.angle = told[1]
        self.size = told[2]


@always_inline
def slerp_item[ot: Origin, ow: Origin, od: MutOrigin, //](
    i: Int, d: Int, angle: UInt64, size: UInt64, still: Bool, t: Pointer[UInt64, ot], w: Pointer[UInt64, ow],
    dst: MutPointer[UInt64, od],
):
    """Point i of the arc whose words are `w`; `still`: the arc's two ends are one point, which is every point of it whatever
    t says."""
    if still:
        for k in range(d):  # the point's coordinates
            dst[unsafe_offset=i * d + k] = w[unsafe_offset=2 * d + k]
        return
    var both = sx_sincos(dmul(t[unsafe_offset=i], angle))
    var s = ddiv(both[0], size)
    var c = both[1]
    for k in range(d):  # the point's coordinates
        dst[unsafe_offset=i * d + k] = dcanon(dadd(dmul(w[unsafe_offset=2 * d + k], c), dmul(w[unsafe_offset=3 * d + k], s)))


def slerp_kernel(count: Int64, d: Int32, angle: UInt64, size: UInt64, still: Int32, t: _U64P, w: _U64P, dst: _U64P):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(count):
        slerp_item(i, Int(d), angle, size, still != 0, t, w, dst)


def slerp_fold(count: Int, arc: ArcEnds, t: Int, t_there: Bool, dst: Int, dst_there: Bool) raises:
    """`count` points of an arc (d float64 words each) to the address `dst`: `t` is the address of the count parts of the
    angle; `_there`: the address is device memory. On this library's column."""
    if count <= 0:
        return
    var d = arc.d
    var still = arc.marks == ARC_SAME
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var ctx = process_ctx[DISTANCE_CTX_SLOT]()
        var dt = lent_words[DType.uint64](ctx, t, count, t_there)
        var words: DeviceBuffer[DType.uint64]
        if len(arc.there) > 0:
            words = arc.there[0].create_sub_buffer[DType.uint64](0, 4 * d + _ARC_TOLD)  # a view: `arc` owns them
        else:
            words = transfer_upload_list[DType.uint64](ctx, arc.words, len(arc.words), len(arc.words))
        var found = answer_words[DType.uint64](ctx, dst, count * d, dst_there)
        ctx.enqueue_function[slerp_kernel](
            Int64(count), Int32(d), arc.angle, arc.size, Int32(1) if still else Int32(0), dt.unsafe_ptr(), words.unsafe_ptr(),
            found.unsafe_ptr(), grid_dim=(count + _TPB - 1) // _TPB, block_dim=_TPB)
        answer_land(ctx, found, dst, count * d, dst_there, MEMBER_F64)
        ctx.synchronize()
        _ = dt^  # read by the launch: named after the wait (AGENTS.md part 6)
        _ = words^
        _ = found^
    else:
        var pt = _HostU64(unsafe_from_address=t)
        var pw = arc.words.unsafe_ptr()
        var pd = _HostU64(unsafe_from_address=dst)
        var angle = arc.angle
        var size = arc.size

        def one(i: Int) {imm pt, imm pw, imm pd, imm d, imm angle, imm size, imm still}:
            slerp_item(i, d, angle, size, still, pt, pw, pd)

        host_items(one, count, count * d * 16)
