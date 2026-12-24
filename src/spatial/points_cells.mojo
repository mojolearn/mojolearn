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

THE PLAN, int32 words the caller makes once: the broadcast shape (rank words; the last is the number of coordinates for
FORM 0 and the box's own number of them for the others, where its highs begin), then the step of x along each axis and
the step of y (0 where an array has one value for the whole axis). No state."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.d64_words import (
    D64_NAN, D64_ZERO, dabs, dadd, dcanon, dgt, disnan, dmax, dmul, dpow, dsqrt, dsub,
)
from core.host_column import host_items
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.neural_context import process_ctx
from core.transfer import transfer_upload_list

comptime POINTS_PAIR = 0
comptime POINTS_BOX_NEAR = 1
comptime POINTS_BOX_FAR = 2
comptime POINTS_GREATEST = 0
comptime POINTS_SUM = 1
comptime POINTS_SQUARES = 2
comptime POINTS_POWERS = 3
comptime _TPB = 256
#: the distance table's own context (spatial/distance_fn_entry.mojo: one device context a family and mode)
comptime _CTX_NAME = "MojolearnDistanceContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnDistanceContextFastV1"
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
        var extent = Int(plan[k])
        var at = left % extent
        left //= extent
        atx += at * Int(plan[rank + k])
        aty += at * Int(plan[2 * rank + k])
    var stepx = Int(plan[2 * rank - 1])
    var stepy = Int(plan[3 * rank - 1])
    var total = D64_ZERO
    for k in range(d):  # the coordinates, in order
        var x = xs[atx + k * stepx]
        var gap = D64_ZERO
        comptime if FORM == POINTS_PAIR:
            gap = dabs(dsub(ys[aty + k * stepy], x))
        elif FORM == POINTS_BOX_NEAR:
            gap = dabs(_greater(D64_ZERO, _greater(dsub(ys[k * stepy], x), dsub(x, ys[Int(plan[rank - 1]) + k * stepy]))))
        else:
            gap = dabs(_greater(dsub(ys[Int(plan[rank - 1]) + k * stepy], x), dsub(x, ys[k * stepy])))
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
        dst[i] = points_item[FORM, MODE](i, Int(rank), Int(d), p, inverse, root != 0, plan, xs, ys)


def _words_up(ctx: DeviceContext, address: Int, count: Int) raises -> DeviceBuffer[DType.uint64]:
    """A device copy of the `count` float64 words at `address`."""
    var buf = ctx.enqueue_create_buffer[DType.uint64](max(count, 1))
    if count > 0:
        ctx.enqueue_copy(dst_buf=buf, src_ptr=_U64P(unsafe_from_address=address))
    return buf^


def _points_run[FORM: Int, MODE: Int](
    count: Int, rank: Int, d: Int, p: UInt64, inverse: UInt64, root: Bool, plan: List[Int32], x: Int, nx: Int, y: Int,
    ny: Int, dst: Int,
) raises:
    """The `count` folds into the float64 words at `dst`: x and y are the addresses of nx and ny float64 words."""
    if count <= 0:
        return
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var ctx = process_ctx[_CTX_NAME]()
        var dx = _words_up(ctx, x, nx)
        var dy = _words_up(ctx, y, ny)
        var dplan = transfer_upload_list[DType.int32](ctx, plan, len(plan), len(plan))
        var found = ctx.enqueue_create_buffer[DType.uint64](count)
        ctx.enqueue_function[points_kernel[FORM, MODE]](
            Int64(count), Int32(rank), Int32(d), p, inverse, Int32(1) if root else Int32(0), dplan.unsafe_ptr(),
            dx.unsafe_ptr(), dy.unsafe_ptr(), found.unsafe_ptr(), grid_dim=(count + _TPB - 1) // _TPB, block_dim=_TPB)
        ctx.enqueue_copy(dst_ptr=_U64P(unsafe_from_address=dst), src_buf=found)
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
            pd[i] = points_item[FORM, MODE](i, rank, d, p, inverse, root, pp, px, py)

        host_items(one, count, count * max(d, 1) * 4)


def _points_by_mode[FORM: Int](
    mode: Int, count: Int, rank: Int, d: Int, p: UInt64, inverse: UInt64, root: Bool, plan: List[Int32], x: Int, nx: Int,
    y: Int, ny: Int, dst: Int,
) raises:
    if mode == POINTS_GREATEST:
        _points_run[FORM, POINTS_GREATEST](count, rank, d, p, inverse, root, plan, x, nx, y, ny, dst)
    elif mode == POINTS_SUM:
        _points_run[FORM, POINTS_SUM](count, rank, d, p, inverse, root, plan, x, nx, y, ny, dst)
    elif mode == POINTS_SQUARES:
        _points_run[FORM, POINTS_SQUARES](count, rank, d, p, inverse, root, plan, x, nx, y, ny, dst)
    else:
        _points_run[FORM, POINTS_POWERS](count, rank, d, p, inverse, root, plan, x, nx, y, ny, dst)


def points_fold(
    form: Int, mode: Int, count: Int, rank: Int, d: Int, p: UInt64, inverse: UInt64, root: Bool, plan: List[Int32],
    x: Int, nx: Int, y: Int, ny: Int, dst: Int,
) raises:
    """`count` Minkowski folds of form `form` and mode `mode` (module note) on this library's column: x and y are the
    addresses of nx and ny float64 words, `dst` that of the `count` answers. One launch (a GPU column) or one pass over the
    host's cores; the form and the mode are chosen here, once a call."""
    if form == POINTS_PAIR:
        _points_by_mode[POINTS_PAIR](mode, count, rank, d, p, inverse, root, plan, x, nx, y, ny, dst)
    elif form == POINTS_BOX_NEAR:
        _points_by_mode[POINTS_BOX_NEAR](mode, count, rank, d, p, inverse, root, plan, x, nx, y, ny, dst)
    else:
        _points_by_mode[POINTS_BOX_FAR](mode, count, rank, d, p, inverse, root, plan, x, nx, y, ny, dst)
