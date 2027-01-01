# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT curve_fit ADMITS ON THE DEVICE (lane w1343): the points that nan_policy='omit' leaves out, and sigma given as a
covariance matrix. Before, a GPU library brought both home: the points left out were host lists, and the matrix' factor
came down to be sent up again.

A POINT LEFT OUT keeps its place (the program answers as many values as ydata holds): it takes the first kept point's
data, its weight is 0, and it counts in no degree of freedom, as optimize/lsq_fn_entry.mojo `_holes` and `_fill_holes`
state them for a CPU library, which runs those over its lists. Here, once a call:

    omit_keep_kernel       a thread a point: 1 where neither ydata nor any row of xdata holds a NaN there
    the marks' scan        core/device_fold.mojo `device_exclusive_scan_total_from`: how many are kept before each point
    omit_said_kernel       the first kept point and how many there are: the two words read, the one wait
    omit_fill_kernel       a thread a word: the data the solve reads
    omit_weights_kernel    a thread a point: 0, or 1 / sigma, or 1
    omit_residual_kernel   a thread a point: full_output's fvec, the kept points' residuals side by side

THE COVARIANCE is copied (the caller's matrix is not written), a point left out made independent of the others, factored
in place (optimize/lsq_whole.mojo `lsq_factor_there`: one flag read) and left where the solve reads it.

CARE: a call without a point to leave out and without a matrix launches none of it. State: none. UNSAFE MEMORY
OPERATIONS: the kernels' arguments, and the device addresses `LsqProblem.lend` takes, of buffers the call holds to its
end. A CPU library compiles no launch of it."""
from std.memory import bitcast
from max.gpu.host import DeviceBuffer

from checks.numerics import _nd_div, _nd_inf
from core.device_fold import device_exclusive_scan_total_from, scan_total_blocks
from core.device_lent import device_view, publish_words
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.linalg_body import PF, PI
from optimize.lsq_device import LSQ_TPB, _ctx, _gid, _grid, _up
from optimize.lsq_model import _raw
from optimize.lsq_whole import lsq_factor_there


@always_inline
def _is_nan(x: Float32) -> Bool:
    """By the bits: Metal's compares flush and may assume no NaN."""
    return (bitcast[DType.uint32](x) & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000)


def omit_keep_kernel(x: PF, y: PF, keep: PI, m: Int32, rows: Int32):
    """Thread i: whether point i counts (xdata's last axis is the points')."""
    var i = _gid()
    var count = Int(m)
    if i >= count:
        return
    var kept = not _is_nan(y[unsafe_offset=i])
    for r in range(Int(rows)):  # one point's coordinates
        kept = kept and not _is_nan(x[unsafe_offset=r * count + i])
    keep[unsafe_offset=i] = Int32(1) if kept else Int32(0)


def omit_said_kernel(keep: PI, at: PI, said: PI, m: Int32):
    """said[0]: the first kept point (one thread stores it); said[1]: how many are kept."""
    var i = _gid()
    if i >= Int(m):
        return
    if keep[unsafe_offset=i] != Int32(0) and at[unsafe_offset=i] == Int32(0):
        said[unsafe_offset=0] = Int32(i)
    if i == 0:
        said[unsafe_offset=1] = at[unsafe_offset=Int(m)]


def omit_fill_kernel(src: PF, keep: PI, dst: PF, m: Int32, count: Int32, first: Int32):
    """Thread t: word t of the data, of a point left out the first kept point's in the same row."""
    var t = _gid()
    if t >= Int(count):
        return
    var i = t % Int(m)
    dst[unsafe_offset=t] = src[unsafe_offset=t if keep[unsafe_offset=i] != Int32(0) else t - i + Int(first)]


def omit_weights_kernel(sigma: PF, keep: PI, dst: PF, m: Int32, count: Int32):
    """Thread i: the weight of point i: 0 of one left out, else 1 / sigma (`count` errors: one a point, or 1 for all of
    them), or 1 where there are none (0)."""
    var i = _gid()
    if i >= Int(m):
        return
    var weight = Float32(0)
    if keep[unsafe_offset=i] != Int32(0):
        weight = Float32(1)
        if count != Int32(0):
            weight = _nd_div(Float32(1), sigma[unsafe_offset=i if count != Int32(1) else 0])
    dst[unsafe_offset=i] = weight


def omit_matrix_kernel(sigma: PF, keep: PI, dst: PF, m: Int32):
    """Thread t: word t of the covariance matrix, a point left out independent of the others."""
    var t = _gid()
    var wide = Int(m)
    if t >= wide * wide:
        return
    var i = t // wide
    var j = t - i * wide
    var word = Float32(1) if i == j else Float32(0)
    if keep[unsafe_offset=i] != Int32(0) and keep[unsafe_offset=j] != Int32(0):
        word = sigma[unsafe_offset=t]
    dst[unsafe_offset=t] = word


def omit_diagonal_kernel(factor: PF, keep: PI, m: Int32):
    """Thread i: infinity on the factor's diagonal at a point left out: the substitution divides by it and answers 0."""
    var i = _gid()
    if i < Int(m) and keep[unsafe_offset=i] == Int32(0):
        factor[unsafe_offset=i * Int(m) + i] = _nd_inf()


def omit_residual_kernel(rows: PF, keep: PI, at: PI, dst: PF, m: Int32, wide: Int32):
    """Thread i: the residual of point i, the last word of its row [J | r], in its place among the kept ones."""
    var i = _gid()
    if i < Int(m) and keep[unsafe_offset=i] != Int32(0):
        dst[unsafe_offset=Int(at[unsafe_offset=i])] = rows[unsafe_offset=(i + 1) * Int(wide) - 1]


struct OmitThere(Movable):
    """One call's points left out, on the device; `on` False: none are (or a CPU library's lists say which)."""
    var on: Bool
    var m: Int
    var used: Int  # the points that count
    var data: List[DeviceBuffer[DType.float32]]  # xdata, then ydata, as the solve reads them
    var marks: List[DeviceBuffer[DType.int32]]   # which points are kept (m), and how many are before each (m + 1)

    def __init__(out self):
        self.on = False
        self.m = 0
        self.used = 0
        self.data = List[DeviceBuffer[DType.float32]]()
        self.marks = List[DeviceBuffer[DType.int32]]()

    def cut(mut self, x_at: Int, x_count: Int, x_lent: Bool, y_at: Int, m: Int, y_lent: Bool) raises:
        """Of `x_count` words of xdata at `x_at` (a multiple of m, the caller's check) and the m of ydata at `y_at`,
        device words where lent, else host words sent up. Two words read behind one wait; no data where no point is kept
        (`used` 0: the caller refuses)."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: points left out on a device in the CPU library")
        else:
            var ctx = _ctx()
            var x = _up(ctx, x_at, x_count, x_lent)
            var y = _up(ctx, y_at, m, y_lent)
            var keep = ctx.enqueue_create_buffer[DType.int32](m)
            var at = ctx.enqueue_create_buffer[DType.int32](m + 1)
            var sums = ctx.enqueue_create_buffer[DType.int32](scan_total_blocks(m))
            var said = ctx.enqueue_create_buffer[DType.int32](2)
            ctx.enqueue_memset(said, Int32(0))
            ctx.enqueue_function[omit_keep_kernel](_raw(x), _raw(y), keep.unsafe_ptr(), Int32(m), Int32(x_count // m),
                                                   grid_dim=(_grid(m), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            device_exclusive_scan_total_from(ctx, keep, at, m, sums)
            ctx.enqueue_function[omit_said_kernel](keep.unsafe_ptr(), at.unsafe_ptr(), said.unsafe_ptr(), Int32(m),
                                                   grid_dim=(_grid(m), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            var home = List[Int32](length=2, fill=Int32(0))
            ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=said)
            ctx.synchronize()
            _ = sums^  # read and written by the launches above: named after the wait
            _ = said^
            var first = home[0]
            self.on = True
            self.m = m
            self.used = Int(home[1])
            if self.used > 0:
                var xd = ctx.enqueue_create_buffer[DType.float32](x_count)
                var yd = ctx.enqueue_create_buffer[DType.float32](m)
                ctx.enqueue_function[omit_fill_kernel](_raw(x), keep.unsafe_ptr(), _raw(xd), Int32(m), Int32(x_count), first,
                                                       grid_dim=(_grid(x_count), 1, 1), block_dim=(LSQ_TPB, 1, 1))
                ctx.enqueue_function[omit_fill_kernel](_raw(y), keep.unsafe_ptr(), _raw(yd), Int32(m), Int32(m), first,
                                                       grid_dim=(_grid(m), 1, 1), block_dim=(LSQ_TPB, 1, 1))
                self.data.append(xd^)
                self.data.append(yd^)
            # x and y are the lender's words, or this call's copies of a host array, which the solve reads no more: held
            # to the call's end, past the wait that opens the solve
            self.data.append(x^)
            self.data.append(y^)
            self.marks.append(keep^)
            self.marks.append(at^)

    def x_at(mut self) -> Int:
        return Int(self.data[0].unsafe_ptr())

    def y_at(mut self) -> Int:
        return Int(self.data[1].unsafe_ptr())

    def weights(mut self, sigma_at: Int, count: Int, lent: Bool, mut held: List[DeviceBuffer[DType.float32]]) raises -> Int:
        """The m weights (`omit_weights_kernel`; `count` 0: no sigma) appended to `held`; their device address. Enqueued."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: points left out on a device in the CPU library")
        else:
            var ctx = _ctx()
            var sigma = _up(ctx, sigma_at, count, lent)
            var w = ctx.enqueue_create_buffer[DType.float32](self.m)
            var keep = self.marks[0].copy()
            ctx.enqueue_function[omit_weights_kernel](_raw(sigma), keep.unsafe_ptr(), _raw(w), Int32(self.m), Int32(count),
                                                      grid_dim=(_grid(self.m), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            var address = Int(w.unsafe_ptr())
            held.append(w^)
            held.append(sigma^)  # (a view, or the copy of a host sigma: read by the launch, held past the solve)
            _ = keep^
            return address

    def residuals(mut self, mut rows: DeviceBuffer[DType.float32], wide: Int, mut dst: DeviceBuffer[DType.float32]) raises:
        """The kept points' residuals out of the solve's rows [J | r], `wide` words each, into the `used` words of `dst`.
        Enqueued."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var ctx = _ctx()
            var keep = self.marks[0].copy()
            var at = self.marks[1].copy()
            ctx.enqueue_function[omit_residual_kernel](_raw(rows), keep.unsafe_ptr(), at.unsafe_ptr(), _raw(dst),
                                                       Int32(self.m), Int32(wide), grid_dim=(_grid(self.m), 1, 1),
                                                       block_dim=(LSQ_TPB, 1, 1))
            _ = keep^  # (this call's own buffers, held to its end)
            _ = at^

    def residuals_there(mut self, mut rows: DeviceBuffer[DType.float32], wide: Int, address: Int) raises:
        """`residuals` as an answer's own device words, published. Enqueued."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var ctx = _ctx()
            var dst = device_view[DType.float32](ctx, address, self.used)
            self.residuals(rows, wide, dst)
            publish_words(ctx, address, self.used, MEMBER_F32)
            _ = dst^  # a view: the words are the answer's own

    def residuals_queue(mut self, mut rows: DeviceBuffer[DType.float32], wide: Int) raises -> List[Float32]:
        """`residuals` for a host call: the list holds them after the caller's next wait."""
        var home = List[Float32](length=self.used, fill=Float32(0))
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var ctx = _ctx()
            var dst = ctx.enqueue_create_buffer[DType.float32](self.used)
            self.residuals(rows, wide, dst)
            ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=dst)
            self.data.append(dst^)  # (read by the copy: held past the caller's wait)
        return home^


def lsq_covariance_there(sigma_at: Int, m: Int, lent: Bool, mut omitted: OmitThere,
                         mut held: List[DeviceBuffer[DType.float32]]) raises -> Int:
    """The Cholesky factor of the m x m covariance matrix at `sigma_at` (device words where `lent`, else host words, sent
    up once), of points of which `omitted` leaves some out (module note): appended to `held`; its device address, 0 where
    the matrix is not positive definite. One flag read, one wait; no word of the matrix comes home."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a covariance matrix on a device in the CPU library")
    else:
        var ctx = _ctx()
        var sigma = _up(ctx, sigma_at, m * m, lent)
        var factor = ctx.enqueue_create_buffer[DType.float32](m * m)
        if omitted.on:
            var keep = omitted.marks[0].copy()
            ctx.enqueue_function[omit_matrix_kernel](_raw(sigma), keep.unsafe_ptr(), _raw(factor), Int32(m),
                                                     grid_dim=(_grid(m * m), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            _ = keep^
        else:
            ctx.enqueue_copy(dst_buf=factor, src_buf=sigma)
        var good = lsq_factor_there(ctx, factor, m)
        _ = sigma^  # read by the launches above: named after the wait
        if not good:
            return 0
        if omitted.on:
            var keep = omitted.marks[0].copy()
            ctx.enqueue_function[omit_diagonal_kernel](_raw(factor), keep.unsafe_ptr(), Int32(m),
                                                       grid_dim=(_grid(m), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            _ = keep^
        var address = Int(factor.unsafe_ptr())
        held.append(factor^)
        return address
