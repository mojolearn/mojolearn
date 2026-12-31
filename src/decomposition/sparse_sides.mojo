# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RIGHT SIDES AND THE SOLUTIONS OF A DIRECT sparse.linalg CALL THAT LIE ON THE DEVICE (lane w913b, 2026-12-25;
docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2). For host arrays decomposition/sparse_direct_fn_entry.mojo scans the numbers,
widens them on the cores, uploads them and downloads the answer (decomposition/structured_run.mojo `po_run`); for an array
lent on the device (core/device_lent.mojo) these launches do the same and no word crosses: `sides_finite` the scan,
`sides_in` the widening of a block of columns, `sides_out` the one rounding (`_published`, the word `po_run` stores) into
the caller's own memory.

The run's context is the structured solves' (decomposition/tridiag_fn_run.mojo TD_CTX_SLOT), the session's queue
(core/session_queue.mojo). Only a GPU library's code calls this file. A lent array is never written.

CARE: once per call, or per block of right sides where the host's form copied the block. No state."""
from std.atomic import Atomic
from max.gpu.host import DeviceBuffer, DeviceContext
from core.cast_in import f32_to_f64_bits
from core.d64_words import D64_NAN
from core.device_lent import LENT_INFINITE, LENT_NAN, lent_home, lent_marks
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.neural_context import process_ctx
from core.session_queue import on_session_queue
from core.sparse_admit import SPARSE_LAYOUT_BIT
from decomposition.eig_general_run import GE_TPB, _gid, _grid
from decomposition.structured_cells import StPtr
from decomposition.structured_fn_entry import SfArray
from decomposition.structured_run import _published
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from x_decomp.cells import I32Ptr

comptime _I64H = MutPointer[Int64, MutUntrackedOrigin]
#: the words of a sparse descriptor (core/sparse_admit.mojo): the values' entries, address and dtype, and how many there are
comptime _DESC_ENTRIES = 3
comptime _DESC_DATA = 4
comptime _DESC_DTYPE = 5
comptime _DESC_WORDS = 12
#: numbers a thread of `reach_kernel` reads
comptime _RUN = 64


def side_in_kernel[S: DType](src: MutPointer[Scalar[S], MutAnyOrigin], y: StPtr, total: Int64, width: Int64, k: Int64,
                             first: Int64):
    """Number c of row r of the block: column `first` + c of the caller's k columns, as float64 words."""
    var t = _gid()
    if t < Int(total):
        var r = t // Int(width)
        var w = src.unsafe_load(r * Int(k) + Int(first) + t - r * Int(width))
        comptime if S == DType.uint32:
            y.unsafe_store(t, f32_to_f64_bits(w.cast[DType.uint64]()))
        else:
            y.unsafe_store(t, w.cast[DType.uint64]())


def side_out_kernel[T: DType](y: StPtr, dst: MutPointer[Scalar[T], MutAnyOrigin], total: Int64, width: Int64, k: Int64,
                              first: Int64):
    """The block's number (r, c) as the answer's, column `first` + c."""
    var t = _gid()
    if t < Int(total):
        var r = t // Int(width)
        dst.unsafe_store(r * Int(k) + Int(first) + t - r * Int(width), _published[T](y.unsafe_load(t)))


def side_fill_kernel[T: DType](dst: MutPointer[Scalar[T], MutAnyOrigin], total: Int64):
    var t = _gid()
    if t < Int(total):
        dst.unsafe_store(t, _published[T](D64_NAN))


def sides_there(mut x: SfArray) -> Bool:
    """Whether the dense array lies on the device; its dtype word is left without the mark. A sparse one: False (its mark
    is in its descriptor: `HomeSides`)."""
    if (x.dtype & SPARSE_LAYOUT_BIT) != 0 or not on_device(x.dtype):
        return False
    x.dtype = x.dtype & ~DEVICE_ARRAY_BIT
    return True


def sparse_lies(x: SfArray) -> Bool:
    """Whether `x` is a sparse descriptor of at least one stored entry whose values lie on the device."""
    if x.address == 0 or (x.dtype & SPARSE_LAYOUT_BIT) == 0:
        return False
    var given = _I64H(unsafe_from_address=x.address)
    return on_device(Int(given[unsafe_offset=_DESC_DTYPE])) and given[unsafe_offset=_DESC_ENTRIES] > 0


def sides_finite(address: Int, count: Int, wide: Bool) raises -> Bool:
    """Whether the `count` numbers at device `address` are all finite (`wide`: float64). Waits."""
    var ctx = process_ctx[TD_CTX_SLOT]()
    var marks = lent_marks[DType.uint64](ctx, address, count) if wide else lent_marks(ctx, address, count)
    return (marks & (LENT_NAN | LENT_INFINITE)) == 0


def _in[S: DType](ctx: DeviceContext, address: Int, y: StPtr, total: Int, width: Int, k: Int, first: Int) raises:
    ctx.enqueue_function[side_in_kernel[S]](MutPointer[Scalar[S], MutAnyOrigin](unsafe_from_address=address), y,
                                            Int64(total), Int64(width), Int64(k), Int64(first), grid_dim=_grid(total),
                                            block_dim=GE_TPB)


def sides_in(address: Int, wide: Bool, y: StPtr, n: Int, width: Int, k: Int = 0, first: Int = 0) raises:
    """Columns `first` .. `first` + `width` - 1 of the n x k numbers at device `address` (k 0: `width`) into the run's
    words, enqueued."""
    comptime assert on_session_queue(TD_CTX_SLOT), "a lent right side is read on the session's queue"
    var ctx = process_ctx[TD_CTX_SLOT]()
    var across = k if k > 0 else width
    if wide:
        _in[DType.uint64](ctx, address, y, n * width, width, across, first)
    else:
        _in[DType.uint32](ctx, address, y, n * width, width, across, first)


def _out[T: DType](ctx: DeviceContext, y: StPtr, dst: Int, total: Int, width: Int, k: Int, first: Int) raises:
    ctx.enqueue_function[side_out_kernel[T]](y, MutPointer[Scalar[T], MutAnyOrigin](unsafe_from_address=dst),
                                             Int64(total), Int64(width), Int64(k), Int64(first), grid_dim=_grid(total),
                                             block_dim=GE_TPB)


def sides_out(y: StPtr, dst: Int, single: Bool, n: Int, width: Int, k: Int = 0, first: Int = 0) raises:
    """The run's n x width words into the same columns of the answer at device `dst`, each rounded once to float32 when
    `single`. Waits: the run's words may be let go."""
    var ctx = process_ctx[TD_CTX_SLOT]()
    var across = k if k > 0 else width
    if single:
        _out[DType.uint32](ctx, y, dst, n * width, width, across, first)
    else:
        _out[DType.uint64](ctx, y, dst, n * width, width, across, first)
    ctx.synchronize()


def _fill[T: DType](ctx: DeviceContext, dst: Int, count: Int) raises:
    ctx.enqueue_function[side_fill_kernel[T]](MutPointer[Scalar[T], MutAnyOrigin](unsafe_from_address=dst), Int64(count),
                                              grid_dim=_grid(count), block_dim=GE_TPB)


def sides_nan(dst: Int, single: Bool, count: Int) raises:
    """`count` NaNs, a singular matrix' answer, at device `dst`. Waits."""
    var ctx = process_ctx[TD_CTX_SLOT]()
    if single:
        _fill[DType.uint32](ctx, dst, count)
    else:
        _fill[DType.uint64](ctx, dst, count)
    ctx.synchronize()


def reach_kernel[S: DType](a: MutPointer[Scalar[S], MutAnyOrigin], count: Int64, cols: Int64, far: I32Ptr):
    """One thread a run of `_RUN` numbers: how far a nonzero of them (a NaN is one) lies below the diagonal, and above."""
    var lo = _gid() * _RUN
    var below = Int32(0)
    var above = Int32(0)
    for t in range(lo, min(lo + _RUN, Int(count))):
        # (every bit but the sign's: zero only for the two zeros)
        if (a.unsafe_load(t) << 1) != 0:
            var r = t // Int(cols)
            var off = Int32(r - (t - r * Int(cols)))  # the row less the column
            below = max(below, off)
            above = max(above, -off)
    if below > 0:
        _ = Atomic.max(far, below)
    if above > 0:
        _ = Atomic.max(far.unsafe_offset(1), above)


def _reach[S: DType](ctx: DeviceContext, address: Int, count: Int, cols: Int, mut far: DeviceBuffer[DType.int32]) raises:
    ctx.enqueue_function[reach_kernel[S]](MutPointer[Scalar[S], MutAnyOrigin](unsafe_from_address=address), Int64(count),
                                          Int64(cols), far.unsafe_ptr(), grid_dim=_grid((count + _RUN - 1) // _RUN),
                                          block_dim=GE_TPB)


def dense_reach(address: Int, wide: Bool, rows: Int, cols: Int, mut below: Int, mut above: Int) raises:
    """How far the nonzeros of the rows x cols numbers at device `address` lie below and above the diagonal (`wide`:
    float64): decomposition/sparse_work_run.mojo `reach` of a dense matrix. Waits."""
    var count = rows * cols
    if count <= 0:
        return
    var ctx = process_ctx[TD_CTX_SLOT]()
    var far = ctx.enqueue_create_buffer[DType.int32](2)
    ctx.enqueue_memset(far, Int32(0))
    if wide:
        _reach[DType.uint64](ctx, address, count, cols, far)
    else:
        _reach[DType.uint32](ctx, address, count, cols, far)
    var home = List[Int32](length=2, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=far)
    ctx.synchronize()
    _ = far^  # written by the launch and read by the copy the wait ended
    below = Int(home[0])
    above = Int(home[1])


def triangle_kernel[S: DType](a: MutPointer[Scalar[S], MutAnyOrigin], order: Int64, lower: Int64, unit: Int64, found: I32Ptr,
                              first: I32Ptr):
    """Row r of a dense matrix: found[0] is 1 where a diagonal number that is asked for is 0; found[1] the lowest row with a
    number on the other side of the diagonal, whose first one stands in column first[row]."""
    var r = _gid()
    var n = Int(order)
    if r >= n:
        return
    # (every bit but the sign's: zero only for the two zeros)
    if unit == 0 and (a.unsafe_load(r * n + r) << 1) == 0:
        found.unsafe_store(0, Int32(1))
    for c in range(r + 1 if lower != 0 else 0, n if lower != 0 else r):  # the row's other side
        if (a.unsafe_load(r * n + c) << 1) != 0:
            first.unsafe_store(r, Int32(c))
            _ = Atomic.min(found.unsafe_offset(1), Int32(r))
            return


def _triangle_found[S: DType](ctx: DeviceContext, address: Int, n: Int, lower: Bool, unit: Bool,
                              mut found: DeviceBuffer[DType.int32], mut first: DeviceBuffer[DType.int32]) raises:
    ctx.enqueue_function[triangle_kernel[S]](
        MutPointer[Scalar[S], MutAnyOrigin](unsafe_from_address=address), Int64(n), Int64(1 if lower else 0),
        Int64(1 if unit else 0), found.unsafe_ptr(), first.unsafe_ptr(), grid_dim=_grid(n), block_dim=GE_TPB)


def dense_triangle(address: Int, wide: Bool, n: Int, lower: Bool, unit: Bool, other: String) raises:
    """decomposition/sparse_direct_fn_entry.mojo `_triangle` of the dense n x n numbers at device `address`, in its words and
    order. Waits; the host reads three words."""
    var ctx = process_ctx[TD_CTX_SLOT]()
    var found = ctx.enqueue_create_buffer[DType.int32](2)
    var first = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_memset(found, Int32(2147483647))
    ctx.enqueue_memset(first, Int32(0))
    if wide:
        _triangle_found[DType.uint64](ctx, address, n, lower, unit, found, first)
    else:
        _triangle_found[DType.uint32](ctx, address, n, lower, unit, found, first)
    _triangle_refused(ctx, found^, first^, other)


def words_triangle_kernel(ptr: I32Ptr, idx: I32Ptr, val: StPtr, order: Int64, lower: Int64, unit: Int64, found: I32Ptr, first: I32Ptr):
    """`triangle_kernel` of row r of a CSR matrix of float64 words, a stored zero being no number."""
    var r = _gid()
    if r >= Int(order):
        return
    var own = unit != 0
    var outside = False
    for e in range(Int(ptr.unsafe_load(r)), Int(ptr.unsafe_load(r + 1))):  # the row's entries
        if (val.unsafe_load(e) << 1) == 0:
            continue
        var c = Int(idx.unsafe_load(e))
        if c == r:
            own = True
        elif (c < r) != (lower != 0) and not outside:
            outside = True
            first.unsafe_store(r, Int32(c))
            _ = Atomic.min(found.unsafe_offset(1), Int32(r))
    if not own:
        found.unsafe_store(0, Int32(1))


def _words_found(ctx: DeviceContext, ptr: I32Ptr, idx: I32Ptr, val: StPtr, n: Int, lower: Bool, unit: Bool,
                 mut found: DeviceBuffer[DType.int32], mut first: DeviceBuffer[DType.int32]) raises:
    ctx.enqueue_memset(found, Int32(2147483647))
    ctx.enqueue_memset(first, Int32(0))
    ctx.enqueue_function[words_triangle_kernel](
        ptr, idx, val, Int64(n), Int64(1 if lower else 0), Int64(1 if unit else 0), found.unsafe_ptr(), first.unsafe_ptr(),
        grid_dim=_grid(n), block_dim=GE_TPB)


def words_triangle(ptr: I32Ptr, idx: I32Ptr, val: StPtr, n: Int, lower: Bool, unit: Bool, other: String) raises:
    """(audit w1303) `dense_triangle` of a CSR matrix of n rows whose words are a run's on the device. Waits."""
    var ctx = process_ctx[TD_CTX_SLOT]()
    var found = ctx.enqueue_create_buffer[DType.int32](2)
    var first = ctx.enqueue_create_buffer[DType.int32](n)
    _words_found(ctx, ptr, idx, val, n, lower, unit, found, first)
    _triangle_refused(ctx, found^, first^, other)


def words_upper(ptr: I32Ptr, idx: I32Ptr, val: StPtr, n: Int) raises -> Bool:
    """Whether a CSR matrix of n rows whose words are a run's on the device has no nonzero below its diagonal (a stored zero is
    none). Waits; the host reads two words."""
    var ctx = process_ctx[TD_CTX_SLOT]()
    var found = ctx.enqueue_create_buffer[DType.int32](2)
    var first = ctx.enqueue_create_buffer[DType.int32](n)
    _words_found(ctx, ptr, idx, val, n, False, True, found, first)
    var home = List[Int32](length=2, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=found)
    ctx.synchronize()
    _ = found^  # written by the launch and read by the copy the wait ended
    _ = first^
    return home[1] == Int32(2147483647)


def _triangle_refused(ctx: DeviceContext, var found: DeviceBuffer[DType.int32], var first: DeviceBuffer[DType.int32],
                      other: String) raises:
    """The refusals of a triangle's launch, from its words. Waits; the host reads two words, a third for a refusal."""
    var home = List[Int32](length=2, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=found)
    ctx.synchronize()
    _ = found^  # written by the launch and read by the copy the wait ended
    if home[0] == Int32(1):
        raise Error("LinAlgError: A is singular: zero entry on diagonal.")
    if home[1] != Int32(2147483647):
        var row = Int(home[1])
        var column = List[Int32](length=1, fill=Int32(0))
        var one = first.create_sub_buffer[DType.int32](row, 1)
        ctx.enqueue_copy(dst_ptr=column.unsafe_ptr(), src_buf=one)
        ctx.synchronize()
        _ = one^  # read by the copy the wait ended
        raise Error("LinAlgError: " + other + "[" + String(row) + ", " + String(Int(column[0])) + "] is nonzero.")
    _ = first^


def wide_places_kernel(src: I32Ptr, dst: MutPointer[Int64, MutAnyOrigin], count: Int64):
    var t = _gid()
    if t < Int(count):
        dst.unsafe_store(t, Int64(src.unsafe_load(t)))


def places_out(src: I32Ptr, dst: Int, count: Int) raises:
    """The run's `count` int32 offsets as the answer's int64 ones at device `dst`. Waits."""
    var ctx = process_ctx[TD_CTX_SLOT]()
    ctx.enqueue_function[wide_places_kernel](src, MutPointer[Int64, MutAnyOrigin](unsafe_from_address=dst), Int64(count),
                                             grid_dim=_grid(count), block_dim=GE_TPB)
    ctx.synchronize()


struct HomeSides(Movable):
    """A sparse right side as a host caller gives it. Its values are a column's entries beside host index arrays, which the
    admission sorts and sums on the host (decomposition/sparse_matrix64.mojo `sp_admit`): lent ones come home once, others
    are the caller's own and nothing is copied."""
    var words: List[Float32]  # the values' 32-bit words, whatever their dtype
    var desc: List[Int64]

    def __init__(out self):
        """Nothing brought home."""
        self.words = List[Float32]()
        self.desc = List[Int64]()

    def take(mut self, mut b: SfArray) raises:
        """`b`'s address becomes this value's descriptor when it is sparse and its values lie on the device."""
        if b.address == 0 or (b.dtype & SPARSE_LAYOUT_BIT) == 0:
            return
        var given = _I64H(unsafe_from_address=b.address)
        var dtype = Int(given[unsafe_offset=_DESC_DTYPE])
        if not on_device(dtype):
            return
        dtype = dtype & ~DEVICE_ARRAY_BIT
        for k in range(_DESC_WORDS):  # small-loop(the descriptor's words)
            self.desc.append(given[unsafe_offset=k])
        var entries = Int(given[unsafe_offset=_DESC_ENTRIES])
        self.words = lent_home(Int(given[unsafe_offset=_DESC_DATA]), 2 * entries if dtype == MEMBER_F64 else entries)
        self.desc[_DESC_DATA] = Int64(Int(self.words.unsafe_ptr()))
        self.desc[_DESC_DTYPE] = Int64(dtype)
        b.address = Int(self.desc.unsafe_ptr())

    def take_dense(mut self, mut x: SfArray) raises:
        """A dense array on the device (`sides_there` has asked, and taken its mark off) brought home, for a call whose other
        matrix is read on the host."""
        self.words = lent_home(x.address, (2 if x.dtype == MEMBER_F64 else 1) * x.count())
        x.address = Int(self.words.unsafe_ptr())

    def take_structure(mut self, mut x: SfArray) raises:
        """`take` for a caller that reads the matrix' structure alone: values that lie on the device are left there, and
        the admission orders zeros in their place."""
        if x.address == 0 or (x.dtype & SPARSE_LAYOUT_BIT) == 0:
            return
        var given = _I64H(unsafe_from_address=x.address)
        if not on_device(Int(given[unsafe_offset=_DESC_DTYPE])):
            return
        for k in range(_DESC_WORDS):  # small-loop(the descriptor's words)
            self.desc.append(given[unsafe_offset=k])
        self.words = List[Float32](length=max(Int(given[unsafe_offset=_DESC_ENTRIES]), 1), fill=Float32(0.0))
        self.desc[_DESC_DATA] = Int64(Int(self.words.unsafe_ptr()))
        self.desc[_DESC_DTYPE] = Int64(MEMBER_F32)
        x.address = Int(self.desc.unsafe_ptr())

    def keep(self):
        """Named after the admission has read the words."""
        _ = len(self.words) + len(self.desc)
