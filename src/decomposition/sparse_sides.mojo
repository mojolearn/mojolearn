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
from max.gpu.host import DeviceContext
from core.cast_in import f32_to_f64_bits
from core.d64_words import D64_NAN
from core.device_lent import LENT_INFINITE, LENT_NAN, lent_home, lent_marks
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.member_dtypes import MEMBER_F64
from core.neural_context import process_ctx
from core.session_queue import on_session_queue
from core.sparse_admit import SPARSE_LAYOUT_BIT
from decomposition.eig_general_run import GE_TPB, _gid, _grid
from decomposition.structured_cells import StPtr
from decomposition.structured_fn_entry import SfArray
from decomposition.structured_run import _published
from decomposition.tridiag_fn_run import TD_CTX_SLOT

comptime _I64H = MutPointer[Int64, MutUntrackedOrigin]
#: the words of a sparse descriptor (core/sparse_admit.mojo): the values' entries, address and dtype, and how many there are
comptime _DESC_ENTRIES = 3
comptime _DESC_DATA = 4
comptime _DESC_DTYPE = 5
comptime _DESC_WORDS = 12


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
        var dtype = Int(given[_DESC_DTYPE])
        if not on_device(dtype):
            return
        dtype = dtype & ~DEVICE_ARRAY_BIT
        for k in range(_DESC_WORDS):  # small-loop(the descriptor's words)
            self.desc.append(given[k])
        var entries = Int(given[_DESC_ENTRIES])
        self.words = lent_home(Int(given[_DESC_DATA]), 2 * entries if dtype == MEMBER_F64 else entries)
        self.desc[_DESC_DATA] = Int64(Int(self.words.unsafe_ptr()))
        self.desc[_DESC_DTYPE] = Int64(dtype)
        b.address = Int(self.desc.unsafe_ptr())

    def keep(self):
        """Named after the admission has read the words."""
        _ = len(self.words) + len(self.desc)
