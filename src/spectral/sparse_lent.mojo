# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MATRIX AND THE VECTORS OF A sparse.linalg CALL THAT LIE ON THE DEVICE (lane w913b, 2026-12-25;
docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2): what spectral/sparse_operand.mojo does on the host's cores at a call's
admission (the CSR of a dense array, its norm, its scale, its transpose), for an array lent on the device
(core/device_lent.mojo), so that no word of it crosses. The answers are that file's, word for word: the rows' sums are its
`sparse_row_sum`, the scale its `tf_ldexp`, and the entries stand in its order.

A DENSE MATRIX: one thread a row counts its nonzeros, one scan makes the offsets, one thread a row writes the entries; the
transpose is the same three launches over the columns. The host reads one word, how many entries there are.
A SPARSE MATRIX whose values lie on the device: its index arrays are host arrays (a session downloads one that is not), and
their structure is checked and turned by the core's one admission (core/sparse_admit.mojo), which reads no value; the values
of a CSR are read in place, those of a CSC, and of any transpose, gathered by the places that admission answers. A COO's
index arrays are put in order there too, no value read, and each entry is made on the device from the places its values are
stored at, repeated ones added in stored order by one thread an entry (core/sparse_places.mojo, the host's own cell).

ONE QUEUE. Everything here runs on the structured solves' context (decomposition/tridiag_fn_run.mojo TD_CTX_SLOT), the
session's (core/session_queue.mojo), as the solvers do. Only a GPU library's code calls it.

CARE: once per call, nothing inside an iteration. A lent array is never written: a scaled matrix is a copy. No state."""
from std.atomic import Atomic
from std.memory import bitcast
from core.launch_words import launch_tid as _gid
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_lent import device_view, lent_home
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fast_radix_sort import frs_exclusive_scan, frs_scan_blocks
from core.host_finite_scan import host_all_finite_f32
from core.member_dtypes import MEMBER_F32, MEMBER_I32, MEMBER_U32
from core.neural_context import process_ctx
from core.session_queue import on_session_queue
from core.sparse_admit import (
    SPARSE_COO, SPARSE_CSC, SPARSE_LAYOUT_BIT, SparseCsr32, SparseDesc, sparse_admit_csr32, sparse_csr_descriptor,
    sparse_desc_read,
)
from core.sparse_places import SparsePlaces
from core.fold_x_device import fold_x_fill  # lane w1090i: `slot_words`
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from operators.measure import (
    OP_PROBES, operator_dense_device, operator_dense_host, operator_probed_device, operator_probed_host,
)
from operators.words import (
    ON_HEAD, ON_MATRIX, OW_ADJOINT, OW_FORWARD, OW_HEAD, OW_WORDS, OperatorView, op_int, op_words, operator_admit,
    operator_needs, operator_scaled, operator_turned, operator_with_args,
)
from spectral.impl.sparse.linalg.detail.laplacian import DeviceCoo
from spectral.krylov import KrylovCsr
from spectral.sparse_operand import (
    SparseOperand, sparse_largest_word, sparse_augmented_entry, sparse_augmented_offset, sparse_augmented_room, sparse_dense_row, sparse_norm_text,
    sparse_operand, sparse_row_norm, sparse_row_sum, sparse_scaled, sparse_summed_entry, sparse_transposed,
)
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.eigh_tridiag_cells import tf_ldexp

comptime _I64H = MutPointer[Int64, MutUntrackedOrigin]
comptime _TPB = 256
#: words a thread of `largest_kernel` reads
comptime _RUN = 64
#: the word of a descriptor that holds its values' dtype (core/sparse_admit.mojo `_desc_read`), and how many there are
comptime _DESC_DATA = 4
comptime _DESC_DTYPE = 5
comptime _DESC_WORDS = 12
#: the magnitude bits of an infinity: a NaN's are above them, a finite word's below
comptime _INFINITE = Int32(0x7F800000)


@always_inline
def _blocks(count: Int) -> Int:
    return max(1, (count + _TPB - 1) // _TPB)


# ---------------------------------------------------------------- the kernels


def ldexp_kernel(d: F32Ptr, count: Int64, k: Int64):
    var i = _gid()
    if i < Int(count):
        d.unsafe_store(i, tf_ldexp(d.unsafe_load(i), Int(k)))


def largest_kernel(words: F32Ptr, count: Int64, top: I32Ptr):
    """The largest magnitude's bits over a run of words a thread: the order of the bits is the magnitudes' own."""
    var lo = _gid() * _RUN
    var most = Int32(0)
    for i in range(lo, min(lo + _RUN, Int(count))):
        most = max(most, Int32(bitcast[DType.uint32](words.unsafe_load(i)) & UInt32(0x7FFFFFFF)))
    if most > 0:
        _ = Atomic.max(top, most)


def row_sum_kernel(offsets: I32Ptr, values: F32Ptr, rows: Int64, top: I32Ptr):
    """The largest row's sum of magnitudes, as its bits; an infinity's for a sum that is not finite."""
    var r = _gid()
    if r < Int(rows):
        var sum = sparse_row_sum(offsets, values, r)
        _ = Atomic.max(top, _INFINITE if sum < Float32(0.0) else bitcast[DType.int32](sum))


def dense_count_kernel(a: F32Ptr, rows: Int64, cols: Int64, by_row: Int64, by_col: Int64, counts: I32Ptr):
    """Row r's nonzeros (a NaN is one) of the matrix whose element (r, c) is a[r by_row + c by_col]; 0 after the last."""
    var r = _gid()
    if r < Int(rows):
        var count = 0
        for c in range(Int(cols)):
            if a.unsafe_load(r * Int(by_row) + c * Int(by_col)) != Float32(0.0):
                count += 1
        counts.unsafe_store(r, Int32(count))
    elif r == Int(rows):
        counts.unsafe_store(r, Int32(0))


def dense_fill_kernel(a: F32Ptr, rows: Int64, cols: Int64, by_row: Int64, by_col: Int64, offsets: I32Ptr,
                      columns: I32Ptr, values: F32Ptr):
    var r = _gid()
    if r < Int(rows):
        var at = Int(offsets.unsafe_load(r))
        for c in range(Int(cols)):
            var v = a.unsafe_load(r * Int(by_row) + c * Int(by_col))
            if v != Float32(0.0):
                columns.unsafe_store(at, Int32(c))
                values.unsafe_store(at, v)
                at += 1


def gather_kernel(src: F32Ptr, places: I32Ptr, count: Int64, dst: F32Ptr):
    var e = _gid()
    if e < Int(count):
        dst.unsafe_store(e, src.unsafe_load(Int(places.unsafe_load(e))))


def summed_kernel(src: F32Ptr, places: I32Ptr, starts: I32Ptr, count: Int64, dst: F32Ptr):
    var e = _gid()
    if e < Int(count):
        sparse_summed_entry(src, places, starts, dst, e)


def dense_row_kernel(offsets: I32Ptr, columns: I32Ptr, values: F32Ptr, dst: F32Ptr, rows: Int64, cols: Int64):
    var r = _gid()
    if r < Int(rows):
        sparse_dense_row(offsets, columns, values, dst, Int(cols), r)


def augmented_offsets_kernel(o1: I32Ptr, o2: I32Ptr, od: I32Ptr, upper: Int64, entries: Int64, lines: Int64):
    var r = _gid()
    if r < Int(lines):
        sparse_augmented_offset(o1, o2, od, Int(upper), Int(entries), r)


def augmented_entries_kernel(c1: I32Ptr, c2: I32Ptr, cd: I32Ptr, v1: F32Ptr, v2: F32Ptr, vd: F32Ptr, upper: Int64,
                             entries: Int64, total: Int64, k: Int64):
    var e = _gid()
    if e < Int(total):
        sparse_augmented_entry(c1, c2, cd, v1, v2, vd, Int(upper), Int(entries), Int(k), e)


# ---------------------------------------------------------------- the vectors


def sparse_ldexp_enqueue(ctx: DeviceContext, d: F32Ptr, count: Int, k: Int) raises:
    """`count` float32 words on the device times 2^k, in place."""
    if count > 0:
        ctx.enqueue_function[ldexp_kernel](d, Int64(count), Int64(k), grid_dim=_blocks(count), block_dim=_TPB)


def lent_largest(address: Int, count: Int) raises -> Float32:
    """The largest magnitude of `count` float32 words at device `address`; -1 when one is not finite. Waits."""
    comptime assert on_session_queue(TD_CTX_SLOT), "a lent vector is read on the session's queue"
    if count <= 0:
        return Float32(0.0)
    var ctx = process_ctx[TD_CTX_SLOT]()
    var top = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(top, Int32(0))
    ctx.enqueue_function[largest_kernel](F32Ptr(unsafe_from_address=address), Int64(count), top.unsafe_ptr(),
                                         grid_dim=(count + _RUN * _TPB - 1) // (_RUN * _TPB), block_dim=_TPB)
    return _read_magnitude(ctx, top)


def _read_magnitude(ctx: DeviceContext, mut top: DeviceBuffer[DType.int32]) raises -> Float32:
    var home = List[Int32](length=1, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=top)
    ctx.synchronize()
    return bitcast[DType.float32](home[0]) if home[0] < _INFINITE else Float32(-1.0)


def slot_words(word: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
    """The first `count` float32 words of the hand-off slot that `word` (THE FOLD X WORD, below 0) names, copied device to
    device into a buffer of the solves' own context (lane w1090i: Ridge's solver='lsqr'). No wait: stream order."""
    var ctx = process_ctx[TD_CTX_SLOT]()
    var made = ctx.enqueue_create_buffer[DType.float32](max(count, 1))
    fold_x_fill(ctx, made, word, count)
    return made^


# ---------------------------------------------------------------- the matrix


def operand_there(address: Int, dtype: Int) -> Bool:
    """Whether a matrix argument's numbers lie on the device: a dense array's own dtype word says so, a sparse one's the
    dtype word of its values in the descriptor."""
    if address == 0:
        return False
    if (dtype & SPARSE_LAYOUT_BIT) != 0:
        return on_device(Int(_I64H(unsafe_from_address=address)[unsafe_offset=_DESC_DTYPE]))
    return on_device(dtype)


struct HomeOperand(Movable):
    """A matrix argument whose numbers were brought home: its address and dtype word as a host caller gives them, over
    words this value holds."""
    var words: List[Float32]
    var desc: List[Int64]
    var dtype: Int

    def __init__(out self, address: Int, dtype: Int, rows: Int, cols: Int) raises:
        self.desc = List[Int64]()
        if (dtype & SPARSE_LAYOUT_BIT) == 0:
            self.dtype = dtype & ~DEVICE_ARRAY_BIT
            self.words = lent_home(address, rows * cols)
            return
        self.dtype = dtype
        var given = _I64H(unsafe_from_address=address)
        for k in range(_DESC_WORDS):  # small-loop(the descriptor's words)
            self.desc.append(given[unsafe_offset=k])
        self.words = lent_home(Int(given[unsafe_offset=_DESC_DATA]), Int(given[unsafe_offset=3]))
        self.desc[_DESC_DATA] = Int64(Int(self.words.unsafe_ptr()))
        self.desc[_DESC_DTYPE] = Int64(MEMBER_F32)

    def address(self) -> Int:
        return Int(self.desc.unsafe_ptr()) if len(self.desc) > 0 else Int(self.words.unsafe_ptr())


def lent_home_operand(address: Int, dtype: Int, rows: Int, cols: Int) raises -> HomeOperand:
    """The lent matrix on the host, for a step that reads host words alone: one download. Waits."""
    return HomeOperand(address, dtype, rows, cols)


struct LentCsr(Movable):
    """A matrix on the device as the one CSR the products read: its three arrays there, and what its transpose is made
    from (the dense array, or the host structure)."""
    var rows: Int
    var cols: Int
    var entries: Int
    var offsets: DeviceBuffer[DType.int32]
    var columns: DeviceBuffer[DType.int32]
    var values: DeviceBuffer[DType.float32]
    #: the values are this value's own words, not a view of the caller's
    var own: Bool
    #: 2^exponent times the caller's matrix
    var exponent: Int
    #: the caller's dense array (0: a sparse matrix, whose host structure is `held`), read by columns when `by_columns`
    var dense: Int
    var by_columns: Bool
    var held: SparseCsr32

    def __init__(out self, dense: Int, rows: Int, cols: Int, by_columns: Bool) raises:
        """The nonzeros of the C-order array at device `dense`: rows x cols, or with `by_columns` its cols x rows one's
        transpose."""
        var ctx = process_ctx[TD_CTX_SLOT]()
        var a = F32Ptr(unsafe_from_address=dense)
        var by_row = 1 if by_columns else cols
        var by_col = rows if by_columns else 1
        var offsets = ctx.enqueue_create_buffer[DType.int32](rows + 1)
        var sums = ctx.enqueue_create_buffer[DType.int32](frs_scan_blocks(rows + 1))
        ctx.enqueue_function[dense_count_kernel](a, Int64(rows), Int64(cols), Int64(by_row), Int64(by_col),
                                                 offsets.unsafe_ptr(), grid_dim=_blocks(rows + 1), block_dim=_TPB)
        frs_exclusive_scan(ctx, offsets, rows + 1, sums)
        var total = List[Int32](length=1, fill=Int32(0))
        var last = offsets.create_sub_buffer[DType.int32](rows, 1)
        ctx.enqueue_copy(dst_ptr=total.unsafe_ptr(), src_buf=last)
        ctx.synchronize()
        _ = last^  # read by the copy, `sums` written by the scan: named after the wait
        _ = sums^
        var entries = Int(total[0])
        var columns = ctx.enqueue_create_buffer[DType.int32](max(entries, 1))
        var values = ctx.enqueue_create_buffer[DType.float32](max(entries, 1))
        ctx.enqueue_function[dense_fill_kernel](a, Int64(rows), Int64(cols), Int64(by_row), Int64(by_col),
                                                offsets.unsafe_ptr(), columns.unsafe_ptr(), values.unsafe_ptr(),
                                                grid_dim=_blocks(rows), block_dim=_TPB)
        self.rows = rows
        self.cols = cols
        self.entries = entries
        self.offsets = offsets^
        self.columns = columns^
        self.values = values^
        self.own = True
        self.exponent = 0
        self.dense = dense
        self.by_columns = by_columns
        self.held = SparseCsr32()

    def __init__(out self, var held: SparseCsr32, values: Int) raises:
        """The admitted host structure `held` with the caller's values at device `values`: in place, or gathered by the
        admission's places."""
        var ctx = process_ctx[TD_CTX_SLOT]()
        var entries = max(held.nnz, 1)
        self.rows = held.rows
        self.cols = held.cols
        self.entries = held.nnz
        self.offsets = ctx.enqueue_create_buffer[DType.int32](held.rows + 1)
        self.columns = ctx.enqueue_create_buffer[DType.int32](entries)
        ctx.enqueue_copy(dst_buf=self.offsets, src_ptr=I32Ptr(unsafe_from_address=held.block[0]))
        if held.nnz > 0:
            ctx.enqueue_copy(dst_buf=self.columns, src_ptr=I32Ptr(unsafe_from_address=held.block[1]))
        self.own = held.positions() or held.nnz == 0
        if not self.own:
            self.values = device_view[DType.float32](ctx, values, held.nnz)
            ctx.synchronize()  # the host structure may go
        else:
            self.values = ctx.enqueue_create_buffer[DType.float32](entries)
            var places = ctx.enqueue_create_buffer[DType.int32](entries)
            if held.nnz > 0:
                ctx.enqueue_copy(dst_buf=places, src_ptr=held.pos.unsafe_ptr())
                ctx.enqueue_function[gather_kernel](F32Ptr(unsafe_from_address=values), places.unsafe_ptr(),
                                                    Int64(held.nnz), self.values.unsafe_ptr(),
                                                    grid_dim=_blocks(held.nnz), block_dim=_TPB)
            ctx.synchronize()
            _ = places^  # read by the launch the wait ended
        self.exponent = 0
        self.dense = 0
        self.by_columns = False
        self.held = held^

    def __init__(out self, var ordered: SparsePlaces, values: Int) raises:
        """An ordered structure whose entries are made on the device from the caller's values at device `values`."""
        var ctx = process_ctx[TD_CTX_SLOT]()
        var entries = max(ordered.entries, 1)
        self.rows = ordered.rows
        self.cols = ordered.cols
        self.entries = ordered.entries
        self.offsets = ctx.enqueue_create_buffer[DType.int32](ordered.rows + 1)
        self.columns = ctx.enqueue_create_buffer[DType.int32](entries)
        self.values = ctx.enqueue_create_buffer[DType.float32](entries)
        var places = ctx.enqueue_create_buffer[DType.int32](len(ordered.places))
        var starts = ctx.enqueue_create_buffer[DType.int32](len(ordered.starts))
        ctx.enqueue_copy(dst_buf=self.offsets, src_ptr=ordered.offsets.unsafe_ptr())
        if ordered.entries > 0:
            ctx.enqueue_copy(dst_buf=self.columns, src_ptr=ordered.columns.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=places, src_ptr=ordered.places.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=starts, src_ptr=ordered.starts.unsafe_ptr())
            ctx.enqueue_function[summed_kernel](F32Ptr(unsafe_from_address=values), places.unsafe_ptr(),
                                                starts.unsafe_ptr(), Int64(ordered.entries), self.values.unsafe_ptr(),
                                                grid_dim=_blocks(ordered.entries), block_dim=_TPB)
        ctx.synchronize()
        _ = places^  # read by the launch the wait ended
        _ = starts^
        self.own = True
        self.exponent = 0
        self.dense = 0
        self.by_columns = False
        # the structure stays for a transpose (`turned`), which reads the first two words of `block`
        self.held = SparseCsr32()
        swap(self.held.ptr, ordered.offsets)
        swap(self.held.idx, ordered.columns)
        self.held.block.append(Int(self.held.ptr.unsafe_ptr()))
        self.held.block.append(Int(self.held.idx.unsafe_ptr()))
        _ = ordered^

    def csr(self) -> KrylovCsr:
        return KrylovCsr(self.rows, self.cols, self.entries, Int(self.offsets.unsafe_ptr()),
                         Int(self.columns.unsafe_ptr()), Int(self.values.unsafe_ptr()), True)

    def norm(mut self, who: String) raises -> Float32:
        """`sparse_row_norm`: refused when a row's sum of magnitudes is not finite. Waits."""
        var ctx = process_ctx[TD_CTX_SLOT]()
        var top = ctx.enqueue_create_buffer[DType.int32](1)
        ctx.enqueue_memset(top, Int32(0))
        ctx.enqueue_function[row_sum_kernel](self.offsets.unsafe_ptr(), self.values.unsafe_ptr(), Int64(self.rows),
                                             top.unsafe_ptr(), grid_dim=_blocks(self.rows), block_dim=_TPB)
        var found = _read_magnitude(ctx, top)
        if found < Float32(0.0):
            raise Error(sparse_norm_text(who))
        return found

    def scale(mut self, k: Int) raises:
        """Times 2^k, in words of its own."""
        if k == 0 or self.entries == 0:
            return
        var ctx = process_ctx[TD_CTX_SLOT]()
        if not self.own:
            var made = ctx.enqueue_create_buffer[DType.float32](self.entries)
            ctx.enqueue_copy(dst_buf=made, src_buf=self.values)
            self.values = made^
            self.own = True
        sparse_ldexp_enqueue(ctx, self.values.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), self.entries, k)
        self.exponent += k

    def turned(self, who: String) raises -> LentCsr:
        """The transpose, scaled as this is: `sparse_transposed`'s entries in its order."""
        if self.dense != 0:
            var made = LentCsr(self.dense, self.cols, self.rows, not self.by_columns)
            made.scale(self.exponent)
            return made^
        var d = SparseDesc()
        d.layout = SPARSE_CSC
        d.rows = self.cols
        d.cols = self.rows
        d.nnz = self.entries
        d.indices = self.held.block[1]
        d.index_dtype = MEMBER_I32
        d.pointers = self.held.block[0]
        d.pointer_dtype = MEMBER_I32
        # (this value's own words, scaled as they are)
        return LentCsr(sparse_admit_csr32(d, who, False, True, False), Int(self.values.unsafe_ptr()))


def lent_csr(address: Int, dtype: Int, rows: Int, cols: Int, who: String) raises -> LentCsr:
    """`sparse_operand` of a matrix whose numbers lie on the device; its refusals."""
    if (dtype & SPARSE_LAYOUT_BIT) != 0:
        var d = sparse_desc_read(address, rows, cols, who)
        if d.layout == SPARSE_COO:
            return LentCsr(SparsePlaces(d, who), d.data)
        return LentCsr(sparse_admit_csr32(d, who, False, d.layout == SPARSE_CSC, False), d.data)
    if rows > 0 and cols > 2147483647 // rows:
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": a dense A holds at most 2^31 - 1 elements; give "
            + "it as a sparse matrix")
    return LentCsr(address, rows, cols, False)


def lent_dense(mut a: LentCsr) raises -> DeviceBuffer[DType.float32]:
    """`a` laid out as its rows x cols >= 1 dense words on the device, one thread a row (`sparse_dense_words` on the host, by
    the same cell). The caller names `a` after the next wait."""
    if a.cols > 2147483647 // a.rows:
        raise Error("ValueError: X exceeds the native Int32 indexing bound")
    var ctx = process_ctx[TD_CTX_SLOT]()
    var made = ctx.enqueue_create_buffer[DType.float32](a.rows * a.cols)
    made.enqueue_fill(Float32(0.0))
    if a.entries > 0:
        ctx.enqueue_function[dense_row_kernel](a.offsets.unsafe_ptr(), a.columns.unsafe_ptr(), a.values.unsafe_ptr(),
                                               made.unsafe_ptr(), Int64(a.rows), Int64(a.cols), grid_dim=_blocks(a.rows),
                                               block_dim=_TPB)
    return made^


def lent_operand(ctx: DeviceContext, a: KrylovCsr) raises -> DeviceCoo:
    """A CSR as the operand of the Lanczos and the LOBPCG (its COO rows serve the components rule of a graph, which is off for
    sparse.linalg). A matrix on the device is read in place, and its owner keeps it past the solve; a host one goes up."""
    var entries = max(a.entries, 1)
    var rows = ctx.enqueue_create_buffer[DType.int32](1)
    if a.there:
        return DeviceCoo(a.rows, a.entries, rows^, device_view[DType.int32](ctx, a.columns, entries),
                         device_view[DType.float32](ctx, a.values, entries),
                         device_view[DType.int32](ctx, a.offsets, a.rows + 1))
    var columns = ctx.enqueue_create_buffer[DType.int32](entries)
    var values = ctx.enqueue_create_buffer[DType.float32](entries)
    var offsets = ctx.enqueue_create_buffer[DType.int32](a.rows + 1)
    ctx.enqueue_copy(dst_buf=offsets, src_ptr=a.offset_words())
    if a.entries > 0:
        ctx.enqueue_copy(dst_buf=columns, src_ptr=a.column_words())
        ctx.enqueue_copy(dst_buf=values, src_ptr=a.value_words())
    ctx.synchronize()  # the host words may go
    return DeviceCoo(a.rows, a.entries, rows^, columns^, values^, offsets^)


def lent_augmented(ctx: DeviceContext, a: KrylovCsr, turned: KrylovCsr, k: Int, who: String) raises -> DeviceCoo:
    """spectral/sparse_operand.mojo `sparse_augmented` on the device: [[0, A], [A^T, 0]] times 2^k, word for word, by two
    launches over A and its transpose where they lie. Waits."""
    sparse_augmented_room(a, who)
    var n = a.rows + a.cols
    var total = 2 * a.entries
    var above = lent_operand(ctx, a)
    var below = lent_operand(ctx, turned)
    var rows = ctx.enqueue_create_buffer[DType.int32](1)
    var offsets = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var columns = ctx.enqueue_create_buffer[DType.int32](max(total, 1))
    var values = ctx.enqueue_create_buffer[DType.float32](max(total, 1))
    ctx.enqueue_function[augmented_offsets_kernel](
        above.indptr.unsafe_ptr(), below.indptr.unsafe_ptr(), offsets.unsafe_ptr(), Int64(a.rows), Int64(a.entries),
        Int64(n + 1), grid_dim=_blocks(n + 1), block_dim=_TPB)
    if total > 0:
        ctx.enqueue_function[augmented_entries_kernel](
            above.cols.unsafe_ptr(), below.cols.unsafe_ptr(), columns.unsafe_ptr(), above.vals.unsafe_ptr(),
            below.vals.unsafe_ptr(), values.unsafe_ptr(), Int64(a.rows), Int64(a.entries), Int64(total), Int64(k),
            grid_dim=_blocks(total), block_dim=_TPB)
    ctx.synchronize()
    _ = above^  # read by the launches the wait ended
    _ = below^
    return DeviceCoo(n, total, rows^, columns^, values^, offsets^)


struct LaidOperator[DEVICE: Bool](Movable):
    """A linear operator laid out as the dense matrix a solver of whole problems reads (lane w1188): its address and dtype word as
    a caller gives a dense array's, over words this value holds, on the device in a GPU library."""
    var host: List[Float32]
    var lent: List[DeviceBuffer[DType.float32]]

    def __init__(out self, address: Int, who: String) raises:
        """The admitted operator whose words are at host `address`."""
        var a = OperatorView(address, op_int(op_words(address), OW_WORDS))
        self.host = List[Float32]()
        self.lent = List[DeviceBuffer[DType.float32]]()
        comptime if Self.DEVICE:
            self.lent.append(operator_dense_device(process_ctx[TD_CTX_SLOT](), a, who))
        else:
            self.host = operator_dense_host(a, who)

    def address(self) -> Int:
        return Int(self.lent[0].unsafe_ptr()) if len(self.lent) > 0 else Int(self.host.unsafe_ptr())

    def dtype(self) -> Int:
        return MEMBER_F32 | DEVICE_ARRAY_BIT if len(self.lent) > 0 else MEMBER_F32


def lay_out[DEVICE: Bool](mut address: Int, mut dtype: Int, who: String, mut laid: List[LaidOperator[DEVICE]]) raises:
    """A matrix argument that is a linear operator, as a dense matrix over words `laid` keeps; another is left as it is."""
    if address != 0 and dtype == MEMBER_U32:
        laid.append(LaidOperator[DEVICE](address, who))
        address = laid[len(laid) - 1].address()
        dtype = laid[len(laid) - 1].dtype()


struct MatrixArgument(Movable):
    """A matrix argument of a call as the solvers read one (lane w1188): its address, dtype word and shape. A matrix' are the
    request's. An array of uint32 words is a linear operator, checked here, once a call, and its shape is its own; one that is
    a matrix (aslinearoperator's) is described as that matrix, whose arrays stand among its words, so that every solver runs
    it as it runs a matrix. Another array of one axis is refused. Two compares for a matrix."""
    var address: Int
    var dtype: Int
    var rows: Int
    var cols: Int
    var desc: List[Int64]
    var words: List[UInt32]  # an operator's with args' numbers (`take_args`)

    def __init__(out self, address: Int, dtype: Int, rank: Int, rows: Int, cols: Int, who: String, what: String) raises:
        """rank: of the array the call gave, `rows` and `cols` its extents (a request without a rank gives 0: a matrix; an
        address below 0 is a hand-off slot's word, of a matrix)."""
        self.address = address
        self.dtype = dtype
        self.rows = rows
        self.cols = cols
        self.desc = List[Int64]()
        self.words = List[UInt32]()
        if rank != 1 or address <= 0:
            return
        if dtype != MEMBER_U32:
            raise Error("ValueError: mojolearn.sparse.linalg." + who + ": " + what + " has one axis; it is a matrix, sparse or "
                + "dense, or a LinearOperator")
        var a = operator_admit(address, rows, who, what)
        operator_needs(a, OW_FORWARD, who, what)
        self.rows = a.rows
        self.cols = a.cols
        if a.kind() == ON_MATRIX:
            var body = OW_HEAD + ON_HEAD
            var held = SparseCsr32()
            held.rows = a.rows
            held.cols = a.cols
            held.nnz = op_int(op_words(address), body)
            held.block = [address + 4 * (body + 1), address + 4 * (body + 2 + a.rows),
                          address + 4 * (body + 2 + a.rows + held.nnz)]
            sparse_csr_descriptor(held, self.desc)
            self.address = Int(self.desc.unsafe_ptr())
            self.dtype = MEMBER_F32 | SPARSE_LAYOUT_BIT

    def is_operator(self) -> Bool:
        return self.address != 0 and self.dtype == MEMBER_U32

    def take_args(mut self, address: Int, count: Int, dtype: Int, who: String) raises:
        """The numbers args gives for the operator's programs in place of its own (operators/words.mojo `operator_with_args`):
        this value then names words of its own. One compare for a call without args."""
        if address == 0:
            return
        if not self.is_operator():
            raise Error("ValueError: mojolearn.sparse.linalg." + who + ": args are the numbers of a LinearOperator's programs, and "
                + "A is a matrix")
        self.words = operator_with_args(OperatorView(self.address, op_int(op_words(self.address), OW_WORDS)), address, count,
                                        on_device(dtype), who)
        self.address = Int(self.words.unsafe_ptr())


struct SolveMatrix[DEVICE: Bool](Movable):
    """One matrix of a linear solve where its numbers lie: a `SparseOperand` of the host's, or, on the device column, a
    `LentCsr`; or a linear operator (lane w1188): the words of one the call gave (admitted: `MatrixArgument`), or of one made
    of it here. What the entry asks of one is written once here for all."""
    var host: SparseOperand
    var scaled: List[Float32]
    var lent: List[LentCsr]
    var operator: List[UInt32]  # the words of an operator made here: scaled, or turned
    var operator_at: Int  # the operator's words (0: a matrix)
    var operator_words: Int

    def __init__(out self):
        """The matrix a solve does not ask for."""
        self = Self(SparseOperand())

    def __init__(out self, var host: SparseOperand):
        self.host = host^
        self.scaled = List[Float32]()
        self.lent = List[LentCsr]()
        self.operator = List[UInt32]()
        self.operator_at = 0
        self.operator_words = 0

    def __init__(out self, address: Int, dtype: Int, rows: Int, cols: Int, who: String) raises:
        """The matrix argument at `address`."""
        self.scaled = List[Float32]()
        self.lent = List[LentCsr]()
        self.operator = List[UInt32]()
        self.operator_at = 0
        self.operator_words = 0
        if dtype == MEMBER_U32:
            self.host = SparseOperand()
            self.operator_at = address
            self.operator_words = op_int(op_words(address), OW_WORDS)
            return
        comptime if Self.DEVICE:
            if operand_there(address, dtype):
                self.host = SparseOperand()
                self.lent.append(lent_csr(address, dtype, rows, cols, who))
                return
        self.host = sparse_operand(address, dtype, rows, cols, who)

    def there(self) -> Bool:
        return len(self.lent) > 0

    def is_operator(self) -> Bool:
        return self.operator_at != 0

    def view(self) -> OperatorView:
        """The operator, scaled as this is."""
        return OperatorView(self.operator_at, self.operator_words)

    def take(mut self, var words: List[UInt32]):
        """This value is the operator of `words` from here on."""
        self.operator = words^
        self.operator_at = Int(self.operator.unsafe_ptr())
        self.operator_words = len(self.operator)

    def csr(self) -> KrylovCsr:
        """The matrix as the solver reads it; this value keeps what it names past the solve."""
        if self.is_operator():
            var a = self.view()
            return KrylovCsr.operator(a.rows, a.cols, a.address, a.count)
        comptime if Self.DEVICE:
            if self.there():
                return self.lent[0].csr()
        var made = self.host.csr.copy()
        if len(self.scaled) > 0:
            made.values = Int(self.scaled.unsafe_ptr())
        return made^

    def norm(mut self, who: String) raises -> Float32:
        """The largest row's sum of magnitudes; of an operator, what its products with the fixed signs show of it
        (operators/measure.mojo)."""
        if self.is_operator():
            var most: Float32
            comptime if Self.DEVICE:
                var made = operator_probed_device(process_ctx[TD_CTX_SLOT](), self.view(), who)
                most = lent_largest(Int(made.unsafe_ptr()), OP_PROBES * self.view().rows)
                _ = made^
            else:
                var made = operator_probed_host(self.view(), who)
                var at = Int(made.unsafe_ptr())
                most = Float32(-1.0)
                if host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=at), len(made)):
                    most = sparse_largest_word(at, len(made))
                _ = len(made)  # read through its address above
            if most < Float32(0.0):
                raise Error("ValueError: mojolearn.sparse.linalg." + who + ": the linear operator answers infs or NaNs for "
                    + "vectors of 1 and -1")
            return most
        comptime if Self.DEVICE:
            if self.there():
                return self.lent[0].norm(who)
        return sparse_row_norm(self.host.csr, who)

    def scale(mut self, k: Int) raises:
        """Times 2^k (once); nothing for 0."""
        if k == 0:
            return
        if self.is_operator():
            # (in two factors past float32's exponents: each is exact)
            var half = max(min(k, 100), -100)
            self.take(operator_scaled(self.view(), tf_ldexp(Float32(1.0), half)))
            if k != half:
                self.take(operator_scaled(self.view(), tf_ldexp(Float32(1.0), k - half)))
            return
        comptime if Self.DEVICE:
            if self.there():
                self.lent[0].scale(k)
                return
        self.scaled = sparse_scaled(self.host.csr, k)

    def turned(self, who: String) raises -> SolveMatrix[Self.DEVICE]:
        """The transpose of the matrix as it is scaled."""
        if self.is_operator():
            operator_needs(self.view(), OW_ADJOINT, who, String("its operator"))
            var made = SolveMatrix[Self.DEVICE]()
            made.take(operator_turned(self.view()))
            return made^
        comptime if Self.DEVICE:
            if self.there():
                var made = SolveMatrix[Self.DEVICE]()
                made.lent.append(self.lent[0].turned(who))
                return made^
        return SolveMatrix[Self.DEVICE](sparse_transposed(self.csr(), who))

    def keep(self):
        """Named after the solve that reads the matrix through its addresses."""
        pass
