# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MATRIX OF sparse.linalg.expm_multiply's SERIES (lane w990): A and its transpose, or with a constant input U those of
[[A, U], [0, 0]] (exp(t of it) [B; I] is exp(t A) B and the integral of exp(s A) U over 0 .. t), as the words a run of
decomposition/sparse_work_run.mojo reads.

ON THE HOST'S ARRAYS both are made on the host's cores, as the rest of sparse.linalg's direct functions make them, and go up
once. WITH A OR U ON THE DEVICE they are made there and no number crosses: a dense A's nonzeros, and the columns that U
adds, are counted by one thread a line, placed by one scan and written by one thread a line; the host reads one word, how
many entries there are. A sparse A on the device lends its values: its index arrays are host arrays, whose structure is
checked and turned on the host (core/sparse_admit.mojo), and the values are gathered on the device by the places that the
turning answers. Entries that are not in order, or are given twice, and every COO's: the index arrays are put in order on the
host (core/sparse_places.mojo), and the values are gathered and added on the device, one thread an entry. Both ways make
the same entries in the same order, by the same additions.

A DENSE MATRIX OF THE OTHER DIRECT FUNCTIONS (lane w1283) that lies on the device is made a CSR there by the same lines:
`dense_words` for the triangular solves, the powers and the 1-norm, which read nothing on the host, and `dense_structure` for
the factorizations, whose ordering reads the structure there and no value. A SPARSE one whose values lie on the device:
`sparse_words` and, for the factorizations, `sparse_structure`, by the gathering above (`_sparse_lying`).

CARE: once per call, before the first step of the series. No state."""
from core.d64_words import D64_ZERO, dadd, deq, dw
from core.decomp_csr_impl import csr_rows_ascending
from core.device_lent import lent_home_counted
from core.fast_radix_sort import frs_exclusive_scan, frs_scan_blocks
from core.fn_entry_kit import FN_F64
from core.neural_context import process_ctx
from core.sparse_admit import SPARSE_COO, SPARSE_CSC, SPARSE_CSR, sparse_admit_csr32, sparse_desc_read
from core.sparse_places import SparsePlaces
from decomposition.eig_general_run import GE_TPB, _gid, _grid
from decomposition.sparse_matrix64 import SpCsr, SpI32, sp_admit, sp_fetched, sp_given, sp_sent, sp_turned, sp_turned_places
from decomposition.sparse_work_run import WkWords
from decomposition.structured_cells import StPtr
from decomposition.structured_fn_entry import SfArray, _finite, _numbers, _wide
from decomposition.structured_run import StNumbers, StWords, st_wait
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from x_decomp.cells import I32Ptr

comptime _WHO = "sparse.linalg.expm_multiply"
comptime _I32_MAX = 2147483647


# ---------------------------------------------------------------- the lines on the device


def series_line_kernel[DENSE: Bool, TURNED: Bool, FILL: Bool](
    ptr: I32Ptr, idx: I32Ptr, val: StPtr, u: StPtr, offsets: I32Ptr, columns: I32Ptr, values: StPtr, order: Int64,
    inputs: Int64
):
    """Line r of [[A, U], [0, 0]] (TURNED: of its transpose), the nonzeros of A's line and then those of U's: how many
    there are to offsets[r], 0 after the last line; or (FILL) the entries from offsets[r] on. A: n x n words at val
    (DENSE), or the CSR (ptr, idx, val) of A, turned already when TURNED."""
    var r = _gid()
    var n = Int(order)
    var k = Int(inputs)
    if r > n + k:
        return
    var at = 0
    comptime if FILL:
        if r == n + k:
            return
        at = Int(offsets.unsafe_load(r))
    if r < n:
        comptime if DENSE:
            for c in range(n):
                var v = val.unsafe_load(c * n + r if TURNED else r * n + c)
                if not deq(v, D64_ZERO):
                    comptime if FILL:
                        columns.unsafe_store(at, Int32(c))
                        values.unsafe_store(at, v)
                    at += 1
        else:
            var first = Int(ptr.unsafe_load(r))
            var last = Int(ptr.unsafe_load(r + 1))
            comptime if FILL:
                for e in range(first, last):
                    columns.unsafe_store(at + e - first, idx.unsafe_load(e))
                    values.unsafe_store(at + e - first, val.unsafe_load(e))
            at += last - first
        comptime if not TURNED:
            for c in range(k):
                var v = u.unsafe_load(r * k + c)
                if not deq(v, D64_ZERO):
                    comptime if FILL:
                        columns.unsafe_store(at, Int32(n + c))
                        values.unsafe_store(at, v)
                    at += 1
    elif r < n + k:
        comptime if TURNED:
            for i in range(n):
                var v = u.unsafe_load(i * k + r - n)
                if not deq(v, D64_ZERO):
                    comptime if FILL:
                        columns.unsafe_store(at, Int32(i))
                        values.unsafe_store(at, v)
                    at += 1
    comptime if not FILL:
        offsets.unsafe_store(r, Int32(at))


def series_gather_kernel(src: StPtr, places: I32Ptr, dst: StPtr, count: Int64):
    var e = _gid()
    if e < Int(count):
        dst.unsafe_store(e, src.unsafe_load(Int(places.unsafe_load(e))))


def series_sum_kernel(src: StPtr, places: I32Ptr, starts: I32Ptr, dst: StPtr, count: Int64):
    """Entry e: the values of its places (core/sparse_places.mojo) added in the order they are stored in, as the host's
    admission adds them (decomposition/sparse_matrix64.mojo `_summed`)."""
    var e = _gid()
    if e < Int(count):
        var at = Int(starts.unsafe_load(e))
        var sum = src.unsafe_load(Int(places.unsafe_load(at)))
        for p in range(at + 1, Int(starts.unsafe_load(e + 1))):  # the place's other values
            sum = dadd(sum, src.unsafe_load(Int(places.unsafe_load(p))))
        dst.unsafe_store(e, sum)


def _assembled[DENSE: Bool, TURNED: Bool, DEVICE: Bool](
    ptr: I32Ptr, idx: I32Ptr, val: StPtr, u: StPtr, n: Int, k: Int, mut entries: Int
) raises -> WkWords[DEVICE]:
    """The lines of `series_line_kernel` as a run's matrix, and how many entries it holds. Waits; the caller names the
    sources after it."""
    var ctx = process_ctx[TD_CTX_SLOT]()
    var lines = n + k + 1
    var offsets = StWords[DType.int32, DEVICE](lines, 0, False)
    var sums = ctx.enqueue_create_buffer[DType.int32](frs_scan_blocks(lines))
    var none = StWords[DType.uint64, DEVICE](1)
    ctx.enqueue_function[series_line_kernel[DENSE, TURNED, False]](
        ptr, idx, val, u, offsets.at(), offsets.at(), none.at(), Int64(n), Int64(k), grid_dim=_grid(lines),
        block_dim=GE_TPB)
    frs_exclusive_scan(ctx, offsets.held[0], lines, sums)
    var total = List[Int32](length=1, fill=Int32(0))
    var last = offsets.held[0].create_sub_buffer[DType.int32](lines - 1, 1)
    ctx.enqueue_copy(dst_ptr=total.unsafe_ptr(), src_buf=last)
    ctx.synchronize()
    _ = last^  # read by the copy, `sums` written by the scan, `none` a launch's operand: named after the wait
    _ = sums^
    none.keep()
    entries = Int(total[0])
    var columns = StWords[DType.int32, DEVICE](entries, 0, False)
    var values = StWords[DType.uint64, DEVICE](entries, 0, False)
    ctx.enqueue_function[series_line_kernel[DENSE, TURNED, True]](
        ptr, idx, val, u, offsets.at(), columns.at(), values.at(), Int64(n), Int64(k), grid_dim=_grid(lines),
        block_dim=GE_TPB)
    ctx.synchronize()
    return WkWords[DEVICE](offsets^, columns^, values^)


# ---------------------------------------------------------------- the lines on the host


def _with_input(a: SpCsr, u: List[Float64], k: Int) raises -> SpCsr:
    """[[A, U], [0, 0]], U n x k."""
    var n = a.rows
    var entries = a.nnz()
    for i in range(n * k):  # small-loop(the constant input, a vector or a few)
        if u[i] != 0.0:
            entries += 1
    var made = SpCsr(n + k, n + k, entries)
    var at = 0
    for r in range(n + k):  # small-loop(the rows, copied once a call)
        if r < n:
            for e in range(Int(a.ptr.host[r]), Int(a.ptr.host[r + 1])):
                made.idx.host[at] = a.idx.host[e]
                made.val.host[at] = a.val.host[e]
                at += 1
            for c in range(k):
                if u[r * k + c] != 0.0:
                    made.idx.host[at] = Int32(n + c)
                    made.val.host[at] = dw(u[r * k + c])
                    at += 1
        made.ptr.host[r + 1] = Int32(at)
    return made^


# ---------------------------------------------------------------- the two sides


struct SeriesSides[DEVICE: Bool](Movable):
    """The series' matrix and its transpose on the run's column. `held`: host arrays their uploads read; the caller names
    this value after the next wait."""
    var straight: WkWords[Self.DEVICE]
    var turned: WkWords[Self.DEVICE]
    var order: Int
    var entries: Int
    var held: List[SpCsr]

    def __init__(out self, var a: SpCsr) raises:
        """Of a host matrix."""
        var other = sp_turned(a)
        self.straight = WkWords[Self.DEVICE](a)
        self.turned = WkWords[Self.DEVICE](other)
        self.order = a.rows
        self.entries = a.nnz()
        self.held = List[SpCsr]()
        self.held.append(a^)
        self.held.append(other^)

    def __init__(out self, var straight: WkWords[Self.DEVICE], var turned: WkWords[Self.DEVICE], order: Int, entries: Int):
        """Of the two on the device."""
        self.straight = straight^
        self.turned = turned^
        self.order = order
        self.entries = entries
        self.held = List[SpCsr]()

    def keep(self):
        """Named after the wait."""
        pass


def _full(count: Int) raises:
    if count > _I32_MAX:
        raise Error(String("ValueError: mojolearn.") + _WHO + ": a matrix and its constant input hold at most 2^31 - 1 "
            + "stored entries")


def series_sides[DEVICE: Bool](a: SfArray, u: SfArray, k: Int) raises -> SeriesSides[DEVICE]:
    """The matrix of the n x n A (dense, or a sparse descriptor whose values lie where a.there says) and the n x k U
    (address 0: none)."""
    var n = a.dims[0]
    var added = k if u.address != 0 else 0
    comptime if DEVICE:
        if a.there or (u.there and added > 0):
            return _sides_there[DEVICE](a, u, n, added)
    var matrix = sp_admit(a, _WHO)
    if added > 0:
        _full(matrix.nnz() + n * added)
        matrix = _with_input(matrix, _wide(u), added)
    return SeriesSides[DEVICE](matrix^)


def dense_words[DEVICE: Bool](a: SfArray, turned: Bool, mut entries: Int) raises -> WkWords[DEVICE]:
    """The nonzeros of the dense square A that lies on the device, or (`turned`) of its transpose, as a run's matrix: the
    entries, in the order, that the host's admission makes (decomposition/sparse_matrix64.mojo `sp_admit`). An infinity or a
    NaN is refused. Waits; the host reads one word, `entries`."""
    var n = a.dims[0]
    if n > _I32_MAX // n:
        raise Error("ValueError: mojolearn.sparse.linalg: a dense matrix holds at most 2^31 - 1 elements; give it as a "
            + "sparse matrix")
    _finite(a)
    var numbers = _numbers[DEVICE](a)
    var words = numbers.words()
    var none = StWords[DType.int32, DEVICE](1)
    var beside = StWords[DType.uint64, DEVICE](1)
    if turned:
        var made = _assembled[True, True, DEVICE](none.at(), none.at(), words.at(), beside.at(), n, 0, entries)
        none.keep()  # read by the launches the waits ended
        words.keep()
        numbers.keep()
        beside.keep()
        return made^
    var made = _assembled[True, False, DEVICE](none.at(), none.at(), words.at(), beside.at(), n, 0, entries)
    none.keep()  # (as above)
    words.keep()
    numbers.keep()
    beside.keep()
    return made^


def dense_structure[DEVICE: Bool](a: SfArray) raises -> SpCsr:
    """The dense square A that lies on the device as a factorization reads it: its STRUCTURE on the host, where the ordering
    and the elimination tree are made of it (one counted download: offsets and columns), and its values, float64 words, on the
    device (`SpCsr.there`). Waits."""
    var n = a.dims[0]
    var entries = 0
    var words = dense_words[DEVICE](a, False, entries)
    var made = SpCsr(n, n, 0)
    lent_home_counted()
    sp_fetched(words.ptr, made.ptr.host, n + 1)
    if entries > 0:
        var idx = SpI32(entries, 0, False)
        sp_fetched(words.idx, idx.host, entries)
        st_wait[DEVICE]()
        swap(made.idx, idx)
        made.there.append(words.val.held[0])
    else:
        st_wait[DEVICE]()
    words.ptr.keep()  # read by the copies the wait ended
    return made^


def values_gathered[DEVICE: Bool](src: StPtr, sources: List[Int32], count: Int) raises -> StWords[DType.uint64, DEVICE]:
    """Word e is src[sources[e]], on the device. Waits."""
    comptime if DEVICE:
        var made = StWords[DType.uint64, DEVICE](count, 0, False)
        var list = sp_sent[DType.int32, DEVICE](sources, count)
        process_ctx[TD_CTX_SLOT]().enqueue_function[series_gather_kernel](
            src, list.at(), made.at(), Int64(count), grid_dim=_grid(count), block_dim=GE_TPB)
        st_wait[DEVICE]()
        list.keep()  # read by the launch the wait ended
        return made^
    else:  # (the CPU column's matrices hold their values)
        raise Error("RuntimeError: mojolearn core: a matrix' values on a device in a run on the CPU")


def turned_there[DEVICE: Bool](a: SpCsr) raises -> SpCsr:
    """`sp_turned`; of a matrix whose values lie on the device, with the transpose's own values there beside it. Waits."""
    var made = sp_turned(a)
    comptime if DEVICE:
        if len(a.there) > 0:
            var gathered = values_gathered[DEVICE](
                a.there[0].unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin](), made.sources, a.nnz())
            made.there.append(gathered.held[0])
    return made^


def _sides_there[DEVICE: Bool](a: SfArray, u: SfArray, n: Int, k: Int) raises -> SeriesSides[DEVICE]:
    """`series_sides` with A or U (k columns, 0: none) on the device."""
    var dense = a.there and not sp_given(a)
    if k == 0 and not dense:
        return _sparse_sides[DEVICE](a, n)
    var input = StNumbers[DEVICE](List[Float64](length=1, fill=Float64(0.0)))  # (without a U one word, which no line reads)
    if k > 0:
        input = _numbers[DEVICE](u)
    var beside = input.words()
    var entries = 0
    if dense:
        if n > _I32_MAX // n:
            raise Error("ValueError: mojolearn.sparse.linalg: a dense matrix holds at most 2^31 - 1 elements; give it as a "
                + "sparse matrix")
        _full(n * n + n * k)
        _finite(a)
        var numbers = _numbers[DEVICE](a)
        var words = numbers.words()
        var none = StWords[DType.int32, DEVICE](1)
        var straight = _assembled[True, False, DEVICE](none.at(), none.at(), words.at(), beside.at(), n, k, entries)
        var turned = _assembled[True, True, DEVICE](none.at(), none.at(), words.at(), beside.at(), n, k, entries)
        none.keep()  # read by the launches the waits ended
        words.keep()
        numbers.keep()
        beside.keep()
        input.keep()
        return SeriesSides[DEVICE](straight^, turned^, n + k, entries)
    var sides = _sparse_sides[DEVICE](a, n)
    _full(sides.entries + n * k)
    var straight = _assembled[False, False, DEVICE](
        sides.straight.ptr.at(), sides.straight.idx.at(), sides.straight.val.at(), beside.at(), n, k, entries)
    var turned = _assembled[False, True, DEVICE](
        sides.turned.ptr.at(), sides.turned.idx.at(), sides.turned.val.at(), beside.at(), n, k, entries)
    sides.keep()  # read by the launches the waits ended
    beside.keep()
    input.keep()
    return SeriesSides[DEVICE](straight^, turned^, n + k, entries)


def _sparse_sides[DEVICE: Bool](a: SfArray, n: Int) raises -> SeriesSides[DEVICE]:
    """A alone: a host matrix, or a sparse one whose values lie on the device."""
    if not a.there:
        return SeriesSides[DEVICE](sp_admit(a, _WHO))
    if sparse_desc_read(a.address, n, n, _WHO).nnz == 0:
        return SeriesSides[DEVICE](SpCsr(n, n, 0))
    var entries = 0
    var both = sparse_pair[DEVICE](a, _WHO, entries)
    var turned = both.pop()
    var straight = both.pop()
    return SeriesSides[DEVICE](straight^, turned^, n, entries)


def sparse_pair[DEVICE: Bool](a: SfArray, who: String, mut entries: Int) raises -> List[WkWords[DEVICE]]:
    """`sparse_words` of the matrix and then of its transpose, by one admission; how many entries each holds. Waits."""
    var by_columns = False
    var values = StWords[DType.uint64, DEVICE](1, 0, False)  # (`_sparse_lying` makes them)
    var given = _sparse_lying[DEVICE](a, a.dims[0], a.dims[1], who, values, by_columns)
    entries = given.nnz()
    var places = SpI32(entries, 0, False)
    var other = sp_turned_places(given, places)
    var gathered = StWords[DType.uint64, DEVICE](entries, 0, False)
    var list = sp_sent[DType.int32, DEVICE](places.host, entries)
    process_ctx[TD_CTX_SLOT]().enqueue_function[series_gather_kernel](
        values.at(), list.at(), gathered.at(), Int64(entries), grid_dim=_grid(entries), block_dim=GE_TPB)
    var as_given = _run_words[DEVICE](given, values^)
    var as_turned = _run_words[DEVICE](other, gathered^)
    st_wait[DEVICE]()
    given.ptr.keep()  # read by the uploads and the launch the wait ended
    other.ptr.keep()
    places.keep()
    list.keep()
    var both = List[WkWords[DEVICE]]()
    if by_columns:
        both.append(as_turned^)
        both.append(as_given^)
    else:
        both.append(as_given^)
        both.append(as_turned^)
    return both^


def _run_words[DEVICE: Bool](a: SpCsr, var values: StWords[DType.uint64, DEVICE]) raises -> WkWords[DEVICE]:
    """The run's matrix of `a`'s structure, uploaded, and values on the column. The caller names `a` after the next wait."""
    var entries = a.nnz()
    return WkWords[DEVICE](
        sp_sent[DType.int32, DEVICE](a.ptr.host, a.rows + 1), sp_sent[DType.int32, DEVICE](a.idx.host, entries), values^)


def sparse_words[DEVICE: Bool](a: SfArray, who: String, turned: Bool, mut lines: SpCsr) raises -> WkWords[DEVICE]:
    """(audit w1303) A sparse matrix of at least one stored entry whose values lie on the device, or (`turned`) its transpose, as a run's
    matrix: the entries, in the order, that the host's admission makes (decomposition/sparse_matrix64.mojo `sp_admit`), the index
    arrays, which are host arrays, put in order there and no value read there. `lines`: its structure, for the run's sizes. Waits."""
    var by_columns = False
    var values = StWords[DType.uint64, DEVICE](1, 0, False)  # (`_sparse_lying` makes them)
    var given = _sparse_lying[DEVICE](a, a.dims[0], a.dims[1], who, values, by_columns)
    if by_columns != turned:
        var places = SpI32(given.nnz(), 0, False)
        var other = sp_turned_places(given, places)
        var gathered = values_gathered[DEVICE](values.at(), places.host, given.nnz())
        values.keep()  # read by the launch the wait ended
        swap(values, gathered)
        swap(given, other)
    var made = _run_words[DEVICE](given, values^)
    st_wait[DEVICE]()
    given.ptr.keep()  # read by the uploads the wait ended
    swap(lines, given)
    return made^


def sparse_structure[DEVICE: Bool](a: SfArray, who: String, turned: Bool) raises -> SpCsr:
    """(audit w1303) `dense_structure`'s twin for a sparse matrix of at least one stored entry whose values lie on the device: its
    structure, made of its index arrays, which are host arrays, and its values left there; or (`turned`: a solve's right sides) its
    transpose's. Waits."""
    var by_columns = False
    var values = StWords[DType.uint64, DEVICE](1, 0, False)  # (`_sparse_lying` makes them)
    var given = _sparse_lying[DEVICE](a, a.dims[0], a.dims[1], who, values, by_columns)
    if by_columns != turned:
        var places = SpI32(given.nnz(), 0, False)
        var other = sp_turned_places(given, places)
        var gathered = values_gathered[DEVICE](values.at(), places.host, given.nnz())
        values.keep()  # read by the launch the wait ended
        swap(values, gathered)
        swap(given, other)
    given.there.append(values.held[0])
    return given^


def _sparse_lying[DEVICE: Bool](a: SfArray, rows: Int, cols: Int, who: String, mut values: StWords[DType.uint64, DEVICE],
                                mut by_columns: Bool) raises -> SpCsr:
    """The structure of the rows x cols matrix `a`, a sparse descriptor of at least one entry whose values lie on the device, each row's
    columns ascending and none twice, and its values in that order in `values`, on the device; or (`by_columns`) the same of its
    transpose. Waits."""
    var d = sparse_desc_read(a.address, rows, cols, who)
    var extents: List[Int] = [d.nnz]
    var stored = SfArray(d.data, d.data_dtype, extents^, True)
    var numbers = _numbers[DEVICE](stored)
    var own = numbers.words()
    swap(values, own)
    var given = SpCsr(rows, cols, 0)
    var entries = d.nnz
    by_columns = False
    var ordered = False
    if d.layout != SPARSE_COO:
        # a CSC's arrays are the CSR arrays of the transpose
        var lines = d.copy()
        lines.layout = SPARSE_CSR
        if d.layout == SPARSE_CSC:
            lines.rows = cols
            lines.cols = rows
        var admitted = sparse_admit_csr32(lines, who, False, False, False)
        ordered = csr_rows_ascending(admitted.block[0], admitted.block[1], lines.rows)
        if ordered:
            by_columns = d.layout == SPARSE_CSC
            given = SpCsr(lines.rows, lines.cols, 0)
            given.ptr.load(admitted.block[0], lines.rows + 1)
            var idx = SpI32(entries, 0, False)
            idx.load(admitted.block[1], entries)
            swap(given.idx, idx)
        _ = admitted^  # read through its addresses above
    if not ordered:
        var merged = SparsePlaces(d, who)
        entries = merged.entries
        var made = StWords[DType.uint64, DEVICE](entries, 0, False)
        var sources = sp_sent[DType.int32, DEVICE](merged.places, d.nnz)
        var starts = sp_sent[DType.int32, DEVICE](merged.starts, entries + 1)
        process_ctx[TD_CTX_SLOT]().enqueue_function[series_sum_kernel](
            values.at(), sources.at(), starts.at(), made.at(), Int64(entries), grid_dim=_grid(entries), block_dim=GE_TPB)
        st_wait[DEVICE]()
        sources.keep()  # read by the launch the wait ended, as the caller's values are
        starts.keep()
        values.keep()
        swap(values, made)
        swap(given.ptr.host, merged.offsets)
        var idx = SpI32(entries, 0, False)
        swap(idx.host, merged.columns)
        swap(given.idx, idx)
        _ = merged^
        # (the sums, as the host's admission reads them: a sum can overflow, and one of an infinity or a NaN is not finite)
        var sums: List[Int] = [entries]
        stored = SfArray(Int(values.at()), FN_F64, sums^, True)
    _finite(stored)  # (after the structure's refusals, as the host's admission has them; it waits)
    values.keep()
    numbers.keep()
    return given^
