# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SPARSE MATRIX OF A DIRECT SOLVE (lanes w786 and w791, 2026-12-23): sparse.linalg's direct solves, matrix functions
and norms read a CSR, CSC or COO matrix, or a dense array (its nonzeros), as ONE form: a CSR with float64 values whose
columns ascend strictly in every row, repeated entries summed in stored order (SciPy's sum_duplicates).

The structure is checked and its index words are narrowed by the core's one sparse admission (core/sparse_admit.mojo);
the grouping of entries by row is its counting sort (core/sparse_coo_csr_impl.mojo), taken with the entries' positions
because that module's values are float32 and a direct solve's are float64. A stored zero stays an entry, as in SciPy.

Host code at the call's admission and at the packing of its answer, once a call, every pass over rows or entries split
over the host's cores; its tasks read and write the lists themselves. State: none.

ADDRESSES. The core's admission, its counting sort and a copy to a device take addresses. They are taken here alone, in
the forms the other files call: `sp_sent`, `sp_send` (and their `64` forms, of doubles) and `sp_fetched` between a list and
a run's words, `sp_turned`, `sp_ordered` and `sp_admit`. A list a copy reads is named by its caller after the wait that follows."""
from max.gpu.host import DeviceBuffer
from core.d64_words import D64, D64_ZERO, dadd, dfrom_f32, dw, dv
from core.decomp_csr_impl import csr_rows_ascending
from core.fn_entry_kit import FN_F32, FN_F64, FN_I32, FN_I64, FN_U8, FnArray, FnResult, fn_as_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.member_dtypes import MEMBER_BOOL, MEMBER_F16, MEMBER_I8, MEMBER_I16, MEMBER_U16
from core.sparse_admit import (
    SPARSE_COO, SPARSE_CSC, SPARSE_CSR, SPARSE_LAYOUT_BIT, SparseDesc, _coo_bounds_text, _index_words, sparse_admit_csr32,
    sparse_desc_read,
)
from core.sparse_coo_csr_impl import sparse_coo_to_csr_of, sparse_csc_to_csr
from decomposition.structured_fn_entry import SfArray, _finite, _wide
from decomposition.structured_run import StWords, po_run

comptime SpI32 = StWords[DType.int32, False]
comptime SpD64 = StWords[DType.uint64, False]

comptime _I32_MAX = 2147483647


# ---------------------------------------------------------------- a list and a run's words


def sp_sent[T: DType, DEVICE: Bool](src: List[Scalar[T]], count: Int) raises -> StWords[T, DEVICE]:
    """The first `count` words of `src` as words of the run's column."""
    return StWords[T, DEVICE](count, Int(src.unsafe_ptr()))


def sp_sent64[DEVICE: Bool](src: List[Float64], count: Int) raises -> StWords[DType.uint64, DEVICE]:
    """The same of doubles, as their words."""
    return StWords[DType.uint64, DEVICE](count, Int(src.unsafe_ptr()))


def sp_send[T: DType, DEVICE: Bool](mut dst: StWords[T, DEVICE], src: List[Scalar[T]], count: Int, offset: Int = 0) raises:
    """The first `count` words of `src` to the run's words from `offset` on."""
    dst.load(Int(src.unsafe_ptr()), count, offset)


def sp_send64[DEVICE: Bool](mut dst: StWords[DType.uint64, DEVICE], src: List[Float64], count: Int) raises:
    """The first `count` doubles of `src` to the run's words, as their words."""
    dst.load(Int(src.unsafe_ptr()), count)


def sp_fetched[T: DType, DEVICE: Bool](mut src: StWords[T, DEVICE], mut dst: List[Scalar[T]], count: Int) raises:
    """The run's first `count` words to `dst` (there after the run's wait)."""
    src.store(Int(dst.unsafe_ptr()), count)


struct SpCsr(Movable):
    """A CSR matrix: `ptr` rows + 1 offsets, `idx` the columns, `val` the values as float64 words. Of a matrix on the device
    `val` holds none: `there` is the one buffer of them, and of its transpose `sources[e]` says which of them entry e has
    (`sp_turned`), for the two factorizations, which place A's values on the device (decomposition/sparse_series.mojo
    `dense_structure`, and `turned_there`, whose transpose has its own buffer too). The buffer may be longer than the matrix has
    entries."""
    var rows: Int
    var cols: Int
    var ptr: SpI32
    var idx: SpI32
    var val: SpD64
    var there: List[DeviceBuffer[DType.uint64]]
    var sources: List[Int32]

    def __init__(out self, rows: Int, cols: Int, entries: Int) raises:
        """Offsets 0; the entries are the caller's to write."""
        self.there = List[DeviceBuffer[DType.uint64]]()
        self.sources = List[Int32]()
        self.rows = rows
        self.cols = cols
        self.ptr = SpI32(rows + 1)
        self.idx = SpI32(entries, 0, False)
        self.val = SpD64(entries, 0, False)

    def nnz(self) -> Int:
        return Int(self.ptr.host[self.rows])


def sp_values[DEVICE: Bool](a: SpCsr) raises -> StWords[DType.uint64, DEVICE]:
    """`a`'s values as a run's words: uploaded (the caller names `a` after the next wait), or the buffer that holds them."""
    if DEVICE and len(a.there) > 0:
        return StWords[DType.uint64, DEVICE](a.there[0])
    return sp_sent[DType.uint64, DEVICE](a.val.host, a.nnz())


def sp_identity(n: Int) raises -> SpCsr:
    """The n x n identity."""
    var ones = SpCsr(n, n, n)
    for r in range(n):  # small-loop(the identity's entries)
        ones.ptr.host[r + 1] = Int32(r + 1)
        ones.idx.host[r] = Int32(r)
        ones.val.host[r] = dw(1.0)
    return ones^


def sp_given(x: SfArray) -> Bool:
    """The array is a sparse matrix."""
    return (x.dtype & SPARSE_LAYOUT_BIT) != 0


def sp_tasks(items: Int, work: Int) -> Int:
    return max(host_predict_task_count_work(items, work), 1)


def _values64(address: Int, dtype: Int, count: Int, who: String) raises -> SpD64:
    """`count` stored values as float64 words; a pattern matrix (address 0) is all ones."""
    if address == 0:
        var ones = SpD64(1)
        ones.count = max(count, 1)
        ones.host = List[D64](length=ones.count, fill=dw(1.0))
        return ones^
    var held = SpD64(count, 0, False)
    var tasks = sp_tasks(count, count)
    var chunk = host_predict_chunk(count, tasks)
    var dims: List[Int] = [count]
    if dtype == FN_F32 or dtype == FN_F64 or dtype == FN_I32 or dtype == FN_I64:
        var wide = _wide(SfArray(address, dtype, dims^))

        def words(t: Int) {mut held, imm wide, imm count, imm chunk}:
            for e in range(t * chunk, min((t + 1) * chunk, count)):  # parallel: this task's entries
                held.host[e] = dw(wide[e])

        host_parallelize(words, tasks)
        return held^
    if (dtype != MEMBER_F16 and dtype != MEMBER_I8 and dtype != MEMBER_I16 and dtype != FN_U8 and dtype != MEMBER_U16
            and dtype != MEMBER_BOOL):
        raise Error("TypeError: mojolearn." + who + ": the matrix' values are float32, float64, int32, int64 or a "
            + "narrower number; convert them to float64")
    # (every number of these types is a float32 number; the cast's words are its own, none of them being float32)
    var narrow = fn_as_f32(FnArray(address, dtype, dims^))

    def widen(t: Int) {mut held, imm narrow, imm count, imm chunk}:
        for e in range(t * chunk, min((t + 1) * chunk, count)):  # parallel: this task's entries
            held.host[e] = dfrom_f32(narrow.held[e])

    host_parallelize(widen, tasks)
    return held^


def _gathered(src: SpD64, places: SpI32, count: Int) raises -> SpD64:
    """The values in the order `places` names them."""
    var made = SpD64(count, 0, False)
    var tasks = sp_tasks(count, count)
    var chunk = host_predict_chunk(count, tasks)

    def part(t: Int) {mut made, imm src, imm places, imm count, imm chunk}:
        for e in range(t * chunk, min((t + 1) * chunk, count)):  # parallel: this task's entries
            made.host[e] = src.host[Int(places.host[e])]

    host_parallelize(part, tasks)
    return made^


def _ascending(a: SpCsr) -> Bool:
    """Every row's columns ascend strictly."""
    return a.nnz() == 0 or csr_rows_ascending(Int(a.ptr.at()), Int(a.idx.at()), a.rows)


def sp_turned_places(a: SpCsr, mut places: SpI32) raises -> SpCsr:
    """The structure of A^T, A of at least one entry, no value read: entry e of A^T is A's entry places[e]."""
    var entries = a.nnz()
    var made = SpCsr(a.cols, a.rows, 0)
    var idx = SpI32(entries, 0, False)
    swap(made.idx, idx)
    if sparse_csc_to_csr[True](a.cols, a.rows, entries, Int(a.ptr.at()), Int(a.idx.at()), 0, Int(made.ptr.at()),
                               Int(made.idx.at()), 0, Int(places.at())) != 0:
        raise Error("ValueError: mojolearn.sparse.linalg: a sparse matrix holds at most 2^31 - 1 stored entries")
    return made^


def sp_turned(a: SpCsr) raises -> SpCsr:
    """A^T. A row's columns ascend whatever the order inside A's rows, and equal places keep A's order."""
    var entries = a.nnz()
    if entries == 0:
        return SpCsr(a.cols, a.rows, 0)
    var places = SpI32(entries, 0, False)
    var made = sp_turned_places(a, places)
    if len(a.there) > 0:  # (its values are on the device: where each of the transpose's stands among them)
        swap(made.sources, places.host)
        return made^
    var values = _gathered(a.val, places, entries)
    swap(made.val, values)
    return made^


def _summed(var a: SpCsr) raises -> SpCsr:
    """`a`, whose rows' columns ascend, with equal neighbours made one entry, their values added in order."""
    if _ascending(a):
        return a^
    var made = SpCsr(a.rows, a.cols, a.nnz())
    var rows = a.rows
    var tasks = sp_tasks(rows, a.nnz() + rows)
    var chunk = host_predict_chunk(rows, tasks)

    def count(t: Int) {mut made, imm a, imm rows, imm chunk}:
        for r in range(t * chunk, min((t + 1) * chunk, rows)):  # parallel: this task's rows
            var kept = 0
            var first = Int(a.ptr.host[r])
            for e in range(first, Int(a.ptr.host[r + 1])):
                if e == first or a.idx.host[e] != a.idx.host[e - 1]:
                    kept += 1
            made.ptr.host[r + 1] = Int32(kept)

    host_parallelize(count, tasks)
    for r in range(rows):  # driver-loop: prefix sum over rows (serial by nature: each offset needs the previous)
        made.ptr.host[r + 1] += made.ptr.host[r]

    def fill(t: Int) {mut made, imm a, imm rows, imm chunk}:
        for r in range(t * chunk, min((t + 1) * chunk, rows)):  # parallel: this task's rows
            var at = Int(made.ptr.host[r]) - 1
            var first = Int(a.ptr.host[r])
            for e in range(first, Int(a.ptr.host[r + 1])):
                if e == first or a.idx.host[e] != a.idx.host[e - 1]:
                    at += 1
                    made.idx.host[at] = a.idx.host[e]
                    made.val.host[at] = a.val.host[e]
                else:
                    made.val.host[at] = dadd(made.val.host[at], a.val.host[e])

    host_parallelize(fill, tasks)
    return made^


def sp_ordered(var a: SpCsr) raises -> SpCsr:
    """`a` with every row's columns strictly ascending."""
    if _ascending(a):
        return a^
    return sp_turned(_summed(sp_turned(a)))


def _of_words(words: SpD64, rows: Int, cols: Int) raises -> SpCsr:
    """The nonzeros of the rows x cols words (a NaN is one)."""
    var made = SpCsr(rows, cols, 0)
    if rows == 0:
        return made^
    var tasks = sp_tasks(rows, rows * cols)
    var chunk = host_predict_chunk(rows, tasks)

    def count(t: Int) {mut made, imm words, imm rows, imm cols, imm chunk}:
        for r in range(t * chunk, min((t + 1) * chunk, rows)):  # parallel: this task's rows
            var kept = 0
            for c in range(cols):
                if dv(words.host[r * cols + c]) != 0.0:
                    kept += 1
            made.ptr.host[r + 1] = Int32(kept)

    host_parallelize(count, tasks)
    for r in range(rows):  # driver-loop: prefix sum over rows (serial by nature: each offset needs the previous)
        made.ptr.host[r + 1] += made.ptr.host[r]
    var idx = SpI32(made.nnz(), 0, False)
    var val = SpD64(made.nnz(), 0, False)
    swap(made.idx, idx)
    swap(made.val, val)

    def fill(t: Int) {mut made, imm words, imm rows, imm cols, imm chunk}:
        for r in range(t * chunk, min((t + 1) * chunk, rows)):  # parallel: this task's rows
            var at = Int(made.ptr.host[r])
            for c in range(cols):
                if dv(words.host[r * cols + c]) != 0.0:
                    made.idx.host[at] = Int32(c)
                    made.val.host[at] = words.host[r * cols + c]
                    at += 1

    host_parallelize(fill, tasks)
    return made^


def _of_dense(x: SfArray, rows: Int, cols: Int) raises -> SpCsr:
    """The nonzeros of a dense array (a NaN is one, and is refused with the infinities)."""
    if rows > 0 and cols > _I32_MAX // rows:
        raise Error("ValueError: mojolearn.sparse.linalg: a dense matrix holds at most 2^31 - 1 elements; give it as a "
            + "sparse matrix")
    if rows * cols == 0:
        return SpCsr(rows, cols, 0)
    return _of_words(_values64(x.address, x.dtype, rows * cols, String("sparse.linalg")), rows, cols)


def sp_admit(x: SfArray, who: String, finite: Bool = True) raises -> SpCsr:
    """The matrix `x` (module note); `who` names the function in a refusal. An infinity or a NaN is refused unless the
    caller reads the structure alone (`finite` False)."""
    if x.rank() != 2:
        raise Error("ValueError: mojolearn." + who + ": the matrix has two dimensions, got " + String(x.rank()))
    var rows = x.dims[0]
    var cols = x.dims[1]
    var made: SpCsr
    if not sp_given(x):
        made = _of_dense(x, rows, cols)
    else:
        var d = sparse_desc_read(x.address, rows, cols, who)
        if d.nnz == 0 or rows == 0 or cols == 0:
            return SpCsr(rows, cols, 0)
        var values = _values64(d.data, d.data_dtype, d.nnz, who)
        if d.layout == SPARSE_COO:
            var held_r = List[Int32]()
            var held_c = List[Int32]()
            var r_at = _index_words(d.pointers, d.pointer_dtype, d.nnz, d.shift(), held_r, who)
            var c_at = _index_words(d.indices, d.index_dtype, d.nnz, d.shift(), held_c, who)
            made = SpCsr(rows, cols, d.nnz)
            var places = SpI32(d.nnz, 0, False)
            if sparse_coo_to_csr_of[True](rows, cols, d.nnz, r_at, c_at, 0, Int(made.ptr.at()), Int(made.idx.at()), 0,
                                          Int(places.at())) != 0:
                raise Error(_coo_bounds_text(who, rows, cols))
            _ = len(held_r)  # read through their addresses above
            _ = len(held_c)
            var grouped = _gathered(values, places, d.nnz)
            swap(made.val, grouped)
            made = sp_ordered(made^)
        else:
            # a CSC's arrays are the CSR arrays of the transpose
            var lines = d.copy()
            lines.layout = SPARSE_CSR
            if d.layout == SPARSE_CSC:
                lines.rows = cols
                lines.cols = rows
            var held = sparse_admit_csr32(lines, who, False, False, False)
            made = SpCsr(lines.rows, lines.cols, d.nnz)
            made.ptr.load(held.block[0], lines.rows + 1)
            made.idx.load(held.block[1], d.nnz)
            _ = held^  # read through its addresses above
            swap(made.val, values)
            if d.layout == SPARSE_CSC:
                made = _summed(sp_turned(made))
            else:
                made = sp_ordered(made^)
    var entries = made.nnz()
    if finite and entries > 0:
        var dims: List[Int] = [entries]
        _finite(SfArray(Int(made.val.at()), FN_F64, dims^))
    return made^


# ---------------------------------------------------------------- the answers


def _field(mut fields: FnResult, name: String, dtype: Int, count: Int) raises -> Int:
    """A new vector field: where its words go."""
    var which = fields.named(name.copy(), dtype)
    var extents: List[Int] = [count]
    return fields.alloc(which, extents)


def sp_fields(mut fields: FnResult, name: String, mut a: SpCsr, single: Bool) raises:
    """`a` as the four fields of a sparse answer (docs/plans/C_LIBRARY_SPARSE_INPUT.md 2.6): int64 offsets, int32
    columns, float32 (`single`) or float64 values, the shape."""
    var entries = a.nnz()
    var wide = StWords[DType.int64, False](a.rows + 1)
    for r in range(a.rows + 1):  # small-loop(one widening a row, packing the answer)
        wide.host[r] = Int64(a.ptr.host[r])
    wide.store(_field(fields, name + ".indptr", FN_I64, a.rows + 1), a.rows + 1)
    var columns = _field(fields, name + ".indices", FN_I32, entries)
    var values = _field(fields, name + ".data", FN_F32 if single else FN_F64, entries)
    if entries > 0:
        a.idx.store(columns, entries)
        sp_words(a.val, entries, values, single)
    var shape = StWords[DType.int64, False](2)
    shape.host[0] = Int64(a.rows)
    shape.host[1] = Int64(a.cols)
    shape.store(_field(fields, name + ".shape", FN_I64, 2), 2)


def sp_words[DEVICE: Bool](src: StWords[DType.uint64, DEVICE], count: Int, dst: Int, single: Bool, there: Bool = False) raises:
    """The run's first `count` float64 words to the answer at `dst` (there: the answer's own device words), each rounded
    once to float32 when `single`. Waits."""
    if single:
        po_run[DType.uint32, DEVICE](src.at(), count, dst, there=there)
    else:
        po_run[DType.uint64, DEVICE](src.at(), count, dst, there=there)
    src.keep()  # read by the launch the wait ended
