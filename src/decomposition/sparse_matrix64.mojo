# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SPARSE MATRIX OF A DIRECT SOLVE (lane w786, 2026-12-23): sparse.linalg's spsolve, splu, spilu, factorized,
spsolve_triangular, inv, expm, norm, onenormest and expm_multiply read a CSR, CSC or COO matrix, or a dense array (its
nonzeros), as ONE form: a CSR with float64 values whose columns ascend strictly in every row, repeated entries summed in
stored order (SciPy's sum_duplicates).

The structure is checked and its index words are narrowed by the core's one sparse admission (core/sparse_admit.mojo);
the grouping of entries by row is its counting sort (core/sparse_coo_csr_impl.mojo), taken with the entries' positions
because that module's values are float32 and a direct solve's are float64. A stored zero stays an entry, as in SciPy.

Host code at the call's admission and at the packing of its answer, once a call, every pass over rows or entries split
over the host's cores. A host list a task writes is a `StWords[T, False]` (decomposition/structured_run.mojo), whose
`at()` is its words' pointer. State: none."""
from core.d64_words import D64_ZERO, dadd, dfrom_f32, dw, dv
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


struct SpCsr(Movable):
    """A CSR matrix: `ptr` rows + 1 offsets, `idx` the columns, `val` the values as float64 words."""
    var rows: Int
    var cols: Int
    var ptr: SpI32
    var idx: SpI32
    var val: SpD64

    def __init__(out self, rows: Int, cols: Int, entries: Int) raises:
        """Offsets 0; the entries are the caller's to write."""
        self.rows = rows
        self.cols = cols
        self.ptr = SpI32(rows + 1)
        self.idx = SpI32(entries, 0, False)
        self.val = SpD64(entries, 0, False)

    def nnz(self) -> Int:
        return Int(self.ptr.host[self.rows])


def sp_given(x: SfArray) -> Bool:
    """The array is a sparse matrix."""
    return (x.dtype & SPARSE_LAYOUT_BIT) != 0


def sp_tasks(items: Int, work: Int) -> Int:
    return max(host_predict_task_count_work(items, work), 1)


def _values64(address: Int, dtype: Int, count: Int, who: String) raises -> SpD64:
    """`count` stored values as float64 words; a pattern matrix (address 0) is all ones."""
    var held = SpD64(count, 0, False)
    var dst = held.at()
    var tasks = sp_tasks(count, count)
    var chunk = host_predict_chunk(count, tasks)
    if address == 0:

        def ones(t: Int) {imm dst, imm count, imm chunk}:
            for e in range(t * chunk, min((t + 1) * chunk, count)):  # parallel: this task's entries
                dst[e] = dw(1.0)

        host_parallelize(ones, tasks)
        return held^
    var dims: List[Int] = [count]
    if dtype == FN_F32 or dtype == FN_F64 or dtype == FN_I32 or dtype == FN_I64:
        var wide = _wide(SfArray(address, dtype, dims^))
        held.load(Int(wide.unsafe_ptr()), count)
        _ = len(wide)  # read through its address above
        return held^
    if (dtype != MEMBER_F16 and dtype != MEMBER_I8 and dtype != MEMBER_I16 and dtype != FN_U8 and dtype != MEMBER_U16
            and dtype != MEMBER_BOOL):
        raise Error("TypeError: mojolearn." + who + ": the matrix' values are float32, float64, int32, int64 or a "
            + "narrower number; convert them to float64")
    # (every number of these types is a float32 number)
    var narrow = fn_as_f32(FnArray(address, dtype, dims^))
    var src = StWords[DType.float32, False](count, narrow.address, False)
    _ = len(narrow.held)  # read through its address above
    var sp = src.at()

    def widen(t: Int) {imm sp, imm dst, imm count, imm chunk}:
        for e in range(t * chunk, min((t + 1) * chunk, count)):  # parallel: this task's entries
            dst[e] = dfrom_f32(sp[e])

    host_parallelize(widen, tasks)
    src.keep()
    return held^


def _gathered(src: SpD64, places: SpI32, count: Int) raises -> SpD64:
    """The values in the order `places` names them."""
    var made = SpD64(count, 0, False)
    var sp = src.at()
    var pp = places.at()
    var dp = made.at()
    var tasks = sp_tasks(count, count)
    var chunk = host_predict_chunk(count, tasks)

    def part(t: Int) {imm sp, imm pp, imm dp, imm count, imm chunk}:
        for e in range(t * chunk, min((t + 1) * chunk, count)):  # parallel: this task's entries
            dp[e] = sp[Int(pp[e])]

    host_parallelize(part, tasks)
    return made^


def sp_turned(a: SpCsr) raises -> SpCsr:
    """A^T. A row's columns ascend whatever the order inside A's rows, and equal places keep A's order."""
    var entries = a.nnz()
    var made = SpCsr(a.cols, a.rows, entries)
    if entries == 0:
        return made^
    var places = SpI32(entries, 0, False)
    if sparse_csc_to_csr[True](a.cols, a.rows, entries, Int(a.ptr.at()), Int(a.idx.at()), 0, Int(made.ptr.at()),
                               Int(made.idx.at()), 0, Int(places.at())) != 0:
        raise Error("ValueError: mojolearn.sparse.linalg: a sparse matrix holds at most 2^31 - 1 stored entries")
    var values = _gathered(a.val, places, entries)
    swap(made.val, values)
    places.keep()
    return made^


def _summed(var a: SpCsr) raises -> SpCsr:
    """`a`, whose rows' columns ascend, with equal neighbours made one entry, their values added in order."""
    if a.nnz() == 0 or csr_rows_ascending(Int(a.ptr.at()), Int(a.idx.at()), a.rows):
        return a^
    var made = SpCsr(a.rows, a.cols, a.nnz())
    var pp = a.ptr.at()
    var ip = a.idx.at()
    var vp = a.val.at()
    var op = made.ptr.at()
    var oi = made.idx.at()
    var ov = made.val.at()
    var rows = a.rows
    var tasks = sp_tasks(rows, a.nnz() + rows)
    var chunk = host_predict_chunk(rows, tasks)

    def count(t: Int) {imm pp, imm ip, imm op, imm rows, imm chunk}:
        for r in range(t * chunk, min((t + 1) * chunk, rows)):  # parallel: this task's rows
            var kept = 0
            for e in range(Int(pp[r]), Int(pp[r + 1])):
                if e == Int(pp[r]) or ip[e] != ip[e - 1]:
                    kept += 1
            op[r + 1] = Int32(kept)

    host_parallelize(count, tasks)
    for r in range(rows):  # driver-loop: prefix sum over rows (serial by nature: each offset needs the previous)
        made.ptr.host[r + 1] += made.ptr.host[r]

    def fill(t: Int) {imm pp, imm ip, imm vp, imm op, imm oi, imm ov, imm rows, imm chunk}:
        for r in range(t * chunk, min((t + 1) * chunk, rows)):  # parallel: this task's rows
            var at = Int(op[r]) - 1
            for e in range(Int(pp[r]), Int(pp[r + 1])):
                if e == Int(pp[r]) or ip[e] != ip[e - 1]:
                    at += 1
                    oi[at] = ip[e]
                    ov[at] = vp[e]
                else:
                    ov[at] = dadd(ov[at], vp[e])

    host_parallelize(fill, tasks)
    a.ptr.keep()  # read through their words above
    return made^


def sp_ordered(var a: SpCsr) raises -> SpCsr:
    """`a` with every row's columns strictly ascending."""
    if a.nnz() == 0 or csr_rows_ascending(Int(a.ptr.at()), Int(a.idx.at()), a.rows):
        return a^
    return sp_turned(_summed(sp_turned(a)))


def _of_dense(x: SfArray, rows: Int, cols: Int) raises -> SpCsr:
    """The nonzeros of a dense array (a NaN is one, and is refused with the infinities)."""
    if rows > 0 and cols > _I32_MAX // rows:
        raise Error("ValueError: mojolearn.sparse.linalg: a dense matrix holds at most 2^31 - 1 elements; give it as a "
            + "sparse matrix")
    var words = _values64(x.address, x.dtype, rows * cols, String("sparse.linalg")) if rows * cols > 0 else SpD64(1)
    var wp = words.at()
    var first = SpI32(rows + 1)
    var fp = first.at()
    var tasks = sp_tasks(rows, rows * cols)
    var chunk = host_predict_chunk(rows, tasks)

    def count(t: Int) {imm wp, imm fp, imm rows, imm cols, imm chunk}:
        for r in range(t * chunk, min((t + 1) * chunk, rows)):  # parallel: this task's rows
            var kept = 0
            for c in range(cols):
                if dv(wp[r * cols + c]) != 0.0:
                    kept += 1
            fp[r + 1] = Int32(kept)

    if rows > 0:
        host_parallelize(count, tasks)
    for r in range(rows):  # driver-loop: prefix sum over rows (serial by nature: each offset needs the previous)
        first.host[r + 1] += first.host[r]
    var made = SpCsr(rows, cols, Int(first.host[rows]))
    var ip = made.idx.at()
    var vp = made.val.at()

    def fill(t: Int) {imm wp, imm fp, imm ip, imm vp, imm rows, imm cols, imm chunk}:
        for r in range(t * chunk, min((t + 1) * chunk, rows)):  # parallel: this task's rows
            var at = Int(fp[r])
            for c in range(cols):
                if dv(wp[r * cols + c]) != 0.0:
                    ip[at] = Int32(c)
                    vp[at] = wp[r * cols + c]
                    at += 1

    if rows > 0:
        host_parallelize(fill, tasks)
    swap(made.ptr, first)
    words.keep()
    return made^


def sp_admit(x: SfArray, who: String) raises -> SpCsr:
    """The matrix `x` (module note); `who` names the function in a refusal. An infinity or a NaN is refused."""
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
            places.keep()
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
    if entries > 0:
        var dims: List[Int] = [entries]
        _finite(SfArray(Int(made.val.at()), FN_F64, dims^))
    made.val.keep()
    return made^


def sp_line_sums(a: SpCsr) raises -> SpD64:
    """The sum of magnitudes of every row, in stored order (at least one word)."""
    var sums = SpD64(a.rows)
    var pp = a.ptr.at()
    var vp = a.val.at()
    var sp = sums.at()
    var rows = a.rows
    var tasks = sp_tasks(rows, a.nnz() + rows)
    var chunk = host_predict_chunk(rows, tasks)

    def part(t: Int) {imm pp, imm vp, imm sp, imm rows, imm chunk}:
        for r in range(t * chunk, min((t + 1) * chunk, rows)):  # parallel: this task's rows
            var total = D64_ZERO
            for e in range(Int(pp[r]), Int(pp[r + 1])):
                total = dadd(total, dw(abs(dv(vp[e]))))
            sp[r] = total

    if rows > 0:
        host_parallelize(part, tasks)
    return sums^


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
    var offsets = _field(fields, name + ".indptr", FN_I64, a.rows + 1)
    wide.store(offsets, a.rows + 1)
    var columns = _field(fields, name + ".indices", FN_I32, entries)
    var values = _field(fields, name + ".data", FN_F32 if single else FN_F64, entries)
    if entries > 0:
        a.idx.store(columns, entries)
        sp_words(a.val.at(), entries, values, single)
    var shape = StWords[DType.int64, False](2)
    shape.host[0] = Int64(a.rows)
    shape.host[1] = Int64(a.cols)
    var extents = _field(fields, name + ".shape", FN_I64, 2)
    shape.store(extents, 2)


def sp_words(src: MutPointer[UInt64, MutAnyOrigin], count: Int, dst: Int, single: Bool) raises:
    """`count` float64 words to the answer at `dst`, each rounded once to float32 when `single`."""
    if single:
        po_run[DType.uint32, False](src, count, dst)
    else:
        po_run[DType.uint64, False](src, count, dst)
