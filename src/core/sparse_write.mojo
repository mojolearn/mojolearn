# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SPARSE MATRIX WRITTEN IN THE CALLER'S OWN FORM (lane w712; capi mojolearn_sparse_write).

The core answers a sparse matrix as a 0-based CSR (its data, indices and indptr fields). A language whose sparse type is
another form (Julia's SparseMatrixCSC: CSC, 1-based, int64; MATLAB's sparse: CSC, 0-based, int64, float64, no stored
zero) allocates that type's own three arrays and describes them, and `sparse_write` fills them: layout, index base, index
and value dtypes in one place, for every language. Before, each language shifted the indices, widened the values and
transposed the matrix itself (Julia five copies, MATLAB an expansion of the offsets into rows and a sort).

  sparse_write   the source matrix (`mojolearn_sparse`: CSR or CSC) into the destination's three arrays (CSR or CSC)

COST: one stable counting sort when the layouts differ (core/sparse_coo_csr_impl.mojo, the sort every CSC input takes),
one copy of each array otherwise; every pass over the entries is split across the host's cores. Index words already
int32 and 0-based are read in place. Once per answer; never inside a member. State: none.

BOUNDS (lane w712a). The loops read and write through raw pointers: the six arrays are another language's memory, and an
index test an element (what a Span or a List subscript makes) is a cost the loops do not pay. What makes every access
lie inside is checked ONCE, by `sparse_write` before its first write: no array NULL where it is read or written; the
offsets start at 0, never decrease and end at nnz, and each index is inside the minor axis (`csr_structure_code`); dst
holds at least src's nnz entries. So a source read is at an offset below nnz, a destination write at one below the count
written (at most dst's nnz) or at one of the major axis's + 1 offsets, and a position is one the counting sort or
`_nonzero_only` wrote from such an offset. The lists made here have exactly the sizes those bounds name, known before
each is made: the one count of the nonzero values, a row at a time, sizes them.
"""
from core.csr_structure_check import csr_structure_code, CSR_STRUCTURE_OK
from core.host_parallel import host_parallelize
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
# capi MOJOLEARN_SPARSE_WRITE_NONZERO: a stored value equal to zero is not written (MATLAB's sparse type stores none)
from core.member_csr_input import MEMBER_SPARSE_WRITE_NONZERO as SPARSE_WRITE_NONZERO
from core.sparse_admit import (
    SparseDesc, sparse_desc_read, sparse_dst_desc_read, SPARSE_COO, SPARSE_CSR, _bound_text, _copy_index_any,
    _index_words, _structure_text, _tasks,
)
from core.sparse_coo_csr_impl import sparse_csc_to_csr
from core.sparse_strided_parts import sparse_parts_described, sparse_strided_parts

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _WHAT = "mojolearn_sparse_write"


def _values_gather[S: DType, D: DType, POS: Bool](src: Int, pos: Int, count: Int, dst: Int):
    """`count` values of type D at `dst`: value k is source value `pos[k]` (`POS`) or k, cast; split across the host's
    cores (each task writes its own values)."""
    var sp = MutPointer[Scalar[S], MutUntrackedOrigin](unsafe_from_address=src)
    var qp = _I32P(unsafe_from_address=pos)
    var dp = MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=dst)
    var tasks = _tasks(count, count)
    var chunk = (count + tasks - 1) // tasks

    def task(t: Int) {imm sp, imm qp, imm dp, imm chunk, imm count}:
        for k in range(t * chunk, min(count, t * chunk + chunk)):  # this task's stored values
            var at = k
            comptime if POS:
                at = Int(qp.unsafe_load(k))
            dp.unsafe_store(k, sp.unsafe_load(at).cast[D]())

    host_parallelize(task, tasks)


def _values_ones[D: DType](count: Int, dst: Int):
    """`count` ones of type D at `dst` (a pattern's values), split across the host's cores."""
    var dp = MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=dst)
    var tasks = _tasks(count, count)
    var chunk = (count + tasks - 1) // tasks

    def task(t: Int) {imm dp, imm chunk, imm count}:
        for k in range(t * chunk, min(count, t * chunk + chunk)):  # this task's stored values
            dp.unsafe_store(k, Scalar[D](1))

    host_parallelize(task, tasks)


def _values_as[D: DType](d: SparseDesc, pos: Int, count: Int, dst: Int):
    """`_values_gather` from the source's value dtype (checked by `sparse_write`), a pattern's values each 1."""
    if count <= 0:
        return
    if d.data == 0:
        _values_ones[D](count, dst)
    elif d.data_dtype == MEMBER_F32:
        _values_by[DType.float32, D](d.data, pos, count, dst)
    elif d.data_dtype == MEMBER_F64:
        _values_by[DType.float64, D](d.data, pos, count, dst)
    elif d.data_dtype == MEMBER_I32:
        _values_by[DType.int32, D](d.data, pos, count, dst)
    else:
        _values_by[DType.int64, D](d.data, pos, count, dst)


def _values_by[S: DType, D: DType](src: Int, pos: Int, count: Int, dst: Int):
    if pos != 0:
        _values_gather[S, D, True](src, pos, count, dst)
    else:
        _values_gather[S, D, False](src, 0, count, dst)


def _nonzero_only[S: DType](data: Int, ptr: Int, idx: Int, n_major: Int, nnz: Int, mut k_ptr: List[Int32],
                            mut k_idx: List[Int32], mut k_pos: List[Int32]) -> Int:
    """The entries whose value is not zero: their offsets, indices and source positions (sized here; `k_idx` and `k_pos`
    empty when every value is kept, so the source's own words stand). Answers their count. Two passes split by rows
    across the host's cores, a prefix over the rows between them."""
    var sp = MutPointer[Scalar[S], MutUntrackedOrigin](unsafe_from_address=data)
    var pp = _I32P(unsafe_from_address=ptr)
    var ip = _I32P(unsafe_from_address=idx)
    k_ptr = List[Int32](length=n_major + 1, fill=0)
    var kp = _I32P(unsafe_from_address=Int(k_ptr.unsafe_ptr()))
    var tasks = _tasks(nnz, n_major)
    var chunk = (n_major + tasks - 1) // tasks

    def count_rows(t: Int) {imm sp, imm pp, imm kp, imm chunk, imm n_major}:
        for m in range(t * chunk, min(n_major, t * chunk + chunk)):  # this task's rows
            var kept = 0
            for j in range(Int(pp.unsafe_load(m)), Int(pp.unsafe_load(m + 1))):  # one row's entries
                if sp.unsafe_load(j) != 0:
                    kept += 1
            kp.unsafe_store(m + 1, Int32(kept))

    host_parallelize(count_rows, tasks)
    for m in range(n_major):  # driver-loop: prefix sum over rows (serial by nature: each offset needs the previous)
        kp.unsafe_store(m + 1, kp.unsafe_load(m + 1) + kp.unsafe_load(m))
    var total = Int(kp.unsafe_load(n_major))
    if total == nnz:
        return total
    k_idx = List[Int32](unsafe_uninit_length=max(total, 1))
    k_pos = List[Int32](unsafe_uninit_length=max(total, 1))
    var xp = _I32P(unsafe_from_address=Int(k_idx.unsafe_ptr()))
    var qp = _I32P(unsafe_from_address=Int(k_pos.unsafe_ptr()))

    def fill_rows(t: Int) {imm sp, imm pp, imm ip, imm kp, imm xp, imm qp, imm chunk, imm n_major}:
        for m in range(t * chunk, min(n_major, t * chunk + chunk)):  # this task's rows
            var at = Int(kp.unsafe_load(m))
            for j in range(Int(pp.unsafe_load(m)), Int(pp.unsafe_load(m + 1))):  # one row's entries
                if sp.unsafe_load(j) != 0:
                    xp.unsafe_store(at, ip.unsafe_load(j))
                    qp.unsafe_store(at, Int32(j))
                    at += 1

    host_parallelize(fill_rows, tasks)
    return total


def _positions_through(mut pos: List[Int32], kept: List[Int32]):
    """Each position in `pos` replaced by the source position `kept` holds for it (a transposed matrix whose zero values
    were dropped first; `pos` is a permutation of kept's indices). Split across the host's cores."""
    var count = len(pos)
    var pp = _I32P(unsafe_from_address=Int(pos.unsafe_ptr()))
    var kp = _I32P(unsafe_from_address=Int(kept.unsafe_ptr()))
    var tasks = _tasks(count, count)
    var chunk = (count + tasks - 1) // tasks

    def task(t: Int) {imm pp, imm kp, imm chunk, imm count}:
        for k in range(t * chunk, min(count, t * chunk + chunk)):  # this task's positions
            pp.unsafe_store(k, kp.unsafe_load(Int(pp.unsafe_load(k))))

    host_parallelize(task, tasks)


def sparse_write(src_address: Int, dst_address: Int, flags: Int) raises -> Int:
    """The matrix of the `mojolearn_sparse` at `src_address` (CSR or CSC, either base, int32 or int64 indices, float32,
    float64, int32 or int64 values, or NULL data: every stored value 1) written into the three arrays the descriptor at
    `dst_address` names: its layout, base, index dtypes and float32 or float64 values, its `nnz` the entries they can
    hold. The answer is the entry count written: the source's, or with SPARSE_WRITE_NONZERO its nonzero values' count.
    Within a row (CSR) or column (CSC) of a transposed answer the indices ascend; equal (row, column) entries keep their
    order. Everything is checked before the first word is written."""
    if src_address == 0 or dst_address == 0:
        raise Error("ValueError: " + _WHAT + ": src and dst must not be NULL")
    if (flags & ~SPARSE_WRITE_NONZERO) != 0:
        raise Error("ValueError: " + _WHAT + ": flags is 0 or MOJOLEARN_SPARSE_WRITE_NONZERO, got " + String(flags))
    var part_held = List[List[UInt64]]()
    var source = src_address
    if sparse_parts_described(source):
        source = sparse_strided_parts(source, "src", part_held)  # (a matrix of other element types, admitted as an X is)
    var head = _I64P(unsafe_from_address=source)
    var src = sparse_desc_read(source, Int(head[unsafe_offset=1]), Int(head[unsafe_offset=2]), _WHAT)
    var dst = sparse_dst_desc_read(dst_address, src.rows, src.cols, _WHAT)
    if src.layout == SPARSE_COO or dst.layout == SPARSE_COO:
        raise Error("ValueError: " + _WHAT + ": src and dst are each CSR or CSC")
    if src.data != 0 and src.data_dtype != MEMBER_F32 and src.data_dtype != MEMBER_F64 and (
            src.data_dtype != MEMBER_I32 and src.data_dtype != MEMBER_I64):
        raise Error("TypeError: " + _WHAT + ": src's values are float32, float64, int32 or int64")
    if dst.data_dtype != MEMBER_F32 and dst.data_dtype != MEMBER_F64:
        raise Error("TypeError: " + _WHAT + ": dst's values are float32 or float64")
    if dst.nnz < src.nnz:
        raise Error("ValueError: " + _WHAT + ": src has " + String(src.nnz) + " stored values, dst holds "
                    + String(dst.nnz))
    if dst.pointers == 0 or (src.nnz > 0 and (dst.indices == 0 or dst.data == 0)):
        raise Error("ValueError: " + _WHAT + ": dst names its pointers, indices and data arrays (NULL given)")
    comptime I32_MAX = 2147483647
    if (src.nnz > I32_MAX or src.rows > I32_MAX - 1 or src.cols > I32_MAX - 1
            or (dst.pointer_dtype == MEMBER_I32 and src.nnz + dst.shift() > I32_MAX)):
        raise Error(_bound_text(_WHAT))
    var p_held = List[Int32]()
    var i_held = List[Int32]()
    var ptr = _index_words(src.pointers, src.pointer_dtype, src.pointer_count(), src.shift(), p_held, _WHAT)
    var idx = _index_words(src.indices, src.index_dtype, src.nnz, src.shift(), i_held, _WHAT)
    var n_major = src.rows if src.layout == SPARSE_CSR else src.cols
    var n_minor = src.cols if src.layout == SPARSE_CSR else src.rows
    var code = csr_structure_code(ptr, idx, n_major, n_minor, src.nnz)
    if code != CSR_STRUCTURE_OK:
        raise Error(_structure_text(code, src.layout, n_major, n_minor, src.nnz, _WHAT))
    var count = src.nnz
    var k_ptr = List[Int32]()
    var k_idx = List[Int32]()
    var k_pos = List[Int32]()
    var from_kept = 0  # the kept entries' source positions (0: the entries themselves)
    if (flags & SPARSE_WRITE_NONZERO) != 0 and src.data != 0 and count > 0:
        if src.data_dtype == MEMBER_F32:
            count = _nonzero_only[DType.float32](src.data, ptr, idx, n_major, src.nnz, k_ptr, k_idx, k_pos)
        elif src.data_dtype == MEMBER_F64:
            count = _nonzero_only[DType.float64](src.data, ptr, idx, n_major, src.nnz, k_ptr, k_idx, k_pos)
        elif src.data_dtype == MEMBER_I32:
            count = _nonzero_only[DType.int32](src.data, ptr, idx, n_major, src.nnz, k_ptr, k_idx, k_pos)
        else:
            count = _nonzero_only[DType.int64](src.data, ptr, idx, n_major, src.nnz, k_ptr, k_idx, k_pos)
        if count < src.nnz:
            ptr = Int(k_ptr.unsafe_ptr())
            idx = Int(k_idx.unsafe_ptr())
            from_kept = Int(k_pos.unsafe_ptr())
    var values_at = from_kept
    var t_ptr = List[Int32]()
    var t_idx = List[Int32]()
    var t_pos = List[Int32]()
    var major = n_major
    if src.layout != dst.layout:
        major = n_minor
        t_ptr = List[Int32](length=n_minor + 1, fill=0)  # (nothing stored: the zero offsets are the answer)
        if count > 0:
            t_idx = List[Int32](unsafe_uninit_length=count)
            t_pos = List[Int32](unsafe_uninit_length=count)
            var status = sparse_csc_to_csr[True](n_minor, n_major, count, ptr, idx, 0, Int(t_ptr.unsafe_ptr()),
                                                 Int(t_idx.unsafe_ptr()), 0, Int(t_pos.unsafe_ptr()))
            if status != 0:
                raise Error(_bound_text(_WHAT))
            if from_kept != 0:
                _positions_through(t_pos, k_pos)
        ptr = Int(t_ptr.unsafe_ptr())
        idx = Int(t_idx.unsafe_ptr()) if count > 0 else 0
        values_at = Int(t_pos.unsafe_ptr()) if count > 0 else 0
    _copy_index_any(ptr, MEMBER_I32, dst.pointers, dst.pointer_dtype, major + 1, dst.shift())
    _copy_index_any(idx, MEMBER_I32, dst.indices, dst.index_dtype, count, dst.shift())
    if dst.data_dtype == MEMBER_F64:
        _values_as[DType.float64](src, values_at, count, dst.data)
    else:
        _values_as[DType.float32](src, values_at, count, dst.data)
    # every list above is read through its address (AGENTS.md part 6)
    _ = len(part_held) + len(p_held) + len(i_held) + len(k_ptr) + len(k_idx) + len(k_pos)
    _ = len(t_ptr) + len(t_idx) + len(t_pos)
    return count
