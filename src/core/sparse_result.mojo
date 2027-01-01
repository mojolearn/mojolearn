# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A NEW CSR STRUCTURE AS A RESULT (lane sparse2, 2026-12-07; docs/plans/WIRE_WAVE1_CONTRACT.md A3.6, grammar C60
"output": "csr", core/member_schema_types.mojo SCHEMA_SPARSE_OUTPUT_CSR). A method whose result of a sparse X is a
CSR matrix with a structure of its own (HighlyVariableGenes.transform keeps the selected columns of each row:
x_prep/prep_member.mojo `_transform_sc_hvg`) answers it as four RESULT fields of the call's result list
(`MemberCall.result_sink`, the caller's `List[ResultArray]`, core/result_store.mojo):

  data     float32 [nnz]      the stored values, row by row
  indices  int64   [nnz]      each value's column
  indptr   int64   [rows + 1] each row's first stored entry (indptr[rows] = nnz)
  shape    int64   [2]        rows, columns

The member writes its structure in the Python door's int32 words (the door's `_take_i32` copies made int32 arrays);
the C library's fields are int64 (the contract's form), widened here ONCE per call: the copies are the RESULT's own
(the result outlives the member's arena), split across the host's cores. Python-free; no state.

COST: once per call that asks for such a result: one pass over nnz values, nnz + rows + 1 index words; nothing for
any other call (the member tests `call.result_sink` once).

`dense_f32_result` (fix-csmoke audit): a dense fit output a member holds (MEMBER_FIT_OUTPUT_HELD) as one field."""
from std.memory import unsafe_memcpy
from std.sys.info import size_of
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_convert import member_convert
from core.result_array import ResultArray, result_item_bytes
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


def _tasks(words: Int) -> Int:
    """Host tasks for a pass over `words` words, eight scalar operations each (its load, test, store and index
    steps): the one grain rule."""
    return host_predict_task_count_work(words, 8 * words)


def _widen(src: Int, count: Int) -> List[UInt8]:
    """`count` int32 words at `src` as int64 bytes (a RESULT field's), split across the host's cores (each word has
    its own target)."""
    # every word is written by the tasks below: no zero fill first (audit-misc: one pass, not two)
    var bytes = List[UInt8](unsafe_uninit_length=max(count, 0) * 8)
    if count <= 0:
        return bytes^
    var sp = _I32P(unsafe_from_address=src)
    var dp = _I64P(unsafe_from_address=Int(bytes.unsafe_ptr()))
    var tasks = _tasks(count)
    var chunk = (count + tasks - 1) // tasks

    def task(t: Int) {imm sp, imm dp, imm chunk, imm count}:
        for i in range(t * chunk, min(count, t * chunk + chunk)):  # this task's index words
            dp.unsafe_store(i, Int64(sp.unsafe_load(i)))

    host_parallelize(task, tasks)
    _ = len(bytes)  # written through `dp` above
    return bytes^


def sparse_csr_result(sink: Int, rows: Int, cols: Int, indptr: Int, indices: Int, data: Int,
                      dtype: Int = MEMBER_F32) raises:
    """THE FOUR FIELDS (module docstring) appended to the result list at `sink` (`MemberCall.result_sink`): a `rows` x
    `cols` CSR matrix whose row pointers (rows + 1 int32 words at `indptr`), columns (int32 at `indices`) and values (at
    `data`, words of `dtype`: float32, a label indicator's int32, or a union's float64) the member wrote; nnz is indptr[rows].
    Once per call."""
    if sink == 0:
        raise Error("RuntimeError: mojolearn core: a sparse result has no result list (the caller passes a result)")
    sparse_csr_fields(MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=sink)[], rows, cols, indptr,
                      indices, data, dtype)


def sparse_csr_fields(mut result: List[ResultArray], rows: Int, cols: Int, indptr: Int, indices: Int, data: Int,
                      dtype: Int, prefix: String = "") raises:
    """`sparse_csr_result` into a result list the caller holds. `prefix`: a function's output and a dot, as
    `dense_csr_result`'s."""
    var nnz = Int(_I32P(unsafe_from_address=indptr).unsafe_load(rows)) if rows > 0 else 0
    if nnz < 0:
        raise Error("RuntimeError: mojolearn core: a sparse result's row pointers end below zero")
    var each = 8 if dtype == MEMBER_F64 else 4  # (audit w1108a: a union's float64 values)
    var values = List[UInt8](unsafe_uninit_length=nnz * each)  # every byte copied below (audit-misc: no zero fill)
    if nnz > 0:
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr())),
                      src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=data), count=nnz * each)
    var shape = List[UInt8](length=16, fill=UInt8(0))
    var sp = _I64P(unsafe_from_address=Int(shape.unsafe_ptr()))
    sp[unsafe_offset=0] = Int64(rows)
    sp[unsafe_offset=1] = Int64(cols)
    _ = len(shape)  # written through `sp` above
    result.append(ResultArray(prefix + "data", dtype, 1, nnz, 0, values^))
    result.append(ResultArray(prefix + "indices", MEMBER_I64, 1, nnz, 0, _widen(indices, nnz)))
    result.append(ResultArray(prefix + "indptr", MEMBER_I64, 1, rows + 1, 0, _widen(indptr, rows + 1)))
    result.append(ResultArray(prefix + "shape", MEMBER_I64, 1, 2, 0, shape^))


def sparse_csr_words(sink: Int, rows: Int, cols: Int, indptr: List[Int64], indices: List[Int32],
                     values: List[Float32]) raises:
    """THE FOUR FIELDS of a CSR a member holds in its own lists, as they are (int32 columns), appended to the result list at
    `sink`: what a step hands the next one (core/member_csr_x.mojo `CsrStep`, which reads either index type). One copy of
    each list, once per call."""
    if sink == 0 or len(indptr) != rows + 1 or len(indices) != len(values):
        raise Error("mojolearn: internal error (please report it): a member's sparse answer has no result list or is no CSR of its rows")
    var shape: List[Int64] = [Int64(rows), Int64(cols)]
    var result = MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=sink)
    result[].append(ResultArray(String("data"), MEMBER_F32, 1, len(values), 0, _bytes_of(values)))
    result[].append(ResultArray(String("indices"), MEMBER_I32, 1, len(indices), 0, _bytes_of(indices)))
    result[].append(ResultArray(String("indptr"), MEMBER_I64, 1, rows + 1, 0, _bytes_of(indptr)))
    result[].append(ResultArray(String("shape"), MEMBER_I64, 1, 2, 0, _bytes_of(shape)))


def csr_values_as(mut result: List[ResultArray], dtype: Int, prefix: String = "") raises:
    """The stored values ("data", after `prefix`: `dense_csr_result`'s) of the CSR answer `result` holds, in `dtype`
    (float32, float64, int32 or int64: an encoder's `dtype`, or a contingency matrix', whose values are whole numbers).
    Once per answer asked in another type than its own."""
    var name = prefix + "data"
    for k in range(len(result)):  # small-loop(the answer's four fields)
        if result[k].name != name:
            continue
        var count = result[k].rows
        var bytes = List[UInt8](length=count * result_item_bytes(dtype), fill=0)
        member_convert(Int(result[k].data.unsafe_ptr()), result[k].dtype, count, Int(bytes.unsafe_ptr()), dtype, 1, count, False)
        result[k] = ResultArray(name.copy(), dtype, 1, count, 0, bytes^)
        return


def _word_of[D: DType]() -> Int:
    """The core's dtype word of `D` (float32, float64, int32, int64)."""
    comptime if D == DType.float64:
        return MEMBER_F64
    comptime if D == DType.int32:
        return MEMBER_I32
    comptime if D == DType.int64:
        return MEMBER_I64
    return MEMBER_F32


def dense_nonzeros[D: DType](dense: List[Scalar[D]], rows: Int, cols: Int, first: Int, past: Int) raises -> Int:
    """The nonzero entries (a NaN is one) in the columns `first` .. `past` - 1 of a dense `rows` x `cols` matrix: what
    SciPy's nnz of that block's sparse matrix is. One pass over those columns, split across the host's cores."""
    if len(dense) < rows * cols or first < 0 or past > cols:
        raise Error("RuntimeError: mojolearn core: a dense matrix is shorter than its shape")
    var tasks = min(_tasks(rows * (past - first)), max(rows, 1))
    var chunk = (rows + tasks - 1) // tasks
    var held = List[Int](length=tasks, fill=0)

    def count(t: Int) {imm dense, mut held, imm chunk, imm rows, imm cols, imm first, imm past}:
        var found = 0
        for r in range(t * chunk, min(rows, t * chunk + chunk)):
            for c in range(first, past):
                if dense[r * cols + c] != Scalar[D](0):
                    found += 1
        held[t] = found

    host_parallelize(count, tasks)
    var total = 0
    for t in range(tasks):  # small-loop(one count a task)
        total += held[t]
    return total


def dense_csr_result[D: DType](mut result: List[ResultArray], dense: List[Scalar[D]], rows: Int, cols: Int,
                               prefix: String = "") raises:
    """THE FOUR FIELDS of the nonzero entries of a dense `rows` x `cols` matrix (row-major; a NaN is an entry, a zero of
    either sign is not), appended to `result`, the stored values in the matrix's own type: columns ascending in each
    row, as SciPy's csr_matrix(dense). Two passes over the rows, each split across the host's cores: the counts, then
    the entries of each row at its own place. Once per call that answers a sparse matrix of a dense transform
    (core/member_host_door.mojo `_dense_as_csr`), or of a function's dense answer: `prefix` is then its output's name and
    a dot ("matrix.data")."""
    if len(dense) < rows * cols:
        raise Error("RuntimeError: mojolearn core: a sparse result's dense matrix is shorter than its shape")
    var starts = List[Int64](length=rows + 1, fill=Int64(0))
    var tasks = min(_tasks(rows * cols), max(rows, 1))
    var chunk = (rows + tasks - 1) // tasks

    def count(t: Int) {imm dense, mut starts, imm chunk, imm rows, imm cols}:
        for r in range(t * chunk, min(rows, t * chunk + chunk)):
            var held = 0
            for c in range(cols):
                if dense[r * cols + c] != Scalar[D](0):
                    held += 1
            starts[r + 1] = Int64(held)

    host_parallelize(count, tasks)
    for r in range(rows):  # small-loop(the row starts: a running sum of the counts, serial by nature)
        starts[r + 1] += starts[r]
    var nnz = Int(starts[rows])
    # every word of both is written below: a zero fill would be one more pass over the stored entries
    var values = List[Scalar[D]](unsafe_uninit_length=nnz)
    var columns = List[Int64](unsafe_uninit_length=nnz)

    def fill(t: Int) {imm dense, imm starts, mut values, mut columns, imm chunk, imm rows, imm cols}:
        for r in range(t * chunk, min(rows, t * chunk + chunk)):
            var at = Int(starts[r])
            for c in range(cols):
                var v = dense[r * cols + c]
                if v != Scalar[D](0):
                    values[at] = v
                    columns[at] = Int64(c)
                    at += 1

    host_parallelize(fill, tasks)
    var shape: List[Int64] = [Int64(rows), Int64(cols)]
    result.append(ResultArray(prefix + "data", _word_of[D](), 1, nnz, 0, _bytes_of(values)))
    result.append(ResultArray(prefix + "indices", MEMBER_I64, 1, nnz, 0, _bytes_of(columns)))
    result.append(ResultArray(prefix + "indptr", MEMBER_I64, 1, rows + 1, 0, _bytes_of(starts)))
    result.append(ResultArray(prefix + "shape", MEMBER_I64, 1, 2, 0, _bytes_of(shape)))


def _bytes_of[D: DType](words: List[Scalar[D]]) -> List[UInt8]:
    """The words as a RESULT field's bytes (`ResultArray` owns bytes): one copy of the whole list, the only place this
    file's typed lists are read as bytes."""
    var count = len(words) * size_of[Scalar[D]]()
    var bytes = List[UInt8](unsafe_uninit_length=count)
    if count > 0:
        unsafe_memcpy(dest=bytes.unsafe_ptr(), src=words.unsafe_ptr().unsafe_bitcast[UInt8](), count=count)
    return bytes^


def dense_f32_result(sink: Int, rows: Int, cols: Int, src: Int) raises:
    """A FIT OUTPUT THE MEMBER HOLDS (fix-csmoke audit; core/member_abi.mojo MEMBER_FIT_OUTPUT_HELD): the `rows` x
    `cols` float32 row-major words at `src` (the member's own fit output, computed before it knew a dst) appended as ONE
    rank-2 field "fit_output" to the result list at `sink`; the caller names it as the method's output. One copy of the
    words, the copy the member made into a caller's dst before: once per such fit, nothing for any other call."""
    if sink == 0:
        raise Error("RuntimeError: mojolearn core: a held fit output has no result list (the caller passes a result)")
    var count = rows * cols
    var values = List[UInt8](unsafe_uninit_length=max(count, 0) * 4)  # every byte copied below
    if count > 0:
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr())),
                      src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src), count=count * 4)
    dense_f32_result_take(sink, rows, cols, values^)


def dense_f32_result_take(sink: Int, rows: Int, cols: Int, var values: List[UInt8]) raises:
    """`dense_f32_result` over words the member wrote straight into a buffer it then hands over (lane fix-round2b:
    PCA's fit_transform projection, written by its fit into `values`): the `rows` x `cols` float32 row-major words
    (`values` holds exactly rows * cols * 4 bytes) MOVED into the one rank-2 field "fit_output", no copy."""
    dense_result_take(sink, MEMBER_F32, rows, cols, values^)


def dense_result_take(sink: Int, dtype: Int, rows: Int, cols: Int, var values: List[UInt8]) raises:
    """`dense_f32_result_take` for words of any `dtype` (a composition's fit output, whose entries may answer float64)."""
    if sink == 0:
        raise Error("RuntimeError: mojolearn core: a held fit output has no result list (the caller passes a result)")
    var result = MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=sink)
    # rows x 0 (a forecast at h 0, scikit-learn's (n, 0)) is a ZERO-WIDTH field (core/result_store.mojo
    # `is_zero_width()`: rank 2, `cols` 0), never a vector of `rows` values it does not hold
    result[].append(ResultArray(String("fit_output"), dtype, 2, rows, cols, values^))


def held_result_csr(held: ResultArray, mut result: List[ResultArray]) raises:
    """THE FOUR FIELDS of the nonzero entries of a dense fit output (`dense_result_take`), in its own type: a composition's
    fit_transform that is its fit's own answer and a sparse matrix, as its transform is (core/member_host_door.mojo
    `member_host_held_csr`). One copy of the words into a typed matrix, then `dense_csr_result`'s two passes; once per
    such fit."""
    if held.dtype == MEMBER_F64:
        _held_csr_in[DType.float64](held, result)
    elif held.dtype == MEMBER_I64:
        _held_csr_in[DType.int64](held, result)
    elif held.dtype == MEMBER_I32:
        _held_csr_in[DType.int32](held, result)
    else:
        _held_csr_in[DType.float32](held, result)


def _held_csr_in[D: DType](held: ResultArray, mut result: List[ResultArray]) raises:
    var dense = List[Scalar[D]](length=max(held.rows * held.cols, 1), fill=Scalar[D](0))
    member_convert(Int(held.data.unsafe_ptr()), held.dtype, held.cols, Int(dense.unsafe_ptr()), held.dtype, held.rows,
                   held.cols, False)
    dense_csr_result(result, dense, held.rows, held.cols)
