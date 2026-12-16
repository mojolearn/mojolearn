# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A NEW CSR STRUCTURE AS A RESULT (lane sparse2, 2026-12-07; docs/plans/WIRE_WAVE1_CONTRACT.md A3.6, grammar C60
"output": "csr", core/member_schema_types.mojo SCHEMA_SPARSE_OUTPUT_CSR). A method whose result of a sparse X is a
CSR matrix with a structure of its own (HighlyVariableGenes.transform keeps the selected columns of each row:
core/prep_member.mojo `_transform_sc_hvg`) answers it as four RESULT fields of the call's result list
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
from std.sys.info import num_physical_cores
from core.member_abi import MEMBER_F32, MEMBER_I64
from core.result_array import ResultArray
from core.host_parallel import host_parallelize

#: The fewest words a host task takes (core/sparse_admit.mojo's grain; a size rule, not a shape).
comptime _MIN_WORDS_PER_TASK = 65536

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


def _tasks(words: Int) -> Int:
    var tasks = (words + _MIN_WORDS_PER_TASK - 1) // _MIN_WORDS_PER_TASK
    var cores = num_physical_cores()
    if tasks > cores:
        tasks = cores
    return tasks if tasks > 1 else 1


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


def sparse_csr_result(sink: Int, rows: Int, cols: Int, indptr: Int, indices: Int, data: Int) raises:
    """THE FOUR FIELDS (module docstring) appended to the result list at `sink` (`MemberCall.result_sink`): a `rows` x
    `cols` CSR matrix whose row pointers (rows + 1 int32 words at `indptr`), columns (int32 at `indices`) and float32
    values (at `data`) the member wrote; nnz is indptr[rows]. Once per call."""
    if sink == 0:
        raise Error("RuntimeError: mojolearn core: a sparse result has no result list (the caller passes a result)")
    var nnz = Int(_I32P(unsafe_from_address=indptr).unsafe_load(rows)) if rows > 0 else 0
    if nnz < 0:
        raise Error("RuntimeError: mojolearn core: a sparse result's row pointers end below zero")
    var values = List[UInt8](unsafe_uninit_length=nnz * 4)  # every byte copied below (audit-misc: no zero fill)
    if nnz > 0:
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr())),
                      src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=data), count=nnz * 4)
    var shape = List[UInt8](length=16, fill=UInt8(0))
    var sp = _I64P(unsafe_from_address=Int(shape.unsafe_ptr()))
    sp[0] = Int64(rows)
    sp[1] = Int64(cols)
    _ = len(shape)  # written through `sp` above
    var result = MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=sink)
    result[].append(ResultArray(String("data"), MEMBER_F32, 1, nnz, 0, values^))
    result[].append(ResultArray(String("indices"), MEMBER_I64, 1, nnz, 0, _widen(indices, nnz)))
    result[].append(ResultArray(String("indptr"), MEMBER_I64, 1, rows + 1, 0, _widen(indptr, rows + 1)))
    result[].append(ResultArray(String("shape"), MEMBER_I64, 1, 2, 0, shape^))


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
    if sink == 0:
        raise Error("RuntimeError: mojolearn core: a held fit output has no result list (the caller passes a result)")
    var result = MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=sink)
    # rows x 0 (a forecast at h 0, scikit-learn's (n, 0)) is a ZERO-WIDTH field (core/result_store.mojo
    # `is_zero_width()`: rank 2, `cols` 0), never a vector of `rows` values it does not hold
    result[].append(ResultArray(String("fit_output"), MEMBER_F32, 2, rows, cols, values^))
