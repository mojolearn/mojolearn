# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A SPARSE MATRIX IS AND WHICH INTEGERS HOLD ITS PLACES (lane w1287, 2026-12-31): the table "mojolearn.sparse.types.v1"
(sparse/function_rows_sparse_arrays.mojo routes it beside the matrix types' own; core/schema/functions/sparse_types.json describes it):
scipy.sparse's issparse, get_index_dtype and safely_cast_index_arrays.

NOT HERE: isspmatrix and the isspmatrix_<format> tests. They ask which CLASS of a language an object is of (csr_matrix, not csr_array; a
dok or a lil matrix reaches a C function as the csr arrays of its own tocsr()), which no argument of a C function says: they are data of the
classes in core/schema/functions/sparse_arrays.json ("family", "family_tests").

THE REQUEST (descriptor; every word borrowed for the call):
  addresses (ST_FN_ADDRESSES): 0 x, or A; 1 the list of index arrays; 2 msg
  ints (ST_FN_INTS): 0 the dtype word of x or A; 1 x's rank, 2 .. 9 its extents; 10, 11 A's rows and columns; 12 maxval, 13 whether it is
    given; 14 check_contents; 15 idx_dtype (0 int32, 1 int64); 16 msg's bytes
  floats: 0 unused
THE RESULT: a RESULT of the fields the schema names.

WHERE IT RUNS. issparse reads a word of the argument and none of its numbers, wherever they lie. get_index_dtype answers from the arrays'
types; with check_contents the numbers of an int64 array are read on the host's cores. safely_cast_index_arrays reads and writes index
arrays in host memory: its answer is what another library is handed. Both say so in their documentation. No kernel, no state.

CARE: once per call; the loops over places run across the host's cores (core/host_column.mojo)."""
from core.fn_array_list import fn_array_list
from core.fn_entry_kit import (
    FN_I32, FN_I64, FN_U8, FnIntPtr, field_bytes, field_text, field_vector, fields_mint, fn_ints, fn_text,
)
from core.fn_words import fn_given
from core.host_column import host_items
from core.member_csr_input import MEMBER_LAYOUT_SPARSE
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import ResultArray
from core.sparse_admit import SPARSE_COO, SPARSE_CSR, sparse_desc_read

comptime ST_FN_ABI = "mojolearn.sparse.types.v1"
comptime ST_FN_ISSPARSE = 0
comptime ST_FN_INDEX_DTYPE = 1
comptime ST_FN_CAST_INDEX = 2
comptime ST_FN_OPERATION_COUNT = 3
#: (the operations as text: the generator's entry check and tools/ops/check_hand_numbers.py)
comptime ST_FN_OPERATIONS = "0 issparse -;1 get_index_dtype -;2 safely_cast_index_arrays -"
comptime ST_FN_ADDRESSES = 3
comptime ST_FN_INTS = 17
comptime ST_FN_FLOATS = 1

comptime _I32_MOST = 2147483647
comptime _I32_LEAST = -2147483648
#: the places one unit of a pass reads (a launch-cost size)
comptime _RUN = 65536


def _holds(address: Int, dtype: Int, count: Int, least: Int, most: Int) -> Bool:
    """Whether every one of the `count` int32 or int64 words at `address` lies in [least, most]: one pass over the host's cores."""
    if count <= 0:
        return True
    var runs = (count + _RUN - 1) // _RUN
    var beyond = List[Int](length=runs, fill=0)
    var beyond_at = Int(beyond.unsafe_ptr())
    var wide = dtype == FN_I64

    def run(k: Int) {imm address, imm wide, imm count, imm least, imm most, imm beyond_at}:
        var found = 0
        for i in range(k * _RUN, min(count, (k + 1) * _RUN)):  # this run's places
            var v: Int
            if wide:
                v = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i])
            else:
                v = Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i])
            if v < least or v > most:
                found = 1
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=beyond_at)[unsafe_offset=k] = found

    host_items(run, runs, 4 * count)
    var fine = True
    for k in range(runs):  # small-loop(one word a run of 65,536 places)
        fine = fine and beyond[k] == 0
    return fine


def _cast(name: String, address: Int, dtype: Int, count: Int, shift: Int, wide: Bool) -> ResultArray:
    """`count` index words less `shift` as a field of int32 or (`wide`) int64 numbers: one pass over the host's cores."""
    var to = FN_I64 if wide else FN_I32
    var words = field_bytes(count, to)
    var dst = Int(words.unsafe_ptr())
    var from_wide = dtype == FN_I64
    var runs = (count + _RUN - 1) // _RUN

    def run(k: Int) {imm address, imm from_wide, imm count, imm shift, imm wide, imm dst}:
        for i in range(k * _RUN, min(count, (k + 1) * _RUN)):  # this run's places
            var v: Int
            if from_wide:
                v = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i]) - shift
            else:
                v = Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i]) - shift
            if wide:
                MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)[unsafe_offset=i] = Int64(v)
            else:
                MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst)[unsafe_offset=i] = Int32(v)

    if count > 0:
        host_items(run, runs, 4 * count)
    return field_vector(name, to, count, words^)


def _issparse(q: FnIntPtr) raises -> Int:
    """One bit of the argument's dtype word."""
    var truth = field_bytes(1, FN_U8)
    truth[0] = UInt8(1) if (q[unsafe_offset=0] & MEMBER_LAYOUT_SPARSE) != 0 else UInt8(0)
    var fields = List[ResultArray]()
    fields.append(ResultArray(String("sparse"), FN_U8, 0, 1, 0, truth^))
    return fields_mint(fields^)


def _index_dtype(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """int32 where it holds maxval and every array's numbers by their types, or (check_contents) by the numbers themselves."""
    var wide = fn_given(q, 13) and q[unsafe_offset=12] > _I32_MOST
    var items = fn_array_list(a[unsafe_offset=1])
    for k in range(len(items)):  # driver-loop: over the caller's arrays
        var dtype = items[k].dtype & 255
        if wide or dtype == FN_I32:
            continue
        if q[unsafe_offset=14] != 0:
            if items[k].count() == 0:
                continue  # (no number asks for more)
            if dtype == FN_I64 and _holds(items[k].address, dtype, items[k].count(), _I32_LEAST, _I32_MOST):
                continue
        wide = True
    var fields = List[ResultArray]()
    fields.append(field_text("dtype", [String("int64") if wide else String("int32")]))
    return fields_mint(fields^)


def _cast_index(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """The two index arrays of a csr, csc or coo matrix as idx_dtype, refused where a number does not fit."""
    if (q[unsafe_offset=0] & MEMBER_LAYOUT_SPARSE) == 0:
        raise Error("TypeError: mojolearn.sparse.safely_cast_index_arrays: A is a sparse matrix, got a dense array")
    var d = sparse_desc_read(a[unsafe_offset=0], q[unsafe_offset=10], q[unsafe_offset=11], "safely_cast_index_arrays")
    var wide = q[unsafe_offset=15] == 1
    var msg = fn_text(a[unsafe_offset=2], q[unsafe_offset=16])
    var shift = d.shift()
    var coo = d.layout == SPARSE_COO
    var pointers = d.pointer_count()
    if not wide:
        # (an index is below its axis' length and a pointer at most the count of entries: only longer ones are read)
        var longest = max(d.rows, d.cols)
        if not coo and d.nnz > _I32_MOST:
            raise Error("ValueError: indptr values too large for " + msg)
        var across = longest if coo else (d.cols if d.layout == SPARSE_CSR else d.rows)
        if across > _I32_MOST and not _holds(d.indices, d.index_dtype, d.nnz, _I32_LEAST + shift, _I32_MOST + shift):
            raise Error("ValueError: " + ("coords" if coo else "indices") + " values too large for " + msg)
        if coo and across > _I32_MOST and not _holds(d.pointers, d.pointer_dtype, d.nnz, _I32_LEAST + shift, _I32_MOST + shift):
            raise Error("ValueError: coords values too large for " + msg)
    var fields = List[ResultArray]()
    if coo:
        fields.append(_cast("first", d.pointers, d.pointer_dtype, d.nnz, shift, wide))
        fields.append(_cast("second", d.indices, d.index_dtype, d.nnz, shift, wide))
    else:
        fields.append(_cast("first", d.indices, d.index_dtype, d.nnz, shift, wide))
        fields.append(_cast("second", d.pointers, d.pointer_dtype, pointers, shift, wide))
    return fields_mint(fields^)


def sparse_types_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                       sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.sparse.types.v1" (module note)."""
    try:
        if na != ST_FN_ADDRESSES or np != ST_FN_INTS or nf != ST_FN_FLOATS or not aa or not pp or not result:
            raise Error("RuntimeError: mojolearn sparse types' entry: the request layout differs")
        var a = fn_ints(aa)
        var q = fn_ints(pp)
        var handle: Int
        if operation == ST_FN_ISSPARSE:
            handle = _issparse(q)
        elif operation == ST_FN_INDEX_DTYPE:
            handle = _index_dtype(a, q)
        elif operation == ST_FN_CAST_INDEX:
            handle = _cast_index(a, q)
        else:
            raise Error("RuntimeError: mojolearn sparse types' entry: unknown operation " + String(operation))
        fn_ints(result)[unsafe_offset=0] = handle
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
