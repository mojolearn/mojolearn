# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DATA-SIZED OUTPUTS OF ONE MEMBER CALL (lane R1 READER-3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 2.6
"ragged outputs", 4.2 "RESULT handles"). Python-free.

A member method whose outputs' sizes are known only after the call (radius_neighbors' distances and indices) writes
them as export blocks of its state; core/member_host_door.mojo `member_host_call` copies each block ONCE into a
`ResultArray` of the ONE result store (core/result_store.mojo, lane F0), so the state may change afterwards. The
caller of `member_host_call` (the C library, lane W1) hands the list to `result_mint(-1, arrays^)` and answers
`mojolearn_result_get` / `_count` / `_free` through that store's `result_at` / `result_field` / `result_copy` /
`result_release`, the same calls as a function's RESULT.

Lane P3-R1-AUDIT: this file held a second result type (`MemberResult`: names, dtypes, rows, cols, starts, bytes with
its own find / copy_out) beside the store's `ResultArray`; the C library would have converted one into the other (a
second copy per RESULT call). Deleted: one result type, one copy. Recoverable at 8d2d120d92.

Kept in its own small file (no route, no member) so the native checks import it alone.
Cost: one copy of each array per call that returns a RESULT (one memcpy per row of a block); nothing for any other
call. Serial by nature (a handful of rows-copies per result).
"""
from std.memory import unsafe_memcpy
from core.member_abi import (
    MemberMatrix, MEMBER_HOME_HOST, MEMBER_F32, MEMBER_I32, MEMBER_I64, MEMBER_STEPS_RANK4_BASE, MEMBER_STEPS_RANK4_SPAN,
)
from core.result_store import ResultArray
from core.result_store import ResultNesting  # audit runtime-decisions: the list-of-arrays result form
from core.member_abi import MEMBER_F64  # lane thin4-core: float64 counts of a cut (member_result_cut_by)
from core.member_schema_types import SCHEMA_DTYPE_TEXT
from core.member_labels import MemberLabels, member_labels_text_values, member_labels_decode_rows
from core.sparse_admit import SparseDesc, SparseCsr32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk

# ---- lane core-labels-out (docs/plans/NOT_IN_CORE_2026-12-07.md rows 5, 6, 24, 25): what every adapter decided about
# a RESULT, decided here once. Labels: a class-coded field is written as the fit's labels (numbers in the labels'
# dtype, TEXT as NUL-ended values): `member_result_labels`, `member_result_text_labels`. Form: a RESULT attribute
# says how it is presented (`member_result_form`: the "@form" / "@handles" / "@names" fields). Sparse: a result that
# keeps X's structure always carries it (`member_result_sparse_same`).

#: The dtype word of a state handle field (capi MOJOLEARN_DTYPE_ESTIMATOR 13).
comptime _DTYPE_ESTIMATOR = 13

#: "@form" of a RESULT attribute (mojolearn_estimator_result; `member_result_form`), the int64 word every adapter
#: reads instead of guessing: VALUE one field named as the attribute (its value: best_score_); FIELDS a mapping of
#: every field but the "@" ones (cv_results_, best_params_); STATE one new state (field "@handles" names its handle
#: field, rank 0; absent handle: None); STATES a list of new states (rank 1); NAMED_STATES a mapping, the TEXT field
#: "@names" names the keys, one per state (named_estimators_)
comptime RESULT_FORM_VALUE = 0
comptime RESULT_FORM_FIELDS = 1
comptime RESULT_FORM_STATE = 2
comptime RESULT_FORM_STATES = 3
comptime RESULT_FORM_NAMED_STATES = 4
#: lane adapters-thin (capi MOJOLEARN_RESULT_FORM_CSR): a "csr" container attribute's RESULT (data, indices, indptr,
#: shape: core/member_container_result.mojo); core/result_store.mojo RESULT_ANSWER_CSR is the same word
comptime RESULT_FORM_CSR = 5


def _text_field(var name: String, value: String) -> ResultArray:
    """A TEXT field of one value (its UTF-8 bytes and a NUL)."""
    var bytes = List[UInt8](capacity=value.byte_length() + 1)
    var src = value.as_bytes()
    for b in range(len(src)):  # small-loop(the bytes of one field name)
        bytes.append(src[b])
    bytes.append(UInt8(0))
    return ResultArray(name^, SCHEMA_DTYPE_TEXT, 1, 1, 0, bytes^)


def _int_field(var name: String, value: Int) -> ResultArray:
    """An int64 field of rank 0."""
    var bytes = List[UInt8](length=8, fill=UInt8(0))
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))[] = Int64(value)
    return ResultArray(name^, MEMBER_I64, 0, 1, 0, bytes^)


def member_result_form(mut arrays: List[ResultArray], asked: String):
    """THE FORM OF A RESULT ATTRIBUTE (NOT_IN_CORE row 24; was python_capi `_read_result` / `_read_state`, julia
    `_state_attribute`, go `Estimators`, R, MATLAB `attribute_models`, each its own guess): appends "@form" (int64,
    RESULT_FORM_*) and, for states, "@handles" (TEXT: the int64 field holding the handles: the attribute's own field,
    else the ONE int64 / ESTIMATOR field beside "family") and "@names" (TEXT: the one TEXT field naming each state,
    when there is exactly one and it has a name per state). The rule is the old adapter's, in its order. A field whose
    name starts with "@" is the core's form word, never an attribute's field. Once per estimator_result: one pass over
    the fields."""
    var family = -1
    var own = -1
    var handle_count = 0
    var one_handle = -1
    for k in range(len(arrays)):  # small-loop(the RESULT's fields)
        ref f = arrays[k]
        if f.name == "family":
            family = k
        elif f.dtype == MEMBER_I64 or f.dtype == _DTYPE_ESTIMATOR:
            handle_count += 1
            one_handle = k
            if f.name == asked:
                own = k
    var hkey = -1
    if family >= 0:
        hkey = own if own >= 0 else (one_handle if handle_count == 1 else -1)
    if hkey < 0:
        var form = RESULT_FORM_VALUE if (len(arrays) == 1 and arrays[0].name == asked) else RESULT_FORM_FIELDS
        arrays.append(_int_field(String("@form"), form))
        return
    var names = -1
    var text_count = 0
    for k in range(len(arrays)):  # small-loop(the RESULT's fields)
        if k != hkey and k != family and arrays[k].dtype == SCHEMA_DTYPE_TEXT:
            text_count += 1
            names = k
    var hname = arrays[hkey].name.copy()
    if text_count == 1 and arrays[names].count() == arrays[hkey].count():
        var nname = arrays[names].name.copy()
        arrays.append(_int_field(String("@form"), RESULT_FORM_NAMED_STATES))
        arrays.append(_text_field(String("@handles"), hname))
        arrays.append(_text_field(String("@names"), nname))
        return
    arrays.append(_int_field(String("@form"), RESULT_FORM_STATES if arrays[hkey].rank >= 1 else RESULT_FORM_STATE))
    arrays.append(_text_field(String("@handles"), hname))


def member_result_text_labels(var name: String, labels: List[MemberLabels], codes: Int, codes_dtype: Int, rows: Int,
                              cols: Int, form: Int = -1, matrix: Bool = False) raises -> ResultArray:
    """A class-coded output of a fit on TEXT labels as a TEXT field of the labels themselves (NOT_IN_CORE row 5: the
    adapter mapped each class index through classes_): `rows` x `cols` codes at `codes`, row-major, written as rows *
    cols NUL-ended values (core/member_labels.mojo `member_labels_text_values`, over the host's cores). `form` the
    field's TEXT form word (ResultArray.unit, capi MOJOLEARN_TEXT_FIXED: the fit's labels were a fixed-width text array,
    so the answer is one; -1 objects: core/member_present.mojo `member_present_text_form`, lane w14-core item 1).
    `matrix`: the field is rows x cols (rank 2: a recurrent classifier's one label a step, core/member_present.mojo
    `member_present_step_rank`), the same values in the same order; so is a fit's of several outputs (one label table
    an output: rows x outputs); else one vector of rows * cols. Once per call."""
    var bytes = member_labels_text_values(labels, codes, codes_dtype, rows, cols)
    var two = (matrix or len(labels) > 1) and cols > 1
    var field = ResultArray(name^, SCHEMA_DTYPE_TEXT, 2 if two else 1, rows if two else rows * cols, cols if two else 0,
                            bytes^)
    field.unit = form
    return field^


def member_result_labels(var field: ResultArray, labels: List[MemberLabels]) raises -> ResultArray:
    """A RESULT field of CLASS CODES (int32 / int64, an output whose role is class codes: MultiLabelBinarizer.
    inverse_transform's "labels", NOT_IN_CORE row 6) written as the fit's labels: TEXT labels as a TEXT field of the
    values; numeric labels in their own dtype (float64 / int64) with the field's shape. Any other field, or a fit
    without labels, is returned as it is. Once per call."""
    if len(labels) == 0 or (field.dtype != MEMBER_I32 and field.dtype != MEMBER_I64):
        return field^
    var n = field.count()
    var codes = Int(field.data.unsafe_ptr())
    if labels[0].is_text():
        var text = member_result_text_labels(field.name.copy(), labels, codes, field.dtype, n, 1)
        _ = len(field.data)  # read through `codes` above
        return text^
    var words = List[UInt8](unsafe_uninit_length=max(n, 1) * 8)  # every label word is written below
    member_labels_decode_rows(labels[0], codes, Int(words.unsafe_ptr()), labels[0].dtype, n, 1, False, field.dtype)
    _ = len(field.data)
    var decoded = ResultArray(field.name.copy(), labels[0].dtype, field.rank, field.rows, field.cols, words^)
    decoded.shape = field.shape.copy()
    return decoded^


def _widen_index(src: Int, src_dtype: Int, count: Int, shift: Int) -> List[UInt8]:
    """`count` index words (int32 or int64) at `src` as int64 bytes counted from 0 (`shift` 1: the caller's were
    one-based), split across the host's cores."""
    var bytes = List[UInt8](unsafe_uninit_length=max(count, 0) * 8)  # every word is written below
    if count <= 0:
        return bytes^
    var dst = Int(bytes.unsafe_ptr())
    var wide = src_dtype == MEMBER_I64
    var tasks = max(host_predict_task_count_work(count, count * 8), 1)
    var chunk = host_predict_chunk(count, tasks)

    def _task(t: Int) {imm src, imm dst, imm wide, imm count, imm shift, imm chunk}:
        var out = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)
        for i in range(t * chunk, min(count, t * chunk + chunk)):  # native output marshaling: this task's words
            if wide:
                out[unsafe_offset=i] = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=i] - Int64(shift)
            else:
                out[unsafe_offset=i] = Int64(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=i]) - Int64(shift)

    if tasks <= 1:
        _task(0)
    else:
        host_parallelize(_task, tasks)
    _ = len(bytes)  # written through `dst` above
    return bytes^


def member_result_sparse_same(x: SparseDesc, held: SparseCsr32, values: Int, sink: Int) raises:
    """A result with X's STRUCTURE kept in a RESULT (NOT_IN_CORE row 25; was python_capi `_sparse_call`, go
    `sparseCall`, rust: an absent structure field read from X's own, the call's layout guessed from X's class): the
    member's nnz float32 `values` (the admitted CSR's order) appended to the result list at `sink` as the fields
    data (float32 [nnz], X's own entry order), indices (int64 [nnz]: X's minor indices, from 0), indptr (int64: X's
    pointers, from 0; a COO's row indices), shape (int64 [2]) and layout (int64 rank 0: MOJOLEARN_SPARSE_CSR / _CSC /
    _COO, X's own), so the adapter builds its language's sparse matrix from the RESULT alone. Once per such call: one
    pass over the values and one over each index array, across the host's cores."""
    var nnz = x.nnz
    var data = List[UInt8](unsafe_uninit_length=max(nnz, 0) * 4)  # every value is written below
    if nnz > 0:
        _place_values(held, values, Int(data.unsafe_ptr()), nnz)
    _sparse_same_fields(x, data^, sink)


def member_result_sparse_same_owned(x: SparseDesc, held: SparseCsr32, mut values: List[UInt8], sink: Int) raises:
    """`member_result_sparse_same` of values the member wrote into `values` (max(nnz, 1) * 4 bytes the door held,
    core/member_host_sparse.mojo): in X's own entry order already (a CSR or COO X) they are MOVED into the "data"
    field, no copy (lane audit-move-a: the old close copied them once more); a transposed CSC is placed into a new
    buffer as before. `values` is left empty."""
    var nnz = x.nnz
    var data = List[UInt8]()
    if nnz > 0 and held.positions():
        data = List[UInt8](unsafe_uninit_length=nnz * 4)  # every value is written below
        _place_values(held, Int(values.unsafe_ptr()), Int(data.unsafe_ptr()), nnz)
        _ = len(values)  # read through its address above
        values = List[UInt8]()
    elif nnz > 0:
        swap(data, values)  # the door held max(nnz, 1) * 4 == nnz * 4 bytes: exactly the nnz values
    else:
        values = List[UInt8]()
    _sparse_same_fields(x, data^, sink)


def _place_values(held: SparseCsr32, values: Int, dst: Int, nnz: Int):
    """The member's nnz float32 values (the admitted CSR's order) at `dst` in X's own entry order."""
    if held.positions():
        # a transposed CSC: entry k of the admitted CSR goes to X's position pos[k]
        var pos = Int(held.pos.unsafe_ptr())
        var tasks = max(host_predict_task_count_work(nnz, nnz * 8), 1)
        var chunk = host_predict_chunk(nnz, tasks)

        def _place(t: Int) {imm values, imm dst, imm pos, imm nnz, imm chunk}:
            var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=values)
            var out = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst)
            var at = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=pos)
            for k in range(t * chunk, min(nnz, t * chunk + chunk)):  # native output marshaling: this task's values
                out[unsafe_offset=Int(at[unsafe_offset=k])] = src[unsafe_offset=k]

        if tasks <= 1:
            _place(0)
        else:
            host_parallelize(_place, tasks)
        _ = len(held.pos)  # read through `pos` above
    else:
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst),
                      src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=values), count=nnz * 4)


def _sparse_same_fields(x: SparseDesc, var data: List[UInt8], sink: Int) raises:
    """The five RESULT fields of `member_result_sparse_same` (data given, nnz float32 values in X's order)."""
    if sink == 0:
        raise Error("RuntimeError: mojolearn core: a sparse result has no result list (the caller passes a result)")
    var nnz = x.nnz
    var shape = List[UInt8](length=16, fill=UInt8(0))
    var sp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(shape.unsafe_ptr()))
    sp[unsafe_offset=0] = Int64(x.rows)
    sp[unsafe_offset=1] = Int64(x.cols)
    _ = len(shape)  # written through `sp` above
    var shift = x.shift()
    var result = MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=sink)
    result[].append(ResultArray(String("data"), MEMBER_F32, 1, nnz, 0, data^))
    result[].append(ResultArray(String("indices"), MEMBER_I64, 1, nnz, 0,
                                _widen_index(x.indices, x.index_dtype, nnz, shift)))
    var pointers = x.pointer_count()
    result[].append(ResultArray(String("indptr"), MEMBER_I64, 1, pointers, 0,
                                _widen_index(x.pointers, x.pointer_dtype, pointers, shift)))
    result[].append(ResultArray(String("shape"), MEMBER_I64, 1, 2, 0, shape^))
    result[].append(_int_field(String("layout"), x.layout))


def member_result_array(var name: String, view: MemberMatrix, rank: Int) raises -> ResultArray:
    """A HOST view (a member's export block, any row stride) copied dense row-major into a `ResultArray` named
    `name`, in the store's shape words: `rank` 2 a `rows` x `cols` matrix; `rank` 1 a vector of rows * cols
    elements (`cols` 0); `rank` 0 a scalar (1 x 0). `rank` -1: 2 when the block has several columns and several rows,
    else 1. The block's own dtype (MEMBER_*) is kept. A view that is not host words is refused in words (never read
    as host memory)."""
    if view.home != MEMBER_HOME_HOST:
        raise Error("RuntimeError: mojolearn core: the result array " + name + " was exported as device words; a "
            + "RESULT copies host words")
    if (view.dtype & 255) == SCHEMA_DTYPE_TEXT:
        # lane P1c (W-4; applied by lane wire-core): a TEXT export block is NUL-ended values (1 x bytes; 0 x 0 none):
        # the field is TEXT with `rows` = its NUL count, as core/fn_entry_kit.mojo `field_text` makes it. One compare
        # for every other dtype
        var count = (view.rows if view.rows > 0 else 0) * (view.cols if view.cols > 0 else 0)
        var bytes = List[UInt8](length=count, fill=UInt8(0))
        var values = 0
        var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=view.data + view.offset * view.stride)
        for k in range(count):  # small-loop(the bytes of one text block, once per result)
            bytes[k] = src[unsafe_offset=k]
            if src[unsafe_offset=k] == 0:
                values += 1
        return ResultArray(name^, SCHEMA_DTYPE_TEXT, 1, values, 0, bytes^)
    var element = view.element_bytes()
    var rows = view.rows if view.rows > 0 else 0
    var cols = view.cols if view.cols > 0 else 0
    var row_bytes = cols * element
    var data = List[UInt8](length=rows * row_bytes, fill=UInt8(0))
    var base = Int(data.unsafe_ptr())
    var first = view.data + view.offset * view.stride * element
    for i in range(rows):  # small-loop(the rows of one exported block, once per result)
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=base + i * row_bytes),
                      src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=first + i * view.stride * element),
                      count=row_bytes)
    _ = len(data)  # written through `base` above
    var shape = rank
    if shape == -2:
        # the MEMBER's rank (an output of "shape": "member" / "rank": "call": audit-p3-n-mixbayes R1-I, the ONE form
        # audit-p3-n-geo S-B's kriging grids use too): the exported view's `steps` word says it: > 0 rank 3 (rows,
        # steps, cols / steps), 0 rank 2, -1 rank 1, -2 rank 0
        if view.steps > 0 and cols % view.steps == 0:
            var three = ResultArray(name^, view.dtype, 3, rows, cols, data^)
            var extents: List[Int] = [rows, view.steps, cols // view.steps]
            three.shape = extents^
            return three^
        if view.steps < MEMBER_STEPS_RANK4_BASE:
            # lane doors-data D2: rank 4 with square trailing axes (rows, T, s, s) (core/member_abi.mojo
            # MEMBER_STEPS_RANK4_BASE: KalmanFilter's (n_filters, T, n, n) covariances). One compare for every other
            # member-ranked field
            var t = MEMBER_STEPS_RANK4_BASE - view.steps
            if t >= MEMBER_STEPS_RANK4_SPAN:
                # task T10: (rows, T, a, b) with a given (core/member_abi.mojo MEMBER_STEPS_RANK4_SPAN: a filter's
                # (n_filters, T, n, m) gains). One compare for every square field
                var a = t // MEMBER_STEPS_RANK4_SPAN
                var steps4 = t % MEMBER_STEPS_RANK4_SPAN
                var each = cols // steps4 if steps4 > 0 else 0
                if steps4 <= 0 or a <= 0 or cols % steps4 != 0 or each % a != 0:
                    raise Error("RuntimeError: mojolearn core: the result array " + name + " says rank 4 of "
                        + String(steps4) + " steps of " + String(a) + "-row blocks, but holds " + String(cols)
                        + " columns")
                var four_a = ResultArray(name^, view.dtype, 4, rows, cols, data^)
                var extents_a: List[Int] = [rows, steps4, a, each // a]
                four_a.shape = extents_a^
                return four_a^
            var per = cols // t if t > 0 else 0
            var s = 0
            while (s + 1) * (s + 1) <= per:  # small-loop(the square's side: at most a few dozen)
                s += 1
            if t <= 0 or cols % t != 0 or s * s != per:
                raise Error("RuntimeError: mojolearn core: the result array " + name + " says rank 4 of " + String(t)
                    + " steps of square blocks, but holds " + String(cols) + " columns")
            var four = ResultArray(name^, view.dtype, 4, rows, cols, data^)
            var extents4: List[Int] = [rows, t, s, s]
            four.shape = extents4^
            return four^
        shape = 2 if view.steps == 0 else (1 if view.steps == -1 else 0)
    elif shape < 0:
        shape = 2 if rows > 1 and cols > 1 else 1
    if shape == 2:
        return ResultArray(name^, view.dtype, 2, rows, cols, data^)
    if shape == 0:
        return ResultArray(name^, view.dtype, 0, 1, 0, data^)
    return ResultArray(name^, view.dtype, 1, rows * cols, 0, data^)


def member_result_negative(view: MemberMatrix) -> Bool:
    """Whether a HOST export block of one integer element (int64 or int32) holds a negative value: the member's word for
    Python's None of a "none_negative" output (lane runtime-decisions; was python_capi `_ordered_answer`: a schedule's
    total_steps -1). False for any other block. One compare per such output."""
    if view.home != MEMBER_HOME_HOST or view.data == 0 or view.rows * (view.cols if view.cols > 0 else 1) != 1:
        return False
    var at = view.data + view.offset * view.stride * view.element_bytes()
    var code = view.dtype & 255
    if code == MEMBER_I64:
        return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=0] < 0
    if code == MEMBER_I32:
        return MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=0] < 0
    return False


def member_result_shaped_by(mut field: ResultArray, extents: MemberMatrix) raises:
    """`field` laid out at the rank and extents an integer export block holds (lane runtime-decisions; was python_capi
    `_shaped`, the "shaped" answer form every other adapter lacked: RandomStream's draws in NumPy's size shape). An
    EMPTY block is rank 0 (one value: Python's scalar for size=None); n extents rank n (at most 8). The bytes are not
    moved (row-major either way); extents that do not cover the field's elements are refused in words. Once per such
    RESULT call, over a handful of extents."""
    if extents.home != MEMBER_HOME_HOST:
        raise Error("RuntimeError: mojolearn core: the extents of " + field.name + " were exported as device words")
    var code = extents.dtype & 255
    var rows = extents.rows if extents.rows > 0 and extents.data != 0 else 0
    if extents.rows <= 1 and extents.cols == 0:
        # lane fix-verify (round 1: identity.fn-randstreams-draws.scalar refused "the extents of values cover
        # 134500121281176 values, the field holds 1"): a member's export of NO extents is a 1 x 0 row (RandomStream's
        # shape of size=None: `1, len(shape)` over an empty list whose storage pointer is not null), EMPTY as the
        # 0 x 0 block is; it was read as one extent from the word past the list. One compare per such RESULT call
        rows = 0
    var cols = extents.cols if extents.cols > 0 else 1
    if rows > 0 and code != MEMBER_I64 and code != MEMBER_I32:
        raise Error("RuntimeError: mojolearn core: the extents of " + field.name + " are not an integer block")
    var dims = List[Int]()
    var total = 1
    var element = extents.element_bytes()
    var first = extents.data + extents.offset * extents.stride * element
    for r in range(rows):  # small-loop(the extents' rows: one, or one per axis)
        for c in range(cols):  # small-loop(the extents of one row: at most 8)
            var at = first + (r * extents.stride + c) * element
            var e = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=0]) if code == MEMBER_I64 else Int(
                MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=0])
            if e < 0:
                raise Error("RuntimeError: mojolearn core: " + field.name + " has a negative extent " + String(e))
            dims.append(e)
            total *= e
    var n = len(dims)
    if n > 8:
        raise Error("RuntimeError: mojolearn core: " + field.name + " has " + String(n) + " extents (at most 8)")
    if total != field.count():
        raise Error("RuntimeError: mojolearn core: the extents of " + field.name + " cover " + String(total)
            + " values, the field holds " + String(field.count()))
    member_result_reshape(field, dims^)


def member_result_field_rows(mut field: ResultArray, extents: MemberMatrix, keep_rows: Bool) raises:
    """THE FIELD FORM (lane fix-convc-audit; the schema's method "field_block"; was the old package's spherical
    transforms' output shape): a rows x cols answer whose every row is ONE FIELD laid out as (rows, *extents), the
    int64 extents the member's block holds, with a last axis of 2 when a row holds twice their values (pairs=True's
    float32 (re, im) pairs); the rows axis dropped when `keep_rows` is False (X's rows held ONE field together: Python's
    X of one field answers one field). A row of any other size is refused in words. The bytes are not moved. Once per
    RESULT call of such a method, over 2 .. 3 extents."""
    if extents.home != MEMBER_HOME_HOST or extents.data == 0 or (extents.dtype & 255) != MEMBER_I64:
        raise Error("RuntimeError: mojolearn core: the field extents of " + field.name + " are not a host int64 block")
    var n = extents.rows * max(extents.cols, 1)
    var src = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=extents.data)
    var dims = List[Int](capacity=n + 2)
    if keep_rows:
        dims.append(field.rows)
    var per = 1
    for a in range(n):  # small-loop(one field's extents: 2 or 3)
        dims.append(Int(src[unsafe_offset=a]))
        per *= Int(src[unsafe_offset=a])
    var row = field.count() // field.rows if field.rows > 0 else 0
    if row == 2 * per:
        dims.append(2)
    elif row != per:
        raise Error("RuntimeError: mojolearn core: a row of " + field.name + " holds " + String(row)
            + " values, one field " + String(per))
    if not keep_rows and field.rows != 1:
        raise Error("RuntimeError: mojolearn core: " + field.name + " answers " + String(field.rows)
            + " fields of an X of one field")
    if len(dims) > 8:
        raise Error("RuntimeError: mojolearn core: " + field.name + " has " + String(len(dims)) + " extents (at most 8)")
    member_result_reshape(field, dims^)


def member_result_cut_by(mut result: List[ResultArray], values: String, counts: String, leaf_tuple: Bool) raises:
    """THE CUT BY COUNTS (lane thin4-core, D1 d / g; was python_capi `_split_by` / `_SplitFields` (MultiOutputClassifier
    .classes_ cut by class_counts) and `_Estimator._ragged_out` (MultiLabelBinarizer.inverse_transform's labels cut by
    the per-row counts)): the field `values` (numbers, or TEXT values) cut into the list of its parts "<j>", part j the
    counts[j] values after the earlier parts', and the `counts` field removed. "@nesting" declares the root a LIST of
    len(counts); with `leaf_tuple` each part a TUPLE of its values (Python's tuple of labels), else each an array. Counts
    that are negative or do not cover the field are refused in words. Once per such answer; each value copied once."""
    var at_v = -1
    var at_c = -1
    for f in range(len(result)):  # small-loop(the fields of one result)
        if result[f].name == values:
            at_v = f
        elif result[f].name == counts:
            at_c = f
    if at_v < 0 or at_c < 0:
        raise Error("RuntimeError: mojolearn core: the cut of " + values + " by " + counts + " lacks a field")
    var sizes = List[Int]()
    var c = result[at_c].count()
    var cp = Int(result[at_c].data.unsafe_ptr())
    for j in range(c):  # native data loop (the counts: one per part)
        var k: Int
        if result[at_c].dtype == MEMBER_I64:
            k = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=cp)[unsafe_offset=j])
        elif result[at_c].dtype == MEMBER_I32:
            k = Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=cp)[unsafe_offset=j])
        elif result[at_c].dtype == MEMBER_F64:
            k = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=cp)[unsafe_offset=j])
        else:
            raise Error("RuntimeError: mojolearn core: the counts " + counts + " are not integers")
        if k < 0:
            raise Error("RuntimeError: mojolearn core: " + counts + " holds a negative count")
        sizes.append(k)
    _ = len(result[at_c].data)  # read through `cp` above
    var total = 0
    for j in range(len(sizes)):  # small-loop(the parts)
        total += sizes[j]
    # lane thin5-core (D2 b; AGENTS.md part 6): no `ref` into `result` is held across its change. What the cut needs of
    # the values field is read into locals first: its count, dtype and bytes (its bytes SWAPPED out, not copied, the
    # field is dropped below); then the two fields are popped and the parts appended in place: each value copied ONCE
    # (into its part), no field beside the pair copied.
    var n = result[at_v].count()
    if total != n:
        raise Error("RuntimeError: mojolearn core: the counts " + counts + " cover " + String(total) + " of the "
            + String(n) + " values of " + values)
    var dtype = result[at_v].dtype
    var item = result[at_v].byte_count() // max(n, 1)
    var whole_data = List[UInt8]()
    swap(whole_data, result[at_v].data)
    _ = result.pop(max(at_v, at_c))
    _ = result.pop(min(at_v, at_c))
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(whole_data.unsafe_ptr()))
    var n_bytes = len(whole_data)
    var nesting = ResultNesting()
    if dtype == SCHEMA_DTYPE_TEXT:
        # TEXT values (NUL-ended, back to back): part j the bytes of its counts[j] values, their NULs kept
        var at = 0
        for j in range(len(sizes)):  # native data loop (the parts: their values' bytes, once)
            var bytes = List[UInt8]()
            var left = sizes[j]
            while left > 0 and at < n_bytes:  # driver-loop: over this part's values
                bytes.append(src[unsafe_offset=at])
                if src[unsafe_offset=at] == 0:
                    left -= 1
                at += 1
            if len(bytes) == 0:
                bytes.append(UInt8(0))  # (an empty part: no value, one byte of storage)
            if leaf_tuple:
                nesting.as_tuple(String(j), sizes[j])
            result.append(ResultArray(String(j), SCHEMA_DTYPE_TEXT, 1, sizes[j], 0, bytes^))
    else:
        var start = 0
        for j in range(len(sizes)):  # native data loop (the parts: one memcpy each)
            var k = sizes[j]
            var data = List[UInt8](length=max(k * item, 8), fill=UInt8(0))
            if k > 0:
                unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr())),
                              src=src.unsafe_offset(start * item), count=k * item)
            if leaf_tuple:
                nesting.as_tuple(String(j), k)
            result.append(ResultArray(String(j), dtype, 1, k, 0, data^))
            start += k
    _ = len(whole_data)  # read through `src` above
    nesting.as_list(String(""), len(sizes))
    var declared = nesting.fields()
    for d in range(len(declared)):  # small-loop(the three nesting fields)
        result.append(declared[d].copy())


def member_result_pair_dict(mut result: List[ResultArray], first: String, names: List[String]) raises:
    """THE PAIR ANSWER (lane thin4-core, D1 f; was python_capi `_shaped`'s key, Generator.dropout's (y, key)): the
    fields of `result` answered as the pair (first, {name: value}): field `first` renamed "0", each field of `names`
    renamed "1.<name>" in that order (the dict's key order), any other field after them as it was, and "@nesting"
    declaring the root a TUPLE of 2 ("1" a mapping by default). A missing field is refused in words. Once per such
    RESULT call; a handful of fields moved, no element copied."""
    var out = List[ResultArray](capacity=len(result) + 3)
    var used = List[Bool](length=len(result), fill=False)
    var at = -1
    for f in range(len(result)):  # small-loop(the fields of one result)
        if result[f].name == first:
            at = f
            break
    if at < 0:
        raise Error("RuntimeError: mojolearn core: the pair's first output " + first + " is not in the result")
    var head = result[at].copy()
    head.name = String("0")
    out.append(head^)
    used[at] = True
    for k in range(len(names)):  # small-loop(the dict's names: a handful)
        var found = -1
        for f in range(len(result)):  # small-loop(the fields of one result)
            if not used[f] and result[f].name == names[k]:
                found = f
                break
        if found < 0:
            raise Error("RuntimeError: mojolearn core: the pair's output " + names[k] + " is not in the result")
        var item = result[found].copy()
        item.name = "1." + names[k]
        out.append(item^)
        used[found] = True
    for f in range(len(result)):  # small-loop(the fields of one result: any beside the pair's)
        if not used[f]:
            out.append(result[f].copy())
    var nesting = ResultNesting()
    nesting.as_tuple(String(""), 2)
    var declared = nesting.fields()
    for d in range(len(declared)):  # small-loop(the three nesting fields)
        out.append(declared[d].copy())
    result = out^


def member_result_reshape(mut field: ResultArray, var dims: List[Int]):
    """`field` laid out at `dims` (rank len(dims), 0 .. 8; their product its element count, which the caller checked):
    the bytes are not moved (row-major either way). The one layout writer of `member_result_shaped_by` and of the
    answer in X's shape (lane thin4-core, capi `_x_answer_result`). Once per such field."""
    var n = len(dims)
    field.shape = List[Int]()
    # (lane core-audit: a layout with a zero extent past the first holds no element: rank >= 2 with `cols` 0, the
    # field's `is_zero_width()`, read from the layout written here)
    if n == 0:
        field.rank = 0
        field.rows = 1
        field.cols = 0
    elif n == 1:
        field.rank = 1
        field.rows = dims[0]
        field.cols = 0
    elif n == 2:
        field.rank = 2
        field.rows = dims[0]
        field.cols = dims[1]
    else:
        var rest = 1
        for a in range(1, n):  # small-loop(the extents after the first: at most 7)
            rest *= dims[a]
        field.rank = n
        field.rows = dims[0]
        field.cols = rest
        field.shape = dims^


# ---- THE LIST-OF-ARRAYS RESULT FORM (audit runtime-decisions, 2026-12-09; was the nine adapters' hand-made cutting:
# python_capi `_split_cols` / `_split_by` / `_SplitFields` / `_split_outputs`, plan.py's SPLIT rule in every template)
#
# An output whose answer is a LIST OF ARRAYS (a multi-output classifier's predict_proba, one (n, k_j) array per output;
# a flat answer cut by per-item lengths) is answered by the core in the RESULT's existing nested form
# (core/result_store.mojo THE NESTING OF A DOTTED RESULT): its items are the fields "<output>.0" .. "<output>.<t-1>",
# each with its own rank, extents and dtype, and "@nesting" lists "<output>" as a LIST of t items. A keyed answer (one
# array per key) is the fields "<output>.<key>" with no nesting entry (the grammar's default: a mapping). So the RESULT
# itself carries the item count, each item's shape and each key: every adapter reads it with mojolearn_result_count /
# _name / _shape / _get as it reads any nested RESULT, and cuts nothing. The cut is checked here: sizes that do not
# cover the answer are refused in the SPLIT rule's words (plan.py SPLIT_COVER_TEXT). Once per such RESULT call; the
# copy is one memcpy per item row (by columns) or per item (by rows).


def member_result_list_sizes(view: MemberMatrix) raises -> List[Int]:
    """The per-item sizes an integer export block holds (int64 or int32, any shape: its elements in order). Once per
    list output."""
    var out = List[Int]()
    if view.home != MEMBER_HOME_HOST:
        raise Error("RuntimeError: mojolearn core: a list's item sizes were exported as device words")
    var n = view.rows * (view.cols if view.cols > 0 else 1)
    if n <= 0 or view.data == 0:
        return out^
    var code = view.dtype & 255
    if code != MEMBER_I64 and code != MEMBER_I32:
        raise Error("RuntimeError: mojolearn core: a list's item sizes are not an integer block")
    var at = view.data + view.offset * view.stride * view.element_bytes()
    for i in range(n):  # small-loop(the list's items: one per output or group)
        var e = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=i]) if code == MEMBER_I64 else Int(
            MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=i])
        if e < 0:
            raise Error("RuntimeError: mojolearn core: a list item has a negative size " + String(e))
        out.append(e)
    return out^


def member_result_per_output_list(mut result: List[ResultArray], name: String) raises:
    """Lane core12 (last-py N1; was python_capi `_list_fields(result, "output")`, the index sort and list choice every
    adapter made of a METHOD's per-output fields): an admit method's PER-OUTPUT output (schema "per_output": the member
    writes one RESULT field "output<k>" per program output, k = 0, 1, ...) answered as the LIST `name` of the fields
    "<name>.<k>" in k's order, "@nesting" listing `name` as a LIST of their count, so each language's one nested
    reader gives the list. A RESULT that already carries "@nesting" (another nested answer) is left as it is (the
    member's own nesting wins); no "output<k>" fields: nothing. Once per such call over the RESULT's fields (a
    handful); no array is copied (names only)."""
    for f in range(len(result)):  # small-loop(the fields of one result)
        if result[f].name.startswith("@nesting"):
            return
    var count = 0
    while True:  # small-loop(the program's outputs, k = 0, 1, ... until a field is missing)
        var want = "output" + String(count)
        var at = -1
        for f in range(len(result)):  # small-loop(the fields of one result)
            if result[f].name == want:
                at = f
                break
        if at < 0:
            break
        result[at].name = name + "." + String(count)
        count += 1
    if count == 0:
        return
    var nesting = ResultNesting()
    nesting.as_list(name, count)
    var declared = nesting.fields()
    for d in range(len(declared)):  # small-loop(the three nesting fields)
        result.append(declared[d].copy())


def member_result_list_by(mut result: List[ResultArray], at: Int, sizes: List[Int], by_cols: Bool,
                          mut nesting: ResultNesting) raises:
    """Field `at` of `result` (rank 1 or 2) replaced by the list of its parts "<name>.<j>": by columns (`by_cols`: part j
    the rows x sizes[j] columns after the earlier parts', a matrix even of one column) or by rows (part j the
    sizes[j] rows after the earlier parts', in the field's rank), and "<name>" listed in `nesting` as a LIST of
    len(sizes) items. Sizes that do not cover the field are refused in the SPLIT rule's words. The parts take the
    field's dtype; the field's bytes are copied once (one memcpy per row of a part, or per part)."""
    # (lane core-audit: the field's words are read into locals and its bytes SWAPPED out, not copied, and each part
    # MOVES into the result: the field was copied whole and every part copied again before)
    var name = result[at].name.copy()
    var rows = result[at].rows
    var cols = result[at].cols if result[at].cols > 0 else 1
    var dtype = result[at].dtype
    var rank = result[at].rank
    var whole_cols = result[at].cols
    if dtype == SCHEMA_DTYPE_TEXT:
        raise Error("RuntimeError: mojolearn core: the list output " + name + " is TEXT (a list of numbers only)")
    if rank > 2:
        raise Error("RuntimeError: mojolearn core: the list output " + name + " has rank " + String(rank))
    var total = 0
    for j in range(len(sizes)):  # small-loop(the list's items)
        total += sizes[j]
    var extent = cols if by_cols else rows
    if total != extent:
        raise Error("RuntimeError: mojolearn: the per-output counts of " + name + " cover " + String(total)
            + " of the answer's " + String(extent) + (String(" columns") if by_cols else String(" rows")))
    var item = result[at].byte_count() // max(result[at].count(), 1)
    var whole_data = List[UInt8]()
    swap(whole_data, result[at].data)
    var src = Int(whole_data.unsafe_ptr())
    var parts = List[ResultArray]()
    var start = 0
    for j in range(len(sizes)):  # small-loop(the list's items)
        var k = sizes[j]
        var data: List[UInt8]
        if by_cols:
            data = List[UInt8](length=max(rows * k * item, 8), fill=UInt8(0))
            for r in range(rows):  # native data loop (one part's rows: one memcpy each)
                if k > 0:
                    unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(
                                      data.unsafe_ptr()) + r * k * item),
                                  src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src
                                      + (r * cols + start) * item), count=k * item)
            parts.append(ResultArray(name + "." + String(j), dtype, 2, rows, k, data^))
        else:
            var width = cols * item
            data = List[UInt8](length=max(k * width, 8), fill=UInt8(0))
            if k > 0:
                unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr())),
                              src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src + start * width),
                              count=k * width)
            parts.append(ResultArray(name + "." + String(j), dtype, rank, k,
                                     whole_cols if rank == 2 else 0, data^))
        start += k
    _ = len(whole_data)  # read through `src` above
    _ = result.pop(at)
    for j in range(len(parts)):  # small-loop(the list's items)
        var moved = ResultArray(String(""), 0, 0, 0, 0, List[UInt8]())
        swap(moved, parts[j])  # (the part moves: its bytes are not copied again)
        result.insert(at + j, moved^)
    nesting.as_list(name, len(sizes))


def member_result_list_dsts_ready(sizes: List[Int], dsts: List[MemberMatrix]) raises:
    """The checks of `member_result_list_into` that need no answer (lane thin3-core, audit of thin2-core item 3): the
    dst count, each dst a host array with data and sizes[j] columns. Run BEFORE the member is called, so a wrong dst
    costs no fit work and nothing is written; the answer's rows and dtype are checked by `member_result_list_into`
    before its first write. One compare per output."""
    var t = len(sizes)
    if len(dsts) != t:
        raise Error("ValueError: mojolearn core C API: this fit has " + String(t) + " outputs: give " + String(t)
            + " dsts (one per output), got " + String(len(dsts)))
    for j in range(t):  # small-loop(the fit's outputs: one check of each dst)
        ref d = dsts[j]
        var d_cols = d.cols if d.cols > 0 else 1
        if d.home != MEMBER_HOME_HOST or d.data == 0 or d_cols != sizes[j]:
            raise Error("ValueError: mojolearn core C API: dst " + String(j) + " holds output " + String(j)
                + ": a host array of " + String(sizes[j]) + " columns (mojolearn_member_list_counts gives the "
                + "counts), got " + String(d.rows) + " x " + String(d.cols)
                + (String(" in device memory") if d.home != MEMBER_HOME_HOST else String(""))
                + (String(" with no data") if d.data == 0 else String("")))


def member_result_list_into(whole: ResultArray, sizes: List[Int], dsts: List[MemberMatrix]) raises:
    """THE LIST FORM INTO THE CALLER'S DSTS (lane thin2-core, 2026-12-09; the dst form of the RESULT list above): the
    answer `whole` (rows x sum(sizes), as the member wrote it once) cut BY COLUMNS straight into dst j, rows x sizes[j]
    in the answer's dtype in host memory (a one-column part may be a vector of rows). A dst count, shape, dtype or home
    that differs is refused in words, so nothing is written. One copy of the answer (the RESULT list's cost, no RESULT
    kept), across the host's cores by row chunks: a memcpy per row per output."""
    var t = len(sizes)
    if len(dsts) != t:
        raise Error("ValueError: mojolearn core C API: this fit has " + String(t) + " outputs: give " + String(t)
            + " dsts (one per output), got " + String(len(dsts)))
    var rows = whole.rows
    var cols = whole.cols if whole.cols > 0 else 1
    var total = 0
    for j in range(t):  # small-loop(the fit's outputs)
        total += sizes[j]
    if total != cols:
        raise Error("RuntimeError: mojolearn: the per-output counts cover " + String(total) + " of the answer's "
            + String(cols) + " columns")
    var addresses = List[Int](capacity=t)
    var offsets = List[Int](capacity=t)
    var widths = List[Int](capacity=t)
    var start = 0
    for j in range(t):  # small-loop(the fit's outputs: one check of each dst)
        ref d = dsts[j]
        var d_cols = d.cols if d.cols > 0 else 1
        if d.home != MEMBER_HOME_HOST or d.data == 0 or d.rows != rows or d_cols != sizes[j] or (
                d.dtype & 255) != whole.dtype:
            raise Error("ValueError: mojolearn core C API: dst " + String(j) + " holds output " + String(j)
                + ": a host array of " + String(rows) + " x " + String(sizes[j]) + " in dtype " + String(whole.dtype)
                + " (mojolearn_member_list_counts gives the counts), got " + String(d.rows) + " x " + String(d.cols)
                + " in dtype " + String(d.dtype & 255))
        addresses.append(d.data)
        offsets.append(start)
        widths.append(sizes[j])
        start += sizes[j]
    if rows <= 0:
        return
    var item = whole.byte_count() // max(whole.count(), 1)
    var src = Int(whole.data.unsafe_ptr())
    var at_addresses = Int(addresses.unsafe_ptr())
    var at_offsets = Int(offsets.unsafe_ptr())
    var at_widths = Int(widths.unsafe_ptr())
    var tasks = max(host_predict_task_count_work(rows, rows * cols * item), 1)
    var chunk = host_predict_chunk(rows, tasks)

    def _rows(task: Int) {imm src, imm at_addresses, imm at_offsets, imm at_widths, imm t, imm rows, imm cols,
                          imm item, imm chunk}:
        var dst_at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at_addresses)
        var off_at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at_offsets)
        var width_at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at_widths)
        for r in range(task * chunk, min(rows, task * chunk + chunk)):  # native data loop (this task's rows)
            for j in range(t):  # small-loop(the fit's outputs)
                var k = width_at[unsafe_offset=j]
                if k > 0:
                    unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst_at[unsafe_offset=j]
                                      + r * k * item),
                                  src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src
                                      + (r * cols + off_at[unsafe_offset=j]) * item),
                                  count=k * item)

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    _ = len(addresses)  # read through their addresses by the tasks
    _ = len(offsets)
    _ = len(widths)
    _ = len(whole.data)


# ---- THE RESULT CONTAINERS (lane thin2-core, 2026-12-09; adapters-thin-TABLE.md rows 16-17, 32): two output forms
# every adapter decoded by hand, answered by the core in the RESULT itself.


def member_result_text_value(field: ResultArray) raises -> ResultArray:
    """Row 32 (a U8 output the schema marks "text" "utf8" / "json": a model's config, a report): its bytes as ONE TEXT
    value (rank 0, NUL-ended, the RESULT's TEXT form), its trailing NULs dropped (an entry pads a JSON text with NULs;
    the old adapters cut them: python_capi `_decode_text`, Go admit.go:270, Julia, R glue.c:1645, MATLAB, Lean). A JSON
    text stays text: parsing it into the language's value is that language's reading. Once per such output."""
    var n = field.count()
    var at = Int(field.data.unsafe_ptr())
    var bytes = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=at)
    var end = n
    while end > 0 and bytes[unsafe_offset=end - 1] == 0:  # native data loop (the padding NULs at the end, a few)
        end -= 1
    var text = List[UInt8](capacity=end + 1)
    for i in range(end):  # native data loop (the text's bytes, once per output)
        text.append(bytes[unsafe_offset=i])
    text.append(UInt8(0))
    _ = len(field.data)  # read through `bytes` above
    return ResultArray(field.name.copy(), SCHEMA_DTYPE_TEXT, 0, 1, 0, text^)


def member_result_text_join(field: ResultArray) raises -> ResultArray:
    """A TEXT field of several values (NUL-ended, back to back) as ONE TEXT value (rank 0): the values joined with no
    separator (lane thin3-core, thin3-g3 NEEDS 2: a "utf8" / "json" output the member writes in pieces; was Lean's
    `ml_text_form` join). The NULs between values are dropped; one NUL ends the joined text. Once per such output."""
    var n = len(field.data)
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(field.data.unsafe_ptr()))
    var text = List[UInt8](capacity=n + 1)
    for i in range(n):  # native data loop (the text's bytes, once per output)
        if src[unsafe_offset=i] != 0:
            text.append(src[unsafe_offset=i])
    text.append(UInt8(0))
    _ = len(field.data)  # read through `src` above
    return ResultArray(field.name.copy(), SCHEMA_DTYPE_TEXT, 0, 1, 0, text^)


def member_result_state_rows(handles: ResultArray, families: ResultArray) raises -> ResultArray:
    """Rows 16-17 (a function output of state handles with its "state_family" output: cross_validate's estimator under
    return_estimator): the handles answered as int64 rows (family, handle), n x 2, named as the handles' output, the
    form of every state output (FUNCTION_OUTPUT_STATE's [family, handle]); the families output then leaves the RESULT.
    A handle 0 keeps its row (the language's None). So no adapter pairs two outputs or invents a missing family (C++
    answered -1, Rust / Lean / Mojo 0). Counts that differ are refused. Once per such output."""
    var n = handles.count()
    if families.count() != n or handles.dtype != MEMBER_I64 or families.dtype != MEMBER_I64:
        raise Error("RuntimeError: mojolearn core: the state handles " + handles.name + " (" + String(n)
            + ") and their families " + families.name + " (" + String(families.count()) + ") are not int64 of one count")
    var data = List[UInt8](length=max(n * 16, 8), fill=UInt8(0))
    var out = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))
    var h = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(handles.data.unsafe_ptr()))
    var f = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(families.data.unsafe_ptr()))
    for i in range(n):  # small-loop(the call's states: one per fold)
        out[unsafe_offset=2 * i] = f[unsafe_offset=i]
        out[unsafe_offset=2 * i + 1] = h[unsafe_offset=i]
    _ = len(handles.data)  # read through `h` / `f` above
    _ = len(families.data)
    return ResultArray(handles.name.copy(), MEMBER_I64, 2, n, 2, data^)


# ---- THE PAIRS FORM (lane thin2-core, 2026-12-09; a window method's "pairs": LeavePOut.split_window, the window of an
# "iterated" split; was every adapter's cut by the ends: python_capi `_folds_of`, the C++ / Rust / Go `Windows`, the
# R / Julia / MATLAB iterators undone because they yielded the four flat vectors)
#
# A splitter answers every split's two sides END TO END: <first> (train rows of every split), <first>_ends (where each
# split's train rows end), <second>, <second>_ends. The pairs form replaces those four fields by the LIST of the splits'
# (first, second) pairs in the nested grammar (core/result_store.mojo): fields "<j>.0" (split j's first side) and
# "<j>.1" (its second), each rank 1 in the field's dtype; "@nesting" lists every "<j>" as a TUPLE of 2, then the root ""
# as a LIST of the splits. Split order is the member's (scikit-learn's: LeavePOut's lexicographic combinations). Every
# adapter then yields the pairs as it reads any nested RESULT and cuts nothing. Ends that decrease or pass their field
# are refused. Once per window call; one memcpy per side per split (the bytes the four fields held, once).


def _pair_ends(field: ResultArray) raises -> List[Int]:
    """The split ends an int64 rank-1 field holds (`member_result_pairs`)."""
    if field.dtype != MEMBER_I64:
        raise Error("RuntimeError: mojolearn core: the split ends " + field.name + " are not int64")
    var n = field.count()
    var out = List[Int](capacity=n)
    var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(field.data.unsafe_ptr()))
    for i in range(n):  # native data loop (one end per split of the window)
        out.append(Int(words[unsafe_offset=i]))
    return out^


def _pair_check(whole: ResultArray, ends: List[Int]) raises:
    """Ends that never decrease and stay inside the rank-1 field `whole` (`member_result_pairs`), refused in words
    before anything is allocated. One int compare per split."""
    var n = whole.count()
    var lo = 0
    for j in range(len(ends)):  # native data loop (one end per split of the window)
        var hi = ends[j]
        if hi < lo or hi > n:
            raise Error("RuntimeError: mojolearn core: a split of " + whole.name + " runs from " + String(lo) + " to "
                + String(hi) + ", past its " + String(n) + " rows")
        lo = hi


def member_result_pairs(mut result: List[ResultArray], first: String, second: String) raises:
    """THE PAIRS FORM (above): the fields `first`, `first`_ends, `second`, `second`_ends of `result` replaced by the
    list of (first, second) pairs "<j>.0" / "<j>.1" with their "@nesting" fields. A missing field, ends of different
    counts, or ends that decrease or pass their field are refused in words before anything is written. Order: the
    splits in the member's order (LeavePOut: scikit-learn's, itertools' lexicographic combinations of the test rows,
    the train rows every other row ascending: model_selection/split_member.mojo `_lpo_window`), side 0 the first
    (train), side 1 the second (test). Lane thin3-core: the pair fields are made in split order (each its own buffer,
    allocated once, unfilled), then the rows are copied into them ACROSS THE HOST'S CORES by blocks of splits (each
    task its own splits' memcpys, so the bytes do not depend on the task count): the output is the same for every
    worker count."""
    var first_ends = first + "_ends"
    var second_ends = second + "_ends"
    var at_a = -1
    var at_a_ends = -1
    var at_b = -1
    var at_b_ends = -1
    for f in range(len(result)):  # small-loop(the fields of one result: the four)
        if result[f].name == first:
            at_a = f
        elif result[f].name == first_ends:
            at_a_ends = f
        elif result[f].name == second:
            at_b = f
        elif result[f].name == second_ends:
            at_b_ends = f
    if at_a < 0 or at_a_ends < 0 or at_b < 0 or at_b_ends < 0:
        raise Error("RuntimeError: mojolearn core: the pairs answer needs the fields " + first + ", " + first_ends
            + ", " + second + " and " + second_ends)
    var a_ends = _pair_ends(result[at_a_ends])
    var b_ends = _pair_ends(result[at_b_ends])
    if len(a_ends) != len(b_ends):
        raise Error("RuntimeError: mojolearn core: " + first_ends + " holds " + String(len(a_ends)) + " splits and "
            + second_ends + " " + String(len(b_ends)))
    var n = len(a_ends)
    _pair_check(result[at_a], a_ends)
    _pair_check(result[at_b], b_ends)
    var a_item = result[at_a].byte_count() // max(result[at_a].count(), 1)
    var b_item = result[at_b].byte_count() // max(result[at_b].count(), 1)
    var kept = List[ResultArray](capacity=len(result) - 4 + 2 * n + 3)
    for f in range(len(result)):  # small-loop(the fields of one result: any beside the four)
        if f != at_a and f != at_a_ends and f != at_b and f != at_b_ends:
            kept.append(result[f].copy())
    var base = len(kept)
    var nesting = ResultNesting()
    var a = 0
    var b = 0
    var total = 0
    # the pair fields, in split order (the RESULT's order); their bytes are copied below across the cores
    for j in range(n):  # native data loop (the window's splits: two fields each, allocated once)
        var ka = a_ends[j] - a
        var kb = b_ends[j] - b
        var da = List[UInt8](unsafe_uninit_length=max(ka * a_item, 8))
        var db = List[UInt8](unsafe_uninit_length=max(kb * b_item, 8))
        kept.append(ResultArray(String(j) + ".0", result[at_a].dtype, 1, ka, 0, da^))
        kept.append(ResultArray(String(j) + ".1", result[at_b].dtype, 1, kb, 0, db^))
        nesting.as_tuple(String(j), 2)
        total += ka * a_item + kb * b_item
        a = a_ends[j]
        b = b_ends[j]
    if n > 0:
        # every pair field's address, then the copies: task t owns splits [t * chunk, ...), each split's two memcpys
        # (rows [end of split j-1, end of split j) of each side); no two tasks write one byte
        var dst = List[Int](capacity=2 * n)
        for f in range(base, base + 2 * n):  # native data loop (the pair fields' addresses)
            dst.append(Int(kept[f].data.unsafe_ptr()))
        var src_a = Int(result[at_a].data.unsafe_ptr())
        var src_b = Int(result[at_b].data.unsafe_ptr())
        var ends_a = Int(a_ends.unsafe_ptr())
        var ends_b = Int(b_ends.unsafe_ptr())
        var dst_at = Int(dst.unsafe_ptr())
        var tasks = max(host_predict_task_count_work(n, total), 1)
        var chunk = host_predict_chunk(n, tasks)

        def _copy(task: Int) {imm dst_at, imm src_a, imm src_b, imm ends_a, imm ends_b, imm a_item, imm b_item, imm n,
                              imm chunk}:
            var d = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=dst_at)
            var ea = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=ends_a)
            var eb = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=ends_b)
            for j in range(task * chunk, min(n, task * chunk + chunk)):  # native data loop (this task's splits)
                var lo_a = ea[unsafe_offset=j - 1] if j > 0 else 0
                var lo_b = eb[unsafe_offset=j - 1] if j > 0 else 0
                var ka = ea[unsafe_offset=j] - lo_a
                var kb = eb[unsafe_offset=j] - lo_b
                if ka > 0:
                    unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=d[unsafe_offset=2 * j]),
                                  src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src_a
                                      + lo_a * a_item), count=ka * a_item)
                if kb > 0:
                    unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=d[unsafe_offset=2 * j + 1]),
                                  src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src_b
                                      + lo_b * b_item), count=kb * b_item)

        if tasks <= 1:
            _copy(0)
        else:
            host_parallelize(_copy, tasks)
        _ = len(dst)  # read through their addresses by the tasks
        _ = len(a_ends)
        _ = len(b_ends)
        _ = len(result[at_a].data)
        _ = len(result[at_b].data)
    nesting.as_list(String(""), n)  # the root after its items: a reader folding the deepest paths first meets it last
    var declared = nesting.fields()
    for d in range(len(declared)):  # small-loop(the three nesting fields)
        kept.append(declared[d].copy())
    result = kept^
