# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PRESENTED FORM, NATIVE CASES (lane core-labels-out, 2026-12-07; docs/plans/NOT_IN_CORE_2026-12-07.md rows 4-9,
24, 25). Run by core/tests/core_member_smoke.mojo `main` (`run_checks`). Each case builds its few values by hand (tens
of values: the light fixtures of the lane), so it reads the core's rules and nothing the generator emits. The
expected values are the old python_capi runtime's answers for the same input (`_map_classes`, `_ragged_out`,
`_read_result`, `_apply`'s vector rule, `_SentinelAttribute`, `_sparse_call`, `_fit`'s y routing), written out.

Cases: the TEXT labels of class codes (one table; one table per column; an int64 code buffer; a code past the
classes refused); a class-coded RESULT field as numeric labels and as TEXT; each RESULT form ("@form" VALUE, FIELDS,
STATE, STATES, NAMED_STATES with "@handles" / "@names"); the rank rule of every shape form; the presented label
dtype; y's role (labels, targets, the codes-only refusal in the old words, a raw y); the y-matrix bit taken off; the
sentinel count; a SAME sparse result's fields (a one-based CSC: values back in X's order, indices / indptr from 0).
No Python; serial (a handful of values per case).
"""
from core.abi.abi_core import MemberMatrix, MEMBER_OP_FIT
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_labels import (
    MemberLabels, member_labels_text_values, MEMBER_CLASSES_GIVEN, MEMBER_CLASSES_LABELS,
)
from core.member_result import (
    member_result_labels, member_result_form, member_result_sparse_same, RESULT_FORM_VALUE, RESULT_FORM_FIELDS,
    RESULT_FORM_STATE, RESULT_FORM_STATES, RESULT_FORM_NAMED_STATES,
)
from core.member_present import (
    member_present_rank, member_present_label_dtype, member_present_y_role, member_present_take_y_matrix,
    MEMBER_Y_MATRIX,
)
from core.member_schema_run import SchemaAttributeRead, schema_sentinel_count
from core.member_schema_types import (
    SchemaEstimator, SchemaMethod, SCHEMA_INPUT_X, SCHEMA_INPUT_Y, SCHEMA_INPUT_Y_CODES, SCHEMA_INPUT_Y_LABELS,
    SCHEMA_OUTPUT_SELF, SCHEMA_DTYPE_TEXT, SCHEMA_SHAPE_FORM_UNSET, SCHEMA_SHAPE_FORM_VECTOR,
    SCHEMA_SHAPE_FORM_MATRIX, SCHEMA_SHAPE_FORM_BY_Y, SCHEMA_SHAPE_FORM_X3,
)
from core.result_store import ResultArray
from core.sparse_admit import SparseDesc, SparseCsr32, SPARSE_CSC, SPARSE_ONE_BASED

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _require(ok: Bool, message: String) raises:
    if not ok:
        raise Error("labels_out_suite: " + message)


def _bytes_of(text: String) -> List[UInt8]:
    """`text` with every '|' as a NUL (the TEXT form written out)."""
    var out = List[UInt8]()
    var src = text.as_bytes()
    for b in range(len(src)):  # small-loop(the bytes of one expected text)
        out.append(UInt8(0) if src[b] == UInt8(124) else src[b])
    return out^


def _same_bytes(got: List[UInt8], want: List[UInt8]) -> Bool:
    if len(got) != len(want):
        return False
    for b in range(len(got)):  # small-loop(the bytes of one value list)
        if got[b] != want[b]:
            return False
    return True


def _text_classes(text: String) -> MemberLabels:
    """TEXT classes from "a|b|c|" (each class and its NUL, in class order)."""
    var bytes = _bytes_of(text)
    var offsets = List[UInt64]()
    var start = 0
    for b in range(len(bytes)):  # small-loop(the bytes of the classes)
        if bytes[b] == 0:
            offsets.append(UInt64(start))
            start = b + 1
    return MemberLabels(offsets^, bytes^)


def _text_case() raises:
    # python_capi `_map_classes`: classes_ ['ant', 'bee', 'cat'], indices [2, 0, 1, 2] -> ['cat', 'ant', 'bee', 'cat']
    var labels = List[MemberLabels]()
    labels.append(_text_classes("ant|bee|cat|"))
    var codes: List[Int32] = [2, 0, 1, 2]
    var got = member_labels_text_values(labels, Int(codes.unsafe_ptr()), MEMBER_I32, 4, 1)
    _ = len(codes)
    _require(_same_bytes(got, _bytes_of("cat|ant|bee|cat|")), "TEXT labels of int32 codes")
    var wide: List[Int64] = [1, 1, 0]
    var got64 = member_labels_text_values(labels, Int(wide.unsafe_ptr()), MEMBER_I64, 3, 1)
    _ = len(wide)
    _require(_same_bytes(got64, _bytes_of("bee|bee|ant|")), "TEXT labels of int64 codes")
    # one table per column (a MultiOutputClassifier): column 0 by ['no', 'yes'], column 1 by ['x', 'y', 'z']
    var two = List[MemberLabels]()
    two.append(_text_classes("no|yes|"))
    two.append(_text_classes("x|y|z|"))
    var grid: List[Int32] = [1, 2, 0, 0]
    var got2 = member_labels_text_values(two, Int(grid.unsafe_ptr()), MEMBER_I32, 2, 2)
    _ = len(grid)
    _require(_same_bytes(got2, _bytes_of("yes|z|no|x|")), "TEXT labels of two outputs")
    var bad: List[Int32] = [0, 3]
    var refused = False
    try:
        _ = member_labels_text_values(labels, Int(bad.unsafe_ptr()), MEMBER_I32, 2, 1)
    except error:
        refused = String(error).find("names none of the fit's classes") >= 0
    _ = len(bad)
    _require(refused, "a code past the classes is refused in words")


def _field_case() raises:
    # MultiLabelBinarizer.inverse_transform's "labels" (python_capi `_ragged_out`): codes [1, 0, 2] of classes
    # [10, 20, 30] -> [20, 10, 30] (int64 labels), and of TEXT classes ['a', 'b', 'c'] -> ['b', 'a', 'c']
    var bytes = List[UInt8](length=12, fill=UInt8(0))
    var codes = _I32P(unsafe_from_address=Int(bytes.unsafe_ptr()))
    codes[0] = 1
    codes[1] = 0
    codes[2] = 2
    var numeric = List[MemberLabels]()
    var words: List[UInt64] = [UInt64(10), UInt64(20), UInt64(30)]
    numeric.append(MemberLabels(MEMBER_I64, words^))
    var field = member_result_labels(ResultArray(String("labels"), MEMBER_I32, 1, 3, 0, bytes.copy()), numeric)
    _require(field.dtype == MEMBER_I64 and field.rows == 3, "numeric labels keep the field's shape in their dtype")
    var got = _I64P(unsafe_from_address=Int(field.data.unsafe_ptr()))
    _require(got[0] == 20 and got[1] == 10 and got[2] == 30, "numeric labels of a class-coded field")
    # w51-native (job 0105 core_member_smoke_cases): `got` reads field's words through their address; `field` was
    # last named in `field.data.unsafe_ptr()`, so Mojo freed it before the read. Named again after it (AGENTS.md part 6)
    _ = len(field.data)
    var text = List[MemberLabels]()
    text.append(_text_classes("a|b|c|"))
    var as_text = member_result_labels(ResultArray(String("labels"), MEMBER_I32, 1, 3, 0, bytes^), text)
    _require(as_text.dtype == SCHEMA_DTYPE_TEXT and as_text.rows == 3, "TEXT labels: a TEXT field of 3 values")
    _require(_same_bytes(as_text.data, _bytes_of("b|a|c|")), "TEXT labels of a class-coded field")


def _i64(var name: String, values: List[Int64], rank: Int) -> ResultArray:
    var data = List[UInt8](length=8 * len(values), fill=UInt8(0))
    var w = _I64P(unsafe_from_address=Int(data.unsafe_ptr()))
    for k in range(len(values)):  # small-loop(a handful of words)
        w[k] = values[k]
    return ResultArray(name^, MEMBER_I64, rank, len(values) if rank > 0 else 1, 0, data^)


def _form_of(arrays: List[ResultArray]) -> Int:
    for k in range(len(arrays)):  # small-loop(the RESULT's fields)
        if arrays[k].name == "@form":
            return Int(_I64P(unsafe_from_address=Int(arrays[k].data.unsafe_ptr()))[])
    return -1


def _text_of(arrays: List[ResultArray], name: String) -> List[UInt8]:
    for k in range(len(arrays)):  # small-loop(the RESULT's fields)
        if arrays[k].name == name:
            return arrays[k].data.copy()
    return List[UInt8]()


def _form_case() raises:
    # python_capi `_read_result`: one field named as the attribute -> its value
    var value = List[ResultArray]()
    value.append(ResultArray(String("best_score_"), MEMBER_F64, 0, 1, 0, List[UInt8](length=8, fill=UInt8(0))))
    member_result_form(value, String("best_score_"))
    _require(_form_of(value) == RESULT_FORM_VALUE, "one field named as the attribute: VALUE")
    # several fields, no states -> a mapping
    var fields = List[ResultArray]()
    fields.append(ResultArray(String("mean_test_score"), MEMBER_F64, 1, 1, 0, List[UInt8](length=8, fill=UInt8(0))))
    fields.append(ResultArray(String("rank_test_score"), MEMBER_F64, 1, 1, 0, List[UInt8](length=8, fill=UInt8(0))))
    member_result_form(fields, String("cv_results_"))
    _require(_form_of(fields) == RESULT_FORM_FIELDS, "fields without states: FIELDS")
    # one handle (rank 0) beside "family" -> one state, its handle field named
    var one = List[ResultArray]()
    var h: List[Int64] = [7]
    var f: List[Int64] = [3]
    one.append(_i64(String("best_estimator_"), h, 0))
    one.append(_i64(String("family"), f, 0))
    member_result_form(one, String("best_estimator_"))
    _require(_form_of(one) == RESULT_FORM_STATE, "a rank-0 handle: STATE")
    _require(_same_bytes(_text_of(one, String("@handles")), _bytes_of("best_estimator_|")), "@handles names it")
    # a list of handles under ANOTHER name (the one int64 field beside family) -> STATES
    var many = List[ResultArray]()
    var hs: List[Int64] = [7, 8]
    var fs: List[Int64] = [3, 3]
    many.append(_i64(String("handles"), hs, 1))
    many.append(_i64(String("family"), fs, 1))
    member_result_form(many, String("estimators_"))
    _require(_form_of(many) == RESULT_FORM_STATES, "the one int64 field beside family: STATES")
    _require(_same_bytes(_text_of(many, String("@handles")), _bytes_of("handles|")), "@handles names the field")
    # a TEXT field naming each state -> NAMED_STATES
    var named = List[ResultArray]()
    named.append(_i64(String("named_estimators_"), hs, 1))
    named.append(_i64(String("family"), fs, 1))
    named.append(ResultArray(String("names"), SCHEMA_DTYPE_TEXT, 1, 2, 0, _bytes_of("lr|svc|")))
    member_result_form(named, String("named_estimators_"))
    _require(_form_of(named) == RESULT_FORM_NAMED_STATES, "a TEXT name per state: NAMED_STATES")
    _require(_same_bytes(_text_of(named, String("@names")), _bytes_of("names|")), "@names names the keys")


def _rank_case() raises:
    # python_capi `_apply`: vector = shape 1 or (shape 3 and cols 1 and not y_matrix); rank 3 of a rank-3 X
    var r = member_present_rank(SCHEMA_SHAPE_FORM_VECTOR, 5, 1, 0, False)
    _require(r[0] == 1 and r[1] == 5, "[n]: a vector")
    r = member_present_rank(SCHEMA_SHAPE_FORM_BY_Y, 5, 1, 0, False)
    _require(r[0] == 1 and r[1] == 5, "[n,t] of one column, y a vector: a vector")
    r = member_present_rank(SCHEMA_SHAPE_FORM_BY_Y, 5, 1, 0, True)
    _require(r[0] == 2 and r[1] == 5 and r[2] == 1, "[n,t] of one column, y a matrix: a matrix")
    r = member_present_rank(SCHEMA_SHAPE_FORM_BY_Y, 5, 3, 0, False)
    _require(r[0] == 2 and r[2] == 3, "[n,t] of three columns: a matrix")
    r = member_present_rank(SCHEMA_SHAPE_FORM_MATRIX, 5, 1, 0, False)
    _require(r[0] == 2 and r[2] == 1, "[n,k]: a matrix, one column included")
    r = member_present_rank(SCHEMA_SHAPE_FORM_X3, 4, 6, 3, False)
    _require(r[0] == 3 and r[1] == 4 and r[2] == 3 and r[3] == 2, "[n,t,f] of a rank-3 X: (n, t, cols / t)")
    r = member_present_rank(SCHEMA_SHAPE_FORM_UNSET, 5, 1, 0, False)
    _require(r[0] == 1, "no form: one column is a vector")
    _require(member_present_label_dtype(MEMBER_I32, MEMBER_I64) == MEMBER_I32, "numeric labels: the fit's y dtype")
    _require(member_present_label_dtype(SCHEMA_DTYPE_TEXT, MEMBER_I32) == SCHEMA_DTYPE_TEXT, "TEXT labels: TEXT")
    _require(member_present_label_dtype(-1, MEMBER_F64) == MEMBER_F64, "no y: the member's dtype")


def _role_case() raises:
    var e = SchemaEstimator(String("Demo"), 0, 0, 0)
    e.methods.append(SchemaMethod(String("fit"), MEMBER_OP_FIT, 0, SCHEMA_INPUT_X | SCHEMA_INPUT_Y,
                                  SCHEMA_OUTPUT_SELF, -1, 0))
    var classes = MEMBER_CLASSES_GIVEN
    member_present_y_role(e, True, MEMBER_OP_FIT, 0, False, True, classes)
    _require(classes == 0, "a targets fit: classes 0 (the core casts an integer y)")
    var c = SchemaEstimator(String("DemoClassifier"), 0, 0, 0)
    c.methods.append(SchemaMethod(String("fit"), MEMBER_OP_FIT, 0,
                                  SCHEMA_INPUT_X | SCHEMA_INPUT_Y | SCHEMA_INPUT_Y_CODES | SCHEMA_INPUT_Y_LABELS,
                                  SCHEMA_OUTPUT_SELF, -1, 0))
    classes = MEMBER_CLASSES_GIVEN
    member_present_y_role(c, True, MEMBER_OP_FIT, 0, False, True, classes)
    _require(classes == MEMBER_CLASSES_LABELS, "a labels fit: MEMBER_CLASSES_LABELS")
    var k = SchemaEstimator(String("DemoCodes"), 0, 0, 0)
    k.methods.append(SchemaMethod(String("fit"), MEMBER_OP_FIT, 0, SCHEMA_INPUT_X | SCHEMA_INPUT_Y | SCHEMA_INPUT_Y_CODES,
                                  SCHEMA_OUTPUT_SELF, -1, 0))
    classes = MEMBER_CLASSES_GIVEN
    var said = String("")
    try:
        member_present_y_role(k, True, MEMBER_OP_FIT, 0, False, True, classes)
    except error:
        said = String(error)
    _require(said == "NotImplementedError: DemoCodes.fit takes class codes, not labels, through the C library",
             "a codes-only fit refuses labels in the old adapter's words")
    classes = MEMBER_CLASSES_GIVEN
    member_present_y_role(k, True, MEMBER_OP_FIT, 0, True, True, classes)
    _require(classes == 0, "a y taken as given: classes 0")
    classes = 4
    member_present_y_role(k, True, MEMBER_OP_FIT, 0, False, True, classes)
    _require(classes == 4, "codes with their count are left as given")
    var y = MemberMatrix(0, 3, 1, MEMBER_F64 | MEMBER_Y_MATRIX)
    _require(member_present_take_y_matrix(y) and y.dtype == MEMBER_F64, "the y-matrix bit is taken off")
    _require(not member_present_take_y_matrix(y), "a y without the bit is a vector")


def _sentinel_case() raises:
    # OneHotEncoder.drop_idx_ [-1, 2, -1] (python_capi `_SentinelAttribute`): two entries are None
    var words: List[UInt64] = [UInt64(Int64(-1)), UInt64(2), UInt64(Int64(-1))]
    var read = SchemaAttributeRead(words^, MEMBER_I64)
    _require(schema_sentinel_count(read, -1) == 2, "the sentinel entries are counted")
    _require(schema_sentinel_count(read, -7) == 0, "no sentinel: nothing counted")


def _sparse_case() raises:
    # a one-based 3 x 2 CSC X with 3 entries: column 0 rows {1, 3}, column 1 row {2} (one-based); the admitted CSR
    # holds them in row order: (r0,c0) (r1,c1) (r2,c0), i.e. X's entries 0, 2, 1: pos = [0, 2, 1]
    var ptr: List[Int32] = [1, 3, 4]
    var idx: List[Int32] = [1, 3, 2]
    var x = SparseDesc()
    x.layout = SPARSE_CSC
    x.rows = 3
    x.cols = 2
    x.nnz = 3
    x.indices = Int(idx.unsafe_ptr())
    x.index_dtype = MEMBER_I32
    x.pointers = Int(ptr.unsafe_ptr())
    x.pointer_dtype = MEMBER_I32
    x.flags = SPARSE_ONE_BASED
    var held = SparseCsr32()
    held.pos = [Int32(0), Int32(2), Int32(1)]
    var values: List[Float32] = [10.0, 30.0, 20.0]  # the member's values, CSR order
    var result = List[ResultArray]()
    member_result_sparse_same(x, held, Int(values.unsafe_ptr()), Int(MutPointer(to=result)))
    _ = len(values)
    _ = len(ptr)
    _ = len(idx)
    _require(len(result) == 5 and result[0].name == "data" and result[4].name == "layout", "the five fields")
    var data = _F32P(unsafe_from_address=Int(result[0].data.unsafe_ptr()))
    _require(data[0] == 10.0 and data[1] == 20.0 and data[2] == 30.0, "values back in X's entry order")
    var ind = _I64P(unsafe_from_address=Int(result[1].data.unsafe_ptr()))
    _require(ind[0] == 0 and ind[1] == 2 and ind[2] == 1, "X's indices from 0")
    var ip = _I64P(unsafe_from_address=Int(result[2].data.unsafe_ptr()))
    _require(result[2].rows == 3 and ip[0] == 0 and ip[1] == 2 and ip[2] == 3, "X's pointers from 0")
    var lay = _I64P(unsafe_from_address=Int(result[4].data.unsafe_ptr()))
    _require(lay[0] == Int64(SPARSE_CSC), "X's layout")
    _ = len(result)  # w51-native: the field words above are read through their addresses (freed at last use)


def run_checks() raises:
    _text_case()
    _field_case()
    _form_case()
    _rank_case()
    _role_case()
    _sentinel_case()
    _sparse_case()
    print("labels_out_suite: PASS")
