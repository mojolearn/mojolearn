# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""THE CORE-STATE NATIVE CHECK (lane core-state, 2026-12-07; docs/plans/NOT_IN_CORE_2026-12-07.md rows 15, 19, 21, 13):
the state blob, the clone of a meta-estimator and the class-checked restore, run on the host column through the core
bodies the C library calls (core/member_meta_archive.mojo `meta_state_bytes` / `meta_state_load` / `meta_clone` /
`meta_model_load_as`), against what must hold whatever the fit's numbers are:

  a FITTED BayesianRidge (a class with no model file of its own: its blob's inner bytes are the "mojolearn-meta-1"
  hand-over walk) round-trips through the blob with EVERY exported block byte for byte equal (the same bits);
  an UNFITTED Ridge(alpha=2.5) round-trips as its class and settings, unfitted;
  a blob restored as another class, a blob of another schema and a truncated blob are refused in words;
  a BaggingRegressor(LinearRegression(), n_estimators=2) clones (the settings hand-over: a META was refused by the plain
  clone) into an unfitted BaggingRegressor with n_estimators 2;
  the nesting fields of a dotted RESULT (core/result_store.mojo ResultNesting) list each path once with its form and
  count, and are absent when every form is the default.

Fault arms (tools/identity_lanes/native_faults.checks): corestate-blob-schema (the blob writes the schema hash plus one:
every restore is refused, test_fitted_blob_round_trips_bit_for_bit fails) and corestate-clone-meta (meta_clone hands a
META to the plain clone: test_meta_clone_is_made_from_settings fails). Cost: one eight-row fit; serial by nature.
"""
from std.testing import TestSuite
from std.os import getenv  # audit verify-parts K6: the MOJOLEARN_VERIFY_TRACE print of test_meta_clone_is_made_from_settings
from checks.native_tests.testsuite_cases import require
from core.member_abi import (
    MemberCall, MemberMatrix, member_call, member_call_of, member_dtype_bytes, MEMBER_OP_EXPORT,
    MEMBER_BLOCK_BY_INDEX, MEMBER_F32,
)
from core.member_schema import schema_find
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_ESTIMATOR,
)
from core.member_state_ops import (
    member_state_new_named, member_state_free, member_state_nested_of, member_state_fit,
)
from core.member_state_table import member_state_find, member_state_mint
from core.member_host_door import MemberNamed
from core.member_host_params import member_host_class
from core.member_schema_state import MemberSchemaRecord
from core.member_meta_archive import meta_state_bytes, meta_state_load, meta_clone, STATE_BLOB_FORMAT
from core.archive_member_common import ARCHIVE_DEVICE_DEFAULT
from core.result_store import ResultNesting, RESULT_NESTING, RESULT_NESTING_FORMS, RESULT_NESTING_COUNTS
from core.result_store import RESULT_FORM_LIST, RESULT_FORM_TUPLE

#: any C API version word: the blob only has to carry back what it was given
comptime _ABI = 13
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


def _walk(handle: Int) raises -> List[List[UInt8]]:
    """Every block of the state's EXPORT-by-index walk, as bytes (its name word first)."""
    var entry = member_state_find(handle)
    var first = member_call_of(entry[].plan, entry[].state)
    first.block = 0
    first.flags = MEMBER_BLOCK_BY_INDEX
    _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, first)
    var count = first.out_cols
    var blocks = List[List[UInt8]]()
    for i in range(count):  # small-loop(the fitted blocks of one state)
        var c = member_call_of(entry[].plan, entry[].state)
        c.block = i
        c.flags = MEMBER_BLOCK_BY_INDEX
        _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, c)
        var d = c.dst
        var n = max(d.rows, 0) * max(d.cols, 1) * member_dtype_bytes(d.dtype & 255)
        var bytes = List[UInt8]()
        for k in range(8):  # the block's name word, little-endian
            bytes.append(UInt8((c.block >> (8 * k)) & 255))
        var p = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=d.data)
        for k in range(n):
            bytes.append(p[k])
        blocks.append(bytes^)
    return blocks^


def _restore(blob: List[UInt8], expected: String) raises -> Int:
    var made = meta_state_load(Int(blob.unsafe_ptr()), len(blob), ARCHIVE_DEVICE_DEFAULT, expected, _ABI)
    _ = len(blob)
    var record = MemberSchemaRecord()
    swap(record, made.record)
    return member_state_mint(made.plan.copy(), made.state, record^)


def _value_of(handle: Int, key: String) raises -> SchemaValue:
    var entry = member_state_find(handle)
    for k in range(len(entry[].record.keys)):
        if entry[].record.keys[k] == key:
            return entry[].record.values[k].copy()
    raise Error("the state holds no value " + key)


def _refused(blob: List[UInt8], expected: String, words: String) raises:
    var failed = False
    var said = String("")
    try:
        var h = _restore(blob, expected)
        member_state_free(member_state_find(h)[].family, h)
    except error:
        failed = True
        said = String(error)
    require(failed, "the restore was not refused (expected '" + words + "')")
    require(said.find(words) >= 0, "the refusal says '" + said + "', not '" + words + "'")


def test_fitted_blob_round_trips_bit_for_bit() raises:
    var x: List[Float32] = [0.0, 1.0, 1.0, 0.0, 2.0, 1.0, 3.0, 0.0, 4.0, 1.0, 5.0, 0.0, 6.0, 1.0, 7.0, 0.0]
    var y: List[Float32] = [1.0, 3.5, 5.0, 7.5, 9.0, 11.5, 13.0, 15.5]
    var br = member_state_new_named(schema_find(String("BayesianRidge")), List[String](), List[SchemaValue]())
    var back = 0
    try:
        var entry = member_state_find(br)
        var fit = MemberCall(entry[].plan.route, entry[].state)
        fit.x = MemberMatrix(Int(x.unsafe_ptr()), 8, 2, MEMBER_F32)
        fit.y = MemberMatrix(Int(y.unsafe_ptr()), 8, 1, MEMBER_F32)
        member_state_fit(entry, fit, 0, 8, 2, List[String](), List[SchemaValue]())
        _ = len(x)
        _ = len(y)
        var blob = meta_state_bytes(entry[].plan, entry[].record, entry[].state, _ABI)
        require(len(blob) >= 80, "the blob holds " + String(len(blob)) + " bytes")
        var tag_text = String(STATE_BLOB_FORMAT)
        var tag = tag_text.as_bytes()
        for k in range(16):
            require(blob[k] == tag[k], "the blob does not start with its tag")
        _ = tag_text
        back = _restore(blob, String("BayesianRidge"))
        require(member_host_class(member_state_find(back)[].record) == "BayesianRidge", "the restored class")
        require(member_state_find(back)[].record.fitted, "the restored state is fitted")
        var before = _walk(br)
        var after = _walk(back)
        require(len(before) == len(after) and len(before) > 0, "the walks hold " + String(len(before)) + " and "
                + String(len(after)) + " blocks")
        for b in range(len(before)):
            require(len(before[b]) == len(after[b]), "block " + String(b) + " changed length")
            for k in range(len(before[b])):
                require(before[b][k] == after[b][k], "block " + String(b) + " byte " + String(k) + " differs")
    finally:
        member_state_free(member_state_find(br)[].family, br)
        if back != 0:
            member_state_free(member_state_find(back)[].family, back)


def test_settings_blob_round_trips_unfitted() raises:
    var keys: List[String] = [String("alpha")]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, 2.5, String("")))
    var ridge = member_state_new_named(schema_find(String("Ridge")), keys, values)
    var back = 0
    try:
        var entry = member_state_find(ridge)
        var blob = meta_state_bytes(entry[].plan, entry[].record, entry[].state, _ABI)
        back = _restore(blob, String(""))
        require(member_host_class(member_state_find(back)[].record) == "Ridge", "the restored class")
        require(not member_state_find(back)[].record.fitted, "the restored state is unfitted")
        require(_value_of(back, String("alpha")).number == 2.5, "alpha came back as "
                + String(_value_of(back, String("alpha")).number))
        _refused(blob, String("Lasso"), String("TypeError: the model file holds a Ridge, not a Lasso"))
        var other = blob.copy()
        other[40] = other[40] ^ UInt8(1)  # the schema hash word (bytes 40 .. 47)
        _refused(other, String(""), String("fit it again"))
        var short = List[UInt8]()
        for k in range(40):
            short.append(blob[k])
        _refused(short, String(""), String("not a mojolearn state blob"))
    finally:
        member_state_free(member_state_find(ridge)[].family, ridge)
        if back != 0:
            member_state_free(member_state_find(back)[].family, back)


def test_meta_clone_is_made_from_settings() raises:
    var lr = member_state_new_named(schema_find(String("LinearRegression")), List[String](), List[SchemaValue]())
    var keys: List[String] = [String("estimator"), String("n_estimators")]
    var values = List[SchemaValue]()
    var est = SchemaValue(SCHEMA_VALUE_ESTIMATOR, Float64(lr), Int64(lr), String(""))
    est.handles.append(Int64(lr))
    est.nested.append(member_state_nested_of(Int64(lr)))
    values.append(est^)
    values.append(SchemaValue(SCHEMA_VALUE_INT, 2.0, Int64(2), String("")))
    var bag = member_state_new_named(schema_find(String("BaggingRegressor")), keys, values)
    if String(getenv("MOJOLEARN_VERIFY_TRACE", "")) == "1":
        # audit verify-parts K6: what the construction kept (the copy `_save_template` falls back to once lr is freed)
        var bp = member_state_find(bag)
        var kept = len(bp[].record.nested_index)
        print("mojolearn trace core_state_check: bag nested_index", kept, "first",
              bp[].record.nested_index[0] if kept > 0 else -1, "lr index", schema_find(String("LinearRegression")),
              flush=True)
    member_state_free(member_state_find(lr)[].family, lr)  # the meta-estimator holds its own copy
    var twin = 0
    try:
        var entry = member_state_find(bag)
        var made = meta_clone(entry[].plan, entry[].record, entry[].state)
        var record = MemberSchemaRecord()
        swap(record, made.record)
        twin = member_state_mint(made.plan.copy(), made.state, record^)
        require(member_host_class(member_state_find(twin)[].record) == "BaggingRegressor", "the clone's class")
        require(not member_state_find(twin)[].record.fitted, "the clone is unfitted")
        require(Int(_value_of(twin, String("n_estimators")).integer) == 2, "the clone's n_estimators")
    finally:
        member_state_free(member_state_find(bag)[].family, bag)
        if twin != 0:
            member_state_free(member_state_find(twin)[].family, twin)


def test_nesting_fields_list_each_path_once() raises:
    var none = ResultNesting()
    require(len(none.fields()) == 0, "a RESULT with every form the default carries no nesting field")
    var nesting = ResultNesting()
    nesting.as_list(String("param_groups"), 2)
    nesting.as_tuple(String("param_groups.0.betas"), 2)
    var fields = nesting.fields()
    require(len(fields) == 3, "the nesting is three fields")
    require(fields[0].name == RESULT_NESTING and fields[0].rows == 2, "the paths field")
    require(fields[1].name == RESULT_NESTING_FORMS and fields[2].name == RESULT_NESTING_COUNTS, "the field names")
    var forms = _I64P(unsafe_from_address=Int(fields[1].data.unsafe_ptr()))
    var counts = _I64P(unsafe_from_address=Int(fields[2].data.unsafe_ptr()))
    require(forms[0] == Int64(RESULT_FORM_LIST) and forms[1] == Int64(RESULT_FORM_TUPLE), "the forms")
    require(counts[0] == 2 and counts[1] == 2, "the counts")
    # lane fix-trees-meta (native checks 193a89cbe1: "the forms"): `forms` / `counts` read the fields' words through
    # addresses; the fields are named again here (freed at their last named use before: AGENTS.md part 6)
    _ = len(fields)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
