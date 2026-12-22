# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CORE-STATE NATIVE CHECK (lane core-state, 2026-12-07; docs/plans/NOT_IN_CORE_2026-12-07.md rows 15, 19, 21, 13):
the state blob, the clone of a meta-estimator and the class-checked restore, run on the host column through the core
bodies the C library calls (core/member_meta_archive.mojo `meta_state_bytes` / `meta_state_load` / `meta_clone` /
`meta_model_load_as`), against what must hold whatever the fit's numbers are:

  a FITTED BayesianRidge (a class with no model file of its own: its blob's inner bytes are the "mojolearn-meta-1"
  hand-over walk) round-trips through the blob with EVERY exported block byte for byte equal (the same bits);
  an UNFITTED Ridge(alpha=2.5) round-trips as its class and settings, unfitted;
  a blob restored as another class, a blob of another schema and a truncated blob are refused in words;
  a BaggingRegressor(LinearRegression(), n_estimators=2) clones (the settings hand-over: a META was refused by the plain
  clone) into an unfitted BaggingRegressor with n_estimators 2.
  400 damaged copies of the fitted blob load or are refused in words, never a crash, and one hand-made input per gap of
  the reader is refused (the model file's own readers: safe_input_core.mojo).
(The nesting fields of a dotted RESULT are core_state_nesting_check.mojo since lane w40-heavy-import, 2026-12-12.)

WHY THIS PROGRAM STAYS HEAVY (lane w40-heavy-import): every case makes a state by name (`member_state_new_named`),
which reaches core/member_route_resolve.mojo `member_route` and so every family's member entry: the program compiles
the whole member route (2,596 s, 21.5 GB alone, cpc1-0090). It is the driver of two fault arms that patch
core/member_meta_archive.mojo (tools/identity_lanes/native_faults.checks: the arm's driver must compile the patched
core in, which a linked check over the built library does not), and splitting its cases by family would not shorten it:
both the blob cases (BayesianRidge, Ridge) and the clone case (BaggingRegressor) make states by name, so each piece
would compile the same closure.

Fault arms (tools/identity_lanes/native_faults.checks): corestate-blob-schema (the blob writes the schema hash plus one:
every restore is refused, test_fitted_blob_round_trips_bit_for_bit fails) and corestate-clone-meta (meta_clone hands a
META to the plain clone: test_meta_clone_is_made_from_settings fails). Cost: one eight-row fit; serial by nature.
"""
from std.testing import TestSuite
from std.os import getenv  # audit verify-parts K6: the MOJOLEARN_VERIFY_TRACE print of test_meta_clone_is_made_from_settings
from checks.native_tests.testsuite_cases import require
from checks.native_tests.damaged_bytes import damaged_cases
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
from core.member_meta_archive import (
    _Head, _Reader, _Writer, _folds_whole, _foreign_inside, _labels_whole, _read_settings, _words_own_memory,
    META_FOREIGN_DEPTH_CAP,
)
from core.archive_member_common import ArchiveLoad
from core.archive_load_state import archive_load_state
from core.member_abi import MEMBER_I64
from core.member_families import MEMBER_FAMILY_MIXEDMODELS
from core.member_labels_types import MemberLabels
from core.member_param_tree import SCHEMA_VALUE_TREE, TREE_LIST, tree_check
from core.archive_member_common import ARCHIVE_DEVICE_DEFAULT

#: any C API version word: the blob only has to carry back what it was given
comptime _ABI = 13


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


def _fitted_bayesian_ridge() raises -> Int:
    """A BayesianRidge fitted on eight rows; the caller frees it."""
    var x: List[Float32] = [0.0, 1.0, 1.0, 0.0, 2.0, 1.0, 3.0, 0.0, 4.0, 1.0, 5.0, 0.0, 6.0, 1.0, 7.0, 0.0]
    var y: List[Float32] = [1.0, 3.5, 5.0, 7.5, 9.0, 11.5, 13.0, 15.5]
    var br = member_state_new_named(schema_find(String("BayesianRidge")), List[String](), List[SchemaValue]())
    try:
        var entry = member_state_find(br)
        var fit = MemberCall(entry[].plan.route, entry[].state)
        fit.x = MemberMatrix(Int(x.unsafe_ptr()), 8, 2, MEMBER_F32)
        fit.y = MemberMatrix(Int(y.unsafe_ptr()), 8, 1, MEMBER_F32)
        member_state_fit(entry, fit, 0, 8, 2, List[String](), List[SchemaValue]())
        _ = len(x)
        _ = len(y)
    except error:
        member_state_free(member_state_find(br)[].family, br)
        raise error^
    return br


def test_fitted_blob_round_trips_bit_for_bit() raises:
    var br = _fitted_bayesian_ridge()
    var back = 0
    try:
        var entry = member_state_find(br)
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


def test_damaged_blobs_answer_or_refuse() raises:
    """Every damaged copy of a fitted state's blob (checks/native_tests/damaged_bytes.mojo; half of the damage in the head
    and the settings) loads or is refused in words, never a crash. In order: every load makes a state in the one table."""
    var br = _fitted_bayesian_ridge()
    var blob = List[UInt8]()
    try:
        var entry = member_state_find(br)
        blob = meta_state_bytes(entry[].plan, entry[].record, entry[].state, _ABI)
    finally:
        member_state_free(member_state_find(br)[].family, br)
    var cases = damaged_cases(blob, 460, 400)
    var loaded = 0
    for k in range(len(cases)):  # serial: the loads share the process's state table
        var back = 0
        try:
            back = _restore(cases[k], String(""))
        except:
            continue  # refused
        loaded += 1
        member_state_free(member_state_find(back)[].family, back)
    require(loaded < len(cases), "every damaged blob loaded, the truncated ones included")


def _hostile(which: Int) raises:
    """One hand-made input per gap of the saved-state reader closed on 2026-12-17."""
    if which == 0:
        _folds_whole([Int64(0), Int64(1)], [2, 9])  # a fold ending past its rows: a fit sliced them there
    elif which == 1:
        _folds_whole([Int64(0), Int64(1)], [2, 1, 2])
    elif which == 2:
        _folds_whole([Int64(0), Int64(-1)], [2])
    elif which == 3:
        var bytes = List[UInt8](length=8, fill=0)
        var r = _Reader(Int(bytes.unsafe_ptr()), 0, 8)
        r.foreign = META_FOREIGN_DEPTH_CAP  # a file nested in a file of another library, again and again
        _ = _foreign_inside(r)
        _ = len(bytes)  # lane w697: the reader reads these words through its address
    elif which == 4:
        var labels = List[MemberLabels]()
        labels.append(MemberLabels(MEMBER_I64, [UInt64(0), UInt64(1)]))
        var head = _Head()
        head.classes = 3  # predict read a third label
        _labels_whole(String("VotingClassifier"), labels, head)
    elif which == 5:
        var head = _Head()
        head.family = MEMBER_FAMILY_MIXEDMODELS  # its NEW words may name the address of an array
        _words_own_memory(head)
    elif which == 7:
        # a search's grid entry naming dict 2^40: the grid was laid out dict by dict up to it
        var w = _Writer()
        w.text(String("BayesianRidge"))
        w.word(0)  # the fitted mark
        w.word(0)  # no named values
        w.word(1)  # one grid entry
        w.word(1 << 40)
        var r = _Reader(Int(w.bytes.unsafe_ptr()), 0, len(w.bytes))
        _ = _read_settings(r, 0)
        _ = len(w.bytes)  # read in place above
    elif which == 8:
        # a model file's two outputs counting -4 and 8 of its 4 labels: the load tail's tables read before and past them
        var load = ArchiveLoad(String("KNeighborsClassifier"))
        load.mode = -1
        load.labels_i64([0, 1, 2, 3])
        load.class_counts = [-4, 8]
        var made = archive_load_state(load^, ARCHIVE_DEVICE_DEFAULT)
        var record = MemberSchemaRecord()
        swap(record, made.record)
        var h = member_state_mint(made.plan.copy(), made.state, record^)  # loaded (not refused): freed as any state
        member_state_free(member_state_find(h)[].family, h)
    else:
        var tree = SchemaValue(SCHEMA_VALUE_TREE, 0.0, String(""))
        for _ in range(300):  # lists of 2^55 children each: the count of nodes owed wrapped
            tree.exact.append(Int64(TREE_LIST) | (Int64(1) << 62))
            tree.exact.append(Int64(0))
            tree.numbers.append(0.0)
            tree.texts.append(String(""))
        tree_check(tree)


def test_hostile_saved_values_are_refused() raises:
    _folds_whole([Int64(0), Int64(1), Int64(2)], [1, 1, 3])  # whole folds, one of them empty
    _folds_whole(List[Int64](), List[Int]())
    var words: List[String] = ["fold 1 ends", "fold 1 ends", "a saved fold holds", "of other libraries", "fewer class labels",
        "which no meta-estimator fits", "more children", "grid dict index", "fewer than their saved classes"]
    for which in range(len(words)):  # a few compares each
        var said = String("")
        try:
            _hostile(which)
        except error:
            said = String(error)
        require(said.find(words[which]) >= 0, "hostile input " + String(which) + ": '" + said + "', not '" + words[which]
                + "'")


# (lane w40-heavy-import, 2026-12-12: test_nesting_fields_list_each_path_once is core_state_nesting_check.mojo, which
# reads result_store only and compiles in seconds, not in this program's whole-member-route closure)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
