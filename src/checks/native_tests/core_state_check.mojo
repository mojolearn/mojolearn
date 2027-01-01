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
  a blob restored as another class, a blob of another schema of its class or of a class inside it and a truncated blob
  are refused in words, and a blob names the words of no other class but the one a None of its own stands for;
  a model file, the walk's or a class's own, holds its classes' words too and is refused by the class's name;
  a BaggingRegressor(LinearRegression(), n_estimators=2) clones (the settings hand-over: a META was refused by the plain
  clone) into an unfitted BaggingRegressor with n_estimators 2;
  an ImportedTreeModel made from a path clones without reading the path again.
  400 damaged copies of the fitted blob load or are refused in words, never a crash, and one hand-made input per gap of
  the reader is refused (the model file's own readers: safe_input_core.mojo);
  the class labels of several outputs are restored as one table an output, float and text, and every section of a
  Gaussian process file is refused when damaged and sealed again.
(The nesting fields of a dotted RESULT are core_state_nesting_check.mojo since lane w40-heavy-import, 2026-12-12.)

WHY THIS PROGRAM STAYS HEAVY (lane w40-heavy-import): every case makes a state by name (`member_state_new_named`),
which reaches core/member_route_resolve.mojo `member_route` and so every family's member entry: the program compiles
the whole member route (2,596 s, 21.5 GB alone, cpc1-0090). It is the driver of two fault arms that patch
core/member_meta_archive.mojo (tools/identity_lanes/native_faults.checks: the arm's driver must compile the patched
core in, which a linked check over the built library does not), and splitting its cases by family would not shorten it:
both the blob cases (BayesianRidge, Ridge) and the clone case (BaggingRegressor) make states by name, so each piece
would compile the same closure.

Fault arms (tools/identity_lanes/native_faults.checks): corestate-blob-schema (the blob writes the whole
library's schema word again: every restore is refused, test_fitted_blob_round_trips_bit_for_bit and
test_a_blob_holds_the_words_of_its_own_classes fail) and corestate-clone-meta (meta_clone hands a META to the plain clone: test_meta_clone_is_made_from_settings fails). Cost: one eight-row fit; serial by nature.
"""
from std.testing import TestSuite
from std.ffi import external_call
from std.os import getenv  # audit verify-parts K6: the MOJOLEARN_VERIFY_TRACE print of test_meta_clone_is_made_from_settings
from std.os import remove
from checks.native_tests.testsuite_cases import require
from checks.native_tests.damaged_bytes import damaged_cases
from core.abi.abi_core import (
    MemberCall, MemberMatrix, member_call, member_call_of, MEMBER_OP_EXPORT, MEMBER_BLOCK_BY_INDEX,
)
from core.member_dtypes import member_dtype_bytes, MEMBER_F32
from core.member_schema import schema_find
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_TEXT,
)
from core.member_state_ops import (
    member_state_new_named, member_state_free, member_state_nested_of, member_state_fit, member_state_clone,
)
from core.member_state_table import member_state_find, member_state_mint
from core.member_state_entry import member_state_find_held
from core.member_host_make import MemberNamed
from core.member_host_params import member_host_class
from core.member_schema_state import MemberSchemaRecord
from core.member_meta_archive import meta_state_bytes, meta_state_load, meta_clone, STATE_BLOB_FORMAT
from core.member_meta_archive import state_blob_checksum, STATE_BLOB_LEAST  # lane w776: the blob's checksum
from core.saved_class_words import saved_blob_changed
from core.member_meta_archive import (
    _Head, _Reader, _Writer, _class_counts_held, _folds_whole, _foreign_inside, _labels_whole, _read_settings, _words_own_memory,
    META_FOREIGN_DEPTH_CAP, META_ARCHIVE_FORMAT, META_ARCHIVE_VERSION, _open_file, _close_walk, meta_archive_load,
)
from core.archive_member_common import ArchiveLoad, archive_shape_whole
from core.archive_member_common import ARCHIVE_CLASS_SCHEMA, archive_class_schema_held  # audit w1113a: a file's word
from core.native_archive_fields import native_archive_field_index
from core.native_archive_reader import archive_i64
# lane w776: the saved parts of the states no fit made
from core.abi.abi_core import (
    MEMBER_OP_IMPORT, MEMBER_OP_NEW, MEMBER_OP_TRANSFORM, MEMBER_IMPORT_DONE, MEMBER_FAMILY_QUERY,
)
from core.member_dtypes import MEMBER_F64
from core.member_host_make import member_host_adopt
from core.member_walk import (
    walk_row_f32, walk_row_f64, walk_row_i32, walk_take_f32, walk_take_f64, walk_take_i32, walk_take_i64,
)
from core.saved_parts import MEMBER_BLOCK_SAVED, MEMBER_NEW_BLANK, saved_row_i64
from core.saved_parts import saved_row_u8, saved_take_u8, saved_texts, saved_take_texts
from core.sequential_blocks import SEQ_BLOCK_DECLARED, SEQ_BLOCK_DECLARED_TEXTS  # lane w800
from core.member_state_ops import member_state_mint_made, member_state_own_written, member_state_shared_written
from core.member_state_ops import member_state_write_reaches  # lane w824
from core.member_state_ops import _written_copy  # lane w784
from core.member_state_table import member_state_keep_owned
from core.member_meta_archive import meta_model_file_bytes, meta_model_load
from core.state_copy_words import state_copy_refusal, state_load_refusal, state_attribute_refusal
from core.abi.abi_core import MEMBER_OP_OUTPUTS, MEMBER_OP_PREDICT
from model_selection.msel_split_spec_run import msel_listed_sides_of_words
from core.device_route import DEVICE_INSTALL
from core.abi.abi_core import MEMBER_BLOCK_SCALARS, MEMBER_OP_FREE
from core.member_families import MEMBER_FAMILY_KMEANS, MEMBER_FAMILY_SCALER
from core.member_state_ops import member_state_new
from core.seed_stream import seed_value_of
from core.archive_member_common import archive_value_bool
from core.verify_batch_shards import batch_source_light_write
from core.member_host_params import member_host_set_params
from core.member_schema_types import SCHEMA_VALUE_ESTIMATOR_LIST
from core.member_schema_types import SCHEMA_VALUE_ARRAY
from core.member_schema_cache import schema_estimator_ref
from core.member_route_resolve import member_route
from core.member_route_rule import MEMBER_ROUTE_MODE_DEFAULT
from core.archive_load_state import archive_load_state
from core.member_dtypes import MEMBER_I64
from core.member_families import MEMBER_FAMILY_MIXEDMODELS
from core.member_labels_types import MemberLabels
from core.member_param_tree import SCHEMA_VALUE_TREE, TREE_LIST, tree_check
from core.archive_member_common import ARCHIVE_DEVICE_DEFAULT
from std.memory import bitcast
from core.abi.abi_core import MEMBER_BLOCK_FAMILY
from core.member_dtypes import MEMBER_I32, MEMBER_U8
from core.archive_member_common import (
    ArchiveBlock, archive_block_f32, archive_i64_vector, archive_members_of, archive_value_int, archive_zip_bytes,
)
from core.native_archive_write import NativeArchiveMember, archive_string, archive_uint
from core.native_archive_writer import archive_f32_words, archive_f64_words, archive_i32_words
from gaussian_process.archive_member_gp import archive_load_gpr
from gaussian_process.gp_schema import gp_kernel_table_malformed, gp_spec_hyper_json, gp_spec_reads_vectors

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


def _reseal(mut blob: List[UInt8]) raises:
    """The blob's checksum word (bytes 32 .. 39) made that of its bytes as they are now, so what is behind the checksum
    reads the damage; a blob too short to hold one is left as it is."""
    if len(blob) < STATE_BLOB_LEAST:
        return
    var checksum = state_blob_checksum(Int(blob.unsafe_ptr()), len(blob))
    for k in range(8):  # small-loop(the word's bytes, little-endian)
        blob[32 + k] = UInt8((checksum >> (8 * k)) & 255)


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
            _same_block(before[b], after[b], b)
    finally:
        member_state_free(member_state_find(br)[].family, br)
        if back != 0:
            member_state_free(member_state_find(back)[].family, back)


def test_more_classes_than_bytes_loads() raises:
    """A classifier fitted on three class codes of 50000 stated classes: more classes than its rows and settings have
    bytes, and still a model the bound on a saved class count takes, with every block as fitted."""
    var x: List[Float32] = [0.0, 10.0, 20.0]
    var y: List[Int32] = [0, 49999, 7]
    var knc = member_state_new_named(schema_find(String("RadiusNeighborsClassifier")), List[String](),
                                     List[SchemaValue]())
    var back = 0
    try:
        var entry = member_state_find(knc)
        var fit = MemberCall(entry[].plan.route, entry[].state)
        fit.x = MemberMatrix(Int(x.unsafe_ptr()), 3, 1, MEMBER_F32)
        fit.y = MemberMatrix(Int(y.unsafe_ptr()), 3, 1, MEMBER_I32)
        fit.classes = 50000
        member_state_fit(entry, fit, 0, 3, 1, List[String](), List[SchemaValue]())
        var blob = meta_state_bytes(entry[].plan, entry[].record, entry[].state, _ABI)
        back = _restore(blob, String("RadiusNeighborsClassifier"))
        var before = _walk(knc)
        var after = _walk(back)
        require(len(before) == len(after) and len(before) > 0, "the walks hold " + String(len(before)) + " and "
                + String(len(after)) + " blocks")
        for b in range(len(before)):  # small-loop(the state's blocks)
            _same_block(before[b], after[b], b)
    finally:
        member_state_free(member_state_find(knc)[].family, knc)
        if back != 0:
            member_state_free(member_state_find(back)[].family, back)
        _ = len(x)  # a neighbors state reads the caller's rows and codes where they lie
        _ = len(y)


def _same_block(before: List[UInt8], after: List[UInt8], b: Int) raises:
    require(len(before) == len(after), "block " + String(b) + " changed length")
    for k in range(len(before)):  # small-loop(one block's bytes)
        require(before[k] == after[k], "block " + String(b) + " byte " + String(k) + " differs")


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
        other[48] = other[48] ^ UInt8(1)  # the class's schema word (bytes 48 .. 55), the checksum left as it was
        _refused(other, String(""), String("does not match its checksum"))
        _reseal(other)  # and as a library with another schema of the class writes it: whole
        _refused(other, String(""), String("this Ridge was saved with another schema of Ridge"))
        _refused(other, String(""), String("fit it again"))
        var short = List[UInt8]()
        for k in range(40):
            short.append(blob[k])
        _refused(short, String(""), String("not a mojolearn state blob"))
    finally:
        member_state_free(member_state_find(ridge)[].family, ridge)
        if back != 0:
            member_state_free(member_state_find(back)[].family, back)


def _blob_word(blob: List[UInt8], at: Int) -> Int:
    """The little-endian word at byte `at` of a blob."""
    var word = 0
    for k in range(8):  # small-loop(one word's bytes)
        word |= Int(blob[at + k]) << (8 * k)
    return word


def test_a_blob_holds_the_words_of_its_own_classes() raises:
    """A blob names its class's schema word and those of the classes inside it, by hand from the format: the word at 48, the
    class's TEXT at 56 (its count, its bytes, padding to 8), the count of the other classes, then a TEXT and a word each.
    A Ridge holds no other class, so another class's schema is nothing its load asks. A BaggingRegressor of a
    LinearRegression holds one, and is refused by name when either word is not this library's."""
    var ridge_at = schema_find(String("Ridge"))
    var lasso_at = schema_find(String("Lasso"))
    var bagging_at = schema_find(String("BaggingRegressor"))
    var linear_at = schema_find(String("LinearRegression"))
    var ridge = 0
    var linear = 0
    var bagging = 0
    var back = 0
    try:
        ridge = member_state_new_named(ridge_at, List[String](), List[SchemaValue]())
        var entry = member_state_find(ridge)
        var blob = meta_state_bytes(entry[].plan, entry[].record, entry[].state, _ABI)
        var word = _blob_word(blob, 48)
        require(word != 0 and word == schema_estimator_ref(ridge_at)[].schema_word, "Ridge's word is " + String(word))
        require(word != schema_estimator_ref(lasso_at)[].schema_word, "Ridge and Lasso have one word")
        require(_blob_word(blob, 56) == 5, "the class's TEXT is not at byte 56")
        require(_blob_word(blob, 72) == 0, "a Ridge's blob names " + String(_blob_word(blob, 72)) + " other classes")
        linear = member_state_new_named(linear_at, List[String](), List[SchemaValue]())
        var keys: List[String] = [String("estimator")]
        var values = List[SchemaValue]()
        var est = SchemaValue(SCHEMA_VALUE_ESTIMATOR, Float64(linear), Int64(linear), String(""))
        est.handles.append(Int64(linear))
        est.nested.append(member_state_nested_of(Int64(linear)))
        values.append(est^)
        bagging = member_state_new_named(bagging_at, keys, values)
        entry = member_state_find(bagging)
        blob = meta_state_bytes(entry[].plan, entry[].record, entry[].state, _ABI)
        # "BaggingRegressor" and "LinearRegression" are 16 bytes each: 56 + 8 + 16 = 80 the count, 88 the name, 112 its word
        require(_blob_word(blob, 48) == schema_estimator_ref(bagging_at)[].schema_word, "the BaggingRegressor's word")
        require(_blob_word(blob, 80) == 1, "the blob names " + String(_blob_word(blob, 80)) + " other classes, not one")
        require(_blob_word(blob, 112) == schema_estimator_ref(linear_at)[].schema_word, "the LinearRegression's word")
        require(saved_blob_changed(blob, _ABI) == "", "a whole blob: " + saved_blob_changed(blob, _ABI))
        back = _restore(blob, String("BaggingRegressor"))
        for at in range(48, 113, 64):  # small-loop(the two words: 48 and 112)
            var other = blob.copy()
            other[at] = other[at] ^ UInt8(1)
            _reseal(other)
            var changed = String("another schema of ") + ("BaggingRegressor" if at == 48 else "LinearRegression")
            _refused(other, String(""), "this BaggingRegressor was saved with " + changed)
            require(saved_blob_changed(other, _ABI).find(changed) >= 0, "a program file does not say: " + changed)
        require(saved_blob_changed(blob, _ABI + 1).find("C API version " + String(_ABI)) >= 0, "the version is not said")
    finally:
        for handle in [back, bagging, linear, ridge]:  # small-loop(the four states)
            if handle != 0:
                member_state_free(member_state_find(handle)[].family, handle)


def test_a_blob_names_the_class_a_none_stands_for() raises:
    """BaggingRegressor() was given no estimator: its None stands for the DecisionTreeRegressor its next fit makes, with
    that class's defaults, so the blob holds that class's word too: after "BaggingRegressor" (56 + 8 + 16) the count at 80,
    then a TEXT of 21 bytes in 24 at 88 and its word at 120."""
    var bagging = member_state_new_named(schema_find(String("BaggingRegressor")), List[String](), List[SchemaValue]())
    try:
        var entry = member_state_find(bagging)
        var blob = meta_state_bytes(entry[].plan, entry[].record, entry[].state, _ABI)
        require(_blob_word(blob, 80) == 1, "the blob names " + String(_blob_word(blob, 80)) + " other classes, not one")
        require(_blob_word(blob, 88) == 21, "the other class's name is " + String(_blob_word(blob, 88)) + " bytes, not 21")
        require(_blob_word(blob, 120) == schema_estimator_ref(schema_find(String("DecisionTreeRegressor")))[].schema_word,
                "the DecisionTreeRegressor's word")
        blob[120] = blob[120] ^ UInt8(1)
        _reseal(blob)
        _refused(blob, String(""), String("this BaggingRegressor was saved with another schema of DecisionTreeRegressor"))
    finally:
        _drop(bagging)


def _file_refused(file: List[UInt8], words: String) raises:
    """A model file is refused in `words`; one that loads is freed and fails."""
    var said = String("")
    try:
        var made = meta_model_load(Int(file.unsafe_ptr()), len(file), ARCHIVE_DEVICE_DEFAULT)
        _drop(member_state_mint_made(made^))
    except error:
        said = String(error)
    _ = len(file)  # read in place by the load above
    require(said.find(words) >= 0, "the model file's refusal says '" + said + "', not '" + words + "'")


def test_a_walked_model_file_holds_the_words_of_its_classes() raises:
    """A fitted BayesianRidge's "mojolearn-meta-1" file ends, by hand from the format, with the count of its classes (1),
    the TEXT "BayesianRidge" (13 bytes in 16), its schema word, and the byte that section starts at: six words, the word the
    fifth. The file loads; with that word another's it is refused by the class's name before a state is made, and so is a
    file whose last word points elsewhere."""
    var br = _fitted_bayesian_ridge()
    try:
        var entry = member_state_find(br)
        var file = meta_model_file_bytes(entry[].plan, entry[].record, entry[].state)
        var last = len(file) - 8
        var at = _blob_word(file, last)
        require(at == last - 40, "the classes start at byte " + String(at) + ", not " + String(last - 40))
        require(_blob_word(file, at) == 1 and _blob_word(file, at + 8) == 13, "one class of 13 letters")
        require(_blob_word(file, at + 32) == schema_estimator_ref(schema_find(String("BayesianRidge")))[].schema_word,
                "the BayesianRidge's word")
        var made = meta_model_load(Int(file.unsafe_ptr()), len(file), ARCHIVE_DEVICE_DEFAULT)
        _ = len(file)  # read in place by the load above
        _drop(member_state_mint_made(made^))
        var other = file.copy()
        other[at + 32] = other[at + 32] ^ UInt8(1)
        _file_refused(other, String("this BayesianRidge was saved with another schema of BayesianRidge"))
        other = file.copy()
        other[last] = other[last] ^ UInt8(1)
        _file_refused(other, String("the file says its classes start at byte " + String(at ^ 1)))
        other = file.copy()
        other[at + 5] = other[at + 5] ^ UInt8(1)
        _file_refused(other, String("the file's classes counts"))
    finally:
        _drop(br)


def test_a_class_s_own_model_file_holds_its_word() raises:
    """KMeans's own file holds the member `class_schema`, one int64: KMeans's word. The word of another class there is
    refused by the name of the class the file is loaded as, and a file without one loads."""
    var km = 0
    var x: List[Float32] = [0.0, 2.0]
    try:
        var keys: List[String] = ["n_clusters", "init", "n_init", "random_state"]
        var values = List[SchemaValue]()
        values.append(_whole(1))
        values.append(_words(String("random")))
        values.append(_whole(1))
        values.append(_whole(0))
        km = member_state_new_named(schema_find(String("KMeans")), keys, values)
        var entry = member_state_find(km)
        var fit = MemberCall(entry[].plan.route, entry[].state)
        fit.x = MemberMatrix(Int(x.unsafe_ptr()), 2, 1, MEMBER_F32)
        member_state_fit(entry, fit, 0, 2, 1, List[String](), List[SchemaValue]())
        _ = len(x)
        var file = meta_model_file_bytes(entry[].plan, entry[].record, entry[].state)
        var members = archive_members_of(Int(file.unsafe_ptr()), len(file))
        var held = native_archive_field_index(members, String(ARCHIVE_CLASS_SCHEMA))
        require(held >= 0, "the file holds no class_schema")
        require(archive_i64(members[held], 0) == schema_estimator_ref(entry[].record.index)[].schema_word, "KMeans's word")
        archive_class_schema_held(members, String("KMeans"))
        var said = String("")
        try:
            archive_class_schema_held(members, String("Ridge"))
        except error:
            said = String(error)
        require(said.find("this Ridge was saved with another schema of Ridge") >= 0, "another class's word: '" + said + "'")
        _ = len(file)  # the members view its bytes
        # the member is read by the load: a file that names another word there is refused (the first three members of a file)
        var made = List[NativeArchiveMember]()
        made.append(archive_i64_vector(String(ARCHIVE_CLASS_SCHEMA), [1]))
        made.append(archive_string(String("estimator"), String("KMeans")))
        made.append(archive_string(String("format"), String("mojolearn-kmeans-1")))
        var other = archive_zip_bytes(made)
        _file_refused(other, String("this KMeans was saved with another schema of KMeans (1; this library's is "))
        var none = List[NativeArchiveMember]()
        none.append(archive_string(String("estimator"), String("KMeans")))
        var bare = archive_zip_bytes(none)
        archive_class_schema_held(archive_members_of(Int(bare.unsafe_ptr()), len(bare)), String("KMeans"))
        _ = len(bare)
    finally:
        _drop(km)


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


def test_clone_of_a_model_file_keeps_its_text() raises:
    """An ImportedTreeModel made from a path holds the model it read: with the file then replaced by one that is no tree
    model, its clone, and the clone's clone, are made from the text the first one read."""
    var text = String('{"learner":{"attributes":{},"feature_names":[],"feature_types":[],"gradient_booster":{"model":{'
        '"gbtree_model_param":{"num_parallel_tree":"1","num_trees":"1"},"iteration_indptr":[0,1],"tree_info":[0],'
        '"trees":[{"base_weights":[0E0,-5E-1,5E-1],"categories":[],"categories_nodes":[],"categories_segments":[],'
        '"categories_sizes":[],"default_left":[1,0,0],"id":0,"left_children":[1,-1,-1],"loss_changes":[1E0,0E0,0E0],'
        '"parents":[2147483647,0,0],"right_children":[2,-1,-1],"split_conditions":[5E-1,-5E-1,5E-1],'
        '"split_indices":[0,0,0],"split_type":[0,0,0],"sum_hessian":[1.2E1,6E0,6E0],"tree_param":{"num_deleted":"0",'
        '"num_feature":"3","num_nodes":"3","size_leaf_vector":"1"}}]},"name":"gbtree"},"learner_model_param":{'
        '"base_score":"5E-1","boost_from_average":"1","num_class":"0","num_feature":"3","num_target":"1"},'
        '"objective":{"name":"reg:squarederror","reg_loss_param":{"scale_pos_weight":"1"}}},"version":[2,1,0]}')
    var path = (getenv("TMPDIR", "/tmp") + "/mojolearn-check-core-state-"
                + String(Int(external_call["getpid", Int32]())) + ".json")
    with open(path, "w") as fh:
        fh.write(text)
    var handles = List[Int]()
    try:
        var keys: List[String] = [String("model_file")]
        var values = List[SchemaValue]()
        values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, path.copy()))
        handles.append(member_state_new_named(schema_find(String("ImportedTreeModel")), keys, values))
        with open(path, "w") as fh:
            fh.write("no tree model")
        for k in range(2):
            var family = 0
            handles.append(member_state_clone(member_state_find(handles[k]), family))
        for k in range(3):
            var kept = _value_of(handles[k], String("model_file"))
            require(kept.text == path, "state " + String(k) + " names the path " + kept.text)
            require(len(kept.keys) == 1 and kept.keys[0] == text, "state " + String(k) + " does not hold the model's text")
    finally:
        for k in range(len(handles)):
            member_state_free(member_state_find(handles[k])[].family, handles[k])
        remove(path)


def test_damaged_blobs_answer_or_refuse() raises:
    """Every damaged copy of a fitted state's blob (checks/native_tests/damaged_bytes.mojo; half of the damage in the head
    and the settings) is refused, unless the damage left it as it was (`damaged_cases`), and the same copy with the
    checksum of its damaged bytes (`_reseal`) loads or is refused in words, never a crash. In order: every load makes a
    state in the one table."""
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
        var changed = len(cases[k]) != len(blob)
        for b in range(0 if changed else len(blob)):  # small-loop(one blob's bytes)
            changed = changed or cases[k][b] != blob[b]
        if changed:
            var taken = True
            try:
                back = _restore(cases[k], String(""))
            except:
                taken = False
            if taken:
                member_state_free(member_state_find(back)[].family, back)
            require(not taken, "damaged blob " + String(k) + " loaded: its checksum was not compared")
        _reseal(cases[k])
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
        _folds_whole([Int64(0), Int64(1)], [1])  # a saved row that is of no fold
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
    elif which == 9:
        # an ImportedTreeModel saved from a path without the model's text: its construction would read that path
        var w = _Writer()
        var total_at = _open_file(w, String(META_ARCHIVE_FORMAT), META_ARCHIVE_VERSION)
        w.text(String("ImportedTreeModel"))
        w.word(1)  # the fitted mark
        w.word(1)  # one named value
        w.text(String("model_file"))
        w.word(SCHEMA_VALUE_TEXT)
        w.number(0.0)
        w.word(0)
        w.word(0)
        w.text(String("/no/such/model.json"))
        for _ in range(5):  # its numbers, keys, integers, texts and extents: none
            w.word(0)
        w.word(-1)  # no element type
        w.word(0)  # no nested estimator
        for _ in range(6):  # no grid entry, the grid's list mark 0, no folds
            w.word(0)
        var bytes = _close_walk(w, total_at)  # (it names no class)
        _ = meta_archive_load(Int(bytes.unsafe_ptr()), len(bytes), ARCHIVE_DEVICE_DEFAULT)
        _ = len(bytes)
    elif which == 10:
        # a node whose last count was lowered: the bytes it no longer covers follow it
        var bytes = List[UInt8](length=16, fill=0)
        var r = _Reader(Int(bytes.unsafe_ptr()), 0, 16)
        _ = r.mark("a mark")
        r.done("a node")
        _ = len(bytes)
    elif which == 11:
        # counts that each fit a file of 64 bytes and together do not: the import marks every class of every output
        _class_counts_held([40, 40], 64)
    elif which == 12:
        _class_counts_held([(1 << 30) + 2], 1024)  # two classes with one bit of the count changed: a gigabyte a core
    elif which == 13:
        archive_shape_whole([4, 1, (1 << 30) + 2], 1024)  # classes_ of a fit on class codes lists them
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
    _folds_whole([Int64(-2), Int64(-1)], [2])  # rows counted from the end, which the fit reads (follow-up w1073b)
    _class_counts_held([24, 40], 64)  # as many classes as the file has bytes
    var words: List[String] = ["fold 1 ends", "fold 1 ends", "the folds hold 1 of 2", "of other libraries", "fewer class labels",
        "which no meta-estimator fits", "more children", "grid dict index", "fewer than their saved classes",
        "hold 0 texts of it", "8 bytes follow the end of a node", "(40 classes, in a file of 64 bytes)",
        "(1073741826 classes, in a file of 1024 bytes)", "the fitted shape holds 1073741826"]
    for which in range(len(words)):  # a few compares each
        var said = String("")
        try:
            _hostile(which)
        except error:
            said = String(error)
        require(said.find(words[which]) >= 0, "hostile input " + String(which) + ": '" + said + "', not '" + words[which]
                + "'")


def test_words_behind_the_checksum_are_refused() raises:
    """Each word of a state blob's own envelope set to a value no save writes, the blob sealed again (`_reseal`), is
    refused in its own words: the checksum catches damage, these the bytes of a writer that is not this library's. The
    blob is a RadiusNeighborsClassifier's, fitted on codes 0, 0, 1 of the labels 3 and 7: after the tag (16) the version,
    the length, the checksum (32), the interface version (40), the class's schema word (48), the class name's count (56) and
    its 25 bytes in 32 (64), the count of the other classes (96, none), the fitted mark (104), the device (112), y's rank
    mark (120) and dtype (128), the feature names' count (136, none) and convention (144), the copied mark (152), the inner
    bytes' count (160), the inner file from 168 with its version at 184; the newest values mark is the last word."""
    var x: List[Float32] = [0.0, 1.0, 10.0]
    var y: List[Int32] = [0, 0, 1]
    var knc = member_state_new_named(schema_find(String("RadiusNeighborsClassifier")), List[String](),
                                     List[SchemaValue]())
    var blob = List[UInt8]()
    try:
        var entry = member_state_find(knc)
        var fit = MemberCall(entry[].plan.route, entry[].state)
        fit.x = MemberMatrix(Int(x.unsafe_ptr()), 3, 1, MEMBER_F32)
        fit.y = MemberMatrix(Int(y.unsafe_ptr()), 3, 1, MEMBER_I32)
        fit.classes = 2
        member_state_fit(entry, fit, 0, 3, 1, List[String](), List[SchemaValue]())
        var words: List[UInt64] = [3, 7]
        entry[].record.keep_labels(MemberLabels(MEMBER_I64, words^))
        entry[].record.y_dtype = MEMBER_I64
        blob = meta_state_bytes(entry[].plan, entry[].record, entry[].state, _ABI)
    finally:
        member_state_free(member_state_find(knc)[].family, knc)
        _ = len(x)
        _ = len(y)
    var whole = _restore(blob, String("RadiusNeighborsClassifier"))
    member_state_free(member_state_find(whole)[].family, whole)
    var last = len(blob) - 8
    var huge = 1 << 40
    var at: List[Int] = [40, 56, 64, 96, 104, 112, 120, 128, 128, 136, 144, 152, 160, 168, 184, last, last]
    var value: List[Int] = [_ABI + 1, huge, 0, huge, 5, 10, 4, 5, -2, huge, 2, 2, huge, 0, 4, 4, 1]
    var said: List[String] = ["fit it again", "the class counts", "a class this library does not describe",
        "the other classes counts", "the fitted mark",
        "names device 10", "the y rank mark", "y dtype word 5", "y dtype word -2", "the feature names counts",
        "the convention word 2", "the copied input mark", "the inner bytes counts", "not a ZIP archive",
        "mojolearn-meta-1 version 4", "the newest values mark is 4", "a class name needs 8 bytes"]
    for which in range(len(at)):  # a few small loads, in order: they share the process's state table
        var other = blob.copy()
        for k in range(8):  # small-loop(the word's bytes, little-endian)
            other[at[which] + k] = UInt8((value[which] >> (8 * k)) & 255)
        _reseal(other)
        _refused(other, String(""), said[which])
    # another class's own name (29 bytes, in 32 too) and word over the same inner file
    var named = blob.copy()
    var other_class = String("QuadraticDiscriminantAnalysis")
    var word = schema_estimator_ref(schema_find(other_class))[].schema_word
    var letters = other_class.as_bytes()
    for k in range(8):  # small-loop(a word's bytes, little-endian)
        named[48 + k] = UInt8((word >> (8 * k)) & 255)
        named[56 + k] = UInt8((len(letters) >> (8 * k)) & 255)
    for k in range(len(letters)):  # small-loop(a class name)
        named[64 + k] = letters[k]
    _reseal(named)
    _refused(named, String(""),
             String("names a QuadraticDiscriminantAnalysis and holds a RadiusNeighborsClassifier"))


def _two_outputs(which: Int) raises -> Int:
    """A KNeighborsClassifier of two rows and two outputs as a model file's load body hands it over, made and minted (the
    caller frees it). `which` 0: float labels, 1: text labels, 2: float labels whose second table is out of order."""
    var load = ArchiveLoad(String("KNeighborsClassifier"))
    load.mode = -1
    load.put(String("n_neighbors"), archive_value_int(1))
    load.block(archive_block_f32(MEMBER_BLOCK_FAMILY, [0.0, 1.0], 2, 1))
    var words: List[UInt64] = [0, 1, 1, 0]
    var codes = List[UInt8]()
    for k in range(4):
        archive_uint(codes, words[k], 4)
    load.block(ArchiveBlock(MEMBER_BLOCK_FAMILY + 1, 2, 2, MEMBER_I32, codes^))
    if which == 1:
        load.labels_text([String("a"), String("b"), String("a"), String("c")])
    elif which == 2:
        load.labels_f64([-1.0, 2.0, 9.0, 0.0])
    else:
        load.labels_f64([-1.0, 2.0, 0.0, 9.0])
    load.class_counts = [2, 2]
    load.fitted_shape(1, 2, 0)
    var made = archive_load_state(load^, ARCHIVE_DEVICE_DEFAULT)
    var record = MemberSchemaRecord()
    swap(record, made.record)
    return member_state_mint(made.plan.copy(), made.state, record^)


def test_label_tables_of_several_outputs() raises:
    """The saved labels of several outputs become one table an output, float and text alike."""
    for which in range(2):
        var h = _two_outputs(which)
        try:
            ref labels = member_state_find(h)[].record.labels
            require(len(labels) == 2 and labels[0].count() == 2 and labels[1].count() == 2, "one table an output")
            if which == 1:
                var last = labels[1].text_item(1)
                require(len(last) == 2 and Int(last[0]) == ord("c") and Int(last[1]) == 0, "output 1's second name")
            else:
                require(bitcast[DType.float64](labels[1].words[1]) == 9.0, "output 1's second class")
                require(bitcast[DType.float64](labels[0].words[0]) == -1.0, "output 0's first class")
        finally:
            member_state_free(member_state_find(h)[].family, h)
    var said = String("")
    try:
        var h = _two_outputs(2)
        member_state_free(member_state_find(h)[].family, h)
    except error:
        said = String(error)
    require(said.find("strictly increasing") >= 0, "labels out of order: '" + said + "'")


def _gp_file(which: Int) raises:
    """The model file of a GaussianProcessRegressor of one row whose one kernel node is a free constant, one section
    damaged (`which`; -1 none) and sealed again: a flipped byte of a file is refused by its member's CRC before the
    format's reader sees it, so these are the reader's own checks."""
    var members = List[NativeArchiveMember]()
    members.append(archive_string(String("estimator"), String("GaussianProcessRegressor")))
    members.append(archive_string(String("format"), String("mojolearn-gp-1")))
    members.append(archive_string(String("numeric_mode"), String("identical")))
    members.append(archive_i64_vector(String("ints"), [1, 0, 0, 0]))
    members.append(archive_f64_words(String("reals"), [0.5, 0.0, 1.0, 0.0]))
    var x = archive_f32_words(String("X_train"), [0.5])
    x.shape = [1, 1]
    x.strides = [4, 4]
    members.append(x^)
    members.append(archive_f32_words(String("L"), [1.0]))
    members.append(archive_f32_words(String("alpha"), [1.0]))
    members.append(archive_i32_words(String("kinds"), [0]))
    members.append(archive_f64_words(String("params"), [1.0]))
    members.append(archive_i32_words(String("ls_len"), [0]))
    members.append(archive_f64_words(String("ls"), [1.0]))
    var targets: List[Int] = [3 if which == 1 else 1]
    if which != 0:
        members.append(archive_i32_words(String("targets"), targets))
    var bounds: List[Float64] = [1.0, 5.0]
    if which == 2:
        bounds = [5.0, 1.0]
    elif which == 3:
        bounds = [1.0]
    members.append(archive_f64_words(String("bounds"), bounds))
    if which != 4:
        members.append(archive_string(String("settings"),
                                      String("#params\nalpha\tf\n") if which == 5 else String("#params\n")))
    var y: List[Float64] = [1.0]
    if which == 6:
        y.append(2.0)
    members.append(archive_f32_words(String("y_train"), y))
    if which != 7:
        members.append(archive_i64_vector(String("nb"), [1]))
    if which >= 8:
        var theta: List[Float64] = [0.0]
        if which == 9:
            theta.append(0.0)
        members.append(archive_f64_words(String("optimizer_theta"), theta))
        members.append(archive_f64_words(String("optimizer_values"), [1.0]))
    if which >= 9:
        var runs: List[Float64] = [0.0, 0.0, 0.0, 0.0]
        if which == 10:
            runs.append(0.0)
        members.append(archive_f64_words(String("optimizer_runs"), runs))
    var bytes = archive_zip_bytes(members)
    var load = archive_load_gpr(archive_members_of(Int(bytes.unsafe_ptr()), len(bytes)),
                                String("GaussianProcessRegressor"))
    require(len(load.spec_words) == 11, "the saved kernel's words: " + String(len(load.spec_words)))
    _ = len(bytes)


def test_gp_file_sections_are_refused() raises:
    _gp_file(-1)  # whole: it loads
    var words: List[String] = ["malformed kernel spec", "malformed kernel spec", "low <= high", "bounds holds 1 fields",
        "missing field 'settings'", "a params line", "y_train holds 2 fields", "missing field 'nb'",
        "record without its runs", "optimizer_theta holds 2 fields", "optimizer_runs holds 5 fields"]
    for which in range(len(words)):  # a few compares each
        var said = String("")
        try:
            _gp_file(which)
        except error:
            said = String(error)
        require(said.find(words[which]) >= 0, "GP section " + String(which) + ": '" + said + "', not '" + words[which]
                + "'")


def _kernel_table_refused(which: Int) -> Bool:
    """Whether the saved node table (RationalQuadratic(length_scale=2, alpha=1) + DotProduct(0)) ** 2, its alpha free,
    is refused with one word of it damaged (`which`; -1 none)."""
    var kinds: List[Int] = [8, 10, 4, 11]
    var params: List[Float64] = [0.0, 0.0, 0.0, 2.0]
    var lengths: List[Int] = [2, 1, 0, 0]
    var scales: List[Float64] = [1.0, 2.0, 0.0]
    var targets: List[Int] = [3, 0, 0, 0]
    if which == 0:
        kinds[3] = 13  # no node
    elif which == 1:
        kinds[1] = 11  # a sum of one kernel
        lengths[1] = 0
    elif which == 2:
        kinds[2] = 0  # three kernels left
    elif which == 3:
        lengths[0] = 1  # a rational quadratic of one value
    elif which == 4:
        targets[1] = 4  # a dot product's second hyperparameter
    elif which == 5:
        scales[1] = -2.0
    elif which == 6:
        targets[3] = 1  # a free exponent
    elif which == 7:
        params[3] = bitcast[DType.float64](UInt64(0x7FF0000000000000))  # an infinite exponent
    elif which == 8:
        kinds[1] = 3  # a Matern of nu 0
        scales[2] = 1.0
    elif which == 9:
        lengths[1] = 5  # past the end of the table
    return gp_kernel_table_malformed(kinds, params, lengths, scales, targets)


def _leaf_table_refused(which: Int) -> Bool:
    """`_kernel_table_refused` for the node kinds that table has none of: ExpSineSquared(1, 2), its periodicity free,
    times PairwiseKernel(0.5, metric='rbf', coef0 1, degree 3), its gamma free."""
    var kinds: List[Int] = [9, 12, 5]
    var params: List[Float64] = [0.0, 2.0, 0.0]
    var lengths: List[Int] = [2, 3, 0]
    var scales: List[Float64] = [1.0, 2.0, 0.5, 1.0, 3.0]
    var targets: List[Int] = [4, 3, 0]
    if which == 0:
        scales[1] = 0.0  # a period of 0
    elif which == 1:
        lengths[0] = 3  # a periodic kernel of three values
        lengths[1] = 2
    elif which == 2:
        targets[0] = 1  # its parameter, which it has none of, free
    elif which == 3:
        params[1] = 8.0  # no metric
    elif which == 4:
        params[1] = 1.5
    elif which == 5:
        scales[3] = bitcast[DType.float64](UInt64(0x7FF0000000000000))  # an infinite coef0
    elif which == 6:
        targets[1] = 2  # coef0 and degree free with gamma
    return gp_kernel_table_malformed(kinds, params, lengths, scales, targets)


def test_gp_kernel_tables_are_judged() raises:
    require(not _kernel_table_refused(-1), "the whole kernel table is taken")
    for which in range(10):  # a few compares each
        require(_kernel_table_refused(which), "damaged kernel table " + String(which) + " is refused")
    require(not _leaf_table_refused(-1), "the whole table of leaves is taken")
    for which in range(7):  # a few compares each
        require(_leaf_table_refused(which), "damaged table of leaves " + String(which) + " is refused")


def test_gp_kernel_hyperparameters_are_named() raises:
    """RBF(2, (1, 4)) ** 0.5 + RationalQuadratic(length_scale=5, alpha=3, (0.5, 8), "fixed") in canonical words: every
    hyperparameter in theta's order, named as scikit-learn's operators name them."""
    var words: List[Float64] = [
        8.0, 4.0, 3.0, 2.0, 4.0,  # Sum: N, S, F, B
        2.0, 11.0, 8.0, 4.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0,  # kinds, parameters, lengths
        2.0, 3.0, 5.0, 2.0, 0.0, 4.0, 0.0, 1.0, 4.0, 0.5, 8.0,  # scales, targets, bounds
    ]
    var text = String("[")
    gp_spec_hyper_json(words, 0, len(words), text)
    var wanted = String('[{"name": "k1__kernel__length_scale", "value_type": "numeric", "bounds": [[1.0, 4.0]], ')
    wanted += '"n_elements": 1, "fixed": false}, {"name": "k2__alpha", "value_type": "numeric", "bounds": "fixed", '
    wanted += '"n_elements": 1, "fixed": true}, {"name": "k2__length_scale", "value_type": "numeric", "bounds": '
    wanted += '[[0.5, 8.0]], "n_elements": 1, "fixed": false}'
    require(text == wanted, "the hyperparameters read '" + text + "', not '" + wanted + "'")
    require(gp_spec_reads_vectors(words, 0, len(words)), "a kernel with an RBF reads its rows' features")
    var flat: List[Float64] = [2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]  # ConstantKernel(1, "fixed")
    require(not gp_spec_reads_vectors(flat, 0, len(flat)), "a constant kernel reads no feature")


# ---------------------------------------------------------------- the states no fit made (lane w776)


def _import_part(handle: Int, block: Int, x: MemberMatrix, last: Bool) raises:
    var entry = member_state_find(handle)
    var call = member_call_of(entry[].plan, entry[].state)
    call.block = block
    call.x = x
    call.flags = MEMBER_IMPORT_DONE if last else 0
    _ = member_call(entry[].plan.member, MEMBER_OP_IMPORT, call)


# (the lists themselves: a caller that hands over a view's address alone may have its list freed before the import reads it)
def _import_part(handle: Int, block: Int, values: List[Float32], last: Bool) raises:
    _import_part(handle, block, walk_row_f32(values), last)
    _ = len(values)


def _import_part(handle: Int, block: Int, values: List[Float64], last: Bool) raises:
    _import_part(handle, block, walk_row_f64(values), last)
    _ = len(values)


def _import_part(handle: Int, block: Int, values: List[Int32], last: Bool) raises:
    _import_part(handle, block, walk_row_i32(values), last)
    _ = len(values)


def _import_part(handle: Int, block: Int, values: List[Int64], last: Bool) raises:
    _import_part(handle, block, saved_row_i64(values), last)
    _ = len(values)


def _import_part(handle: Int, block: Int, values: List[UInt8], last: Bool) raises:
    _import_part(handle, block, saved_row_u8(values), last)
    _ = len(values)


def _part(handle: Int, part: Int, mut count: Int) raises -> List[Float64]:
    """Saved part `part` of a state as float64 (every dtype these states write is exact in it), and the part count."""
    var entry = member_state_find(handle)
    var call = member_call_of(entry[].plan, entry[].state)
    call.block = MEMBER_BLOCK_SAVED + part
    _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, call)
    count = call.out_cols
    var out = List[Float64]()
    if call.dst.dtype == MEMBER_F64:
        out = walk_take_f64(call.dst, "state", "part")
    elif call.dst.dtype == MEMBER_F32:
        var row = walk_take_f32(call.dst, "state", "part")
        for k in range(len(row)):
            out.append(Float64(row[k]))
    else:
        var row = walk_take_i64(call.dst, "state", "part")
        for k in range(len(row)):
            out.append(Float64(Int(row[k])))
    return out^


def _is(got: List[Float64], want: List[Float64], what: String) raises:
    require(len(got) == len(want), what + " holds " + String(len(got)) + " words, not " + String(len(want)))
    for k in range(len(want)):
        require(got[k] == want[k] or (got[k] != got[k] and want[k] != want[k]),
                what + " word " + String(k) + " is " + String(got[k]) + ", not " + String(want[k]))


def _through_a_blob(handle: Int) raises -> Int:
    var entry = member_state_find(handle)
    var blob = meta_state_bytes(entry[].plan, entry[].record, entry[].state, _ABI)
    return _restore(blob, String(""))


def _part_word_at(blob: List[UInt8], part: Int) -> Int:
    """Where the blob's first word naming saved part `part` stands (every item of a file is 8-aligned); -1: nowhere."""
    for at in range(0, len(blob) - 7, 8):  # one blob
        var here = True
        for k in range(8):  # small-loop(the word's bytes, little-endian)
            if Int(blob[at + k]) != ((MEMBER_BLOCK_SAVED + part) >> (8 * k)) & 255:
                here = False
                break
        if here:
            return at
    return -1


def _damage_is_refused(handle: Int) raises:
    """The state's blob with one bit changed at 32 places from its first saved part on: each copy is refused by its
    checksum, and the same copy sealed again (`_reseal`) loads or is refused in words, never a read outside it. With its
    first part named as the second, sealed, it is refused as out of place."""
    var entry = member_state_find(handle)
    var blob = meta_state_bytes(entry[].plan, entry[].record, entry[].state, _ABI)
    var at = _part_word_at(blob, 0)
    require(at > 0, "the blob holds no saved part")
    for k in range(32):  # in order: the loads share the process's state table
        var other = blob.copy()
        var b = at + (k * 37) % (len(blob) - at)
        other[b] = other[b] ^ UInt8(1 << (k % 8))
        _refused(other, String(""), String("does not match its checksum"))
        _reseal(other)
        var back = 0
        try:
            back = _restore_owned(other)
        except:
            continue  # refused
        _drop(back)
    var moved = blob.copy()
    moved[at] = moved[at] ^ UInt8(1)
    _reseal(moved)
    _refused(moved, String(""), String("stands where part 0 of a saved state does"))


def _estimator_of(handle: Int) raises -> SchemaValue:
    var value = SchemaValue(SCHEMA_VALUE_ESTIMATOR, Float64(handle), Int64(handle), String(""))
    value.handles.append(Int64(handle))
    value.nested.append(member_state_nested_of(Int64(handle)))
    return value^


def _drop(handle: Int):
    if handle == 0:
        return
    try:
        member_state_free(member_state_find(handle)[].family, handle)
    except:
        pass


def _decode_token(session: Int, token: Float32) raises -> Float32:
    """One token of two equal features through an open session; its first output feature."""
    var x: List[Float32] = [token, token]
    var y: List[Float32] = [0.0, 0.0]
    var entry = member_state_find(session)
    var call = member_call_of(entry[].plan, entry[].state)
    call.x = walk_row_f32(x)
    call.x.steps = 1
    call.dst = walk_row_f32(y)
    call.flags = MEMBER_FAMILY_QUERY
    call.block = 1  # decode
    _ = member_call(entry[].plan.member, MEMBER_OP_TRANSFORM, call)
    _ = len(x)
    require(y[0] == y[1], "the two features of one token differ")
    return y[0]


def test_saved_session_decodes_the_next_token() raises:
    """The block of the verify test identity.judged.transformer-decode-session, by hand there: the token 1000 decodes to
    1004, then -1000 to -1000 because the cache holds the first token's value (-1002 from an empty cache). The session is
    saved open between them: its state's own arrays are still the zeros it was made with."""
    var block = 0
    var state = 0
    var session = 0
    var back = 0
    try:
        var heads: List[String] = [String("n_heads")]
        var one = List[SchemaValue]()
        one.append(SchemaValue(SCHEMA_VALUE_INT, 1.0, Int64(1), String("")))
        block = member_state_new_named(schema_find(String("TransformerBlock")), heads, one)
        var weights = List[List[Float32]]()
        weights.append([1.0, 1.0])  # input_layernorm
        weights.append([1.0, 1.0])  # post_attention_layernorm
        weights.append([0.0, 0.0, 0.0, 0.0])  # q
        weights.append([0.0, 0.0, 0.0, 0.0])  # k
        weights.append([1.0, 0.0, 0.0, 1.0])  # v
        weights.append([2.0, 0.0, 0.0, 2.0])  # o
        weights.append([64.0, 0.0])  # gate
        weights.append([1.0, 0.0])  # up
        weights.append([0.03125, 0.03125])  # down
        for k in range(len(weights)):
            _import_part(block, MEMBER_BLOCK_FAMILY + k, weights[k], k == len(weights) - 1)
        # a zero state of the block, one row and four tokens: the class made empty and its two caches given
        var plan = member_state_find(block)[].plan.copy()
        plan.params = [11.0]
        var fresh = member_call_of(plan)
        fresh.flags = MEMBER_NEW_BLANK
        _ = member_call(plan.member, MEMBER_OP_NEW, fresh)
        var made = member_host_adopt(schema_find(String("TransformerState")), plan^, fresh.state)
        var record = MemberSchemaRecord()
        swap(record, made.record)
        state = member_state_mint(made.plan.copy(), made.state, record^)
        var words: List[Int64] = [11, 1, 4, 1, 2, 0, 0, 0, 0, 0, 1, 1, 0, 0]
        var cache = List[Float32](length=8, fill=0.0)
        _import_part(state, MEMBER_BLOCK_SAVED, words, False)
        _import_part(state, MEMBER_BLOCK_SAVED + 1, cache, False)
        _import_part(state, MEMBER_BLOCK_SAVED + 2, cache, True)
        var both: List[String] = [String("block"), String("state")]
        var held = List[SchemaValue]()
        held.append(_estimator_of(block))
        held.append(_estimator_of(state))
        session = member_state_new_named(schema_find(String("TransformerDecodeSession")), both, held)
        var first = _decode_token(session, 1000.0)
        require(abs(first - 1004.0) < 1e-3, "the first token decodes to " + String(first) + ", not 1004")
        back = _through_a_blob(session)
        _damage_is_refused(session)
        var second = _decode_token(back, -1000.0)
        require(abs(second + 1000.0) < 1e-3, "the loaded session decodes the second token to " + String(second)
                + ", not -1000")
        second = _decode_token(session, -1000.0)
        require(abs(second + 1000.0) < 1e-3, "the saved session decodes the second token to " + String(second)
                + ", not -1000")
    finally:
        _drop(back)
        _drop(session)
        _drop(state)
        _drop(block)


def test_saved_optimizer_keeps_its_groups_and_moments() raises:
    """An SGD of two parameter groups (a 2 x 2 tensor and a vector of one; the second alone at rate 0.25), three steps in,
    written part by part by hand and taken by the member: through a blob every word of the head and of both groups comes
    back, the rates, the step counts, the buffers and which of them have started."""
    var sgd = 0
    var back = 0
    try:
        sgd = member_state_new_named(schema_find(String("SGD")), List[String](), List[SchemaValue]())
        var nan = bitcast[DType.float64](UInt64(0x7FF8000000000000))
        var hyper: List[Float64] = [0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0]
        var parts = List[List[Float64]]()
        var head: List[Float64] = [1.0, 1.0, 2.0, 0.5, nan, 0.5, nan, nan, -1.0, 0.0]
        head.extend(hyper.copy())
        head.extend(hyper.copy())
        parts.append(head^)
        var one: List[Float64] = [0.0, 1.0, 4.0, 3.0]
        one.extend(hyper.copy())
        var tail: List[Float64] = [0.0, nan, 2.0, 2.0, 2.0, 1.0]
        one.extend(tail^)
        parts.append(one^)
        parts.append([0.25, -0.5, 1.0, 2.0])
        parts.append([0.0, 0.0, 0.0, 0.0])
        parts.append(List[Float64]())
        parts.append(List[Float64]())
        var two: List[Float64] = [1.0, 1.0, 1.0, 2.0]
        hyper[3] = 0.25
        two.extend(hyper.copy())
        var end: List[Float64] = [0.0, 0.25, 1.0, 1.0, 0.0]
        two.extend(end^)
        parts.append(two^)
        parts.append([-0.75])
        parts.append([0.0])
        parts.append(List[Float64]())
        parts.append(List[Float64]())
        for i in range(len(parts)):
            var last = i == len(parts) - 1
            if i == 0 or (i - 1) % 5 == 0:
                _import_part(sgd, MEMBER_BLOCK_SAVED + i, parts[i], last)
                continue
            var row = List[Float32]()
            for k in range(len(parts[i])):
                row.append(Float32(parts[i][k]))
            _import_part(sgd, MEMBER_BLOCK_SAVED + i, row, last)
        back = _through_a_blob(sgd)
        _damage_is_refused(sgd)
        for i in range(len(parts)):
            var count = 0
            var got = _part(back, i, count)
            require(count == len(parts), "the loaded optimizer has " + String(count) + " parts, not "
                    + String(len(parts)))
            _is(got, parts[i], "part " + String(i))
    finally:
        _drop(back)
        _drop(sgd)


def test_saved_parts_that_do_not_fit_are_refused() raises:
    """A state whose counts do not fit its arrays is refused at the load, in words, before a step can index by them."""
    var sgd = member_state_new_named(schema_find(String("SGD")), List[String](), List[SchemaValue]())
    var said = String("")
    try:
        var hyper: List[Float64] = [0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0]
        var head: List[Float64] = [1.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0]
        head.extend(hyper.copy())
        head.extend(hyper.copy())
        var group: List[Float64] = [0.0, 1.0, 4.0, 3.0]
        group.extend(hyper.copy())
        var tail: List[Float64] = [0.0, 0.0, 1.0, 4.0, 1.0]
        group.extend(tail^)
        var short: List[Float32] = [0.25, -0.5]  # two of the four moments the group says it has
        var none = List[Float32]()
        try:
            _import_part(sgd, MEMBER_BLOCK_SAVED, head, False)
            _import_part(sgd, MEMBER_BLOCK_SAVED + 1, group, False)
            _import_part(sgd, MEMBER_BLOCK_SAVED + 2, short, False)
            _import_part(sgd, MEMBER_BLOCK_SAVED + 3, short, False)
            _import_part(sgd, MEMBER_BLOCK_SAVED + 4, none, False)
            _import_part(sgd, MEMBER_BLOCK_SAVED + 5, none, True)
        except error:
            said = String(error)
    finally:
        _drop(sgd)
    require(said.find("does not hold together") >= 0, "two moments of four were answered '" + said + "'")


def test_saved_feed_keeps_its_batches() raises:
    """A BatchFeed of [1 step, 1 shard, 1 batch, 3] = 7, 8, 9 comes back with its dimensions and its data."""
    var feed = 0
    var back = 0
    try:
        feed = member_state_new_named(schema_find(String("BatchFeed")), List[String](), List[SchemaValue]())
        var dims: List[Int64] = [1, 1, 1, 3]
        var data: List[Int32] = [7, 8, 9]
        _import_part(feed, MEMBER_BLOCK_SAVED, dims, False)
        _import_part(feed, MEMBER_BLOCK_SAVED + 1, data, True)
        back = _through_a_blob(feed)
        _damage_is_refused(feed)
        var count = 0
        _is(_part(back, 0, count), [1.0, 1.0, 1.0, 3.0], "the feed's dimensions")
        var entry = member_state_find(back)
        var call = member_call_of(entry[].plan, entry[].state)
        call.block = MEMBER_BLOCK_SAVED + 1
        _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, call)
        var got = walk_take_i32(call.dst, "BatchFeed", "batches")
        require(len(got) == 3 and got[0] == 7 and got[1] == 8 and got[2] == 9, "the feed's batches are not 7, 8, 9")
    finally:
        _drop(back)
        _drop(feed)


def _seen(handle: Int, part: Int) raises -> MemberMatrix:
    """Saved part `part` where it lies (until the state's next call)."""
    var entry = member_state_find(handle)
    var call = member_call_of(entry[].plan, entry[].state)
    call.block = MEMBER_BLOCK_SAVED + part
    _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def _whole(n: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(n), Int64(n), String(""))


def _words(text: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, Int64(0), text)


def test_saved_scaler_keeps_its_scale_and_count() raises:
    """A GradScaler at scale 4 whose growth count stands at 7 (its settings: 65536 and 0) comes back at both, so its scale
    grows at the step it would have grown at."""
    var scaler = 0
    var back = 0
    try:
        scaler = member_state_new_named(schema_find(String("GradScaler")), List[String](), List[SchemaValue]())
        var five: List[Float64] = [4.0, 2.0, 0.5, 9.0, 7.0]
        _import_part(scaler, MEMBER_BLOCK_SAVED, five, True)
        back = _through_a_blob(scaler)
        _damage_is_refused(scaler)
        var count = 0
        _is(_part(back, 0, count), five, "the scaler's words")
    finally:
        _drop(back)
        _drop(scaler)


def test_saved_causal_lm_keeps_its_tensors() raises:
    """The CausalLM of the member case w776_causal_lm_and_its_state_go_on (one Mamba-1 layer, two tokens), given by hand as
    its parts: after a blob its embedding is still [1000, 0], its head [1, 2] and every other tensor what it was, and its
    generation defaults (the last text: a file's name, a line end, its JSON) are the text it was given."""
    var model = 0
    var back = 0
    try:
        var plan_text = String('{"kind":"mamba1","n_layers":1,"d_model":1,"vocab_size":2,"norm_eps":1e-05,')
        plan_text += '"embed_name":"e","head_name":"h","model_type":"mamba","layer_map":[["norm.weight","l.{i}.norm",null],'
        plan_text += '["in_proj.weight","l.{i}.in",null],["conv1d.weight","l.{i}.conv",null],'
        plan_text += '["conv1d.bias","l.{i}.convb",null],["x_proj.weight","l.{i}.x",null],'
        plan_text += '["dt_proj.weight","l.{i}.dt",null],["dt_proj.bias","l.{i}.dtb",null],["A_log","l.{i}.a",null],'
        plan_text += '["D","l.{i}.d",null],["out_proj.weight","l.{i}.out",null]]}'
        var texts: List[String] = [plan_text, "float32", "fp32_v1", "e", "h", "l.0.norm", "l.0.in", "l.0.conv",
                                   "l.0.convb", "l.0.x", "l.0.dt", "l.0.dtb", "l.0.a", "l.0.d", "l.0.out",
                                   'generation_config.json\n{"top_k": 3}']
        var words: List[Int64] = [0, 0, -1, 12, 0, 0, 0, 2, 2, 1, 2, 2, 1, 1, 1, 2, 4, 1, 2, 2, 4, 1, 2, 2, 33, 2, 2, 2, 1,
                                  1, 2, 2, 2, 16, 1, 2, 2, 1, 2]
        var tensors = List[List[Float32]]()
        tensors.append([1000.0, 0.0])
        tensors.append([1.0, 2.0])
        tensors.append([1.0])
        tensors.append([64.0, 64.0, 64.0, 64.0])
        tensors.append([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0])
        tensors.append([0.0, 0.0])
        tensors.append(List[Float32](length=66, fill=0.0))
        tensors.append([0.0, 0.0])
        tensors.append([0.0, 0.0])
        tensors.append(List[Float32](length=32, fill=0.0))
        tensors.append([0.015625, 0.015625])
        tensors.append([0.015625, 0.03125])
        var index = schema_find(String("CausalLM"))
        ref e = schema_estimator_ref(index)[]
        var plan = member_route(e.family, e.kind, ARCHIVE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, -1)
        plan.params = [Float64(e.kind)]
        var fresh = member_call_of(plan)
        fresh.flags = MEMBER_NEW_BLANK
        _ = member_call(plan.member, MEMBER_OP_NEW, fresh)
        var made = member_host_adopt(index, plan^, fresh.state)
        var record = MemberSchemaRecord()
        swap(record, made.record)
        model = member_state_mint(made.plan.copy(), made.state, record^)
        var bytes = saved_texts(texts)
        _import_part(model, MEMBER_BLOCK_SAVED, bytes, False)
        _import_part(model, MEMBER_BLOCK_SAVED + 1, words, False)
        for i in range(len(tensors)):
            _import_part(model, MEMBER_BLOCK_SAVED + 2 + i, tensors[i], i == len(tensors) - 1)
        back = _through_a_blob(model)
        _damage_is_refused(model)
        var before = saved_take_texts(_seen(model, 0), "CausalLM", "texts")
        var after = saved_take_texts(_seen(back, 0), "CausalLM", "texts")
        require(len(before) == len(texts) and len(after) == len(texts), "the loaded model has " + String(len(after))
                + " texts, not " + String(len(texts)))
        var defaults = len(texts) - 1
        require(after[defaults] == texts[defaults], "the loaded model's generation defaults are '" + after[defaults] + "'")
        for i in range(3, defaults):
            require(after[i] == before[i], "tensor " + String(i - 3) + " is named " + after[i] + ", not " + before[i])
            var count = 0
            var got = _part(back, i - 1, count)
            for k in range(3, defaults):
                if texts[k] != after[i]:
                    continue
                var want = List[Float64]()
                for j in range(len(tensors[k - 3])):
                    want.append(Float64(tensors[k - 3][j]))
                _is(got, want, "tensor " + after[i])
    finally:
        _drop(back)
        _drop(model)


def _small_trainer(config: Int) raises -> Int:
    """The light LanguageModelTrainer of the member case w776_language_model_trainer_and_worker_go_on over `config`: 168
    parameters, all 0.125 (two vocab x d_model matrices of 32; the layer's two norms of 4, q and o of 16, k and v of 8
    and three d_model x intermediate matrices of 16: training/byte_lm_config.mojo `_param_count`)."""
    var keys: List[String] = ["parameters", "data_schedule", "shape"]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_ARRAY, List[Float64](length=168, fill=0.125), 0, List[String]()))
    values.append(_words(String('{"corpus": "mojolearn-smoke"}')))
    values.append(_estimator_of(config))
    return member_state_new_named(schema_find(String("LanguageModelTrainer")), keys, values)


def _small_config() raises -> Int:
    var keys: List[String] = ["batch", "length", "d_model", "n_heads", "n_kv", "head_dim", "intermediate", "n_layers",
                              "vocab_size"]
    var numbers: List[Int] = [1, 4, 4, 2, 1, 2, 4, 1, 8]
    var values = List[SchemaValue]()
    for k in range(len(numbers)):
        values.append(_whole(numbers[k]))
    return member_state_new_named(schema_find(String("LanguageModelConfig")), keys, values)


def test_saved_trainer_keeps_its_moments() raises:
    """A LanguageModelTrainer whose first moments are 0.5 (its settings make them 0) comes back with them and with its
    parameters: without them AdamW's next step is another one."""
    var config = 0
    var trainer = 0
    var back = 0
    try:
        config = _small_config()
        trainer = _small_trainer(config)
        var words = walk_take_i64(_seen(trainer, 0), "trainer", "words")
        var text = saved_take_u8(_seen(trainer, 1), "trainer", "text")
        var p = walk_take_f32(_seen(trainer, 2), "trainer", "parameters")
        var v = walk_take_f32(_seen(trainer, 4), "trainer", "v")
        var flags = walk_take_i32(_seen(trainer, 5), "trainer", "flags")
        var m = List[Float32](length=len(p), fill=0.5)
        _import_part(trainer, MEMBER_BLOCK_SAVED, words, False)
        _import_part(trainer, MEMBER_BLOCK_SAVED + 1, text, False)
        _import_part(trainer, MEMBER_BLOCK_SAVED + 2, p, False)
        _import_part(trainer, MEMBER_BLOCK_SAVED + 3, m, False)
        _import_part(trainer, MEMBER_BLOCK_SAVED + 4, v, False)
        _import_part(trainer, MEMBER_BLOCK_SAVED + 5, flags, True)
        back = _through_a_blob(trainer)
        _damage_is_refused(trainer)
        var count = 0
        _ = _seen(back, 0)  # (its state is gathered with the first part)
        _is(_part(back, 2, count), List[Float64](length=168, fill=0.125), "the trainer's parameters")
        _is(_part(back, 3, count), List[Float64](length=168, fill=0.5), "the trainer's first moments")
    finally:
        _drop(back)
        _drop(trainer)
        _drop(config)


def test_saved_worker_keeps_its_own_trainer() raises:
    """A Worker made from a trainer's state owns a copy of it, which no parameter of the Worker names: the loaded Worker's
    trainer has the 168 parameters, all 0.125."""
    var config = 0
    var trainer = 0
    var feed = 0
    var worker = 0
    var back = 0
    try:
        config = _small_config()
        trainer = _small_trainer(config)
        feed = member_state_new_named(schema_find(String("BatchFeed")), List[String](), List[SchemaValue]())
        var dims: List[Int64] = [1, 1, 1, 5]
        var data: List[Int32] = [0, 1, 2, 3, 4]
        _import_part(feed, MEMBER_BLOCK_SAVED, dims, False)
        _import_part(feed, MEMBER_BLOCK_SAVED + 1, data, True)
        var keys: List[String] = ["state", "shards", "batches", "address"]
        var values = List[SchemaValue]()
        values.append(_estimator_of(trainer))
        var shards: List[Float64] = [0.0]
        values.append(SchemaValue(SCHEMA_VALUE_ARRAY, shards^, 0, List[String]()))
        values.append(_estimator_of(feed))
        values.append(_words(String("127.0.0.1:7000")))
        worker = member_state_new_named(schema_find(String("Worker")), keys, values)
        back = _through_a_blob(worker)
        _damage_is_refused(worker)
        var count = 0
        var words = _part(back, 0, count)
        require(count == 23 and words[4] == 1.0, "the loaded Worker owns no trainer")
        _is(_part(back, 3, count), List[Float64](length=168, fill=0.125), "the Worker's parameters")
    finally:
        _drop(back)
        _drop(worker)
        _drop(feed)
        _drop(trainer)
        _drop(config)


def test_saved_coordinator_keeps_its_events() raises:
    """A Coordinator's events exist only after a run with a worker on the network, so one step of two shards is given as its
    parts: step 6, the losses 1.5 and 2.5 and the texts of one row come back, with the port 4242 it was bound to."""
    var coordinator = 0
    var back = 0
    try:
        var keys: List[String] = ["port", "workers", "logical_shards", "steps"]
        var values = List[SchemaValue]()
        values.append(_whole(0))
        values.append(_whole(1))
        values.append(_whole(2))
        values.append(_whole(1))
        coordinator = member_state_new_named(schema_find(String("Coordinator")), keys, values)
        var words: List[Int64] = [4242, 1, 2, 1]
        var step: List[Int64] = [6]
        var losses: List[Float64] = [1.5, 2.5]
        var one: List[String] = ["ab"]
        var text = saved_texts(one)
        var timing: List[Float64] = [0.25]
        _import_part(coordinator, MEMBER_BLOCK_SAVED, words, False)
        _import_part(coordinator, MEMBER_BLOCK_SAVED + 1, step, False)
        _import_part(coordinator, MEMBER_BLOCK_SAVED + 2, losses, False)
        for part in range(3, 10):
            _import_part(coordinator, MEMBER_BLOCK_SAVED + part, text, False)
        _import_part(coordinator, MEMBER_BLOCK_SAVED + 10, timing, True)
        back = _through_a_blob(coordinator)
        _damage_is_refused(coordinator)
        var count = 0
        _is(_part(back, 0, count), [4242.0, 1.0, 2.0, 1.0], "the coordinator's words")
        require(count == 11, "the loaded coordinator has " + String(count) + " parts, not 11")
        _is(_part(back, 1, count), [6.0], "the event's step")
        _is(_part(back, 2, count), [1.5, 2.5], "the event's losses")
        for part in range(3, 10):
            var got = saved_take_texts(_seen(back, part), "Coordinator", "texts")
            require(len(got) == 1 and got[0] == "ab", "text " + String(part) + " of the event is lost")
        _is(_part(back, 10, count), [0.25], "the event's timing")
        var two: List[String] = ["ab", "cd"]  # two states of one event: a reader takes one a row
        var many = saved_texts(two)
        var said = String("")
        try:
            _import_part(coordinator, MEMBER_BLOCK_SAVED, words, False)
            _import_part(coordinator, MEMBER_BLOCK_SAVED + 1, step, False)
            _import_part(coordinator, MEMBER_BLOCK_SAVED + 2, losses, False)
            _import_part(coordinator, MEMBER_BLOCK_SAVED + 3, many, False)
            for part in range(4, 10):
                _import_part(coordinator, MEMBER_BLOCK_SAVED + part, text, False)
            _import_part(coordinator, MEMBER_BLOCK_SAVED + 10, timing, True)
        except error:
            said = String(error)
        require(said.find("its events are not of their count") >= 0, "two states of one event were answered '" + said + "'")
    finally:
        _drop(back)
        _drop(coordinator)


def test_saved_stream_keeps_its_place() raises:
    """RandomStream(seed 0) after three calls (its counter 3) comes back at 3: its next draw is the fourth."""
    var stream = 0
    var back = 0
    try:
        stream = member_state_new_named(schema_find(String("RandomStream")), List[String](), List[SchemaValue]())
        var count = 0
        var words = walk_take_i64(_seen(stream, 0), "RandomStream", "words")
        words[3] = 3
        var points = List[Int64]()
        var pool = List[Int32]()
        _import_part(stream, MEMBER_BLOCK_SAVED, words, False)
        _import_part(stream, MEMBER_BLOCK_SAVED + 1, points, False)
        _import_part(stream, MEMBER_BLOCK_SAVED + 2, pool, True)
        back = _through_a_blob(stream)
        _damage_is_refused(stream)
        require(_part(back, 0, count)[3] == 3.0, "the loaded stream is at call "
                + String(_part(back, 0, count)[3]) + ", not 3")
    finally:
        _drop(back)
        _drop(stream)


def test_saved_conv_keeps_its_weights() raises:
    """Conv2d(1, 1, kernel_size=1) given the weight 2 and the bias 1 as its parts comes back with both, not with weights of
    its own draw."""
    var conv = 0
    var back = 0
    try:
        var keys: List[String] = ["in_channels", "out_channels", "kernel_size"]
        var values = List[SchemaValue]()
        for _ in range(3):
            values.append(_whole(1))
        conv = member_state_new_named(schema_find(String("Conv2d")), keys, values)
        var words = walk_take_i64(_seen(conv, 0), "Conv2d", "words")
        var scalars = walk_take_f64(_seen(conv, 1), "Conv2d", "scalars")
        require(len(words) == 5, "a new Conv2d has " + String(len(words) - 2) + " blocks to save, not 3")
        var weight: List[Float32] = [2.0]
        var bias: List[Float32] = [1.0]
        _import_part(conv, MEMBER_BLOCK_SAVED, words, False)
        _import_part(conv, MEMBER_BLOCK_SAVED + 1, scalars, False)
        _import_part(conv, MEMBER_BLOCK_SAVED + 2, weight, False)
        _import_part(conv, MEMBER_BLOCK_SAVED + 3, bias, True)
        back = _through_a_blob(conv)
        _damage_is_refused(conv)
        var count = 0
        _ = _seen(back, 0)
        _is(_part(back, 2, count), [2.0], "the weight")
        _is(_part(back, 3, count), [1.0], "the bias")
    finally:
        _drop(back)
        _drop(conv)


def _made(name: String, keys: List[String], numbers: List[Int]) raises -> Int:
    """A state of class `name` made by name from whole-number settings."""
    var values = List[SchemaValue]()
    for k in range(len(numbers)):
        values.append(_whole(numbers[k]))
    return member_state_new_named(schema_find(name), keys, values)


def test_damaged_parts_of_the_other_families_are_refused() raises:
    """`_damage_is_refused` for a member of each saved family no test above damages: a LayerNorm, a GCNConv, an Embedding, a
    MoEBlock, a BatchNorm2d, a Generator, a Sobol sequence and a StepLR over its SGD."""
    var made = List[Int]()
    try:
        made.append(_made(String("LayerNorm"), [String("normalized_shape")], [2]))
        made.append(_made(String("GCNConv"), [String("in_channels"), String("out_channels"), String("random_state")],
                          [3, 2, 0]))
        made.append(_made(String("Embedding"), [String("num_embeddings"), String("embedding_dim")], [2, 2]))
        made.append(_made(String("MoEBlock"), [String("hidden_size"), String("intermediate_size"), String("num_experts"),
                                               String("top_k"), String("random_state")], [4, 4, 2, 1, 0]))
        made.append(_made(String("BatchNorm2d"), [String("num_features")], [2]))
        made.append(_made(String("Generator"), [String("seed")], [0]))
        made.append(_made(String("Sobol"), [String("d")], [2]))
        for k in range(len(made)):
            _damage_is_refused(made[k])
        var sgd = _made(String("SGD"), List[String](), List[Int]())
        made.append(sgd)
        var keys: List[String] = ["optimizer", "step_size"]
        var values = List[SchemaValue]()
        values.append(_estimator_of(sgd))
        values.append(_whole(2))
        made.append(member_state_new_named(schema_find(String("StepLR")), keys, values))
        _damage_is_refused(made[len(made) - 1])
    finally:
        while len(made) > 0:
            _drop(made.pop())


def test_saved_cached_layer_keeps_its_graph() raises:
    """GCNConv(1, 1, cached=True) given, part by part, a graph of three nodes with the edges 0 -> 1 and 2 -> 1 (int64) and
    the weights 0.5 and 2 comes back with that graph: cached=True means the first forward's graph for the layer's life. A
    graph whose edges are not of their count is refused."""
    var layer = 0
    var back = 0
    var said = String("")
    try:
        layer = _made(String("GCNConv"), [String("in_channels"), String("out_channels"), String("cached"),
                                          String("random_state")], [1, 1, 1, 0])
        var words: List[Int64] = [12, 1, 0, 3, Int64(MEMBER_I64), 2, 1, 2]
        var one: List[Float32] = [3.0]
        var none = List[Float32]()
        # the little-endian bytes of the edges [[0, 2], [1, 1]] and of the float32 weights 0.5 (0x3F000000), 2 (0x40000000)
        var edges = List[UInt8](length=32, fill=UInt8(0))
        edges[8] = 2
        edges[16] = 1
        edges[24] = 1
        var weights: List[UInt8] = [0, 0, 0, 0x3F, 0, 0, 0, 0x40]
        _import_part(layer, MEMBER_BLOCK_SAVED, words, False)
        for i in range(10):
            if i < 2:
                _import_part(layer, MEMBER_BLOCK_SAVED + 1 + i, one, False)
            else:
                _import_part(layer, MEMBER_BLOCK_SAVED + 1 + i, none, False)
        _import_part(layer, MEMBER_BLOCK_SAVED + 11, edges, False)
        _import_part(layer, MEMBER_BLOCK_SAVED + 12, weights, True)
        back = _through_a_blob(layer)
        _damage_is_refused(layer)
        var count = 0
        var want: List[Float64] = [12.0, 1.0, 0.0, 3.0, Float64(MEMBER_I64), 2.0, 1.0, 2.0]
        _is(_part(back, 0, count), want, "the layer's words")
        require(count == 13, "the loaded layer has " + String(count) + " parts, not 13")
        var got = saved_take_u8(_seen(back, 11), "GCNConv", "edges")
        require(len(got) == 32, "the loaded edges are " + String(len(got)) + " bytes, not 32")
        for k in range(32):
            require(got[k] == edges[k], "byte " + String(k) + " of the loaded edges differs")
        got = saved_take_u8(_seen(back, 12), "GCNConv", "weights")
        require(len(got) == 8, "the loaded weights are " + String(len(got)) + " bytes, not 8")
        for k in range(8):
            require(got[k] == weights[k], "byte " + String(k) + " of the loaded weights differs")
        try:
            _import_part(layer, MEMBER_BLOCK_SAVED, words, False)
            _import_part(layer, MEMBER_BLOCK_SAVED + 11, weights, False)
        except error:
            said = String(error)
    finally:
        _drop(back)
        _drop(layer)
    require(said.find("edges or weights are not of their count") >= 0, "8 bytes for two edges were answered '" + said + "'")


def test_saved_composition_puts_its_schedules_back() raises:
    """SequentialLR([ConstantLR, ExponentialLR], [2]) over an SGD(lr=1): making it takes the first schedule's initial step
    again, so its saved part holds each held schedule's epoch, step count and last rate; put back at 4, 5, 0.125 and 1, 2,
    0.25, the held schedules' own parts read them."""
    var made = List[Int]()
    try:
        var one: List[String] = ["lr"]
        var rate = List[SchemaValue]()
        rate.append(SchemaValue(SCHEMA_VALUE_FLOAT, 1.0, Int64(0), String("")))
        var sgd = member_state_new_named(schema_find(String("SGD")), one, rate)
        made.append(sgd)
        var keys: List[String] = ["optimizer", "factor"]
        var values = List[SchemaValue]()
        values.append(_estimator_of(sgd))
        values.append(SchemaValue(SCHEMA_VALUE_FLOAT, 0.5, Int64(0), String("")))
        var first = member_state_new_named(schema_find(String("ConstantLR")), keys, values)
        made.append(first)
        keys[1] = "gamma"
        var second = member_state_new_named(schema_find(String("ExponentialLR")), keys, values)
        made.append(second)
        var handles: List[Int64] = [Int64(first), Int64(second)]
        var held = SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST, handles^, List[String]())
        held.nested.append(member_state_nested_of(Int64(first)))
        held.nested.append(member_state_nested_of(Int64(second)))
        var all_keys: List[String] = ["optimizer", "schedulers", "milestones"]
        var all_values = List[SchemaValue]()
        all_values.append(_estimator_of(sgd))
        all_values.append(held^)
        var milestones: List[Float64] = [2.0]
        all_values.append(SchemaValue(SCHEMA_VALUE_ARRAY, milestones^, 0, List[String]()))
        var both = member_state_new_named(schema_find(String("SequentialLR")), all_keys, all_values)
        made.append(both)
        var count = 0
        # [kind, epoch, count, best, bad, cooldown, one group, no setting], the base rate, the last rate, the optimizer's
        # three words, then [epoch, step count, last rate] of each held schedule
        var part = _part(both, 0, count)
        require(len(part) == 19, "the composition's part has " + String(len(part)) + " words, not 19")
        var fresh: List[Float64] = [0.0, 1.0, 0.5]  # the first schedule after its initial step
        for k in range(3):
            require(part[13 + k] == fresh[k], "word " + String(13 + k) + " of the new composition is " + String(part[13 + k])
                    + ", not " + String(fresh[k]))
        var put: List[Float64] = [4.0, 5.0, 0.125, 1.0, 2.0, 0.25]
        for k in range(6):
            part[13 + k] = put[k]
        _import_part(both, MEMBER_BLOCK_SAVED, part, True)
        # a held schedule's own part: its epoch, its step count, then past its settings and its base rate its last rate
        var a = _part(first, 0, count)
        require(a[1] == 4.0 and a[2] == 5.0 and a[8 + Int(a[7]) + 1] == 0.125, "the first held schedule was not put back")
        var b = _part(second, 0, count)
        require(b[1] == 1.0 and b[2] == 2.0 and b[8 + Int(b[7]) + 1] == 0.25, "the second held schedule was not put back")
    finally:
        while len(made) > 0:
            _drop(made.pop())


def test_a_sequential_without_parameters_keeps_its_layers() raises:
    """A Sequential of one ReLU (record code 2) added after its construction, which nothing fitted: its state blob gives
    back a model of that one layer and no parameters (lane w800: the blob held its settings, so the loaded model was
    empty). A file whose names or words end early is refused, and one that states more layers than it has words."""
    var model = 0
    var back = 0
    var words: List[Float64] = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                                2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    try:
        model = member_state_new_named(schema_find(String("Sequential")), List[String](), List[SchemaValue]())
        _import_part(model, SEQ_BLOCK_DECLARED, words, False)
        _import_part(model, SEQ_BLOCK_DECLARED_TEXTS, saved_texts([String(""), String(""), String("")]), True)
        back = _through_a_blob(model)
        var entry = member_state_find(back)
        require(not entry[].record.fitted, "a model nothing fitted loads as a fitted one")
        var ask = member_call_of(entry[].plan, entry[].state)
        ask.block = SEQ_BLOCK_DECLARED
        _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, ask)
        _is(walk_take_f64(ask.dst, "state", "part"), words, "the loaded model's layers")
        for which in range(3):  # in order: one state takes them
            var bad = words.copy()
            var names: List[String] = [String(""), String(""), String("")]
            if which == 0:
                names = [String("")]
            elif which == 1:
                _ = bad.pop()
            else:
                bad[1] = 1e12
            var refused = False
            try:
                _import_part(back, SEQ_BLOCK_DECLARED, bad, False)
                _import_part(back, SEQ_BLOCK_DECLARED_TEXTS, saved_texts(names), True)
            except error:
                refused = String(error).find("does not hold together") >= 0
            require(refused, "damaged layers " + String(which) + " were taken")
    finally:
        _drop(back)
        _drop(model)


def test_a_part_a_state_does_not_have_is_refused() raises:
    """A caller may ask any block by its number: a part past the last, and an optimizer's state before its part 0 was asked,
    are refused in words, never read."""
    var conv = 0
    var sgd = 0
    try:
        conv = _made(String("Conv2d"), [String("in_channels"), String("out_channels"), String("kernel_size")], [1, 1, 1])
        var said = String("")
        try:
            _ = _seen(conv, 1)
        except error:
            said = String(error)
        require(said.find("part 0 is asked first") >= 0, "a Conv2d's part 1 before part 0 was answered '" + said + "'")
        _ = _seen(conv, 0)
        said = String("")
        try:
            _ = _seen(conv, 40)
        except error:
            said = String(error)
        require(said.find("not part 40") >= 0, "a Conv2d's part 40 was answered '" + said + "'")
        sgd = _made(String("SGD"), List[String](), List[Int]())
        said = String("")
        try:
            _ = _seen(sgd, 7)
        except error:
            said = String(error)
        require(said.find("not part 7") >= 0, "an SGD's part 7 was answered '" + said + "'")
    finally:
        _drop(sgd)
        _drop(conv)


def test_a_block_weight_of_another_type_is_refused() raises:
    """A TransformerBlock's weight handed over as two bytes is refused as no float32 array: it was read as two floats, eight
    bytes of the two."""
    var block = 0
    try:
        block = _made(String("TransformerBlock"), [String("n_heads")], [1])
        var bytes: List[UInt8] = [UInt8(1), UInt8(2)]
        var said = String("")
        try:
            _import_part(block, MEMBER_BLOCK_FAMILY, bytes, False)
        except error:
            said = String(error)
        require(said.find("dense host float32 values") >= 0, "a weight of bytes was answered '" + said + "'")
    finally:
        _drop(block)


def _restore_owned(blob: List[UInt8]) raises -> Int:
    """`_restore` with the C library's mint: the state holds the nested states its load made."""
    var made = meta_state_load(Int(blob.unsafe_ptr()), len(blob), ARCHIVE_DEVICE_DEFAULT, String(""), _ABI)
    _ = len(blob)
    return member_state_mint_made(made^)


def test_one_kernel_named_twice_loads_as_one() raises:
    """Sum(k1=K, k2=K) names one RBF twice: a caller's save writes it once and the loaded Sum names one state twice, held by
    it and freed with it. The bytes a clone is made through write it twice."""
    var kernel = 0
    var both = 0
    var back = 0
    try:
        kernel = member_state_new_named(schema_find(String("RBF")), List[String](), List[SchemaValue]())
        var keys: List[String] = ["k1", "k2"]
        var values = List[SchemaValue]()
        values.append(_estimator_of(kernel))
        values.append(_estimator_of(kernel))
        both = member_state_new_named(schema_find(String("Sum")), keys, values)
        var entry = member_state_find(both)
        var alone = meta_state_bytes(entry[].plan, entry[].record, entry[].state, _ABI)
        back = _restore_owned(alone)
        require(_value_of(back, String("k1")).handles[0] != _value_of(back, String("k2")).handles[0],
                "a copy's operands are one state")
        _drop(back)
        back = 0
        var blob = meta_state_bytes(entry[].plan, entry[].record, entry[].state, _ABI, True)
        back = _restore_owned(blob)
        var first = Int(_value_of(back, String("k1")).handles[0])
        require(first > 0 and first == Int(_value_of(back, String("k2")).handles[0]),
                "the loaded Sum's operands are two states")
        require(member_state_find(first)[].holders > 0, "nothing holds the shared kernel")
        _drop(back)
        back = 0
        var live = True
        try:
            _ = member_state_find(first)
        except:
            live = False
        require(not live, "the shared kernel outlives the Sum that owned it")
    finally:
        _drop(back)
        _drop(both)
        _drop(kernel)


def test_a_shared_kernel_is_written_for_both_holders() raises:
    """One RBF given to two GaussianProcessRegressors of a VotingRegressor, loaded: kernel__length_scale set to 2 on the
    first changes the words the second is fitted with too (core/member_state_ops.mojo `member_state_shared_written`; the
    member case w776_shared_kernel_stays_shared predicts with them)."""
    var kernel = 0
    var a = 0
    var b = 0
    var voting = 0
    var back = 0
    try:
        kernel = member_state_new_named(schema_find(String("RBF")), List[String](), List[SchemaValue]())
        var one: List[String] = ["kernel"]
        var given = List[SchemaValue]()
        given.append(_estimator_of(kernel))
        a = member_state_new_named(schema_find(String("GaussianProcessRegressor")), one, given)
        b = member_state_new_named(schema_find(String("GaussianProcessRegressor")), one, given)
        var names: List[String] = ["a", "b"]
        var handles: List[Int64] = [Int64(a), Int64(b)]
        var pair = SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST, handles^, names^)
        pair.nested.append(member_state_nested_of(Int64(a)))
        pair.nested.append(member_state_nested_of(Int64(b)))
        var keys: List[String] = ["estimators"]
        var values = List[SchemaValue]()
        values.append(pair^)
        voting = member_state_new_named(schema_find(String("VotingRegressor")), keys, values)
        var entry = member_state_find(voting)
        back = _restore_owned(meta_state_bytes(entry[].plan, entry[].record, entry[].state, _ABI, True))
        var members = _value_of(back, String("estimators"))
        var first = member_state_find(Int(members.handles[0]))
        var second = member_state_find(Int(members.handles[1]))
        var before = second[].record.words.copy()
        var path: List[String] = ["kernel__length_scale"]
        var two = List[SchemaValue]()
        two.append(SchemaValue(SCHEMA_VALUE_FLOAT, 2.0, Int64(0), String("")))
        member_state_own_written(first, path)
        member_host_set_params(first[].plan, first[].state, first[].record, path, two)
        member_state_shared_written(first, path)
        _is(second[].record.words, first[].record.words, "the second regressor's words")
        var moved = False
        for k in range(len(before)):
            moved = moved or second[].record.words[k] != before[k]
        require(moved, "the second regressor kept the length scale 1")
    finally:
        _drop(back)
        _drop(voting)
        _drop(b)
        _drop(a)
        _drop(kernel)


def _count_of(blob: List[UInt8], text: String) -> Int:
    """How many times `text` stands in the blob's bytes."""
    var want = text.as_bytes()
    var times = 0
    for at in range(len(blob) - len(want) + 1):  # one blob of a few hundred bytes
        var here = True
        for k in range(len(want)):  # small-loop(a class name)
            if blob[at + k] != want[k]:
                here = False
                break
        if here:
            times += 1
    return times


def test_a_clone_leaves_the_shared_kernel_whole() raises:
    """GaussianProcessRegressor(kernel=Sum(k1=K, k2=K)) loaded and cloned: the clone has a Sum of its own at once, so
    kernel__k1__length_scale set to 2 on the loaded one still finds K named twice. The words the regressor is fitted with
    hold the length scale 2 in both places (the member case w784_a_clone_leaves_the_shared_kernel_whole predicts with
    them), and the clone's words are those it was made with."""
    var kernel = 0
    var both = 0
    var gpr = 0
    var back = 0
    var clone = 0
    try:
        kernel = member_state_new_named(schema_find(String("RBF")), List[String](), List[SchemaValue]())
        var operands: List[String] = ["k1", "k2"]
        var pair = List[SchemaValue]()
        pair.append(_estimator_of(kernel))
        pair.append(_estimator_of(kernel))
        both = member_state_new_named(schema_find(String("Sum")), operands, pair)
        var one: List[String] = ["kernel"]
        var given = List[SchemaValue]()
        given.append(_estimator_of(both))
        gpr = member_state_new_named(schema_find(String("GaussianProcessRegressor")), one, given)
        var entry = member_state_find(gpr)
        back = _restore_owned(meta_state_bytes(entry[].plan, entry[].record, entry[].state, _ABI, True))
        var loaded = member_state_find(back)
        var family = 0
        clone = member_state_clone(loaded, family)
        var sum_of_loaded = Int(_value_of(back, String("kernel")).handles[0])
        require(Int(_value_of(clone, String("kernel")).handles[0]) != sum_of_loaded,
                "the clone names the loaded state's Sum")
        var before = member_state_find(clone)[].record.words.copy()
        var path: List[String] = ["kernel__k1__length_scale"]
        var two = List[SchemaValue]()
        two.append(SchemaValue(SCHEMA_VALUE_FLOAT, 2.0, Int64(0), String("")))
        member_state_own_written(loaded, path)
        member_host_set_params(loaded[].plan, loaded[].state, loaded[].record, path, two)
        member_state_shared_written(loaded, path)
        var sum_now = Int(_value_of(back, String("kernel")).handles[0])
        require(_value_of(sum_now, String("k1")).handles[0] == _value_of(sum_now, String("k2")).handles[0],
                "the write made two kernels of one")
        var moved = List[Float64]()  # one word a kernel: its length scale
        for k in range(len(before)):
            if loaded[].record.words[k] != before[k]:
                moved.append(loaded[].record.words[k])
        require(len(moved) == 2, "the new length scale stands in " + String(len(moved)) + " places of the words, not 2")
        require(moved[0] == moved[1], "the two operands have two length scales")
        _is(member_state_find(clone)[].record.words, before, "the clone's words")
    finally:
        _drop(clone)
        _drop(back)
        _drop(gpr)
        _drop(both)
        _drop(kernel)


def test_a_write_two_levels_down_leaves_a_clone() raises:
    """VotingRegressor([('a', GaussianProcessRegressor(kernel=RBF(1)))]) loaded, its member a cloned by itself: the clone
    shares the kernel until one of the two writes to it. a__kernel__length_scale set to 2 through the ensemble gives its
    member a kernel of its own; the clone's kernel keeps 1."""
    var kernel = 0
    var a = 0
    var voting = 0
    var back = 0
    var clone = 0
    try:
        kernel = member_state_new_named(schema_find(String("RBF")), List[String](), List[SchemaValue]())
        var one: List[String] = ["kernel"]
        var given = List[SchemaValue]()
        given.append(_estimator_of(kernel))
        a = member_state_new_named(schema_find(String("GaussianProcessRegressor")), one, given)
        var names: List[String] = ["a"]
        var handles: List[Int64] = [Int64(a)]
        var members = SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST, handles^, names^)
        members.nested.append(member_state_nested_of(Int64(a)))
        var keys: List[String] = ["estimators"]
        var values = List[SchemaValue]()
        values.append(members^)
        voting = member_state_new_named(schema_find(String("VotingRegressor")), keys, values)
        var entry = member_state_find(voting)
        back = _restore_owned(meta_state_bytes(entry[].plan, entry[].record, entry[].state, _ABI, True))
        var loaded = member_state_find(back)
        var member = Int(_value_of(back, String("estimators")).handles[0])
        var family = 0
        clone = member_state_clone(member_state_find(member), family)
        var shared = Int(_value_of(clone, String("kernel")).handles[0])
        require(shared == Int(_value_of(member, String("kernel")).handles[0]), "a clone copied a kernel nothing wrote to")
        var before = member_state_find(shared)[].record.words.copy()
        var path: List[String] = ["a__kernel__length_scale"]
        var two = List[SchemaValue]()
        two.append(SchemaValue(SCHEMA_VALUE_FLOAT, 2.0, Int64(0), String("")))
        member_state_own_written(loaded, path)
        member_host_set_params(loaded[].plan, loaded[].state, loaded[].record, path, two)
        member_state_shared_written(loaded, path)
        member = Int(_value_of(back, String("estimators")).handles[0])
        var written = Int(_value_of(member, String("kernel")).handles[0])
        require(written != shared, "the ensemble's member still names the clone's kernel")
        _is(member_state_find(shared)[].record.words, before, "the clone's kernel")
        var moved = 0
        for k in range(len(before)):
            moved += 1 if member_state_find(written)[].record.words[k] != before[k] else 0
        require(moved == 1, "the member's kernel differs from the clone's in " + String(moved) + " words, not in its length")
    finally:
        _drop(clone)
        _drop(back)
        _drop(voting)
        _drop(a)
        _drop(kernel)


def test_a_kernel_set_by_itself_reaches_its_holder() raises:
    """GaussianProcessRegressor(kernel=K), K one RBF(1), cloned; K's own set_params(length_scale=2) changes the words the
    regressor is fitted with, by its length alone, and leaves the clone's (the member cases of member_cases_w824.json
    predict with them)."""
    var kernel = 0
    var gpr = 0
    var clone = 0
    try:
        kernel = member_state_new_named(schema_find(String("RBF")), List[String](), List[SchemaValue]())
        var one: List[String] = ["kernel"]
        var given = List[SchemaValue]()
        given.append(_estimator_of(kernel))
        gpr = member_state_new_named(schema_find(String("GaussianProcessRegressor")), one, given)
        var family = 0
        clone = member_state_clone(member_state_find(gpr), family)
        var before = member_state_find(gpr)[].record.words.copy()
        var entry = member_state_find(kernel)
        var length: List[String] = ["length_scale"]
        var two = List[SchemaValue]()
        two.append(SchemaValue(SCHEMA_VALUE_FLOAT, 2.0, Int64(0), String("")))
        member_state_write_reaches(entry, length)
        member_state_own_written(entry, length)
        member_host_set_params(entry[].plan, entry[].state, entry[].record, length, two)
        member_state_shared_written(entry, length)
        var after = member_state_find(gpr)[].record.words.copy()
        require(len(after) == len(before), "the regressor's words changed in number")
        var moved = 0
        for k in range(len(before)):
            moved += 1 if after[k] != before[k] else 0
        require(moved == 1, "the regressor's words changed in " + String(moved) + " places, not in its kernel's length")
        _is(member_state_find(clone)[].record.words, before, "the clone's words")
        require(Int(_value_of(clone, String("kernel")).handles[0]) != kernel, "the clone names the regressor's kernel")
    finally:
        _drop(clone)
        _drop(gpr)
        _drop(kernel)


def test_a_model_file_keeps_its_stream() raises:
    """KMeans(n_clusters=1, init='random', n_init=1, random_state=RandomStream()) fitted once on the rows 0 and 2: the fit
    drew one seed, so its stream stands at call 1. The model file gives the loaded estimator a stream of its own at call 1
    (the member case w784_model_file_keeps_its_stream fits it again)."""
    var stream = 0
    var km = 0
    var back = 0
    var x: List[Float32] = [0.0, 2.0]
    try:
        stream = member_state_new_named(schema_find(String("RandomStream")), List[String](), List[SchemaValue]())
        var keys: List[String] = ["n_clusters", "init", "n_init", "random_state"]
        var values = List[SchemaValue]()
        values.append(_whole(1))
        values.append(_words(String("random")))
        values.append(_whole(1))
        values.append(seed_value_of(stream))
        km = member_state_new_named(schema_find(String("KMeans")), keys, values)
        var entry = member_state_find(km)
        var fit = MemberCall(entry[].plan.route, entry[].state)
        fit.x = MemberMatrix(Int(x.unsafe_ptr()), 2, 1, MEMBER_F32)
        member_state_fit(entry, fit, 0, 2, 1, List[String](), List[SchemaValue]())
        _ = len(x)
        var file = meta_model_file_bytes(entry[].plan, entry[].record, entry[].state)
        var made = meta_model_load(Int(file.unsafe_ptr()), len(file), ARCHIVE_DEVICE_DEFAULT)
        _ = len(file)  # read in place by the load above
        back = member_state_mint_made(made^)
        var seed = _value_of(back, String("random_state"))
        require(len(seed.handles) == 1 and Int(seed.handles[0]) != stream, "the loaded KMeans has no stream of its own")
        var count = 0
        require(_part(Int(seed.handles[0]), 0, count)[3] == 1.0, "the loaded stream is at call "
                + String(_part(Int(seed.handles[0]), 0, count)[3]) + ", not 1")
    finally:
        _drop(back)
        _drop(km)
        _drop(stream)


def test_a_fitted_copy_owns_its_kernel() raises:
    """The copy a clone or a write takes of a FITTED GaussianProcessRegressor that owns its kernel names a kernel of its own,
    held by it: it lives on when the source and its kernel are freed, and goes with the copy."""
    var kernel = 0
    var gpr = 0
    var copy = 0
    var x: List[Float32] = [0.0]
    var y: List[Float32] = [2.0]
    try:
        kernel = member_state_new_named(schema_find(String("RBF")), List[String](), List[SchemaValue]())
        var keys: List[String] = ["kernel", "alpha", "optimizer"]
        var values = List[SchemaValue]()
        values.append(_estimator_of(kernel))
        values.append(SchemaValue(SCHEMA_VALUE_FLOAT, 1.0, Int64(0), String("")))
        values.append(_words(String("none")))
        gpr = member_state_new_named(schema_find(String("GaussianProcessRegressor")), keys, values)
        member_state_keep_owned(gpr, kernel)
        var entry = member_state_find(gpr)
        var fit = MemberCall(entry[].plan.route, entry[].state)
        fit.x = MemberMatrix(Int(x.unsafe_ptr()), 1, 1, MEMBER_F32)
        fit.y = MemberMatrix(Int(y.unsafe_ptr()), 1, 1, MEMBER_F32)
        member_state_fit(entry, fit, 0, 1, 1, List[String](), List[SchemaValue]())
        _ = len(x)
        _ = len(y)
        copy = _written_copy(gpr)
        require(copy > 0 and member_state_find(copy)[].record.fitted, "the fitted regressor was not copied with its fit")
        var own = Int(_value_of(copy, String("kernel")).handles[0])
        require(own != kernel, "the copy names its source's kernel")
        _drop(gpr)
        gpr = 0
        kernel = 0  # (owned: freed with the regressor)
        require(member_state_find(own)[].holders == 1, "the copy does not hold its kernel")
        _drop(copy)
        copy = 0
        var live = True
        try:
            _ = member_state_find(own)
        except:
            live = False
        require(not live, "the kernel outlives the copy that owned it")
    finally:
        _drop(copy)
        _drop(gpr)
        _drop(kernel)


def test_a_state_no_fit_made_is_not_copied_by_its_settings() raises:
    """A Conv2d's settings are not the whole of it (its weights): no copy is made of one, so a clone goes on naming it."""
    var conv = 0
    try:
        var keys: List[String] = ["in_channels", "out_channels", "kernel_size"]
        var values = List[SchemaValue]()
        for _ in range(3):
            values.append(_whole(1))
        conv = member_state_new_named(schema_find(String("Conv2d")), keys, values)
        require(_written_copy(conv) == 0, "a Conv2d was copied by its settings")
    finally:
        _drop(conv)


def test_a_nested_state_is_saved_as_it_waits() raises:
    """A member of a VotingRegressor with a replacement waiting on it (a set_params its fit could not take: here alpha 3 for
    2, given by hand) is saved with alpha 3, what its get_params answers, not with the 2 it was made with."""
    var ridge = 0
    var voting = 0
    var back = 0
    try:
        var one: List[String] = ["alpha"]
        var alpha = List[SchemaValue]()
        alpha.append(SchemaValue(SCHEMA_VALUE_FLOAT, 2.0, Int64(0), String("")))
        ridge = member_state_new_named(schema_find(String("Ridge")), one, alpha)
        var names: List[String] = ["r"]
        var handles: List[Int64] = [Int64(ridge)]
        var members = SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST, handles^, names^)
        members.nested.append(member_state_nested_of(Int64(ridge)))
        var keys: List[String] = ["estimators"]
        var values = List[SchemaValue]()
        values.append(members^)
        voting = member_state_new_named(schema_find(String("VotingRegressor")), keys, values)
        alpha[0] = SchemaValue(SCHEMA_VALUE_FLOAT, 3.0, Int64(0), String(""))
        member_state_find(ridge)[].record.pending = member_state_new_named(schema_find(String("Ridge")), one, alpha)
        var entry = member_state_find(voting)
        back = _restore_owned(meta_state_bytes(entry[].plan, entry[].record, entry[].state, _ABI, True))
        var member = Int(_value_of(back, String("estimators")).handles[0])
        var kept = _value_of(member, String("alpha")).number
        require(kept == 3.0, "the loaded member has alpha " + String(kept) + ", not 3")
    finally:
        _drop(back)
        _drop(voting)
        _drop(ridge)


def test_a_prefit_estimator_is_saved_with_what_waits() raises:
    """A KernelRidge fitted with the linear kernel, held prefit by a SplitConformalRegressor, then given kernel 'rbf', which
    its fit cannot take: through a blob the loaded estimator is fitted, its live settings are the fit's, and 'rbf' waits on
    it (the member case w784_a_prefit_estimator_is_saved_with_what_waits predicts and fits with both)."""
    var ridge = 0
    var conformal = 0
    var back = 0
    var x: List[Float32] = [1.0, 0.0, 0.0, 1.0]
    var y: List[Float32] = [2.0, 4.0]
    try:
        var one: List[String] = ["kernel"]
        var kernel = List[SchemaValue]()
        kernel.append(_words(String("linear")))
        ridge = member_state_new_named(schema_find(String("KernelRidge")), one, kernel)
        var entry = member_state_find(ridge)
        var fit = MemberCall(entry[].plan.route, entry[].state)
        fit.x = MemberMatrix(Int(x.unsafe_ptr()), 2, 2, MEMBER_F32)
        fit.y = MemberMatrix(Int(y.unsafe_ptr()), 2, 1, MEMBER_F32)
        member_state_fit(entry, fit, 0, 2, 2, List[String](), List[SchemaValue]())
        _ = len(x)
        _ = len(y)
        var keys: List[String] = ["estimator", "prefit"]
        var values = List[SchemaValue]()
        values.append(_estimator_of(ridge))
        values.append(archive_value_bool(True))
        conformal = member_state_new_named(schema_find(String("SplitConformalRegressor")), keys, values)
        kernel[0] = _words(String("rbf"))
        member_host_set_params(entry[].plan, entry[].state, entry[].record, one, kernel)
        require(entry[].record.pending != 0, "the rbf kernel took a linear kernel's fit")
        var holder = member_state_find(conformal)
        back = _restore_owned(meta_state_bytes(holder[].plan, holder[].record, holder[].state, _ABI, True))
        var loaded = member_state_find(Int(_value_of(back, String("estimator")).handles[0]))
        require(loaded[].record.fitted, "the loaded estimator has no fit")
        require(loaded[].record.pending != 0, "nothing waits on the loaded estimator")
        require(_value_of(loaded[].record.pending, String("kernel")).text == "rbf", "the waiting kernel is not rbf")
        require(_value_of(loaded[].handle, String("kernel")).text == "linear", "the fit's kernel is not linear")
    finally:
        _drop(back)
        _drop(conformal)
        _drop(ridge)


def test_saved_batch_source_keeps_its_batch() raises:
    """A BatchSource of batches of one over the core verify's light shards (four records), one batch into its epoch: a blob
    brings it back there, and a damaged one is refused."""
    var source = 0
    var back = 0
    try:
        var keys: List[String] = ["path", "batch_size"]
        var values = List[SchemaValue]()
        values.append(_words(batch_source_light_write(String("core_state_check"), False)))
        values.append(_whole(1))
        source = member_state_new_named(schema_find(String("BatchSource")), keys, values)
        var words = walk_take_i64(_seen(source, 0), "BatchSource", "words")
        require(len(words) == 3 and words[2] == 0, "a new BatchSource is not at its first batch")
        words[2] = 1
        _import_part(source, MEMBER_BLOCK_SAVED, words, True)
        back = _through_a_blob(source)
        _damage_is_refused(source)
        var count = 0
        require(_part(back, 0, count)[2] == 1.0, "the loaded source is at batch " + String(_part(back, 0, count)[2])
                + ", not 1")
    finally:
        _drop(back)
        _drop(source)


def test_a_clone_keeps_a_frozen_fit() raises:
    """scikit-learn's clone of a FrozenEstimator is that object, so the clone of a fitted one is fitted, and so is the
    FrozenEstimator below the clone of a BaggingRegressor over it (the member cases w931a_frozen_clone_keeps_the_fit and
    w931a_clone_of_a_voting_over_a_frozen predict with them)."""
    var line = 0
    var frozen = 0
    var bag = 0
    var twin = 0
    var above = 0
    var x: List[Float32] = [0.0, 1.0, 2.0]
    var y: List[Float32] = [1.0, 3.0, 5.0]
    try:
        line = member_state_new_named(schema_find(String("LinearRegression")), List[String](), List[SchemaValue]())
        var entry = member_state_find(line)
        var fit = MemberCall(entry[].plan.route, entry[].state)
        fit.x = MemberMatrix(Int(x.unsafe_ptr()), 3, 1, MEMBER_F32)
        fit.y = MemberMatrix(Int(y.unsafe_ptr()), 3, 1, MEMBER_F32)
        member_state_fit(entry, fit, 0, 3, 1, List[String](), List[SchemaValue]())
        _ = len(x)
        _ = len(y)
        var keys: List[String] = ["estimator"]
        var given = List[SchemaValue]()
        given.append(_estimator_of(line))
        frozen = member_state_new_named(schema_find(String("FrozenEstimator")), keys, given)
        require(member_state_find(frozen)[].record.fitted, "the FrozenEstimator of a fitted estimator is not fitted")
        var family = 0
        twin = member_state_clone(member_state_find(frozen), family)
        require(member_state_find(twin)[].record.fitted, "the clone of a FrozenEstimator lost its fit")
        var over = List[SchemaValue]()
        over.append(_estimator_of(frozen))
        bag = member_state_new_named(schema_find(String("BaggingRegressor")), keys, over)
        above = member_state_clone(member_state_find(bag), family)
        var below = Int(_value_of(above, String("estimator")).handles[0])
        require(below != frozen, "the clone names the cloned state's FrozenEstimator")
        require(member_state_find_held(below)[].record.fitted, "the FrozenEstimator below a clone lost its fit")
    finally:
        _drop(above)
        _drop(twin)
        _drop(bag)
        _drop(frozen)
        _drop(line)


def test_a_loaded_prefit_selector_keeps_its_fit() raises:
    """SelectFromModel(the line 3 a + b, fitted, prefit=True) through a blob, then set_params(threshold=0.5): the
    importances 3 and 1 both reach 0.5, so the rows (5, 7) and (8, 9) stand whole. The shape beside the selection is the
    line's: 2 features, 1 output, no class (the member case w931a_loaded_prefit_selector_reads_its_threshold refits it)."""
    var line = 0
    var selector = 0
    var back = 0
    var x: List[Float32] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    var y: List[Float32] = [0.0, 3.0, 1.0, 4.0]
    var rows: List[Float32] = [5.0, 7.0, 8.0, 9.0]
    var kept: List[Float32] = [0.0, 0.0, 0.0, 0.0]
    try:
        line = member_state_new_named(schema_find(String("LinearRegression")), List[String](), List[SchemaValue]())
        var entry = member_state_find(line)
        var fit = MemberCall(entry[].plan.route, entry[].state)
        fit.x = MemberMatrix(Int(x.unsafe_ptr()), 4, 2, MEMBER_F32)
        fit.y = MemberMatrix(Int(y.unsafe_ptr()), 4, 1, MEMBER_F32)
        member_state_fit(entry, fit, 0, 4, 2, List[String](), List[SchemaValue]())
        _ = len(x)
        _ = len(y)
        var keys: List[String] = ["estimator", "prefit"]
        var given = List[SchemaValue]()
        given.append(_estimator_of(line))
        given.append(archive_value_bool(True))
        selector = member_state_new_named(schema_find(String("SelectFromModel")), keys, given)
        var made = member_state_find(selector)
        var shape = made[].record.fitted_shape.copy()
        require(len(shape) == 3 and shape[0] == 2 and shape[1] == 1 and shape[2] == 0,
                "the selector's shape is not its estimator's")
        back = _restore_owned(meta_state_bytes(made[].plan, made[].record, made[].state, _ABI, True))
        var loaded = member_state_find(back)
        var name: List[String] = ["threshold"]
        var half = List[SchemaValue]()
        half.append(SchemaValue(SCHEMA_VALUE_FLOAT, 0.5, Int64(0), String("")))
        member_host_set_params(loaded[].plan, loaded[].state, loaded[].record, name, half)
        require(loaded[].record.fitted, "set_params of a loaded prefit selector lost its fit")
        var call = member_call_of(loaded[].plan, loaded[].state)
        call.x = MemberMatrix(Int(rows.unsafe_ptr()), 2, 2, MEMBER_F32)
        call.dst = MemberMatrix(Int(kept.unsafe_ptr()), 2, 2, MEMBER_F32)
        _ = member_call(loaded[].plan.member, MEMBER_OP_TRANSFORM, call)
        for i in range(4):  # small-loop(two rows of two columns)
            require(kept[i] == rows[i], "the threshold 0.5 does not keep both columns")
    finally:
        _drop(back)
        _drop(selector)
        _drop(line)


def test_a_frozen_classifier_takes_its_class_count() raises:
    """FrozenEstimator(LinearSVC fitted on the codes 0, 0, 1, 1): one feature, two classes. The import of the copy needs the
    class count, which no plan of a state made by name holds (the verify test identity.w934a.frozen-linear-svc asks it)."""
    var svc = 0
    var frozen = 0
    var x: List[Float32] = [-2.0, -1.0, 1.0, 2.0]
    var y: List[Int32] = [0, 0, 1, 1]
    try:
        svc = member_state_new_named(schema_find(String("LinearSVC")), List[String](), List[SchemaValue]())
        var entry = member_state_find(svc)
        var fit = MemberCall(entry[].plan.route, entry[].state)
        fit.x = MemberMatrix(Int(x.unsafe_ptr()), 4, 1, MEMBER_F32)
        fit.y = MemberMatrix(Int(y.unsafe_ptr()), 4, 1, MEMBER_I32)
        fit.classes = 2
        member_state_fit(entry, fit, 0, 4, 1, List[String](), List[SchemaValue]())
        _ = len(x)
        _ = len(y)
        var keys: List[String] = ["estimator"]
        var given = List[SchemaValue]()
        given.append(_estimator_of(svc))
        frozen = member_state_new_named(schema_find(String("FrozenEstimator")), keys, given)
        var made = member_state_find(frozen)
        require(made[].record.fitted, "the FrozenEstimator of a fitted LinearSVC is not fitted")
        var shape = made[].record.fitted_shape.copy()
        require(len(shape) == 3 and shape[0] == 1 and shape[2] == 2, "its shape is not one feature and two classes")
    finally:
        _drop(frozen)
        _drop(svc)


def test_a_fingerprint_fit_is_copied_with_its_rows() raises:
    """An SVC fitted with kernel='tanimoto' reads its fingerprint rows, which a copy of its state holds (lane w1087): a
    FrozenEstimator over it is fitted, and a set_params of it keeps the fit, with nothing waiting for the next one."""
    var svc = 0
    var x: List[UInt8] = [11, 64, 0, 0, 11, 64, 7, 33, 255, 1, 12, 66]
    var y: List[Int32] = [0, 1, 0, 1, 0, 1]
    try:
        var kernel: List[String] = ["kernel"]
        var tanimoto = List[SchemaValue]()
        tanimoto.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, Int64(0), String("tanimoto")))
        svc = member_state_new_named(schema_find(String("SVC")), kernel, tanimoto)
        var entry = member_state_find(svc)
        var fit = MemberCall(entry[].plan.route, entry[].state)
        fit.x = MemberMatrix(Int(x.unsafe_ptr()), 6, 2, MEMBER_U8)
        fit.y = MemberMatrix(Int(y.unsafe_ptr()), 6, 1, MEMBER_I32)
        fit.classes = 2
        member_state_fit(entry, fit, 0, 6, 2, List[String](), List[SchemaValue]())
        _ = len(x)
        _ = len(y)
        var keys: List[String] = ["estimator"]
        var given = List[SchemaValue]()
        given.append(_estimator_of(svc))
        var frozen = member_state_new_named(schema_find(String("FrozenEstimator")), keys, given)
        var copied = member_state_find(frozen)[].record.fitted
        _drop(frozen)
        require(copied, "the FrozenEstimator of a fitted fingerprint SVC is not fitted")
        var name: List[String] = ["C"]
        var two = List[SchemaValue]()
        two.append(SchemaValue(SCHEMA_VALUE_FLOAT, 2.0, Int64(0), String("")))
        member_host_set_params(entry[].plan, entry[].state, entry[].record, name, two)
        require(entry[].record.pending == 0 and entry[].record.fitted,
                "the new C did not take the fit with it: '" + entry[].record.pending_text + "'")
    finally:
        _drop(svc)


def test_a_copy_that_is_refused_is_refused_in_the_users_words() raises:
    """core/state_copy_words.mojo `state_copy_refusal`, what a meta-estimator says when a member does not take the blocks of
    the fitted state it copies: both classes are named with the reason and what to do, and no word of the internal member
    interface; a refusal that is in the user's words already is raised as it is."""
    var said = state_copy_refusal(String("FrozenEstimator"), String("KMeans"),
        String("mojolearn: internal error (please report it): a fitted KMeans state needs its centers and scalars blocks"))
    require(said == "NotImplementedError: mojolearn: FrozenEstimator copies the fitted KMeans it is given, and this KMeans "
            + "cannot be copied with its fit: a fitted KMeans state needs its centers and scalars blocks; use the fitted "
            + "KMeans itself, or give one fitted with other parameters", "a refused copy: '" + said + "'")
    var own = String("ValueError: n_clusters must be positive")
    require(state_copy_refusal(String("FrozenEstimator"), String("KMeans"), own) == own,
            "a refusal in the user's words was changed")


def test_a_damaged_model_file_is_refused_as_the_file() raises:
    """core/state_copy_words.mojo `state_load_refusal`, what a load says when a member does not take a file's arrays: the
    file is named as damaged or of another version, with the reason, and not as an error of the library; a refusal that is
    in the user's words already is raised as it is."""
    var said = state_load_refusal(String("KMeans"),
        String("ValueError: mojolearn core C API: mojolearn_member_*: a KMeans member has no fitted block 7"))
    require(said == "ValueError: mojolearn: the saved KMeans cannot be loaded: the file is damaged, or was saved by another "
            + "version of Mojolearn (a KMeans has no fitted block 7)", "a damaged file: '" + said + "'")
    var own = String("ValueError: mojolearn: the model bytes are malformed: block form 9")
    require(state_load_refusal(String("KMeans"), own) == own, "a refusal in the user's words was changed")


def _raw_refusal(family: Int, words: List[Float64]) raises -> String:
    """What mojolearn_member_new's body says to these construction words; "" when it makes the state (freed)."""
    var said = String("")
    try:
        _drop(member_state_new(family, Int(words.unsafe_ptr()), len(words), DEVICE_INSTALL))
    except error:
        said = String(error)
    _ = len(words)  # read through its address above
    return said^


def test_a_direct_caller_is_told_what_the_argument_should_be() raises:
    """The words, blocks and block numbers a caller of the C functions mojolearn_member_* gives a member: each refusal is
    a ValueError that says what the argument should be, never an error of the library to report. By hand: KMeans takes
    eight words (seven given), a scaler's kinds are 0 and 1 (9 given), the KMeans scalars are four words (three given),
    7 names no block, and a state of centers and scalars walks three blocks (centers, scalars, labels), so 9 is none."""
    var head = String("ValueError: mojolearn core C API: mojolearn_member_*: ")
    var seven: List[Float64] = [1.0, 0.0, 1.0, 300.0, 1e-4, 0.0, 0.0]
    var said = _raw_refusal(MEMBER_FAMILY_KMEANS, seven)
    require(said.startswith(head + "a KMeans member takes eight parameters (n_clusters, init"), "seven words: '" + said + "'")
    var kind: List[Float64] = [9.0, 1.0, 1.0, 0.0, 1.0, 0.0]
    said = _raw_refusal(MEMBER_FAMILY_SCALER, kind)
    require(said == head + "unknown scaler member kind", "kind 9: '" + said + "'")
    var eight: List[Float64] = [1.0, 0.0, 1.0, 300.0, 1e-4, 0.0, 0.0, 2.0]
    var state = member_state_new(MEMBER_FAMILY_KMEANS, Int(eight.unsafe_ptr()), 8, DEVICE_INSTALL)
    _ = len(eight)  # read through its address above
    try:
        var centers: List[Float32] = [0.5, 2.0]
        var three: List[Float64] = [0.0, 1.0, 1.0]
        var four: List[Float64] = [0.0, 1.0, 1.0, 1.0]
        said = String("")
        try:
            _import_part(state, MEMBER_BLOCK_SCALARS, three, False)
        except error:
            said = String(error)
        require(said.startswith(head + "the KMeans scalars block is four host float64 words"), "three scalars: '" + said + "'")
        said = String("")
        try:
            _import_part(state, 7, centers, False)
        except error:
            said = String(error)
        require(said == head + "a KMeans member has no fitted block 7", "block 7: '" + said + "'")
        _import_part(state, MEMBER_BLOCK_FAMILY, centers, False)
        _import_part(state, MEMBER_BLOCK_SCALARS, four, True)
        said = String("")
        try:
            var entry = member_state_find(state)
            var ask = member_call_of(entry[].plan, entry[].state)
            ask.block = 9
            ask.flags = MEMBER_BLOCK_BY_INDEX
            _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, ask)
        except error:
            said = String(error)
        require(said == head + "a KMeans member has 3 fitted blocks", "block number 9: '" + said + "'")
    finally:
        _drop(state)


def test_an_unkept_attribute_is_refused_by_its_name() raises:
    """core/state_copy_words.mojo `state_attribute_refusal`: a member that has no array for a fitted attribute is Python's
    AttributeError by the attribute's name, with no block number in it; a refusal in the user's words and an error of
    the library are raised as they are."""
    var said = state_attribute_refusal(String("KMeans"), String("inertia_"),
        String("ValueError: mojolearn core C API: mojolearn_member_*: a KMeans member has no fitted block 7"))
    require(said == "AttributeError: 'KMeans' object has no attribute 'inertia_': this fit does not keep it",
            "an attribute without an array: '" + said + "'")
    var own = String("NotFittedError: This KMeans instance is not fitted yet.")
    require(state_attribute_refusal(String("KMeans"), String("inertia_"), own) == own, "a state without a fit was reworded")
    var bug = String("mojolearn: internal error (please report it): null call address")
    require(state_attribute_refusal(String("KMeans"), String("inertia_"), bug) == bug, "an error of the library was hidden")


def _asked(name: String, operation: Int, flags: Int, block: Int) raises -> String:
    """What a state of the class `name` with no fit answers to a member call of `operation`; "" when it is served."""
    var state = member_state_new_named(schema_find(name), List[String](), List[SchemaValue]())
    var said = String("")
    try:
        var entry = member_state_find(state)
        var ask = member_call_of(entry[].plan, entry[].state)
        ask.flags = flags
        ask.block = block
        _ = member_call(entry[].plan.member, operation, ask)
    except error:
        said = String(error)
    _drop(state)
    return said^


def test_an_unknown_query_and_a_method_before_fit() raises:
    """A query number a member does not have is the argument of a direct caller; the size of get_precision asked before
    the fit is the user's own step, in the words of every method before fit."""
    var said = _asked(String("Cholesky"), MEMBER_OP_PREDICT, MEMBER_FAMILY_QUERY, 99)
    require(said == "ValueError: mojolearn core C API: mojolearn_member_*: a Cholesky member has no query 99",
            "query 99: '" + said + "'")
    said = _asked(String("EmpiricalCovariance"), MEMBER_OP_OUTPUTS, MEMBER_OP_PREDICT, 0)
    require(said == "NotFittedError: This EmpiricalCovariance instance is not fitted yet. Call 'fit' with appropriate "
            + "arguments before using this estimator.", "get_precision before fit: '" + said + "'")


def test_a_fit_refuses_weights_its_method_does_not_take() raises:
    """TotalCountNormalizer.fit takes X alone: a sample_weight handed to it, as an adapter whose fit takes one for every
    class does, is refused in Python's words for an argument the method does not have."""
    var x: List[Float32] = [1.0, 2.0, 3.0, 4.0]
    var w: List[Float32] = [1.0, 2.0]
    var state = member_state_new_named(schema_find(String("TotalCountNormalizer")), List[String](), List[SchemaValue]())
    var said = String("")
    try:
        var entry = member_state_find(state)
        var fit = MemberCall(entry[].plan.route, entry[].state)
        fit.x = MemberMatrix(Int(x.unsafe_ptr()), 2, 2, MEMBER_F32)
        fit.weights = MemberMatrix(Int(w.unsafe_ptr()), 2, 1, MEMBER_F32)
        member_state_fit(entry, fit, 0, 2, 2, List[String](), List[SchemaValue]())
    except error:
        said = String(error)
    _ = len(x)  # read through their addresses above
    _ = len(w)
    _drop(state)
    require(said == "TypeError: TotalCountNormalizer.fit() got an unexpected keyword argument 'sample_weight'",
            "a weighted fit: '" + said + "'")


def test_feature_elimination_refuses_an_eval_set_of_another_width() raises:
    """RFE hands its rounds the kept columns of eval_set's X, so an X of another width than the fit's is refused before
    the first round picks columns out of it: one column given for a fit on three."""
    var x: List[Float32] = [0.0, 1.0, 2.0, 1.0, 0.0, 3.0, 2.0, 1.0, 0.0, 3.0, 0.0, 1.0]
    var y: List[Float32] = [0.0, 1.0, 2.0, 3.0]
    var held_x: List[Float32] = [0.5, 1.5]
    var held_y: List[Float32] = [0.5, 1.5]
    var trees = member_state_new_named(schema_find(String("GradientBoostingRegressor")), List[String](), List[SchemaValue]())
    var state = 0
    var said = String("")
    try:
        var keys: List[String] = ["estimator"]
        var values = List[SchemaValue]()
        values.append(_estimator_of(trees))
        state = member_state_new_named(schema_find(String("RFE")), keys, values)
        var entry = member_state_find(state)
        var fit = MemberCall(entry[].plan.route, entry[].state)
        fit.x = MemberMatrix(Int(x.unsafe_ptr()), 4, 3, MEMBER_F32)
        fit.y = MemberMatrix(Int(y.unsafe_ptr()), 4, 1, MEMBER_F32)
        fit.eval_x = MemberMatrix(Int(held_x.unsafe_ptr()), 2, 1, MEMBER_F32)
        fit.eval_y = MemberMatrix(Int(held_y.unsafe_ptr()), 2, 1, MEMBER_F32)
        member_state_fit(entry, fit, 0, 4, 3, List[String](), List[SchemaValue]())
    except error:
        said = String(error)
    _ = len(x)  # read through their addresses above
    _ = len(y)
    _ = len(held_x)
    _ = len(held_y)
    _drop(state)
    _drop(trees)
    require(said.find("eval_set X has 1 features for a fit on 3") >= 0, "an eval_set of one column: '" + said + "'")


def test_folds_that_hold_no_split_are_refused() raises:
    """A cv given as an empty list of (train, test) pairs has no words: scikit-learn's sentence for a cv without a split."""
    var said = String("")
    try:
        _ = msel_listed_sides_of_words(0, 0)
    except error:
        said = String(error)
    require(said == "ValueError: No fits were performed. Was the CV iterator empty? Were there no candidates?",
            "an empty cv: '" + said + "'")


def test_a_damaged_saved_kernel_is_refused_as_the_file() raises:
    """A Gaussian process file whose kernel words are no kernel's (a ConstantKernel of one node that says it holds one
    length scale: 5 + 4 + 1 = 10 words, 9 in the file): the file is refused as damaged, not the caller's argument."""
    var load = ArchiveLoad(String("GaussianProcessRegressor"))
    load.mode = -1
    load.spec_key = String("kernel")
    load.spec_index = schema_find(String("ConstantKernel"))
    load.spec_words = [2.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    var said = String("")
    try:
        var made = archive_load_state(load^, ARCHIVE_DEVICE_DEFAULT)
        var free = MemberCall(made.plan.route, made.state)
        _ = member_call(made.plan.member, MEMBER_OP_FREE, free)
    except error:
        said = String(error)
    require(said == "ValueError: mojolearn: the saved GaussianProcessRegressor cannot be loaded: the file is damaged, or was "
            + "saved by another version of Mojolearn (a Gp kernel specification's words do not match their counts)",
            "a damaged kernel: '" + said + "'")


def test_a_waiting_state_keeps_one_stream() raises:
    """A ShuffleSplit given a RandomStream, and a replacement waiting on it that names the same stream: the blob holds the
    stream as often as the splitter's alone does, and the loaded splitter has the replacement's n_splits and one stream,
    freed with it."""
    var stream = 0
    var splitter = 0
    var back = 0
    try:
        stream = member_state_new_named(schema_find(String("RandomStream")), List[String](), List[SchemaValue]())
        var keys: List[String] = ["n_splits", "random_state"]
        var values = List[SchemaValue]()
        values.append(_whole(2))
        values.append(seed_value_of(stream))
        splitter = member_state_new_named(schema_find(String("ShuffleSplit")), keys, values)
        var entry = member_state_find(splitter)
        var alone = _count_of(meta_state_bytes(entry[].plan, entry[].record, entry[].state, _ABI, True),
                              String("RandomStream"))
        require(alone > 0, "the splitter's blob holds no stream")
        values[0] = _whole(3)
        entry[].record.pending = member_state_new_named(schema_find(String("ShuffleSplit")), keys, values)
        var blob = meta_state_bytes(entry[].plan, entry[].record, entry[].state, _ABI, True)
        var times = _count_of(blob, String("RandomStream"))
        require(times == alone, "the stream stands " + String(times) + " times in the blob, not " + String(alone))
        back = _restore_owned(blob)
        require(_value_of(back, String("n_splits")).integer == 3, "the waiting n_splits is lost")
        var seed = _value_of(back, String("random_state"))
        require(len(seed.handles) == 1 and Int(seed.handles[0]) != stream, "the loaded splitter has no stream of its own")
        _drop(back)
        back = 0
        var live = True
        try:
            _ = member_state_find(Int(seed.handles[0]))
        except:
            live = False
        require(not live, "the loaded stream outlives the splitter that owned it")
    finally:
        _drop(back)
        _drop(splitter)
        _drop(stream)


# (lane w40-heavy-import, 2026-12-12: test_nesting_fields_list_each_path_once is core_state_nesting_check.mojo, which
# reads result_store only and compiles in seconds, not in this program's whole-member-route closure)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
