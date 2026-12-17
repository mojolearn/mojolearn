# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FOREIGN NESTED META, SAVED, LOADED AND SEARCHED: the parts one library can check (lane meta-rest, wave 6;
core/member_meta_archive.mojo module note THE FOREIGN CHILD, model_selection/meta_admit_search.mojo `_foreign_base`).
Host column, no Python, no second library: what crosses to the other library (its mojolearn_state_save / _load and
mojolearn_model_save / _load, core/column_forward.mojo) is the box run's (RUN OWED in meta-rest-RESULT.md).

1. THE ARCHIVE IS VERSION 3 (a fitted NAMED carries its numeric labels' dtype): a settings file starts with the tag and
   version META_ARCHIVE_VERSION (3); the same bytes with version 2 still load (made by name), with version 1 or 4 are
   refused in words naming the version.
2. A FOREIGN NODE ROUND TRIP: `_write_foreign` writes the marker, the library word, family, kind and the bytes as one
   CHILD; `_Foreign` reads them back in place (the same words, the same bytes).
3. A FOREIGN NODE OF THIS LIBRARY'S OWN WORD loads here (a file a GPU library saved, loaded in the library it named):
   a LinearRegression's state blob in a node, `_load_foreign_value` makes a live LinearRegression state, unfitted.
4. A FOREIGN NODE OF A LIBRARY THIS ONE CANNOT REACH is refused in words naming it (install it beside this library),
   before anything is made.
5. THE SETTINGS MADE BY A LIBRARY (`meta_foreign_named`, own word): a LinearRegression record with fit_intercept False
   is made into a state of that class with that value, unfitted.
6. WHICH NESTED POSITION IS FOREIGN (`_foreign_held`): a pair at the position of a live state of the class asked
   answers it; another position, another class or a state that is not live answers 0; a META holding one nested
   estimator (`single`) takes the pair at any slot.
7. WHICH NESTED PLAN IS FOREIGN (`MetaForeignNested`): over a plan whose entry holds the pair (0, H), a nested plan
   naming H's own plan store entry answers H; any other plan answers 0; a plan of another family reads nothing.
8. THE SEARCH'S FOREIGN BASE (`_foreign_base`): the pair at slot 0 first, else the first pair, else 0.

FAIL-PROOF EDITS (each must make a case fail): leave META_ARCHIVE_VERSION at 2 (case 1); refuse every version but the
current one in `meta_archive_load` (case 1: the version 2 file is refused); drop the kind word in
`_write_foreign` (case 2: the bytes read one word late); make `_Foreign.own` always False (case 3: refused, no library to
forward to); make `reachable` pass every word (case 4: a forward to a library that is not there, not the words); drop
`single` in `_foreign_held` (case 6: the slot-2 pair of a one-estimator META answers 0); compare H's state handle in
place of its plan entry in `MetaForeignNested.of` (case 7); return the first pair in `_foreign_base` before the slot-0
scan (case 8).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_abi import MemberPlan
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.member_schema import schema_find
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_INT, SCHEMA_VALUE_BOOL,
)
from core.member_state_ops import member_state_new_named, member_state_nested_of, member_state_free
from core.member_state_table import member_state_find, member_state_mint, MEMBER_STATE_LIBRARY
from core.member_host_params import member_host_class
from core.meta_words import META_VOTE_CLASSIFIER
from core.member_meta_archive import (
    META_ARCHIVE_VERSION, meta_settings_save, meta_archive_load, meta_state_bytes, meta_foreign_named,
    MetaForeignNested, _Writer, _Reader, _Foreign, _write_foreign, _load_foreign_value, _foreign_held, _MARK_FOREIGN,
)
from core.archive_member_common import ARCHIVE_DEVICE_DEFAULT
from core.column_forward import COLUMN_FORWARD_ABI_VERSION
from ensemble.ensemble_member import meta_plan_mint, meta_plan_release, meta_plan_adopt_foreign
from model_selection.meta_admit_search import _foreign_base

#: A library word no Mojolearn library has (the formula's words are below 16): never reachable, never forwarded to.
comptime _NO_LIBRARY = 999
#: A handle no live state has.
comptime _NOT_LIVE = 777


def _lr(keys: List[String], values: List[SchemaValue]) raises -> Int:
    return member_state_new_named(schema_find(String("LinearRegression")), keys, values)


def _bagging(n: Int) raises -> Int:
    """A BaggingRegressor over a LinearRegression (freed at once: the meta-estimator keeps its own copy)."""
    var lr = _lr(List[String](), List[SchemaValue]())
    var keys: List[String] = [String("estimator"), String("n_estimators")]
    var values = List[SchemaValue]()
    var est = SchemaValue(SCHEMA_VALUE_ESTIMATOR, Float64(lr), Int64(lr), String(""))
    est.handles.append(Int64(lr))
    est.nested.append(member_state_nested_of(Int64(lr)))
    values.append(est^)
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(n), Int64(n), String("")))
    var bag = member_state_new_named(schema_find(String("BaggingRegressor")), keys, values)
    member_state_free(member_state_find(lr)[].family, lr)
    return bag


def _free(handle: Int) raises:
    member_state_free(member_state_find(handle)[].family, handle)


def _word_at(bytes: List[UInt8], at: Int) -> Int:
    var value = UInt64(0)
    for k in range(8):  # small-loop(the 8 bytes of one word)
        value |= UInt64(bytes[at + k]) << UInt64(8 * k)
    return Int(value)


def _lr_settings() raises -> MemberSchemaRecord:
    var record = MemberSchemaRecord()
    record.index = schema_find(String("LinearRegression"))
    record.name = String("LinearRegression")
    record.keys = [String("fit_intercept")]
    record.values = List[SchemaValue]()
    record.values.append(SchemaValue(SCHEMA_VALUE_BOOL, 0.0, String("")))
    return record^


def _value_of(handle: Int, key: String) raises -> SchemaValue:
    var entry = member_state_find(handle)
    for k in range(len(entry[].record.keys)):  # small-loop(the state's named values)
        if entry[].record.keys[k] == key:
            return entry[].record.values[k].copy()
    raise Error("the state holds no value " + key)


def _refused_version(mut bytes: List[UInt8], version: Int) -> String:
    """The words a load of `bytes` with its version word set to `version` (one byte, little-endian) is refused in;
    "" when it loads (the made state is then left to the process: this check does not reach that path)."""
    bytes[16] = UInt8(version)
    var words = String("")
    try:
        var made = meta_archive_load(Int(bytes.unsafe_ptr()), len(bytes), ARCHIVE_DEVICE_DEFAULT)
        _ = made.state
    except error:
        words = String(error)
    _ = len(bytes)
    return words^


def test_archive_is_version_three() raises:
    # version 3: a fitted NAMED carries the dtype of the fit's numeric labels after its LABELS; version 2 files load
    require(META_ARCHIVE_VERSION == 3, "the archive version is 3")
    var bag = _bagging(2)
    try:
        var entry = member_state_find(bag)
        var bytes = meta_settings_save(entry[].plan, entry[].record, entry[].state)
        require(_word_at(bytes, 16) == 3, "the file's version word is 3, got " + String(_word_at(bytes, 16)))
        # a version 2 file (a settings file: no fitted NAMED, the same bytes) still loads: made by name, then freed
        bytes[16] = UInt8(2)
        var made = meta_archive_load(Int(bytes.unsafe_ptr()), len(bytes), ARCHIVE_DEVICE_DEFAULT)
        _ = len(bytes)
        var record = MemberSchemaRecord()
        swap(record, made.record)
        var loaded = member_state_mint(made.plan.copy(), made.state, record^)
        require(member_host_class(member_state_find(loaded)[].record) == "BaggingRegressor",
                "a version 2 file loads its class")
        _free(loaded)
        var one = _refused_version(bytes, 1)
        require(one.find("version 1") >= 0, "a version 1 file is refused in words, got: " + one)
        var four = _refused_version(bytes, 4)
        require(four.find("version 4") >= 0, "a version 4 file is refused in words, got: " + four)
    finally:
        _free(bag)


def test_foreign_node_round_trip() raises:
    var payload: List[UInt8] = [UInt8(7), UInt8(8), UInt8(9)]
    var w = _Writer()
    _write_foreign(w, 5, MEMBER_FAMILY_ENSEMBLE, META_VOTE_CLASSIFIER, payload)
    var r = _Reader(Int(w.bytes.unsafe_ptr()), 0, len(w.bytes))
    require(r.word(String("mark")) == _MARK_FOREIGN, "the FOREIGN marker first")
    var sub = r.child(String("a node"), 1)
    var node = _Foreign(sub)
    require(node.library == 5 and node.family == MEMBER_FAMILY_ENSEMBLE and node.kind == META_VOTE_CLASSIFIER,
            "the node's words")
    require(node.length == 3, "the node's byte count")
    var at = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=node.address)
    require(at[0] == 7 and at[1] == 8 and at[2] == 9, "the node's bytes, read in place")
    require(r.pos == r.end, "the parent moved past the node")
    _ = len(w.bytes)  # read in place above


def test_own_library_node_loads_here() raises:
    var settings = _lr_settings()
    var blob = meta_state_bytes(MemberPlan(), settings, 0, COLUMN_FORWARD_ABI_VERSION)
    var w = _Writer()
    _write_foreign(w, MEMBER_STATE_LIBRARY, -1, 0, blob)  # (a VALUE node's family and kind are not read)
    var r = _Reader(Int(w.bytes.unsafe_ptr()), 0, len(w.bytes))
    _ = r.word(String("mark"))
    var sub = r.child(String("a node"), 1)
    var handle = _load_foreign_value(sub)
    _ = len(w.bytes)
    try:
        var entry = member_state_find(handle)
        require(member_host_class(entry[].record) == "LinearRegression", "made here as its class")
        require(not entry[].record.fitted, "unfitted")
        require(entry[].library == MEMBER_STATE_LIBRARY, "this library's state")
        require(_value_of(handle, String("fit_intercept")).number == 0.0, "its settings")
    finally:
        _free(handle)


def test_unreachable_library_is_refused_in_words() raises:
    var payload: List[UInt8] = [UInt8(0)]
    var w = _Writer()
    _write_foreign(w, _NO_LIBRARY, MEMBER_FAMILY_ENSEMBLE, 0, payload)
    var r = _Reader(Int(w.bytes.unsafe_ptr()), 0, len(w.bytes))
    _ = r.word(String("mark"))
    var sub = r.child(String("a node"), 1)
    var words = String("")
    try:
        _ = _load_foreign_value(sub)
    except error:
        words = String(error)
    _ = len(w.bytes)
    require(words.find("(library word 999)") >= 0 and words.find("library cannot load: install that library of the "
            + "same Mojolearn version beside this one") >= 0, "refused in words naming it, got: " + words)


def test_settings_made_by_a_library() raises:
    var handle = meta_foreign_named(MEMBER_STATE_LIBRARY, _lr_settings())
    try:
        var entry = member_state_find(handle)
        require(member_host_class(entry[].record) == "LinearRegression", "its class")
        require(not entry[].record.fitted, "unfitted")
        require(_value_of(handle, String("fit_intercept")).number == 0.0, "its settings")
    finally:
        _free(handle)


def test_which_nested_position_is_foreign() raises:
    var lr = _lr(List[String](), List[SchemaValue]())
    var index = schema_find(String("LinearRegression"))
    try:
        var pairs: List[Int] = [1, lr]
        require(_foreign_held(pairs, 1, index, False) == lr, "the pair at its position")
        require(_foreign_held(pairs, 0, index, False) == 0, "another position")
        require(_foreign_held(pairs, 1, schema_find(String("BaggingRegressor")), False) == 0, "another class")
        require(_foreign_held(pairs, 0, index, True) == lr, "one nested estimator: any slot")
        var gone: List[Int] = [0, _NOT_LIVE]
        require(_foreign_held(gone, 0, index, False) == 0, "a state that is not live")
    finally:
        _free(lr)


def _meta_plan(entry: Int) -> MemberPlan:
    var plan = MemberPlan()
    plan.family = MEMBER_FAMILY_ENSEMBLE
    plan.kind = META_VOTE_CLASSIFIER
    plan.params = [Float64(META_VOTE_CLASSIFIER), Float64(entry), 0.0, 0.0, 0.0, 0.0]
    return plan^


def test_which_nested_plan_is_foreign() raises:
    var held = _bagging(2)
    var outer = meta_plan_mint(List[MemberPlan](), List[Float64](), List[Int](), List[Int]())
    try:
        var pairs: List[Int] = [0, held]
        meta_plan_adopt_foreign(outer, pairs)
        var foreign = MetaForeignNested(_meta_plan(outer))
        var held_plan = member_state_find(held)[].plan.copy()
        require(foreign.of(held_plan) == held, "a plan naming H's own entry answers H")
        require(foreign.of(_meta_plan(outer)) == 0, "another META plan answers 0")
        var leaf = MemberPlan()
        require(foreign.of(leaf) == 0, "a plan of another family answers 0")
        var none = MetaForeignNested(leaf)
        require(none.of(held_plan) == 0, "a plan of another family holds no pairs")
    finally:
        # the release asks the other library to free H (this library's own state here: not forwarded, left), so H
        # is freed by its own free below
        meta_plan_release(outer)
        _free(held)


def test_search_foreign_base() raises:
    var entry = meta_plan_mint(List[MemberPlan](), List[Float64](), List[Int](), List[Int]())
    var empty = meta_plan_mint(List[MemberPlan](), List[Float64](), List[Int](), List[Int]())
    var later = meta_plan_mint(List[MemberPlan](), List[Float64](), List[Int](), List[Int]())
    try:
        var pairs: List[Int] = [1, 11, 0, 22]
        meta_plan_adopt_foreign(entry, pairs)
        require(_foreign_base(_meta_plan(entry)) == 22, "the pair at slot 0 first")
        var other: List[Int] = [2, 33, 3, 44]
        meta_plan_adopt_foreign(later, other)
        require(_foreign_base(_meta_plan(later)) == 33, "else the first pair")
        require(_foreign_base(_meta_plan(empty)) == 0, "none: 0")
        require(_foreign_base(MemberPlan()) == 0, "a plan of another family: 0")
    finally:
        meta_plan_release(entry)  # its made-up pairs are not live states: skipped
        meta_plan_release(empty)
        meta_plan_release(later)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
