# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FOREIGN NESTED META, SAVED, LOADED AND SEARCHED: the parts one library can check (lane meta-rest, wave 6;
core/member_meta_archive.mojo module note THE FOREIGN CHILD, model_selection/meta_admit_search.mojo `_foreign_base`).
Host column, no Python, no second library: what crosses to the other library (its mojolearn_state_save / _load and
mojolearn_model_save / _load, core/column_forward.mojo) is the box run's (RUN OWED in meta-rest-RESULT.md).

1. THE ARCHIVE IS VERSION 7: a settings file starts with the tag and version META_ARCHIVE_VERSION (7) and loads (made by
   name); the same bytes with version 6 or 8 are refused in words naming the version.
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
9. (lane w776) AN EXPLAINER OF A LOADED MODEL frees what its copy of the model owns: the plan store holds as many
   entries after the explainer's free as before its construction (the nested meta-estimator's entry stayed). Fault arm
   faults-w776-explainer-copy-kept (tools/identity_lanes/native_faults.checks).
10. (lane w904a) THE COPIES A NAMES CALL MAKES go with it: get_feature_names_out of a FeatureUnion over a Pipeline leaves
   as many plan store entries and states as before. Fault arm faults-w904a-names-copies-kept.
11. (lane w904a) A MADE STATE THE FULL TABLE REFUSES goes whole, its plan store entry with it
   (core/member_state_drop.mojo `member_state_mint_or_free`). Fault arm faults-w904a-refused-mint-kept.
12. (lane w904a) A VOTER THAT REFUSES ITS CALL is heard in its own words (xtrees/trees_meta_vote_run.mojo
   `vote_member_raise`). Fault arm faults-w904a-voter-refusal-unasked.
13. (lane w969) A MINT GIVEN NO WALK (core/member_state_mint.mojo, the `_plain` forms: the libraries that hold no model file
   code) publishes the walk (core/meta_fitted_copy_late.mojo) itself when nothing did before it: the FIRST test of this file,
   in a process that made no state yet. A LinearRegression's mint publishes nothing; an ImportedTreeModel's, of a family that
   holds states, does: making one calls neither the mint that hands the walk in nor the meta unit, whose HELLO publishes it
   in a split build. Fault arm faults-w969-plain-mint-unpublished. After it, the walk is there at a plain mint of a class of
   each family that holds states (a BaggingRegressor, a SplitConformalRegressor, a KernelExplainer): the meta unit made
   them or their copy of the model, so it is open.
14. (lane w969) A STATE SO MINTED IS COPIED by a member's body (`meta_fitted_copy_late`) with nested states of its own: the
   copy answers after its source was freed.

FAIL-PROOF EDITS (each must make a case fail): leave META_ARCHIVE_VERSION at 6 (case 1); drop the version compare
in `meta_archive_load` (case 1: the version 6 file is not refused); drop the kind word in
`_write_foreign` (case 2: the bytes read one word late); make `_Foreign.own` always False (case 3: refused, no library to
forward to); make `reachable` pass every word (case 4: a forward to a library that is not there, not the words); drop
`single` in `_foreign_held` (case 6: the slot-2 pair of a one-estimator META answers 0); compare H's state handle in
place of its plan entry in `MetaForeignNested.of` (case 7); return the first pair in `_foreign_base` before the slot-0
scan (case 8).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.abi.abi_core import MemberPlan, MemberCall, MemberMatrix
from core.member_dtypes import MEMBER_F32
from core.member_families import MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_EXPLAIN
from core.member_schema import schema_find
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_INT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_ARRAY,
)
from core.member_state_ops import member_state_new_named, member_state_nested_of, member_state_free
from core.member_state_ops import member_state_fit, member_state_mint_made
from core.member_state_table import member_state_find, member_state_mint, MEMBER_STATE_LIBRARY
from core.member_host_params import member_host_class, member_host_estimator_value
from core.meta_words import META_PARAM_COUNT, META_VOTE_CLASSIFIER
from core.member_meta_archive import (
    META_ARCHIVE_VERSION, meta_settings_save, meta_archive_save, meta_archive_load, meta_state_bytes, meta_foreign_named,
    MetaForeignNested, _Writer, _Reader, _Foreign, _write_foreign, _load_foreign_value, _foreign_held, _MARK_FOREIGN,
)
from core.archive_member_common import ARCHIVE_DEVICE_DEFAULT
from core.column_forward import COLUMN_FORWARD_ABI_VERSION
from ensemble.ensemble_member import meta_plan_mint, meta_plan_release, meta_plan_adopt_foreign, _PLANS
from model_selection.meta_admit_search import _foreign_base
# lane w904a: cases 10 to 12
from checks.native_tests.parity_b_common import Kw, pb_new, pb_new0, pb_fit, pb_call_refusal
from core.member_host_params import member_host_named_state
from core.member_state_drop import member_state_mint_or_free
from core.member_state_entry import _TABLE, _CHUNKS, _CHUNK as _TABLE_CHUNK
from ensemble.meta_names_run import meta_names_list
# lane w969: cases 13 and 14
from checks.native_tests.parity_b_common import f64s, pb_call
from core.entry_table import EntryRef
from core.member_late_entry import _late
from core.member_meta_archive import meta_clone
from core.member_schema_cache import schema_estimator_ref
from core.member_state_mint import member_state_mint_from, member_state_output_mint_plain
from core.member_state_ops import member_state_publish_late
from core.meta_fitted_copy_late import META_WALK_COPY_LATE_KEY, meta_fitted_copy_late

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


def _walk_published() raises -> Bool:
    """The walk's late-bound entry (core/meta_fitted_copy_late.mojo) is in this library's slot."""
    var slot = _late()
    for k in range(len(slot[].families)):  # small-loop(the late-bound entries: a few)
        if slot[].families[k] == META_WALK_COPY_LATE_KEY:
            return True
    return False


def test_the_first_plain_mint_of_a_process_publishes_the_walk() raises:
    # case 13. KEEP THIS TEST FIRST: it reads what a process that made no state yet does (a file's tests run in one process,
    # in source order), and every later test publishes the walk before it mints
    require(not _walk_published(), "this test runs first: nothing has published the walk yet")
    var none = List[SchemaValue]()
    var plain = member_state_mint_from(
        member_host_named_state(schema_find(String("LinearRegression")), List[String](), none), Optional[EntryRef](None))
    _free(plain)
    require(not _walk_published(), "a plain mint of a LinearRegression publishes nothing")
    # one tree: x0 < 0.5 adds -0.5, else 0.5
    var text = String('{"learner":{"attributes":{},"feature_names":[],"feature_types":[],"gradient_booster":{"model":{'
        '"gbtree_model_param":{"num_parallel_tree":"1","num_trees":"1"},"iteration_indptr":[0,1],"tree_info":[0],'
        '"trees":[{"base_weights":[0E0,-5E-1,5E-1],"categories":[],"categories_nodes":[],"categories_segments":[],'
        '"categories_sizes":[],"default_left":[1,0,0],"id":0,"left_children":[1,-1,-1],"loss_changes":[1E0,0E0,0E0],'
        '"parents":[2147483647,0,0],"right_children":[2,-1,-1],"split_conditions":[5E-1,-5E-1,5E-1],'
        '"split_indices":[0,0,0],"split_type":[0,0,0],"sum_hessian":[1.2E1,6E0,6E0],"tree_param":{"num_deleted":"0",'
        '"num_feature":"3","num_nodes":"3","size_leaf_vector":"1"}}]},"name":"gbtree"},"learner_model_param":{'
        '"base_score":"5E-1","boost_from_average":"1","num_class":"0","num_feature":"3","num_target":"1"},'
        '"objective":{"name":"reg:squarederror","reg_loss_param":{"scale_pos_weight":"1"}}},"version":[2,1,0]}')
    var kw = Kw()
    kw.put_text(String("model_str"), text)
    member_state_publish_late(MEMBER_FAMILY_EXPLAIN)  # the family's own entry, as a construction by name publishes it
    var named = member_host_named_state(schema_find(String("ImportedTreeModel")), kw.keys, kw.values)
    var before = _walk_published()
    var model = member_state_mint_from(named^, Optional[EntryRef](None))
    var after = _walk_published()
    _free(model)
    require(not before, "making an ImportedTreeModel publishes no walk: its mint is the first to need it")
    require(after, "a plain mint of an ImportedTreeModel publishes the walk")


def test_archive_version() raises:
    # version 7: the file ends with the classes it holds, each with its schema word; no other version is read
    require(META_ARCHIVE_VERSION == 7, "the archive version is 7")
    var bag = _bagging(2)
    try:
        var entry = member_state_find(bag)
        var bytes = meta_settings_save(entry[].plan, entry[].record, entry[].state)
        require(_word_at(bytes, 16) == 7, "the file's version word is 7, got " + String(_word_at(bytes, 16)))
        var made = meta_archive_load(Int(bytes.unsafe_ptr()), len(bytes), ARCHIVE_DEVICE_DEFAULT)
        _ = len(bytes)
        var record = MemberSchemaRecord()
        swap(record, made.record)
        var loaded = member_state_mint(made.plan.copy(), made.state, record^)
        require(member_host_class(member_state_find(loaded)[].record) == "BaggingRegressor",
                "the file loads its class")
        _free(loaded)
        var older = _refused_version(bytes, 6)
        require(older.find("version 6") >= 0, "a version 6 file is refused in words, got: " + older)
        var newer = _refused_version(bytes, 8)
        require(newer.find("version 8") >= 0, "a version 8 file is refused in words, got: " + newer)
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
    plan.params.resize(META_PARAM_COUNT, 0.0)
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


def _plan_entries() raises -> Int:
    """The live entries of the meta-estimators' plan store."""
    var store = _PLANS.get_or_create_ptr()
    return store[].count - len(store[].free)


def test_explainer_frees_what_its_model_copy_owns() raises:
    # case 9: a BaggingRegressor over a BaggingRegressor over LinearRegression, fitted on y = 2 x, saved, loaded, then
    # explained: the explainer's own fitted copy of the loaded model owns a copy of the inner BaggingRegressor
    var before = _plan_entries()
    var made = List[Int]()  # freed in reverse order
    try:
        var inner = _bagging(2)
        made.append(inner)
        var keys: List[String] = [String("estimator"), String("n_estimators")]
        var values = List[SchemaValue]()
        values.append(member_host_estimator_value(inner))
        values.append(SchemaValue(SCHEMA_VALUE_INT, 2.0, Int64(2), String("")))
        var outer = member_state_new_named(schema_find(String("BaggingRegressor")), keys, values)
        made.append(outer)
        var x: List[Float32] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        var y: List[Float32] = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]
        var entry = member_state_find(outer)
        var fit = MemberCall(entry[].plan.route, entry[].state)
        fit.x = MemberMatrix(Int(x.unsafe_ptr()), 8, 1, MEMBER_F32)
        fit.y = MemberMatrix(Int(y.unsafe_ptr()), 8, 1, MEMBER_F32)
        member_state_fit(entry, fit, 0, 8, 1, List[String](), List[SchemaValue]())
        _ = len(x)
        _ = len(y)
        var bytes = meta_archive_save(entry[].plan, entry[].record, entry[].state)
        var loaded = member_state_mint_made(meta_archive_load(Int(bytes.unsafe_ptr()), len(bytes),
                                                              ARCHIVE_DEVICE_DEFAULT))
        _ = len(bytes)
        made.append(loaded)
        var held = _plan_entries()
        var explain_keys: List[String] = [String("model"), String("data")]
        var explain_values = List[SchemaValue]()
        explain_values.append(member_host_estimator_value(loaded))
        var rows = SchemaValue(SCHEMA_VALUE_ARRAY, 0.0, String(""))
        rows.numbers = [0.0, 1.0]
        rows.cols = 1
        explain_values.append(rows^)
        var explainer = member_state_new_named(schema_find(String("KernelExplainer")), explain_keys, explain_values)
        require(_plan_entries() > held, "the explainer's copy of the model has plan store entries of its own")
        _free(explainer)
        require(_plan_entries() == held, "the explainer's free leaves " + String(_plan_entries() - held)
                + " plan store entries of its model copy")
    finally:
        for k in range(len(made) - 1, -1, -1):  # small-loop(the states made above)
            _free(made[k])
    require(_plan_entries() == before, "every plan store entry of the case is released")


def _state_entries() raises -> Int:
    """The live entries of the C state table."""
    var table = _TABLE.get_or_create_ptr()
    return table[].count - len(table[].free)


def test_names_of_a_union_of_pipelines_free_their_copies() raises:
    # case 10: FeatureUnion([("p", Pipeline([("s", StandardScaler())]))]) on two columns names them p__x0 and p__x1. The
    # call copies the fitted Pipeline, a meta-estimator with a plan store entry of its own, and that one's scaler
    var made = List[Int]()  # freed in reverse order
    try:
        var scaler = pb_new0(String("StandardScaler"))
        made.append(scaler)
        var steps = Kw()
        steps.put_estimators(String("steps"), [String("s")], [scaler])
        var pipe = pb_new(String("Pipeline"), steps)
        made.append(pipe)
        var listed = Kw()
        listed.put_estimators(String("transformer_list"), [String("p")], [pipe])
        var union = pb_new(String("FeatureUnion"), listed)
        made.append(union)
        pb_fit(union, [0.0, 1.0, 2.0, 5.0, 4.0, 3.0], 3, 2, List[Float32]())
        var plans = _plan_entries()
        var states = _state_entries()
        var entry = member_state_find(union)
        var names = meta_names_list(entry[].plan, entry[].record, entry[].state, List[String](), False)
        require(len(names) == 2 and names[0] == "p__x0" and names[1] == "p__x1", "the union's names")
        require(_plan_entries() == plans, "the names call leaves " + String(_plan_entries() - plans)
                + " plan store entries of its copies")
        require(_state_entries() == states, "the names call leaves " + String(_state_entries() - states)
                + " states of its copies")
    finally:
        for k in range(len(made) - 1, -1, -1):  # small-loop(the states made above)
            _free(made[k])


def test_a_refused_mint_frees_the_made_state() raises:
    # case 11: a BaggingRegressor made and refused by a full state table: its plan store entry goes with it. The table is
    # made to look full (no free slot, its count at the bound), then put back
    var lr = _lr(List[String](), List[SchemaValue]())
    var keys: List[String] = [String("estimator"), String("n_estimators")]
    var values = List[SchemaValue]()
    values.append(member_host_estimator_value(lr))
    values.append(SchemaValue(SCHEMA_VALUE_INT, 2.0, Int64(2), String("")))
    var plans = _plan_entries()
    var named = member_host_named_state(schema_find(String("BaggingRegressor")), keys, values)
    var held = _plan_entries()
    var record = MemberSchemaRecord()
    swap(record, named.record)
    var table = _TABLE.get_or_create_ptr()
    var count = table[].count
    var slots = List[Int]()
    swap(slots, table[].free)
    table[].count = _CHUNKS * _TABLE_CHUNK
    var words = String("")
    try:
        _ = member_state_mint_or_free(named.plan, named.state, record^)
    except error:
        words = String(error)
    table[].count = count
    swap(slots, table[].free)
    _free(lr)
    require(held > plans, "a BaggingRegressor has a plan store entry of its own")
    require("live member states" in words, "a full table is refused in its words, got: " + words)
    require(_plan_entries() == plans, "the refused mint leaves " + String(_plan_entries() - plans)
            + " plan store entries of the made state")


def test_a_voters_refusal_is_its_own_words() raises:
    # case 12: a vote of an IsotonicRegression(out_of_bounds='raise') fitted on [0, 2] and asked at 5
    var iso_words = Kw()
    iso_words.put_text(String("out_of_bounds"), String("raise"))
    var iso = pb_new(String("IsotonicRegression"), iso_words)
    var vote = 0
    try:
        var listed = Kw()
        listed.put_estimators(String("estimators"), [String("a")], [iso])
        vote = pb_new(String("VotingRegressor"), listed)
        pb_fit(vote, [0.0, 1.0, 2.0], 3, 1, [0.0, 1.0, 2.0])
        var words = pb_call_refusal(vote, String("predict"), [5.0], 1, 1)
        require("interpolation range" in words, "the refused voter's own words, got: " + words)
    finally:
        if vote != 0:
            _free(vote)
        _free(iso)


def _plain_minted(name: String, kw: Kw) raises -> Bool:
    """A state of class `name` made from `kw` and minted by the body the `_plain` forms run (core/member_state_mint.mojo
    `member_state_mint_from` given no walk): whether the walk is published then. The state is freed."""
    var index = schema_find(name)
    member_state_publish_late(schema_estimator_ref(index)[].family)
    var handle = member_state_mint_from(member_host_named_state(index, kw.keys, kw.values), Optional[EntryRef](None))
    var published = _walk_published()
    _free(handle)
    return published


def test_the_walk_is_published_at_a_plain_mint_of_every_family_that_holds_states() raises:
    # case 13: a class of each family that holds states; the BaggingRegressor also as a state output of the `_plain` form
    var made = List[Int]()  # freed in reverse order
    try:
        var lr = pb_new0(String("LinearRegression"))
        made.append(lr)
        pb_fit(lr, [0.0, 1.0, 2.0], 3, 1, [0.0, 2.0, 4.0])
        var held = Kw()
        held.put_estimator(String("estimator"), lr)
        require(_plain_minted(String("BaggingRegressor"), held), "the walk is published at a BaggingRegressor's plain mint")
        require(_plain_minted(String("SplitConformalRegressor"), held),
                "the walk is published at a SplitConformalRegressor's plain mint")
        var explained = Kw()
        explained.put_estimator(String("model"), lr)
        explained.put_array(String("data"), [0.0, 1.0], 1)
        require(_plain_minted(String("KernelExplainer"), explained),
                "the walk is published at a KernelExplainer's plain mint")
        var index = schema_find(String("BaggingRegressor"))
        var named = member_host_named_state(index, held.keys, held.values)
        var output = member_state_output_mint_plain(named.plan.family, named.plan.kind, named.state, index, named.plan,
                                                    List[Int]())
        _free(output)
        _ = len(named.record.keys)  # (the made state may read what its record keeps: alive past its free)
        require(_walk_published(), "the walk is published at a plain state output's mint")
    finally:
        for k in range(len(made) - 1, -1, -1):  # small-loop(the states made above)
            _free(made[k])


def test_a_plainly_minted_state_is_copied_with_its_nested_states() raises:
    # case 14: a BaggingRegressor of two LinearRegressions fitted on y = 2 x (each member the line itself), saved, loaded and
    # minted by the plain form; a copy of it made as a member's body makes one; the source freed. The copy answers 10
    # at x = 5 from nested states of its own
    var made = List[Int]()  # freed in reverse order
    try:
        var lr = pb_new0(String("LinearRegression"))
        made.append(lr)
        var kw = Kw()
        kw.put_estimator(String("estimator"), lr)
        kw.put_int(String("n_estimators"), 2)
        kw.put_bool(String("bootstrap"), False)
        kw.put_int(String("random_state"), 0)
        var bag = pb_new(String("BaggingRegressor"), kw)
        made.append(bag)
        pb_fit(bag, [0.0, 1.0, 2.0, 3.0], 4, 1, [0.0, 2.0, 4.0, 6.0])
        var from_bag = member_state_find(bag)
        var bytes = meta_archive_save(from_bag[].plan, from_bag[].record, from_bag[].state)
        var loaded = meta_archive_load(Int(bytes.unsafe_ptr()), len(bytes), ARCHIVE_DEVICE_DEFAULT)
        _ = len(bytes)
        var source = member_state_mint_from(loaded^, Optional[EntryRef](None))
        made.append(source)
        require(_walk_published(), "the walk is published at a loaded BaggingRegressor's plain mint")
        var src = member_state_find(source)
        var twin = member_state_mint_from(meta_clone(src[].plan, src[].record, src[].state), Optional[EntryRef](None))
        made.append(twin)
        var dst = member_state_find(twin)
        meta_fitted_copy_late(src[].plan, src[].state, dst[].plan, dst[].state)
        dst[].record.fitted_shape = src[].record.fitted_shape.copy()
        dst[].record.fitted = True
        _ = made.pop()  # the source goes first: the copy must not read its nested states
        _ = made.pop()
        made.append(twin)
        _free(source)
        var got = f64s(pb_call(twin, String("predict"), [5.0], 1, 1)[0])
        require(len(got) == 1 and abs(got[0] - 10.0) <= 1e-4, "the copy's prediction at 5 is 10, by y = 2 x")
    finally:
        for k in range(len(made) - 1, -1, -1):  # small-loop(the states made above)
            _free(made[k])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
