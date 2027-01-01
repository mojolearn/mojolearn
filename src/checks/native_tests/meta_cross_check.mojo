# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NESTED META OF THE OTHER LIBRARY, the parts one library can check (lane meta-cross, wave 6; ensemble/meta_admit.mojo
module note THE NESTED META OF THE OTHER LIBRARY). Host column, no Python, no second library: what crosses to the other
library (its mojolearn_estimator_clone and mojolearn_member_free, core/column_forward.mojo) is the box run's (RUN OWED in
meta-cross-RESULT.md: a GPU Pipeline holding a Pipeline made with device='cpu', fit + predict equal to the CPU-only run).

1. THE PLAN STORE SKIPS A FOREIGN ENTRY GIVEN A MARKED HANDLE: an entry with two nested META plans, the second marked
   foreign (`meta_plan_adopt_foreign`, pair (1, H)): `_plan_nested_meta` walks only the first, `meta_plan_foreign`
   answers (1, H); its clone asks the other library for H (here no live state: refused, nothing minted kept); its
   release never raises and the entry is gone.
2. AN ENTRY ANOTHER LIBRARY MINTED IS NEVER COPIED HERE: `meta_plan_clone` of an entry whose `library` word is not this
   library's is refused in META_PLAN_OTHER_LIBRARY's words; with its word restored it is copied.
3. A MEMBER STATE ANOTHER LIBRARY MINTED IS NEVER READ HERE: `_held` (the member state store's lookup, then the
   library word: `_own`) of a state whose `library` word is not this library's is refused in META_STATE_OTHER_LIBRARY's
   words; restored, it is read, then released through the store (`_STORE.release`, as MEMBER_OP_FREE does).
4. THE ADMISSION HANDS A MARKED CLONE TO THE ENTRY: `meta_admit_plan` over a nested estimator whose `owned` holds the
   mark (-H) gives the entry the pair (0, H), clears the nested list's words, and the entry's release forgets it.
5. A FAILED ADMISSION'S CLEANUP: `meta_nested_release` over [-H, E] releases the plan entry E and asks the other
   library for H (no live state here: skipped, no raise).
6. THE SAVE / LOAD ROUND TRIP THE ROUTE RELIES ON: the other library's clone of a nested META is its
   mojolearn_estimator_clone, whose body is core/member_state_ops.mojo `member_state_clone` (a META: the settings
   hand-over, `meta_settings_save` then `meta_archive_load`). Here, in one library: a BaggingRegressor over a
   LinearRegression whose handle was freed, cloned, and the clone cloned again (the outer META's clone clones its
   foreign nested META there again): each is a BaggingRegressor, unfitted, n_estimators 2, on its own plan entry minted
   by this library and holding no foreign pair.
7. THE OLD MEMBER DEVICE RULE (`meta_nested_device_check`): a META naming device='gpu' given a nested estimator made
   with device='cpu' is refused in core/meta_device_rule.mojo's shared words; naming 'cpu' or no device, it passes.

FAIL-PROOF EDITS (each must make a case fail): drop the `_plan_is_foreign` skip in `_plan_nested_meta` (case 1: two
pairs); drop the library compare in `_plan_clone_one` (case 2: copied); drop it in `_own` (case 3); drop the sign
test in `meta_admit_plan` (case 4: no foreign pair, the mark adopted as a plan entry); call `meta_plan_release` for
every word in `meta_nested_release` (case 5 still passes: a released or made-up handle is ignored; the check is that
E is released); hand `_FOREIGN_MARK * made` a positive sign (case 4).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.abi.abi_core import MemberPlan
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.member_schema import schema_find
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT
from core.member_state_ops import member_state_new_named, member_state_nested_of, member_state_free, member_state_clone
from core.member_state_table import member_state_find, MEMBER_STATE_LIBRARY
from core.member_host_params import member_host_class
from core.meta_words import MetaNested, meta_admit_handle, META_PARAM_COUNT, META_VOTE_CLASSIFIER
# (lane w47-orphans: the member state store became `_STORE` (core/member_store.mojo MemberStore); `_lookup` and
# `_slot_address` are gone, `_held` is the lookup with the library word, `_plan_lookup` the plan store's locked lookup)
from ensemble.ensemble_member import (
    meta_plan_mint, meta_plan_clone, meta_plan_release, meta_plan_adopt_foreign, meta_plan_foreign,
    _plan_nested_meta, _PlanSlotPtr, _plan_lookup, _mint, _held, _STORE, _SlotPtr,
)
from ensemble.meta_admit import meta_admit_plan, meta_admit_release, meta_nested_release
from core.meta_nested_device import meta_nested_device_check  # (lane final-core: moved from ensemble/meta_admit.mojo)

#: A handle no live state has (the other library's clone in a real run): freeing it is skipped, cloning it refused.
comptime _NOT_LIVE = 777


def _empty_entry() raises -> Int:
    return meta_plan_mint(List[MemberPlan](), List[Float64](), List[Int](), List[Int]())


def _nested_meta_plan(entry: Int) -> MemberPlan:
    """A nested META plan naming plan store entry `entry` (the NEW words; only the words are read here)."""
    var plan = MemberPlan()
    plan.family = MEMBER_FAMILY_ENSEMBLE
    plan.kind = META_VOTE_CLASSIFIER
    plan.params = [Float64(META_VOTE_CLASSIFIER), Float64(entry), 0.0, 0.0, 0.0, 0.0]
    plan.params.resize(META_PARAM_COUNT, 0.0)
    return plan^


def test_plan_store_skips_a_marked_foreign_entry() raises:
    var first = _empty_entry()
    var second = _empty_entry()
    var plans = List[MemberPlan]()
    plans.append(_nested_meta_plan(first))
    plans.append(_nested_meta_plan(second))
    var masks: List[Int] = [0, 0]
    var outer = meta_plan_mint(plans^, List[Float64](), List[Int](), masks^)
    var pairs: List[Int] = [1, _NOT_LIVE]
    meta_plan_adopt_foreign(outer, pairs)
    var gives = List[Int]()  # the given-estimator pairs of a copy (lane w931a): none here
    var walked = _plan_nested_meta(outer, gives)
    require(len(walked) == 2, "one nested META walked (pairs: 2 words), got " + String(len(walked)))
    require(walked[0] == 0 and walked[1] == first, "the walked one is the first, naming its own entry")
    var kept = meta_plan_foreign(outer)
    require(len(kept) == 2 and kept[0] == 1 and kept[1] == _NOT_LIVE, "the foreign pair is the entry's")
    var refused = False
    try:
        _ = meta_plan_clone(outer)
    except:
        refused = True  # the other library's clone of a state that is not live: refused, nothing kept
    require(refused, "a clone asks the other library for its foreign state (none live here: refused)")
    meta_plan_release(outer)  # never raises: the foreign state is skipped, not freed here
    var gone = False
    try:
        _ = meta_plan_foreign(outer)
    except:
        gone = True
    require(gone, "the released entry is gone")
    meta_plan_release(first)
    meta_plan_release(second)


def test_plan_clone_refuses_another_librarys_entry() raises:
    var entry = _empty_entry()
    var slot = _PlanSlotPtr(unsafe_from_address=_plan_lookup(entry))
    slot[].library = MEMBER_STATE_LIBRARY + 1  # as if the other library's code had minted it
    var words = String("")
    try:
        _ = meta_plan_clone(entry)
    except error:
        words = String(error)
    require(words.find("made by another Mojolearn library") >= 0, "refused in its words, got: " + words)
    slot[].library = MEMBER_STATE_LIBRARY
    var copy = meta_plan_clone(entry)
    require(copy != entry, "this library's entry is copied")
    meta_plan_release(copy)
    meta_plan_release(entry)


def test_state_lookup_refuses_another_librarys_state() raises:
    var handle = _mint()
    var address = _STORE.lookup(handle)  # the store's lookup: no library check
    var slot = _SlotPtr(unsafe_from_address=address)
    require(slot[].library == MEMBER_STATE_LIBRARY, "a minted state carries this library's word")
    slot[].library = MEMBER_STATE_LIBRARY + 1
    var words = String("")
    try:
        _ = _held(handle)
    except error:
        words = String(error)
    require(words.find("made by another Mojolearn library") >= 0, "refused in its words, got: " + words)
    slot[].library = MEMBER_STATE_LIBRARY
    require(_held(handle) == address, "restored, it is read in place")
    _ = _STORE.release(handle)  # released (MEMBER_OP_FREE's release)
    var gone = False
    try:
        _ = _held(handle)
    except:
        gone = True
    require(gone, "the released state is gone")


def test_admission_hands_a_marked_clone_to_the_entry() raises:
    var nested = List[MetaNested]()
    var marked = MetaNested(MemberPlan(), 0)
    marked.owned.append(-_NOT_LIVE)  # ensemble/meta_admit.mojo `_FOREIGN_MARK` * H
    nested.append(marked^)
    nested.append(MetaNested(MemberPlan(), 0))
    var weights: List[Float64] = [1.0, 1.0]
    var plan = meta_admit_plan(META_VOTE_CLASSIFIER, 0.0, 0, 0, False, nested, weights^, List[Int](),
                               List[Float64](), List[List[Int32]](), List[List[Int32]]())
    var handle = meta_admit_handle(plan)
    var kept = meta_plan_foreign(handle)
    require(len(kept) == 2 and kept[0] == 0 and kept[1] == _NOT_LIVE, "the entry owns the pair (0, H)")
    require(len(nested[0].owned) == 0, "the nested list's words are the entry's now")
    var none_given = List[Int]()
    require(len(_plan_nested_meta(handle, none_given)) == 0, "no nested META of this library to walk")
    meta_admit_release(plan)  # the foreign state is asked of the other library (none live here: skipped)


def test_failed_admission_frees_both_kinds_of_clone() raises:
    var entry = _empty_entry()
    var nested = MetaNested(MemberPlan(), 0)
    nested.owned.append(-_NOT_LIVE)
    nested.owned.append(entry)
    meta_nested_release(nested)
    require(len(nested.owned) == 0, "nothing is left owned")
    var gone = False
    try:
        _ = meta_plan_foreign(entry)
    except:
        gone = True
    require(gone, "the plan entry was released")


def _value_of(handle: Int, key: String) raises -> SchemaValue:
    var entry = member_state_find(handle)
    for k in range(len(entry[].record.keys)):  # small-loop(the state's named values)
        if entry[].record.keys[k] == key:
            return entry[].record.values[k].copy()
    raise Error("the state holds no value " + key)


def _check_clone(handle: Int, original: Int) raises:
    var entry = member_state_find(handle)
    require(member_host_class(entry[].record) == "BaggingRegressor", "the clone's class")
    require(not entry[].record.fitted, "the clone is unfitted")
    require(Int(_value_of(handle, String("n_estimators")).integer) == 2, "the clone's n_estimators")
    var mine = meta_admit_handle(entry[].plan)
    var theirs = meta_admit_handle(member_state_find(original)[].plan)
    require(mine != 0 and mine != theirs, "the clone's own plan entry")
    require(len(meta_plan_foreign(mine)) == 0, "no foreign pair in a one-library clone")
    var slot = _PlanSlotPtr(unsafe_from_address=_plan_lookup(mine))
    require(slot[].library == MEMBER_STATE_LIBRARY, "minted by this library")


def test_clone_round_trip_the_route_relies_on() raises:
    var lr = member_state_new_named(schema_find(String("LinearRegression")), List[String](), List[SchemaValue]())
    var keys: List[String] = [String("estimator"), String("n_estimators")]
    var values = List[SchemaValue]()
    var est = SchemaValue(SCHEMA_VALUE_ESTIMATOR, Float64(lr), Int64(lr), String(""))
    est.handles.append(Int64(lr))
    est.nested.append(member_state_nested_of(Int64(lr)))
    values.append(est^)
    values.append(SchemaValue(SCHEMA_VALUE_INT, 2.0, Int64(2), String("")))
    var bag = member_state_new_named(schema_find(String("BaggingRegressor")), keys, values)
    member_state_free(member_state_find(lr)[].family, lr)  # the meta-estimator keeps its own copy
    var twin = 0
    var again = 0
    try:
        var family = 0
        twin = member_state_clone(member_state_find(bag), family)
        _check_clone(twin, bag)
        again = member_state_clone(member_state_find(twin), family)  # the clone cloned again
        _check_clone(again, twin)
    finally:
        member_state_free(member_state_find(bag)[].family, bag)
        if twin != 0:
            member_state_free(member_state_find(twin)[].family, twin)
        if again != 0:
            member_state_free(member_state_find(again)[].family, again)


def test_old_member_device_rule() raises:
    var keys: List[String] = [String("device")]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("cpu")))
    var lr = member_state_new_named(schema_find(String("LinearRegression")), keys, values)
    try:
        var words = String("")
        try:
            meta_nested_device_check(String("Pipeline"), String("gpu"), lr)
        except error:
            words = String(error)
        require(words.find("Pipeline was given device='gpu' but its estimator LinearRegression was constructed with "
                           + "device='cpu'") >= 0, "refused in the shared words, got: " + words)
        meta_nested_device_check(String("Pipeline"), String("cpu"), lr)  # the same device: passes
        meta_nested_device_check(String("Pipeline"), String(""), lr)  # no device named: nothing read
        meta_nested_device_check(String("Pipeline"), String("gpu"), 0)  # no handle: the reader's own refusal
    finally:
        member_state_free(member_state_find(lr)[].family, lr)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
