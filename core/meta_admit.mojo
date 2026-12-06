# SPDX-License-Identifier: Apache-2.0
"""THE META ADMISSION WITHOUT PYTHON, THE COMMON PART (lane p3-e0 META-CORE, pass 3, 2026-12-06;
docs/plans/C_LIBRARY_PASS3_SPEC.md 3.3, 3.5): what every META kind's C admission (the E1 lanes' core/meta_admit_<x>.mojo)
needs to turn NESTED STATE HANDLES and the META's settings into the plan core/ensemble_member.mojo makes states from,
in the order and with the words the Python admission (bindings/member_ensemble_boundary_door.mojo) produces, with no
Python object and no table a Python image publishes.

THE CONTRACT (the E1 lanes write against it):

  MetaNested                         one nested estimator, CLONED: its unfitted specification (family, kind, the
                                     member entry with its family's capability union, this library's route, the NEW
                                     words it was made with), its kind-exact capability mask, its class name and
                                     named values, and the plan entries cloned for it (a nested META: `owned`)
  meta_nested_of_handle(handle)      the clone of a nested C state handle of THIS library (spec 3.3: the caller may
                                     free its handle at once). Refused in words: 0, a stale or made-up handle, a handle
                                     of another library (another column or mode), a state not made by name, and a
                                     state whose construction set fit- or call-stage option words (c_pending below)
  meta_nested_of_state(entry)        the same from the state-table entry a caller already holds
  meta_nested_of_plan(plan)          a nested plan built in core (a schema's `default_estimator`, a native check):
                                     its family's capability union and its kind-exact mask asked once
  meta_nested_serves(n, needs, cls)  the Python admission's test of a nested member (`_admit_nested` :410-492: every
                                     bit of `needs`, the classifier bit equal to `cls`; THE TARGET-FREE MEMBER rule):
                                     False means the C caller refuses in the Python class's words (no second path)
  meta_nested_release(n)             a failed admission's cleanup: the plan entries cloned for `n` go
  meta_state_copy_fitted(n, state, classes)
                                     PREFIT (spec 3.3, `fitted: prefit`): a NEW state of the nested plan with the fitted
                                     blocks of `state` copied in (EXPORT by index, IMPORT, IMPORT_DONE), once per
                                     construction; the caller owns the returned state
  meta_admit_cap(n_jobs)             the nested sets' worker bound from `n_jobs` (the Python admission's `_cap_of`)
  meta_admit_plan(...)               the META's plan: core/member_route_rows_meta.mojo `meta_route` (the trees glue in
                                     `route.second`), the nested plans and masks minted into the plan store (the clones
                                     adopted by the entry: THE OWNED CLONES), the six NEW words
                                     [kind, plan store handle, flag, folds, worker bound, serving] and the family's
                                     capability union. The kind's settings words, a stack's vote weights and kinds, a
                                     user's folds go in as the Python `_finish` passes them
  meta_admit_handle(plan)            the plan store handle of a META plan (word 1): the kind lanes write the store
                                     fields after `meta_admit_plan` with core/ensemble_member.mojo `meta_plan_split`,
                                     `meta_plan_metric`, `meta_plan_search_labels`, `meta_plan_rfe`, ... and the entries
                                     of core/member_route_rows_meta.mojo `meta_route_entries()` (never a table read)
  meta_admit_release(plan)           the plan store entry of a META plan goes (with every clone it owns): the C owner
                                     calls it once when the META state is freed, and on a construction that fails
                                     after `meta_admit_plan`

THE NESTED CLONE IS THIS LIBRARY'S. A nested state handle names an entry of core/member_state_table.mojo, a table two
C libraries in one process share by name (its SECOND BINARY note), so the generation check alone cannot tell a
handle of another library: the clone is minted by THIS library's route (core/member_route_resolve.mojo `member_route`
for the entry's family and kind; `meta_route` for a nested META) and a state whose member entry is not this
library's is refused in words (CONTRACT DEVIATION from spec 3.3's "refused by the generation check", recorded in the
lane's RESULT). The words are the state's named construction words (core/member_schema_state.mojo
`MemberSchemaRecord.words`: the schema's words after `member_route_words`), so the clone's NEW reads exactly what the
handle's NEW read. A nested META's plan store entry is DEEP-COPIED (core/ensemble_member.mojo `meta_plan_clone`),
so the nested handle's free cannot reach the copy.

C_PENDING (refused in words, never silently different): a nested state whose construction packed fit-stage option
words or fit flags (spec C19 / C21: the sequence and neighbors families' fit options; the member set of a META fits
its nested members without them) or call-stage option words (C22); a nested state made by raw words
(`mojolearn_member_new`: its words are not kept). THE NESTED FIT-STAGE CHECKS: the Python door admits each nested
estimator at the META's fit (its fit-stage refusals run there); a C META's nested fit-stage checks (the schema's
SCHEMA_STAGE_FIT_* checks over `MetaNested.keys` / `values`) belong to the META's fit in the C host door (R1's
core/member_host_door.mojo), RESULT p3-e0 SHARED NEEDS.

SECOND BINARY: this file is compiled only into the C library (it reads the C state table); it holds no state of its
own (the plan store is core/ensemble_member.mojo's, shared by name with a Python image: one lock).

Cost (AGENTS.md "Care"): everything here runs once per META construction, per nested estimator: one table read,
one member route (compile-time names), one capability call (the family's union; the kind mask is the record's), a
list copy of the words, and for a nested META one locked copy per plan entry of its tree. Nothing per call, per fit
or per row. Serial by nature: the nested estimators of one META are a handful and each step is a metadata call.
"""
from core.member_abi import (
    MemberPlan, MemberCall, member_call, member_call_of, member_new, member_free, member_kind_capabilities,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    MEMBER_CAN_CLASSIFIER, MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_IGNORES_Y,
)
from core.member_families import MEMBER_FAMILY_ENSEMBLE, member_family_name
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, member_route_column_name
from core.member_route_resolve import member_route
from core.member_route_rows_meta import meta_route
from core.member_schema_types import SchemaValue
from core.member_state_table import MemberStatePtr, member_state_find
from core.native_resolve import native_resolve_word
from core.native_unit_os_threads_run import native_unit_cores
from core.ensemble_member import (
    meta_plan_mint_with, meta_plan_clone, meta_plan_adopt, meta_plan_release, META_ITERIMP, META_PARAM_COUNT,
)

#: The C library's words for a nested estimator handle it cannot take (the C ABI's own refusals: no Python class
#: raises these, a Python caller hands objects).
comptime META_NESTED_NOT_NAMED = (
    "NotImplementedError: mojolearn core C API: a nested estimator must be made by name"
    " (mojolearn_estimator_new_named): a state made from raw words keeps no construction words to clone"
)
comptime META_NESTED_OPTIONS = (
    "NotImplementedError: mojolearn core C API: a meta-estimator does not yet hand a nested estimator's fit- or"
    " call-stage options to its nested fits and calls (c_pending, spec 3.5): "
)


struct MetaNested(Copyable, Movable):
    """One nested estimator, cloned for a META (module note). `plan.params` are its NEW words; `plan.member` carries
    its family's capability union (core/ensemble_member.mojo `_nested_outputs` asks `plan.member.can`); `mask` is its
    kind-exact capability mask (what the Python admission asks with `member_kind_capabilities`); `owned` the plan
    store entries cloned for a nested META (adopted by the META's entry in `meta_admit_plan`, released by
    `meta_nested_release` when the admission fails first)."""
    var plan: MemberPlan
    var mask: Int
    var index: Int
    var name: String
    var keys: List[String]
    var values: List[SchemaValue]
    var owned: List[Int]

    def __init__(out self, var plan: MemberPlan, mask: Int):
        self.plan = plan^
        self.mask = mask
        self.index = -1
        self.name = String("")
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.owned = List[Int]()

    def classifier(self) -> Bool:
        """The nested estimator's kind is a classifier (its kind-exact mask)."""
        return (self.mask & MEMBER_CAN_CLASSIFIER) != 0

    def has(self, needs: Int) -> Bool:
        """Its kind answers every bit of `needs`."""
        return (self.mask & needs) == needs


def _family_union(mut plan: MemberPlan) raises:
    """`plan.member.capabilities`: the family's union (MEMBER_OP_CAPABILITIES with no state), as
    core/member_abi.mojo `member_resolve` asks it for the Python admission's plans. Once per nested estimator."""
    var probe = MemberCall(plan.route)
    plan.member.capabilities = member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)


def meta_nested_of_plan(var plan: MemberPlan) raises -> MetaNested:
    """A nested plan built in core (its family, kind, member, route and NEW words already set): its family's
    capability union and its kind-exact mask, each asked once (`member_kind_capabilities` mints, asks and frees one
    state, as the Python admission does)."""
    _family_union(plan)
    var mask = member_kind_capabilities(plan)
    return MetaNested(plan^, mask)


def meta_nested_of_handle(handle: Int) raises -> MetaNested:
    """The clone of the nested C state `handle` (module note). 0 is refused (None is the schema's NONE, read by the
    caller); a stale or made-up handle in the state table's words."""
    if handle == 0:
        raise Error("ValueError: mojolearn core C API: a nested estimator handle is 0 (pass None as NONE)")
    return meta_nested_of_state(member_state_find(handle))


def meta_nested_of_state(entry: MemberStatePtr) raises -> MetaNested:
    """The clone of the nested C state `entry` holds (module note): this library's route of its family and kind, its
    construction words, its record's kind-exact mask, class name and named values; a nested META's plan store entry
    deep-copied (`owned`). Refusals in words: another library's state, a state not made by name, fit- or
    call-stage option words (C_PENDING)."""
    var family = entry[].family
    if not entry[].record.named():
        raise Error(META_NESTED_NOT_NAMED)
    if len(entry[].record.fit_words) > 0 or entry[].record.fit_flags != 0 or len(entry[].record.call_words) > 0:
        raise Error(String(META_NESTED_OPTIONS) + entry[].record.name)
    var plan = MemberPlan()
    if family == MEMBER_FAMILY_ENSEMBLE:
        plan = meta_route(family, MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, -1)
    else:
        plan = member_route(family, entry[].record.kind, MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, -1)
    # THE NESTED CLONE IS THIS LIBRARY'S (module note): the state's member entry is this library's compile of it
    if native_resolve_word(plan.member.entry.call) != native_resolve_word(entry[].plan.member.entry.call):
        raise Error("ValueError: mojolearn core C API: the nested " + entry[].record.name + " was made by another "
            + "core library; a meta-estimator takes nested estimators made by its own library ("
            + member_route_column_name() + ")")
    plan.kind = entry[].plan.kind
    plan.params = entry[].record.words.copy()
    plan.classes = 0
    _family_union(plan)
    var nested = MetaNested(plan^, entry[].record.mask)
    nested.index = entry[].record.index
    nested.name = entry[].record.name.copy()
    nested.keys = entry[].record.keys.copy()
    nested.values = entry[].record.values.copy()
    if family == MEMBER_FAMILY_ENSEMBLE:
        if len(nested.plan.params) != META_PARAM_COUNT:
            raise Error("member ABI: a meta member takes six parameters (kind, plan, soft or passthrough, folds, "
                + "worker bound, reserved)")
        if Int(nested.plan.params[0]) != META_ITERIMP:
            # THE OWNED CLONES: the nested META's plan entry (and every entry it names) copied for this META
            var copy = meta_plan_clone(Int(nested.plan.params[1]))
            nested.plan.params[1] = Float64(copy)
            nested.owned.append(copy)
    return nested^


def meta_nested_release(mut nested: MetaNested):
    """A failed admission's cleanup: the plan store entries cloned for `nested` go (never raises). After
    `meta_admit_plan` the META's entry owns them and `owned` is empty."""
    for i in range(len(nested.owned)):  # small-loop(the clones of one nested META: one)
        meta_plan_release(nested.owned[i])
    nested.owned = List[Int]()


def meta_nested_serves(nested: MetaNested, needs: Int, classifier: Bool) -> Bool:
    """The Python admission's test of one nested member (bindings/member_ensemble_boundary_door.mojo `_admit_nested`
    :410-492), on the kind-exact mask: every bit of `needs` and the classifier bit equal to `classifier`; a nested
    META by its mask alone. THE TARGET-FREE MEMBER: a fit-only admission (`needs` without MEMBER_CAN_PREDICT) of a
    classifier meta-estimator takes a non-classifier leaf whose fit reads no target (MEMBER_IGNORES_Y). False: the C
    caller refuses in the Python class's words (no second path exists in C). The Python door decides the leaf's
    classifier match by its class's estimator type, here by the kind's classifier bit (the same answer for every
    member kind: a kind is a classifier exactly when its class is; RESULT p3-e0 doubt 2)."""
    var is_classifier = nested.classifier()
    if nested.plan.family == MEMBER_FAMILY_ENSEMBLE or is_classifier == classifier:
        return nested.has(needs) and is_classifier == classifier
    if classifier and (needs & MEMBER_CAN_PREDICT) == 0:
        var plain = needs & ~MEMBER_CAN_CLASSIFIER
        return (nested.mask & MEMBER_IGNORES_Y) != 0 and (nested.mask & plain) == plain
    return False


def meta_state_copy_fitted(nested: MetaNested, state: Int, classes: Int) raises -> Int:
    """PREFIT (spec 3.3 `fitted: prefit`): a NEW state of `nested.plan` holding the fitted blocks of the nested
    member state `state` (the member's own state word, `MemberStateEntry.state`), copied by index (EXPORT with
    MEMBER_BLOCK_BY_INDEX, IMPORT of each view, MEMBER_IMPORT_DONE with `classes` on the last), so the caller may
    free its handle at once. Once per construction, never per call; the caller owns (and frees) the state. Refused
    in words: a kind without EXPORT and IMPORT, and a nested META state (its IMPORT takes its nested states over: a
    copy would free them twice). An unfitted `state` raises the member's own NotFittedError words."""
    if nested.plan.family == MEMBER_FAMILY_ENSEMBLE:
        raise Error("NotImplementedError: mojolearn core C API: a fitted meta-estimator cannot be passed as a prefit "
            + "estimator yet (c_pending: its blocks name nested states it owns)")
    if not nested.has(MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT):
        raise Error("NotImplementedError: mojolearn core C API: a fitted " + member_family_name(nested.plan.family)
            + " estimator cannot be copied as a prefit estimator (its member exports or imports no blocks)")
    var made = member_new(nested.plan)
    try:
        var count = 1
        var i = 0
        while i < count:  # driver-loop: over the fitted state's blocks (a handful, once per construction)
            var src = member_call_of(nested.plan, state)
            src.flags = MEMBER_BLOCK_BY_INDEX
            src.block = i
            _ = member_call(nested.plan.member, MEMBER_OP_EXPORT, src)
            if i == 0:
                count = src.out_cols
                if count < 1:
                    raise Error("member ABI: a fitted " + member_family_name(nested.plan.family)
                        + " state exports no blocks")
            var dst = member_call_of(nested.plan, made.state)
            dst.block = src.block
            dst.x = src.dst
            dst.classes = classes
            if i == count - 1:
                dst.flags = MEMBER_IMPORT_DONE
            _ = member_call(nested.plan.member, MEMBER_OP_IMPORT, dst)
            i += 1
    except error:
        member_free(nested.plan, made)
        raise error^
    return made.state


def meta_admit_cap(n_jobs: Int) -> Int:
    """The worker bound of the nested sets, joblib's meaning as the Python admission reads it
    (bindings/member_ensemble_boundary_door.mojo `_cap_of` :1065-1078): an exact positive `n_jobs` k is the bound;
    a negative one -k every core but k - 1 (at least one); -1 and anything else none (0: every core). The caller
    passes -1 for None and for a value that is not an exact int (the door's `_int_word`). Once per admission."""
    if n_jobs > 0:
        return n_jobs
    if n_jobs < -1:
        return max(native_unit_cores() + 1 + n_jobs, 1)
    return 0


def meta_admit_plan(kind: Int, flag: Float64, folds: Int, cap: Int, serving: Bool, mut nested: List[MetaNested],
                    var weights: List[Float64], var stack_kinds: List[Int], var words: List[Float64],
                    var fold_train: List[List[Int32]], var fold_test: List[List[Int32]]) raises -> MemberPlan:
    """THE ADMISSION'S TAIL for every kind, the C form of the Python `_finish` (bindings/member_ensemble_boundary_door
    .mojo:1081-1107): this library's META route (`meta_route`: the trees glue in `route.second`), the nested plans
    and masks minted once into the plan store with the kind's settings `words`, a vote's `weights`, a stack's
    `stack_kinds` and a user's folds (core/ensemble_member.mojo `meta_plan_mint_with`), the clones of nested METAs
    adopted by the new entry (cleared from `nested`), and the six NEW words [kind, handle, flag, folds, cap,
    serving]; `plan.member.capabilities` the family's union. On a raise every clone and the entry are released.
    The caller releases the plan with `meta_admit_release`. Once per META construction."""
    var plan = meta_route(MEMBER_FAMILY_ENSEMBLE, MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, -1)
    var plans = List[MemberPlan](capacity=len(nested))
    var masks = List[Int](capacity=len(nested))
    var owned = List[Int]()
    for u in range(len(nested)):  # small-loop(the nested estimators, once per construction)
        plans.append(nested[u].plan.copy())
        masks.append(nested[u].mask)
        for j in range(len(nested[u].owned)):  # small-loop(the clones of one nested META)
            owned.append(nested[u].owned[j])
    var handle = 0
    try:
        handle = meta_plan_mint_with(plans^, weights^, stack_kinds^, masks^, words^, fold_train^, fold_test^)
        meta_plan_adopt(handle, owned)
    except error:
        if handle != 0:
            meta_plan_release(handle)
        for u in range(len(nested)):  # small-loop(the nested estimators)
            meta_nested_release(nested[u])
        raise error^
    for u in range(len(nested)):  # small-loop(the nested estimators: the entry owns their clones now)
        nested[u].owned = List[Int]()
    plan.kind = kind
    plan.params = [Float64(kind), Float64(handle), flag, Float64(folds), Float64(cap), 1.0 if serving else 0.0]
    try:
        _family_union(plan)
    except error:
        meta_plan_release(handle)
        raise error^
    return plan^


@always_inline
def meta_admit_handle(plan: MemberPlan) -> Int:
    """The plan store handle a META plan names (NEW word 1); 0 for a plan that names none (an IterativeImputer
    plan, a plan of another family)."""
    if plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) < 2 or Int(plan.params[0]) == META_ITERIMP:
        return 0
    return Int(plan.params[1])


def meta_admit_release(plan: MemberPlan):
    """The plan store entry of a META plan goes, with every clone it owns (core/ensemble_member.mojo
    `meta_plan_release`). The C owner calls it once when the META state is freed (after its FREE) and on a
    construction that fails after `meta_admit_plan`. Never raises; a plan that names no entry is left alone."""
    var handle = meta_admit_handle(plan)
    if handle != 0:
        meta_plan_release(handle)
