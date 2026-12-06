# SPDX-License-Identifier: Apache-2.0
"""THE META ADMISSION WITHOUT PYTHON, THE COMMON PART (lane p3-e0 META-CORE, pass 3, 2026-12-06;
docs/plans/C_LIBRARY_PASS3_SPEC.md 3.3, 3.5): what every META kind's C admission (the E1 lanes' core/meta_admit_<x>.mojo)
needs to turn NESTED STATE HANDLES and the META's settings into the plan core/ensemble_member.mojo makes states from,
in the order and with the words the Python admission (bindings/member_ensemble_boundary_door.mojo) produces, with no
Python object and no table a Python image publishes.

THE CONTRACT (the E1 lanes write against it):

  MetaNested                         one nested estimator, CLONED: its unfitted specification (family, kind, the
                                     member entry with its family's capability union, this library's route, the NEW
                                     words it was made with), its kind-exact capability mask, whether its CLASS is a
                                     classifier (`type_classifier`, the schema role: the door's `plan["classifier"]`),
                                     its class name and named values, and the plan entries cloned for it (a nested
                                     META: `owned`)
  meta_nested_of_handle(handle)      the clone of a nested C state handle of THIS library (spec 3.3: the caller may
                                     free its handle at once). Refused in words: 0, a stale or made-up handle, a handle
                                     of another library (another column or mode), a state not made by name, and a
                                     state whose construction set fit- or call-stage option words (c_pending below)
  meta_nested_of_state(entry)        the same from the state-table entry a caller already holds
  meta_nested_of_plan(plan)          a nested plan built in core (a schema's `default_estimator`, a native check):
                                     its family's capability union and its kind-exact mask asked once
  meta_nested_serves(n, needs, cls)  the Python admission's test of a nested member (`_admit_nested` :410-492: the
                                     class type equal to `cls`, then every bit of `needs` and the kind's classifier bit
                                     equal to `cls`; a nested META by its mask; THE TARGET-FREE MEMBER rule): False
                                     means the C caller refuses in the Python class's words (no second path)
  meta_nested_release(n)             a failed admission's cleanup: the plan entries cloned for `n` go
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
its nested members without them) or call-stage option words (C22); a nested state with lent array parameters
(`record.aux`, an aux_lent estimator's own copy: spec 9.1 D11, 9.4); a nested state made by raw words
(`mojolearn_member_new`: its words are not kept). THE NESTED FIT-STAGE CHECKS: the Python door admits each nested
estimator at the META's fit (its fit-stage refusals run there); a C META's nested fit-stage checks run in the META's
fit (core/member_host_door.mojo `_fit_steps` -> `_nested_stage`, lane RECONCILE) over what the META's C owner keeps
at construction: `member_host_nested_fit(record, nested.index, nested.keys, nested.values)` once per MetaNested,
into the META state's record before it is minted (the E1 kind lanes' admission; W1 MUST DO).

PREFIT (spec 3.3 `fitted: prefit`) IS NOT HERE (CONTRACT DEVIATION, RESULT p3-e0): the spec's form, "EXPORT by
index into a new state of the same library, IMPORT DONE", is not a copy for every member: an index walk hands out
the PUBLICATION views too, which the member's IMPORT refuses (glm/logistic_member.mojo:546-550 exports coef_ and
intercept_ by index, :584-586 imports only the scalars and weight blocks). Which blocks rebuild a state is each
format's knowledge: the copy of a fitted nested state is lane S1's save body then its load body into a new state of
this library (core/archive_member_*.mojo), once per construction. No META kind reads a fitted nested state today
(core/ensemble_member.mojo `_new`: a CalibratedClassifierCV needs cv >= 2 or listed folds), so a `prefit` value is
refused in the class's words by its kind lane until then.

SECOND BINARY: this file is compiled only into the C library (it reads the C state table); it holds no state of its
own (the plan store is core/ensemble_member.mojo's, shared by name with a Python image: one lock).

Cost (AGENTS.md "Care"): everything here runs once per META construction, per nested estimator: one table read,
one member route (compile-time names), one capability call (the family's union; the kind mask is the record's), one
schema estimator read for a leaf's class type (its role), a list copy of the words, and for a nested META one locked copy per plan entry of its tree. Nothing per call, per fit
or per row. Serial by nature: the nested estimators of one META are a handful and each step is a metadata call.
"""
from core.member_abi import (
    MemberPlan, MemberCall, member_call, member_kind_capabilities,
    MEMBER_OP_CAPABILITIES, MEMBER_CAN_CLASSIFIER, MEMBER_CAN_PREDICT, MEMBER_IGNORES_Y,
)
from core.member_families import (
    MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_TREE, MEMBER_FAMILY_FOREST, MEMBER_FAMILY_EXTRA_TREES,
)
from core.device_work_lock import device_work_at
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, member_route_column_name
from core.member_route_resolve import member_route
from core.member_route_rows_meta import meta_route
from core.member_schema_types import SchemaValue, SCHEMA_ESTIMATOR_CLASSIFIER
from core.member_schema_table import schema_estimator
from core.member_state_table import MemberStatePtr, member_state_find
from core.native_resolve import native_resolve_word
from core.native_unit_os_threads_run import native_unit_cores
from core.ensemble_member import (
    meta_plan_mint_with, meta_plan_clone, meta_plan_adopt, meta_plan_release, META_ITERIMP, META_PARAM_COUNT,
    META_SEARCH_CLASSIFIER, META_SEARCH_REGRESSOR,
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
comptime META_NESTED_AUX = (
    "NotImplementedError: mojolearn core C API: a meta-estimator does not yet lend a nested estimator's array"
    " parameters (the member's auxiliary buffer) to its nested fits (c_pending, spec 3.5, 9.4): "
)


struct MetaNested(Copyable, Movable):
    """One nested estimator, cloned for a META (module note). `plan.params` are its NEW words; `plan.member` carries
    its family's capability union (core/ensemble_member.mojo `_nested_outputs` asks `plan.member.can`); `mask` is its
    kind-exact capability mask (what the Python admission asks with `member_kind_capabilities`); `owned` the plan
    store entries cloned for a nested META (adopted by the META's entry in `meta_admit_plan`, released by
    `meta_nested_release` when the admission fails first). `type_classifier`: the nested CLASS is a classifier, what
    the Python door reads as `plan["classifier"]` (the class's `_estimator_type`, bindings/member_ensemble_boundary_
    door.mojo:433): the schema estimator's role for a state made by name (`meta_nested_of_state`), else the kind's
    classifier bit (a plan built in core with no schema estimator: the caller may set it from the schema it read)."""
    var plan: MemberPlan
    var mask: Int
    var type_classifier: Bool
    var index: Int
    var name: String
    var keys: List[String]
    var values: List[SchemaValue]
    var owned: List[Int]

    def __init__(out self, var plan: MemberPlan, mask: Int):
        self.plan = plan^
        self.mask = mask
        self.type_classifier = (mask & MEMBER_CAN_CLASSIFIER) != 0
        self.index = -1
        self.name = String("")
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.owned = List[Int]()

    def classifier(self) -> Bool:
        """The nested estimator's CLASS is a classifier (`type_classifier`: the door's `plan["classifier"]`)."""
        return self.type_classifier

    def kind_classifier(self) -> Bool:
        """The nested estimator's KIND reads y as class codes (its kind-exact mask's MEMBER_CAN_CLASSIFIER bit)."""
        return (self.mask & MEMBER_CAN_CLASSIFIER) != 0

    def has(self, needs: Int) -> Bool:
        """Its kind answers every bit of `needs`."""
        return (self.mask & needs) == needs


def _family_union(mut plan: MemberPlan) raises:
    """`plan.member.capabilities`: the family's union (MEMBER_OP_CAPABILITIES with no state), as
    core/member_abi.mojo `member_resolve` asks it for the Python admission's plans. Once per nested estimator."""
    var probe = MemberCall(plan.route)
    plan.member.capabilities = member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)


def _own_meta_clone(mut nested: MetaNested) raises:
    """THE OWNED CLONES: a nested META's plan store entry (and every entry it names) deep-copied for this META
    (core/ensemble_member.mojo `meta_plan_clone`); the nested plan names the copy, which `nested.owned` holds until
    the META's entry adopts it. An IterativeImputer plan names no entry. Once per nested META per construction."""
    if nested.plan.family != MEMBER_FAMILY_ENSEMBLE:
        return
    if len(nested.plan.params) != META_PARAM_COUNT:
        raise Error("member ABI: a meta member takes six parameters (kind, plan, soft or passthrough, folds, "
            + "worker bound, reserved)")
    if Int(nested.plan.params[0]) == META_ITERIMP:
        return
    var copy = meta_plan_clone(Int(nested.plan.params[1]))
    nested.plan.params[1] = Float64(copy)
    nested.owned.append(copy)


def meta_nested_of_plan(var plan: MemberPlan) raises -> MetaNested:
    """A nested plan built in core (its family, kind, member, route and NEW words already set): its family's
    capability union and its kind-exact mask, each asked once (`member_kind_capabilities` mints, asks and frees one
    state, as the Python admission does); a nested META plan's entry cloned as for a handle (`_own_meta_clone`), so
    the caller may release its own plan at once."""
    _family_union(plan)
    var mask = member_kind_capabilities(plan)
    var nested = MetaNested(plan^, mask)
    _own_meta_clone(nested)
    return nested^


def meta_nested_of_handle(handle: Int, served_fit_words: Int = 0) raises -> MetaNested:
    """The clone of the nested C state `handle` (module note). 0 is refused (None is the schema's NONE, read by the
    caller); a stale or made-up handle in the state table's words. `served_fit_words`: the fit option words the
    calling kind turns into its own words (bit k: option word k; `_options_refused`)."""
    if handle == 0:
        raise Error("ValueError: mojolearn core C API: a nested estimator handle is 0 (pass None as NONE)")
    return meta_nested_of_state(member_state_find(handle), served_fit_words)


def _options_refused(family: Int, words: List[Float64], served: Int) -> Bool:
    """A nested state's fit option words the META's member set would not hand its fits (it fits nested members with
    NEW words only). A ZERO word of a tree, forest or extra-trees state is no option (core/forest_member_run.mojo
    FM_OPTION_*: 0 is "none", what the member's fit without option words does), so it passes for every META kind:
    after lane M-TREES every such record has option words (class_weight is fit option 1), and a length test refused
    every tree base of every kind (audit p3-e1b, its SHARED NEED 1'). A nonzero word passes only when its bit is in
    `served` (a kind that turns option word k into its own words passes 1 << k: Bagging / AdaBoost the trees'
    class_weight, core/meta_admit_boost.mojo `_SERVED_FIT_WORDS`). Another family's words keep lane E0's rule (a
    sequence schema's DEFAULTS pack nonzero words). Once per nested estimator per construction."""
    var zero_free = (family == MEMBER_FAMILY_TREE or family == MEMBER_FAMILY_FOREST
                     or family == MEMBER_FAMILY_EXTRA_TREES)
    for k in range(len(words)):  # small-loop(the option words of one nested estimator)
        if zero_free and words[k] == 0.0:
            continue
        if k >= 62 or (served & (1 << k)) == 0:
            return True
    return False


def meta_nested_of_state(entry: MemberStatePtr, served_fit_words: Int = 0) raises -> MetaNested:
    """The clone of the nested C state `entry` holds (module note): this library's route of its family and kind, its
    construction words, its record's kind-exact mask, class name and named values; a nested META's plan store entry
    deep-copied (`owned`). Refusals in words: another library's state, a state not made by name, fit- or
    call-stage option words the caller does not serve (C_PENDING; `_options_refused`), an IterativeImputer or a
    search as a nested estimator."""
    var family = entry[].family
    if not entry[].record.named():
        raise Error(META_NESTED_NOT_NAMED)
    if (_options_refused(family, entry[].record.fit_words, served_fit_words) or entry[].record.fit_flags != 0
            or len(entry[].record.call_words) > 0):
        raise Error(String(META_NESTED_OPTIONS) + entry[].record.name)
    if len(entry[].record.aux) > 0:
        # spec 9.4 E0 item (lane RECONCILE): a state with LENT ARRAYS (aux_lent, D11: its own float32 copy lent at
        # every fit) would be cloned from `record.words` alone, and the META's member set fits its nested members
        # with NEW words only, so its fits would read no aux words: silently different. Refused until the member set
        # lends them (c_pending)
        raise Error(String(META_NESTED_AUX) + entry[].record.name)
    if family == MEMBER_FAMILY_ENSEMBLE and entry[].record.kind == META_ITERIMP:
        # audit p3-e1d SHARED NEED 4: a C IterativeImputer state runs its owner entry (core/meta_iterimp_owner.mojo),
        # not ensemble_member_v2, so the library check below would call it "made by another core library"
        raise Error("NotImplementedError: mojolearn core C API: an IterativeImputer is not taken as a nested "
            + "estimator in the C path (c_pending: no META kind admits a transform-only member)")
    if family == MEMBER_FAMILY_ENSEMBLE and (entry[].plan.kind == META_SEARCH_CLASSIFIER
                                             or entry[].plan.kind == META_SEARCH_REGRESSOR):
        # lane p3-e1c SHARED NEED 1: a search state's plan is the one its LAST fit minted (core/meta_admit_search.mojo
        # `meta_search_renew`: that fit's candidates and labels); cloned as a nested member it would fit those
        raise Error("NotImplementedError: mojolearn core C API: a search nested in another meta-estimator is not "
            + "served yet (owed: its admission per outer fit, core/meta_admit_search.mojo `meta_search_renew` on the "
            + "clone): " + entry[].record.name)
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
    if family == MEMBER_FAMILY_ENSEMBLE:
        # a META state's owner keeps its admitted plan, six words and all (`meta_admit_plan`; its free reads them:
        # `meta_admit_release(entry.plan)`)
        plan.params = entry[].plan.params.copy()
    else:
        # a leaf state's construction words: the schema's words after `member_route_words`, what its NEW read
        plan.params = entry[].record.words.copy()
    plan.classes = 0
    _family_union(plan)
    var nested = MetaNested(plan^, entry[].record.mask)
    if family != MEMBER_FAMILY_ENSEMBLE:
        # THE CLASS'S TYPE (audit p3-e0-audit): the door matches a leaf by its class's estimator type
        # (bindings/member_ensemble_boundary_door.mojo:433 `plan["classifier"]`), not by the kind's bit: a
        # SelectKBest(f_classif) kind carries MEMBER_CAN_CLASSIFIER (core/select_member.mojo:1101-1103) and is a
        # transformer. The schema role is the C library's word for that type (C23). Once per nested estimator.
        nested.type_classifier = schema_estimator(entry[].record.index).role == SCHEMA_ESTIMATOR_CLASSIFIER
    nested.index = entry[].record.index
    nested.name = entry[].record.name.copy()
    nested.keys = entry[].record.keys.copy()
    nested.values = entry[].record.values.copy()
    _own_meta_clone(nested)
    return nested^


def meta_nested_release(mut nested: MetaNested):
    """A failed admission's cleanup: the plan store entries cloned for `nested` go (never raises). After
    `meta_admit_plan` the META's entry owns them and `owned` is empty."""
    for i in range(len(nested.owned)):  # small-loop(the clones of one nested META: one)
        meta_plan_release(nested.owned[i])
    nested.owned = List[Int]()


def meta_nested_serves(nested: MetaNested, needs: Int, classifier: Bool) -> Bool:
    """The Python admission's test of one nested member (bindings/member_ensemble_boundary_door.mojo `_admit_nested`
    :410-492), in its order: a nested META by its kind-exact mask alone (:447-448: every bit of `needs`, the
    classifier bit equal to `classifier`); a leaf whose CLASS type matches `classifier` (:433-434, `classifier()`)
    by the same mask test (:487); a leaf whose class type does not match only on THE TARGET-FREE MEMBER path
    (:430, :455-467: a fit-only admission, `needs` without MEMBER_CAN_PREDICT, of a classifier meta-estimator takes
    a leaf whose fit reads no target, MEMBER_IGNORES_Y, with every other bit of `needs`). False: the C caller
    refuses in the Python class's words (no second path exists in C)."""
    var is_classifier = nested.kind_classifier()
    if nested.plan.family == MEMBER_FAMILY_ENSEMBLE or nested.classifier() == classifier:
        return nested.has(needs) and is_classifier == classifier
    if classifier and (needs & MEMBER_CAN_PREDICT) == 0:
        var plain = needs & ~MEMBER_CAN_CLASSIFIER
        return (nested.mask & MEMBER_IGNORES_Y) != 0 and (nested.mask & plain) == plain
    return False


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
        # THE DEVICE-WORK LOCK of every META plan (audit-p3-e1a SHARED NEED 1 = audit-p3-e1d SHARED NEED 3): a META
        # plan is built by `meta_route` alone, so its `work` was 0 and its own device work (trees glue, metric
        # programs, x_prep transport) ran unlocked between nested calls. As core/member_route_resolve.mojo
        # `member_route` sets it: one named-slot lookup per construction (0 on a CPU column); `member_call` then holds
        # the lock ONCE for the META operation and every nested call re-enters it
        plan.member.work = device_work_at(plan.route.vendor)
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
