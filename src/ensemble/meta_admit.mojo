# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
                                     of another library (another column or mode) and a state not made by name; its
                                     fit- and call-stage option words ride on its plan (`meta_nested_carry`)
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
                                     adopted by the entry: THE OWNED CLONES), the NEW words [kind, plan store
                                     handle, flag, folds, worker bound, serving, the nested fits' price in six words]
                                     and the family's capability union. The kind's settings words, a stack's vote weights and kinds, a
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

THE NESTED META OF THE OTHER LIBRARY (lane meta-cross, wave 6; AGENTS.md part 4 "No release without CPU and GPU
working"): a GPU library's META of device None given a nested META the CPU column's library made (device='cpu'), or in
a fast library one this column's identical library made, runs it as the old package did, on its own library: the clone
is made BY THAT LIBRARY through its C entry (`_meta_nested_foreign`: mojolearn_estimator_clone, core/column_forward.mojo
`column_forward_clone`), the nested plan runs that library's member on that library's plan entry, the META's plan entry
owns the clone (core/ensemble_member.mojo MetaPlanSlot.foreign) and frees it there (mojolearn_member_free) or clones it
there again (`meta_plan_clone`). This library's plan store never copies, walks or frees an entry the other library
minted (MetaPlanSlot.library; `meta_plan_clone` refuses one in words). Locks (one order: process, state, device work,
registry): the forwarded clone runs inside a META construction, which holds the process lock first (one process-wide
slot, re-entrant on its thread: the other library's clone takes it as a nested level); the forwarded free runs in a
release, and mojolearn_member_free takes no lock in either library; no plan store lock is held across either.

THE NESTED FIT OPTIONS (audit doors-meta G, 2026-12-09; were C_PENDING): a nested leaf's fit-stage option words and
fit flags (spec C19 / C21) ride on its plan (`meta_nested_carry`, `MemberPlan.fit_options` / `fit_flags`) to every
fit the META's member set makes of it (core/member_set_run.mojo's worker; RFE's fit).
THE NESTED CALL OPTIONS (lane nested-meta, P3 a2; were C_PENDING): a nested leaf's call-stage option words (C22) ride
on its plan (`MemberPlan.call_options`) to every nested non-fit call (core/member_abi.mojo `member_call_staged` /
`member_call_options` at each META kind's predict, predict_proba, decision_function, transform and score of a nested
state: core/ensemble_member.mojo, xtrees/trees_meta_vote_run.mojo, xtrees/trees_ada_fit_run.mojo,
core/msel_search_run.mojo). THE NESTED LENT ARRAYS (P3 a3): a leaf's lent array words (`record.aux`, D11) are copied
ONCE per construction into the clone (`MetaNested.aux`), owned by the META's plan store entry from `meta_admit_plan`
on (core/ensemble_member.mojo `MetaPlanSlot.lent`, freed with the META), and lent by address to every nested fit
(`member_fit_lent`). THE NESTED class_weight DICT (P3 b): a leaf's dict is kept as its value and read over the labels
the META's fit hands it (core/member_plan_cw.mojo `member_plan_cw_values`, told the labels by the fit-time admission).
REFUSED IN WORDS: a nested state made by raw
words (`mojolearn_member_new`: its words are not kept). THE NESTED FIT-STAGE CHECKS: the Python door admits each nested
estimator at the META's fit (its fit-stage refusals run there); a C META's nested fit-stage checks run in the META's
fit (core/member_host_door.mojo `_fit_steps` -> `_nested_stage`, lane RECONCILE) over what the META's C owner keeps
at construction: `member_host_nested_fit(record, nested.index, nested.keys, nested.values)` once per MetaNested,
into the META state's record before it is minted (the E1 kind lanes' admission; W1 MUST DO).

PREFIT (spec 3.3 `fitted: prefit`; lane w931, was CONTRACT DEVIATION p3-e0 "not here"): an admission clones a nested
estimator by its SETTINGS, always; the fit of an estimator handed in fitted (cv='prefit', SelectFromModel(prefit=True),
FrozenEstimator) is not a plan's. The state made on the plan ADOPTS it: core/member_host_params.mojo
`member_host_adopts` / `member_host_adopt_fitted` hand each fitted state's handle to the member (IMPORT
core/meta_words.mojo META_BLOCK_ADOPT), which copies it once (ensemble/ensemble_member.mojo THE ADOPTED ESTIMATORS). Such
a state NESTED in another meta-estimator (lane w931a) hands its fitted estimators to the nested clone's plan store entry
where scikit-learn's carrier keeps them (`meta_nested_of_state` keep; `meta_plan_give`), and every state made from that
entry adopts them there.

SECOND BINARY: this file is compiled only into the C library (it reads the C state table); it holds no state of its
own (the plan store is core/ensemble_member.mojo's, shared by name with a Python image: one lock).

Cost (AGENTS.md "Care"): everything here runs once per META construction, per nested estimator: one table read,
one member route (compile-time names), one capability call (the family's union; the kind mask is the record's), one
schema estimator read for a leaf's class type (its role), a list copy of the words, and for a nested META one locked copy per plan entry of its tree. Nothing per call, per fit
or per row. Serial by nature: the nested estimators of one META are a handful and each step is a metadata call.
"""
from core.abi.abi_core import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_kind_capabilities,
    MEMBER_OP_CAPABILITIES, MEMBER_CAN_CLASSIFIER, MEMBER_CAN_PREDICT, MEMBER_IGNORES_Y,
)
from core.member_labels import MemberLabels, member_labels_encode, member_labels_encode_columns
from core.member_handed_y import handed_label_columns, handed_labels  # lane w1143: `meta_admit_encode_there`
from core.device_route import DeviceRoute
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_text import schema_float_repr
from core.member_schema_types import SCHEMA_VALUE_NONE
from core.member_schema import _truthy  # the reader's truth of a value (a nested encoder's sparse_output)
from core.member_schema_types import SCHEMA_VALUE_BOOL, SCHEMA_VALUE_DICT  # audit doors-meta G: a nested class_weight dict
from std.memory import bitcast  # audit doors-meta G: a carried option word's bits
from model_selection.msel_split_spec_run import MselSplitSpec, MSEL_SPEC_NONE, msel_spec_grouped
# lane w32-meta (THE NESTED CV SPLITTER): a nested x_linear CV leaf's cv splitter, its spec minted for its plan
from model_selection.msel_split_spec_run import msel_spec_copy, msel_spec_mint, msel_spec_release
from core.meta_iterimp_words import II_OWNER_STORE, II_OWNER_HEAD  # an IterativeImputer plan's nested META copy
from core.seam_split import seam_split_spec_of_handle
from core.member_families import member_family_reads_splits
from model_selection.msel_member_splits import msel_record_cv, msel_record_sides
from model_selection.msel_split_spec_run import msel_sides_within  # `meta_admit_folds`
from core.member_schema_types import SCHEMA_PACK_WORD, SCHEMA_VALUE_ESTIMATOR
from core.member_schema_types import SCHEMA_VALUE_ESTIMATOR_LIST, SCHEMA_VALUE_TEXT  # `meta_pairwise`
from core.meta_words import META_PIPE_CLASSIFIER, META_PIPE_REGRESSOR
from ensemble.ensemble_member import meta_plan_specs
from core.member_families import (
    MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_TREE, MEMBER_FAMILY_FOREST, MEMBER_FAMILY_EXTRA_TREES,
)
from core.device_work_lock import device_work_at
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, member_route_column_name
from core.member_route_resolve import member_route
from ensemble.member_route_rows_meta import meta_route
from core.member_schema_types import SchemaEstimator, SchemaValue, SCHEMA_ESTIMATOR_CLASSIFIER
from core.member_schema_types import SCHEMA_SIZE_BASE  # lane w695b: `_nested_log_proba`
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_cache import schema_find_cached  # lane core-owed-f: a nested dict's option word
from core.member_schema_types import SCHEMA_PACK_FIT_OPTION  # lane core-owed-f
from core.member_state_entry import MemberStatePtr, member_state_find, MEMBER_STATE_LIBRARY
from core.member_state_table import member_state_find_held  # lane w60-live-state: a held nested state admitted again
from core.native_resolve import native_resolve_word
from core.native_unit_os_threads_run import native_unit_cores
from ensemble.ensemble_member import meta_plan_mint_with, meta_plan_clone, meta_plan_adopt, meta_plan_release
from ensemble.ensemble_member import meta_plan_lend  # lane nested-meta P3 a3: the nested lent array words
# lane w931a: THE GIVEN ESTIMATORS (a FrozenEstimator's, a prefit form's) of a plan store entry
from ensemble.ensemble_member import (
    META_ADOPTS_NONE, meta_plan_form, meta_plan_adopts, meta_form_given, meta_plan_give,
)
from core.meta_words import META_FROZEN, META_RFE_RENEW_CARRIER, META_RFE_PREFIT_FIT
from ensemble.ensemble_member import meta_plan_sources  # lane w22-meta: THE NESTED SEARCH RENEW's search handles
from ensemble.ensemble_member import meta_plan_selector_mark  # a nested RFECV's or SequentialFeatureSelector's state
# lane meta-cross (wave 6): THE NESTED META OF THE OTHER LIBRARY
from ensemble.ensemble_member import meta_plan_adopt_foreign
from core.column_forward import column_forward_owned, column_forward_clone, column_forward_free
from core.abi.abi_nested import MEMBER_LENT_NONE, MEMBER_LENT_EVAL_X, MEMBER_LENT_Y  # lane nested-meta P3 a3
from core.abi.abi_nested import MEMBER_CW_FORM_OPTION, MEMBER_CW_FORM_GIVEN, MEMBER_CW_FORM_TAIL  # lane nested-meta P3 b
from core.member_class_weight import member_cw_given_family  # the MEMBER_CW_GIVEN families' table (lane core-owed-e)
from core.member_plan_cw import member_nested_class_dict, member_plan_cw_spec  # lane nested-meta P3 b
from core.member_family_dummy import MEMBER_FAMILY_DUMMY
from core.member_label_one import member_label_one_carry  # lane w708c
from core.member_schema_types import SCHEMA_ESTIMATOR_REGRESSOR  # lane nested-meta: `meta_nested_lend`'s slot rule
# lane split-seams-a: the META words and types live in core/meta_words.mojo (moved unchanged; the shared code names
# them there without this file's members)
# THE SEED OF EVERY NESTED FIT (core/seed_fit_words.mojo): `meta_admit_plan` lists the nested estimators that draw
from core.seed_fit_words import SeedSpec, seed_fit_pack, seed_fit_streams, seed_stream_at
from ensemble.ensemble_member import meta_plan_seed_specs, meta_plan_seed_streams
from core.meta_words import (
    META_BAG_CLASSIFIER, META_BAG_REGRESSOR, META_ADA_CLASSIFIER, META_ADA_REGRESSOR,
)
# lane w969: the price of the nested fits (`_nested_price`)
from core.member_fit_work import (
    MemberNestedWork, MEMBER_CLONES_NONE, MEMBER_CLONES_CLASSES, MEMBER_CLONES_PAIRS, MEMBER_CLONES_CODES,
    MEMBER_CLONES_OUTPUTS,
)
from core.meta_words import (
    META_CALIBRATED, META_STACK_CLASSIFIER, META_STACK_REGRESSOR, META_OVR, META_OVO, META_ECOC, META_MULTI_REGRESSOR,
    META_CHAIN_CLASSIFIER, META_CHAIN_REGRESSOR, META_NUMBERED,
)
from ensemble.meta_more_run import ECOC_CODE_SIZE, CHAIN_CV
from ensemble.ensemble_member import META_ADA_COUNT, META_BAG_COUNT
from core.meta_words import (
    MetaNested, MetaAdmitFit, meta_admit_handle, META_ITERIMP, META_PARAM_COUNT, META_SEARCH_CLASSIFIER,
    META_SEARCH_REGRESSOR, meta_rfe_renews,
    meta_carrier_renews,  # lane w22-meta: THE NESTED SEARCH RENEW
    META_MULTI_CLASSIFIER, meta_carrier_compares, META_PARAM_SERVING, META_PARAM_RENEW_NESTED,
)
from core.abi.abi_core import MEMBER_GIL_FREE, MEMBER_GIL_DOOR, MEMBER_CAN_MULTI_OUTPUT  # `meta_numbered`

#: The C library's words for a nested estimator handle it cannot take (the C ABI's own refusals: no Python class
#: raises these, a Python caller hands objects).
comptime META_NESTED_NOT_NAMED = (
    "NotImplementedError: mojolearn core C API: a nested estimator must be made by name"
    " (mojolearn_estimator_new_named): a state made from raw words keeps no construction words to clone"
)


# `MetaNested` (one nested estimator, cloned for a META) moved unchanged to core/meta_words.mojo (lane split-seams-a:
# the shared code names it without this file's members); imported below


def _family_union(mut plan: MemberPlan) raises:
    """`plan.member.capabilities`: the family's union (MEMBER_OP_CAPABILITIES with no state). Once per nested
    estimator."""
    var probe = MemberCall(plan.route)
    plan.member.capabilities = member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)


def _own_meta_clone(mut nested: MetaNested, keep: Bool = False) raises:
    """THE OWNED CLONES (`keep`: `meta_nested_of_state`): a nested META's plan store entry (and every entry it names) deep-copied for this META
    (core/ensemble_member.mojo `meta_plan_clone`); the nested plan names the copy, which `nested.owned` holds until
    the META's entry adopts it. An IterativeImputer plan (24+ words) is tested BEFORE the six-word check (was after it:
    every IterativeImputer plan, e.g. each candidate of a GridSearchCV over an IterativeImputer base, was refused "a meta
    member takes six parameters"); its word 1 names its own entry (lane w35-core, core/meta_iterimp_words.mojo
    II_OWNER_STORE: its estimator's plan with the meta-estimator copy, cv splitter spec or foreign clone it owns) or 0,
    deep-copied here for this holder like any nested META's entry (the copy's plan is the one the owner reads: no
    tail word is rewritten). Once per nested META per construction."""
    if nested.plan.family != MEMBER_FAMILY_ENSEMBLE:
        return
    if len(nested.plan.params) >= 1 and Int(nested.plan.params[0]) == META_ITERIMP:
        var store = Int(nested.plan.params[II_OWNER_STORE]) if len(nested.plan.params) > II_OWNER_HEAD else 0
        if store != 0:
            var made = meta_plan_clone(store)
            nested.plan.params[II_OWNER_STORE] = Float64(made)
            nested.owned.append(made)
        return
    if len(nested.plan.params) != META_PARAM_COUNT:
        raise Error("mojolearn: internal error (please report it): a meta member takes " + String(META_PARAM_COUNT) + " parameters (kind, plan, soft or "
            + "passthrough, folds, worker bound, serving, the price of its nested fits)")
    var copy = meta_plan_clone(Int(nested.plan.params[1]), keep)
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


def meta_nested_of_handle(handle: Int, served_fit_words: Int = 0, search_ok: Bool = False,
                          carrier_ok: Bool = False, keep: Bool = False) raises -> MetaNested:
    """The clone of the nested C state `handle` (module note; `keep`: `meta_nested_of_state`). 0 is refused (None is the schema's NONE, read by the
    caller); a stale or made-up handle in the state table's words. `served_fit_words`: the fit option words the
    calling kind turns into its own words (bit k: option word k; `meta_nested_carry`). `search_ok`: the calling kind
    admits a nested search again at each of its fits (RFE: `meta_rfe_renew`; lane w22-meta: every ensemble carrier,
    ensemble/meta_admit_named.mojo `meta_carrier_renew`); a kind that admits nothing per fit refuses one.
    `carrier_ok` (lane w24-audit): the calling kind is a carrier whose renew walks a nested carrier of a search too
    (`meta_carrier_renew`). The clone's `source` is `handle`."""
    if handle == 0:
        raise Error("ValueError: mojolearn core C API: a nested estimator handle is 0 (pass None as NONE)")
    # lane w60-live-state (box job cpc1-0003, iterimp_meta_check row 7: set_params of a fitted
    # IterativeImputer(GridSearchCV(...)) refused "state <the search> is not a live member state"): a state whose C
    # caller freed it while another state HOLDS it (free-pending: an IterativeImputer, RFE or carrier holds the search
    # it renews per fit, core/member_state_ops.mojo `member_state_hold_callers`) is still whole, and the holder's own
    # remake by set_params (core/member_host_params.mojo `_set_plain`, from its record's values) admits it again, as
    # the renew itself reads it (`member_state_find_held`). A freed handle no state holds is refused as before. A live
    # handle pays nothing more (the held lookup runs only after the live one refused); once per nested estimator per
    # construction
    var nested = meta_nested_of_state(member_state_find_held(handle), served_fit_words, handle, search_ok, carrier_ok,
                                      keep)
    nested.source = handle  # lane w22-meta: a nested search is admitted again from this state at the carrier's fit
    return nested^


#: The tree families' SCHEMA fit flags (core/forest_member_run.mojo FM_FLAG_FIT_LOOP 2^20 | FM_FLAG_ONE_CLASS 2^21 =
#: FM_FIT_FLAGS_C_CLASSIFIER; restated: this light file imports no member run file). Every tree, forest and
#: extra-trees state made by name carries them (core/schema/tree.json "fit_flag", lane M-TREES): they are the
#: estimator's own constant, not an option a user set, and the Python door's nested members are fitted without them
#: too (its ensemble plans carry no record flags), so a META fitting the clone without them is what Python does.
comptime _TREE_SCHEMA_FIT_FLAGS = 3145728


#: Lane core-owed-f: every family whose standalone fit takes a class_weight dict is served nested (GIVEN or OPTION,
#: `meta_nested_carry`); this guards only an estimator whose own fit refuses a dict (was a c_pending refusal).
comptime META_NESTED_CW_DICT = (
    "TypeError: mojolearn core C API: a nested estimator's class_weight dict is not accepted, as its own fit"
    " refuses one: "
)


def _cw_option_word(name: String) raises -> Int:
    """The fit option word at which estimator `name`'s standalone fit takes a class_weight DICT (its schema param
    `class_weight` packed as a FIT OPTION: MEMBER_CW_DICT there, the table after it, core/member_host_door.mojo
    `_class_weight_table`), -1 when its schema has none (lane core-owed-f: one rule for the trees and the sequence
    classifiers, was the trees' word 1 by family). Once per nested estimator given a dict, per construction."""
    var index = schema_find_cached(name)
    if index < 0:
        return -1
    ref e = schema_estimator_ref(index)[]
    for j in range(len(e.params)):  # small-loop(the estimator's parameters, once per nested dict)
        if e.params[j].name == "class_weight":
            return e.params[j].index if e.params[j].pack == SCHEMA_PACK_FIT_OPTION else -1
    return -1


def meta_nested_carry(mut plan: MemberPlan, family: Int, name: String, fit_words: List[Float64], fit_flags: Int,
                      call_words: List[Float64], keys: List[String], values: List[SchemaValue],
                      served_fit_words: Int) raises:
    """THE NESTED FIT OPTIONS (audit doors-meta G, P3 a; was refused as C_PENDING): a nested estimator's fit option
    words and fit flags as its construction packed them, carried on its plan (`MemberPlan.fit_options` /
    `fit_flags`) so the META's member set hands them to every fit of it (core/member_set_run.mojo's worker, RFE's
    fit), as the estimator's standalone fit does (core/member_host_door.mojo `_fit_steps`: the constructor's words,
    the record's flags). The words a kind serves itself (`served_fit_words`, bit k: word k; Bagging / AdaBoost turn
    a tree's class_weight into their own words) are zeroed so nothing is applied twice; a tree, forest or extra-trees
    zero word is "none", so such a plan whose words are all zero carries none; the tree
    families' schema flags are left off, as the Python door fits its nested members without them
    (`_TREE_SCHEMA_FIT_FLAGS`). Lane nested-meta: its call-stage option words ride on the plan (`call_options`) and a
    class_weight DICT is kept as its spec (`cw_keys`, `cw_form`) for the META's fit to read over its labels; a dict
    of a family whose own fit refuses one stays refused (`META_NESTED_CW_DICT`). Once per nested estimator per
    construction."""
    if len(call_words) > 0:
        # its call-stage option words (spec C22; lane nested-meta P3 a2, were refused as META_NESTED_OPTIONS): handed
        # to every nested non-fit call by core/member_abi.mojo `member_call_options`, as its standalone call hands
        # them (core/member_host_door.mojo `_apply`); one copy per construction
        plan.call_options = call_words.copy()
    var zero_free = (family == MEMBER_FAMILY_TREE or family == MEMBER_FAMILY_FOREST
                     or family == MEMBER_FAMILY_EXTRA_TREES)
    var words = List[Float64](capacity=len(fit_words))
    var nonzero = False
    for k in range(len(fit_words)):  # small-loop(the option words of one nested estimator)
        var w = fit_words[k]
        if k < 62 and (served_fit_words & (1 << k)) != 0:
            w = 0.0  # the kind turns this word into its own words
        if bitcast[DType.uint64](w) != 0:
            nonzero = True
        words.append(w)
    # A class_weight DICT (lane nested-meta P3 b; was refused here as META_NESTED_CW_DICT for the tree families): its
    # keys and weights kept on the plan (core/member_plan_cw.mojo `member_plan_cw_spec`), read over the codes each fit
    # of a codes kind hands the nested estimator (ensemble/ensemble_member.mojo `_nested_cw_table`): the tree families'
    # table after their class_weight option word (FM_OPTION_CLASS_WEIGHT, word 1: the word Bagging / AdaBoost serve
    # as their own tail, `served_fit_words` bit 1), x_linear's MEMBER_CW_GIVEN table. A kind that fits its nested
    # estimator on the META's own labels refuses a plan with a dict in its own words (`cw_form` set). Lane
    # core-owed-f: every family whose standalone fit takes the dict as a FIT OPTION (MEMBER_CW_DICT at its option
    # word, the table after it: the trees at word 1, the sequence classifiers at word 23; `_cw_option_word`) is served
    # by that one OPTION form, as every MEMBER_CW_GIVEN family is by GIVEN. The refusal (`META_NESTED_CW_DICT`) is left
    # only for an estimator whose standalone fit refuses a dict too: every other family (no class_weight, or a
    # class_weight that is not a dict: the sequence regressors' "class_weight is for classifiers"); its own schema
    # refuses the dict before a state exists, so the refusal here is a guard for a plan built by hand.
    if name == "TfidfTransformer" or name == "CountVectorizer" or name == "TfidfVectorizer" or name == "HashingVectorizer":
        plan.answers_sparse = True  # (whatever its parameters, as scikit-learn's)
    if name == "OneHotEncoder" or name == "RandomTreesEmbedding":
        plan.answers_sparse = True  # (sparse_output's default; the value, where given, is read below)
    for k in range(len(keys)):  # small-loop(the nested estimator's named values)
        if keys[k] == "sparse_output":
            plan.answers_sparse = _truthy(values[k])  # (an encoder: `MemberPlan.answers_sparse`)
        if keys[k] == "sparse" and values[k].kind == SCHEMA_VALUE_BOOL and name == "MissingIndicator":
            plan.answers_sparse = values[k].number != 0.0
        if keys[k] == "class_weight" and values[k].kind == SCHEMA_VALUE_DICT:
            var option_word = -1 if member_cw_given_family(family) else _cw_option_word(name)
            if option_word >= 0:
                # the word a kind serves as its own tail (Bagging / AdaBoost: the trees' word 1) is TAIL
                var served = option_word < 62 and (served_fit_words & (1 << option_word)) != 0
                plan.cw_form = MEMBER_CW_FORM_TAIL if served else MEMBER_CW_FORM_OPTION
                plan.cw_word = option_word
            elif member_cw_given_family(family):
                # nested-meta AUDIT C: under a kind that serves class_weight as its own tail (Bagging / AdaBoost,
                # `served_fit_words` bit 1: the dict's weights become the caller rows, `_tree_class_rows`), the tail
                # alone weighs it (a dict packs no word for these families, core/member_schema.mojo `_union`, so the
                # fit is then unweighted by class): a GIVEN table as well would weigh every row twice. Lane
                # core-owed-e: every MEMBER_CW_GIVEN family (x_linear, SGD, LogisticRegression, LinearSVC, SVC; was
                # x_linear only, the other four refused as META_NESTED_CW_DICT though their fits read the table). The
                # plan's table is in the member's reading dtype (`MemberPlan.cw_given`, core/member_abi.mojo
                # `MemberCwGiven`, the standalone fit's holder): float64 for SVC / LogisticRegression / LinearSVC,
                # so a nested fit takes its standalone fit's words (lane core-owed-f)
                plan.cw_form = MEMBER_CW_FORM_TAIL if (served_fit_words & 2) != 0 else MEMBER_CW_FORM_GIVEN
            else:
                raise Error(String(META_NESTED_CW_DICT) + name)
            plan.cw_keys = member_plan_cw_spec(values[k])
    if (family == MEMBER_FAMILY_DUMMY and name == "DummyClassifier") or name == "RadiusNeighborsClassifier":
        # its constant, or the label it gives a query without a neighbour, matched to the classes of each fit as a dict is (core/member_plan_cw.mojo)
        var constant = member_nested_class_dict(keys, values)
        if constant.kind == SCHEMA_VALUE_DICT:
            plan.cw_form = MEMBER_CW_FORM_GIVEN
            plan.cw_keys = member_plan_cw_spec(constant)
    member_label_one_carry(family, plan.kind, words)  # lane w708c: a RidgeClassifierCV's `scoring` reads the label 1
    if len(words) > 0 and (nonzero or not zero_free):
        plan.fit_options = words^
    plan.fit_flags = (fit_flags & ~_TREE_SCHEMA_FIT_FLAGS) if zero_free else fit_flags


def _cv_word(name: String) raises -> Int:
    """The plan word at which estimator `name` packs its `cv` (its schema param `cv` packed as a WORD: RidgeCV 3,
    LassoCV / ElasticNetCV 6, LogisticRegressionCV 4, core/schema/xlinear.json; TargetEncoder 7, core/schema/prep.json),
    -1 when it has none. Once per such nested estimator per admission."""
    var index = schema_find_cached(name)
    if index < 0:
        return -1
    ref e = schema_estimator_ref(index)[]
    for j in range(len(e.params)):  # small-loop(the estimator's parameters, once per nested estimator)
        if e.params[j].name == "cv":
            return e.params[j].index if e.params[j].pack == SCHEMA_PACK_WORD else -1
    return -1


def meta_base_cv(entry: MemberStatePtr, plans: List[MemberPlan], ne: SchemaEstimator) raises -> List[MselSplitSpec]:
    """The splits the base of the search `entry` cross-validates by (`meta_nested_cv`'s spec, which the search's first
    nested plan names until its first fit puts the candidates' there), for the candidates cloned from the base's named
    values: folds given to the base's state one by one are in no value, and a splitter's handle may have been freed since.
    Empty when the base has none. Read out of the plan at the first fit and kept in the search's own record (`cv_spec`,
    which no other meta-estimator's holds; a spec of no kind: the base has none), so a refit reads the base's and never the
    best candidate's. Once per fit of a search over an estimator that cross-validates itself."""
    ref kept = entry[].record.cv_spec
    if len(kept) == 0:
        var spec = MselSplitSpec()
        var word = _cv_word(ne.name)
        if len(plans) > 0 and word >= 0 and word < len(plans[0].params) and plans[0].params[word] < 0.0:
            spec = msel_spec_copy(Int(-plans[0].params[word]))
        kept.append(spec^)
    if kept[0].kind == MSEL_SPEC_NONE:
        return List[MselSplitSpec]()
    return kept.copy()


def meta_same_cv(base_keys: List[String], base_values: List[SchemaValue], keys: List[String],
                 values: List[SchemaValue]) -> Bool:
    """Whether a candidate's named `cv` is its base's (its dict gave it no other): it then splits by `meta_base_cv`'s, and
    else by its own value. Once per candidate of such a search per fit."""
    var b = _cv_at(base_keys)
    var o = _cv_at(keys)
    var base_none = b < 0 or base_values[b].kind == SCHEMA_VALUE_NONE  # (not given is None)
    var own_none = o < 0 or values[o].kind == SCHEMA_VALUE_NONE
    if base_none or own_none:
        return base_none and own_none
    ref base = base_values[b]
    ref own = values[o]
    if own.kind != base.kind or own.integer != base.integer or len(own.handles) != len(base.handles):
        return False
    return len(own.handles) == 0 or own.handles[0] == base.handles[0]


def _cv_at(keys: List[String]) -> Int:
    """Where the named value `cv` is; -1 when it was not given."""
    for k in range(len(keys)):  # small-loop(an estimator's named values)
        if keys[k] == "cv":
            return k
    return -1


def meta_nested_cv(mut nested: MetaNested, family: Int, keys: List[String], values: List[SchemaValue],
                   held: List[MselSplitSpec]) raises:
    """THE NESTED CV SPLITTER (lane w32-meta; parity_a members rows 6, 7): a nested estimator that cross-validates in its
    own fit (core/member_families.mojo `member_family_reads_splits`: RidgeCV, LassoCV, ElasticNetCV, LogisticRegressionCV,
    RidgeClassifierCV, OrthogonalMatchingPursuitCV, MultiTask*CV, GraphicalLassoCV, TargetEncoder) and whose `cv` is a
    splitter handle (a native splitter, or explicit (train, test) pairs given as the `_IterableCV` splitter), or whose folds
    were given to its state one by one, is fitted by the META's member set, RFE or a search's folds
    through `member_call`, where no door hands it MEMBER_SPLITS_GIVEN rows, and its cv word was never packed for a
    handle (core/member_schema.mojo `_put_handle`): it would be fitted with another cv. Here the splitter's spec (`held`:
    what the state's own fit would split by, model_selection/msel_member_splits.mojo `msel_record_cv`, so a splitter freed
    after its construction still counts; else read from the live handle in `values`) is minted into the splitter spec store
    and minus its handle written into the plan's cv word (`_cv_word`), which each of those members reads
    (`msel_word_splits`; x_linear/xlinear_member.mojo `_cv_sides`), so every fit of the clone splits ITS rows by that cv, as
    scikit-learn's clone of the estimator does. `nested.cv_spec` owns the handle until `meta_admit_plan` hands it to
    the META's plan store entry. A splitter handle that is no live state and was not captured is refused in words
    (never fitted with another cv). Four compares for every other family; once per such nested estimator per
    admission."""
    if not member_family_reads_splits(family):
        return
    var splitter = 0
    for k in range(len(keys)):  # small-loop(the nested estimator's named values)
        if keys[k] == "cv" and values[k].kind == SCHEMA_VALUE_ESTIMATOR and len(values[k].handles) > 0:
            splitter = Int(values[k].handles[0])
    if splitter == 0 and len(held) == 0:
        return  # cv None or an integer: the words the construction packed
    var word = _cv_word(nested.name)
    if word < 0 or word >= len(nested.plan.params):
        return
    var spec = MselSplitSpec()
    if len(held) > 0:
        spec = held[0].copy()
    else:
        try:
            spec = seam_split_spec_of_handle(splitter)
        except error:
            raise Error("ValueError: mojolearn core C API: the cv splitter of the nested " + nested.name + " is no live "
                + "splitter state (" + String(error) + "): keep it until the meta-estimator's fit")
    if spec.kind == MSEL_SPEC_NONE:
        return
    var handle = msel_spec_mint(spec)
    if nested.cv_spec != 0:
        msel_spec_release(nested.cv_spec)  # a second call on the same clone: the newer spec stands
    nested.cv_spec = handle
    nested.cv_word = word
    nested.plan.params[word] = -Float64(handle)


def _nested_log_proba(mut nested: MetaNested) raises:
    """THE NESTED CLASS'S OWN predict_log_proba (lane w695b; core/member_abi.mojo MemberPlan.log_proba_op): its schema
    method's operation, family query and output dtype, kept on the clone's plan so a META whose predict_log_proba is
    its final estimator's asks that method (scikit-learn's RFE, Pipeline and searches call
    `estimator_.predict_log_proba`: LinearDiscriminantAnalysis and the naive Bayes classes answer it in the log
    domain, finite where a float32 probability is 0; the log of predict_proba answered -inf there:
    identity.x-prep-score-edges-rfe-methods.log-proba). Taken only for a method the class always has
    (`available_when` -1: a conditional one keeps the META's log of predict_proba, which refuses in predict_proba's
    words), that the C functions serve, that is a family query sized as its base operation's method (the shape of
    predict_proba, which the META's output was sized by) and has one output. Once per nested estimator per
    construction: a scan of the class's few methods, in place; nothing at a fit or a call."""
    if nested.index < 0:
        return
    ref e = schema_estimator_ref(nested.index)[]  # read in place
    for m in range(len(e.methods)):  # small-loop(the nested class's methods, once per nested estimator)
        if e.methods[m].name == "predict_log_proba":
            if (e.methods[m].available_when < 0 and e.methods[m].c_pending.byte_length() == 0
                    and e.methods[m].query >= 0 and e.methods[m].size_rule == SCHEMA_SIZE_BASE
                    and len(e.methods[m].out_names) <= 1):
                nested.plan.log_proba_op = e.methods[m].op
                nested.plan.log_proba_query = e.methods[m].query
                nested.plan.log_proba_dtype = e.methods[m].output_dtype
            return


def meta_nested_of_state(entry: MemberStatePtr, served_fit_words: Int = 0, handle: Int = 0,
                         search_ok: Bool = False, carrier_ok: Bool = False, keep: Bool = False) raises -> MetaNested:
    """`keep` (lane w931a): the calling kind fits the nested estimator itself, not a clone of it, in scikit-learn (a
    Pipeline's steps, a FeatureUnion's entries), so a prefit form (SelectFromModel(prefit=True), cv='prefit') keeps the
    fitted estimators it was given; any other carrier clones it, and a clone is unfitted there too, but a
    FrozenEstimator's. The clone of the nested C state `entry` holds (module note): this library's route of its family and kind, its
    construction words, its record's kind-exact mask, class name and named values; a nested META's plan store entry
    deep-copied (`owned`); a leaf's fit option words and flags carried on its plan (`meta_nested_carry`). Refusals
    in words: another library's state, a state not made by name, a search under a kind that renews none. Lane meta-cross: a nested META made by the other library this one forwards to (`handle`, the caller's
    state handle of `entry`) is cloned THERE (`_meta_nested_foreign`), not refused."""
    var family = entry[].family
    if not entry[].record.named():
        raise Error(META_NESTED_NOT_NAMED)
    # (a nested META has no option words of its own: no ensemble class packs one, core/schema's ENSEMBLE files; a leaf's
    # are carried below, `meta_nested_carry`)
    # a state with LENT ARRAYS (aux_lent, D11; spec 9.4 E0 item): lent to every nested fit (lane nested-meta P3 a3): its
    # words copied once below (`meta_nested_lend`)
    # AN IterativeImputer (a Pipeline's step, a FeatureUnion's or a ColumnTransformer's entry): a state of its own entry
    # (x_prep/meta_iterimp_owner.mojo), not of ensemble_member_v2, so its plan is the state's own, entry, route and words,
    # and `_own_meta_clone` copies the store entry its word 1 names, as for a search's candidate over one. A carrier that
    # asks a predict refuses it by its mask (fit and transform)
    var imputer = family == MEMBER_FAMILY_ENSEMBLE and entry[].record.kind == META_ITERIMP
    # A SEARCH as a nested estimator, of EVERY kind (lane w22-meta, THE NESTED SEARCH RENEW; lane w4-core-owed served
    # it for an RFE only and refused it elsewhere): its state's plan is the one its LAST fit (or its construction)
    # minted; the clone made here carries that plan for the outer admission's reading (mask, type, a dotted getter's
    # path) and `source` names the state, and the outer kind admits the search again at each of ITS fits from the
    # search's settings and that fit's labels (model_selection/meta_admit_search.mojo `meta_search_fresh_plan`: an
    # RFE's `meta_rfe_renew`, every other carrier's ensemble/meta_admit_named.mojo `meta_carrier_renew`, a search's
    # own `_search_admit` over a search base), as scikit-learn fits a clone of the search inside the carrier. The
    # carrier is marked to renew by `meta_admit_named` (core/meta_words.mojo META_PARAM_RENEW_NESTED). Every ensemble
    # carrier passes `search_ok` (Voting, Stacking, OneVsRest, Calibrated, MultiOutput, Bagging, the selectors, a
    # search); a kind outside that renew (the causal learners, whose member fits its nested plans as admitted) still
    # refuses one in words, as it would fit the search's last candidates
    if family == MEMBER_FAMILY_ENSEMBLE and not search_ok and (entry[].plan.kind == META_SEARCH_CLASSIFIER
                                                               or entry[].plan.kind == META_SEARCH_REGRESSOR):
        raise Error("NotImplementedError: mojolearn core C API: a search is not taken as the nested estimator of "
            + "this meta-estimator, which admits nothing at its fit and would fit the search's last candidates: "
            + entry[].record.name)
    # A CARRIER OF A NESTED SEARCH as a nested estimator (lane w24-audit; lane w22-meta refused it at every depth):
    # taken by a carrier that renews (`carrier_ok`: Voting, Stacking, OneVsRest, Calibrated, MultiOutput, Bagging,
    # AdaBoost), whose fit-time admission walks its copied entry down the carrier chain and admits every nested search
    # again for that fit (ensemble/meta_admit_named.mojo `meta_carrier_renew`, bounded depth; lane w1001: one an output
    # below a MultiOutputClassifier, and the cross-validation of an RFECV and a SequentialFeatureSelector). Refused in
    # words under a kind that renews nothing per fit (the causal learners): it would fit the nested search's last
    # candidates
    # (lane w971: a carrier of a frozen classifier alone (`meta_carrier_compares`) admits nothing again: it nests like any
    # meta-estimator)
    # (lane w978; round r51: four verify tests of lane w975, cross_val_score of a Voting, a Stacking, a Bagging and a
    # Pipeline over a search, were refused below): a SEARCH over a carrier of a search passes `carrier_ok` too
    # (model_selection/meta_admit_search_make.mojo): each of its fits admits its candidates again and renews every
    # search below them for that fit (model_selection/meta_admit_search.mojo `_candidate_renewed`), as scikit-learn
    # fits a clone of the carrier, search and all, a fold
    var carrier = family == MEMBER_FAMILY_ENSEMBLE and meta_carrier_renews(entry[].plan)
    # (lane w931a: a SelectFromModel(prefit=True) renews nothing, its fit fits nothing: it nests like any selector. Lane
    # w983: an RFE and a SelectFromModel over a search nest like any other carrier of one)
    var selects = (family == MEMBER_FAMILY_ENSEMBLE and meta_rfe_renews(entry[].plan)
                   and entry[].plan.params[2] == META_RFE_RENEW_CARRIER)
    if carrier and (not carrier_ok or (selects and handle <= 0)):
        raise Error("NotImplementedError: mojolearn core C API: a meta-estimator over a search, an RFECV and a "
            + "SequentialFeatureSelector are not taken as the nested estimator of this meta-estimator, which admits "
            + "nothing at its fit and would fit the search's last candidates: " + entry[].record.name)
    var plan = MemberPlan()
    if imputer:
        plan = entry[].plan.copy()
    elif family == MEMBER_FAMILY_ENSEMBLE:
        plan = meta_route(family, MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, -1)
    else:
        plan = member_route(family, entry[].record.kind, MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, -1)
    # THE NESTED CLONE IS THIS LIBRARY'S (module note): the state's member entry is this library's compile of it. A
    # leaf's plan comes from `member_route`, which a split library answers from the family's unit (the address every
    # state of that family was minted with, in whichever unit this runs); a nested META's from `meta_route`, which
    # names THIS image's `ensemble_member_v2`: in a split library every unit that compiles this module (trees'
    # explain, conformal, ...) has its own copy, so a META is told apart by the library word it was minted with
    # (core/member_state_table.mojo MEMBER_STATE_LIBRARY, the same in every image of one library; audit of lane
    # split-wiring, 2026-12-09). Every ENSEMBLE state but the IterativeImputer owner (refused above) is minted on
    # ensemble_member_v2, so the single library refuses the same handles as before. Once per nested estimator.
    var foreign = False
    if family == MEMBER_FAMILY_ENSEMBLE:
        foreign = entry[].library != MEMBER_STATE_LIBRARY
    elif entry[].library != MEMBER_STATE_LIBRARY:
        # lane capi-root2 (item 3; dev-cpu-audit A5 remainder): a LEAF made by another Mojolearn library in this process
        # (device='cpu': the CPU column's library; numeric_mode='identical' in a fast library: that column's identical
        # one), reached only from a construction whose nested estimators are of both libraries (capi `_nested_of`'s
        # foreign_ok; any other resolve answers no estimator for it). The old package ran each estimator of a
        # Pipeline / search / ensemble on its own device: the clone keeps THAT library's member entry and route (its
        # compiled member, loaded for the life of the process: core/column_forward.mojo never closes a library), so
        # every nested call runs that library's code on that library's state words; the meta-estimator's own work
        # stays here. One compare per nested estimator per construction
        plan.member = entry[].plan.member
        plan.route = entry[].plan.route
    else:
        foreign = native_resolve_word(plan.member.entry.call) != native_resolve_word(entry[].plan.member.entry.call)
    if foreign:
        if family == MEMBER_FAMILY_ENSEMBLE and handle > 0 and column_forward_owned(entry[].library):
            # THE NESTED META OF THE OTHER LIBRARY (lane meta-cross, wave 6; designed by lane core11 item 5; AGENTS.md
            # part 4 "No release without CPU and GPU working": the old package served it, 216b2387dc
            # bindings/trees_meta_device_door.mojo: with the meta-estimator's device None "each member keeps the device
            # it names", so a nested meta-estimator made with device='cpu' ran on the CPU image with its members).
            # Served through the other library's C entries only (`_meta_nested_foreign`, module note THE NESTED META OF
            # THE OTHER LIBRARY): no plan store entry crosses libraries and each library frees only what it made
            var other = _meta_nested_foreign(entry, handle)
            other.plan.answers_sparse = entry[].plan.answers_sparse
            return other^
        # a META of a library this one does not forward to, a leaf this library's route does not name, a handle not
        # given (a caller holding only the table entry): refused in the C library's words, as before
        raise Error("ValueError: mojolearn core C API: the nested " + entry[].record.name + " was made by another "
            + "core library; a meta-estimator takes nested meta-estimators made by its own library ("
            + member_route_column_name() + ")")
    plan.kind = entry[].plan.kind
    if family == MEMBER_FAMILY_ENSEMBLE:
        # a META state's owner keeps its admitted plan, six words and all (`meta_admit_plan`; its free reads them:
        # `meta_admit_release(entry.plan)`)
        plan.params = entry[].plan.params.copy()
        plan.answers_sparse = entry[].plan.answers_sparse
    else:
        # a leaf state's construction words: the schema's words after `member_route_words`, what its NEW read
        plan.params = entry[].record.words.copy()
        # its fit option words and fit flags, carried to every nested fit (audit doors-meta G; were refused)
        meta_nested_carry(plan, family, entry[].record.name, entry[].record.fit_words, entry[].record.fit_flags,
                          entry[].record.call_words, entry[].record.keys, entry[].record.values, served_fit_words)
    plan.classes = 0
    _family_union(plan)
    var nested = MetaNested(plan^, entry[].record.mask)
    if family != MEMBER_FAMILY_ENSEMBLE:
        # THE CLASS'S TYPE (audit p3-e0-audit): the door matches a leaf by its class's estimator type
        # (bindings/member_ensemble_boundary_door.mojo:433 `plan["classifier"]`), not by the kind's bit: a
        # SelectKBest(f_classif) kind carries MEMBER_CAN_CLASSIFIER (x_prep/select_member.mojo) and is a
        # transformer. The schema role is the C library's word for that type (C23). Once per nested estimator, read
        # from the estimator built once per binary (lane schema-compact: was a whole build of the table entry, every
        # param, method and text, per nested estimator per admission)
        nested.type_classifier = schema_estimator_ref(entry[].record.index)[].role == SCHEMA_ESTIMATOR_CLASSIFIER
    nested.index = entry[].record.index
    nested.name = entry[].record.name.copy()
    nested.keys = entry[].record.keys.copy()
    nested.values = entry[].record.values.copy()
    # its cv splitter or its given folds (lane w32-meta, THE NESTED CV SPLITTER): a few family compares for every other leaf
    if member_family_reads_splits(family):
        meta_nested_cv(nested, family, entry[].record.keys, entry[].record.values, msel_record_cv(entry[].record))
    if len(entry[].record.aux_parts) > 0:
        # its lent array words (lane nested-meta P3 a3): the record's own float32 copy copied once for the META (the
        # caller may free its handle at once), lent to every nested fit as its standalone fit lends them (`_aux_lend`;
        # an EMPTY array given is lent too, as 0 rows: the test is the parts)
        meta_nested_lend(nested, entry[].record.aux.copy(), entry[].record.aux_parts, entry[].record.role,
                         entry[].record.aux_eval_x)
    _own_meta_clone(nested, keep)
    if selects:
        # the state whose settings each fit of the meta-estimator around it reads (`meta_plan_selector_state`)
        try:
            meta_plan_selector_mark(Int(nested.plan.params[1]), handle)
        except error:
            meta_nested_release(nested)
            raise error^
    if family == MEMBER_FAMILY_ENSEMBLE and not imputer:
        # lane w931a (THE GIVEN ESTIMATORS): a FrozenEstimator's fitted estimator goes with every clone of it; a prefit
        # form's with `keep` only. One word read for any other nested meta-estimator
        try:
            meta_plan_give(Int(nested.plan.params[1]), entry[].state, entry[].record.labels, keep)
        except error:
            meta_nested_release(nested)
            raise error^
        if keep and (Int(nested.plan.params[0]) == META_FROZEN or (
                meta_rfe_renews(nested.plan) and nested.plan.params[2] == META_RFE_PREFIT_FIT)):
            nested.mask |= MEMBER_IGNORES_Y  # its fit changes nothing and reads no y (scikit-learn's `fit(X, y=None)`)
    return nested^


def _meta_nested_foreign(entry: MemberStatePtr, handle: Int) raises -> MetaNested:
    """THE NESTED META OF THE OTHER LIBRARY (lane meta-cross, wave 6; module note): the nested META state `handle`
    (`entry`), made by library L (the CPU column's, or this column's identical one: `column_forward_owned` of its word),
    cloned BY L: H = L's mojolearn_estimator_clone(handle) (core/column_forward.mojo `column_forward_clone`; L runs its
    settings hand-over and deep-copies its own plan store entry). The nested plan carries H's member (L's
    ensemble_member_v2), route and six NEW words (naming L's entry), as a foreign leaf's plan carries its library's
    member and route; THIS library never copies, walks or frees L's entry. The clone is marked in `owned` as -H
    (`_FOREIGN_MARK`): `meta_admit_plan` hands it to the META's entry (MetaPlanSlot.foreign), which frees it in L with
    itself and clones it in L again with itself; a failed admission frees it in L (`meta_nested_release`). The META's
    record keeps the nested settings (index, name, values) as for any nested estimator. Once per such nested
    estimator per construction: one forwarded clone and one table read.
    WHAT CROSSES THE LIBRARY BOUNDARY, per call path: construction: `handle` in, H and its family word out (the
    forwarded clone); every nested fit / call / free of a per-fit nested state: L's member entry called with L's NEW
    words and the call's array descriptors (MemberCall: addresses and int64 words), as for a foreign leaf; release:
    H and its family to L's mojolearn_member_free; clone of the META: H to L's mojolearn_estimator_clone. Nothing
    else: no plan entry, record or buffer of L is copied into this library's stores."""
    var library = entry[].library
    var kind = entry[].plan.kind
    var mask = entry[].record.mask
    var index = entry[].record.index
    var name = entry[].record.name.copy()
    var keys = entry[].record.keys.copy()
    var values = entry[].record.values.copy()
    var made = column_forward_clone(library, handle)
    try:
        var clone = member_state_find(made)
        var plan = meta_route(MEMBER_FAMILY_ENSEMBLE, MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, -1)
        plan.member = clone[].plan.member
        plan.route = clone[].plan.route
        plan.kind = kind
        plan.params = clone[].plan.params.copy()  # the six words naming L's entry, read only by L's member
        plan.classes = 0
        _family_union(plan)  # L's member answers its family's union (as a foreign leaf's does)
        var nested = MetaNested(plan^, mask)
        nested.index = index
        nested.name = name^
        nested.keys = keys^
        nested.values = values^
        nested.owned.append(_FOREIGN_MARK * made)
        return nested^
    except error:
        column_forward_free(library, MEMBER_FAMILY_ENSEMBLE, made)
        raise error^


# (lane final-core: `meta_nested_device_check` moved unchanged to core/meta_nested_device.mojo, so the C root, which
# imports no family module, calls it from its construction and set_params)


#: THE NESTED META OF THE OTHER LIBRARY in `MetaNested.owned` (lane meta-cross): a plan store entry this library
#: cloned is a positive handle; the other library's C state the nested plan runs on is kept as its handle times this
#: mark (handles are positive), so every holder of `owned` (a search's candidate slots copy it whole) carries it, and
#: `meta_admit_plan` / `meta_nested_release` tell the two apart with one sign test.
comptime _FOREIGN_MARK = -1


def _free_owned(owned: Int):
    """One `MetaNested.owned` word given back: a plan store entry released here, the other library's state freed
    there (core/column_forward.mojo `column_forward_free`). Never raises."""
    if owned > 0:
        meta_plan_release(owned)
        return
    var h = _FOREIGN_MARK * owned
    try:
        var held = member_state_find(h)
        column_forward_free(held[].library, held[].family, h)
    except:
        pass  # already gone


def meta_nested_lend(mut nested: MetaNested, var aux: List[Float32], parts: List[Int], role: Int, eval_x: Bool):
    """THE NESTED LENT ARRAYS (lane nested-meta P3 a3): `aux` (a nested estimator's float32 aux words, `parts` per
    array [aux index, first word, rows, cols] as core/member_host_door.mojo `_aux_copy` writes them) kept on the clone,
    with the view's shape and slot on its plan by `_aux_view`'s rule (ONE array in its own shape, several end to end
    as 1 x total; `call.eval_x` for a regressor or classifier or an eval_x aux slot, else `call.y`). The words move
    into the META's plan store entry at `meta_admit_plan`; the plan then names them by address. Once per nested
    estimator with lent arrays per construction."""
    var rows = 1
    var cols = len(aux)
    if len(parts) == 4:
        rows = parts[2]
        cols = parts[3]
    nested.plan.lent_rows = rows
    nested.plan.lent_cols = cols
    if role == SCHEMA_ESTIMATOR_REGRESSOR or role == SCHEMA_ESTIMATOR_CLASSIFIER or eval_x:
        nested.plan.lent_slot = MEMBER_LENT_EVAL_X
    else:
        nested.plan.lent_slot = MEMBER_LENT_Y
    nested.aux = aux^


def meta_nested_release(mut nested: MetaNested):
    """A failed admission's cleanup: the plan store entries cloned for `nested` go (never raises). After
    `meta_admit_plan` the META's entry owns them and `owned` is empty."""
    for i in range(len(nested.owned)):  # small-loop(the clones of one nested META: one)
        _free_owned(nested.owned[i])  # lane meta-cross: the other library's clone freed there
    nested.owned = List[Int]()
    if nested.cv_spec != 0:
        msel_spec_release(nested.cv_spec)  # lane w32-meta: its minted cv splitter spec, not adopted by an entry
        nested.cv_spec = 0


def meta_nested_keep_settings(mut nested: List[MetaNested]):
    """THE DOOR'S REFUSAL FIRST keeps the settings (native-fix3, 2026-12-09; native check core_state_check
    test_meta_clone_is_made_from_settings: a BaggingRegressor over a LinearRegression handle is refused first, its
    clones were released and the list emptied, so the META kept no copy of the nested settings and its clone, save and
    get_params failed once the caller freed the handle, against capi/mojolearn_core.h THREADS "once the construction
    returns it shares no state with the handles it was given"). Each entry's plan store clones are released (as
    `meta_nested_release`) and its plan dropped; its class index, name and values stay, marked `settings_only`, for the
    META's record (core/member_host_params.mojo `member_host_meta_new_named`). Never raises. Once per refused
    construction (a refusal path only)."""
    for u in range(len(nested)):  # small-loop(the clones made before the refusal)
        meta_nested_release(nested[u])
        nested[u].plan = MemberPlan()
        nested[u].settings_only = True


def _pairwise_leaf(name: String, key: String, value: SchemaValue) -> Bool:
    """Whether the named value `key` makes the estimator class `name`, no meta-estimator, read a precomputed matrix by
    scikit-learn's tag. Five classes take metric='precomputed' (or its like) and carry no such tag there."""
    if value.kind != SCHEMA_VALUE_TEXT or not (key == "kernel" or key == "metric" or key == "affinity"
                                               or key == "dissimilarity"):
        return False
    if value.text != "precomputed" and not (key == "affinity" and value.text == "precomputed_nearest_neighbors"):
        return False
    return not (name == "Isomap" or name == "HDBSCAN" or name == "OPTICS" or name == "AgglomerativeClustering"
                or name == "FeatureAgglomeration")


def meta_pairwise(name: String, family: Int, kind: Int, keys: List[String], values: List[SchemaValue]) raises -> Bool:
    """scikit-learn's `get_tags(estimator).input_tags.pairwise` of the estimator class `name` with these named values: a
    KernelCenterer, a kernel, metric or affinity that is 'precomputed' (`_pairwise_leaf`), or that of the estimator a
    search, a OneVsRest and a OneVsOne wrap and of a Pipeline's first step, the meta-estimators that hand the tag on. Such
    an estimator is fitted on X[rows][:, rows] and answers from X[:, rows] (`_safe_split`, `pairwise_indices_`). A few
    named values, once per construction or per candidate of a fit."""
    var below = _pairwise_step(name, family, kind, keys, values)
    while below > 0:  # small-loop(the estimators one inside another)
        try:
            var at = member_state_find_held(below)
            below = _pairwise_step(at[].record.name, at[].plan.family, at[].plan.kind, at[].record.keys, at[].record.values)
        except:
            return False  # (freed and held by nobody: a precomputed matrix is then refused as not square, never misread)
    return below == _PAIRWISE


comptime _PAIRWISE = -1  # `_pairwise_step`: the estimator reads a precomputed matrix


def _pairwise_step(name: String, family: Int, kind: Int, keys: List[String], values: List[SchemaValue]) -> Int:
    """One estimator of `meta_pairwise`: _PAIRWISE, 0 for one that reads features, or the handle of the estimator below it
    that decides. It reads the named values where they lie."""
    if family != MEMBER_FAMILY_ENSEMBLE:
        if name == "KernelCenterer":
            return _PAIRWISE
        for i in range(len(keys)):  # small-loop(one estimator's named values)
            if _pairwise_leaf(name, keys[i], values[i]):
                return _PAIRWISE
        return 0
    var below = 0
    for i in range(len(keys)):  # small-loop(one estimator's named values)
        if kind == META_PIPE_CLASSIFIER or kind == META_PIPE_REGRESSOR:
            if keys[i] == "steps" and values[i].kind == SCHEMA_VALUE_ESTIMATOR_LIST and len(values[i].handles) > 0:
                below = Int(values[i].handles[0])
        elif (kind == META_SEARCH_CLASSIFIER or kind == META_SEARCH_REGRESSOR or kind == META_OVR or kind == META_OVO):
            if keys[i] == "estimator" and values[i].kind == SCHEMA_VALUE_ESTIMATOR:
                below = Int(values[i].integer)
    return max(below, 0)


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


def meta_seeds_nested_fits(kind: Int) -> Bool:
    """Whether a META kind takes its nested fits' seeds by THE SEED OF EVERY NESTED FIT (core/seed_fit_words.mojo):
    every kind but a search (its fit-time admission lists its candidates itself: model_selection/meta_admit_search.mojo
    `_seed_specs`), Bagging and AdaBoost (each member's random_state is set from the META's own, as scikit-learn's
    `_set_random_states` sets it: a stream the member names is never drawn) and IterativeImputer (its own box).
    A Bagging or an AdaBoost of a nested META with streams below it lists that META all the same (`_seed_spec_add`
    meta_only): its fit gives member u the keys of its OWN seed (ensemble/ensemble_member.mojo `_streams_below_seeded`),
    never the streams'."""
    return not (kind == META_SEARCH_CLASSIFIER or kind == META_SEARCH_REGRESSOR or kind == META_BAG_CLASSIFIER
                or kind == META_BAG_REGRESSOR or kind == META_ADA_CLASSIFIER or kind == META_ADA_REGRESSOR
                or kind == META_ITERIMP)


def _seed_spec_add(n: MetaNested, u: Int, mut specs: List[SeedSpec], mut streams: List[Int], meta_only: Bool):
    """Nested estimator `u`'s spec (core/seed_fit_words.mojo `SeedSpec`) appended when its fits draw from a stream: a
    leaf whose named values name one (its class, values and own packing kept), or a nested META of this library whose
    plan store entry lists streams below it (given one seed each per fit, in that entry's order). A settings-only clone
    or another library's nested META is skipped (it keeps its packed seeds). `meta_only` (a Bagging): a leaf is
    skipped too (its random_state is set from the Bagging's own seed). Never raises: a value it cannot read names no
    stream here."""
    if n.settings_only:
        return
    try:
        if n.plan.family == MEMBER_FAMILY_ENSEMBLE:
            if len(n.plan.params) != META_PARAM_COUNT or Int(n.plan.params[0]) == META_ITERIMP:
                return
            for j in range(len(n.owned)):  # small-loop(the clones of one nested META)
                if n.owned[j] <= 0:
                    return  # (the other library's entry: never read here)
            var below = meta_plan_seed_streams(Int(n.plan.params[0]), Int(n.plan.params[1]))
            if len(below) == 0:
                return
            var spec = SeedSpec()
            spec.v = u
            spec.meta = True
            for i in range(len(below)):  # small-loop(the streams below it: one or two)
                spec.at.append(seed_stream_at(streams, below[i]))
            specs.append(spec^)
            return
        if n.index < 0 or meta_only:
            return
        ref ne = schema_estimator_ref(n.index)[]
        var handles = seed_fit_streams(ne, n.keys, n.values)
        if len(handles) == 0:
            return
        var spec = SeedSpec()
        spec.v = u
        spec.index = n.index
        spec.keys = n.keys.copy()
        spec.values = n.values.copy()
        spec.base = seed_fit_pack(ne, n.keys, n.values)
        for i in range(len(handles)):  # small-loop(the streams it names: one or two)
            spec.at.append(seed_stream_at(streams, handles[i]))
        spec.handles = handles^
        specs.append(spec^)
    except:
        return


def _nested_price(kind: Int, form: Int, words: List[Float64], cuts: Int, nested: List[MetaNested]) -> MemberNestedWork:
    """What one fit and one answer of a META cost in its nested estimators (core/member_fit_work.mojo `MemberNestedWork`):
    how often each is fitted is the kind's own words (n_estimators, the `cuts` of its cross-validation; a stack's bases once
    more on every row, its final estimator, the last, once), and one used as it was fitted is fitted at no fit. The kinds that
    clone their estimator a class or an output are priced for one, and say which of the two it is (MEMBER_CLONES_*): the fit
    knows how many there are and multiplies. Once per admission; it decides how many members a split runs at once, never an
    answer."""
    var fits = 1
    var asked = 1
    var rule = MEMBER_CLONES_NONE
    var size = 1.0  # a code book's columns a class
    var stack = kind == META_STACK_CLASSIFIER or kind == META_STACK_REGRESSOR
    if kind == META_BAG_CLASSIFIER or kind == META_BAG_REGRESSOR:
        fits = Int(words[META_BAG_COUNT]) if len(words) > META_BAG_COUNT else 1
        asked = fits
    elif kind == META_ADA_CLASSIFIER or kind == META_ADA_REGRESSOR:
        fits = Int(words[META_ADA_COUNT]) if len(words) > META_ADA_COUNT else 1
        asked = fits
    elif stack:
        fits = cuts + 1
    elif kind == META_CALIBRATED:
        fits = cuts
        asked = cuts
    elif kind == META_SEARCH_CLASSIFIER or kind == META_SEARCH_REGRESSOR:
        fits = cuts
    elif kind == META_OVR:
        rule = MEMBER_CLONES_CLASSES
    elif kind == META_OVO:
        rule = MEMBER_CLONES_PAIRS
    elif kind == META_ECOC:
        rule = MEMBER_CLONES_CODES
        if len(words) > ECOC_CODE_SIZE and words[ECOC_CODE_SIZE] > 0.0:
            size = words[ECOC_CODE_SIZE]
    elif kind == META_MULTI_CLASSIFIER or kind == META_MULTI_REGRESSOR:
        rule = MEMBER_CLONES_OUTPUTS
    elif kind == META_CHAIN_CLASSIFIER or kind == META_CHAIN_REGRESSOR:
        rule = MEMBER_CLONES_OUTPUTS
        if len(words) > CHAIN_CV and words[CHAIN_CV] != 0.0:
            fits = cuts + 1  # (the folds of an output's column for the later ones)
    var price = MemberNestedWork()
    price.rule = rule
    var count = len(nested)
    for u in range(count):  # small-loop(the nested estimators, once per construction)
        var times = max(fits, 1)
        if meta_form_given(form, u, count):
            times = 0
        elif stack and u == count - 1:
            times = 1
        price.add(nested[u].plan.family, nested[u].plan.params, times, max(asked, 1))
    if size != 1.0:
        price.fits *= SIMD[DType.float64, 4](size)
        price.answers *= SIMD[DType.float64, 2](size)
    return price^


def meta_admit_plan(kind: Int, flag: Float64, folds: Int, cap: Int, serving: Bool, mut nested: List[MetaNested],
                    var weights: List[Float64], var stack_kinds: List[Int], var words: List[Float64],
                    var fold_train: List[List[Int32]], var fold_test: List[List[Int32]]) raises -> MemberPlan:
    """THE ADMISSION'S TAIL for every kind, the C form of the Python `_finish` (bindings/member_ensemble_boundary_door
    .mojo:1081-1107): this library's META route (`meta_route`: the trees glue in `route.second`), the nested plans
    and masks minted once into the plan store with the kind's settings `words`, a vote's `weights`, a stack's
    `stack_kinds` and a user's folds (core/ensemble_member.mojo `meta_plan_mint_with`), the clones of nested METAs
    adopted by the new entry (cleared from `nested`), and the NEW words [kind, handle, flag, folds, cap,
    serving] and the seven of the nested fits' price (`_nested_price`); `plan.member.capabilities` the family's union.
    On a raise every clone and the entry are released. The caller releases the plan with `meta_admit_release`. Once per META construction."""
    var plan = meta_route(MEMBER_FAMILY_ENSEMBLE, MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, -1)
    var plans = List[MemberPlan](capacity=len(nested))
    var masks = List[Int](capacity=len(nested))
    var owned = List[Int]()
    var foreign = List[Int]()  # lane meta-cross: pairs (nested index, the other library's clone), the entry's from the mint
    var lent = List[List[Float32]]()  # lane nested-meta P3 a3: the nested lent array words, the entry's from the mint
    for u in range(len(nested)):  # small-loop(the nested estimators, once per construction)
        # lane w695b: THE ONE PLACE a nested plan takes its class's own predict_log_proba words (`_nested_log_proba`):
        # every C admission of every kind mints its nested plans here, whatever built the clone (a state handle, a
        # search's candidate made from settings each fit, a copied base plan, a renewed search), so a search's
        # candidates carry them as an RFE's or a Pipeline's estimator does. Once per nested estimator per admission
        _nested_log_proba(nested[u])
        plans.append(nested[u].plan.copy())
        masks.append(nested[u].mask)
        for j in range(len(nested[u].owned)):  # small-loop(the clones of one nested META)
            if nested[u].owned[j] > 0:
                owned.append(nested[u].owned[j])
            else:
                foreign.append(u)
                foreign.append(_FOREIGN_MARK * nested[u].owned[j])
        if nested[u].plan.lent_slot != MEMBER_LENT_NONE:
            # its words copied once into the entry's list (the clone keeps its own until it is dropped); the entry's
            # plan names them by index, re-pointed by `meta_plan_lend` once they live in the entry
            if len(nested[u].aux) != nested[u].plan.lent_rows * nested[u].plan.lent_cols:
                # a plan copied without its clone's words (never a view past them)
                for v in range(len(nested)):  # small-loop(the nested estimators: the failed admission's cleanup)
                    meta_nested_release(nested[v])
                raise Error("RuntimeError: mojolearn core: the nested " + nested[u].name + "'s lent array words were "
                    + "not carried with its plan (" + String(len(nested[u].aux)) + " words for "
                    + String(nested[u].plan.lent_rows) + " x " + String(nested[u].plan.lent_cols) + ")")
            lent.append(nested[u].aux.copy())
            plans[u].lent_index = len(lent)
    # lane w32-meta (THE NESTED CV SPLITTER): the minted cv splitter specs, triples (u, plan word, spec handle) the
    # entry owns from the mint on (`meta_plan_specs`); empty for every META without (no allocation past the list)
    var specs = List[Int]()
    for u in range(len(nested)):  # small-loop(the nested estimators, once per construction)
        if nested[u].cv_spec != 0:
            specs.append(u)
            specs.append(nested[u].cv_word)
            specs.append(nested[u].cv_spec)
    # lane w931a (THE GIVEN ESTIMATORS): which of them this plan's states use as they were fitted, decided once here
    var form = meta_plan_form(kind, words, plans)
    var price = _nested_price(kind, form, words, folds if folds > 0 else len(fold_train), nested)  # (before `words` moves)
    var handle = 0
    var foreign_adopted = False
    var specs_adopted = False
    try:
        handle = meta_plan_mint_with(plans^, weights^, stack_kinds^, masks^, words^, fold_train^, fold_test^)
        if form != META_ADOPTS_NONE:
            meta_plan_adopts(handle, form)
        if len(specs) > 0:
            # adopted first, as the foreign clones: a raise below releases the entry, which releases them
            meta_plan_specs(handle, specs)
            specs_adopted = True
        if len(foreign) > 0:
            # adopted first: a raise below releases the entry, which frees them in their library (a nested estimator's
            # second release then meets a stale handle there: refused, nothing freed twice)
            meta_plan_adopt_foreign(handle, foreign)
            foreign_adopted = True
        meta_plan_adopt(handle, owned)
        if len(lent) > 0:
            meta_plan_lend(handle, lent^)
        # THE NESTED SEARCH RENEW (lane w22-meta): the state each nested SEARCH was cloned from, for the carrier's
        # fit-time admission (ensemble/meta_admit_named.mojo `meta_carrier_renew`); nothing kept for any other plan
        var sources = List[Int]()
        var any_search = False
        for u in range(len(nested)):  # small-loop(the nested estimators, once per construction)
            var src = 0
            if (nested[u].source != 0 and nested[u].plan.family == MEMBER_FAMILY_ENSEMBLE
                    and len(nested[u].plan.params) >= 1
                    and (Int(nested[u].plan.params[0]) == META_SEARCH_CLASSIFIER
                         or Int(nested[u].plan.params[0]) == META_SEARCH_REGRESSOR)):
                if not meta_form_given(form, u, len(nested)):  # (one used as it was fitted is admitted at no fit)
                    src = nested[u].source
                    any_search = True
            sources.append(src)
        if any_search:
            meta_plan_sources(handle, sources^)
        # THE SEED OF EVERY NESTED FIT (core/seed_fit_words.mojo THE RULE): each nested estimator whose fits draw from a
        # RandomStream (a leaf whose values name one, a nested META with one below it), for the META's fit to give
        # each of its fits a seed of its own. One mark compare per nested value for a META given none
        var bag = (kind == META_BAG_CLASSIFIER or kind == META_BAG_REGRESSOR or kind == META_ADA_CLASSIFIER
                   or kind == META_ADA_REGRESSOR)  # (each member's seed is the ensemble's to give)
        if meta_seeds_nested_fits(kind) or bag:
            var seed_specs = List[SeedSpec]()
            var seed_streams = List[Int]()
            for u in range(len(nested)):  # small-loop(the nested estimators, once per construction)
                _seed_spec_add(nested[u], u, seed_specs, seed_streams, bag)
            if len(seed_specs) > 0:
                meta_plan_seed_specs(handle, seed_specs^, seed_streams^)
    except error:
        if handle != 0:
            meta_plan_release(handle)
            if specs_adopted:
                # lane w32-meta: the entry's release released the cv splitter specs it adopted: none twice
                for u in range(len(nested)):  # small-loop(the nested estimators)
                    nested[u].cv_spec = 0
            if foreign_adopted:
                # lane meta-cross: the entry's release freed the other library's clones it adopted: none twice
                for u in range(len(nested)):  # small-loop(the nested estimators)
                    var kept = List[Int]()
                    for j in range(len(nested[u].owned)):  # small-loop(the clones of one nested META)
                        if nested[u].owned[j] > 0:
                            kept.append(nested[u].owned[j])
                    nested[u].owned = kept^
        for u in range(len(nested)):  # small-loop(the nested estimators)
            meta_nested_release(nested[u])
        raise error^
    for u in range(len(nested)):  # small-loop(the nested estimators: the entry owns their clones now)
        nested[u].owned = List[Int]()
        nested[u].cv_spec = 0  # lane w32-meta: and their cv splitter specs
    plan.kind = kind
    plan.params = [Float64(kind), Float64(handle), flag, Float64(folds), Float64(cap), 1.0 if serving else 0.0]
    price.put(plan.params)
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


# `meta_admit_handle` moved unchanged to core/meta_words.mojo (lane split-seams-a); imported above


def meta_admit_release(plan: MemberPlan):
    """The plan store entry of a META plan goes, with every clone it owns (core/ensemble_member.mojo
    `meta_plan_release`). The C owner calls it once when the META state is freed (after its FREE) and on a
    construction that fails after `meta_admit_plan`. Never raises; a plan that names no entry is left alone."""
    var handle = meta_admit_handle(plan)
    if handle != 0:
        meta_plan_release(handle)


def meta_numbered(mut made: List[MetaNested], u: Int) raises -> String:
    """The classifier `made[u]` as what a meta-estimator that takes a regressor holds (core/meta_words.mojo META_NUMBERED):
    a plan of its own over the classifier's, which keeps the classifier's class, values and device, so the record of the
    meta-estimator around it, its checks and its fitted attributes name the classifier. A search over a classifier, or a
    meta-estimator over one, is admitted by each fit for the distinct numbers of its own rows
    (ensemble/ensemble_member.mojo `_numbered_admitted`): it is marked as a carrier of a search, so the meta-estimator
    around it holds the caller's search, and its fits take turns on the caller's thread, where an admission runs. A
    classifier that takes a y of several outputs (the schema's "y_outputs") says so in its mask. Answers "", or a refusal's
    words for the caller's fit: a search that the process's other library made, which this one cannot admit. Once per
    construction."""
    if made[u].settings_only:
        return String("")
    var searched = False
    var admitted = False
    if made[u].plan.family == MEMBER_FAMILY_ENSEMBLE:
        var kind = Int(made[u].plan.params[0]) if len(made[u].plan.params) > 0 else -1
        searched = kind == META_SEARCH_CLASSIFIER or meta_carrier_renews(made[u].plan)
        admitted = searched or meta_carrier_compares(made[u].plan)
        for j in range(len(made[u].owned) if admitted else 0):  # small-loop(the entries it was cloned with)
            if made[u].owned[j] < 0:
                return ("NotImplementedError: mojolearn: " + made[u].name + " was made by the library of another device, and "
                        + "in a regressor's place each fit admits it again; make it on the device of the meta-estimator "
                        + "around it")
    var own = made[u].carried(True)
    if admitted:
        own.mask = (own.mask & ~MEMBER_GIL_FREE) | MEMBER_GIL_DOOR
    var index = schema_find_cached(made[u].name)
    if index >= 0 and schema_estimator_ref(index)[].y_outputs:
        own.mask |= MEMBER_CAN_MULTI_OUTPUT
    made[u].owned = List[Int]()  # (the new plan's entry owns them from here, or its refusal releases them)
    made[u].cv_spec = 0
    var one = List[MetaNested]()
    one.append(own^)
    var plan = meta_admit_plan(META_NUMBERED, 0.0, 0, 0, False, one, List[Float64](), List[Int](), List[Float64](),
                               List[List[Int32]](), List[List[Int32]]())
    if searched:
        plan.params[META_PARAM_SERVING] = META_PARAM_RENEW_NESTED
    var mask = 0
    try:
        mask = member_kind_capabilities(plan)
    except error:
        meta_admit_release(plan)
        raise error^
    var handle = meta_admit_handle(plan)
    var held = MetaNested(plan^, mask)
    held.owned.append(handle)  # (its own entry, for the meta-estimator's to adopt)
    held.index = made[u].index
    held.name = made[u].name.copy()
    held.keys = made[u].keys.copy()
    held.values = made[u].values.copy()
    made[u] = held^
    return String("")


def meta_admit_carry(from_plan: MemberPlan, to_plan: MemberPlan):
    """THE CARRIED FIT'S ENTRY (lane w37-audit, 2026-12-12): set_params of a fitted META (an IterativeImputer included)
    carries its nested states into the new state (core/member_host_params.mojo), and those states were made from the
    OLD plan store entry's tree: its nested META copies (whose own nested plans a nested state copied at NEW and a
    save walk reads: `seam_meta_plan_foreign`), cv splitter specs, foreign clones, search sources and lent words. So
    the old entry gets ONE owner, the new state's entry, which adopts it (`meta_plan_adopt`, released with it after the
    new state's FREE has freed the carried states; a deep copy of the new entry never copies it: `_plan_clone_one`
    starts its `owned` empty) instead of being released under the carried states (was: released at once, so a later
    save, score or clone of the new state read freed entries). When either plan names no entry, the old one is released
    as before (a leaf's carried states read no entry). Never raises: a refused adoption releases the old entry, as
    before. Once per carried set_params."""
    var old = meta_admit_handle(from_plan)
    if old == 0:
        return
    var fresh = meta_admit_handle(to_plan)
    if fresh == 0 or fresh == old:
        if fresh != old:
            meta_plan_release(old)
        return
    try:
        var owned: List[Int] = [old]
        meta_plan_adopt(fresh, owned)
    except:
        meta_plan_release(old)


# ------------------------------------------------------------ THE FIT-TIME ADMISSION'S SHARED PARTS (lane p3-e0b)
#
# A META's construction cannot read what only its fit knows: the fit's labels (a MultiOutputClassifier's per-output
# classes, a calibrated LabelPropagation's unlabeled marker), the folds given after construction
# (mojolearn_estimator_folds), a splitter's fresh seed. The Python door admits at every fit; the C library runs ONE
# fit-time admission (core/meta_admit_named.mojo `meta_admit_renews` / `meta_admit_renew`, called by the C owner's fit
# before the member fit), whose kinds share these parts (lane E1c wrote them for the search; one body now).


# `MetaAdmitFit` (what the fit-time admission hands the C owner's fit) moved unchanged to core/meta_words.mojo (lane
# split-seams-a); imported above


def meta_admit_encode(y: MemberMatrix, name: String, mut fit: MetaAdmitFit) raises:
    """One output's labels ENCODED ONCE into `fit` (core/member_labels.mojo `member_labels_encode`, over the host's
    cores), as the C owner's fit would encode them. Once per fit."""
    var encoded = member_labels_encode(y, name, fit.codes)
    fit.labels.append(encoded^)
    fit.rows = len(fit.codes)
    fit.outputs = 1


def meta_admit_encode_outputs(y: MemberMatrix, name: String, mut fit: MetaAdmitFit) raises:
    """A MULTI-OUTPUT classifier fit's labels (MultiOutputClassifier: the Python door encodes each output's column
    on its own): THE ONE column encode, core/member_labels.mojo `member_labels_encode_columns` (lane labels-2d: this
    body was its first copy; the k-NN classifiers' labelled fit runs the same one), each output's labels and class
    count kept, the rows x outputs codes the member reads. Once per fit; the outputs encoded across the host's
    cores."""
    var outputs = y.cols
    var rows = y.rows
    if outputs < 2:
        meta_admit_encode(y, name, fit)
        return
    # three fresh locals moved in (audit labels-2d C: three `mut` fields of one struct in one call may be read by the
    # exclusivity check as one value passed mutably three times; `fit` is fresh, meta_admit_vote.mojo `MetaAdmitFit()`)
    var codes = List[Int32]()
    var labels = List[MemberLabels]()
    var counts = List[Int]()
    member_labels_encode_columns(y, name, codes, labels, counts)
    fit.codes = codes^
    fit.labels = labels^
    fit.counts = counts^
    fit.rows = rows
    fit.outputs = outputs


def meta_admit_encode_there(route: DeviceRoute, y: MemberMatrix, name: String, mut fit: MetaAdmitFit) raises:
    """`meta_admit_encode_outputs` of labels LENT FROM A DEVICE SLOT (lane w1143; `y` a hand-off view, float32 or int32, a
    column an output): coded where they lie by the library's one encoder run on the device (core/member_handed_y.mojo), into a
    slot that `fit` owns (`MetaAdmitFit.left`, `there`). The classes alone come home; labels that the encoder refuses come
    home for the host encoder's own words. Once per fit."""
    var view = y
    if y.cols > 1:
        var labels = List[MemberLabels]()
        var counts = List[Int]()
        handed_label_columns(route, view, name, fit.left, labels, counts)
        fit.labels = labels^
        fit.counts = counts^
    else:
        var classes = handed_labels(route, view, name, fit.left)
        fit.labels.append(classes^)
    fit.there = view
    fit.there_route = route
    fit.rows = y.rows
    fit.outputs = y.cols


def meta_admit_folds(record: MemberSchemaRecord, rows: Int, mut fold_train: List[List[Int32]],
                     mut fold_test: List[List[Int32]]) raises:
    """The folds given with `mojolearn_estimator_folds` as the kind's typed int32 rows, through THE ONE CHECK OF GIVEN FOLDS
    against the `rows` rows of this fit (model_selection/msel_split_spec_run.mojo `msel_sides_within`: a number below 0
    counts from the end, one that is no row is refused in NumPy's words). Once per fit. ONE BODY of a search's, a
    Stacking's and a CalibratedClassifierCV's explicit folds (lane E1c's `_explicit_folds`, moved here by lane p3-e0b)."""
    var sides = msel_record_sides(record)
    msel_sides_within(sides, rows)
    for f in range(sides.splits()):  # small-loop(the given folds, once per fit)
        fold_train.append(_rows_i32(sides.train[f]))
        fold_test.append(_rows_i32(sides.test[f]))


def _rows_i32(side: List[Int64]) -> List[Int32]:
    var narrow = List[Int32](capacity=len(side))
    for i in range(len(side)):  # native input marshaling: one side's row numbers, each below the fit's rows
        narrow.append(Int32(side[i]))
    return narrow^


def meta_admit_groups(fit_keys: List[String], fit_values: List[SchemaValue], spec: MselSplitSpec, rows: Int,
                      mut fit: MetaAdmitFit) raises:
    """THE FIT'S `groups` (lane E1c's `_fit_groups`, moved here by lane p3-e0b: one body): read only by a splitter
    that reads groups (Group*, LeaveOneGroupOut, LeavePGroupsOut, GroupShuffleSplit: core/msel_split_spec_run.mojo
    `msel_spec_grouped`), as the Python door's split reads them (bindings/msel_split_door.mojo:1220-1244; any other cv
    ignores them, as scikit-learn does). The C form is a list or array of integer group ids
    (MOJOLEARN_VALUE_NUMBERS / _ARRAY): each id as given, int64; one that is not a whole number is refused in words.
    Their count must be the fit's rows: MselGroups' words (bindings/msel_common_door.mojo:607). Once per fit; one
    pass over the groups."""
    var at = -1
    for i in range(len(fit_keys)):  # small-loop(the fit's keywords)
        if fit_keys[i] == "groups":
            at = i
    if at < 0 or fit_values[at].kind == SCHEMA_VALUE_NONE:
        return
    if spec.kind == MSEL_SPEC_NONE or not msel_spec_grouped(spec.kind):
        return
    ref given = fit_values[at].numbers
    if len(given) != rows:
        raise Error("groups has " + String(len(given)) + " labels for " + String(rows) + " samples")
    fit.groups = List[Int64](capacity=len(given))
    for i in range(len(given)):  # driver-loop: over the group ids (once per fit, one compare and one append each)
        var v = given[i]
        if not (v == v) or v > 9.0e15 or v < -9.0e15 or v != Float64(Int(v)):
            raise Error("TypeError: mojolearn core C API: groups are integer group ids (MOJOLEARN_VALUE_NUMBERS or "
                + "_ARRAY of whole numbers); group " + String(i) + " is " + schema_float_repr(v))
        fit.groups.append(Int64(Int(v)))
