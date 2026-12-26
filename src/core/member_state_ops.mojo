# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CORE'S STEPS OF A TABLE STATE'S MINT, FIT AND FREE (lane CORE-VERIFY, 2026-12-06; a move, not an experiment).

These three bodies were capi/mojolearn_core_capi.mojo's own (`_mint`, `_free` and the core half of
`mojolearn_member_fit`, after its C argument decoding). They moved here so that the core verify
(core/core_verify.mojo) makes, fits and frees a lane's state through EXACTLY the steps a C caller's state takes (the
same admission, the same META fit-time admission, the same record keeping), with no second copy of them. The C
entries call these functions; what an existing C caller pays: one more call frame per mint, fit and free, nothing
else (the bodies are unchanged, line for line).

  member_state_mint_made(made)                once per state the core made (a construction by name, a clone, a
                                              handle-valued attribute, a loaded model file): its table handle; a
                                              refused mint frees the NEW state (and a META's plan store entry)
  member_state_mint_words(made)               the same, of a state made from its words (a handle-valued attribute, a
                                              "state" output): a GP kernel's parameters named from them
  member_state_fit(entry, call, op, rows, cols, keys, values)
                                              once per fit or partial fit of a table state: the META fit-time
                                              admission, the member fit, what the fit changed kept in the entry
  member_state_free(family, handle)           THE ONE FREE of a live table handle
  member_state_new_named(index, keys, values) (lane VERIFY-COVER, a move: capi `_new_named`'s steps after its argument
                                              decoding) once per construction by name: the state made, minted, a
                                              specification's fit-stage values kept, a lent specification marked
  member_state_nested_of(handle)              (lane VERIFY-COVER, a move: capi `_nested_of`) once per nested handle of
                                              a construction: what the handle's state is (SchemaNested)

SECOND BINARY: the C library and every binary that runs the core verify (the Mojo adapter's, when it calls the verify)
import this file. It holds no state of its own: the state table it writes is one process-wide named slot
(core/member_state_table.mojo), shared by name and layout, so two copies of these functions act on one table.
Serial by nature: one state per call; the member's own RUN is parallel inside as its family is.
"""
from core.member_abi import MemberCall, member_call, MEMBER_OP_FREE, MEMBER_OP_PARTIAL_FIT, MEMBER_OP_FIT
from core.member_abi import MEMBER_OP_PREDICT, MEMBER_FAMILY_QUERY  # `_seed_tell_top`
from core.seed_fit_words import SEED_QUERY_TOP  # the seed of every nested fit (core/seed_fit_words.mojo)
from core.member_host_door import member_host_fit, member_host_partial_fit, MemberNamed
from core.member_host_door import member_host_fit_result, member_host_fit_sparse_result  # lane thin3-core
from core.member_host_door import member_host_fit_on_twin  # lane w707a
# lane thin4-core (thin4-g3 NEEDS FROM CORE 2): the raw NEW and the clone, lifted from the C root
from core.member_abi import MEMBER_OP_NEW
from core.member_route_resolve import member_route_new_kind
from core.member_host_door import member_host_record
from core.member_meta_archive import meta_clone
from core.member_meta_archive import meta_lend_grid  # lane w60-live-state: `_renewing_clone` keeps a search base's grid
# lane w60a-live-state: the one renew test, and the nested states a load kept held by the state minted from it
from core.member_meta_archive import meta_renews_callers, meta_children_orphaned, meta_children_adopt
from core.member_meta_archive import meta_children_free, meta_foreign_named
from core.member_meta_archive import _saves_whole  # lane w784: the states whose settings are not the whole of them
from core.member_state_drop import member_state_drop, member_state_let_go, member_state_unmade
from core.member_abi import MemberMatrix  # lane thin3-core: member_state_fit_result's no-dst call
from core.member_schema_state import MemberSchemaRecord, MemberFitKept
from core.member_schema_types import (
    SchemaValue, SchemaNested, SchemaParam, SchemaMethod, SCHEMA_FITTED_KEEP, SCHEMA_VALUE_ESTIMATOR, SCHEMA_OUT_STATE,
    SCHEMA_HOLDS_SELF,
)
from core.member_abi import MEMBER_OP_EXPORT, MEMBER_I64, MEMBER_CAN_CLASSIFIER
# lane old-python-core r2 F9: a construction's warnings (`member_state_construction_notices`)
from core.member_abi import MEMBER_BLOCK_NOTICES, MEMBER_F64
from core.member_families import MEMBER_FAMILY_LM_CAUSAL
from core.member_notice_text import member_notice_texts
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_COMPLEX, MEMBER_NOTICE_COMPLEX_TEXT
from core.member_abi import MEMBER_C64, MEMBER_C128
from core.member_families import MEMBER_FAMILY_FORECAST_X
# lane old-python-core r2 F9: a size-1 array read as a float at fit (`_size1_notices`)
from core.member_families import MEMBER_FAMILY_DENSITY
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_DEPRECATION, MEMBER_NOTICE_SIZE1_SCALAR_TEXT
from core.member_schema_types import SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY
from core.member_lent import lent_len
from core.result_store import ResultArray
from core.member_state_table import (
    MemberStatePtr, member_state_mint, member_state_at, member_state_defer_free,
    member_state_find, MEMBER_STATE_LIBRARY, member_state_keep,
)
from core.member_host_door import member_host_nested, member_host_adopt, member_host_record_settings
# lane w773: the parameters of a kernel made from words (`member_state_mint_words`)
from core.gp_kernel_states import gp_kernel_params_named, gp_kernel_state_free
from core.member_families import MEMBER_FAMILY_GP
from core.member_schema_types import SCHEMA_ESTIMATOR_SPEC
# (lane w662: the imports of a schedule's from_config record, `_schedule_from_config`, removed with it)
from core.member_schema_types import SCHEMA_VALUE_TEXT
from core.member_schema_types import SCHEMA_NONE_UNSET
from core.member_schema_types import SCHEMA_VALUE_ESTIMATOR_LIST  # lane w600a: a keep list
from core.member_families import MEMBER_FAMILY_NLME
# lane split-seams-b: from_nmtran's parse and merge through the NLME family (core/seam_state.mojo)
from core.seam_state import seam_nmtran_values
from core.member_abi import MemberPlan
from core.member_families import MEMBER_FAMILY_LM_TOKENIZER
from core.seam_meta_state import seam_par_twin_release_handle, seam_meta_publish_late
from core.seam_meta_state import seam_meta_iterimp_publish  # lane w42-compile-fix: THE PER-STEP RENEW's entry
# lane wire-core2: the late-bound member entries (core/member_late_entry.mojo) are published from here
from core.member_late_entry import member_late_publish
from core.member_devices import member_devices_fit, member_devices_fit_result  # lane w520-d2a: every fit form
from core.member_devices import member_devices_resolve  # audit w735a: a nested estimator's devices
# lane w49-compile-fix: the late-bound walk entry (core/meta_fitted_copy.mojo module note), published at the mint
from core.meta_fitted_copy import meta_walk_copy_v1
from core.meta_fitted_copy_late import META_WALK_COPY_LATE_KEY, meta_holds_states
# lane w550-a7: FrozenEstimator's and (audit w550-a7a) TunedThresholdClassifierCV(cv='prefit')'s adoption of their
# fitted estimator, THE ADOPTION's one body (core/member_host_params.mojo `member_host_adopt_fitted`, through the member ABI)
from core.meta_words import META_FROZEN
from core.member_host_params import member_host_adopt_fitted, member_host_adopts
from core.member_families import MEMBER_FAMILY_NN_SCVI
# lane split-build round 2: SCVI's bodies through core/seam_neural.mojo (inlined direct calls in the single library;
# through the neural unit in a split build)
from core.seam_neural import seam_scvi_publish_late, seam_scvi_settings, seam_scvi_device_set
# lane integ2 (misc-a2 W-LATE-1): Conformal (55) and the explainers of Explain (56) are late-bound too (their members
# fit and query nested states through the host door)
from core.member_families import MEMBER_FAMILY_CONFORMAL, MEMBER_FAMILY_EXPLAIN, MEMBER_FAMILY_LM_BYTE
from core.meta_words import meta_is_rfe, meta_rfe_renews  # w7-audit: an RFE over a search holds its search
from core.meta_words import meta_carrier_renews, meta_search_renews, meta_admit_search_serves  # lane w22-meta
from core.meta_words import meta_iterimp_renews  # lane w35-core: an IterativeImputer renews its search per step
# lane integ2 (lm3c (2)): a state output of another family takes that family's route (the door imports it too)
from core.member_route_resolve import member_route
from core.member_route_rule import MEMBER_ROUTE_MODE_DEFAULT
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE  # `member_seed_elsewhere`
from core.device_route import DEVICE_CPU, DEVICE_GPU
from core.seam_trees import seam_explain_publish_late
# (lane w55-schema-tables: `member_state_schema_of` decodes only the estimators of the family and kind it looks for;
# audit w622a: it reads them through core/member_schema_cache.mojo `schema_kind_ref`, no list compiled here)
from core.seam_lm_tok import seam_tok_state_mint  # lane split-build round 2 (tokenizer/corpus_entry.mojo)
from core.member_host_params import member_host_named_state, member_host_spec_nested_fit, member_host_lend_specs
from core.member_host_params import member_host_nested_clones
# lane core-params W5 / W6 / W7 (applied by lane wire5-core): the waiting replacement, the lifted param groups
from core.member_host_params import (
    member_host_apply_pending, member_host_pending_drop, member_host_lift_groups, member_host_free_minted,
)
from core.member_param_tree import tree_nested_of, SCHEMA_VALUE_TREE
from core.member_state_table import member_state_keep_owned
# lane wire6: a conformal class / explainer holds the caller's nested estimators
from core.member_state_table import member_state_hold_set
from core.member_host_params import member_host_caller_handles
from core.member_host_params import member_host_estimator_value  # lane w776: `_output_values`
# lane w50-core: a search over a META base owns copies of the base's nested estimators (`_meta_nested_copies`)
from core.member_state_table import member_state_mark_owned, member_state_owns, member_state_find_held
from core.meta_kept_copy import meta_kept_copy  # lane w60-live-state: moved to a leaf (was core/member_meta_archive.mojo)
from core.member_schema_types import SCHEMA_VALUE_ESTIMATOR_LIST
from core.seam_meta import seam_meta_fitted_clone
from core.member_schema_types import SchemaEstimator
from core.member_families import MEMBER_FAMILY_CAUSAL
from core.member_schema_cache import schema_estimator_ref, schema_kind_ref
from core.member_present import member_present_take_y_matrix, member_present_y_role
from core.member_present import member_present_take_text_objects  # lane w14-core item 1
from core.member_labels_types import MEMBER_CLASSES_GIVEN, MEMBER_CLASSES_LABELS
from core.member_schema_types import SCHEMA_INPUT_Y_CODES, SCHEMA_INPUT_Y_LABELS
# lane old-python-core r2 F1: the column-vector y's DataConversionWarning
from core.member_schema_types import SCHEMA_INPUT_Y_VECTOR, SCHEMA_INPUT_Y_RAW, SCHEMA_INPUT_Y_SERIES
from core.member_abi import MEMBER_CAN_NOTICES
from core.member_notice_text import member_notices_render
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_DATA_CONVERSION, MEMBER_NOTICE_COLUMN_Y_TEXT
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.member_families import MEMBER_FAMILY_LINEAR_EXT  # audit w550-a4a: the multi-task kinds' 1-D y refusal
from core.meta_words import META_MULTI_CLASSIFIER, META_MULTI_REGRESSOR, META_PARAM_COUNT, MetaAdmitFit, meta_admit_renews
from core.member_label_one import member_labels_one  # lane w708c: a nested RidgeClassifierCV's `scoring`
from core.meta_words import META_ITERIMP  # lane w42-compile-fix: `member_state_new_named`'s renew publication
from core.seam_meta import seam_meta_admit_release, seam_meta_admit_renew
from core.fit_refusal_words import fit_refusal_family, fit_refusal_reworded  # lane doors-meta D8 (a leaf)
# a RandomStream given as a seed (core/seed_stream.mojo): `member_seed_begin` / `_end` below
from core.seed_stream import (
    SeedTaken, seed_marked, seed_redraw, seed_handles, seed_marks_copy, seed_class_draws, seed_method_draws,
    seed_given_draw,
    SEED_NESTED, SEED_DRAWN, SEED_DRAWS_NONE, SEED_DRAWS_ALL,
)
from core.member_families import MEMBER_FAMILY_MIXTURE
from core.member_state_table import member_state_hold_more, member_state_hold_held
# lane w800: `member_state_schedule_loaded`
from core.member_abi import MEMBER_BLOCK_FAMILY
from core.member_schema_types import SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL
from core.member_walk import walk_take_f64
from core.saved_parts import saved_take_texts
from core.schedule_words import SCHEDULE_PARAM_NAMES_AT, SCHEDULE_PARAM_WORDS_AT
from core.member_state_table import member_state_streams_seen
from core.member_host_params import _set_plain
from core.member_host_params import member_host_send_again  # lane w776: the holders of a state several loaded ones name
from core.member_state_table import member_state_holders_of
from core.member_schema import schema_cond_holds
from core.member_schema_types import SCHEMA_FITTED_CLONE, SCHEMA_CV
from core.member_families import MEMBER_FAMILY_SPLIT
from core.column_forward import column_forward_free, column_forward_owned, column_forward_set_seeds


def member_state_mint_made(var made: MemberNamed) raises -> Int:
    """A state the core made into the state table: its handle. The table's refusal (full) frees the member state (and
    a META's plan store entry) first. Once per state (was capi/mojolearn_core_capi.mojo `_mint`).
    A composite's mint publishes the walk's late-bound entry (core/meta_fitted_copy.mojo)."""
    var record = MemberSchemaRecord()
    swap(record, made.record)
    # lane w60a-live-state: the nested states a LOAD kept for this state (a meta-estimator that renews its search per
    # fit: core/member_meta_archive.mojo `_construct`), held by it once minted (freed with it), or freed with it on the
    # table's refusal. One length compare for any state that is not a meta-estimator; once per mint
    var children = meta_children_orphaned(record)
    var handle = 0
    try:
        # lane w49-compile-fix (applied by w49-native, wave49-core-causes.md entry 1): a state that owns or names nested
        # states publishes the walk's late-bound entry first (a member body copies such a state through it:
        # core/meta_fitted_copy.mojo `meta_fitted_copy_late`); three compares and one len for any other mint
        if meta_holds_states(made.plan.family) or len(record.nested_index) > 0:
            member_late_publish(META_WALK_COPY_LATE_KEY, meta_walk_copy_v1)
        handle = member_state_mint(made.plan.copy(), made.state, record^)
    except error:
        member_state_unmade(made.plan, made.state)
        meta_children_free(children)
        raise error^
    meta_children_adopt(handle, children)
    if member_state_streams_seen():
        _seed_keep(member_state_find(handle))  # (a stream given as a seed: held; one kind compare per value otherwise)
    return handle


def member_state_mint_words(var made: MemberNamed) raises -> Int:
    """The mint of a state MADE FROM WORDS, with no named values: a handle-valued attribute's (kernel_, a
    CompoundKernel's kernels) and a "state" output's (clone_with_theta). `member_state_mint_made`; then a Gaussian
    process kernel gets the parameters its words hold (core/gp_kernel_states.mojo `gp_kernel_params_named`), so its
    get_params, repr, clone and digest are those of the kernel it is (lane w773: they were the class's defaults, and a
    Sum or a power, which has no default operand, had no digest). A refusal frees the state. Once per such state; two
    compares for any other."""
    var named = made.plan.family == MEMBER_FAMILY_GP and made.record.role == SCHEMA_ESTIMATOR_SPEC
    var handle = member_state_mint_made(made^)
    if not named:
        return handle
    try:
        gp_kernel_params_named(handle)
    except error:
        gp_kernel_state_free(handle)
        raise error^
    return handle


def member_state_free(family: Int, state: Int) raises:
    """THE ONE FREE of a live table handle (mojolearn_member_free; a refusal part-way through a call that made states;
    the core verify's lane end). Was capi/mojolearn_core_capi.mojo `_free`, unchanged."""
    var entry = member_state_at(family, state)
    # ABI 9 (docs/plans/C_LIBRARY_NN_SURFACE.md 3.3): a state another state holds (a decode session's block) is
    # not freed under its holder: its handle is refused from now on and the last holder's free frees it. A state
    # nobody holds pays one compare (read without the lock: a hold racing this free is the caller's misuse)
    if entry[].holders > 0 and member_state_defer_free(state):
        return
    # lane core-params W6 (applied by lane wire5-core, row 16): a replacement waiting for the next fit goes with the
    # state; one compare when none waits
    if entry[].record.pending != 0:
        member_host_pending_drop(entry[].record)
    var made = entry[].state
    var call = MemberCall(entry[].plan.route, made)
    _ = member_call(entry[].plan.member, MEMBER_OP_FREE, call)
    # a META state's plan store entry (with the nested clones it owns) goes after its FREE (lane E0's wiring W-2):
    # one compare for every other family
    seam_meta_admit_release(entry[].plan)
    member_state_drop(state)  # the handle, its plan and its record, and the states it owns, whole (lane w773)
    # audit-par (lane p1b2's doubt): a parallel driver's cached device copies of this state go now, on their devices
    # (was: kept until the next parallel call's sweep, holding device memory). One lock and a short scan per free
    seam_par_twin_release_handle(state)


def member_state_nested_of(handle: Int64) -> SchemaNested:
    """What nested estimator handle `handle` is (ABI 9; spec 3.3, 9.1 D2), resolved ONCE per construction or call
    that names it, before the reader checks the value: a live state of THIS library (core/member_state_table.mojo
    `member_state_find`, no lock; its library word) through core/member_host_door.mojo `member_host_nested` (one shape
    read: fitted or not). 'drop' / 'passthrough', 0, a freed or made-up handle and a state of another loaded library
    answer `SchemaNested()` (family -1), which the reader refuses in its words ("names state <h>, which is not a live
    estimator state of this library"). Was capi/mojolearn_core_capi.mojo `_nested_of`, unchanged (lane VERIFY-COVER:
    the core verify resolves its lanes' nested handles through it). Lane wire5-core (core-params W11): ONE body,
    core/member_param_tree.mojo `tree_nested_of` (which cannot import this module: cycle through member_host_params)."""
    return tree_nested_of(handle)


def member_state_publish_late(family: Int) raises:
    """Publish a LATE-BOUND family's member entry for this library (core/member_late_entry.mojo: NN_SCVI, CONFORMAL and
    EXPLAIN, whose members reach the host door, so their route rows cannot import them; PARALLEL was one until lane
    w540-p4 removed its family with its four holder classes). Called before the family's first construction by every
    path that can make one (a construction by name here, a raw construction and a model load); a repeated publication
    is a no-op. One lock and a two-entry scan, once per such construction."""
    if family == MEMBER_FAMILY_NN_SCVI:
        seam_scvi_publish_late()
    elif family == MEMBER_FAMILY_CONFORMAL or family == MEMBER_FAMILY_LM_BYTE:
        # (lane w540-p4) LM_BYTE: the training cell's entry of LanguageModelTrainer(devices=), which the LmByte member
        # reaches through training/seam_byte_parallel.mojo (core/seam_meta_state.mojo `seam_meta_publish_late`)
        seam_meta_publish_late(family)
    elif family == MEMBER_FAMILY_LINEAR_EXT:
        seam_meta_publish_late(family)  # lane w849: a RANSACRegressor's nested regressor
    elif family == MEMBER_FAMILY_EXPLAIN:
        seam_explain_publish_late()


def member_state_publish_loads() raises:
    """Every late-bound entry published before a file or a state blob is loaded (lane w776): the class a file holds is known
    only once it is read, and a process that restores a conformal class, an explainer or a LanguageModelTrainer made with
    devices before it made one by name found no entry ("is made through the C library's construction"). A split build
    publishes them as it loads each unit: nothing here. Four locked scans of the few late entries, once per load."""
    member_state_publish_late(MEMBER_FAMILY_NN_SCVI)
    member_state_publish_late(MEMBER_FAMILY_CONFORMAL)
    member_state_publish_late(MEMBER_FAMILY_LM_BYTE)
    member_state_publish_late(MEMBER_FAMILY_EXPLAIN)


def _renews_callers(entry: MemberStatePtr) -> Bool:
    """Whether the ENSEMBLE state at `entry` admits its nested search again from that search's own state at its fits,
    so it HOLDS its caller's estimators (`member_state_hold_callers`): an RFE, a carrier or an IterativeImputer over a
    search (core/meta_words.mojo `meta_rfe_renews`, `meta_carrier_renews`, `meta_iterimp_renews`), or a search over a
    search base. Moved unchanged out of `member_state_hold_callers` by lane w60-live-state, which its clone
    (`_clone_of`) asks too. A few compares and one schema read; once per construction, set_params or clone.
    Lane w60a-live-state: the body is core/member_meta_archive.mojo `meta_renews_callers`, which the load asks too."""
    return meta_renews_callers(entry[].plan, entry[].record)


def _prefit_form(entry: MemberStatePtr) -> Bool:
    """Whether the ENSEMBLE state at `entry` keeps fitted copies of the estimators it was given and reads the caller's
    states again when set_params or a clone makes it anew (lane w931; core/member_host_params.mojo
    `member_host_adopts`): cv='prefit', prefit=True, a FrozenEstimator, a CalibratedClassifierCV over one. Once per
    construction, set_params or clone."""
    if entry[].record.index < 0:
        return False
    try:
        ref e = schema_estimator_ref(entry[].record.index)[]
        return member_host_adopts(e, entry[].record.keys, entry[].record.values)
    except:
        return False


def _frozen_form(handle: Int) -> Int:
    """Whether the estimator of C state `handle` is a FrozenEstimator (1), a meta-estimator with one somewhere below it
    (2), or neither (0). scikit-learn's clone of a FrozenEstimator is that object (frozen/_frozen.py `__sklearn_clone__`),
    so a state over one holds it and a clone of that state keeps its fit (lane w931a). One read for a leaf estimator;
    never raises."""
    var top = True
    var below: List[Int] = [handle]
    while len(below) > 0:  # small-loop(the nested estimators, by depth)
        var h = below.pop()
        try:
            var at = member_state_find_held(h)
            if at[].plan.family == MEMBER_FAMILY_ENSEMBLE and len(at[].plan.params) > 0:
                if Int(at[].plan.params[0]) == META_FROZEN:
                    return 1 if top else 2
                below.extend(member_host_caller_handles(at[].record))
        except:
            pass  # (no live state: nothing of it can be kept)
        top = False
    return 0


def _frozen_below(entry: MemberStatePtr) -> Bool:
    """The state at `entry` nests a FrozenEstimator (`_frozen_form`). Once per construction, set_params or clone of a
    meta-estimator."""
    var given = member_host_caller_handles(entry[].record)
    for j in range(len(given)):  # small-loop(the nested estimators)
        if _frozen_form(given[j]) != 0:
            return True
    return False


def member_state_hold_callers(entry: MemberStatePtr):
    """Lane wire6 (audit-move-a item 11; FOLLOWUPS "conformal / explainer states keep clones"): a conformal class or a
    cloning explainer HOLDS the caller's nested estimators its record names (core/member_host_params.mojo
    `member_host_caller_handles`), as the old Python object kept a reference: a C caller may free its handle at once
    (the free is deferred, core/member_state_table.mojo `member_state_defer_free`) and get_params / `estimator__x` /
    clone still reach it. Called after the construction's mint, after set_params and after a waiting replacement took
    the state's place. Two compares for every other family; never raises.
    w7-audit: an RFE over a SEARCH (core/meta_words.mojo `meta_rfe_renews`) holds the caller's search too: it admits
    the search again from the search's own state at each of its fits (ensemble/meta_admit_named.mojo `meta_rfe_renew`),
    so a garbage-collected adapter's finalizer of the search wrapper (any order) must not make the RFE's next fit fail.
    An RFE over anything else holds nothing (a set_params that replaced its search lets the search go); an ensemble
    state of any other kind pays the two compares of `meta_is_rfe`."""
    var family = entry[].plan.family
    if family == MEMBER_FAMILY_ENSEMBLE:
        # lane w22-meta (THE NESTED SEARCH RENEW): every meta-estimator over a search holds its callers, as an RFE over
        # a search does: a carrier (`meta_carrier_renews`) and a search over a search base admit that search again
        # from its own state at each fit (model_selection/meta_admit_search.mojo `meta_search_fresh_plan`). Any other
        # meta-estimator holds nothing (one short compare of an empty hold: a set_params that replaced its search lets
        # the search go). Once per construction or set_params, never per fit
        # (lane w35-core: and an IterativeImputer over a search or a carrier of one, which admits it again at every
        # imputation step from the caller's state: core/meta_words.mojo `meta_iterimp_renews`)
        # (lane w60-live-state: the test, `_renews_callers`, is shared with the clone of such a state, `_clone_of`)
        # (lane w931: and a prefit form, which adopts its estimators again from the caller's states at each set_params:
        # `_prefit_form`; lane w931a: and any meta-estimator over a FrozenEstimator, whose fit its settings do not hold)
        var renews = _renews_callers(entry) or _prefit_form(entry) or _frozen_below(entry)
        # w51-native (job 0105 iterimp_meta_check units 1, 2, 4, 5, 7, 8): EVERY meta-estimator whose nested estimator
        # is itself a meta-estimator (IterativeImputer(Pipeline), IterativeImputer(GridSearchCV(LinearRegression())),
        # Pipeline(Pipeline(...))) owns copies of that nested meta-estimator's own nested estimators, as w50-core made a
        # search over a META base own them: its record kept the nested meta-estimator's named values, whose handles
        # were the CALLER's, so a clone or a save after the caller freed them was refused ("was freed and the
        # meta-estimator kept no copy of its settings"). The positions of the nested meta-estimators; a scan of the
        # handful of nested estimators, once per construction or set_params
        var metas = List[Int]()
        for u in range(len(entry[].record.nested_index)):  # small-loop(the nested estimators of one META)
            var nested_at = entry[].record.nested_index[u]
            # (lane w52-core audit: `_meta_nested_copies` indexes record.nested_values[u]; the two lists are appended
            # together, and w50-core's form checked the length before reading, so the bound stays: one compare)
            if u >= len(entry[].record.nested_values):
                continue
            try:
                if nested_at >= 0 and schema_estimator_ref(nested_at)[].family == MEMBER_FAMILY_ENSEMBLE:
                    metas.append(u)
            except:
                pass
        var want = member_host_caller_handles(entry[].record) if renews else List[Int]()
        # lane w50-core (wave49-core-causes.md entry 6; job 0104 parity_a search row 7): a search over a META base
        # admits that META again per candidate from the base's named values (model_selection/meta_admit_search.mojo
        # `_meta_candidate`), whose nested handles were the CALLER's: a caller that freed them before the fit (capi
        # THREADS: "once the construction returns it shares no state with the handles it was given") broke the fit.
        # The search now OWNS a copy of each (`_meta_nested_copies`: held and owned, freed with it; one owner), and its
        # record's base values name the copies. Once per construction or set_params of such a search; nothing per fit
        var made = List[Int]()
        if len(metas) > 0:
            made = _meta_nested_copies(entry, want, metas)
        # (2026-12-16) explicit folds given as `cv` (or as a grid's candidates) are a splitter state this one OWNS and its
        # values name: kept, as long as they name it. Was let go by the first set_params that named anything else, so
        # the next one refused its own cv "is not a live member state"
        for k in range(len(entry[].record.values)):  # small-loop(the state's named values)
            _owned_named(entry, entry[].record.values[k], want)
        for k in range(len(entry[].record.grid_values)):  # small-loop(a search's candidate values)
            _owned_named(entry, entry[].record.grid_values[k], want)
        if renews:
            _grid_named(entry, want)
        _seed_want(entry, want)  # the streams its seed parameters and its nested estimators' name stay held
        _hold_exactly(entry, want)
        for c in range(len(made)):  # small-loop(the copies made now: the base's nested estimators, one to three)
            member_state_mark_owned(made[c])
        return
    # (lane w849: a RANSACRegressor holds its `estimator`: a copy of it made from its words clones that state again)
    if (family != MEMBER_FAMILY_CONFORMAL and family != MEMBER_FAMILY_EXPLAIN
            and not (family == MEMBER_FAMILY_LINEAR_EXT and entry[].record.name == "RANSACRegressor")) or (
            family == MEMBER_FAMILY_EXPLAIN and entry[].record.kind > 2):
        # every other family holds no caller's estimator (the explainers that do not clone their model too), but a Gaussian
        # process and a kernel of kernels its kernels; a stream its new values name is held beside what it holds
        if family == MEMBER_FAMILY_GP:
            member_state_hold_more(entry, _kernels_named(entry))
        _seed_keep(entry)
        return
    var callers = member_host_caller_handles(entry[].record)
    _seed_want(entry, callers)
    _hold_exactly(entry, callers)


def _is_kernel(entry: MemberStatePtr) -> Bool:
    """Whether the state at `entry` is a Gaussian process kernel. Two compares."""
    return entry[].family == MEMBER_FAMILY_GP and entry[].record.role == SCHEMA_ESTIMATOR_SPEC


def _kernels_named(entry: MemberStatePtr) -> List[Int]:
    """The live kernels the values of the Gaussian process state at `entry` name, and those of a replacement waiting on it
    (lane w824): it HOLDS them, as scikit-learn's object keeps a reference, so a set_params of the kernel finds every
    state made with it (`member_state_shared_written`) and the caller may free its own handle at once. A scan of a few
    values, once per construction or set_params of a Gaussian process or a kernel of kernels. Never raises."""
    var named = member_host_caller_handles(entry[].record)
    if entry[].record.pending != 0:
        try:
            named.extend(member_host_caller_handles(member_state_find(entry[].record.pending)[].record))
        except:
            pass
    var kernels = List[Int]()
    for k in range(len(named)):  # small-loop(the states one state names: one or two)
        try:
            if _is_kernel(member_state_find(named[k])) and not _has(kernels, named[k]):
                kernels.append(named[k])
        except:
            pass  # (gone: its construction copy is read)
    return kernels^


def _hold_exactly(entry: MemberStatePtr, want: List[Int]):
    """`member_state_hold_set`, a state no longer wanted whose last holder this one was freed whole
    (core/member_state_drop.mojo: a nested meta-estimator's plan store entry with it). A scan of the few held handles,
    once per construction or set_params of a state that holds some. Never raises."""
    var gone = List[Int]()
    for k in range(len(entry[].held)):  # small-loop(the states one state holds: a few)
        var h = entry[].held[k]
        var wanted = False
        for j in range(len(want)):  # small-loop(the states to hold: a few)
            wanted = wanted or want[j] == h
        if not wanted and member_state_hold_held(h):
            gone.append(h)
    member_state_hold_set(entry, want)
    member_state_let_go(gone^)


def member_state_own_written(entry: MemberStatePtr, keys: List[String]):
    """COPY ON WRITE of a nested state a clone shares (lane w773; `_hold_shared`): before set_params(a__b__key=...) of the
    state at `entry`, the key's path is walked from this state down, and at every depth a nested state its holder on the
    path owns together with another holder is replaced by a copy of its own (`_own_for_write`; lane w784: only the first
    name was, so a write two levels down reached the clone that shares the second); the other holder keeps the shared
    one. So the write reaches this state alone, as scikit-learn's clone never shares. A state several loaded states name
    is one object for all of them and is not copied here: no clone shares one, or a state above one (`_hold_shared`).
    Once per such write: the copy has one holder. A set_params with no `__` key pays one scan of its keys; a read pays
    nothing. Never raises."""
    for k in range(len(keys)):  # small-loop(the given parameters, once per set_params)
        try:
            var rest = keys[k].copy()
            var at = entry
            while True:  # small-loop(the depth of one key)
                var cut = rest.find("__")
                if cut < 0:
                    break
                var below = _own_for_write(at, String(rest[byte=0:cut]))
                if below <= 0:
                    break
                at = member_state_find_held(below)
                var tail = String(rest[byte=cut + 2:])
                rest = tail^
        except:
            pass  # (a nested state that is gone: the set refuses it in its words)


def _own_for_write(entry: MemberStatePtr, head: String) raises -> Int:
    """The nested state `head` names among the newest values of the state at `entry`, for a write through it: the state
    itself, or, when a clone shares it, the copy that took its place in the values (a waiting replacement's too) and the
    holds of `entry`. 0: none. A state that cannot be copied is left shared. Once per name of a nested key."""
    var newest = entry
    if entry[].record.pending != 0:
        newest = member_state_find(entry[].record.pending)
    var h = _named_state(newest, head)
    if h <= 0 or not member_state_owns(entry, h):
        return h
    var held = member_state_find(h)
    if held[].holders < 2 or held[].shared:
        return h  # (its alone, or one object of the saved states, lane w776: the write is every holder's)
    var copy = _written_copy(h)
    if copy <= 0:
        return h
    var want = entry[].held.copy()
    for j in range(len(want)):  # small-loop(the states this one holds: a few)
        if want[j] == h:
            want[j] = copy
    member_state_hold_set(entry, want)
    member_state_mark_owned(copy)
    _values_rename(entry[].record.values, h, copy)
    if entry[].record.pending != 0:
        _values_rename(newest[].record.values, h, copy)
    return copy


def member_state_shared_written(entry: MemberStatePtr, keys: List[String]) raises:
    """After set_params(name__key=...) of the state at `entry` changed a nested state that other loaded states name too
    (lane w776; core/member_meta_archive.mojo ONE OBJECT NAMED TWICE): each of them, and each state above it, takes the
    parameter that names it again, as the states on the key's own path did (core/member_host_params.mojo `_set_nested`),
    so its next fit and its nested reads see the new value; the state at `entry` last. A scan of the keys and of their
    few nested states for every other set_params; the table's scan (`member_state_holders_of`) only for a shared one.
    Lane w824: and for a Gaussian process kernel, whoever made it, written through one of its holders or by its own
    set_params: scikit-learn's estimators hold the kernel they are given, so each sees the new value."""
    var path = List[Int]()
    var changed = List[Int]()
    for k in range(len(keys)):  # small-loop(the given parameters, once per set_params)
        _path_into(entry, keys[k], path)
    for k in range(len(path)):  # small-loop(the nested states the keys walk through)
        var at = member_state_find_held(path[k])
        if at[].shared or _is_kernel(at):
            changed.append(path[k])
    var direct = _is_kernel(entry)
    if len(changed) == 0 and not direct:
        return
    var top = entry[].handle
    var last = _sent_above(changed, path, top)
    for j in range(len(last)):  # small-loop(the parameters of the state itself: a few)
        member_host_send_again(entry[].plan, entry[].state, entry[].record, last[j])
    if direct:
        # the kernel written itself, whole now: every state above it
        var own: List[Int] = [top]
        _ = _sent_above(own, List[Int](), 0)


def _path_into(entry: MemberStatePtr, key: String, mut path: List[Int]) raises:
    """The nested states parameter `key` ("a__b__name") walks through from the state at `entry`, appended to `path`.
    It ends at a state that is gone (its caller freed it: the set was made on its kept copy, which nothing else names; the
    walk refused the set_params after it was made). Nothing for a key with no `__`. Once per given parameter."""
    var rest = key.copy()
    var at = entry
    while True:  # small-loop(the depth of one key)
        var cut = rest.find("__")
        if cut < 0:
            return
        var newest = at
        if at[].record.pending != 0:
            newest = member_state_find(at[].record.pending)
        var h = _named_state(newest, String(rest[byte=0:cut]))
        if h <= 0:
            return
        try:
            at = member_state_find_held(h)
        except:
            return
        path.append(h)
        var tail = String(rest[byte=cut + 2:])
        rest = tail^


def member_state_write_reaches(entry: MemberStatePtr, keys: List[String]) raises:
    """Before a set_params that writes a Gaussian process kernel, its own or `kernel__name` (lane w824): every state above
    the kernel can take it again (`member_state_shared_written`). Refused in words, nothing changed, when one of them is
    a state of another library of the process, which this one cannot make again, or, for the kernel's own set_params,
    when a loaded estimator and its clone still share it (`member_state_own_written`: the write names neither). A scan
    of the keys for every other state; a scan of the table per state above a kernel."""
    var direct = _is_kernel(entry)
    var work = List[Int]()
    if direct:
        work.append(entry[].handle)
    var path = List[Int]()
    for k in range(len(keys)):  # small-loop(the given parameters, once per set_params)
        _path_into(entry, keys[k], path)
    for k in range(len(path)):  # small-loop(the nested states the keys walk through)
        if _is_kernel(member_state_find_held(path[k])) and not _has(work, path[k]):
            work.append(path[k])
    var i = 0
    while i < len(work):  # small-loop(the kernel and the states above it: a few)
        var at = member_state_find_held(work[i])
        var holders = member_state_holders_of(work[i])
        i += 1
        var apart = direct and at[].live and at[].free_pending and not at[].shared and len(holders) > 1
        for j in range(len(holders)):  # small-loop(the holders of one state: a few)
            var above = member_state_find_held(holders[j])
            if apart or above[].library != MEMBER_STATE_LIBRARY:
                var whose = String(" and its clone") if apart else String(" of another library of this process")
                raise Error("ValueError: mojolearn core C API: this " + entry[].record.name + " is held by a "
                    + above[].record.name + whose
                    + ": set its parameters through the estimator (set_params(kernel__<name>=...))")
            if not _has(work, holders[j]):
                work.append(holders[j])


def _sent_above(mut changed: List[Int], path: List[Int], top: Int) raises -> List[Int]:
    """`member_state_shared_written`'s walk: each state that names one of `changed`, and each above it, takes it again;
    `path` and `top` name the states the set_params itself sent already. Answers the states `top` itself takes again last."""
    var first = len(changed)
    var last = List[Int]()
    var i = 0
    while i < len(changed):  # small-loop(the states above one shared state; a nested state never holds its holder)
        var child = changed[i]
        i += 1
        var holders = member_state_holders_of(child)
        for j in range(len(holders)):  # small-loop(the holders of one state: a few)
            var above = member_state_find_held(holders[j])
            if i <= first and (holders[j] == top or _has(path, holders[j])) and _times_named(above, child) < 2:
                continue  # (on the key's own path: sent already)
            # lane w784: a state on the path that names the shared one twice (Sum(k1=K, k2=K)) was sent the one parameter
            # the key names; the other kept the old words
            if holders[j] == top:
                if not _has(last, child):
                    last.append(child)
                continue
            member_host_send_again(above[].plan, above[].state, above[].record, child)
            changed.append(holders[j])
    return last^


def _has(handles: List[Int], handle: Int) -> Bool:
    for k in range(len(handles)):  # small-loop(a few handles)
        if handles[k] == handle:
            return True
    return False


def _named_state(entry: MemberStatePtr, head: String) -> Int:
    """The nested state `head` names among the values of the state at `entry`: an ESTIMATOR parameter's, or a named
    member's of a list parameter; 0 none. A scan of its few values, once per nested key of a set_params."""
    for k in range(len(entry[].record.values)):  # small-loop(the state's named values)
        ref v = entry[].record.values[k]
        if v.kind == SCHEMA_VALUE_ESTIMATOR and entry[].record.keys[k] == head and len(v.handles) > 0:
            return Int(v.handles[0])
        if v.kind == SCHEMA_VALUE_ESTIMATOR_LIST:
            for i in range(min(len(v.keys), len(v.handles))):  # small-loop(the members of one list)
                if v.keys[i] == head:
                    return Int(v.handles[i])
    return 0


def _times_named(entry: MemberStatePtr, child: Int) raises -> Int:
    """How many places of the newest values of the state at `entry` name nested state `child`. A scan of its few values,
    once per holder of a written shared state."""
    var newest = entry
    if entry[].record.pending != 0:
        newest = member_state_find(entry[].record.pending)
    var named = member_host_caller_handles(newest[].record)
    var times = 0
    for k in range(len(named)):  # small-loop(the nested states one state names: a few)
        if named[k] == child:
            times += 1
    return times


def _names_shared(handle: Int) -> Bool:
    """Whether nested state `handle`, or one below it at any depth, is one several loaded states name (lane w784). A walk
    of its few nested states, once per nested state a clone takes over. Never raises."""
    var work: List[Int] = [handle]
    var i = 0
    while i < len(work):  # small-loop(the nested states of one state, at every depth)
        var h = work[i]
        i += 1
        try:
            var at = member_state_find_held(h)
            if at[].shared:
                return True
            var below = member_host_caller_handles(at[].record)
            for k in range(len(below)):  # small-loop(the nested states one state names: a few)
                if not _has(work, below[k]):
                    work.append(below[k])
        except:
            pass  # (a state that is gone names nothing)
    return False


def _values_rename(mut values: List[SchemaValue], old: Int, new: Int):
    """Nested state `old` of the named values replaced by its copy `new` wherever they name it."""
    for k in range(len(values)):  # small-loop(the state's named values)
        if values[k].kind != SCHEMA_VALUE_ESTIMATOR and values[k].kind != SCHEMA_VALUE_ESTIMATOR_LIST:
            continue
        for i in range(len(values[k].handles)):  # small-loop(one value's nested states)
            if Int(values[k].handles[i]) != old:
                continue
            values[k].handles[i] = Int64(new)
            if values[k].kind == SCHEMA_VALUE_ESTIMATOR:
                values[k].integer = Int64(new)
            if i < len(values[k].nested):
                values[k].nested[i].handle = Int64(new)


def _written_copy(handle: Int) -> Int:
    """A copy of nested state `handle` that shares nothing with it, minted (`_copy_alone`), the nested states it owns copied
    too at every depth. Lane w784: a fitted one's copy named its source's nested states and did not hold them, so a write
    through the copy reached the source, and the source's free left the copy naming a freed state. 0 when it cannot be
    made. Never raises. Once per `member_state_own_written` or clone's copy; an explicit work list, no recursion."""
    var top = _copy_alone(handle)
    if top <= 0:
        return 0
    var sources: List[Int] = [handle]
    var copies: List[Int] = [top]
    var i = 0
    while i < len(copies):  # small-loop(the fitted nested states of one state, at every depth)
        try:
            var src = member_state_find_held(sources[i])
            var dst = member_state_find(copies[i])
            var want = List[Int]()
            for k in range(len(dst[].record.values)):  # small-loop(the copy's named values)
                _owned_named(src, dst[].record.values[k], want)
            for k in range(len(want)):  # small-loop(the nested states it still shares with its source: a few)
                var below = _copy_alone(want[k])
                var one: List[Int] = [below if below > 0 else want[k]]
                member_state_hold_more(dst, one)
                if below <= 0:
                    continue  # (one that cannot be copied stays shared, held by both)
                member_state_mark_owned(below)
                _values_rename(dst[].record.values, want[k], below)
                sources.append(want[k])
                copies.append(below)
        except:
            pass
        i += 1
    return top


def _copy_alone(handle: Int) -> Int:
    """`_written_copy` of the one state: a fitted one with its fit (`_base_copy`; its values name its source's nested
    states), an unfitted one by its settings through a state blob (core/member_meta_archive.mojo `meta_foreign_named`: its
    nested states made anew, in the library that made it), its streams and its `lent_to` mark kept. 0 when it cannot be
    made; lane w784: and for a state no fit made that holds more than its settings (a neural block, a decode state, a
    schedule: core/member_meta_archive.mojo `_saves_whole`), whose settings are not the whole of it: a clone goes on
    naming the very state, as a clone of the state its caller made does (a loaded decode session's clone had a block
    without its weights). Lane w824: a kernel its caller freed while its holder keeps it is copied too. Never raises."""
    try:
        var src = member_state_find_held(handle)
        if _saves_whole(src[].plan.family):
            return 0
        if src[].record.fitted:
            return _base_copy(handle)
        var copy = meta_foreign_named(src[].library, src[].record)
        var dst = member_state_find(copy)
        dst[].record.lent_to = src[].record.lent_to.copy()
        if src[].record.seeds != 0 and src[].library == MEMBER_STATE_LIBRARY:
            _seed_marks_deep(src, dst)
        return copy
    except:
        return 0


def _owned_named(entry: MemberStatePtr, value: SchemaValue, mut want: List[Int]):
    """The states `value` names that the state at `entry` holds and owns, appended to `want` (each once). One kind
    compare for a value that names none."""
    if value.kind != SCHEMA_VALUE_ESTIMATOR and value.kind != SCHEMA_VALUE_ESTIMATOR_LIST:
        return
    for j in range(len(value.handles)):  # small-loop(one value's states)
        var h = Int(value.handles[j])
        if h <= 0 or not member_state_owns(entry, h):
            continue
        var listed = False
        for k in range(len(want)):  # small-loop(the states to hold: a few)
            listed = listed or want[k] == h
        if not listed:
            want.append(h)


def _grid_named(entry: MemberStatePtr, mut want: List[Int]):
    """The estimators among a search's candidate values appended to `want`, each once (lane w941): a search over a
    FrozenEstimator holds them, as scikit-learn's param_grid does, so that the fit finds the fits they hold when the caller
    freed its handles. A scan of the few candidate values. Never raises."""
    for k in range(len(entry[].record.grid_values)):  # small-loop(a search's candidate values)
        if entry[].record.grid_values[k].kind != SCHEMA_VALUE_ESTIMATOR:
            continue
        for j in range(len(entry[].record.grid_values[k].handles)):  # small-loop(one value's estimator)
            var h = Int(entry[].record.grid_values[k].handles[j])
            if h > 0 and not _has(want, h):
                want.append(h)


def member_seed_keep(entry: MemberStatePtr):
    """After a search's grid entry (capi `mojolearn_estimator_grid`): a stream among its candidates is held, and with a
    FrozenEstimator to search over the estimators among them are (`_grid_named`, lane w941)."""
    _seed_keep(entry)
    if len(entry[].record.grid_values) > 0 and _frozen_below(entry):
        var want = List[Int]()
        _grid_named(entry, want)
        member_state_hold_more(entry, want)


def _seed_want(entry: MemberStatePtr, mut want: List[Int]):
    """The streams the state's seed parameters name (and those of a replacement WAITING on it, which takes its place at
    the next fit) appended to `want`, and the record's `seeds` word set (core/seed_stream.mojo `seed_handles`). Never
    raises. Once per mint, set_params and waiting replacement; one load and compare while no stream was ever given (the
    word stays 0)."""
    if not member_state_streams_seen():
        return
    entry[].record.seeds = seed_handles(entry[].record, want)
    if entry[].record.pending != 0:
        try:
            var waiting = member_state_find(entry[].record.pending)
            waiting[].record.seeds = seed_handles(waiting[].record, want)
            entry[].record.seeds |= waiting[].record.seeds  # (the next fit runs with the waiting values)
        except:
            pass


def _seed_keep(entry: MemberStatePtr):
    """`_seed_want`, each stream held beside what the state holds (nothing for a state given none)."""
    var want = List[Int]()
    _seed_want(entry, want)
    member_state_hold_more(entry, want)


def _seed_marks_deep(src: MemberStatePtr, dst: MemberStatePtr):
    """The copy at `dst` of the state at `src` (a clone, made from settings whose bytes hold the integers) names its
    source's RandomStreams again AT EVERY DEPTH (core/seed_stream.mojo HOW A VALUE SAYS IT): its own values, grid and
    kept copies (`seed_marks_copy`), then each nested state its values or its kept copies name that is a copy of the
    source's (same parameter, same position, another handle), depth first, so a clone of three or more nested
    meta-estimators shares the streams of the deepest estimator too; each copy then holds its streams. A nested handle
    the copy shares with the source is the source's, marked already. Never raises; nothing for a source given none."""
    if src[].record.seeds == 0:
        return
    seed_marks_copy(src[].record, dst[].record)
    var from_handles = List[Int]()
    var to_handles = List[Int]()
    for k in range(len(src[].record.values)):  # small-loop(the source's named values)
        var at = _seed_at(dst[].record.keys, src[].record.keys[k])
        if at >= 0:
            _seed_pairs(src[].record.values[k], dst[].record.values[at], from_handles, to_handles)
    for u in range(min(len(src[].record.nested_values), len(dst[].record.nested_values))):  # small-loop(kept copies)
        for k in range(len(src[].record.nested_values[u])):  # small-loop(one kept copy's named values)
            var at = _seed_at(dst[].record.nested_keys[u], src[].record.nested_keys[u][k])
            if at >= 0:
                _seed_pairs(src[].record.nested_values[u][k], dst[].record.nested_values[u][at], from_handles,
                            to_handles)
    for p in range(len(from_handles)):  # small-loop(the nested copies: one to a few; this function again, a level down)
        try:
            var s = member_state_find_held(from_handles[p])
            var d = member_state_find_held(to_handles[p])
            if s[].record.seeds != 0:
                _seed_marks_deep(s, d)
        except:
            pass  # (a state its maker freed: the copy keeps what it was given)
    _seed_keep(dst)


def _seed_pairs(src: SchemaValue, dst: SchemaValue, mut from_handles: List[Int], mut to_handles: List[Int]):
    """The pairs of nested states two values name at the same position, a copy's handle differing from its source's,
    appended (a leaf of `_seed_marks_deep`: it calls nothing back)."""
    if src.kind != SCHEMA_VALUE_ESTIMATOR and src.kind != SCHEMA_VALUE_ESTIMATOR_LIST:
        return
    for i in range(min(len(src.handles), len(dst.handles))):  # small-loop(one value's nested states)
        if src.handles[i] > 0 and dst.handles[i] > 0 and src.handles[i] != dst.handles[i]:
            from_handles.append(Int(src.handles[i]))
            to_handles.append(Int(dst.handles[i]))


def _meta_nested_copies(entry: MemberStatePtr, mut want: List[Int], metas: List[Int]) -> List[Int]:
    """THE META'S OWN COPIES OF ITS NESTED META-ESTIMATORS' NESTED ESTIMATORS (lane w50-core for a search's META base;
    w51-native for every nested meta-estimator, `member_state_hold_callers`): for each position `u` of `metas`, each
    nested handle of that nested meta-estimator's named values (`record.nested_values[u]`) that the state does not
    already own is copied (`_base_copy`), the record's value set to the copy (its handle word, the value's int and its
    nested description), and the copy appended to `want` (the states it holds); a handle it already owns is kept and
    appended. A handle that cannot be copied (freed, another library's, not made by name, a family made again with
    holders) is left as given: the fit, clone or save then refuses it in its words, as before. Answers the copies made
    now (the caller marks them owned after the hold). Never raises. Once per construction or set_params; a handful of
    nested estimators."""
    var made = List[Int]()
    # a state with ONE nested estimator (a search, an IterativeImputer): the state it was given (its "estimator" value,
    # live at a construction), whose construction copies make a nested estimator its maker already freed
    # (`_kept_base_copy`); 0 when it cannot be read or there are several nested estimators
    var base_at = 0
    if len(entry[].record.nested_values) == 1:
        for k in range(len(entry[].record.keys)):  # small-loop(the state's named values)
            if entry[].record.keys[k] == "estimator" and entry[].record.values[k].kind == SCHEMA_VALUE_ESTIMATOR:
                try:
                    base_at = Int(member_state_find_held(Int(entry[].record.values[k].integer)))
                except:
                    base_at = 0
    for m in range(len(metas)):  # small-loop(the nested meta-estimators of one META)
        var u = metas[m]
        for k in range(len(entry[].record.nested_values[u])):  # small-loop(the nested meta-estimator's named values)
            var kind = entry[].record.nested_values[u][k].kind
            if kind != SCHEMA_VALUE_ESTIMATOR and kind != SCHEMA_VALUE_ESTIMATOR_LIST:
                continue
            for j in range(len(entry[].record.nested_values[u][k].handles)):  # small-loop(one value's nested states)
                var h = Int(entry[].record.nested_values[u][k].handles[j])
                if h <= 0:
                    continue  # None, 'drop', 'passthrough'
                if member_state_owns(entry, h):
                    want.append(h)
                    continue
                var live = True
                try:
                    _ = member_state_find(h)
                except:
                    live = False
                # a live handle copied; a freed one (job 0104 parity_a search row 7: the base's own nested estimator
                # freed before this search was made) made by name from the base state's construction copy of it
                var copy = 0
                if live:
                    copy = _base_copy(h)
                elif base_at != 0:
                    copy = _kept_base_copy(MemberStatePtr(unsafe_from_address=base_at), entry, k, j)
                if copy == 0:
                    continue
                made.append(copy)
                want.append(copy)
                entry[].record.nested_values[u][k].handles[j] = Int64(copy)
                if j == 0:
                    entry[].record.nested_values[u][k].integer = Int64(copy)
                if j < len(entry[].record.nested_values[u][k].nested):
                    entry[].record.nested_values[u][k].nested[j].handle = Int64(copy)
    return made^


def _base_copy(handle: Int, settings_only: Bool = False) -> Int:
    """One nested estimator of a search's META base copied for the search (`_meta_nested_copies`): a fitted state by
    its fitted copy (core/seam_meta.mojo `seam_meta_fitted_clone`: what the admission read from the caller's fitted
    handle stays), an unfitted one by the settings hand-over (core/member_meta_archive.mojo `meta_clone`, minted: the
    body `_clone_of` runs for these families; a waiting set_params replacement's newest values, as `member_state_clone`).
    0 when it is not copied (see the caller). `member_state_clone` itself is not called: its causal / parallel /
    conformal / explainer form constructs through `member_state_new_named`, which calls `member_state_hold_callers`
    (AGENTS.md part 6: no mutual recursion), so those four families are left as given. Never raises.
    `settings_only` (lane w60a-live-state, for `_renewing_clone`): a fitted state is copied by the settings hand-over
    too, unfitted, as scikit-learn's clone clones every nested estimator (and as `meta_clone` made it before)."""
    try:
        # lane w60-live-state: a state its C caller freed while a holder keeps it (the search an IterativeImputer
        # renews, `_renewing_clone`) is copied too; `_meta_nested_copies` hands live handles only (the held lookup
        # runs only after the live one refused)
        var src = member_state_find_held(handle)
        if src[].record.pending != 0:
            src = member_state_find(src[].record.pending)
        if src[].library != MEMBER_STATE_LIBRARY or not src[].record.named():
            return 0
        var fam = src[].plan.family
        if fam == MEMBER_FAMILY_CAUSAL or fam == MEMBER_FAMILY_CONFORMAL or fam == MEMBER_FAMILY_EXPLAIN:
            return 0
        var handle = 0
        if src[].record.fitted and not settings_only:
            # (lane w62a-audit: the source's fitted shape, kept by a META copy: it answers n_features_in_)
            handle = seam_meta_fitted_clone(src[].record.index, src[].record.keys, src[].record.values, src[].plan,
                                            src[].state, src[].record.labels, src[].record.fitted_shape,
                                            src[].record.y_dtype)
        else:
            handle = member_state_mint_made(meta_clone(src[].plan, src[].record, src[].state))
        if handle > 0 and src[].record.seeds != 0:
            _seed_marks_deep(src, member_state_find(handle))  # (one compare for a source given no stream)
        return handle
    except:
        return 0


def _kept_base_copy(base: MemberStatePtr, entry: MemberStatePtr, k: Int, j: Int) -> Int:
    """A FREED nested handle of a search's META base (handle `j` of the base's value `k`, `entry`'s
    `record.nested_values[0]`) made by name from the construction copy the base state kept of it
    (core/member_meta_archive.mojo `meta_kept_copy`; core/member_host_params.mojo `member_host_named_state`, a META by
    its admission), minted: the search's own unfitted copy (`_meta_nested_copies`). 0 when there is no such copy, its
    class is one `_base_copy` leaves as given, or its construction refuses. Never raises; once per freed handle."""
    try:
        var u = meta_kept_copy(base[].record, entry[].record.nested_values[0], k, j)
        if u < 0:
            return 0
        var index = base[].record.nested_index[u]
        var fam = schema_estimator_ref(index)[].family
        if fam == MEMBER_FAMILY_CAUSAL or fam == MEMBER_FAMILY_CONFORMAL or fam == MEMBER_FAMILY_EXPLAIN:
            return 0
        var made = member_host_named_state(index, base[].record.nested_keys[u], base[].record.nested_values[u])
        return member_state_mint_made(made^)
    except:
        return 0


def _own_nested(e: SchemaEstimator, handle: Int) raises:
    """The state `handle` (of estimator `e`) takes its own copies of the nested estimators its record names
    (`member_host_nested_clones`), holds and owns them (`member_state_keep_owned`), and its record's values name the
    copies. A refusal frees the copies and the state. Once per CAUSAL construction."""
    var clones = List[Int]()
    try:
        var minted = member_state_at(e.family, handle)
        var owned = member_host_nested_clones(e, minted[].record.keys, minted[].record.values, clones)
        for k in range(len(owned)):  # small-loop(the named values of one construction)
            if owned[k].kind == SCHEMA_VALUE_ESTIMATOR and len(owned[k].nested) > 0 and len(owned[k].handles) > 0:
                owned[k].nested[0].handle = owned[k].handles[0]
        var kept = 0
        while kept < len(clones):  # small-loop(the nested models: one to three)
            member_state_keep_owned(handle, clones[kept])
            kept += 1
        swap(minted[].record.values, owned)
    except error:
        for k in range(len(clones)):  # small-loop(the copies made so far)
            try:
                member_state_free(member_state_find(clones[k])[].family, clones[k])
            except:
                pass
        try:
            member_state_free(e.family, handle)
        except:
            pass
        raise error^


def _named_lifted(e: SchemaEstimator, index: Int, keys: List[String], values: List[SchemaValue],
                  mut minted: List[Int]) raises -> MemberNamed:
    """The construction by name (`member_host_named_state`) after the param groups of a "dict_lift" param are lifted
    into states (core/member_host_params.mojo `member_host_lift_groups`; their handles appended to `minted`, freed here
    on a refusal). An estimator without such a param (`tree_params` False) is made from the values as given. Once per
    construction."""
    if not e.tree_params:
        return member_host_named_state(index, keys, values)
    # lane audit-move-c (CARE): `member_host_lift_groups` rewrites TREE values only, so the copy of every given value
    # (arrays included) is made only when one is a TREE; one kind compare per value otherwise
    var has_tree = False
    for k in range(len(values)):  # small-loop(the given values, once per construction)
        if values[k].kind == SCHEMA_VALUE_TREE:
            has_tree = True
    if not has_tree:
        return member_host_named_state(index, keys, values)
    var lifted = values.copy()
    member_host_lift_groups(e.params, keys, lifted, minted)
    try:
        return member_host_named_state(index, keys, lifted)
    except error:
        member_host_free_minted(minted)
        minted.clear()
        raise error^


def _mint_lifted(var made: MemberNamed, minted: List[Int]) raises -> Int:
    """`member_state_mint_made`, the lifted param groups freed when the mint is refused. Once per construction."""
    try:
        return member_state_mint_made(made^)
    except error:
        member_host_free_minted(minted)
        raise error^


def member_state_new(family: Int, params: Int, n_params: Int, device: Int) raises -> Int:
    """A NEW state of `family` from its raw construction words (`params`, `n_params` of them), on `device` (lane
    thin4-core, thin4-g3 NEEDS FROM CORE 2: the body of capi/mojolearn_core_capi.mojo `mojolearn_member_new`, moved
    statement for statement, so the C root and the Mojo API's Member(family, params) run ONE body): the late-bound
    entries published, the route of the kind NEW word 0 names resolved ONCE (a kind-dependent family) and kept with the
    state, the state's record read once, then minted into the table; a refused mint frees the NEW state first. Answers
    the handle. Once per construction."""
    member_state_publish_late(family)  # lane wire-core2: the late-bound entries (two compares for other families)
    var plan = member_route(family, member_route_new_kind(family, params, n_params), device,
                            MEMBER_ROUTE_MODE_DEFAULT, -1)
    var call = MemberCall(plan.route)
    call.params = params
    call.param_count = n_params
    _ = member_call(plan.member, MEMBER_OP_NEW, call)
    var made = call.state
    try:
        # the state's record (its kind-exact mask and class name: one metadata call, once here), kept in the entry
        var record = member_host_record(plan, made)
        return member_state_mint(plan.copy(), made, record^)
    except error:
        # the mask or the table refused (full): the NEW state goes first, the words are returned
        member_state_unmade(plan, made)
        raise error^


def member_state_clone(entry: MemberStatePtr, mut family: Int) raises -> Int:
    """scikit-learn's clone of the state at `entry` (lane thin4-core, thin4-g3 NEEDS FROM CORE 2: the body of
    capi/mojolearn_core_capi.mojo `mojolearn_estimator_clone`, moved, so the C root and the Mojo API's Member.clone run
    ONE body): a NEW UNFITTED state with the state's parameters. A causal / parallel / conformal / explainer class is
    made by name again from the record's named values (its admission or attach hook, holding the caller's estimators
    as the original does); every other state, META ones included, through the settings hand-over
    (core/member_meta_archive.mojo `meta_clone`). Sets `family` to the clone's family; answers its handle. Refused in
    words for a state not made by name. Once per clone."""
    if not entry[].record.named():
        raise Error("ValueError: mojolearn core C API: clone reads the schema: the state was made by "
            + "mojolearn_member_new, not by name")
    if entry[].record.pending != 0:
        # lane fix-py (round5 Python test_clone_is_the_cores: `m.n_clusters = 3` on a fitted KMeans, then clone, gave
        # n_clusters 2): a set_params whose fit could not be carried made a state that WAITS for the next fit
        # (core/member_host_params.mojo `_wait`); get_params answers its values, and so does scikit-learn's clone,
        # which is made from get_params. The clone is made from the waiting state (its record holds the newest named
        # values). One compare for every other clone
        var waiting = member_state_find(entry[].record.pending)
        var made = _clone_of(waiting, family)
        _hold_shared(entry, made)
        return made
    var handle = _clone_of(entry, family)
    _hold_shared(entry, handle)
    return handle


def _hold_shared(entry: MemberStatePtr, clone: Int):
    """The clone also HOLDS each state its values name that the cloned state at `entry` owns (lane w773: the nested state
    a loaded estimator was made with, core/member_meta_archive.mojo `_load_owns`, core/archive_load_state.mojo
    `_named_owning`), so it goes with the last of the two and the clone's get_params never names a freed state. One kind
    compare per named value of the clone; one locked read per state it names. Once per clone. Never raises."""
    try:
        var at = member_state_find(clone)
        var want = List[Int]()
        for k in range(len(at[].record.values)):  # small-loop(the clone's named values)
            _owned_named(entry, at[].record.values[k], want)
        member_state_hold_more(at, want)
        for k in range(len(want)):  # small-loop(the nested states the clone took over: a few)
            if not _names_shared(want[k]):
                continue  # (copied by the first of the two that writes to it: `member_state_own_written`)
            # lane w776: a write to a state several loaded states name reaches every holder, and a clone is none of them:
            # it takes a copy of its own now, and is made again from it. Lane w784: one ABOVE such a state too: copied at
            # the first write through the loaded holder, the copy's nested states were each made alone, so the one kernel
            # its members named became two, or was no longer the one another loaded estimator names. Now the clone takes
            # the copy (scikit-learn's clone copies each nested object by itself) and the loaded states keep theirs whole
            _own_copy_taken(at, want[k])
        if entry[].family == MEMBER_FAMILY_GP:
            # lane w824: a kernel the caller made and the cloned state was given: the clone named that very kernel, so a
            # set_params of one of the two reached the other. (A kernel's own clone owns copies already.) One copy of the
            # kernel a clone; one compare for every other family
            var given = member_host_caller_handles(at[].record)
            for k in range(len(given)):  # small-loop(the kernels one state names: one or two)
                if not member_state_owns(at, given[k]) and _is_kernel(member_state_find_held(given[k])):
                    _own_copy_taken(at, given[k])
    except:
        pass


def _own_copy_taken(at: MemberStatePtr, shared: Int) raises:
    """The state at `at` takes a copy of its own of nested state `shared` (`_written_copy`), is made again from it and lets
    go of `shared`. Nothing when it cannot be copied. Once per nested state a clone takes a copy of."""
    var copy = _written_copy(shared)
    if copy <= 0:
        return
    _values_rename(at[].record.values, shared, copy)
    var one: List[Int] = [copy]
    member_state_hold_more(at, one)
    member_state_mark_owned(copy)
    member_host_send_again(at[].plan, at[].state, at[].record, copy)
    var held = List[Int]()
    for j in range(len(at[].held)):  # small-loop(the states the clone holds: a few)
        if at[].held[j] != shared:
            held.append(at[].held[j])
    member_state_hold_set(at, held)


def _clone_of(entry: MemberStatePtr, mut family: Int) raises -> Int:
    """`member_state_clone`'s body for the state at `entry` (its own values, or the waiting state's). Once per clone."""
    var fam = entry[].plan.family
    if fam == MEMBER_FAMILY_CAUSAL or fam == MEMBER_FAMILY_CONFORMAL or fam == MEMBER_FAMILY_EXPLAIN:
        var cloned = member_state_new_named(entry[].record.index, entry[].record.keys, entry[].record.values)
        family = fam
        return cloned
    if fam == MEMBER_FAMILY_ENSEMBLE and len(entry[].plan.params) > 0:
        # lane w931: scikit-learn's clone of a FrozenEstimator is the FrozenEstimator (frozen/_frozen.py
        # `__sklearn_clone__`), its fit with it: a fitted copy here, and (lane w931a) a meta-estimator over one is made
        # again over a fitted copy of it (`_renewing_clone`). The settings hand-over below lost the fit, and the clone's
        # fit was then refused. A few compares and one walk of the nested estimators per clone of a meta-estimator
        var meta_kind = Int(entry[].plan.params[0])
        if meta_kind == META_FROZEN and entry[].record.fitted:
            try:
                var frozen = seam_meta_fitted_clone(entry[].record.index, entry[].record.keys, entry[].record.values,
                                                    entry[].plan, entry[].state, entry[].record.labels,
                                                    entry[].record.fitted_shape, entry[].record.y_dtype)
                family = fam
                return frozen
            except:
                pass  # (its estimator's state is gone, a file's that names none: the settings hand-over, as before)
        if meta_kind != META_FROZEN and _frozen_below(entry):
            return _renewing_clone(entry, family)
    if fam == MEMBER_FAMILY_ENSEMBLE and (_renews_callers(entry) or (entry[].record.seeds & SEED_NESTED) != 0):
        return _renewing_clone(entry, family)  # (a nested estimator or splitter given a stream: the clone shares it)
    var made = meta_clone(entry[].plan, entry[].record, entry[].state)
    seed_marks_copy(entry[].record, made.record)  # the bytes hold the integers; the clone shares the streams
    var made_family = made.plan.family
    var handle: Int
    if fam == MEMBER_FAMILY_GP and entry[].record.role == SCHEMA_ESTIMATOR_SPEC and len(
            member_host_caller_handles(entry[].record)) > 0:
        # a kernel of kernels (lane w773): its operands are copies of its own, as scikit-learn's clone makes them, never
        # the cloned kernel's, which go when that one is freed. One compare for every other family
        handle = member_state_mint_words(made^)
    else:
        handle = member_state_mint_made(made^)
    family = made_family
    return handle


def _renewing_clone(entry: MemberStatePtr, mut family: Int) raises -> Int:
    """THE CLONE OF A META THAT RENEWS ITS SEARCH PER FIT (lane w60-live-state; box job cpc1-0003, iterimp_meta_check
    row 4: the clone of IterativeImputer(GridSearchCV(...)) refused at its fit "the search given to this
    IterativeImputer was freed"): the settings hand-over (`meta_clone`) made the nested search from its settings,
    admitted the imputer over it and FREED it (core/member_meta_archive.mojo `_construct`: the META holds clones), but an
    imputer, RFE or carrier over a search admits that search again from its state at every fit, so the clone's fit read
    a freed state. Here each nested estimator the state's values name is copied (`_base_copy`: scikit-learn's clone of
    the nested object, from its current settings; a held one too), the class made by name over the copies
    (`member_state_new_named`: its admission, and the hold of its callers, as any construction), and each copy let go by
    its maker (`member_state_free`: the clone holds it, so it goes with the clone; one owner). A handle that is not
    copied (another library's, not made by name) is given as it is and held by the clone as by the original. A
    search over a search base keeps its grid and folds (`meta_lend_grid`). Once per clone: one copy per nested
    estimator, nothing per fit."""
    var values = entry[].record.values.copy()
    var copies = List[Int]()
    for k in range(len(values)):  # small-loop(the state's named values, once per clone)
        if values[k].kind != SCHEMA_VALUE_ESTIMATOR and values[k].kind != SCHEMA_VALUE_ESTIMATOR_LIST:
            continue
        for j in range(len(values[k].handles)):  # small-loop(one value's nested states: one to a few)
            var h = Int(values[k].handles[j])
            if h <= 0:
                continue  # None, 'drop', 'passthrough'
            var copy = 0
            var frozen = _frozen_form(h)  # lane w931a: a FrozenEstimator is copied with its fit, wherever it stands
            if frozen == 1:
                copy = _base_copy(h)
            elif entry[].record.seeds != 0:
                # a stream somewhere below: an estimator used fitted is copied with its fit, a meta-estimator over one
                # by this function again (each level's copies share the streams), one its maker freed from the copy of
                # its values this state's construction kept
                var deeper = 0
                try:
                    var src = member_state_find_held(h)
                    if (src[].plan.family == MEMBER_FAMILY_ENSEMBLE and src[].library == MEMBER_STATE_LIBRARY
                            and src[].record.pending == 0 and (frozen == 2 or (src[].record.seeds & SEED_NESTED) != 0)):
                        deeper = Int(src)
                except:
                    deeper = 0
                if not _seed_cloned(entry, entry[].record.keys[k]):
                    copy = _base_copy(h)
                elif deeper != 0:
                    var deeper_family = 0
                    copy = _renewing_clone(MemberStatePtr(unsafe_from_address=deeper), deeper_family)
                else:
                    copy = _base_copy(h, True)
                if copy == 0:
                    copy = _own_kept_copy(entry, k, j)
            elif frozen == 2:
                var below = member_state_find_held(h)
                if below[].record.pending != 0:
                    below = member_state_find(below[].record.pending)
                if below[].library == MEMBER_STATE_LIBRARY and below[].record.named():
                    var below_family = 0
                    copy = _renewing_clone(below, below_family)
            else:
                copy = _base_copy(h, True)  # lane w60a-live-state: unfitted, as scikit-learn's clone (and meta_clone)
            if copy == 0:
                continue
            copies.append(copy)
            values[k].handles[j] = Int64(copy)
            if j == 0:
                values[k].integer = Int64(copy)
            if j < len(values[k].nested):
                values[k].nested[j] = tree_nested_of(Int64(copy))
    var handle = 0
    try:
        handle = member_state_new_named(entry[].record.index, entry[].record.keys, values)
    finally:
        # the clone holds its copies (or refused: nothing does); their maker lets go of each either way
        for c in range(len(copies)):  # small-loop(the copies made for this clone)
            try:
                member_state_free(member_state_find(copies[c])[].family, copies[c])
            except:
                pass
    var made = member_state_find(handle)
    meta_lend_grid(made[].record, entry[].record)
    if entry[].record.seeds != 0:
        _seed_keep(made)  # (a stream among the grid's values)
    family = made[].family
    return handle


# ---------------------------------------------------------------- A RandomStream GIVEN AS A SEED (core/seed_stream.mojo)


def _seed_cloned(entry: MemberStatePtr, name: String) raises -> Bool:
    """Whether the state CLONES AND FITS the nested estimator its parameter `name` gives (so the clone's seed is drawn);
    False for one it uses as it was fitted (cv='prefit', an explained model), borrows or keeps. Once per nested
    parameter of a state given a stream."""
    ref e = schema_estimator_ref(entry[].record.index)[]
    for j in range(len(e.params)):  # small-loop(the estimator's parameters)
        if e.params[j].name == name:
            return (e.params[j].est_fitted == SCHEMA_FITTED_CLONE and not e.params[j].est_prefit
                    and not (e.params[j].est_prefit_when >= 0 and schema_cond_holds(
                        e, e.params[j].est_prefit_when, entry[].record.keys, entry[].record.values)))
    return False


def _seed_per_fit(entry: MemberStatePtr) raises -> Bool:
    """Whether the state is a search (GridSearchCV, RandomizedSearchCV, the halving searches, the cross-validation
    functions' carrier): every fit of its estimator, plain or a meta-estimator, takes its own seed at the search's fit
    admission (model_selection/meta_admit_search.mojo `_search_admit`, core/seed_fit_words.mojo THE RULE), so
    `_seed_into` draws nothing for it or for its grid. Two compares for every other state."""
    ref e = schema_estimator_ref(entry[].record.index)[]
    return meta_admit_search_serves(e) and len(entry[].record.nested_index) == 1


def _seed_by_nested_fit(entry: MemberStatePtr) -> Bool:
    """Whether the state is a meta-estimator whose fit gives each nested fit its own seed (core/seed_fit_words.mojo THE
    RULE; ensemble/ensemble_member.mojo `_seed_unit`), or sets its members' seeds from its own random_state (Bagging,
    AdaBoost, as scikit-learn's `_set_random_states`): `_seed_into` then draws nothing for its nested estimators (its
    `cv` splitter still draws, once, before the folds are made). An IterativeImputer draws one seed per fit for its
    estimator here, as before. Two compares for every other state."""
    if entry[].plan.family != MEMBER_FAMILY_ENSEMBLE or len(entry[].plan.params) != META_PARAM_COUNT:
        return False
    return Int(entry[].plan.params[0]) != META_ITERIMP


def _seed_splitter(handle: Int) -> Bool:
    """Whether nested state `handle` is a splitter (a meta-estimator's `cv`). Never raises."""
    try:
        return member_state_find_held(handle)[].family == MEMBER_FAMILY_SPLIT
    except:
        return False


def _own_kept_copy(entry: MemberStatePtr, k: Int, j: Int) -> Int:
    """Nested handle `j` of the state's value `k` made by name from the copy of its values the state's construction kept
    (core/meta_kept_copy.mojo), minted; 0 when it kept none or the construction refuses. Never raises."""
    try:
        var u = meta_kept_copy(entry[].record, entry[].record.values, k, j)
        if u < 0:
            return 0
        var made = member_host_named_state(entry[].record.nested_index[u], entry[].record.nested_keys[u],
                                           entry[].record.nested_values[u])
        return member_state_mint_made(made^)
    except:
        return 0


struct SeedRun(Movable):
    """What ONE call does for the streams its state or its arguments name: the seeds it drew, the copies it made of
    nested estimators to carry theirs, and the state whose values are put back after it (`member_seed_end`)."""
    var taken: SeedTaken
    var temps: List[Int]           # nested copies made for this call, freed at its end
    var held: List[Int]            # the caller's nested states kept alive while a copy stands in their place
    var entry: Int                 # the state's entry (0: only the call's own arguments drew)
    var seeds: Int                 # its record's `seeds` word
    var keys: List[String]         # its parameters a copy stands in, and what the caller gave them
    var values: List[SchemaValue]
    var fits: Bool                 # the call fits the state again (False: it reads the fit, which must be carried)
    # the call is the caller's own fit of a table state (`_seed_fit`): a meta-estimator's fit is told so
    # (SEED_QUERY_TOP) and gives each of its nested fits a seed of its own (core/seed_fit_words.mojo THE RULE)
    var told: Bool

    def __init__(out self):
        self.fits = True
        self.told = False
        self.taken = SeedTaken()
        self.temps = List[Int]()
        self.held = List[Int]()
        self.entry = 0
        self.seeds = 0
        self.keys = List[String]()
        self.values = List[SchemaValue]()

    def idle(self) -> Bool:
        """Nothing drawn, made or put in place: `member_seed_end` has nothing to do."""
        return self.entry == 0 and len(self.taken.streams) == 0 and len(self.temps) == 0


def _seed_at(keys: List[String], name: String) -> Int:
    for k in range(len(keys)):  # small-loop(one state's named values)
        if keys[k] == name:
            return k
    return -1


def _seed_source(entry: MemberStatePtr, k: Int, j: Int) raises -> Int:
    """A fresh UNFITTED state of nested handle `j` of the state's value `k`, for its seeds to be set on: 0 when nothing
    below it holds a stream, -1 when the other library of the process made it. A plain estimator is the copy of its
    values the construction kept (what a fit without a stream uses: a later set_params on the caller's object does not
    reach it); a splitter and a meta-estimator (its grid with it) are cloned from the state itself, which this one
    holds."""
    var h = Int(entry[].record.values[k].handles[j])
    var live = 0
    try:
        var src = member_state_find_held(h)
        if src[].record.pending != 0:
            src = member_state_find(src[].record.pending)
        live = Int(src)
    except:
        live = 0
    var u = meta_kept_copy(entry[].record, entry[].record.values, k, j)
    if live != 0:
        var src = MemberStatePtr(unsafe_from_address=live)
        if src[].library != MEMBER_STATE_LIBRARY:
            return -1 if src[].record.seeds != 0 else 0
        if u < 0 or src[].plan.family == MEMBER_FAMILY_ENSEMBLE:
            if src[].record.seeds == 0:
                return 0
            var family = 0
            return member_state_clone(src, family)
    if u < 0:
        return 0
    var found = False
    for q in range(len(entry[].record.nested_values[u])):  # small-loop(the nested estimator's named values)
        ref v = entry[].record.nested_values[u][q]
        if seed_marked(v):
            found = True
        elif v.kind == SCHEMA_VALUE_ESTIMATOR or v.kind == SCHEMA_VALUE_ESTIMATOR_LIST:
            for i in range(len(v.handles)):  # small-loop(the states that value names)
                try:
                    found = found or member_state_find_held(Int(v.handles[i]))[].record.seeds != 0
                except:
                    pass
    if not found:
        return 0
    return member_state_new_named(entry[].record.nested_index[u], entry[].record.nested_keys[u],
                                  entry[].record.nested_values[u])


def _seed_foreign(handle: Int, mut run: SeedRun) raises:
    """The seeds of a nested estimator the OTHER library of the process made (device='cpu' inside a GPU
    meta-estimator), drawn and set on it by that library (core/column_forward.mojo `column_forward_set_seeds`: its own
    set_params, `a__b` names included); its values then name their streams again. The meta-estimator clones it in that
    library when it is made again."""
    var entry = member_state_find_held(handle)
    var names = List[String]()
    var seeds = List[Int64]()
    var kept_keys = entry[].record.keys.copy()
    var kept_values = entry[].record.values.copy()
    for k in range(len(kept_values)):  # small-loop(its named values)
        if seed_marked(kept_values[k]):
            seed_redraw(kept_values[k], run.taken, True)
            names.append(kept_keys[k].copy())
            seeds.append(kept_values[k].integer)
    for k in range(len(kept_values)):  # small-loop(its named values: the estimators among them)
        if kept_values[k].kind != SCHEMA_VALUE_ESTIMATOR and kept_values[k].kind != SCHEMA_VALUE_ESTIMATOR_LIST:
            continue
        for j in range(len(kept_values[k].handles)):  # small-loop(one value's nested states)
            var u = meta_kept_copy(entry[].record, entry[].record.values, k, j)
            if u < 0:
                continue
            var head = kept_values[k].keys[j].copy() if j < len(kept_values[k].keys) else kept_keys[k].copy()
            for q in range(len(entry[].record.nested_values[u])):  # small-loop(the nested estimator's named values)
                if seed_marked(entry[].record.nested_values[u][q]):
                    var value = entry[].record.nested_values[u][q].copy()
                    seed_redraw(value, run.taken, True)
                    names.append(head + "__" + entry[].record.nested_keys[u][q])
                    seeds.append(value.integer)
    if len(names) == 0:
        return
    for s in range(len(run.taken.streams)):  # small-loop(the streams drawn: alive while set_params replaces the values)
        if member_state_hold_held(run.taken.streams[s]):
            run.held.append(run.taken.streams[s])
    var nested_keys = entry[].record.nested_keys.copy()
    var nested_values = entry[].record.nested_values.copy()
    column_forward_set_seeds(entry[].library, handle, names, seeds)
    for k in range(len(kept_values)):  # small-loop(its named values: the streams named again)
        if seed_marked(kept_values[k]):
            var at = _seed_at(entry[].record.keys, kept_keys[k])
            if at >= 0:
                entry[].record.values[at] = kept_values[k].copy()
    for u in range(min(len(nested_values), len(entry[].record.nested_values))):  # small-loop(its nested estimators)
        for q in range(len(nested_values[u])):  # small-loop(one nested estimator's named values)
            if seed_marked(nested_values[u][q]):
                var at = _seed_at(entry[].record.nested_keys[u], nested_keys[u][q])
                if at >= 0:
                    entry[].record.nested_values[u][at].handles = nested_values[u][q].handles.copy()
    _seed_keep(entry)


def _seed_into(entry: MemberStatePtr, nested: Bool, keep: Bool, top: Bool, mut run: SeedRun) raises:
    """The state at `entry` made again with a new seed for each stream (core/seed_stream.mojo THE ORDER: its own
    parameters in the schema's order, then, with `nested`, each nested estimator's, depth first): the body of
    set_params (core/member_host_params.mojo `_set_plain`), so a fitted state keeps its fit until the fit that follows
    replaces it, a warm start included. `keep`: the values go on naming their streams. `top`: the caller's state, whose
    nested handles `member_seed_end` puts back. A search over a plain estimator draws nothing here for that estimator
    or its grid: its fit admission draws one seed per fit (`_seed_per_fit`). Once per call that draws."""
    ref e = schema_estimator_ref(entry[].record.index)[]
    var per_fit = _seed_per_fit(entry)
    # the caller's own meta-estimator (`top`, whose fit is told so: `_seed_fit`) gives each nested fit its own seed; a
    # copy made inside another call draws one per fit here, as before, which its nested fits take
    var by_nested_fit = top and run.told and (per_fit or _seed_by_nested_fit(entry))
    var keys = List[String]()
    var values = List[SchemaValue]()
    var owned = List[Int]()  # (lane w773) the nested states a loaded state owns, still its own while copies stand in
    for j in range(len(e.params)):  # small-loop(the estimator's parameters)
        var k = _seed_at(entry[].record.keys, e.params[j].name)
        if k >= 0 and seed_marked(entry[].record.values[k]):
            var value = entry[].record.values[k].copy()
            seed_redraw(value, run.taken, keep)
            keys.append(e.params[j].name.copy())
            values.append(value^)
    for g in range(len(entry[].record.grid_values)):  # small-loop(a search's candidate values: kept by the remake)
        if seed_marked(entry[].record.grid_values[g]) and not per_fit:
            seed_redraw(entry[].record.grid_values[g], run.taken, keep)
            if len(keys) == 0 and len(entry[].record.keys) > 0:
                # the search reads its grid when it is admitted: a value it has sent again, so it is
                keys.append(entry[].record.keys[0].copy())
                values.append(entry[].record.values[0].copy())
    if nested:
        for j in range(len(e.params)):  # small-loop(the estimator's parameters)
            var k = _seed_at(entry[].record.keys, e.params[j].name)
            if k < 0 or (entry[].record.values[k].kind != SCHEMA_VALUE_ESTIMATOR
                         and entry[].record.values[k].kind != SCHEMA_VALUE_ESTIMATOR_LIST):
                continue
            if not _seed_cloned(entry, e.params[j].name) or (per_fit and e.params[j].name == "estimator"):
                continue
            var value = entry[].record.values[k].copy()
            var changed = False
            for i in range(len(value.handles)):  # small-loop(one value's nested states)
                if value.handles[i] <= 0:
                    continue  # None, 'drop', 'passthrough'
                if by_nested_fit and not _seed_splitter(Int(value.handles[i])):
                    continue  # (each of its fits takes its own seed at the meta-estimator's fit: `_seed_by_nested_fit`)
                var copy = _seed_source(entry, k, i)
                if copy == 0:
                    continue
                changed = True
                if copy < 0:
                    _seed_foreign(Int(value.handles[i]), run)
                    continue
                run.temps.append(copy)
                _seed_into(member_state_find(copy), True, keep, False, run)
                value.handles[i] = Int64(copy)
                if value.kind == SCHEMA_VALUE_ESTIMATOR:
                    value.integer = Int64(copy)
                if i < len(value.nested):
                    value.nested[i] = tree_nested_of(Int64(copy))
            if not changed:
                continue
            if top:
                for i in range(len(entry[].record.values[k].handles)):  # small-loop(the caller's nested states)
                    var h = Int(entry[].record.values[k].handles[i])
                    if h > 0 and member_state_owns(entry, h):
                        owned.append(h)
                    if h > 0 and member_state_hold_held(h):
                        run.held.append(h)
                run.keys.append(e.params[j].name.copy())
                run.values.append(entry[].record.values[k].copy())
            var at = _seed_at(keys, e.params[j].name)
            if at >= 0:
                values[at] = value^
            else:
                keys.append(e.params[j].name.copy())
                values.append(value^)
    if len(keys) == 0:
        return
    _set_plain(entry[].plan, entry[].state, entry[].record, keys, values)
    if entry[].record.pending != 0:
        if not run.fits:
            # the call reads the fit (a mixture's sample), so a state without it must not take its place
            var words = entry[].record.pending_text.copy()
            member_host_pending_drop(entry[].record)
            raise Error(words)
        member_host_apply_pending(entry[].plan, entry[].state, entry[].record, False)
    member_state_hold_callers(entry)
    member_state_hold_more(entry, owned)  # nothing for an empty list


def member_seed_begin(entry: MemberStatePtr, nested: Bool, mut run: SeedRun) raises:
    """Before a call that draws (core/seed_stream.mojo THE CALLS THAT DRAW): the state at `entry` made again with the
    seeds this call runs with. The caller reads the entry's plan and state word after it, and ends with `member_seed_end`
    on every path. A refusal here leaves the state as it was (the seeds it drew are used: core/seed_stream_words.mojo NO
    GIVING BACK). A replacement WAITING for the next fit goes on waiting through a call that is no fit: that call reads
    the fit the old values made."""
    run.entry = Int(entry)
    run.seeds = entry[].record.seeds
    var waiting = 0
    var waiting_text = String("")
    if not run.fits:
        waiting = entry[].record.pending
        waiting_text = entry[].record.pending_text.copy()
        entry[].record.pending = 0
    try:
        _seed_into(entry, nested, True, True, run)
    except error:
        if waiting != 0:
            entry[].record.pending = waiting
            entry[].record.pending_text = waiting_text^
        member_seed_end(run)
        raise error^
    if waiting != 0:
        entry[].record.pending = waiting
        entry[].record.pending_text = waiting_text^
    entry[].record.seeds = SEED_DRAWN  # (a fit this call makes of the same state draws no second seed)


def member_seed_end(mut run: SeedRun):
    """After a call that drew, returned or refused: the caller's nested estimators back in the state's values, the copies
    freed. The seeds stay drawn (core/seed_stream_words.mojo NO GIVING BACK). Never raises; nothing for a call that drew
    nothing."""
    if run.idle():
        return
    if run.entry != 0:
        var entry = MemberStatePtr(unsafe_from_address=run.entry)
        for k in range(len(run.keys)):  # small-loop(the parameters a copy stood in)
            var at = _seed_at(entry[].record.keys, run.keys[k])
            if at >= 0:
                entry[].record.values[at] = run.values[k].copy()
        entry[].record.seeds = run.seeds
        if len(run.keys) > 0:
            member_state_hold_callers(entry)
        run.entry = 0
    var held = List[Int]()
    swap(held, run.held)
    member_state_let_go(held^)  # the caller's nested states
    for k in range(len(run.temps)):  # small-loop(the copies)
        try:
            member_state_free(member_state_find(run.temps[k])[].family, run.temps[k])
        except:
            pass
    run.temps = List[Int]()
    run.taken = SeedTaken()


def member_seed_call(entry: MemberStatePtr, operation: Int, query: Int, mut run: SeedRun) raises:
    """`member_seed_begin` for a call of the method of (`operation`, `query`: -1 none) when that method draws and is no
    fit (a fit's own body draws, `member_state_fit`). The caller tests `record.seeds` first."""
    if entry[].record.seeds == SEED_DRAWN:
        return
    ref e = schema_estimator_ref(entry[].record.index)[]
    for m in range(len(e.methods)):  # small-loop(the class's methods)
        if e.methods[m].op != operation or e.methods[m].query != query:
            continue
        var draws = seed_method_draws(e.family, operation, e.methods[m].name, entry[].record.fitted)
        if draws != SEED_DRAWS_NONE:
            # (a mixture's sample and a conformal class's conformalize read the fit; a splitter, a sampler and an
            # explainer have none, and the others make it again)
            run.fits = draws == SEED_DRAWS_ALL or (e.family != MEMBER_FAMILY_MIXTURE
                                                   and e.family != MEMBER_FAMILY_CONFORMAL)
            member_seed_begin(entry, draws == SEED_DRAWS_ALL, run)
        return


def member_seed_function(name: String, params: List[SchemaParam], answered: List[String], keys: List[String],
                         mut values: List[SchemaValue], mut run: SeedRun) raises:
    """Before FUNCTION `name` (its public path: model_selection.cross_validate) runs: the streams among its arguments made
    the seeds they draw (`seed_given_draw`'s order),
    then, in the order of its parameters, what it is given that HOLDS a stream: a splitter or a resampling method, and an
    estimator it clones and fits (an unfitted one, or a meta-estimator given to a function with a `cv`), replaced by a
    copy with its seeds drawn; the estimator of a `fit_*` function, fitted in place, with them drawn on it. A PLAIN
    estimator given to a function with a `cv` (cross_validate, cross_val_score, ...) is left marked: the function's
    carrier search draws one seed for each of its fits (core/seed_stream.mojo EVERY FIT DRAWS), after the `cv` drawn here.
    A fitted estimator given to be read is left as it is, and so is a state the function may answer back (`answered`:
    check_cv's cv). Once per call; one kind compare per value for a call without."""
    seed_given_draw(keys, values, run.taken)
    var any_state = False
    for k in range(len(values)):  # small-loop(the call's named values)
        any_state = (any_state or values[k].kind == SCHEMA_VALUE_ESTIMATOR
                     or values[k].kind == SCHEMA_VALUE_ESTIMATOR_LIST)
    if not any_state:
        return
    var takes_cv = False
    for j in range(len(params)):  # small-loop(the function's parameters)
        takes_cv = takes_cv or params[j].reads == SCHEMA_CV
    for j in range(len(params)):  # small-loop(the function's parameters)
        var k = _seed_at(keys, params[j].name)
        if k < 0 or (values[k].kind != SCHEMA_VALUE_ESTIMATOR and values[k].kind != SCHEMA_VALUE_ESTIMATOR_LIST) or (
                _seed_at(answered, params[j].name) >= 0):
            continue
        for i in range(len(values[k].handles)):  # small-loop(one value's states)
            if values[k].handles[i] <= 0:
                continue
            var entry = member_state_find(Int(values[k].handles[i]))
            if entry[].record.seeds == 0 or entry[].record.seeds == SEED_DRAWN:
                continue
            if takes_cv and entry[].family != MEMBER_FAMILY_SPLIT:
                continue  # (its fits take their seeds at the carrier search's admission, one each, a meta-estimator's
                # as the seeds its nested fits take theirs from; over several devices the same admission deals them)
            if entry[].family != MEMBER_FAMILY_SPLIT and not takes_cv:
                if name.startswith("fit_") or name.find(".fit_") >= 0:
                    if run.entry == 0:
                        member_seed_begin(entry, True, run)
                    continue
                if entry[].record.fitted:
                    continue
            var family = 0
            var copy = member_state_clone(entry, family)
            run.temps.append(copy)
            _seed_into(member_state_find(copy), True, False, False, run)
            values[k].handles[i] = Int64(copy)
            if values[k].kind == SCHEMA_VALUE_ESTIMATOR:
                values[k].integer = Int64(copy)
            if i < len(values[k].nested):
                values[k].nested[i] = tree_nested_of(Int64(copy))


def member_seed_elsewhere(devices: Int, keys: List[String], values: List[SchemaValue]) -> Bool:
    """Whether a construction or function call given a RandomStream is one THIS library hands whole to another library
    of the process, which then draws its seeds (a draw is never given back, core/seed_stream_words.mojo, so this one
    draws none): on a GPU library, device='cpu' named or a class / function with CPU kernels only (`devices`, the
    schema's 1 << DEVICE_* bits; 0 unknown); on a fast library, numeric_mode='identical' named (the C root's forwards,
    capi/mojolearn_core_capi.mojo `_construction_column` and `_function_call_body`). A scan of the given values, asked
    only of a call given a stream; False at compile time on the CPU library."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    if devices != 0 and (devices & (1 << DEVICE_GPU)) == 0 and (devices & (1 << DEVICE_CPU)) != 0:
        return True
    for k in range(min(len(keys), len(values))):  # small-loop(the call's named values)
        if values[k].kind != SCHEMA_VALUE_TEXT:
            continue
        if keys[k] == "device" and values[k].text == "cpu":
            return True
        if MEMBER_ROUTE_MODE == 0 and keys[k] == "numeric_mode" and values[k].text == "identical":
            return True
    return False


# (lane w931: `_adopt_given`, whether a construction adopts what it is given, is core/member_host_params.mojo
# `member_host_adopts`, which set_params asks too)


def _adopt(handle: Int, frozen: Bool, keys: List[String], values: List[SchemaValue]) raises:
    """THE ADOPTION at a construction by name (lane w550-a7; audit w550-a7a: one helper for every kind): each FITTED
    estimator's state is copied once by the META member (IMPORT META_BLOCK_ADOPT), which owns the copy from then on; the
    caller's handle stays the caller's. A FrozenEstimator (`frozen`) then takes its estimator's role, labels, fitted
    shape and y dtype and is fitted, so every call answers at once, and so does a SelectFromModel(prefit=True) (lane
    w931); a cv='prefit' estimator and a CalibratedClassifierCV over a FrozenEstimator stay unfitted and each fit copies
    the kept copy into the fitted estimator (ensemble/ensemble_member.mojo `_fit_tuned`, `_fit_stack_prefit`,
    `_fit_cal`). An unfitted estimator is not copied: the fit raises scikit-learn's NotFittedError. Once per
    construction."""
    var entry = member_state_find(handle)
    _ = member_host_adopt_fitted(entry[].plan, entry[].state, entry[].record, keys, values, frozen)


def member_state_new_named(index: Int, keys: List[String], values: List[SchemaValue]) raises -> Int:
    """THE construction by name of schema estimator `index` into the state table, after the caller's argument decoding
    and the c_pending / unrouted refusal: its handle. Was the body of capi/mojolearn_core_capi.mojo `_new_named` after
    `_c_named` (unchanged, line for line; lane VERIFY-COVER moved it so the core verify makes a lane's states, nested
    ones included, through EXACTLY the C construction's steps):
    the core's one construction dispatch (core/member_host_params.mojo `member_host_named_state`: a META by its
    admission, any other by `member_host_new_named`), the one mint (a refused mint frees the NEW state and a META's
    plan store entry); then, for a state not of the ENSEMBLE family, a specification given as an ESTIMATOR value (MCMC's
    sampler, a sampler's model) has its parameters kept for THIS estimator's fit stages, as Python reads them at that
    fit (audit-p3-n-mixbayes R1-H), its refusal freeing the state; and a specification given by handle to a holder that
    copies it now (a ParticleFilter's model, a GP kernel) is marked, so its later set_params is refused in words
    (audit-p3-n-seqss SN2 (c)). Once per construction."""
    ref e = schema_estimator_ref(index)[]
    var streams = False
    if member_state_streams_seen():
        for k in range(len(values)):  # small-loop(the given values: one kind compare each)
            streams = streams or seed_marked(values[k])
    if streams and not seed_class_draws(e) and not member_seed_elsewhere(e.devices, keys, values):
        # a class that reads its seed when it is made (a neural layer, a RandomStream seeded by a stream, a Sobol
        # sequence): the seed is drawn now (core/seed_stream.mojo), and used also when the construction is refused
        var drawn = values.copy()
        var taken = SeedTaken()
        seed_given_draw(keys, drawn, taken)
        return member_state_new_named(index, keys, drawn)
    if (e.family == MEMBER_FAMILY_NN_SCVI or e.family == MEMBER_FAMILY_CONFORMAL or e.family == MEMBER_FAMILY_EXPLAIN
            or e.family == MEMBER_FAMILY_LM_BYTE or e.name == "RANSACRegressor"):
        # lane wire-core2 / integ2: four compares for every other construction. Audit w540-p4a: LM_BYTE too, the
        # training cell's entry of LanguageModelTrainer(devices=) (training/seam_byte_parallel.mojo reads it at the
        # construction's cell build): lane w540-p4 published it from the raw construction only, so a trainer made BY
        # NAME with devices (every adapter's path, and LanguageModelTrainer.load) found no entry in the single library
        member_state_publish_late(e.family)
    elif e.family == MEMBER_FAMILY_ENSEMBLE and e.kind == META_ITERIMP:
        # lane w42-compile-fix: an IterativeImputer (any wrapper of it is made after it, by its handle) may renew a
        # search per step through the late-bound entry: published before its admission (one more compare otherwise)
        seam_meta_iterimp_publish()
    # lane core-params W7 (applied by lane wire5-core, row 12): torch's param groups given as a TREE become states of
    # the param's "dict_lift" class, held and owned by the new state (freed with it). CARE: an estimator without a
    # structured param (`tree_params` False, the generator's flag) pays one Bool test
    var minted = List[Int]()
    var made = _named_lifted(e, index, keys, values, minted)
    var handle = _mint_lifted(made^, minted)
    if len(minted) > 0:
        try:
            for k in range(len(minted)):  # small-loop(the param groups of one construction)
                member_state_keep_owned(handle, minted[k])
        except error:
            member_host_free_minted(minted)
            try:
                # smoke-rest audit: the state's OWN family (a construction by name may mint another class's state:
                # HostForest), as the tail below; the class's family refused the free and leaked it. Refusal path only
                member_state_free(member_state_find(handle)[].family, handle)
            except:
                pass
            raise error^
    if e.constructs >= 0 and e.family == MEMBER_FAMILY_NN_SCVI:
        # leftovers (FOLLOWUPS nn-scvi D2, audit-nn 12c): SCVI.load's state takes the saved settings as its record's
        # named values, so a loaded state digests equal to the state that was saved (the core digest rule: the fitted
        # state and the settings, never how it was made). One compare for every other construction
        try:
            var minted = member_state_at(e.family, handle)
            var saved_keys = List[String]()
            var saved_values = List[SchemaValue]()
            seam_scvi_settings(minted[].state, saved_keys, saved_values)
            member_host_record_settings(minted[].record, saved_keys, saved_values)
        except error:
            try:
                member_state_free(e.family, handle)
            except:
                pass
            raise error^
    if e.constructs < 0 and e.family == MEMBER_FAMILY_NN_SCVI:
        # leftovers3 (nn-scvi D3): the device the construction was given, written into its model file as Python's
        for k in range(len(keys)):  # small-loop(the construction's given values: a few)
            if keys[k] == "device" and values[k].kind == SCHEMA_VALUE_TEXT:
                seam_scvi_device_set(member_state_at(e.family, handle)[].state, values[k].text)
    # (an optimizer's device word against its lr_schedule's: core/member_host_door.mojo `_optim_device_word`, in the
    # one tail of every construction by name; old-python-core r2 F13 moved it there from here)
    if e.constructs >= 0 and e.family == MEMBER_FAMILY_NLME:
        # leftovers3 (lack-b3 doubt): from_nmtran's state answers get_params / set_params / clone as Python's
        # NonlinearMixedEffects instance: the record is that class's, its named values the merged constructor values
        try:
            _nmtran_record(handle, e, keys, values)
        except error:
            try:
                member_state_free(e.family, handle)
            except:
                pass
            raise error^
    # (lane w662: a schedule's from_config record, `_schedule_from_config`, removed with from_config)
    if member_host_adopts(e, keys, values):
        # lane w550-a7 / audit w550-a7a: a FrozenEstimator IS its fitted estimator, a prefit form (lane w931) holds its
        # own (`_adopt`); a refusal frees the new state
        try:
            _adopt(handle, e.kind == META_FROZEN, keys, values)
        except error:
            try:
                member_state_free(e.family, handle)
            except:
                pass
            raise error^
    # (lane w540-p4: the PARALLEL holders' attach after NEW is gone with their family, NO_DUPLICATES P4: one compare
    # less for every construction)
    if e.family != MEMBER_FAMILY_ENSEMBLE:
        # lane smoke-rest (smoke 17b5d89640: the HostForest lane "state N is not a live ExtraTrees state"): the state's
        # OWN family, as core/verify_run.mojo `_estimator_digest` reads it (rt4): a construction by name may mint
        # another class's state (a schedule's from_config; once HostForest's RandomForest* / ExtraTrees* state), which the class's schema family refused here and could not free. One table read per
        # construction
        var own = member_state_find(handle)[].family
        try:
            var minted = member_state_at(own, handle)
            member_host_spec_nested_fit(minted[].record, values)
            if len(minted[].record.nested_index) > 0:
                # audit w735a: the devices a nested estimator names (Birch(n_clusters=KMeans(devices=[0, 1]))), read from
                # the settings just kept, as a loaded or remade state's are (core/member_devices.mojo NESTED ESTIMATORS);
                # they were ignored. One length test for a state given no estimator
                member_devices_resolve(minted[].record)
        except error:
            try:
                member_state_free(own, handle)
            except:
                pass  # the specification's refusal is the one reported
            raise error^
    member_host_lend_specs(values, e.name)
    if (e.family == MEMBER_FAMILY_CONFORMAL or e.family == MEMBER_FAMILY_EXPLAIN or e.family == MEMBER_FAMILY_ENSEMBLE
            or e.family == MEMBER_FAMILY_GP or e.name == "RANSACRegressor"):
        # lane wire6: the caller's estimators held (w7-audit: an RFE over a search too, `member_state_hold_callers`;
        # lane w824: a Gaussian process's kernels)
        member_state_hold_callers(member_state_at(e.family, handle))
    if e.family == MEMBER_FAMILY_CAUSAL:
        # lane wire-core2 (wire-core's doubt 2): a CAUSAL state copied its nested models' settings at its admission;
        # its record now names ITS OWN copies of them (unfitted clones made by name, held and owned by the state, freed
        # with it), so set_params and clone (a construction from the record's values) copy them again and never need
        # the caller's nested handles alive (Python's estimator keeps its own reference). One compare otherwise
        _own_nested(e, handle)
    # interface version 13 (lane wire-core; C53 "keep"): a state made by name holds the states its "keep" params name
    # (a decode session its block and state), let go at its free; one compare per param for every other estimator
    var kept = member_state_kept_handles(e.params, keys, values, String(""))
    try:
        for k in range(len(kept)):  # small-loop(the held states: one or two)
            member_state_keep(handle, kept[k])
    except error:
        try:
            # smoke-rest audit: the state's OWN family, as the construction tail above (refusal path only)
            member_state_free(member_state_find(handle)[].family, handle)
        except:
            pass
        raise error^
    # lane old-python-core r2 F9: a model built at its construction (CausalLM.load, the retired layer-placed causal LM class.load) carries its
    # NumericProfileSpeedWarning onto the record's per-call notice channel; one compare for every other family
    member_state_construction_notices(e.family, handle)
    return handle


def member_state_construction_notices(family: Int, handle: Int) raises:
    """lane old-python-core r2 F9: the warnings a CONSTRUCTION raised (the old package's NumericProfileSpeedWarning at
    CausalLM construction, bindings/mojolearn/_numeric_profile.py:258 via bindings/numeric_profile_native_door.mojo:454
    `_warn_if_slow`; decided in core by transformer/causal_member.mojo `_speed_notices`) put on the new state's
    per-call notice channel (MemberSchemaRecord.add_call_notice), which mojolearn_estimator_notice answers and
    mojolearn_member_capabilities flags (MOJOLEARN_CALL_NOTICES in *mask) so an adapter reads them once, only when there
    is one. Called after `member_state_new_named` and after mojolearn_estimator_new_with_block's delivering steps (the
    model of CausalLM(plan, weights) is built by its load_state_dict step). CARE: one compare for a family other than
    LM_CAUSAL; for that family one member EXPORT per construction, nothing per call or per token."""
    if family != MEMBER_FAMILY_LM_CAUSAL:
        return
    var entry = member_state_at(family, handle)
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.block = MEMBER_BLOCK_NOTICES
    call.flags = 0
    _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, call)
    var count = call.dst.rows * call.dst.cols
    if count == 0 or call.dst.data == 0 or call.dst.dtype != MEMBER_F64:
        return
    var words = List[Float64](capacity=count)
    var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    for i in range(count):  # small-loop(a construction's notice words: one triple per warning)
        words.append(src[i])
    var found = member_notice_texts(words)
    for i in range(found.count()):  # small-loop(a construction's warnings: one or two)
        entry[].record.add_call_notice(found.categories[i], found.texts[i].copy())


def _y_role_known(fit_inputs: Int, y_raw: Bool, y_given: Bool) -> Int:
    """core/member_present.mojo `member_present_y_role` for a fit (any fit_output) or a partial step from the method's
    schema inputs read once at construction (MemberSchemaRecord.fit_inputs / partial_inputs; lane audit-move-c, CARE:
    a fit given y as held paid a
    schema lookup and a method scan per fit, where the old call path read one Bool, `record.y_labels`). Bit tests only.
    The routed `classes` word, or MEMBER_CLASSES_GIVEN when this cannot decide (inputs unknown, or the codes-only
    refusal, whose words `member_present_y_role` writes)."""
    if not y_given or y_raw:
        return 0
    if fit_inputs < 0:
        return MEMBER_CLASSES_GIVEN
    if (fit_inputs & SCHEMA_INPUT_Y_CODES) == 0:
        return 0  # targets: cast by the core, an integer y included
    if (fit_inputs & SCHEMA_INPUT_Y_LABELS) == 0:
        return MEMBER_CLASSES_GIVEN  # the codes-only refusal: the full routing raises it in its words
    return MEMBER_CLASSES_LABELS


def member_state_route_y(record: MemberSchemaRecord, family: Int, operation: Int, fit_output: Int,
                         y_supplied: Bool) raises -> Int:
    """THE ROUTING OF A y GIVEN AS HELD (MEMBER_CLASSES_GIVEN) of a fit or a partial step: the classes word the fit path
    reads (labels encoded by the core, targets cast, a y taken as given kept, the codes-only refusal in its words). The
    one body of the C path (`member_state_fit`) and the Mojo API's Member (mojo_api/member.mojo `_route_y`; lane
    care-spine: that copy paid a schema lookup and a method scan per fit and per partial step, where this reads bit
    tests on the inputs the record read at construction; lane audit-move-c). The schema lookup and the method scan only
    when the record cannot decide."""
    # lane leftovers-a (smoke dcb495ca05 p1b / lack_b*: "<Est> has no fit method of operation 0"): the C fit and every
    # in-core caller pass 0 for a plain FIT (member_state_fit's word), the schema's fit methods are MEMBER_OP_FIT
    var op = MEMBER_OP_FIT if operation == 0 else operation
    var known = -1
    if op == MEMBER_OP_PARTIAL_FIT:
        known = record.partial_inputs
    elif op == MEMBER_OP_FIT and fit_output >= 0 and fit_output < len(record.fit_inputs):
        known = record.fit_inputs[fit_output]
    var classes = _y_role_known(known, record.y_raw, y_supplied)
    if (classes == MEMBER_CLASSES_LABELS and op == MEMBER_OP_FIT and family == MEMBER_FAMILY_ENSEMBLE
            and (record.mask & MEMBER_CAN_CLASSIFIER) == 0):
        # lane w3-core (Python GridSearchCV(Ridge(), scoring=r2).fit: "Unknown label type: continuous"): a META's
        # schema fit declares y as labels for every base (GridSearchCV's fit inputs carry Y_CODES | Y_LABELS), so a
        # search over a REGRESSOR had its float y encoded as classes. A META's y follows its state's classifier bit
        # (the kind its admission chose from the base: META_SEARCH_REGRESSOR answers no MEMBER_CAN_CLASSIFIER): targets
        return 0
    if (classes == 0 and op == MEMBER_OP_FIT and y_supplied and not record.y_raw and family == MEMBER_FAMILY_ENSEMBLE
            and (record.mask & MEMBER_CAN_CLASSIFIER) != 0):
        # lane smoke-rest (smoke 17b5d89640 identity.x-prep-score-edges-rfe-fit-transform: "a RFE member reads y as
        # one dense host column of int32 class codes"): a META over a classifier (RFE, a search, ...) has a generic
        # schema y (targets), but its state is a classifier (the record's classifier bit, from its base at
        # construction): its y is labels, encoded by the core as every classifier's (classes_ the labels), as the
        # core verify's fixture fit already gives it (core/verify_run.mojo `_fixture_y_codes`). Bit tests only
        return MEMBER_CLASSES_LABELS
    if classes != MEMBER_CLASSES_GIVEN:
        return classes
    if record.index >= 0:
        member_present_y_role(schema_estimator_ref(record.index)[], True, op, fit_output, record.y_raw,
                              y_supplied, classes)
    else:
        var blank = SchemaEstimator(String(""), family, 0, 0)
        member_present_y_role(blank, False, op, fit_output, record.y_raw, y_supplied, classes)
    return classes


# TOMBSTONE: `_schedule_from_config` / `_dict_entry` (the record of a schedule made by from_config(cfg); not an
# experiment) deleted 2026-12-23 by lane w662 (task O) with from_config; code recoverable at 39dcd3ae75
# (docs/TOMBSTONES.md "The schedules' own base rates, config() and from_config").


def _nmtran_record(handle: Int, e: SchemaEstimator, keys: List[String], values: List[SchemaValue]) raises:
    """NonlinearMixedEffects.from_nmtran (leftovers3, lack-b3 doubt): Python returns a NonlinearMixedEffects whose
    get_params are the control stream's values merged with the caller's (nlme/nmtran_values.mojo `nmtran_settings`,
    the same merge the hook packed into NEW). The record takes that class (index, name, kind) and those values, so
    get_params, set_params, clone and the save archive (which makes NonlinearMixedEffects from them; the stream and
    its outputs travel in the member's walk) are the instance's. Once per from_nmtran construction: one more parse of
    the stream (the hook's parse is not kept across the reader; nothing per call or per record). Lane split-seams-b:
    the stream's parse and merge are the NLME family's (core/state_ops_nlme.mojo, moved unchanged, asked through
    core/seam_state.mojo); the record's update stays here."""
    var names = List[String]()
    var settings = List[SchemaValue]()
    if not seam_nmtran_values(e, keys, values, names, settings):
        return
    var index = e.constructs  # the schema index of the class the named constructor makes
    ref target = schema_estimator_ref(index)[]
    var minted = member_state_find(handle)
    minted[].record.index = index
    minted[].record.kind = target.kind
    minted[].record.name = target.name.copy()
    member_host_record_settings(minted[].record, names, settings)


def member_state_schema_of(family: Int, kind: Int) raises -> Int:
    """The schema estimator of `family` and `kind` that is not a named constructor (C56), -1 none: what a function's
    "state" output makes when the generator gave no index. A scan of the schema table, once per such state output."""
    # audit w622a: the scan under ONE section lookup (core/member_schema_cache.mojo `schema_kind_ref`): the old loop read
    # the generated digits at no lookup and took one `schema_estimator_ref` per matching estimator; lane w622 added a
    # directory lookup before it. Now one lookup in all, none in the loop
    var found = -1
    _ = schema_kind_ref(family, kind, True, found)
    return found


def member_state_output_mint(family: Int, kind: Int, member_handle: Int, index: Int, plan: MemberPlan,
                             holds: List[Int]) raises -> Int:
    """THE ONE MINT OF A "STATE" OUTPUT (C55; interface version 13, lane wire-core, docs/plans/WIRE_WAVE1_CONTRACT.md
    A3.5): a state a member made (`member_handle` of `kind`, answered in `call.out_state` / `_kind` or in a state
    output's export block) becomes a C state of this library. LM_TOKENIZER's members adopt through their own
    construction by name (tokenizer/corpus_entry.mojo `tok_state_mint`: the pending slot's token); every other family's
    state is adopted as it is (core/member_host_door.mojo `member_host_adopt`: the record a construction by name with
    no values builds, `plan` the calling state's plan or the family's route, its kind set). `index` the schema
    estimator it is (-1: found by family and kind). Then the new state HOLDS each handle of `holds` (the calling state,
    a C53 "keep" param's state), let go at its own free. A refusal frees what was made. Once per state output."""
    var handle: Int
    if family == MEMBER_FAMILY_LM_TOKENIZER:
        handle = seam_tok_state_mint(kind, member_handle)
    else:
        var at = index if index >= 0 else member_state_schema_of(family, kind)
        if at < 0:
            var free = MemberCall(plan.route, member_handle)
            try:
                _ = member_call(plan.member, MEMBER_OP_FREE, free)
            except:
                pass
            raise Error("RuntimeError: mojolearn core: a state output of family " + String(family) + " and kind "
                + String(kind) + " names no estimator of this library's schema")
        var made = member_host_adopt(at, plan.copy(), member_handle)
        handle = member_state_mint_words(made^)
    try:
        for k in range(len(holds)):  # small-loop(the states one new state holds: one to three)
            if holds[k] > 0:
                member_state_keep(handle, holds[k])
    except error:
        try:
            member_state_free(family, handle)
        except:
            pass
        raise error^
    return handle


def _output_values(handle: Int, holds: List[Int], keys: List[String], values: List[SchemaValue]):
    """The named values of a state a method answered that HOLDS others (lane w776): a decode session of
    `block.decode_session(state)` has its block and its state, a CausalLMState of `model.allocate_state(batch_size,
    max_tokens)` its owner and the two sizes, as the same objects made by their constructors have them. The class's "keep"
    params take the held states in order (the schema's "holds" names the calling state first, as the constructors do), its
    other params the method's values of their names. Its get_params answered the class's defaults, and its saved state had
    nothing to be made from. Nothing for a class with no "keep" param. Once per such state output: one scan of its
    params. Never raises."""
    try:
        var entry = member_state_find(handle)
        if not entry[].record.named():
            return
        ref e = schema_estimator_ref(entry[].record.index)[]
        var at = 0
        var made_keys = List[String]()
        var made_values = List[SchemaValue]()
        for j in range(len(e.params)):  # small-loop(the class's params)
            if e.params[j].est_fitted == SCHEMA_FITTED_KEEP and at < len(holds):
                made_keys.append(e.params[j].name.copy())
                made_values.append(member_host_estimator_value(holds[at]))
                at += 1
        if at == 0:
            return
        for j in range(len(e.params)):  # small-loop(the class's params)
            if e.params[j].est_fitted == SCHEMA_FITTED_KEEP:
                continue
            for k in range(len(keys)):  # small-loop(the method's given values)
                if keys[k] == e.params[j].name:
                    made_keys.append(keys[k].copy())
                    made_values.append(values[k].copy())
        swap(entry[].record.keys, made_keys)
        swap(entry[].record.values, made_values)
    except:
        pass


def member_state_outputs(entry: MemberStatePtr, handle: Int, method: SchemaMethod, call: MemberCall,
                         keys: List[String], values: List[SchemaValue], n_dst: Int, dsts: Int,
                         mut kept: List[ResultArray]) raises -> List[Int]:
    """THE STATE OUTPUTS of a call of `method` on the state `handle` (whose `entry` it is): each state the member made
    minted through the ONE mint (`member_state_output_mint`), its holds taken ("self": `handle`; named params: their
    states), and written as two int64 words (family, handle) into its dst, or kept as a RESULT field of its name (int64
    [2]). The (kind, member handle) pair comes from the member's `call.out_state` words (an admit method) or from the
    output's export block [kind, member handle]. Answers the minted handles in output order. Interface version 13
    (lane wire-core; contract A3.5); the C library and the core verify run this one body. Once per call of a method
    that makes a state."""
    ref plan = entry[].plan
    var minted = List[Int]()
    var taken_words = False
    var later = 0  # lane nn1b W1 (integ2): the state outputs after the first take call.out_states' pairs in order
    for k in range(len(method.out_kinds)):  # small-loop(the outputs of one method)
        if method.out_kinds[k] != SCHEMA_OUT_STATE:
            continue
        var kind = -1
        var member_handle = 0
        if call.out_state != 0 and not taken_words:
            kind = call.out_state_kind
            member_handle = call.out_state
            taken_words = True
        elif taken_words and call.out_states != 0:
            if later < call.out_state_count:
                var pairs = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call.out_states)
                kind = Int(pairs[2 * later])
                member_handle = Int(pairs[2 * later + 1])
            later += 1
        elif k < len(method.out_blocks) and method.out_blocks[k] >= 0:
            var export = MemberCall(plan.route, entry[].state)
            export.block = method.out_blocks[k]
            _ = member_call(plan.member, MEMBER_OP_EXPORT, export)
            if export.block >= 0 and export.dst.given():
                var pair = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=export.dst.data)
                kind = Int(pair[0])
                member_handle = Int(pair[1])
        if member_handle == 0:
            continue  # an output its cond did not write (`out_when`) or the member made none this call
        var holds = List[Int]()
        var hold_bits = method.out_holds[k] if k < len(method.out_holds) else 0
        if (hold_bits & SCHEMA_HOLDS_SELF) != 0:
            holds.append(handle)
        var named = method.out_hold_params[k].copy() if k < len(method.out_hold_params) else String("")
        if named.byte_length() > 0:
            var more = member_state_kept_handles(method.params, keys, values, named)
            for h in range(len(more)):  # small-loop(the held params: one or two)
                holds.append(more[h])
        var index = method.out_state_index[k] if k < len(method.out_state_index) else -1
        # lane lm3c (2), wired by lane integ2: a state output of ANOTHER family (CausalLM.blocks: NN_BLOCK states)
        # mints in that family with that family's route of the member's kind. One compare for every other output
        var out_family = method.out_state_family[k] if k < len(method.out_state_family) else -1
        var made: Int
        if out_family >= 0 and out_family != plan.family:
            var other_plan = member_route(out_family, kind, plan.route.device, MEMBER_ROUTE_MODE_DEFAULT, -1)
            other_plan.kind = kind
            made = member_state_output_mint(out_family, kind, member_handle, index, other_plan, holds)
        else:
            out_family = plan.family
            var new_plan = plan.copy()
            new_plan.kind = kind
            made = member_state_output_mint(plan.family, kind, member_handle, index, new_plan, holds)
        if len(holds) > 0:
            _output_values(made, holds, keys, values)
        minted.append(made)
        var dst = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=dsts)[k] if k < n_dst and dsts != 0 else 0
        if dst != 0:
            var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)
            words[0] = Int64(out_family)
            words[1] = Int64(made)
        else:
            var bytes = List[UInt8](length=16, fill=UInt8(0))
            var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
            words[0] = Int64(out_family)
            words[1] = Int64(made)
            var name = method.out_names[k].copy() if k < len(method.out_names) else String("state")
            kept.append(ResultArray(name^, MEMBER_I64, 1, 2, 0, bytes^))
    return minted^


def member_state_schedule_loaded(entry: MemberStatePtr) raises:
    """After a learning-rate schedule's load_state_dict: the settings the state brought become the state's named values,
    and those of each schedule a composition holds, so get_params, the attributes (`scheduler.gamma`), set_params, a
    clone and a save answer what the schedule steps with, as torch's `__dict__.update(state_dict)` does. They answered
    the constructed settings before (lane w800). Once per such call, nothing on any other."""
    _schedule_settings(entry)
    for k in range(len(entry[].record.keys)):  # small-loop(the state's named values)
        if entry[].record.keys[k] != "schedulers":
            continue
        var held = entry[].record.values[k].handles.copy()
        for h in range(len(held)):  # small-loop(the held schedules: at most eight)
            _schedule_settings(member_state_find_held(Int(held[h])))
        return


def _schedule_settings(entry: MemberStatePtr) raises:
    """One schedule's settings (core/schedule_words.mojo: the names, then a value kind and a number each) into its
    record. A setting its record already answers is left as given (a gamma given as an int stays one)."""
    var ask = MemberCall(entry[].plan.route, entry[].state)
    ask.block = MEMBER_BLOCK_FAMILY + SCHEDULE_PARAM_NAMES_AT
    _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, ask)
    var names = saved_take_texts(ask.dst, entry[].record.name, "settings")
    ask = MemberCall(entry[].plan.route, entry[].state)
    ask.block = MEMBER_BLOCK_FAMILY + SCHEDULE_PARAM_WORDS_AT
    _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, ask)
    var words = walk_take_f64(ask.dst, entry[].record.name, "settings", 2 * len(names))
    var k = 0
    while k < len(names):  # small-loop(the settings of one schedule: at most ten, and its milestones)
        var name = names[k].copy()
        var kind = Int(words[2 * k])
        var x = words[2 * k + 1]
        k += 1
        var value: SchemaValue
        if kind == SCHEMA_VALUE_TEXT:
            var cut = name.find("=")
            var word = String(name[byte=cut + 1:])
            name = String(names[k - 1][byte=0:cut])
            value = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, word^)
        elif kind == SCHEMA_VALUE_NUMBERS:
            var numbers: List[Float64] = [x]
            while k < len(names) and names[k] == name:  # small-loop(the milestones)
                numbers.append(words[2 * k + 1])
                k += 1
            value = SchemaValue(numbers^)
        else:
            value = SchemaValue(kind, x, String(""))
        var at = -1
        for j in range(len(entry[].record.keys)):  # small-loop(the state's named values)
            if entry[].record.keys[j] == name:
                at = j
        if at >= 0:
            if not _same_setting(entry[].record.values[at], value):
                entry[].record.values[at] = value^
            continue
        ref e = schema_estimator_ref(entry[].record.index)[]
        for j in range(len(e.params)):  # small-loop(the schedule's parameters)
            if e.params[j].name == name:
                if not _same_setting(e.params[j].default_value, value):
                    entry[].record.keys.append(name.copy())
                    entry[].record.values.append(value.copy())
                break


def _same_setting(have: SchemaValue, now: SchemaValue) -> Bool:
    """Whether a named value already says the setting `now` (a number by its value, whatever its kind)."""
    if now.kind == SCHEMA_VALUE_TEXT:
        return have.kind == SCHEMA_VALUE_TEXT and have.text == now.text
    if now.kind == SCHEMA_VALUE_NUMBERS:
        if have.kind == SCHEMA_VALUE_TEXT or len(have.numbers) != len(now.numbers):
            return False
        for k in range(len(now.numbers)):  # small-loop(the milestones)
            if have.numbers[k] != now.numbers[k]:
                return False
        return True
    return (have.kind == SCHEMA_VALUE_INT or have.kind == SCHEMA_VALUE_FLOAT
            or have.kind == SCHEMA_VALUE_BOOL) and have.number == now.number


def member_state_kept_handles(params: List[SchemaParam], keys: List[String], values: List[SchemaValue],
                               only: String) -> List[Int]:
    """The state handles of the C53 "keep" params among `keys` / `values` (a decode session made by name holds its
    block and state), or, with `only` non-empty, of the params named in `only` (a state output's "holds": names joined
    by ","). Interface version 13 (lane wire-core). One compare per param for an estimator with none; once per
    construction or state output."""
    var handles = List[Int]()
    var by_name = only.byte_length() > 0
    # lane audit-wire: the joined list is built only for a state output's "holds" (was built, with a string concat per
    # param, at EVERY construction by name, whose `only` is empty)
    var listed = ("," + only + ",") if by_name else String("")
    for j in range(len(params)):  # small-loop(the estimator's or method's parameters)
        var wanted = (listed.find("," + params[j].name + ",") >= 0 if by_name
                      else params[j].est_fitted == SCHEMA_FITTED_KEEP)
        if not wanted:
            continue
        for k in range(len(keys)):  # small-loop(the given values)
            if keys[k] == params[j].name and values[k].kind == SCHEMA_VALUE_ESTIMATOR and len(values[k].handles) > 0:
                handles.append(Int(values[k].handles[0]))
            elif keys[k] == params[j].name and values[k].kind == SCHEMA_VALUE_ESTIMATOR_LIST:
                # lane w600a: a "keep" LIST (an optimizer's `module`, several Sequentials): each state held
                for i in range(len(values[k].handles)):  # small-loop(the listed states: one to a few)
                    if values[k].handles[i] > 0:
                        handles.append(Int(values[k].handles[i]))
    return handles^


def _seed_fit(entry: MemberStatePtr, mut call: MemberCall, operation: Int, mut run: SeedRun) raises:
    """Before a fit or a partial step: the seeds of a state given a RandomStream (core/seed_stream.mojo). A replacement
    WAITING for this fit takes the state's place first (its values are the ones that name the streams). Two integer
    compares for every state given none; a meta-estimator also reads its nested states' words once (a stream given to its
    splitter after it was made). Before all of it, one load and compare while no stream was ever given in the process."""
    if not member_state_streams_seen():
        return
    if entry[].record.seeds == SEED_DRAWN:
        return  # (the function call this fit is part of drew them)
    if entry[].record.pending != 0 and entry[].record.seeds != 0 and operation != MEMBER_OP_PARTIAL_FIT:
        member_host_apply_pending(entry[].plan, entry[].state, entry[].record, False)
        member_state_hold_callers(entry)
        call.state = entry[].state
        call.route = entry[].plan.route
    elif entry[].plan.family == MEMBER_FAMILY_ENSEMBLE:
        _seed_keep(entry)
    if entry[].record.seeds == 0 or (operation == MEMBER_OP_PARTIAL_FIT and entry[].record.fitted):
        return
    # the caller's own fit: a meta-estimator gives each nested fit its own seed (core/seed_fit_words.mojo THE RULE),
    # told just before its fit (`_seed_tell_top`); `_seed_into` then draws nothing for its nested estimators
    run.told = operation == MEMBER_OP_FIT and entry[].plan.family == MEMBER_FAMILY_ENSEMBLE
    member_seed_begin(entry, True, run)
    call.state = entry[].state
    call.route = entry[].plan.route


def _seed_tell_top(entry: MemberStatePtr) raises:
    """THE SEED OF EVERY NESTED FIT: the meta-estimator at `entry` is told that the fit that follows is the caller's own
    (core/seed_fit_words.mojo SEED_QUERY_TOP), so it draws its nested fits' seeds from the streams themselves, on this
    thread. One member query per fit of a meta-estimator given a stream (`SeedRun.told`)."""
    if entry[].plan.family != MEMBER_FAMILY_ENSEMBLE:
        return
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.flags = MEMBER_FAMILY_QUERY
    call.block = SEED_QUERY_TOP
    _ = member_call(entry[].plan.member, MEMBER_OP_PREDICT, call)


def member_state_fit(entry: MemberStatePtr, mut call: MemberCall, operation: Int, rows: Int, cols: Int,
                     keys: List[String], values: List[SchemaValue]) raises:
    """A fit (or partial step) of a table state: `member_state_fit_here`, or, for a state whose `devices` were resolved
    (core/member_devices.mojo), the multi-device drivers' entry with this same prepared call (lane w520-d2a: every fit
    form of the C front reaches it here, the plain fit, a partial step, fit_transform and fit_predict, not only the
    plain fit). A replacement WAITING on the state takes its place first (`_take_pending`), so the next fit runs with
    the devices its set_params gave. CARE: a state without devices and nothing waiting pays two compares (the length
    of its resolved `devices` and its `pending` word), no scan."""
    if len(entry[].record.devices) > 0 or entry[].record.pending != 0:
        if _devices_after_pending(entry, call, operation):
            member_devices_fit(entry, call, operation, rows, cols, keys, values)
            return
    member_state_fit_here(entry, call, operation, rows, cols, keys, values)


def _devices_after_pending(entry: MemberStatePtr, mut call: MemberCall, operation: Int) raises -> Bool:
    """Whether this fit runs over devices: a replacement waiting on the state is taken first only where devices are in
    play (the waiting values or the current ones name them), so a fit of any other state keeps the old order (its seeds
    drawn, then the replacement taken, in `_state_fit`). Once per fit of a state with devices or a waiting set_params."""
    if entry[].record.pending != 0:
        var waiting_devices = False
        try:
            waiting_devices = len(member_state_find(entry[].record.pending)[].record.devices) > 0
        except:
            pass  # a replacement no longer in the table: `_take_pending` refuses it in its own words below
        if waiting_devices or len(entry[].record.devices) > 0:
            _take_pending(entry, call, operation)
    return len(entry[].record.devices) > 0


def _take_pending(entry: MemberStatePtr, mut call: MemberCall, operation: Int) raises:
    """THE WAITING REPLACEMENT (lane core-params W5, applied by lane wire5-core, row 16): a set_params whose fit could not
    be carried left a replacement WAITING; it takes the state's place now (a partial_fit is refused in the carry's
    words). The call's route and state word follow the entry. One compare when none waits. The one copy of these steps
    (`_state_fit` and `member_state_fit` both call it; lane w520-d2a moved it here unchanged)."""
    if entry[].record.pending != 0:
        member_host_apply_pending(entry[].plan, entry[].state, entry[].record, operation == MEMBER_OP_PARTIAL_FIT)
        call.state = entry[].state
        call.route = entry[].plan.route
        member_state_hold_callers(entry)  # lane wire6: the replacement's caller estimators (two compares otherwise)


def member_state_fit_here(entry: MemberStatePtr, mut call: MemberCall, operation: Int, rows: Int, cols: Int,
                          keys: List[String], values: List[SchemaValue]) raises:
    """A fit (or partial step) of a table state on the device the call names: `_state_fit`, with the seeds of a state
    given a RandomStream drawn before it (`_seed_fit`; a refused fit has used them). The multi-device drivers call this
    form (parallel/parallel_devices_entry.mojo), never `member_state_fit`, which would route them back."""
    var run = SeedRun()
    _seed_fit(entry, call, operation, run)
    try:
        _state_fit(entry, call, operation, rows, cols, keys, values, run.told)
    except error:
        member_seed_end(run)
        raise error^
    member_seed_end(run)


def _state_fit(entry: MemberStatePtr, mut call: MemberCall, operation: Int, rows: Int, cols: Int,
               keys: List[String], values: List[SchemaValue], told: Bool) raises:
    """The core half of a fit of a table state (was the body of capi/mojolearn_core_capi.mojo `mojolearn_member_fit`
    after its argument checks, unchanged): `call` holds the state's route and state word, x / y / weights / classes /
    flags / fit_output as the caller gave them; `operation` 0 (FIT) or MEMBER_OP_PARTIAL_FIT; `rows` / `cols` X's shape
    as given (the META admission reads them); `keys` / `values` the fit keywords. What the fit changed (its labels,
    fitted shape and call refusal) goes into the entry's record on BOTH paths."""
    # Admission (the estimator named by the kind's mask), FIT (or PARTIAL_FIT), then THE LIFETIME RULE: the
    # caller's arrays are borrowed for this call only, so a kind whose fitted state still reads them copies them
    # now. One copy of these steps, shared with the Mojo adapter (core/member_host_door.mojo, lane MOJOAPI).
    # A state made BY NAME checks its fit stages here, where the Python fit raises them, and its fit keywords
    # (ABI 6): its record (the entry's, read in place; lane CAPI-STATE: was a locked scan of the named store and
    # a copy of its values per fit) says whether it was made by name and holds the named values.
    # lane core-params W5 (applied by lane wire5-core, row 16): a set_params whose fit could not be carried left a
    # replacement WAITING; it takes the state's place now (a partial_fit is refused in the carry's words). The call's
    # route and state word follow the entry. One compare for every other fit
    if len(keys) > 0 and not entry[].record.named():
        # lane capi-root2 (thin6-g3 T7; was the C root's mojolearn_member_fit check and the Mojo API Member's `_fit`):
        # fit keywords are read by the schema of a state made by name; one length test for every fit
        raise Error("ValueError: mojolearn core: fit keywords need a state made by name (mojolearn_estimator_new_named"
            + ", a loaded model or a clone); this state was made by mojolearn_member_new")
    _take_pending(entry, call, operation)
    ref plan = entry[].plan
    if plan.family == MEMBER_FAMILY_ENSEMBLE:
        # lane w42-compile-fix: a meta-estimator's fit may reach an IterativeImputer that renews a search per step (it,
        # or a step of a loaded or cloned composite never made by name in this process): the renew entry published
        # first (core/seam_meta_state.mojo `seam_meta_iterimp_publish`). CARE: one compare for every other fit; a
        # meta-estimator's fit adds one lock and a scan of the few late entries (a no-op once published)
        seam_meta_iterimp_publish()
        if (entry[].record.kind == META_FROZEN and entry[].record.fitted and operation != MEMBER_OP_PARTIAL_FIT
                and call.fit_output == 0):
            # lane w937: "No-op. As a frozen estimator, calling fit has no effect" (scikit-learn 1.9.1
            # frozen/_frozen.py): X and y are read by nothing, so y may hold any classes, and the record keeps the
            # classes, the shape and the file of the estimator's own fit (the fit's y replaced its classes, and another
            # number of them was refused). An unfitted one goes on and is refused in scikit-learn's words. A frozen
            # classifier fitted INSIDE another meta-estimator comes by its member's FIT, which still refuses another
            # number of classes (ensemble/ensemble_member.mojo `_fit_frozen`). One compare a meta-estimator's fit
            if len(entry[].record.call_notice_texts) > 0:
                entry[].record.clear_call_notices()
            return
    # lane core-labels-out (NOT_IN_CORE rows 4, 7): y's RANK (MEMBER_Y_MATRIX taken off its dtype word before anything
    # reads it) and y's ROLE (MOJOLEARN_CLASSES_GIVEN routed by the fit method's schema inputs: labels, targets, as
    # given, or the codes-only refusal), decided here once per fit, before the META admission reads `call.classes`.
    # One AND and one compare for every fit that uses neither
    var y_matrix = member_present_take_y_matrix(call.y)
    var text_objects = member_present_take_text_objects(call.y)  # lane w14-core item 1: object labels (one AND)
    member_state_y_series(entry[].record, y_matrix, call, operation)  # w12-audit: a forecaster's vector y, one series
    var y_word = ((call.y.dtype & 255) | text_objects) if call.y.supplied() else -1
    # lane old-python-core r2 F12 (old bindings/trees_public_meta_door.mojo:3032 `_multioutput_y`, :3484, :3525): a
    # MultiOutputRegressor / MultiOutputClassifier FIT refuses a 1-D y (one column given without MEMBER_Y_MATRIX) in
    # scikit-learn's words, before anything reads it (the member's own check admits y.cols == 1 and never sees the
    # rank). CARE: one Bool test for every fit given a matrix y, a family compare for the rest
    if (not y_matrix and call.y.cols <= 1 and operation != MEMBER_OP_PARTIAL_FIT and call.y.supplied()
            and plan.family == MEMBER_FAMILY_ENSEMBLE and len(plan.params) == META_PARAM_COUNT):
        var meta_kind = Int(plan.params[0])
        if meta_kind == META_MULTI_REGRESSOR:
            raise Error("ValueError: y must have at least two dimensions for multi-output regression but has only one.")
        if meta_kind == META_MULTI_CLASSIFIER:
            raise Error("ValueError: y must have at least two dimensions for multi-output classification but has only"
                        " one.")
    # audit w550-a4a: MultiTaskElasticNet / MultiTaskLasso and their CV forms (the LINEAR_EXT kinds 2 .. 5,
    # x_linear/linext_words.mojo LX_KIND_MTEN .. LX_KIND_MTLASSO_CV; the member admits y.cols == 1 and never sees the
    # rank) refuse a 1-D y in scikit-learn 1.9.1's words: MultiTaskElasticNet.fit's model_str ("ElasticNet" for both,
    # MultiTaskLasso setting l1_ratio = 1.0 too) and LinearModelCV.fit's class name [9:] + "CV". CARE: the same test as
    # the meta check above, a family compare for every other fit
    if (not y_matrix and call.y.cols <= 1 and operation == MEMBER_OP_FIT and call.y.supplied()
            and plan.family == MEMBER_FAMILY_LINEAR_EXT and len(plan.params) > 0):
        var lx_kind = Int(plan.params[0])
        if lx_kind == 2 or lx_kind == 3:
            raise Error("ValueError: For mono-task outputs, use ElasticNet")
        if lx_kind == 4:
            raise Error("ValueError: For mono-task outputs, use ElasticNetCVCV")
        if lx_kind == 5:
            raise Error("ValueError: For mono-task outputs, use LassoCVCV")
    # lane old-python-core r2 F9: X's and y's dtype words as the caller gave them (a complex t / y of ProphetForecaster
    # warns after the fit, `member_state_complex_notices`); read before the fit's casts, no other work
    var x_given_word = call.x.dtype if call.x.given() else -1
    # lane old-python-core r2 F1 (the old package's bindings/mojolearn/_sk_validate.py:447-455, scikit-learn's
    # `column_or_1d(y, warn=True)`): an (n, 1) MATRIX y given to a fit whose schema y is a vector (SCHEMA_INPUT_Y_VECTOR)
    # is raveled (kept as a vector y: the outputs and attributes presented by the fit's y take its rank 1) and raises
    # the DataConversionWarning after the fit (`member_state_y_column_notice`). One body with the Mojo API's Member
    # (mojo_api/member.mojo `_fit` / `partial_fit`, lane old-python-core r3 MY)
    var y_column = member_state_y_column(entry[].record, entry[].plan, y_matrix, call, operation)
    if y_column:
        y_matrix = False
    if call.classes == MEMBER_CLASSES_GIVEN:
        # a y passed at all (decision (o): an empty y is Python's y=[], given) is routed (one body with the Mojo API's
        # Member, `member_state_route_y`)
        call.classes = member_state_route_y(entry[].record, plan.family, operation, call.fit_output, call.y.supplied())
    # THE FIT-TIME ADMISSION (core/meta_admit_named.mojo `meta_admit_renew`, lane p3-e0b; audit-p3-e0b SHARED NEED
    # A, replacing audit-p3-e1c W-3): a search is admitted whole again (the entry's plan and state swapped: `plan`
    # reads the entry's field), a Stacking / Calibrated reads its folds / SPLIT cv / LP marker, a
    # MultiOutputClassifier its outputs' labels; labels encoded ONCE and handed to the member fit as codes (its own
    # encode then does not run). Every other state: one compare
    var meta_fit = MetaAdmitFit()
    if operation != MEMBER_OP_PARTIAL_FIT and meta_admit_renews(entry[].plan):
        meta_fit = seam_meta_admit_renew(entry, call.y, call.classes, rows, cols, keys, values)
        call.state = entry[].state
        call.route = entry[].plan.route
        if meta_fit.encoded():
            call.y = meta_fit.y_codes()
            call.classes = meta_fit.classes()
            call.class_counts = meta_fit.counts_address()
            call.value = member_labels_one(meta_fit.labels, call.classes)  # (the member fit sees codes only; w708c)
        call.groups = meta_fit.groups_view()
    # what the fit changed (its labels, fitted shape and call refusal) goes into the entry on BOTH paths: a fit
    # that raises after the member's own FIT has refitted the member, and the record must say so (lane
    # AUDIT-STATE); a refusal before it leaves `kept` empty and the record as it was
    var kept = MemberFitKept()
    try:
        if operation == MEMBER_OP_PARTIAL_FIT:
            member_host_partial_fit(plan, entry[].record, call, keys, values, kept)
        else:
            if told:
                _seed_tell_top(entry)  # (after the fit-time admission: the state that fits now is told)
            member_host_fit(plan, entry[].record, call, keys, values, kept)
    except error:
        if meta_fit.encoded() and kept.labels_set:
            swap(kept.labels, meta_fit.labels)
        entry[].record.keep_fit(kept)
        if fit_refusal_family(plan.family) and entry[].record.index >= 0:
            # lane doors-meta D8: the deleted doors' words of a refused manifold / neighbors / PLS fit on one row or
            # one column (core/fit_refusal_words.mojo); refusal path only, one family compare chain otherwise
            raise fit_refusal_reworded(error, plan.family, schema_estimator_ref(entry[].record.index)[].name, rows,
                                       cols)
        raise error^
    if meta_fit.encoded():
        kept.labels_set = True
        swap(kept.labels, meta_fit.labels)  # one label list per output (a MultiOutputClassifier's several)
    if operation != MEMBER_OP_PARTIAL_FIT or y_word >= 0:
        # lane core-labels-out: the fit's y rank and dtype, kept by a successful fit (a partial step given y), as the
        # old adapters kept `_y_matrix` / `_labels` after the fit returned
        kept.y_matrix_set = True
        kept.y_matrix = y_matrix
        kept.y_dtype = y_word
    entry[].record.keep_fit(kept)
    _ = len(meta_fit.codes)  # read through call's views: alive past the fit
    _ = len(meta_fit.groups)
    _ = len(meta_fit.counts)
    if y_column:
        # after keep_fit, which clears the last call's warnings
        member_state_y_column_notice(entry[].record, entry[].plan, entry[].state)
    if entry[].plan.family == MEMBER_FAMILY_DENSITY and entry[].record.index >= 0:
        _size1_notices(entry)  # lane old-python-core r2 F9: one compare for every other family
    _ = member_state_complex_notices(entry, x_given_word, y_word)  # lane old-python-core r2 F9: two compares otherwise


def member_state_fit_result(entry: MemberStatePtr, mut call: MemberCall, query: Int, sparse: Bool,
                            keys: List[String], values: List[SchemaValue], mut kept: List[ResultArray]) raises -> Bool:
    """`member_state_fit_result_here`, or, for a state whose `devices` were resolved, the multi-device drivers' entry
    with this call (lane w520-d2a: a fit whose output is a RESULT, a sparse X's fit output, ran on one device and
    ignored `devices`). Two compares for any other state, as `member_state_fit`."""
    if len(entry[].record.devices) > 0 or entry[].record.pending != 0:
        if _devices_after_pending(entry, call, MEMBER_OP_FIT):
            return member_devices_fit_result(entry, call, query, sparse, keys, values, Int(MutPointer(to=kept)))
    return member_state_fit_result_here(entry, call, query, sparse, keys, values, kept)


def member_state_fit_result_here(entry: MemberStatePtr, mut call: MemberCall, query: Int, sparse: Bool,
                                 keys: List[String], values: List[SchemaValue],
                                 mut kept: List[ResultArray]) raises -> Bool:
    """`_state_fit_result`, with the seeds of a state given a RandomStream drawn before it, as `member_state_fit_here`
    (the drivers call this form)."""
    var run = SeedRun()
    _seed_fit(entry, call, MEMBER_OP_FIT, run)
    var noticed = False
    try:
        noticed = _state_fit_result(entry, call, query, sparse, keys, values, kept, run.told)
    except error:
        member_seed_end(run)
        raise error^
    member_seed_end(run)
    return noticed


def _state_fit_result(entry: MemberStatePtr, mut call: MemberCall, query: Int, sparse: Bool,
                      keys: List[String], values: List[SchemaValue], mut kept: List[ResultArray],
                      told: Bool) raises -> Bool:
    """THE FIT WHOSE OUTPUT IS A RESULT (lane thin3-core, thin3-g3 NEEDS 3; lifted from capi/mojolearn_core_capi.mojo
    `_call_named_body`'s two RESULT-fit branches, statement for statement, so the C root and the Mojo API's Member
    `fit_result` run ONE body): fit_output `query` of the state at `entry`, no dst, its outputs copied once into `kept`
    (`member_host_fit_result`; `sparse`: a sparse X's CSR RESULT, `member_host_fit_sparse_result`). y's rank and the
    column-vector y (ravel + DataConversionWarning) as `member_state_fit` takes them; what the fit changed goes into the
    record on both paths. Answers whether the column-vector y's notice was raised (the C root then answers
    MOJOLEARN_NOTICED to a caller that asked). Once per such fit; the caller keeps the label source and the feature
    names (its own steps, unchanged)."""
    if not sparse and not entry[].record.returns_result(MEMBER_OP_FIT, query):
        # lane capi-root2 (thin6-g3 T13; was the C root's `_call_named_body` rule and the Mojo API Member's own record
        # test): the one refusal of a fit_output whose outputs are not a RESULT, in words. One compare
        raise Error("ValueError: mojolearn core: " + entry[].record.name + " has no fit method with fit_output "
            + String(query) + " whose outputs are a RESULT (any other fit is a plain fit, its outputs into dsts)")
    call.fit_output = query
    call.dst = MemberMatrix()
    # lane thin4-core (thin4-g3 NEEDS FROM CORE 1; the C root's RESULT fit skipped both, as the Mojo API's Member kept
    # them locally): a set_params whose fit could not be carried left a replacement WAITING, which takes the state's
    # place now, and y is ROUTED by the fit method's inputs, the two steps `member_state_fit` takes for every other
    # fit. One compare each for a fit that needs neither
    if entry[].record.pending != 0:
        member_host_apply_pending(entry[].plan, entry[].state, entry[].record, False)
        call.state = entry[].state
        call.route = entry[].plan.route
        member_state_hold_callers(entry)
    var y_matrix = member_present_take_y_matrix(call.y)
    var text_objects = member_present_take_text_objects(call.y)  # lane w14-core item 1: object labels (one AND)
    member_state_y_series(entry[].record, y_matrix, call, MEMBER_OP_FIT)  # w12-audit: a vector series y
    var y_word = ((call.y.dtype & 255) | text_objects) if call.y.supplied() else -1
    var y_column = member_state_y_column(entry[].record, entry[].plan, y_matrix, call, MEMBER_OP_FIT)
    if y_column:
        y_matrix = False
    if call.classes == MEMBER_CLASSES_GIVEN:
        call.classes = member_state_route_y(entry[].record, entry[].plan.family, MEMBER_OP_FIT, call.fit_output,
                                            call.y.supplied())
    var fitted = MemberFitKept()
    var on_twin = not sparse and member_host_fit_on_twin(entry[].plan, query)
    try:
        if told:
            _seed_tell_top(entry)  # (the state that fits now is told: `_state_fit`)
        if sparse:
            member_host_fit_sparse_result(entry[].plan, entry[].record, call, keys, values, fitted, kept)
        else:
            member_host_fit_result(entry[].plan, entry[].record, call, keys, values, fitted, kept)
    except error:
        if not on_twin:
            entry[].record.keep_fit(fitted)
        raise error^
    if on_twin:
        # (lane w707a) a fit on an unfitted twin (cost_complexity_pruning_path): this state keeps what it held, fitted
        # or not; its last call's warnings are this call's
        if len(entry[].record.call_notice_texts) > 0:
            entry[].record.clear_call_notices()
        if y_column:
            member_state_y_column_notice(entry[].record, entry[].plan, entry[].state)
        return y_column
    fitted.y_matrix_set = True  # the fit's y rank and dtype, as member_state_fit keeps them
    fitted.y_matrix = y_matrix
    fitted.y_dtype = y_word
    entry[].record.keep_fit(fitted)
    if y_column:
        member_state_y_column_notice(entry[].record, entry[].plan, entry[].state)
    return y_column


def _size1_notices(entry: MemberStatePtr) raises:
    """lane old-python-core r2 F9: numpy's DeprecationWarning of a size-1 array given where the fit reads a float
    (KernelDensity's bandwidth: the schema's "scalar_from_size1" params, read as their element by core/member_schema.mojo
    `_kind_phase`; the old bindings/host_kde_bandwidth_native_unpack.mojo:91-103 raised it at each fit), one per such
    value on the record's per-call notice channel, after keep_fit. Once per fit of the DENSITY family: a scan of the
    state's given named values (a handful), the schema's params read only for a one-element array."""
    ref e = schema_estimator_ref(entry[].record.index)[]
    for k in range(len(entry[].record.keys)):  # small-loop(the state's given named values, once per such fit)
        ref v = entry[].record.values[k]
        if v.kind != SCHEMA_VALUE_NUMBERS and v.kind != SCHEMA_VALUE_ARRAY:
            continue
        if lent_len(v) != 1 and not (lent_len(v) == 0 and len(v.exact) == 1):
            continue
        for j in range(len(e.params)):  # small-loop(the estimator's parameters: its name's one)
            if e.params[j].scalar_from_size1 and e.params[j].name == entry[].record.keys[k]:
                entry[].record.add_call_notice(MEMBER_NOTICE_CATEGORY_DEPRECATION,
                                               String(MEMBER_NOTICE_SIZE1_SCALAR_TEXT))


comptime _FX_KIND_PROPHET = 8  # sequence/prophet_member_form.mojo FX_KIND_PROPHET (core/schema/forecast_x.json kind 8)


@always_inline
def _complex_word(dtype: Int) -> Bool:
    var code = dtype & 255
    return dtype >= 0 and (code == MEMBER_C64 or code == MEMBER_C128)


def member_state_complex_notices(entry: MemberStatePtr, x_dtype: Int, y_dtype: Int) -> Bool:
    """lane old-python-core r2 F9: numpy's ComplexWarning of ProphetForecaster's complex inputs (the old door's
    `prophet_contiguous`, bindings/prophet_buffers_pyapi_door.mojo:202-205 and :158-160, through its numpy registration
    bindings/mojolearn/_x_sequence_prophet.py:243): a COMPLEX64 / COMPLEX128 time column t (X, taken as given) or y the
    member read as its real part (sequence/prophet_member_form.mojo) raises one MEMBER_NOTICE_CATEGORY_COMPLEX warning
    per such input, in the door's order (t, then y), on the record's per-call notice channel: called after a
    successful fit (`member_state_fit`, after keep_fit) and after a predict (the C call entries, after the member
    call). True when it raised one (the C entry then answers MOJOLEARN_NOTICED to a caller that asked). `x_dtype` /
    `y_dtype` the caller's dtype words, -1 when not given. CARE: two compares for every real input; the family test
    only for a complex one."""
    var x_complex = _complex_word(x_dtype)
    var y_complex = _complex_word(y_dtype)
    if not (x_complex or y_complex):
        return False
    if entry[].plan.family != MEMBER_FAMILY_FORECAST_X or entry[].plan.kind != _FX_KIND_PROPHET:
        return False
    if x_complex:
        entry[].record.add_call_notice(MEMBER_NOTICE_CATEGORY_COMPLEX, String(MEMBER_NOTICE_COMPLEX_TEXT))
    if y_complex:
        entry[].record.add_call_notice(MEMBER_NOTICE_CATEGORY_COMPLEX, String(MEMBER_NOTICE_COMPLEX_TEXT))
    return True


def member_state_y_column(record: MemberSchemaRecord, plan: MemberPlan, y_matrix: Bool, call: MemberCall,
                          operation: Int) -> Bool:
    """lane old-python-core r2 F1 (one body since r3 MY: the C path's `member_state_fit` and the Mojo API's Member
    `_fit` / `partial_fit`): whether this fit's y is a COLUMN VECTOR to ravel, scikit-learn's `column_or_1d(y,
    warn=True)`: an (n, 1) MATRIX y (`y_matrix`, MEMBER_Y_MATRIX already taken off its dtype word) given to a fit (or
    a partial step, `operation` MEMBER_OP_PARTIAL_FIT) whose schema y is a vector (SCHEMA_INPUT_Y_VECTOR, not
    SCHEMA_INPUT_Y_RAW). True: the caller keeps y as a vector (y_matrix False) and, after a successful fit's keep_fit,
    calls `member_state_y_column_notice`. A meta-estimator that re-admits its fit (a search, Stacking, Calibrated) is
    left to its own notices. CARE: one Bool test for every fit whose y is not a matrix; the record's input words (read
    at construction) for the rest, no schema lookup."""
    if not (y_matrix and call.y.cols == 1 and call.y.supplied()):
        return False
    var inputs = _fit_inputs_word(record, call, operation)
    return (inputs >= 0 and (inputs & SCHEMA_INPUT_Y_VECTOR) != 0 and (inputs & SCHEMA_INPUT_Y_RAW) == 0
            and not meta_admit_renews(plan))


@always_inline
def _fit_inputs_word(record: MemberSchemaRecord, call: MemberCall, operation: Int) -> Int:
    """The fit method's schema input word as the record keeps it (read at construction): the partial step's, else the
    fit output's; -1 when the record holds none. One body of `member_state_y_column` and `member_state_y_series`."""
    if operation == MEMBER_OP_PARTIAL_FIT:
        return record.partial_inputs
    if call.fit_output >= 0 and call.fit_output < len(record.fit_inputs):
        return record.fit_inputs[call.fit_output]
    return -1


def member_state_y_series(record: MemberSchemaRecord, y_matrix: Bool, mut call: MemberCall, operation: Int):
    """w12-audit (the old package's and statsmodels' fit(endog): a 1-D series is ONE series): a VECTOR y (rank 1, no
    MEMBER_Y_MATRIX: rows n, cols 1) given to a fit whose schema y is one series per row (SCHEMA_INPUT_Y_SERIES,
    "y:F32[s,o]": ARIMA, Theta, ETS, GARCH, Prophet) is laid out as ONE series of n observations, 1 x n: the same dense
    words (the admitted rank-1 y is contiguous), only the two extents exchanged, no copy. Was every adapter's test
    reshaping it (Julia, R, MATLAB, Python, the C smoke) while a user's vector reached the member as n series of one
    observation ("arima_fit: n_obs must be at least 2 (n_obs=1)"). A matrix y is taken as given. CARE: one Bool test
    for a fit given a matrix y, two compares for one given no y or a one-value y, the record's input word otherwise;
    once per fit, before anything reads y. One body for the plain fit and the RESULT fit."""
    if (y_matrix or call.y.cols != 1 or call.y.rows < 2 or call.y.stride > 1 or call.y.offset != 0
            or not call.y.supplied()):
        return
    var inputs = _fit_inputs_word(record, call, operation)
    if inputs >= 0 and (inputs & SCHEMA_INPUT_Y_SERIES) != 0:
        # (a dense vector: stride 1, no offset; its one row's stride is its n values)
        call.y.cols = call.y.rows
        call.y.stride = call.y.rows
        call.y.rows = 1


def member_state_y_column_notice(mut record: MemberSchemaRecord, plan: MemberPlan, state: Int) raises:
    """lane old-python-core r2 F1: the fit's DataConversionWarning (a column-vector y raveled, `member_state_y_column`)
    on the record's per-call notice channel (mojolearn_estimator_notice answers it; the C fit answers MOJOLEARN_NOTICED
    to a caller that asked with MOJOLEARN_CALL_NOTICES; the Mojo API's `Member.notices` reads the same channel). That
    channel is answered in place of a family's fit notices, so a family that keeps fit notices (MEMBER_CAN_NOTICES) has
    them rendered here, after it, in their order (scikit-learn raises the conversion warning in validate_data, before
    the fit's own). Only a fit given a column y pays it. One body for the C path and the Mojo API (r3 MY)."""
    record.add_call_notice(MEMBER_NOTICE_CATEGORY_DATA_CONVERSION, String(MEMBER_NOTICE_COLUMN_Y_TEXT))
    if (record.mask & MEMBER_CAN_NOTICES) == 0:
        return
    # the kept plan's member carries no capability mask (as capi `mojolearn_estimator_notice` reads it): the record's
    var rendered = plan.copy()
    rendered.member.capabilities = record.mask
    var found = member_notices_render(rendered, state)
    for i in range(found.count()):  # small-loop(the fit's notices: a few)
        record.add_call_notice(found.categories[i], found.texts[i].copy())
