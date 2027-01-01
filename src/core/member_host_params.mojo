# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A STATE'S PARAMETERS AND CLASS, ONCE, IN CORE (lane W2-CORE, 2026-12-06; decision (r) of the second wiring pass,
audit-a3-r SHARED NEED 7: "the core owns everything; C is one adapter"). The bodies the C library root held
(capi/mojolearn_core_capi.mojo `_meta_new_named`, `_has_param`, `_sorted_param_names`, the body of
`mojolearn_estimator_set_params`, `_carry_fit`, `_param_value`) moved here unchanged in meaning, so the C library keeps
only its argument checks, the C decoding and the pointer writes, and the Mojo API (mojo_api/member.mojo) calls the same
bodies:

  member_host_meta_new_named(index, e, keys, values)  a META estimator by name: construct stage, its kind's admission,
                                                       the state, its nested fit-stage checks (audit-p3-e1c W-2: a
                                                       search's type is its base's; audit-p3-e0b I: nested checks kept
                                                       for a nested estimator made by name only)
  member_host_set_params(plan, state, record, keys, values)
                                                       scikit-learn's set_params of a state made by name, the fit
                                                       carried over (the C entry's body, the old member state freed)
  member_host_carry_fit(from_plan, from_state, to_plan, to_state, classes, carry_flags)
                                                       every fitted block imported into the new state (the SAVE /
                                                       RESTORE walk)
  member_host_param_value(record, key)                 get_params()[key] (the named value, else the default; Python's
                                                       KeyError words)
  member_host_spec_nested_fit(record, values)          a specification given by handle: its params checked at this
                                                       state's fit stages (audit-p3-n-mixbayes R1-H)
  member_host_lend_specs(values, holder)               a specification copied by its holder at construction: marked,
                                                       so its set_params is refused in words (audit-p3-n-seqss SN2)
  member_host_class(record)                            the Python class name of a state (decision (m):
                                                       mojolearn_estimator_class)

LANE core-params (2026-12-07; docs/plans/NOT_IN_CORE_2026-12-07.md rows 11, 12, 16-18, 20, 26, 27, 33, 35): the rest of
scikit-learn's parameter surface, which the Python adapter computed and the other adapters lacked, is here:

  member_host_set_params                               also `name__key` (any depth, list members by name), a member
                                                       replaced whole, a whole grid, a new cv dropping the folds, and a
                                                       fit that cannot be carried kept until the next fit (the new state
                                                       WAITS: record.pending)
  member_host_apply_pending(plan, state, record, partial)
                                                       before a fit: the waiting state takes the place (a partial_fit
                                                       goes on from a meta-estimator's old fit, else is refused in the
                                                       carry's words)
  member_host_pending_drop(record)                     the waiting state freed (the owner's free)
  member_host_param_value                              also `name__key`, a named member, a whole grid, the waiting values
  member_host_param_names(record, deep)                get_params(deep)'s keys
  member_host_grid_value(record, key, tree)            a whole param_grid (core/member_param_tree.mojo)
  member_host_framework_state(framework, model, mode, keys, values)
                                                       a state from parsnip's description (core/member_parsnip.mojo)
  member_host_lift_groups(params, keys, values, minted) / member_host_free_minted(minted)
                                                       torch's param groups as ParamGroup states
  member_host_named_state                              also the JSON text of a "json_text" value and a whole grid given
                                                       at construction

A C-library and Mojo-API module: it imports core/meta_admit_named.mojo, which the Python images never import (so the
Python package's door modules do not reach the META admission through it). Cost: once per construction, set_params,
get_param or class read; nothing here runs on a fit or a call. Serial by nature (one state per call).
"""
from core.abi.abi_core import (
    MemberPlan, MemberCall, MemberMatrix, member_call, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_OP_FREE,
    MEMBER_BLOCK_BY_INDEX, MEMBER_HOME_HOST, MEMBER_IMPORT_DONE,
)
from core.abi.abi_series import MEMBER_SERIES_MAJOR
# THE SETTABLE ATTRIBUTE
from core.abi.abi_archive import MEMBER_IMPORT_SET
from core.abi.abi_core import MEMBER_BLOCK_SCALARS
from core.member_dtypes import MEMBER_F64, MEMBER_I64
from core.member_families import MEMBER_FAMILY_NN_SCHEDULE  # lane w800: a schedule's place
from core.member_walk import walk_row_f64, walk_take_f64
from core.saved_parts import MEMBER_BLOCK_SAVED
from std.memory import bitcast
from core.abi.abi_core import MEMBER_OP_FIT  # lane wiring-rows (G20 edge): a FIT method's pending query is its fit_output
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_ESTIMATOR, SCHEMA_ESTIMATOR_SPEC, SCHEMA_STAGE_CONSTRUCT,
)
from core.member_schema import schema_check_on
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_cache import schema_estimator_ref
from core.member_families import (
    MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_CAUSAL, MEMBER_FAMILY_CONFORMAL, MEMBER_FAMILY_EXPLAIN,
    MEMBER_FAMILY_FORECAST, MEMBER_FAMILY_TEXT_FEATURES, MEMBER_FAMILY_HIERARCHY,
    MEMBER_FAMILY_NEIGHBORS, MEMBER_FAMILY_XNEIGHBORS,
)
from core.abi.abi_core import MEMBER_BLOCK_FAMILY
from core.member_dtypes import MEMBER_I32
from core.member_schema_types import SCHEMA_PACK_FIT_OPTION
# audit w735a: the entry a Birch groups its subclusters through, published here (`_named_state`)
from core.member_late_entry import member_late_publish
from core.nested_clusterer import NESTED_CLUSTERER_LATE_KEY
from core.nested_clusterer_entry import nested_clusterer_v1
# lane w993: the entry a discriminant analysis fits its covariance_estimator through, published there too
from core.nested_covariance import NESTED_COVARIANCE_LATE_KEY
from core.nested_covariance_entry import nested_covariance_v1
from core.member_families import MEMBER_FAMILY_DISCRIMINANT, MEMBER_FAMILY_SIGNAL_SPATIAL
# wave 1 (lane wire-core): lane causal's W4 / W7, lane misc-a's W-HOST-1 and W-META-1
from core.member_schema_types import SCHEMA_FITTED_PREFIT, SCHEMA_VALUE_ESTIMATOR_LIST
from core.member_state_table import member_state_release
from core.member_state_drop import (  # lane w773: a state freed with the states it owns; lane w904: the hand-off
    member_state_free_made, member_state_mint_or_free, member_state_unmade,
)
from core.host_forest_words import host_forest_serves
from core.seam_host_forest import seam_host_forest_new_named  # split-seams-b: the trees unit in a split build
# lane split-seams-a: the META members through core/seam_meta.mojo (inlined direct calls in the single library; the meta
# unit in a split build), their words and types from core/meta_words.mojo
from core.seam_meta import (
    seam_meta_fitted_clone, seam_meta_admit_causal_release, seam_meta_state_view, seam_meta_admit_release,
    seam_meta_admit_carry,
    seam_meta_admit_named,
)
from core.meta_words import (
    MetaNested, META_BLOCK_NESTED, META_EXPORT_RELEASE, META_ITERIMP, meta_admit_search_serves,
    META_PIPE_CLASSIFIER, META_PIPE_REGRESSOR,  # lane w25-pipeline: a Pipeline record takes its last step's role
    META_FROZEN, META_BLOCK_ADOPT,  # audit w550-a7a: THE ADOPTION (`member_host_adopt_fitted`)
    # lane w931: the kinds that adopt what they are given (`member_host_adopts`)
    META_TUNED_THRESHOLD, META_STACK_CLASSIFIER, META_STACK_REGRESSOR, META_CALIBRATED, META_RFE_CLASSIFIER,
    META_SELECT_UNFITTED,
)
from core.member_schema import _truthy  # lane w931: SelectFromModel's prefit, by the reader's truth of a value
from core.member_held_block import MEMBER_BLOCK_HELD  # audit iterimp-save: a conformal class's carried held states
from core.member_held_block import MEMBER_HELD_CARRY  # audit r8-core: the carry form of that walk
# (2026-12-27: the construction half, core/member_host_make.mojo; this module imports no fit or call of the host door,
# so a library that only makes and sets states does not compile them)
from core.member_host_make import (
    MemberNamed, member_host_new_named, member_host_new_admitted, member_host_nested_fit, member_host_names,
    member_host_set_params_refusal,
)
# lane AUDIT-W2-CORE: member_host_shape is defined in member_host_surface (member_host_door only imports it); import
# it from its own module, not through another module's import
from core.member_host_surface import member_host_shape
from core.member_state_table import member_state_find, member_state_find_held
# lane w520-d2a: the estimator's `devices` resolved again where set_params changes the named values
from core.member_devices import member_devices_class, member_devices_resolve
from core.member_schema_types import SCHEMA_PACK_NONE
from core.meta_kept_copy import meta_kept_copy  # lane w60-live-state: the set_params remake's gone nested handles
# lane core-params
from core.member_schema_types import (
    SchemaParam, SchemaNested, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT,
    SCHEMA_VALUE_BOOL, SCHEMA_PARAM_GRID, SCHEMA_CV, SCHEMA_HANDLE_DROP, SCHEMA_HANDLE_PASSTHROUGH,
)
from core.member_state_table import MemberStatePtr
from core.member_host_make import member_host_grid
# lane core-asks (AC-3): an in-process state as an ESTIMATOR value
from core.member_host_make import member_host_nested
from core.member_schema import schema_find
from core.state_copy_words import state_copy_reason  # audit w934a: a refused carry in the user's words
from core.seed_stream import seed_value_given
from core.member_param_tree import (
    SCHEMA_VALUE_TREE, member_param_json_texts, tree_grid_entries, tree_grid_value, tree_grid_listed, tree_nested_of,
    tree_nested_of_held, tree_param_groups, TreeGroup,
)
from core.member_param_aliases import schema_param_of
from core.member_parsnip import parsnip_translate
from core.meta_make_names import meta_make_serves, meta_make_values  # lane w28-compose: the maker functions
from core.meta_make_names import meta_columns_tree, meta_columns_value  # lane w28-compose: ColumnTransformer entries


def member_host_adopts(e: SchemaEstimator, keys: List[String], values: List[SchemaValue]) -> Bool:
    """Whether a state of class `e` made from these named values adopts the fitted estimators it is given
    (`member_host_adopt_fitted`), asked by the construction by name (core/member_state_ops.mojo) and by set_params
    (`_set_plain`): a FrozenEstimator always (scikit-learn's frozen/_frozen.py: it IS its estimator, fitted when it is); a
    TunedThresholdClassifierCV, a StackingClassifier or a StackingRegressor given cv='prefit' (audit w550-a7a; lane w931);
    a SelectFromModel given prefit=True; a CalibratedClassifierCV over a FrozenEstimator (scikit-learn 1.8 removed its
    cv='prefit': FrozenEstimator is the current spelling). Lane w931 moved it here from core/member_state_ops.mojo
    (`_adopt_given`). One compare for a class that is no meta-estimator, a few for one that adopts nothing."""
    if e.family != MEMBER_FAMILY_ENSEMBLE:
        return False
    if e.kind == META_FROZEN:
        return True
    var by_cv = e.kind == META_TUNED_THRESHOLD or e.kind == META_STACK_CLASSIFIER or e.kind == META_STACK_REGRESSOR
    var by_word = e.kind == META_RFE_CLASSIFIER and e.name == "SelectFromModel"
    if not by_cv and not by_word and e.kind != META_CALIBRATED:
        return False
    for k in range(len(keys)):  # small-loop(the given values)
        if by_cv:
            if keys[k] == "cv" and values[k].kind == SCHEMA_VALUE_TEXT and values[k].text == "prefit":
                return True
        elif by_word:
            if keys[k] == "prefit":
                return _truthy(values[k])
        elif keys[k] == "estimator" and values[k].kind == SCHEMA_VALUE_ESTIMATOR:
            var h = Int(values[k].handles[0]) if len(values[k].handles) > 0 else Int(values[k].integer)
            try:
                var given = member_state_find_held(h)
                return (given[].plan.family == MEMBER_FAMILY_ENSEMBLE and len(given[].plan.params) > 0
                        and Int(given[].plan.params[0]) == META_FROZEN)
            except:
                return False  # (no live state: the admission's to refuse)
    return False


def _adopted_shape(src: MemberStatePtr) -> List[Int]:
    """[features, outputs, classes] of the fitted estimator at `src`, for the record of a state that is fitted with it: the
    shape its record keeps, else the one its member's blocks say (lane w934: a linear model, a scaler, a forest .. keep
    none, core/member_host_surface.mojo `member_host_shape_from_fit`, so a SelectFromModel(prefit=True) over one had no
    shape; its set_params, and that of a loaded one, then read it as not fitted and dropped its selection). Empty when
    neither says it. One length test, or one or two block views, once per adoption; never raises."""
    if len(src[].record.fitted_shape) == 3:
        return src[].record.fitted_shape.copy()
    try:
        var said = member_host_shape(src[].plan, src[].state, src[].record.mask, src[].record.kind,
                                     src[].record.fitted_shape)
        var three: List[Int] = [said[0], said[1], said[2]]
        return three^
    except:
        return List[Int]()


def _adopted_classes(src: MemberStatePtr, shape: List[Int]) -> Int:
    """The classes the fitted estimator at `src` knows (0: a regressor, a transformer): its labels, else, for a fit on class
    codes, what its fitted shape says (`_adopted_shape`). Its plan does not say it: a state made by name keeps none there."""
    if len(src[].record.labels) > 0:
        return src[].record.labels[0].count()
    if len(shape) == 3 and shape[2] > 0:
        return shape[2]
    return src[].plan.classes


def member_host_adopt_fitted(plan: MemberPlan, state: Int, mut record: MemberSchemaRecord, keys: List[String],
                      values: List[SchemaValue], frozen: Bool) raises -> Bool:
    """THE ADOPTION of the fitted estimators given to a META state (lane w550-a7; audit w550-a7a made it ONE body for the
    construction by name, core/member_state_ops.mojo, and set_params, `_set_plain`): the `estimator` (a Stacking's
    `estimators`, 'drop' left out) named among `keys` / `values` is handed to the META member by its handle (IMPORT
    core/meta_words.mojo META_BLOCK_ADOPT, one handle and one class count each), which copies each fitted state once as its own
    (ensemble/ensemble_member.mojo `_import`; the caller's handles stay the caller's). `frozen` (scikit-learn's
    frozen/_frozen.py: the FrozenEstimator IS its estimator, fitted when it is, and `fit` changes nothing): `record` takes
    the estimator's role (scikit-learn's tags are the estimator's), and when it is fitted the member's scalars
    [features, classes] and MEMBER_IMPORT_DONE follow (`_import_more_done`) and `record` takes its labels, fitted shape
    and y dtype and is fitted. A SelectFromModel(prefit=True) (lane w931) answers its mask before any fit, as
    scikit-learn's: the member made its selection from the adopted estimator, so `record` is the fitted estimator's too;
    over an unfitted one, or one whose importances cannot be read, every call before a fit raises that refusal
    (`call_refusal`). Every other form (`member_host_adopts`) only has its copies handed over. An unfitted estimator is
    not copied (the fit raises scikit-learn's NotFittedError). Answers whether the fitted states were adopted. Once per
    construction or set_params. A caller's state whose free was deferred is read too (`member_state_find_held`: the
    adopting state holds it, core/member_state_ops.mojo `member_state_hold_callers`)."""
    var words = List[Int64]()
    for k in range(len(keys)):  # small-loop(the given values)
        if keys[k] == "estimator" and values[k].kind == SCHEMA_VALUE_ESTIMATOR:
            words.append(values[k].handles[0] if len(values[k].handles) > 0 else values[k].integer)
        elif keys[k] == "estimators" and values[k].kind == SCHEMA_VALUE_ESTIMATOR_LIST:
            for j in range(len(values[k].handles)):  # small-loop(a Stacking's estimators)
                if Int(values[k].handles[j]) != SCHEMA_HANDLE_DROP:
                    words.append(values[k].handles[j])
    if len(words) == 0 or Int(words[0]) <= 0:
        return False
    var src = member_state_find_held(Int(words[0]))
    if frozen:
        record.role = src[].record.role
    var select = record.name == "SelectFromModel"
    var fitted = True
    for k in range(len(words)):  # small-loop(the adopted estimators)
        fitted = fitted and member_state_find_held(Int(words[k]))[].record.fitted
    if not fitted and frozen:
        return False
    # (lane w931a: a form that is only handed the estimators is handed an unfitted one too: it adopts nothing and keeps
    # scikit-learn's words, with that estimator's class, for its fit; lane w933a: a SelectFromModel too, whose member sizes
    # a transform before the call and refused it "output width ... is known after its fit")
    var adopt = MemberCall(plan.route, state)
    adopt.block = META_BLOCK_ADOPT
    adopt.x = MemberMatrix(Int(words.unsafe_ptr()), 1, len(words), MEMBER_I64)
    # audit w934a: each estimator's class count goes with its handle: a LinearSVC, a recurrent classifier .. completes the
    # import of its copy with it, and a FrozenEstimator over one was refused "needs its class count"
    var shape = _adopted_shape(src)
    var counts: List[Int] = [_adopted_classes(src, shape)]
    for k in range(1, len(words)):  # small-loop(a Stacking's other estimators)
        var other = member_state_find_held(Int(words[k]))
        counts.append(_adopted_classes(other, _adopted_shape(other)))
    adopt.class_counts = Int(counts.unsafe_ptr())
    try:
        _ = member_call(plan.member, MEMBER_OP_IMPORT, adopt)
    except error:
        if not select:
            raise error^
        # scikit-learn's constructor reads nothing: an estimator with no importances is refused by the mask's reads
        record.call_refusal = String(error)
        return False
    _ = len(words)  # read by the import through its address
    _ = len(counts)
    if not frozen and not select:
        return fitted
    if select and not fitted:
        record.call_refusal = String(META_SELECT_UNFITTED)
        return False
    if select:
        record.labels = src[].record.labels.copy()
        record.fitted_shape = shape^
        record.y_dtype = src[].record.y_dtype
        record.feature_names = src[].record.feature_names.copy()
        record.feature_names_mode = src[].record.feature_names_mode
        record.fitted = True
        return True
    var classes = counts[0]
    var features = shape[0] if len(shape) == 3 else 0
    var scalars: List[Float64] = [Float64(features), Float64(classes)]
    var scal = MemberCall(plan.route, state)
    scal.block = MEMBER_BLOCK_SCALARS
    scal.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, 2, MEMBER_F64)
    _ = member_call(plan.member, MEMBER_OP_IMPORT, scal)
    var done = MemberCall(plan.route, state)
    done.block = 0
    done.flags = MEMBER_IMPORT_DONE
    done.classes = classes
    _ = member_call(plan.member, MEMBER_OP_IMPORT, done)
    _ = len(scalars)  # read by the import through its address
    record.labels = src[].record.labels.copy()
    record.fitted_shape = shape^
    record.y_dtype = src[].record.y_dtype
    # (lane w696c: and its fit's y rank and feature names: scikit-learn's frozen estimator answers feature_names_in_ and
    # every predict as its estimator does, `__getattr__`)
    record.y_matrix = src[].record.y_matrix
    record.coef_sparse = src[].record.coef_sparse  # (lane w1107)
    record.feature_names = src[].record.feature_names.copy()
    record.feature_names_mode = src[].record.feature_names_mode
    record.fitted = True
    return True


def _nested_role(index: Int, handle: Int) raises -> Int:
    """The estimator type a search or a Pipeline takes from its nested estimator (its base; its last step): the class's, and for
    a meta-estimator its state's own (lane w941: a FrozenEstimator's is its estimator's, a Pipeline's its last step's, where
    their classes' schema roles are placeholders: a search over a frozen regressor said "classifier"). `handle`: the state
    it was cloned from, live here. Once per construction of a search or a Pipeline."""
    ref nested = schema_estimator_ref(index)[]
    if nested.family != MEMBER_FAMILY_ENSEMBLE or handle <= 0:
        return nested.role
    try:
        return member_state_find_held(handle)[].record.role
    except:
        return nested.role


def member_host_meta_new_named(index: Int, e: SchemaEstimator, keys: List[String],
                               values: List[SchemaValue]) raises -> MemberNamed:
    """A META estimator by name (ABI 9; lane E0's wiring W-3, spec 3.5; moved from capi `_meta_new_named`): the
    construct stage (the reader checks every nested value against the handles the adapter resolved), its kind's
    admission (core/meta_admit_named.mojo: the nested estimators cloned, the admitted plan with its six NEW words), the
    state from that plan (core/member_host_door.mojo `member_host_new_admitted`), a search's role its base's
    (audit-p3-e1c W-2: BaseSearchCV's `_estimator_type`), and each nested estimator's fit-stage checks kept in its record
    (`member_host_nested_fit`, only for a nested estimator made by name: audit-p3-e0b I, the batched forest is index
    -1). Anything that refuses after the admission releases the plan store entry (`meta_admit_release`). Once per META
    construction."""
    for k in range(len(values)):  # small-loop(the construction's named values: one compare each)
        if keys[k] == "transformers" and meta_columns_tree(e.name, values[k]):
            # lane w28-compose: ColumnTransformer's (name, transformer, columns) entries as the language holds them (one
            # TREE) made the estimator list with its column runs the admission reads (core/meta_make_names.mojo)
            var given_keys = keys.copy()
            var given_values = values.copy()
            given_values[k] = meta_columns_value(values[k])
            return member_host_meta_new_named(index, e, given_keys, given_values)
    schema_check_on(e, keys, values, SCHEMA_STAGE_CONSTRUCT, True)
    if e.constructs >= 0 and meta_make_serves(e.name):
        # lane w28-compose: make_pipeline / make_union / make_column_transformer (C56 named constructors): the entries
        # named as scikit-learn names them (core/meta_make_names.mojo), the state made as the class itself, by name.
        # One compare for every other META construction
        var made_keys = List[String]()
        var made_values = List[SchemaValue]()
        meta_make_values(e, keys, values, made_keys, made_values)
        return member_host_meta_new_named(e.constructs, schema_estimator_ref(e.constructs)[], made_keys, made_values)
    var nested = List[MetaNested]()
    var plan = seam_meta_admit_named(e, keys, values, nested)
    var kept = plan.copy()  # the six words name the plan store entry a refusal below must release
    try:
        var made = member_host_new_admitted(index, keys, values, plan^)
        if meta_admit_search_serves(e) and len(nested) == 1 and nested[0].index >= 0:
            made.record.role = _nested_role(nested[0].index, nested[0].source)  # BaseSearchCV's _estimator_type
        elif (len(kept.params) > 0 and kept.family == MEMBER_FAMILY_ENSEMBLE
              and (Int(kept.params[0]) == META_PIPE_CLASSIFIER or Int(kept.params[0]) == META_PIPE_REGRESSOR)
              and len(nested) > 0 and nested[len(nested) - 1].index >= 0):
            # lane w25-pipeline: Pipeline's _estimator_type is its last step's (the last clone: the final step, or
            # with a passthrough final the last fitted transformer); two compares for every other META
            made.record.role = _nested_role(nested[len(nested) - 1].index, nested[len(nested) - 1].source)
        if (len(kept.params) > 0 and kept.family == MEMBER_FAMILY_ENSEMBLE
              and (Int(kept.params[0]) == META_PIPE_CLASSIFIER or Int(kept.params[0]) == META_PIPE_REGRESSOR)):
            _pipe_final_methods(made.record, e, values, nested)
        for u in range(len(nested)):  # small-loop(the nested estimators of one META, once per construction)
            if nested[u].index >= 0:
                member_host_nested_fit(made.record, nested[u].index, nested[u].keys, nested[u].values)
                if nested[u].settings_only:
                    # native-fix3: an admission refused first keeps the settings copy (clone, save, get_params) but
                    # no fit-stage check: its fit raises the door's words before reading anything
                    made.record.nested_stages[len(made.record.nested_stages) - 1] = 0
        return made^
    except error:
        seam_meta_admit_release(kept)
        # lane causal (W7; applied by lane wire-core): admitted causal settings of a construction refused after the
        # admission and before the member's NEW took them (a taken handle is ignored); one compare for other plans
        seam_meta_admit_causal_release(kept)
        raise error^


def _pipe_final_methods(mut record: MemberSchemaRecord, e: SchemaEstimator, values: List[SchemaValue],
                        nested: List[MetaNested]) raises:
    """scikit-learn's Pipeline.fit_predict is `available_if(_final_estimator_has("fit_predict"))`: a Pipeline whose
    final step is 'passthrough' / None, or a class with no fit_predict, has no such attribute ("This 'Pipeline' has no
    attribute 'fit_predict'"). Decided ONCE here from the final step's class and kept as a pending entry of the
    Pipeline's own fit_predict method (op and fit_output from its schema), so its fit and the sizing of its output
    (core/member_host_door.mojo `member_host_fit_outputs_sized`) refuse in those words; a search sizing its
    candidates asks predict, never this entry. A final step not made by name (no schema class) is left to its own
    refusal. Once per Pipeline construction."""
    var final_handle = Int64(0)
    var found = False
    for i in range(len(values)):  # small-loop(the construction's named values: the one steps list)
        if values[i].kind == SCHEMA_VALUE_ESTIMATOR_LIST and len(values[i].handles) > 0:
            final_handle = values[i].handles[len(values[i].handles) - 1]
            found = True
    if not found:
        return
    var has = True
    if final_handle == Int64(SCHEMA_HANDLE_PASSTHROUGH) or final_handle == Int64(SCHEMA_HANDLE_DROP):
        has = False
    elif len(nested) > 0 and nested[len(nested) - 1].index >= 0:
        # the final step is the last clone when it is an estimator (`nested` lists no passthrough step)
        ref fe = schema_estimator_ref(nested[len(nested) - 1].index)[]
        has = False
        for m in range(len(fe.methods)):  # small-loop(the final step's methods)
            if fe.methods[m].name == "fit_predict":
                # a class's fit_predict that its settings remove (a pending entry of the step's own state:
                # LocalOutlierFactor(novelty=True)) is absent too: scikit-learn's hasattr on the final step is false
                # (a handle no longer live leaves it to the step's own refusal at the call)
                has = True
                try:
                    has = not _pending_in(member_state_find(Int(final_handle))[].record, fe.methods[m].op,
                                          fe.methods[m].fit_output)
                except:
                    pass
    if has:
        return
    for m in range(len(e.methods)):  # small-loop(the Pipeline's methods: its own fit_predict entry)
        ref method = e.methods[m]
        if method.name == "fit_predict" and method.op == MEMBER_OP_FIT:
            record.pending_ops.append(method.op)
            record.pending_queries.append(method.fit_output)
            record.pending_texts.append("AttributeError: This '" + e.name + "' has no attribute 'fit_predict'")


def member_host_named_state(index: Int, keys: List[String], values: List[SchemaValue]) raises -> MemberNamed:
    """THE construction by name of any estimator: a META's (`member_host_meta_new_named`) or any other's
    (core/member_host_door.mojo `member_host_new_named`). Once per construction.
    Lane core-params (rows 11, 18): first the values the core reads from a structured form: a value given to a
    "json_text" param made its JSON text (core/member_param_tree.mojo `member_param_json_texts`: the adapters'
    json.dumps), and a whole param_grid given as a TREE value taken out of the named values and given to the made state
    (`member_host_grid_value`: the adapters' `_grids` entry loop). CARE (lane wire5-core): an estimator with no such
    param (the generator's `tree_params` False) pays one Bool test; one with one pays a pass over its params and one
    compare per value."""
    ref e = schema_estimator_ref(index)[]
    if not e.tree_params:
        return _named_state(index, keys, values)
    # lane audit-move-c (CARE): the copy of the given values below only when a "json_text" param is GIVEN a value
    # (`member_param_json_texts` rewrites given values only); a construction that leaves it at its default copies nothing
    var has_json = False
    for j in range(len(e.params)):  # small-loop(the estimator's parameters, once per construction)
        if e.params[j].json_text:
            for k in range(len(keys)):  # small-loop(the given values: a json_text param's name tested)
                if keys[k] == e.params[j].name:
                    has_json = True
            if has_json:
                break
    var has_tree = False
    for k in range(len(values)):  # small-loop(the given values, once per construction)
        if values[k].kind == SCHEMA_VALUE_TREE:
            has_tree = True
    if not has_json and not has_tree:
        return _named_state(index, keys, values)
    var given_keys = keys.copy()
    var given_values = values.copy()
    if has_json:
        member_param_json_texts(e, given_keys, given_values)
    var grid_keys = List[String]()
    var grid_values = List[SchemaValue]()
    _take_grids(e, given_keys, given_values, grid_keys, grid_values)
    var made = _named_state(index, given_keys, given_values)
    try:
        for g in range(len(grid_keys)):  # small-loop(the grid params of one construction: one)
            member_host_grid_value(made.record, grid_keys[g], grid_values[g])
    except error:
        _free_made(made)
        raise error^
    return made^


def _take_grids(e: SchemaEstimator, mut keys: List[String], mut values: List[SchemaValue], mut grid_keys: List[String],
                mut grid_values: List[SchemaValue]):
    """The TREE values of the estimator's param_grid params (SCHEMA_PARAM_GRID) moved out of the named values (a grid is
    the state's, given after it is made: core/member_host_door.mojo `member_host_grid`). Once per construction or
    set_params that gives a TREE."""
    var k = 0
    while k < len(keys):  # small-loop(the given values)
        var grid = False
        if values[k].kind == SCHEMA_VALUE_TREE:
            for j in range(len(e.params)):  # small-loop(the estimator's parameters)
                if e.params[j].name == keys[k] and e.params[j].reads == SCHEMA_PARAM_GRID:
                    grid = True
        if grid:
            grid_keys.append(keys.pop(k))
            grid_values.append(values.pop(k))
        else:
            k += 1


def _free_made(mut made: MemberNamed):
    """A made state that is not handed out (a refusal after it was made): its member FREE and a META's plan store entry
    released (core/member_state_drop.mojo `member_state_unmade`); never raises."""
    member_state_unmade(made.plan, made.state)


def _named_state(index: Int, keys: List[String], values: List[SchemaValue]) raises -> MemberNamed:
    """The dispatch of `member_host_named_state` (unchanged: lane core-params split the structured values off before
    it). Once per construction."""
    ref e = schema_estimator_ref(index)[]
    # lane misc-a (W-HOST-1): the forests' from_arrays (was HostForest): the old door's checks and the load tail
    if host_forest_serves(e):
        return seam_host_forest_new_named(index, e, keys, values)
    # lane causal (W4): a causal class is admitted as a META is (its nested models cloned by handle)
    if e.family == MEMBER_FAMILY_ENSEMBLE or e.family == MEMBER_FAMILY_CAUSAL:
        return member_host_meta_new_named(index, e, keys, values)
    if e.family == MEMBER_FAMILY_CONFORMAL or (e.family == MEMBER_FAMILY_EXPLAIN and e.kind <= 2):
        # lane misc-a (W-META-1; applied by lane wire-core): the conformal classes and the explainers clone their
        # nested estimator at construction (`_nested_clones`) and receive the CLONE's handle bits in the NEW word its
        # param packs ({"word": k}, WORD_BITS: the reader's `_put_handle`); the member owns the clone and frees it at
        # its FREE. Two compares for every other family
        var clones = List[Int]()
        var cloned = _nested_clones(e, keys, values, clones)
        try:
            var made = member_host_new_named(index, keys, cloned)
            # lane wire6 (audit-move-a item 11, core-params doubt (b); FOLLOWUPS "conformal / explainer states keep
            # clones"): the MEMBER runs its own clone, but the RECORD names the CALLER's estimator, as the old Python
            # object kept the caller's (`self.estimator = estimator`, _conformal_estimators.py:114): get_params answers
            # it and `estimator__x` sets it (then this state is made again from it). The new state HOLDS it
            # (core/member_state_ops.mojo `member_state_hold_callers`, after the mint), so a C caller may still free it
            # at once (its free deferred until this state goes). Once per construction
            _caller_values(made.record, keys, values)
            return made^
        except error:
            for k in range(len(clones)):  # small-loop(the clones of one construction: one)
                _free_clone(clones[k])
            raise error^
    if e.family == MEMBER_FAMILY_HIERARCHY:
        # audit w735a: Birch(n_clusters=<a clusterer>) fits that clusterer inside its own fit, through the late-bound entry
        # (core/nested_clusterer.mojo says why): published before any state of the family is made (a no-op after the
        # first). Every Birch comes from here, a loaded or cloned one too. One compare for every other family
        member_late_publish(NESTED_CLUSTERER_LATE_KEY, nested_clusterer_v1)
    if e.family == MEMBER_FAMILY_DISCRIMINANT or e.family == MEMBER_FAMILY_SIGNAL_SPATIAL:
        # lane w993: a discriminant analysis with a covariance_estimator fits it inside its own fit, by the same means
        # (core/nested_covariance.mojo), and so does Xdawn(estimator='mcd'). Two compares for every other family
        member_late_publish(NESTED_COVARIANCE_LATE_KEY, nested_covariance_v1)
    return member_host_new_named(index, keys, values)


def _caller_values(mut record: MemberSchemaRecord, keys: List[String], values: List[SchemaValue]):
    """The record's ESTIMATOR / ESTIMATOR_LIST values set back to the caller's own (lane wire6; `_named_state`): the
    member was given clones. One key scan per nested value, once per construction."""
    for k in range(len(keys)):  # small-loop(the given values)
        if ((values[k].kind != SCHEMA_VALUE_ESTIMATOR and values[k].kind != SCHEMA_VALUE_ESTIMATOR_LIST)
                or len(values[k].handles) == 0):
            continue
        for j in range(len(record.keys)):  # small-loop(the record's named values)
            if record.keys[j] == keys[k]:
                record.values[j] = values[k].copy()
                break


def member_host_caller_handles(record: MemberSchemaRecord) -> List[Int]:
    """The CALLER's nested estimator handles a conformal class's / explainer's record names (lane wire6), which its
    state holds (core/member_state_ops.mojo `member_state_hold_callers`). Empty for every other family. Once per
    construction or set_params of such a state."""
    var out = List[Int]()
    for k in range(len(record.values)):  # small-loop(the record's named values)
        if (record.values[k].kind != SCHEMA_VALUE_ESTIMATOR
                and record.values[k].kind != SCHEMA_VALUE_ESTIMATOR_LIST):
            continue
        for h in range(len(record.values[k].handles)):  # small-loop(one value's nested states: one, or three)
            if record.values[k].handles[h] > 0:
                out.append(Int(record.values[k].handles[h]))
    return out^


def _nested_clones(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                   mut clones: List[Int]) raises -> List[SchemaValue]:
    """The values with each nested ESTIMATOR handle replaced by its CLONE's (lane misc-a W-META-1): a param marked
    prefit (C53 "prefit", or an explainer's model) a fitted clone (core/meta_admit_result.mojo `meta_fitted_clone`: the
    blocks copied once), any other an unfitted one made by name from the nested record's values (a leaf estimator's
    construction: `member_host_new_named`, then the one mint). The clones' handles are appended to `clones` (the caller
    frees them on a refusal; the member owns them after). Once per construction; one compare per value otherwise."""
    var out = values.copy()
    for k in range(len(values)):  # small-loop(the given values)
        if ((values[k].kind != SCHEMA_VALUE_ESTIMATOR and values[k].kind != SCHEMA_VALUE_ESTIMATOR_LIST)
                or len(values[k].handles) == 0):
            continue
        if values[k].kind == SCHEMA_VALUE_ESTIMATOR_LIST and e.family != MEMBER_FAMILY_CONFORMAL:
            continue  # misc-a2 W-META-LIST: only the conformal list ([lower, upper, median]) is cloned here
        var marked = e.family == MEMBER_FAMILY_EXPLAIN
        for j in range(len(e.params)):  # small-loop(the estimator's parameters)
            if e.params[j].name == keys[k] and (e.params[j].est_prefit or e.params[j].est_fitted == SCHEMA_FITTED_PREFIT):
                marked = True
        for h in range(len(values[k].handles)):  # small-loop(the nested states of one value: one, or three)
            # lane wire6: the caller's estimator a conformal class / explainer HOLDS may have been freed by its C caller
            # (its free deferred): a set_params or clone of the holder still copies it
            var src = member_state_find_held(Int(values[k].handles[h]))
            if not src[].record.named():
                raise Error("ValueError: mojolearn core C API: " + e.name + "." + keys[k] + " names a state made by "
                    + "mojolearn_member_new; make it by name")
            # misc-a2 W-META-2 (lane integ2): a conformal class's copy is FITTED when its source is (prefit=True
            # reads it as it is; prefit=False fits a copy again at fit), else made by name unfitted
            var prefit = src[].record.fitted if e.family == MEMBER_FAMILY_CONFORMAL else marked
            var handle: Int
            if prefit:
                try:
                    # (lane w62a-audit: the source's fitted shape, kept by a META copy: it answers n_features_in_)
                    handle = seam_meta_fitted_clone(src[].record.index, src[].record.keys, src[].record.values, src[].plan,
                                               src[].state, src[].record.labels, src[].record.fitted_shape,
                                               src[].record.y_dtype)
                except error:
                    if e.family != MEMBER_FAMILY_EXPLAIN or e.kind > 2:
                        raise error^
                    # misc-a2 W-META-3 (lane integ2): a model CONSTRUCTED fitted (ImportedTreeModel, a forest's
                    # from_arrays: predict_only) has no blocks to copy: its copy is a new load of the same model, by name
                    # from its record (fitted by its construction). The two leaf constructions are called directly:
                    # `member_host_named_state` would recurse into this function (AGENTS.md part 6: no mutual recursion)
                    var model_index = src[].record.index
                    var model_keys = src[].record.keys.copy()
                    var model_values = src[].record.values.copy()
                    ref model_e = schema_estimator_ref(model_index)[]
                    var again: MemberNamed
                    if host_forest_serves(model_e):
                        again = seam_host_forest_new_named(model_index, model_e, model_keys, model_values)
                    else:
                        again = member_host_new_named(model_index, model_keys, model_values)
                    var kept = MemberSchemaRecord()
                    swap(kept, again.record)
                    handle = member_state_mint_or_free(again.plan, again.state, kept^)
            else:
                # WIRING fix-trees-meta W4, corrected (audit verify-parts, 2026-12-09; 3 causal lanes: "LogisticRegression
                # PropensityModel is made by name through the C library's construction of a causal estimator ... it has
                # no state made from raw words"): the copy of a CAUSAL nested model (a propensity model given to IPW / DR /
                # an X-learner) is made through its admission (`member_host_meta_new_named`: meta_admit_causal mints its
                # settings), as the caller's own was; the leaf construction left its store word 0 and its NEW refused. The
                # W4 text put the fix in the verify's makes, which already make by name. One compare per copy
                ref src_e = schema_estimator_ref(src[].record.index)[]
                var made = (member_host_meta_new_named(src[].record.index, src_e, src[].record.keys, src[].record.values)
                            if src_e.family == MEMBER_FAMILY_CAUSAL or src_e.family == MEMBER_FAMILY_ENSEMBLE
                            # (lane w1061: a meta-estimator given as a DRLearner's final model or featurizer, likewise)
                            else member_host_new_named(src[].record.index, src[].record.keys, src[].record.values))
                var record = MemberSchemaRecord()
                swap(record, made.record)
                if len(src[].record.kept_arrays) > 0:
                    record.keep_arrays_of(src[].record)  # lane wire-core3: a keep:false copied array, one reference more
                handle = member_state_mint_or_free(made.plan, made.state, record^)
            clones.append(handle)
            out[k].handles[h] = Int64(handle)
            if h == 0:
                out[k].integer = Int64(handle)
    return out^


def member_host_nested_clones(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                              mut clones: List[Int]) raises -> List[SchemaValue]:
    """`_nested_clones` for the owner of the state table's construction (core/member_state_ops.mojo: a CAUSAL state's
    own copies of its nested models, lane wire-core2). Once per such construction."""
    return _nested_clones(e, keys, values, clones)


def _free_clone(handle: Int):
    """A clone of a refused construction freed whole; never raises."""
    member_state_free_made(handle)


def _has_param(e: SchemaEstimator, name: String) -> Bool:
    """Whether `name` is one of `e`'s parameters. Once per set_params key."""
    for j in range(len(e.params)):  # small-loop(the estimator's parameters)
        if e.params[j].name == name:
            return True
    return False


def _sorted_param_names(e: SchemaEstimator) -> String:
    """Python's repr of sorted(get_params()) ("['a', 'b']"), for set_params' refusal only."""
    var names = List[String](capacity=len(e.params))
    for j in range(len(e.params)):  # small-loop(the estimator's parameters, once per refusal)
        var name = e.params[j].name.copy()
        var at = len(names)
        names.append(name.copy())
        while at > 0 and name < names[at - 1]:  # small-loop(insertion sort of a handful of names)
            names[at] = names[at - 1].copy()
            at -= 1
        names[at] = name^
    var text = String("[")
    for j in range(len(names)):  # small-loop(the sorted names)
        if j > 0:
            text += ", "
        text += "'" + names[j] + "'"
    return text + "]"


def member_host_set_params(mut plan: MemberPlan, mut state: Int, mut record: MemberSchemaRecord, keys: List[String],
                           values: List[SchemaValue]) raises:
    """scikit-learn's set_params of a state made by name (spec 3.3; the C entry's body, moved: decision (r)): the named
    values replace or join the state's own, and the state is made again from them (its construct-stage checks, its
    methods' availability and, for a meta-estimator, its admission); the owner's handle stays the same (`plan`, `state`
    and `record` are the owner's, replaced in place). A FITTED state keeps its fit, as scikit-learn's does: the fitted
    blocks are carried into the new state by the export-by-index / import walk (`member_host_carry_fit`; its labels and
    fitted shape with them); where the member refuses the carry (a member with no fitted-state import, or one whose
    import refuses the blocks under the new values: a WaveletPacket given another wavelet; lane w19-core gave MixedLM,
    GEE, MixedGLM, Harmony, the maps, the HMMs, UnobservedComponents and ProphetForecaster their import, so their fit
    now carries as every other member's), the state keeps its fit and the new values WAIT for the next fit (below; lane design-choices, decision 7:
    this sentence said "refused", which the wait of lane core-params replaced for every member alike). Refused
    in words: a nested `a__b` key (the meta-estimators' kind lanes), a GP kernel's set_params and a specification its
    holder copied (`member_host_set_params_refusal`). Another library's parameter names (a GBDT's CatBoost / XGBoost /
    LightGBM spellings) are mapped onto the class's first. The old member state is FREED here (its META plan store
    entry released). Once per set_params.
    LANE core-params (row 16, and row 35: R refused a grid in its own words) moved the rest of scikit-learn's set_params
    here from the Python adapter (_runtime.py:2809-3007, `set_params`, `_check_values`, `_send_params`,
    `_apply_pending`, `_replace_state`), so every adapter sends the keys as given:
      - `name__key` sets `key` on the nested estimator `name` (an ESTIMATOR parameter, or a NAMED MEMBER of a list
        parameter: VotingClassifier's estimators=[('lr', ...)] answers `lr__C`), any depth, as scikit-learn's does: the
        deepest state's set_params first, then each state above it made again from the same values, so its copy of the
        nested settings is the new one (a meta-estimator clones its nested states when it is made: header ABI 9);
      - a named member replaced whole (`lr=<a state>`, or 'drop' / 'passthrough');
      - a param_grid given whole (a TREE value: `member_host_grid_value`) replaces the grid; a `cv` given drops the
        explicit folds the state held;
      - a FITTED state whose fit cannot be carried into the new values keeps its fit (scikit-learn keeps the fitted
        attributes and predictions until the next fit): the new state is made NOW (every value checked in the core's
        words, the old state untouched on a refusal) and WAITS (`record.pending`, WIRING) until the next fit takes it
        (`member_host_apply_pending`, which says what a partial_fit before it does); get_params answers the waiting
        values.
    Every key is checked before any state changes: an unknown name is scikit-learn's ValueError."""
    if not record.named():
        raise Error("ValueError: mojolearn core C API: set_params reads the schema: the state was made by "
            + "mojolearn_member_new, not by name")
    if _settable_only(record, keys):
        # THE SETTABLE ATTRIBUTE (lane w4-core-owed): Python's attribute assignment on the live state, never a state
        # made again (a loaded model keeps its weights, an open stream reads the new value at its next read)
        _set_live(plan, state, record, keys, values)
        return
    if _placement_only(record, keys):
        # lane w520-d2a (item 3): `devices` and its shard widths pack nothing into the member (the drivers read them
        # from the record at each call): the record's values change in place, checked by the constructor's rules, and
        # the resolved `devices` with them, so an ALREADY fitted model predicts, transforms and scores over the new
        # devices at once. No state is made again and no fit is carried (it was the whole export / import walk per
        # set_params, and a member that refused the carry left the new devices WAITING for a refit)
        var placement_refusal = member_host_set_params_refusal(record)
        if placement_refusal.byte_length() > 0:
            raise Error(placement_refusal)
        _set_placement(record, keys, values)
        return
    var spec_refusal = member_host_set_params_refusal(record)
    if spec_refusal.byte_length() > 0:
        raise Error(spec_refusal)
    ref schema = schema_estimator_ref(record.index)[]
    var given_keys = keys.copy()
    var given_values = values.copy()
    # the other libraries' spellings onto the class's parameters, before the parameter check (nothing for a family
    # without such names)
    member_host_names(schema, given_keys, given_values)
    var base_keys = List[String]()
    var base_values = List[SchemaValue]()
    _newest_values(record, base_keys, base_values)
    var plain_keys = List[String]()
    var plain_values = List[SchemaValue]()
    var path_of = List[String]()     # a nested key's path (the names before its last "__")
    var leaf_of = List[String]()     # its leaf (the name after it)
    var nested_values = List[SchemaValue]()
    # audit w550-a7a: whether this is a FrozenEstimator, asked ONCE per set_params (its family and kind), not per key
    var frozen = schema.family == MEMBER_FAMILY_ENSEMBLE and schema.kind == META_FROZEN
    for i in range(len(given_keys)):  # small-loop(the given parameters, once per call)
        # scikit-learn's BaseEstimator.set_params: the name before "__" must be a parameter (or, _BaseComposition, a
        # named member of a list parameter), else its ValueError (the Python package's words,
        # bindings/mojolearn/tests/test_native_full_reset_params.py:97)
        var cut = given_keys[i].find("__")
        var head = String(given_keys[i][byte=0:cut]) if cut >= 0 else given_keys[i].copy()
        if (frozen and (cut >= 0 or not (head == "estimator" or head == "numeric_mode"
                                     or head == "device"))):
            # lane w550-a7: scikit-learn's FrozenEstimator.set_params refuses every key but `estimator` (fit has no
            # effect, so its inner estimator's parameters are not set through it; audit w550-a7a: a plain unknown key
            # too, in the same words; numeric_mode and device are this library's own); once per given key
            raise Error("ValueError: You cannot set parameters of the inner estimator in a frozen estimator since "
                + "calling `fit` has no effect. You can use `frozenestimator.estimator.set_params` to set parameters "
                + "of the inner estimator.")
        if not _has_param(schema, head) and _member_value(schema, base_keys, base_values, head) < 0:
            raise Error("ValueError: Invalid parameter '" + head + "' for estimator " + schema.name
                + ". Valid parameters are: " + _sorted_param_names(schema) + ".")
        if cut >= 0:
            var last = _last_cut(given_keys[i])
            path_of.append(String(given_keys[i][byte=0:last]))
            leaf_of.append(String(given_keys[i][byte=last + 2:]))
            nested_values.append(given_values[i].copy())
        else:
            plain_keys.append(given_keys[i].copy())
            plain_values.append(given_values[i].copy())
    # lane w64-r-setparams (R adapter, box job cpc1-0006, csmoke_a.cases2_core_params_nested_voting call 3: set_params
    # (lr__C=0.5) of a VotingClassifier refused "state <h> is not a live member state"): a nested key's state is the
    # one this state's values name, but a META's nested estimators are CLONES (capi/mojolearn_core.h THREADS: the
    # caller may free its handles once the construction returns), and a META made by a LOAD names the children the load
    # made and freed (core/member_meta_archive.mojo `_construct`; R copies a model by save / load before each
    # set_params). Each nested handle of the base values that is gone (freed, and no state holds it) is made again from
    # the copy this state's construction kept of it (`_freed_nested_made`, the set_params remake's rule, lane
    # w60-live-state), the nested keys are set on that state and it is sent again as the head (the remake reads it
    # through the admission, which clones it), then it is freed, as the remake frees the states it makes. CARE: only a
    # call that names a nested key pays it: one table read per nested handle of the base values, a state made only for
    # a gone one; once per set_params, never per fit
    var remade = List[Int]()
    if len(path_of) > 0:
        var swapped = _freed_nested_made(record, base_keys, base_values, remade)
        if len(remade) > 0:
            base_values = swapped^
    try:
        # the nested settings first, deepest state first (scikit-learn's order: `d[head].set_params(**sub)`, then the
        # parameter sent again), grouped by path so a nested state takes all its keys in one set_params
        var done = List[Bool](length=len(path_of), fill=False)
        for i in range(len(path_of)):  # small-loop(the nested keys, once per call)
            if done[i]:
                continue
            var leaf_keys = List[String]()
            var leaf_values = List[SchemaValue]()
            for j in range(i, len(path_of)):  # small-loop(the nested keys of the same path)
                if not done[j] and path_of[j] == path_of[i]:
                    done[j] = True
                    leaf_keys.append(leaf_of[j].copy())
                    leaf_values.append(nested_values[j].copy())
            var head = _set_nested(schema, base_keys, base_values, path_of[i], leaf_keys, leaf_values)
            # the head sent again with its (unchanged) handle, so this state's copy of it is made again; a value given
            # for the head itself wins (scikit-learn: plain.setdefault(head, ...))
            var param = head.copy()
            var member = _member_value(schema, base_keys, base_values, head)
            if not _has_param(schema, head) and member >= 0:
                param = base_keys[member].copy()
            if _at(plain_keys, param) < 0:
                plain_keys.append(param.copy())
                plain_values.append(_value_of(schema, base_keys, base_values, param))
        _set_plain(plan, state, record, plain_keys, plain_values)
    except error:
        _free_kept_made(remade)
        raise error^
    _free_kept_made(remade)  # read by the remake's admission: the new state holds its clones


def _settable_only(record: MemberSchemaRecord, keys: List[String]) raises -> Bool:
    """Every given key names a param its schema marks settable (SchemaParam.settable) with an attribute of the same
    name: set_params is then THE SETTABLE ATTRIBUTE's live set (`_set_live`). One scan of the class's params per
    set_params; a class with no settable param answers False at its first key."""
    if len(keys) == 0:
        return False
    ref e = schema_estimator_ref(_live_class(record))[]
    for k in range(len(keys)):  # small-loop(the given keys, once per set_params)
        var found = False
        for j in range(len(e.params)):  # small-loop(the class's params)
            if e.params[j].name == keys[k]:
                found = e.params[j].settable and _attribute_at(e, keys[k]) >= 0
                break
        if not found:
            return False
    return True


def _placement_key(name: String) -> Bool:
    """`devices` and the shard widths the multi-device drivers read beside it (parallel/parallel_devices_shard.mojo;
    lane w540-p4: the k-NN estimators' reference_rows_per_shard, parallel/parallel_devices_kept.mojo, whose blocks are
    keyed by their rows, so a new width places new blocks at the next call)."""
    return (name == "devices" or name == "trees_per_shard" or name == "columns_per_shard" or name == "rows_per_shard"
            or name == "series_per_shard" or name == "reference_rows_per_shard")


def _placement_only(record: MemberSchemaRecord, keys: List[String]) raises -> Bool:
    """Every given key is `devices` or a shard width of a class with the drivers' `devices` (core/member_devices.mojo
    `member_devices_class`), each a param of the class that packs nothing: set_params is then `_set_placement`. Lane
    w520-d2a. A few compares for any other set_params (its first key is not one of the five names)."""
    if len(keys) == 0 or not record.named():
        return False
    for k in range(len(keys)):  # small-loop(the given keys, once per set_params)
        if not _placement_key(keys[k]):
            return False
    if not member_devices_class(record.index):
        return False
    ref e = schema_estimator_ref(record.index)[]
    for k in range(len(keys)):  # small-loop(the given keys, once per set_params)
        var found = False
        for j in range(len(e.params)):  # small-loop(the class's params)
            if e.params[j].name == keys[k]:
                found = e.params[j].pack == SCHEMA_PACK_NONE
                break
        if not found:
            return False
    return True


def _placed_values(record: MemberSchemaRecord, keys: List[String], values: List[SchemaValue],
                   mut merged_keys: List[String], mut merged_values: List[SchemaValue]):
    """The record's named values with the given ones replacing or joining them."""
    merged_keys = record.keys.copy()
    merged_values = record.values.copy()
    for k in range(len(keys)):  # small-loop(the given keys, once per set_params)
        var at = _at(merged_keys, keys[k])
        if at >= 0:
            merged_values[at] = values[k].copy()
        else:
            merged_keys.append(keys[k].copy())
            merged_values.append(values[k].copy())


def _set_placement(mut record: MemberSchemaRecord, keys: List[String], values: List[SchemaValue]) raises:
    """set_params of `devices` and the shard widths (lane w520-d2a, item 3; `_placement_only`): the merged values checked
    by the class's constructor rules (core/member_schema.mojo `schema_check_stage`, the construct stage: a bad device
    list is refused in its words and nothing changes), then written into the record in place and `devices` resolved
    again (core/member_devices.mojo), so the next call of a FITTED state already runs over the new devices: its fit and
    its fitted device twins stay as built (twins are keyed by device: core/par_twin_cache.mojo). A replacement WAITING
    for the next fit takes the same values, so the refit keeps them. A fitted state names the keys for its blob's own
    tail (`MemberSchemaRecord.set_keys`), as `_set_plain` does. Once per set_params."""
    var merged_keys = List[String]()
    var merged_values = List[SchemaValue]()
    _placed_values(record, keys, values, merged_keys, merged_values)
    schema_check_on(schema_estimator_ref(record.index)[], merged_keys, merged_values, SCHEMA_STAGE_CONSTRUCT, True)
    if record.pending != 0:
        var waiting = member_state_find(record.pending)
        var waiting_keys = List[String]()
        var waiting_values = List[SchemaValue]()
        _placed_values(waiting[].record, keys, values, waiting_keys, waiting_values)
        swap(waiting[].record.keys, waiting_keys)
        swap(waiting[].record.values, waiting_values)
        member_devices_resolve(waiting[].record)
    swap(record.keys, merged_keys)
    swap(record.values, merged_values)
    member_devices_resolve(record)
    if record.fitted:
        for i in range(len(keys)):  # small-loop(the given parameters, once per call)
            if _at(record.set_keys, keys[i]) < 0:
                record.set_keys.append(keys[i].copy())


def _live_class(record: MemberSchemaRecord) raises -> Int:
    """The class whose params and attributes the live set reads: the class a named constructor makes (CausalLM.load
    makes a CausalLM), else the record's own."""
    var made = schema_estimator_ref(record.index)[].constructs
    return made if made >= 0 else record.index


def _attribute_at(e: SchemaEstimator, name: String) -> Int:
    for i in range(len(e.attributes)):  # small-loop(the class's attributes)
        if e.attributes[i].name == name:
            return i
    return -1


def _set_live(plan: MemberPlan, state: Int, mut record: MemberSchemaRecord, keys: List[String],
              values: List[SchemaValue]) raises:
    """THE SETTABLE ATTRIBUTE (lane w4-core-owed; parity_c transformer state rows, parity_c lm test_failed_read): each
    given value written into the LIVE state through the block its attribute reads: the block exported (a view of the
    state's own words), copied, the value written at the attribute's place (an integer: int64 bits in an int64 block,
    else a float64 word), imported back with MEMBER_IMPORT_SET, one import per block (so the member checks the keys of
    one block together, in its own words, and changes nothing on a refusal); a None value sends an attribute with a block
    of its own no words (CausalLM.max_positions = None). Then the record's named values say the new ones (get_params).
    Values other than an integer (or None for an attribute with a block of its own) are refused in the param's kind
    words. Keys over two blocks: a block refused after an earlier block was set puts the earlier block's exported words
    back (one more import each), so a refusal leaves the whole state as it was. Once per set_params; a handful of
    words."""
    ref e = schema_estimator_ref(_live_class(record))[]
    var done = List[Bool](length=len(keys), fill=False)
    for k in range(len(keys)):  # small-loop(the given keys: the values' kinds first, before any state changes)
        var v = values[k].kind
        # w7-audit: None only for an attribute with a block of its own (its value is the block's absence); a SCALARS
        # word has no None (TransformerState.batch_size = None kept the old word and the record said None)
        var none_ok = v == SCHEMA_VALUE_NONE and e.attributes[_attribute_at(e, keys[k])].block != MEMBER_BLOCK_SCALARS
        if v != SCHEMA_VALUE_INT and not none_ok and not (
                v == SCHEMA_VALUE_FLOAT and abs(values[k].number) < 9.0e15
                and values[k].number == Float64(Int(values[k].number))):
            raise Error("TypeError: " + e.name + "." + keys[k] + " must be an integer")
    # w7-audit: the blocks already set and their words before the set (a later block's refusal puts them back)
    var set_blocks = List[Int]()
    var set_words = List[List[UInt64]]()
    var set_dtypes = List[Int]()
    for k in range(len(keys)):  # driver-loop: over the given keys (one import per attribute block)
        if done[k]:
            continue
        ref first = e.attributes[_attribute_at(e, keys[k])]
        var block = first.block
        var got = MemberCall(plan.route, state)
        got.block = block
        _ = member_call(plan.member, MEMBER_OP_EXPORT, got)
        var dtype = got.dst.dtype & 255
        var count = got.dst.rows * got.dst.cols if got.dst.data != 0 else 0
        var words = List[UInt64](length=count, fill=0)
        var src = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=got.dst.data)
        for i in range(count):  # small-loop(the block's words: a scalars block or one value)
            words[i] = src[unsafe_offset=i]
        var before = words.copy()
        var before_dtype = dtype
        var none = False
        for j in range(k, len(keys)):  # small-loop(the given keys of this block)
            ref attr = e.attributes[_attribute_at(e, keys[j])]
            if attr.block != block:
                continue
            done[j] = True
            if values[j].kind == SCHEMA_VALUE_NONE:
                none = True
                continue
            var whole = values[j].integer if values[j].kind == SCHEMA_VALUE_INT else Int64(Int(values[j].number))
            while len(words) <= attr.index:  # small-loop(a block of its own given no words: one value)
                words.append(0)
            if dtype == MEMBER_I64 or (count == 0 and attr.dtype == MEMBER_I64):
                words[attr.index] = bitcast[DType.uint64](whole)
                dtype = MEMBER_I64
            else:
                words[attr.index] = bitcast[DType.uint64](Float64(whole))
                dtype = MEMBER_F64
        try:
            _set_block(plan, state, block, words, dtype, none)
        except error:
            for b in range(len(set_blocks) - 1, -1, -1):  # small-loop(the blocks already set, last first)
                _set_block(plan, state, set_blocks[b], set_words[b], set_dtypes[b], len(set_words[b]) == 0)
            raise error^
        set_blocks.append(block)
        set_words.append(before^)
        set_dtypes.append(before_dtype)
    for k in range(len(keys)):  # small-loop(the given keys: the record's named values)
        var at = -1
        for i in range(len(record.keys)):  # small-loop(the state's named values)
            if record.keys[i] == keys[k]:
                at = i
        if at >= 0:
            record.values[at] = values[k].copy()
        else:
            record.keys.append(keys[k].copy())
            record.values.append(values[k].copy())


def _set_block(plan: MemberPlan, state: Int, block: Int, words: List[UInt64], dtype: Int, none: Bool) raises:
    """One MEMBER_IMPORT_SET of `block` (`_set_live`): its words, or none (an attribute with a block of its own set to
    None)."""
    var into = MemberCall(plan.route, state)
    into.block = block
    into.flags = MEMBER_IMPORT_SET
    if not none:
        into.x = MemberMatrix(Int(words.unsafe_ptr()), 1, len(words), dtype)
    _ = member_call(plan.member, MEMBER_OP_IMPORT, into)
    _ = len(words)  # read by the IMPORT through `into.x`


def _last_cut(key: String) -> Int:
    """The byte offset of the LAST "__" of `key` (a path's end). Once per nested key."""
    var at = key.find("__")
    var last = at
    while at >= 0:  # small-loop(the "__" of one key: its depth)
        last = at
        at = key.find("__", at + 2)
    return last


def _at(keys: List[String], key: String) -> Int:
    for k in range(len(keys)):  # small-loop(the given parameters)
        if keys[k] == key:
            return k
    return -1


def _newest_values(record: MemberSchemaRecord, mut keys: List[String], mut values: List[SchemaValue]) raises:
    """The state's newest named values: a waiting replacement's (set_params on a fit it could not carry), else its own.
    Copied once per set_params (the merge below copied them before)."""
    if record.pending != 0:
        var waiting = member_state_find(record.pending)
        keys = waiting[].record.keys.copy()
        values = waiting[].record.values.copy()
    else:
        keys = record.keys.copy()
        values = record.values.copy()


def _value_of(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], name: String) -> SchemaValue:
    """A parameter's value among named values (given), else its default."""
    var at = _at(keys, name)
    if at >= 0:
        return values[at].copy()
    for j in range(len(e.params)):  # small-loop(the estimator's parameters)
        if e.params[j].name == name:
            return e.params[j].default_value.copy()
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _member_value(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], name: String) -> Int:
    """The index (in `values`) of the list parameter whose NAMED MEMBER is `name` (scikit-learn's _BaseComposition:
    a list of (name, estimator) pairs, the first list naming it), -1 none. A list with no estimator in it is no list of
    members (the Python adapter's `_list_members`). One pass over the given values."""
    for k in range(len(values)):  # small-loop(the state's named values)
        if values[k].kind != SCHEMA_VALUE_ESTIMATOR_LIST or len(values[k].keys) == 0:
            continue
        var any_estimator = False
        for p in range(len(values[k].handles)):  # small-loop(the members of one list)
            if values[k].handles[p] > 0:
                any_estimator = True
        if not any_estimator:
            continue
        for p in range(len(values[k].keys)):  # small-loop(the members of one list)
            if values[k].keys[p] == name:
                return k
    return -1


def _member_position(value: SchemaValue, name: String) -> Int:
    for p in range(len(value.keys)):  # small-loop(the members of one list)
        if value.keys[p] == name:
            return p
    return -1


def _nested_handle(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], head: String,
                   key: String) raises -> Int:
    """The state handle `head` names among a state's values: an ESTIMATOR parameter's, or a named member's. Python's
    words when it names none: the AttributeError of `d[head].set_params` on a value that is no estimator."""
    if _has_param(e, head):
        var v = _value_of(e, keys, values, head)
        if v.kind == SCHEMA_VALUE_ESTIMATOR and len(v.handles) > 0 and v.handles[0] > 0:
            return Int(v.handles[0])
        raise Error("AttributeError: '" + _python_type(v) + "' object has no attribute 'set_params' (" + key + ")")
    var member = _member_value(e, keys, values, head)
    if member >= 0:
        var p = _member_position(values[member], head)
        if values[member].handles[p] > 0:
            return Int(values[member].handles[p])
        raise Error("AttributeError: 'str' object has no attribute 'set_params' (" + key + ")")
    raise Error("ValueError: Invalid parameter '" + head + "' for estimator " + e.name + ". Valid parameters are: "
        + _sorted_param_names(e) + ".")


def _python_type(v: SchemaValue) -> String:
    if v.kind == SCHEMA_VALUE_NONE:
        return String("NoneType")
    if v.kind == SCHEMA_VALUE_INT:
        return String("int")
    if v.kind == SCHEMA_VALUE_FLOAT:
        return String("float")
    if v.kind == SCHEMA_VALUE_BOOL:
        return String("bool")
    if v.kind == SCHEMA_VALUE_TEXT:
        return String("str")
    return String("object")


def _set_nested(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], path: String,
                leaf_keys: List[String], leaf_values: List[SchemaValue]) raises -> String:
    """set_params(**{path + "__" + leaf: value}) on the state the path names (row 16): the path walked from this state
    through each nested state's values (no recursion: one state after the other), the leaves set on the deepest
    (`_set_plain`), then each state between it and this one set again with its own (unchanged) nested handle, so it
    copies the new settings (a META clones at admission). Answers the path's first name (this state's parameter or
    member to send again). A freed nested state is refused in the state table's words. Once per nested path."""
    var heads = List[String]()
    var rest = path.copy()
    while True:  # small-loop(the depth of one path)
        var cut = rest.find("__")
        if cut < 0:
            heads.append(rest.copy())
            break
        heads.append(String(rest[byte=0:cut]))
        var tail = String(rest[byte=cut + 2:])
        rest = tail^
    var handles = List[Int]()
    handles.append(_nested_handle(e, keys, values, heads[0], path + "__" + leaf_keys[0]))
    for d in range(1, len(heads)):  # small-loop(the depth of one path)
        var entry = _newest_entry(handles[d - 1])
        ref inner = schema_estimator_ref(entry[].record.index)[]
        var inner_keys = entry[].record.keys.copy()
        var inner_values = entry[].record.values.copy()
        handles.append(_nested_handle(inner, inner_keys, inner_values, heads[d], path + "__" + leaf_keys[0]))
    # the leaves on the deepest state, with its own set_params' checks first (made by name, a specification's
    # refusal, the other libraries' spellings)
    var deepest = member_state_find_held(handles[len(handles) - 1])  # lane wire6: a held caller's state too
    if not deepest[].record.named():
        raise Error("ValueError: mojolearn core C API: set_params reads the schema: the nested state " + path
            + " was made by mojolearn_member_new, not by name")
    # lane w773: a specification its loaded holder alone owns is marked as copied by it (`lent_to`), which refuses the
    # specification's own set_params; set THROUGH that holder it is served, for the holder takes the parameter again
    # below. One a clone shares was copied for this holder first (core/member_state_ops.mojo `member_state_own_written`).
    # Three compares per nested path; the mark is back after the set, whose remade record has none. Lane w776: one that
    # several loaded states name is served through each, for all of them take the parameter again
    # (core/member_state_ops.mojo `member_state_shared_written`)
    var lent = String("")
    if deepest[].free_pending and deepest[].shared:
        swap(lent, deepest[].record.lent_to)
    elif deepest[].free_pending and deepest[].holders == 1:
        var holder = String(e.name)
        if len(handles) > 1:
            holder = member_state_find_held(handles[len(handles) - 2])[].record.name.copy()
        if deepest[].record.lent_to == holder:
            swap(lent, deepest[].record.lent_to)
    try:
        var refusal = member_host_set_params_refusal(deepest[].record)
        if refusal.byte_length() > 0:
            raise Error(refusal)
        ref deepest_e = schema_estimator_ref(deepest[].record.index)[]
        var deep_keys = leaf_keys.copy()
        var deep_values = leaf_values.copy()
        member_host_names(deepest_e, deep_keys, deep_values)
        _set_plain(deepest[].plan, deepest[].state, deepest[].record, deep_keys, deep_values)
    finally:
        if lent.byte_length() > 0:
            swap(lent, deepest[].record.lent_to)
    # each state above it, from the deepest up (this state's own is its caller's plain set): its parameter that names
    # the state below sent again, its nested description read anew
    var d = len(heads) - 1
    while d >= 1:  # small-loop(the depth of one path)
        var above = member_state_find_held(handles[d - 1])
        ref above_e = schema_estimator_ref(above[].record.index)[]
        var above_keys = List[String]()
        var above_values = List[SchemaValue]()
        _newest_values(above[].record, above_keys, above_values)
        var param = heads[d].copy()
        var member = _member_value(above_e, above_keys, above_values, heads[d])
        if not _has_param(above_e, heads[d]) and member >= 0:
            param = above_keys[member].copy()
        var again_keys: List[String] = [param.copy()]
        var again_values: List[SchemaValue] = [_value_of(above_e, above_keys, above_values, param)]
        # lane w784: a specification its holder copied keeps that mark, as `member_host_send_again` keeps it: the remade
        # record of a kernel between two others had none, and its own set_params was served from then on
        var above_lent = above[].record.lent_to.copy()
        _set_plain(above[].plan, above[].state, above[].record, again_keys, again_values)
        above[].record.lent_to = above_lent^
        d -= 1
    return heads[0].copy()


def member_host_send_again(mut plan: MemberPlan, mut state: Int, mut record: MemberSchemaRecord, child: Int) raises:
    """The state's parameters that name nested state `child` set again, unchanged, so the state copies its new settings
    (lane w776: `child` was written through another state that names it; a clone names a copy of its own). A
    specification keeps the mark of the holder that copied it (`lent_to`). One kind compare per named value; once per
    holder of a written shared state."""
    var held_keys = List[String]()
    var held_values = List[SchemaValue]()
    _newest_values(record, held_keys, held_values)
    var keys = List[String]()
    var values = List[SchemaValue]()
    for k in range(len(held_values)):  # small-loop(the state's named values)
        if held_values[k].kind != SCHEMA_VALUE_ESTIMATOR and held_values[k].kind != SCHEMA_VALUE_ESTIMATOR_LIST:
            continue
        for j in range(len(held_values[k].handles)):  # small-loop(one value's nested states)
            if Int(held_values[k].handles[j]) == child:
                keys.append(held_keys[k].copy())
                values.append(held_values[k].copy())
                break
    if len(keys) == 0:
        return
    var lent = String("")
    swap(lent, record.lent_to)
    try:
        _set_plain(plan, state, record, keys, values)
    finally:
        if lent.byte_length() > 0:
            swap(lent, record.lent_to)


def member_host_nested_param(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                             key: String) -> Tuple[Int, Int]:
    """(2026-12-16) The (estimator index, param index) a nested key "a__b__leaf" names, the path walked through each
    nested state's values as `_set_nested` walks it, so a caller of another index base has the leaf's "positions" mark
    read where it is set (capi set_params and a search's grid). (-1, -1) for a key with no "__", a step that names no
    state, a state made without a name, or a leaf the schema does not have: the set itself refuses those in its own
    words. Once per nested key of a call given a base; nothing for a 0-based caller."""
    var cut = _last_cut(key)
    if cut < 0:
        return (-1, -1)
    var path = String(key[byte=0:cut])
    var leaf = String(key[byte=cut + 2:])
    try:
        var heads = List[String]()
        var rest = path.copy()
        while True:  # small-loop(the depth of one path)
            var at = rest.find("__")
            if at < 0:
                heads.append(rest.copy())
                break
            heads.append(String(rest[byte=0:at]))
            var tail = String(rest[byte=at + 2:])
            rest = tail^
        var handle = _nested_handle(e, keys, values, heads[0], key)
        for d in range(1, len(heads)):  # small-loop(the depth of one path)
            var entry = _newest_entry(handle)
            ref inner = schema_estimator_ref(entry[].record.index)[]
            var inner_keys = entry[].record.keys.copy()
            var inner_values = entry[].record.values.copy()
            handle = _nested_handle(inner, inner_keys, inner_values, heads[d], key)
        var deepest = _newest_entry(handle)
        if not deepest[].record.named():
            return (-1, -1)
        var j = schema_param_of(schema_estimator_ref(deepest[].record.index)[], leaf)  # (its own name or an alias)
        if j >= 0:
            return (deepest[].record.index, j)
    except:
        pass
    return (-1, -1)


def _newest_entry(handle: Int) raises -> MemberStatePtr:
    """The table entry of `handle`, or of the replacement waiting on it (its newest values). Once per path step. Lane
    wire6: a nested state held by its holder after its C caller freed it (a conformal class's estimator) answers too."""
    var entry = member_state_find_held(handle)
    if entry[].record.pending != 0:
        return member_state_find(entry[].record.pending)
    return entry


def _refreshed(value: SchemaValue, base_keys: List[String], base_values: List[SchemaValue], key: String) -> SchemaValue:
    """An ESTIMATOR / ESTIMATOR_LIST value with each nested description read anew (a nested state's set_params changed
    it); any other value as it is. Once per value sent again. Lane rt2 (smoke_wire6.h:116): a handle the state's own
    record already names under `key` (`base_keys` / `base_values`) resolves through `tree_nested_of_held`, so a
    conformal class's estimator its C caller freed (the free deferred while the class holds it) is still the value
    `estimator__x` sends again; was `tree_nested_of` for every handle, which refused that held state "names state
    <h>, which is not a live estimator state". A handle given anew keeps the strict rule."""
    if value.kind != SCHEMA_VALUE_ESTIMATOR and value.kind != SCHEMA_VALUE_ESTIMATOR_LIST:
        return value.copy()
    var kept = _at(base_keys, key)
    var out = value.copy()
    out.nested = List[SchemaNested]()
    for p in range(len(value.handles)):  # small-loop(the nested states of one value)
        var own = False
        if kept >= 0 and value.handles[p] > 0:
            for q in range(len(base_values[kept].handles)):  # small-loop(the nested states the record names: 1 to 3)
                if base_values[kept].handles[q] == value.handles[p]:
                    own = True
                    break
        var nested = tree_nested_of_held(value.handles[p]) if own else tree_nested_of(value.handles[p])
        if value.handles[p] <= 0:
            nested.handle = value.handles[p]
        out.nested.append(nested^)
    return out^


def _schedule_place(plan: MemberPlan, state: Int, name: String) raises -> List[Float64]:
    """The saved part of a schedule state (training/schedule_member.mojo THE PLACE), copied. Once per set_params of a
    schedule."""
    var ask = MemberCall(plan.route, state)
    ask.block = MEMBER_BLOCK_SAVED
    _ = member_call(plan.member, MEMBER_OP_EXPORT, ask)
    return walk_take_f64(ask.dst, name, "words")


def _schedule_place_set(plan: MemberPlan, state: Int, place: List[Float64]) raises:
    """`_schedule_place`'s words into the schedule a set_params made, which keeps its own settings."""
    var into = MemberCall(plan.route, state)
    into.block = MEMBER_BLOCK_SAVED
    into.flags = MEMBER_IMPORT_SET | MEMBER_IMPORT_DONE
    into.x = walk_row_f64(place)
    _ = member_call(plan.member, MEMBER_OP_IMPORT, into)
    _ = len(place)  # read by the IMPORT through `into.x`


def _adopt_again(mut made: MemberNamed, keys: List[String], values: List[SchemaValue]) raises -> Bool:
    """THE ADOPTION for the META state a set_params made (lane w931): the estimators its class adopts
    (`member_host_adopts`), read from the states the merged values name (held, so live after the caller freed them).
    A state no longer in the table adopts nothing (False). Once per set_params of a meta-estimator."""
    ref e = schema_estimator_ref(made.record.index)[]
    if e.kind == META_FROZEN or not member_host_adopts(e, keys, values):
        return False
    for k in range(len(values)):  # small-loop(the merged values)
        for h in range(len(values[k].handles)):  # small-loop(one value's nested states)
            if Int(values[k].handles[h]) > 0:
                try:
                    _ = member_state_find_held(Int(values[k].handles[h]))
                except:
                    return False
    return member_host_adopt_fitted(made.plan, made.state, made.record, keys, values, False)


def _other_estimators(record: MemberSchemaRecord, keys: List[String], values: List[SchemaValue]) -> Bool:
    """Whether the merged values name another state than `record` does under `estimator` or `estimators` (lane w931).
    Once per set_params of a meta-estimator that adopted nothing."""
    for k in range(len(keys)):  # small-loop(the merged values)
        if keys[k] != "estimator" and keys[k] != "estimators":
            continue
        var at = _at(record.keys, keys[k])
        if at < 0 or len(record.values[at].handles) != len(values[k].handles):
            return True
        for h in range(len(values[k].handles)):  # small-loop(one value's nested states)
            if record.values[at].handles[h] != values[k].handles[h]:
                return True
    return False


def _other_classes(old: MemberSchemaRecord, new: MemberSchemaRecord) -> Bool:
    """Whether two records of one meta-estimator nest estimators of different classes, or another number of them. Once per
    set_params of a fitted one: a compare a nested estimator."""
    if len(old.nested_index) != len(new.nested_index):
        return True
    for u in range(len(old.nested_index)):  # small-loop(the nested estimators)
        if old.nested_index[u] != new.nested_index[u]:
            return True
    return False


def _names_model(keys: List[String]) -> Bool:
    """Whether a set_params of a causal learner names one of its models. Once per set_params of a fitted one."""
    for k in range(len(keys)):  # small-loop(the given parameters)
        if (keys[k] == "models" or keys[k] == "cate_models" or keys[k] == "overall_model" or keys[k] == "propensity_model"
                or keys[k] == "model_propensity" or keys[k] == "model_regression" or keys[k] == "model_final"
                or keys[k] == "featurizer"):
            return True
    return False


def _set_plain(mut plan: MemberPlan, mut state: Int, mut record: MemberSchemaRecord, keys: List[String],
               values: List[SchemaValue]) raises:
    """set_params of one state with keys that name its own parameters or its list members (no `__`): the body of
    `member_host_set_params` before lane core-params, with the member replacement, the structured values, the whole
    grid, the dropped folds and the WAITING replacement added. Once per state a set_params changes."""
    if len(keys) == 0:
        return
    ref schema = schema_estimator_ref(record.index)[]
    var base_keys = List[String]()
    var base_values = List[SchemaValue]()
    _newest_values(record, base_keys, base_values)
    var given_keys = List[String]()
    var given_values = List[SchemaValue]()
    for i in range(len(keys)):  # small-loop(the given parameters, once per call)
        if _has_param(schema, keys[i]):
            var at = _at(given_keys, keys[i])
            if at >= 0:
                given_values[at] = _refreshed(values[i], base_keys, base_values, keys[i])
            else:
                given_keys.append(keys[i].copy())
                given_values.append(_refreshed(values[i], base_keys, base_values, keys[i]))
            continue
        # a named member replaced whole (scikit-learn's set_params(lr=LogisticRegression(C=2)), or 'drop')
        var member = _member_value(schema, base_keys, base_values, keys[i])
        if member < 0:
            raise Error("ValueError: Invalid parameter '" + keys[i] + "' for estimator " + schema.name
                + ". Valid parameters are: " + _sorted_param_names(schema) + ".")
        var param = base_keys[member].copy()
        var at = _at(given_keys, param)
        if at < 0:
            given_keys.append(param.copy())
            given_values.append(_refreshed(base_values[member], base_keys, base_values, param))
            at = len(given_keys) - 1
        var p = _member_position(given_values[at], keys[i])
        if p < 0:
            raise Error("ValueError: Invalid parameter '" + keys[i] + "' for estimator " + schema.name
                + ". Valid parameters are: " + _sorted_param_names(schema) + ".")
        var word: Int64
        if values[i].kind == SCHEMA_VALUE_ESTIMATOR and len(values[i].handles) > 0:
            word = values[i].handles[0]
        elif values[i].kind == SCHEMA_VALUE_TEXT and values[i].text == "drop":
            word = Int64(SCHEMA_HANDLE_DROP)
        elif values[i].kind == SCHEMA_VALUE_TEXT and values[i].text == "passthrough":
            word = Int64(SCHEMA_HANDLE_PASSTHROUGH)
        else:
            raise Error("ValueError: mojolearn core C API: " + keys[i] + " replaces a member of " + param + ": an "
                + "estimator state, 'drop' or 'passthrough'")
        given_values[at].handles[p] = word
        var nested = tree_nested_of(word)
        if word <= 0:
            nested.handle = word
        if p < len(given_values[at].nested):
            given_values[at].nested[p] = nested^
    # the structured values the core reads (row 11: JSON text), and a whole grid (row 18) taken out of them (lane
    # wire5-core CARE: only for an estimator with such a param, `tree_params`)
    var grid_keys = List[String]()
    var grid_values = List[SchemaValue]()
    if schema.tree_params:
        member_param_json_texts(schema, given_keys, given_values)
        _take_grids(schema, given_keys, given_values, grid_keys, grid_values)
    var cv_given = False
    for i in range(len(given_keys)):  # small-loop(the given parameters)
        for j in range(len(schema.params)):  # small-loop(the estimator's parameters)
            if schema.params[j].name == given_keys[i] and schema.params[j].reads == SCHEMA_CV:
                cv_given = True
    var fitted = True
    var classes = 0
    try:
        var shape = member_host_shape(plan, state, record.mask, record.kind, record.fitted_shape)
        classes = shape[2]
    except:
        fitted = False
    if schema.name == "ImportedTreeModel":
        # its construction read the whole model and it has no fit: nothing is carried (another model_file's counts refused
        # the carry, so the new model waited for a fit that never comes, or it took the old model's class labels)
        fitted = False
    # lane r8-core (smoke round 8, iterimp_save.conformal_set_params_keeps_its_held_estimator: predict_interval after
    # set_params refused "call conformalize first"): a conformal class's fit and conformalize are PREDICT-op methods
    # (core/schema/conformal.json), so the door's `_fit_steps` never keeps a fitted shape for it and the shape read
    # above always refused: the new state was made unfitted and its walk (estimator_, conformity scores, quantiles,
    # the conformalized word) was never carried. Its fit lives in the member, as the save rule already says
    # (core/member_meta_archive.mojo `_held_family`, `meta_archive_save`): its walk is always carried (an unfitted one
    # walks its empty words). One compare per set_params; nothing for any other family
    # (audit r8-core: named `held_walk`, not `held`, which the ENSEMBLE branch below declares as the META's state view)
    # The text vectorizers' fit lives in their member too (their fit is a query): a fitted CountVectorizer lost its
    # vocabulary at a set_params. The CARRY form and its release are the conformal classes' alone (`held_flags`)
    var held_walk = plan.family == MEMBER_FAMILY_CONFORMAL or plan.family == MEMBER_FAMILY_TEXT_FEATURES
    var held_flags = MEMBER_HELD_CARRY if plan.family == MEMBER_FAMILY_CONFORMAL else 0
    var merged_keys = base_keys^
    var merged_values = base_values^
    for i in range(len(given_keys)):  # small-loop(the given parameters, once per call)
        var at = -1
        for k in range(len(merged_keys)):  # small-loop(the state's named values)
            if merged_keys[k] == given_keys[i]:
                at = k
        if at >= 0:
            merged_values[at] = given_values[i].copy()
        else:
            merged_keys.append(given_keys[i].copy())
            merged_values.append(given_values[i].copy())
    # lane w800: a learning-rate schedule's place (its counters and its optimizer's rates), read before the new schedule is
    # made: making one writes epoch 0's rate into the optimizer. torch's `scheduler.gamma = x` is a plain attribute that
    # moves nothing. A set_params that names another optimizer is a new schedule over it. One family compare otherwise
    var place = List[Float64]()
    if plan.family == MEMBER_FAMILY_NN_SCHEDULE and _at(given_keys, String("optimizer")) < 0:
        place = _schedule_place(plan, state, record.name)
    var made = _made_with_grids(record, merged_keys, merged_values, grid_keys, grid_values)
    if len(place) > 0:
        try:
            _schedule_place_set(made.plan, made.state, place)
        except error:
            _free_made(made)
            raise error^
    # lane w520-d2a: the remade record's `devices` (its own, or its nested estimators': a Pipeline step's set by
    # `step__devices`) resolved once here, before it takes the owner's place; a refusal frees the new state and leaves
    # the caller's state as it was
    try:
        member_devices_resolve(made.record)
    except error:
        _free_made(made)
        raise error^
    if (made.plan.family == MEMBER_FAMILY_ENSEMBLE and len(made.plan.params) > 0
            and Int(made.plan.params[0]) == META_FROZEN and _at(given_keys, String("estimator")) >= 0):
        # audit w550-a7a: scikit-learn's FrozenEstimator.set_params(estimator=other) REPLACES the estimator: the new
        # state adopts the new one (THE ADOPTION, `member_host_adopt_fitted`: its fitted copy, role, labels and shape), and
        # nothing of the old frozen state is carried (it was kept before). One compare chain for every other set_params
        try:
            _ = member_host_adopt_fitted(made.plan, made.state, made.record, merged_keys, merged_values, True)
        except error:
            _free_made(made)
            raise error^
        fitted = False
    elif made.plan.family == MEMBER_FAMILY_ENSEMBLE:
        # lane w931: a prefit form (cv='prefit', prefit=True, a calibrated FrozenEstimator) adopts its estimators again
        # from the caller's states it holds: the new state had no copy, so its next fit was refused as given an unfitted
        # estimator (a TunedThresholdClassifierCV's too). A SelectFromModel made its selection anew under the new values
        # there, as scikit-learn's mask reads them, so nothing of the old one is carried. A loaded state's estimators are
        # settings alone (nothing is adopted): its fit is carried, and its DONE keeps the carried copy; another estimator
        # given that is not fitted is refused by the next fit, so the old fit, whose estimator would be kept in its
        # place, is not carried to it
        try:
            if _adopt_again(made, merged_keys, merged_values):
                fitted = fitted and made.record.name != "SelectFromModel"
            elif _other_estimators(record, merged_keys, merged_values) and member_host_adopts(
                    schema, merged_keys, merged_values):
                fitted = False
        except error:
            _free_made(made)
            raise error^
    if fitted or held_walk:
        # the fit goes with the state: the new state imports every fitted block of the old one. Where the member refuses
        # the carry (the values change what its blocks mean), the new state WAITS for the next fit and the old one keeps
        # its fit (lane core-params, row 16: was the Python adapter's `_check_values` + pending names + `_replace_state`)
        try:
            # audit r8-core: a conformal class's walk is exported in the CARRY form (MEMBER_HELD_CARRY): a prefit
            # estimator_ (the construction's copy, which the old state's `given` owns) is handed over as owned, so the
            # new state keeps the very fitted estimator_ the old one used until its next fit / conformalize, as
            # scikit-learn does after set_params(estimator=other); the plain walk named it by its construction index,
            # which the NEW construction resolved to the NEW estimator (or refused). 0 for every other family
            if plan.family == MEMBER_FAMILY_ENSEMBLE and _other_classes(record, made.record):
                # audit w1073a: a fitted estimator goes with the class that fitted it: the walk handed an SGDRegressor's
                # states to the plan of the Ridge given in its place, which looks them up in its own store
                raise Error("ValueError: its estimators are of other classes than the fitted ones")
            if plan.family == MEMBER_FAMILY_CAUSAL and _names_model(given_keys):
                # (follow-up w1073b) a causal learner's import fits its models again on the rows its fit kept: the models
                # set now would answer in the fitted ones' place, where econml's fitted learner keeps its own
                raise Error("ValueError: its models are other ones than the fitted")
            var leaf_size = 0
            var leaf_block = _leaf_size_block(made.record, plan.family, leaf_size)
            member_host_carry_fit(plan, state, made.plan, made.state, classes, held_flags, leaf_block, leaf_size)
        except error:
            _carry_release(plan, state, made.plan, made.state)  # lane iterimp-save: the old state's nested states back
            _free_made(made)  # a carry refused part-way may have imported some blocks: the waiting state is made anew
            if held_walk:
                # audit r8-core: a conformal class's fit and conformalize are PREDICT-op methods, which never apply a
                # waiting replacement (core/member_state_ops.mojo applies it on the FIT paths only): a waiting state
                # would never take effect. The refusal is raised; the caller's state keeps its fit and its values
                # untouched (the export walk changes nothing on the old state; the new one was freed above)
                raise Error("NotImplementedError: mojolearn core C API: set_params of a fitted " + record.name
                    + " cannot carry its fit into the new parameters (" + state_copy_reason(String(error))
                    + "); the estimator keeps "
                    + "its fit and its parameters")
            var words = ("NotImplementedError: mojolearn core C API: set_params of a fitted " + record.name
                + " cannot carry its fit into the new parameters (" + state_copy_reason(String(error))
                + "); the new parameters take "
                + "effect at the next fit, which fits again")
            var waiting = _made_with_grids(record, merged_keys, merged_values, grid_keys, grid_values)
            if waiting.plan.family == MEMBER_FAMILY_ENSEMBLE:
                try:
                    _ = _adopt_again(waiting, merged_keys, merged_values)  # lane w931: the state the next fit takes
                except refused:
                    _free_made(waiting)
                    raise refused^
            _wait(record, waiting^, words^, len(grid_keys) > 0, cv_given)
            return
        # what the fit kept beside the blocks: its labels and fitted shape (and its call-stage refusal). Audit
        # iterimp-save: done BEFORE the old state lets go of its nested states, so a raise here hands them back from the
        # new state before it is freed (one owner, the old state, which keeps its fit); was after the release, where a
        # raise left the new state (never freed) the only owner of what the caller's old state still transforms with
        try:
            made.record.labels = record.labels.copy()
            made.record.fitted_shape = record.fitted_shape.copy()
            made.record.call_refusal = record.call_refusal.copy()
            made.record.fitted = True if fitted else record.fitted  # r8-core: a held walk keeps the record's word
            _keep_available(made.record, record)
        except error:
            _carry_release(plan, state, made.plan, made.state)
            _free_made(made)
            raise error^
        if plan.family == MEMBER_FAMILY_ENSEMBLE and plan.kind != META_ITERIMP:
            # the carried nested states are the new state's now: the old state lets go of them (META_EXPORT_RELEASE,
            # THE NESTED ADOPTION) so its FREE below does not free them (lane META-SAVE)
            var held = seam_meta_state_view(state)
            for u in range(len(held.states)):  # small-loop(the nested states of one META, once per set_params)
                var release = MemberCall(plan.route, state)
                release.block = META_BLOCK_NESTED
                release.flags = META_EXPORT_RELEASE
                release.classes = u
                _ = member_call(plan.member, MEMBER_OP_EXPORT, release)
        elif plan.family == MEMBER_FAMILY_ENSEMBLE:
            # lane iterimp-save: an IterativeImputer's carried step states (its save walk's META_BLOCK_NESTED,
            # x_prep/meta_iterimp_owner.mojo) are the new state's now: the old one lets go of every one (-1)
            var release = MemberCall(plan.route, state)
            release.block = META_BLOCK_NESTED
            release.flags = META_EXPORT_RELEASE
            release.classes = -1
            _ = member_call(plan.member, MEMBER_OP_EXPORT, release)
        elif plan.family == MEMBER_FAMILY_CONFORMAL:
            # audit iterimp-save: a conformal class's held estimator_ / estimators_ (its walk's MEMBER_BLOCK_HELD,
            # taken OWNED by the new state's import) are the new state's now: the old one lets go of them, else its
            # FREE below freed the states the new one predicts with (conformal/conformal_member.mojo `_export`)
            # audit r8-core: with MEMBER_HELD_CARRY the old state also lets go of the construction copies the carry
            # handed over (a prefit estimator_ / estimators_), now the new state's
            var release = MemberCall(plan.route, state)
            release.block = MEMBER_BLOCK_HELD
            release.flags = META_EXPORT_RELEASE | MEMBER_HELD_CARRY
            _ = member_call(plan.member, MEMBER_OP_EXPORT, release)
    # the old member state goes (its META plan store entry with it), the new one takes the owner's place: the caller's
    # handle and its holders stay
    var old = MemberCall(plan.route, state)
    try:
        _ = member_call(plan.member, MEMBER_OP_FREE, old)
    except:
        pass  # the new state is made; the old member's refusal has no state to report on
    if fitted or held_walk:
        # lane w37-audit (THE CARRIED FIT'S ENTRY): the carried nested states were made from the old plan store entry's
        # tree, so the new state's entry adopts it (released with the new entry, after the new state's FREE) instead of
        # it going under them (a later save, score or clone of the new state read freed entries; an IterativeImputer's
        # steps over a meta-estimator, a CV leaf's spec or another library's clone likewise). Plans that name no entry:
        # released (nothing) as before
        seam_meta_admit_carry(plan, made.plan)
    else:
        seam_meta_admit_release(plan)
    plan = made.plan.copy()
    state = made.state
    swap(record, made.record)
    # what the caller gave the old record beside its values (a search's grid and folds: audit-p3-e1c A5)
    _record_carry_given(record, made.record)
    if fitted or held_walk:
        # lane w66-py99 (box job cpc1-0010, conv_c.py99_*_refused_settings_keep_the_fit): the values this set_params
        # changed are carried with the fit but the fit's model file may not give them back (a sequential forest's file
        # holds no numeric_mode): the record names them (`MemberSchemaRecord.set_keys`, with those an earlier set_params
        # changed since the fit) for the state blob's OWN tail. CARE: once per set_params of a fitted state; a scan of
        # the few given keys, no loop reaches it
        swap(record.set_keys, made.record.set_keys)
        for i in range(len(given_keys)):  # small-loop(the given parameters, once per call)
            if _at(record.set_keys, given_keys[i]) < 0:
                record.set_keys.append(given_keys[i].copy())
    if len(grid_keys) > 0:
        _swap_grid(record, made.record)  # a grid given whole replaces the kept one (the carry swapped the old in)
    if cv_given:
        _drop_folds(record)  # a new cv: the explicit folds of the old one no longer apply
    # a replacement that waited on the old record is superseded by this one (its values were the merge's base)
    member_host_pending_drop(made.record)


def _keep_available(mut made: MemberSchemaRecord, old: MemberSchemaRecord) raises:
    """Lane wiring-rows (parity-main G20 edge): a method marked `available_kept` that the OLD fitted record served (no
    pending entry of its op and query) stays served on the carried state, though the new values make its
    `available_when` false (AgglomerativeClustering fitted with prediction_data=True, then set_params(prediction_data=
    False): its prediction rows were carried, and origin/main's predict kept answering from them). The next fit
    decides again (the record is made anew there). Once per set_params of a fitted state, over its pending entries."""
    if len(made.pending_ops) == 0 or made.index < 0:
        return
    ref e = schema_estimator_ref(made.index)[]
    var k = 0
    while k < len(made.pending_ops):  # small-loop(the pending methods of one estimator)
        var drop = False
        for m in range(len(e.methods)):  # small-loop(the estimator's methods)
            ref method = e.methods[m]
            var query = method.fit_output if method.op == MEMBER_OP_FIT else method.query
            if (method.available_kept and method.op == made.pending_ops[k] and query == made.pending_queries[k]
                    and not _pending_in(old, method.op, query)):
                drop = True
        if drop:
            _ = made.pending_ops.pop(k)
            _ = made.pending_queries.pop(k)
            _ = made.pending_texts.pop(k)
        else:
            k += 1


def _pending_in(record: MemberSchemaRecord, op: Int, query: Int) -> Bool:
    """Whether `record` refuses the method of `op` / `query` (a pending entry)."""
    for k in range(len(record.pending_ops)):  # small-loop(the pending methods of one estimator)
        if record.pending_ops[k] == op and record.pending_queries[k] == query:
            return True
    return False


def _made_with_grids(record: MemberSchemaRecord, keys: List[String], values: List[SchemaValue],
                     grid_keys: List[String], grid_values: List[SchemaValue]) raises -> MemberNamed:
    """A state of `record`'s class made by name, then given each whole grid (row 18); a refused grid frees it. Once per
    set_params.
    Lane w60-live-state (box job cpc1-0003, iterimp_meta_check row 8: set_params(verbose=False) of a fitted
    Pipeline(Pipeline(Pipeline(...))) refused "state <h> is not a live member state"): a META's nested estimators are
    CLONES (capi/mojolearn_core.h THREADS: its C caller may free their handles once the construction returns), but
    this remake read the record's values, whose nested handles are the caller's, through the admission. Each such
    handle that is gone (freed, and no state holds it) is made again for this construction from the copy the state's
    construction kept of it (`_freed_nested_made`), read by the admission (which clones it), and freed after it, as
    the settings hand-over frees the children it made (core/member_meta_archive.mojo `_construct`). A held handle (an
    IterativeImputer's or RFE's search) is read as it is; a handle given anew is the construction's to refuse."""
    var made_now = List[Int]()
    var swapped = _freed_nested_made(record, keys, values, made_now)
    var made: MemberNamed
    if len(made_now) > 0:
        made = _named_freeing(record.index, keys, swapped, made_now)
    else:
        made = _named_freeing(record.index, keys, values, made_now)
    if made.plan.family != MEMBER_FAMILY_ENSEMBLE:
        # audit w735a: the nested estimators' settings kept for THIS state's fit-stage checks, save and next set_params, as
        # the construction keeps them (core/member_state_ops.mojo `member_state_new_named`): a remade Birch, Gaussian
        # process or MCMC kept none, so its nested clusterer's or kernel's own refusals no longer came at its fit. One
        # pass over the values' kinds per set_params; a handle no longer live has no settings to keep
        try:
            if len(made_now) > 0:
                member_host_spec_nested_fit(made.record, swapped)
            else:
                member_host_spec_nested_fit(made.record, values)
        except:
            pass
    _free_kept_made(made_now)  # read by the admission: the made state holds its clones
    try:
        for g in range(len(grid_keys)):  # small-loop(the grid params given: one)
            member_host_grid_value(made.record, grid_keys[g], grid_values[g])
    except error:
        _free_made(made)
        raise error^
    return made^


def _named_freeing(index: Int, keys: List[String], values: List[SchemaValue],
                   made_now: List[Int]) raises -> MemberNamed:
    """`member_host_named_state`; its refusal frees the states `_freed_nested_made` made for it first (lane
    w60-live-state). Once per set_params remake."""
    try:
        return member_host_named_state(index, keys, values)
    except error:
        _free_kept_made(made_now)
        raise error^


def _freed_nested_made(record: MemberSchemaRecord, keys: List[String], values: List[SchemaValue],
                       mut made: List[Int]) -> List[SchemaValue]:
    """THE SET_PARAMS REMAKE'S GONE NESTED HANDLES (lane w60-live-state; `_made_with_grids`): the values with each
    nested estimator handle of the state's own values that is gone made again from its construction copy
    (`_kept_made_from`, over the waiting replacement's record when one waits: the merge's base values are its).
    The states made are appended to `made` (the caller frees them once the construction has read them); empty answer
    when none was made (the caller constructs from `values` as given). Never raises: a handle with no copy is left as
    given and the construction refuses it in the state table's words, as before. Once per set_params."""
    if record.pending != 0:
        try:
            var waiting = member_state_find(record.pending)
            return _kept_made_from(waiting[].record, keys, values, made)
        except:
            return List[SchemaValue]()
    return _kept_made_from(record, keys, values, made)


def _kept_made_from(src: MemberSchemaRecord, keys: List[String], values: List[SchemaValue],
                    mut made: List[Int]) -> List[SchemaValue]:
    """`_freed_nested_made`'s body over `src`, the record whose values (`src.values`) and construction copies
    (`src.nested_*`) the merge's base came from. Per ESTIMATOR / ESTIMATOR_LIST value, per positive handle: a live or
    held handle (`member_state_find_held`, no lock for a live one) is kept; a gone one that `src` names at the same key
    and position is made by name from its copy (core/meta_kept_copy.mojo `meta_kept_copy`; `member_host_named_state`,
    a META by its admission over its own nested copies) and minted, its handle, int word and resolved description put
    in its place in a copy of `values` (copied once, at the first such handle). CARE: a state with no nested
    estimator value pays one kind compare per value; one with live nested handles one table read per handle; nothing
    is copied unless a handle is gone. Once per set_params, never per fit."""
    var out = List[SchemaValue]()
    var copied = False
    for k in range(len(values)):  # small-loop(the merged named values, once per set_params)
        if values[k].kind != SCHEMA_VALUE_ESTIMATOR and values[k].kind != SCHEMA_VALUE_ESTIMATOR_LIST:
            continue
        for j in range(len(values[k].handles)):  # small-loop(one value's nested states: one to a few)
            var h = values[k].handles[j]
            if h <= 0:
                continue  # None, 'drop', 'passthrough'
            var gone = False
            try:
                _ = member_state_find_held(Int(h))
            except:
                gone = True
            if not gone:
                continue
            var at = _at(src.keys, keys[k])
            if at < 0 or j >= len(src.values[at].handles) or src.values[at].handles[j] != h:
                continue  # not the state's own value (a handle given anew): the construction's to refuse
            var u = meta_kept_copy(src, src.values, at, j)
            if u < 0:
                continue
            var one = 0
            try:
                var named = member_host_named_state(src.nested_index[u], src.nested_keys[u], src.nested_values[u])
                var kept = MemberSchemaRecord()
                swap(kept, named.record)
                one = member_state_mint_or_free(named.plan, named.state, kept^)
            except:
                one = 0
            if one == 0:
                continue
            if not copied:
                out = values.copy()
                copied = True
            made.append(one)
            out[k].handles[j] = Int64(one)
            if j == 0:
                out[k].integer = Int64(one)
            if j < len(out[k].nested):
                out[k].nested[j] = tree_nested_of(Int64(one))
    return out^


def _free_kept_made(handles: List[Int]):
    """The states `_freed_nested_made` made, freed once the construction read them (or on its refusal): each one's
    member FREE, a META's plan store entry and its slot, as the settings hand-over frees its children
    (core/member_meta_archive.mojo `_free_handles`, this library's form: these are always this library's). Never
    raises; nothing when none was made."""
    for k in range(len(handles)):  # small-loop(the states made for one remake: one to a few)
        member_state_free_made(handles[k])


def _record_carry_given(mut record: MemberSchemaRecord, mut old: MemberSchemaRecord):
    """After set_params swapped a new record in (`old` is the state's previous record): the param_grid entries
    and the explicit folds given AFTER construction (mojolearn_estimator_grid / _folds) are the state's, not its
    named values', so they stay (audit-p3-e1c A5: a search lost its grid here and searched ParameterGrid({}) at
    its next fit). Swaps, no copy. Once per set_params. (Was the record's method `carry_given`, moved unchanged to its
    one caller's module by lane w755a: what a set_params keeps is edited here, not in the 22 libraries of the record.)"""
    swap(record.grid_dicts, old.grid_dicts)
    swap(record.grid_keys, old.grid_keys)
    swap(record.grid_counts, old.grid_counts)
    swap(record.grid_values, old.grid_values)
    swap(record.fold_train, old.fold_train)
    swap(record.fold_train_ends, old.fold_train_ends)
    swap(record.fold_test, old.fold_test)
    swap(record.fold_test_ends, old.fold_test_ends)
    record.grid_listed = old.grid_listed  # lane wire6 (audit-move-a W3): moves with the grid
    record.fit_epoch = old.fit_epoch + 1  # lane p1b2 W8: a cached device copy of the old record's fit is never reused
    # lane wire5-core (interface version 14): the carried fit's y rank / dtype (core-labels-out) and its kept feature
    # names (core-admission row 32) stay with it, as the fitted blocks do (two words and a swap)
    record.y_matrix = old.y_matrix
    record.coef_sparse = old.coef_sparse  # (lane w1107)
    record.y_dtype = old.y_dtype
    record.copied = old.copied  # and whether the fit's input was copied (input_copied_ answered False after)
    swap(record.feature_names, old.feature_names)
    record.feature_names_mode = old.feature_names_mode  # lane wire6 (audit-move-a W1): the names' convention
    if len(old.kept_arrays) > 0:
        record.keep_arrays_of(old)  # lane wire-core3: the kept copied arrays the new values still view


def _swap_grid(mut a: MemberSchemaRecord, mut b: MemberSchemaRecord):
    swap(a.grid_dicts, b.grid_dicts)
    swap(a.grid_keys, b.grid_keys)
    swap(a.grid_counts, b.grid_counts)
    swap(a.grid_values, b.grid_values)
    swap(a.grid_listed, b.grid_listed)  # lane wire6 (audit-move-a W3)


def _drop_folds(mut record: MemberSchemaRecord):
    record.fold_train = List[Int64]()
    record.fold_train_ends = List[Int]()
    record.fold_test = List[Int64]()
    record.fold_test_ends = List[Int]()


def _wait(mut record: MemberSchemaRecord, var made: MemberNamed, var words: String, grid_given: Bool,
          cv_given: Bool) raises:
    """The new state of a set_params whose fit could not be carried WAITS beside the live one (row 16): minted into
    the state table (never handed out), its handle in `record.pending` (WIRING: core/member_schema_state.mojo), the
    carry's refusal in `record.pending_text`. It takes the live record's grid and folds (copies: the live state keeps
    its own) unless the call gave new ones, a fit epoch after the live one's and the kept arrays its values still view.
    A replacement already waiting is freed. Once per such set_params."""
    if not grid_given:
        made.record.grid_dicts = record.grid_dicts.copy()
        made.record.grid_keys = record.grid_keys.copy()
        made.record.grid_counts = record.grid_counts.copy()
        made.record.grid_values = record.grid_values.copy()
        made.record.grid_listed = record.grid_listed  # lane wire6 (audit-move-a W3)
    if not cv_given:
        made.record.fold_train = record.fold_train.copy()
        made.record.fold_train_ends = record.fold_train_ends.copy()
        made.record.fold_test = record.fold_test.copy()
        made.record.fold_test_ends = record.fold_test_ends.copy()
    made.record.fit_epoch = record.fit_epoch + 1
    if len(record.kept_arrays) > 0:
        made.record.keep_arrays_of(record)
    var kept = MemberSchemaRecord()
    swap(kept, made.record)
    var handle = member_state_mint_or_free(made.plan, made.state, kept^)
    member_host_pending_drop(record)
    record.pending = handle
    record.pending_text = words^


def member_host_pending_drop(mut record: MemberSchemaRecord):
    """The replacement waiting on `record` (if any) freed: its member FREE, its META plan store entry, its table entry
    (lane core-params, row 16). The owner calls it when the live state is freed (WIRING: core/member_state_ops.mojo
    `member_state_free`) and set_params when a newer state supersedes it. One compare when none waits; never raises."""
    if record.pending == 0:
        return
    var handle = record.pending
    record.pending = 0
    record.pending_text = String("")
    member_state_free_made(handle)


def member_host_apply_pending(mut plan: MemberPlan, mut state: Int, mut record: MemberSchemaRecord,
                              partial: Bool) raises:
    """Before a fit (lane core-params, row 16; was the Python adapter's `_apply_pending`): a replacement waiting on this
    state (a set_params whose fit could not be carried) takes the state's place: the old member state freed (its META
    plan store entry with it), the waiting plan, state and record the owner's, the owner's handle unchanged. Before a
    partial_fit (`partial`) a meta-estimator's goes on waiting: scikit-learn's partial_fit continues the fitted
    `estimators_` / `estimator_`, whatever `estimator` was set since, which the state here still holds (multioutput.py
    `_partial_fit_estimator(self.estimators_[i] if not first_time else self.estimator, ...)`), and the next fit takes the
    new one (audit w1073a: it was refused). Any other is refused in the carry's words: of the classes with a partial_fit
    only an MLP's `operand_format` cannot be carried, a parameter scikit-learn has not. WIRING: the fit entries (capi
    `mojolearn_member_fit` and its named form, the Mojo API's `Member.fit`) call it first. One compare when none
    waits."""
    if record.pending == 0:
        return
    if partial:
        if plan.family == MEMBER_FAMILY_ENSEMBLE:
            return
        raise Error(record.pending_text)
    var handle = record.pending
    var entry = member_state_find(handle)
    member_state_unmade(plan, state)
    plan = entry[].plan.copy()
    state = entry[].state
    swap(record, entry[].record)  # the entry holds the old record now; its table slot goes below
    entry[].record.pending = 0
    member_state_release(handle)


def member_host_grid_value(mut record: MemberSchemaRecord, key: String, value: SchemaValue) raises:
    """A WHOLE param_grid / param_distributions (lane core-params, rows 18 and 35; was the adapters' `_grids` loops and
    R's refusal of a grid in set_params): its shape checked and its candidates read by the core
    (core/member_param_tree.mojo `tree_grid_entries`), each (dict, key) entry checked by the nested estimator's schema
    (core/member_host_door.mojo `member_host_grid`, the one grid stage). The grid REPLACES the one the record held; a
    refusal leaves the record's grid as it was. Once per grid."""
    var entries = tree_grid_entries(value, key)
    for i in range(len(entries)):  # small-loop(the (dict, key) entries of one grid)
        for c in range(len(entries[i].candidates)):  # small-loop(one entry's candidates)
            seed_value_given(entries[i].key, entries[i].candidates[c])  # (a RandomStream as a candidate seed)
    var saved_dicts = List[Int]()
    var saved_keys = List[String]()
    var saved_counts = List[Int]()
    var saved_values = List[SchemaValue]()
    swap(saved_dicts, record.grid_dicts)
    swap(saved_keys, record.grid_keys)
    swap(saved_counts, record.grid_counts)
    swap(saved_values, record.grid_values)
    try:
        for i in range(len(entries)):  # small-loop(the (dict, key) entries of one grid)
            member_host_grid(record, entries[i].grid, entries[i].key, entries[i].candidates)
    except error:
        swap(saved_dicts, record.grid_dicts)
        swap(saved_keys, record.grid_keys)
        swap(saved_counts, record.grid_counts)
        swap(saved_values, record.grid_values)
        raise error^
    # lane wire6 (audit-move-a W3): a list of one dict reads back as a list (get_params answers the caller's form)
    record.grid_listed = tree_grid_listed(value)


def _carry_release(from_plan: MemberPlan, from_state: Int, to_plan: MemberPlan, to_state: Int):
    """A REFUSED carry (lane iterimp-save, 2026-12-10): the nested states the new state `to_state` may have taken from
    the old one (a META's META_BLOCK_NESTED import, an IterativeImputer's step states: they are the OLD state's, which
    keeps its fit) are released from the new state (META_EXPORT_RELEASE, THE NESTED ADOPTION) before the caller frees
    it, so its FREE frees only what it made itself (before, a carry refused after that import freed the old state's
    nested states under it). A META releases them one index at a time up to the old state's count, an IterativeImputer
    all at once (-1); an index the new state does not hold is refused by its member and skipped. Never raises; on the
    refusal path only, once per refused carry; nothing for any other family. Audit iterimp-save: a conformal class's
    held estimators (MEMBER_BLOCK_HELD, taken owned by the new state's import) likewise, all at once."""
    if to_plan.family == MEMBER_FAMILY_CONFORMAL:
        try:
            var release = MemberCall(to_plan.route, to_state)
            release.block = MEMBER_BLOCK_HELD
            release.flags = META_EXPORT_RELEASE
            _ = member_call(to_plan.member, MEMBER_OP_EXPORT, release)
        except:
            pass  # nothing taken
        return
    if to_plan.family != MEMBER_FAMILY_ENSEMBLE:
        return
    if to_plan.kind == META_ITERIMP:
        try:
            var release = MemberCall(to_plan.route, to_state)
            release.block = META_BLOCK_NESTED
            release.flags = META_EXPORT_RELEASE
            release.classes = -1
            _ = member_call(to_plan.member, MEMBER_OP_EXPORT, release)
        except:
            pass  # nothing taken
        return
    var count = 0
    try:
        count = len(seam_meta_state_view(from_state).states)
    except:
        return  # the old state answers no view: nothing was carried
    for u in range(count):  # small-loop(the nested states of one META, on a refused carry only)
        try:
            var release = MemberCall(to_plan.route, to_state)
            release.block = META_BLOCK_NESTED
            release.flags = META_EXPORT_RELEASE
            release.classes = u
            _ = member_call(to_plan.member, MEMBER_OP_EXPORT, release)
        except:
            pass  # not taken (the import refused before it): nothing to hand back


def member_host_carry_fit(from_plan: MemberPlan, from_state: Int, to_plan: MemberPlan, to_state: Int,
                          classes: Int, carry_flags: Int = 0, leaf_block: Int = -1, leaf_size: Int = 0) raises:
    """Every fitted block of `from_state` imported into `to_state` (the header's SAVE / RESTORE walk: export by index,
    import by the name it answers, the last with MEMBER_IMPORT_DONE and the class count). Each block is copied once by
    the member's IMPORT; nothing else is read. Once per set_params of a fitted state; serial by nature (one member
    state, one block after the other). `carry_flags`: or-ed into every export's flags (MEMBER_HELD_CARRY for a
    conformal class only, core/member_held_block.mojo; 0 for every other family). `leaf_block` (-1: none), `leaf_size`:
    a neighbour estimator's leaf-size block and the value `to_state` holds (`_leaf_size_block`): imported before the
    walk, whose completing import may build the tree, and in the place of the walk's own last block when that is the
    old state's leaf size."""
    var leaf = List[Int32]()
    var count = MemberCall(from_plan.route, from_state)
    count.block = 0
    count.flags = MEMBER_BLOCK_BY_INDEX | carry_flags
    _ = member_call(from_plan.member, MEMBER_OP_EXPORT, count)
    var n = count.out_cols
    if n <= 0:
        raise Error("RuntimeError: mojolearn core C API: the fitted state exports no block to carry")
    if leaf_block >= 0:
        leaf.append(Int32(leaf_size))
        var first = MemberCall(to_plan.route, to_state)
        first.block = leaf_block
        first.x = MemberMatrix(Int(leaf.unsafe_ptr()), 1, 1, MEMBER_I32)
        _ = member_call(to_plan.member, MEMBER_OP_IMPORT, first)
    for i in range(n):  # small-loop(the fitted blocks of one state)
        var exported = MemberCall(from_plan.route, from_state)
        exported.block = i
        exported.flags = MEMBER_BLOCK_BY_INDEX | carry_flags
        _ = member_call(from_plan.member, MEMBER_OP_EXPORT, exported)
        var view = exported.dst
        if view.given() and view.home != MEMBER_HOME_HOST:
            raise Error("RuntimeError: mojolearn core C API: block " + String(exported.block) + " is exported off the host")
        if view.rows > 0 and (view.stride != view.cols or view.offset != 0):
            raise Error("RuntimeError: mojolearn core C API: block " + String(exported.block) + " is not a dense "
                + "row-major view (stride " + String(view.stride) + ")")
        var into = MemberCall(to_plan.route, to_state)
        into.block = exported.block  # the name to import it under
        into.flags = MEMBER_IMPORT_DONE if i == n - 1 else 0
        if i == n - 1 and to_plan.family == MEMBER_FAMILY_FORECAST:
            # lane w723a: a fitted ARIMA made by name predicts in the public form (tsa/forecast_member.mojo THE C FORM);
            # the carried one refused predict / forecast without this mark, as the model file's load would
            # (core/member_meta_archive.mojo `_load_member`). Its last block is copied whatever the flag
            into.flags |= MEMBER_SERIES_MAJOR
        into.classes = classes
        into.x = MemberMatrix(view.data, view.rows, view.cols, view.dtype)
        if i == n - 1 and leaf_block >= 0 and exported.block == leaf_block:
            into.x = MemberMatrix(Int(leaf.unsafe_ptr()), 1, 1, MEMBER_I32)
        _ = member_call(to_plan.member, MEMBER_OP_IMPORT, into)
    _ = len(leaf)  # read by the imports above through its address


#: the leaf-size blocks of the neighbour members (int32 1 x 1), by number, as src/neighbors/archive_member_neighbors.mojo
#: names the first: cluster/neighbors_member.mojo NEIGHBORS_BLOCK_LEAF_SIZE, cluster/xneighbors_member.mojo
#: LOF_BLOCK_LEAF_SIZE
comptime _NEIGHBORS_LEAF_SIZE = MEMBER_BLOCK_FAMILY + 27
comptime _LOF_LEAF_SIZE = MEMBER_BLOCK_FAMILY + 49


def _leaf_size_block(record: MemberSchemaRecord, family: Int, mut leaf_size: Int) raises -> Int:
    """The member block that takes the `leaf_size` of the neighbour estimator `record` describes, and that value; -1
    for every other state. leaf_size is an option word of the fit, not a construction word, and a brute-force fit's walk
    holds none: a state fitted with algorithm='brute' and given a tree word by set_params built its tree with the
    member's default leaf size, never the estimator's (lane w773). A value the fit would refuse is left to the fit. Two
    compares for every other family; once per set_params of a fitted state."""
    if family != MEMBER_FAMILY_NEIGHBORS and family != MEMBER_FAMILY_XNEIGHBORS:
        return -1
    ref e = schema_estimator_ref(record.index)[]
    for j in range(len(e.params)):  # small-loop(the class's parameters)
        if (e.params[j].name != "leaf_size" or e.params[j].pack != SCHEMA_PACK_FIT_OPTION
                or e.params[j].index >= len(record.fit_words)):
            continue
        var word = record.fit_words[e.params[j].index]
        if not (word >= 1.0):
            return -1
        leaf_size = Int(min(word, Float64(2147483647.0)))  # (int32; more than any row count is one leaf)
        return _NEIGHBORS_LEAF_SIZE if family == MEMBER_FAMILY_NEIGHBORS else _LOF_LEAF_SIZE
    return -1


def member_host_param_value(record: MemberSchemaRecord, key: String) raises -> SchemaValue:
    """get_params()[key] of a state made by name: the value it was made (or set_params) with, else the parameter's
    default; an unknown key refused with Python's KeyError words. Once per read."""
    if not record.named():
        raise Error("ValueError: mojolearn core C API: get_params reads the schema: the state was made by "
            + "mojolearn_member_new, not by name")
    # lane core-params (rows 16, 17, 20): get_params(deep=True)'s keys too: `name__key` read on the nested state (an
    # ESTIMATOR parameter's or a named member's), a named member itself, a whole grid; and the values of a replacement
    # waiting for the next fit (they are the estimator's parameters now, as scikit-learn's set_params made them). Every
    # parameter of every state made by name, loaded, cloned or handed out answers (its value, else its default): the
    # adapters' "a parameter the core keeps no value for takes the class's default" (_runtime.py:2247) is this
    if record.pending != 0:
        var waiting = member_state_find(record.pending)
        return _param_deep(waiting[].record, key)
    return _param_deep(record, key)


def _param_deep(record: MemberSchemaRecord, key: String) raises -> SchemaValue:
    """get_params()[key] of one record, `a__b` walked through the nested states (no recursion). Once per read."""
    var cut = key.find("__")
    if cut < 0:
        return _param_of(record, key)
    ref e = schema_estimator_ref(record.index)[]
    var head = String(key[byte=0:cut])
    var handle = _param_handle(e, record.keys, record.values, head, key)
    var rest = String(key[byte=cut + 2:])
    var first = True
    while True:  # small-loop(the depth of one key)
        var live = 0
        try:
            live = Int(_newest_entry(handle))
        except error:
            # rt4 (2026-12-08; smoke 3347bc5613 p3search :489): a META made from a model file or handed out as a search's
            # best_estimator_ (core/member_meta_archive.mojo THE LOAD step 2: its children made by name, cloned by the
            # admission, then freed) names freed nested handles; the settings are read from the copy the META kept at
            # construction, by the save's rule (`_save_template`: the first unused entry of the class). One level (a
            # deeper key through a freed child has no copy to walk); a live handle pays one try
            if not first or rest.find("__") >= 0:
                raise error^
            return _kept_nested_param(record, e, head, handle, rest, key)
        first = False
        var entry = MemberStatePtr(unsafe_from_address=live)
        var at = rest.find("__")
        if at < 0:
            return _param_of(entry[].record, rest)
        ref inner = schema_estimator_ref(entry[].record.index)[]
        handle = _param_handle(inner, entry[].record.keys, entry[].record.values, String(rest[byte=0:at]), key)
        var tail = String(rest[byte=at + 2:])
        rest = tail^


def _kept_nested_param(record: MemberSchemaRecord, e: SchemaEstimator, head: String, handle: Int, name: String,
                       key: String) raises -> SchemaValue:
    """get_params()[key] of a FREED nested estimator (`handle`, named by `head`), parameter `name`, from the copy the
    META kept at its construction (`record.nested_index / _keys / _values`): the entry the model file's save takes for
    it (core/member_meta_archive.mojo `_save_template`: the class's entries in order, one per freed handle of that
    class before it among the record's values), its value, else the class's default. Refused in the live path's words
    when no copy is kept. Once per such read (rt4); modelled on `_param_of` and `_save_template`."""
    # lane w64-r-setparams (cpc1-0006 csmoke_a.cases2_core_params_nested_voting call 4, get_param('lr__C') of a
    # VotingClassifier made by a load): `head` is an ESTIMATOR parameter's name OR a NAMED MEMBER of a list parameter
    # (`_nested_handle`'s two forms); was the parameter's name only, so a freed member ('lr' of estimators=[('lr', ...)])
    # was refused here
    var want = -1
    for k in range(len(record.keys)):  # small-loop(the state's named values, once per such read)
        ref v = record.values[k]
        for i in range(len(v.handles)):  # small-loop(one value's handles: one, or a list's few)
            if Int(v.handles[i]) == handle and i < len(v.nested) and _names_head(record.keys[k], v, i, head):
                want = v.nested[i].index
                break
        if want >= 0:
            break
    if want < 0:
        raise Error("ValueError: mojolearn core C API: state " + String(handle) + " is not a live member state")
    # its place among the freed handles of its class before it, in the save's order (the record's values in order)
    var ordinal = 0
    for k in range(len(record.keys)):  # small-loop(the state's named values, once per such read)
        ref v = record.values[k]
        if v.kind != SCHEMA_VALUE_ESTIMATOR and v.kind != SCHEMA_VALUE_ESTIMATOR_LIST:
            continue
        var done = False
        for i in range(len(v.handles)):  # small-loop(one value's handles)
            var h = Int(v.handles[i])
            if h == handle and _names_head(record.keys[k], v, i, head):
                done = True
                break
            var cls = v.nested[i].index if i < len(v.nested) else -1
            if h <= 0 or cls != want:
                continue
            var freed = False
            try:
                _ = member_state_find_held(h)
            except:
                freed = True
            if freed:
                ordinal += 1
        if done:
            break
    var seen = 0
    for j in range(len(record.nested_index)):  # small-loop(the nested estimators the construction kept)
        if record.nested_index[j] != want:
            continue
        if seen < ordinal:
            seen += 1
            continue
        ref kept_keys = record.nested_keys[j]
        for q in range(len(kept_keys)):  # small-loop(the kept estimator's named values)
            if kept_keys[q] == name:
                return record.nested_values[j][q].copy()
        ref c = schema_estimator_ref(want)[]
        for p in range(len(c.params)):  # small-loop(the kept estimator's class parameters)
            if c.params[p].name == name:
                return c.params[p].default_value.copy()
        raise Error("KeyError: '" + key + "'")
    raise Error("ValueError: mojolearn core C API: state " + String(handle) + " is not a live member state")


def _names_head(param: String, v: SchemaValue, i: Int, head: String) -> Bool:
    """Whether handle `i` of value `v` (parameter `param`) is the nested estimator `head` names: the parameter itself,
    or the NAMED MEMBER `head` of a list parameter (lane w64-r-setparams; `_kept_nested_param`). A compare or two."""
    if param == head:
        return True
    return v.kind == SCHEMA_VALUE_ESTIMATOR_LIST and i < len(v.keys) and v.keys[i] == head


def _param_handle(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], head: String,
                  key: String) raises -> Int:
    """The nested state `head` names (an ESTIMATOR parameter, a named member), else Python's KeyError of the key."""
    try:
        return _nested_handle(e, keys, values, head, key)
    except:
        raise Error("KeyError: '" + key + "'")


def _param_of(record: MemberSchemaRecord, key: String) raises -> SchemaValue:
    """get_params()[key] of one record, `key` with no `__`: the value it was made (or set_params) with; a whole grid as
    the TREE it was given (core/member_param_tree.mojo `tree_grid_value`); the parameter's default; a NAMED MEMBER of
    a list parameter (its state, or 'drop' / 'passthrough' as text); else Python's KeyError words."""
    for k in range(len(record.keys)):  # small-loop(the state's named values, once per call)
        if record.keys[k] == key:
            return record.values[k].copy()
    ref e = schema_estimator_ref(record.index)[]
    for j in range(len(e.params)):  # small-loop(the estimator's parameters, once per call)
        if e.params[j].name == key:
            if e.params[j].reads == SCHEMA_PARAM_GRID and len(record.grid_dicts) > 0:
                return tree_grid_value(record.grid_dicts, record.grid_keys, record.grid_counts, record.grid_values,
                                       record.grid_listed)
            return e.params[j].default_value.copy()
    var member = _member_value(e, record.keys, record.values, key)
    if member >= 0:
        var p = _member_position(record.values[member], key)
        var word = record.values[member].handles[p]
        if word == Int64(SCHEMA_HANDLE_DROP):
            return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("drop"))
        if word == Int64(SCHEMA_HANDLE_PASSTHROUGH):
            return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("passthrough"))
        var handles: List[Int64] = [word]
        return SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]())
    raise Error("KeyError: '" + key + "'")


def member_host_param_names(record: MemberSchemaRecord, deep: Bool) raises -> List[String]:
    """scikit-learn's get_params(deep) KEYS (lane core-params, row 17; was the Python adapter's `get_params` /
    `_list_members`, _runtime.py:2769-2807): every parameter of the estimator; with `deep`, after an ESTIMATOR
    parameter its nested state's keys as `name__key` (any depth), then each NAMED MEMBER of a list parameter (one not
    already a key of this level) and its keys as `member__key`. In order, depth first, with an explicit stack (no
    recursion). A waiting replacement's values answer (set_params made them the estimator's). Read each value with
    `member_host_param_value`. Once per get_params."""
    if not record.named():
        raise Error("ValueError: mojolearn core C API: get_params reads the schema: the state was made by "
            + "mojolearn_member_new, not by name")
    var out = List[String]()
    var stack_text = List[String]()   # LIFO work: a NAME (handle 0) or an EXPAND of `handle` under the prefix
    var stack_handle = List[Int]()
    var level_text = List[String]()
    var level_handle = List[Int]()
    if record.pending != 0:
        var waiting = member_state_find(record.pending)
        _level_items(waiting[].record, String(""), deep, level_text, level_handle)
    else:
        _level_items(record, String(""), deep, level_text, level_handle)
    _push_reversed(level_text, level_handle, stack_text, stack_handle)
    while len(stack_text) > 0:  # small-loop(the keys of one estimator and its nested ones)
        var text = stack_text.pop()
        var handle = stack_handle.pop()
        if handle == 0:
            out.append(text^)
            continue
        level_text = List[String]()
        level_handle = List[Int]()
        try:
            var entry = _newest_entry(handle)
            _level_items(entry[].record, text, deep, level_text, level_handle)
        except:
            continue  # a nested state freed by its caller: its own keys are not there to answer
        _push_reversed(level_text, level_handle, stack_text, stack_handle)
    return out^


def _level_items(record: MemberSchemaRecord, prefix: String, deep: Bool, mut texts: List[String],
                 mut handles: List[Int]) raises:
    """One state's keys in order (NAME items, handle 0), each nested state's EXPAND item (its handle, the prefix
    `key__`) after its name. Once per state of a get_params."""
    if not record.named():
        return
    ref e = schema_estimator_ref(record.index)[]
    for j in range(len(e.params)):  # small-loop(the estimator's parameters)
        texts.append(prefix + e.params[j].name)
        handles.append(0)
        if deep:
            var v = _value_of(e, record.keys, record.values, e.params[j].name)
            if v.kind == SCHEMA_VALUE_ESTIMATOR and len(v.handles) > 0 and v.handles[0] > 0:
                texts.append(prefix + e.params[j].name + "__")
                handles.append(Int(v.handles[0]))
    if not deep:
        return
    for k in range(len(record.values)):  # small-loop(the state's named values)
        if record.values[k].kind != SCHEMA_VALUE_ESTIMATOR_LIST or len(record.values[k].keys) == 0:
            continue
        for p in range(len(record.values[k].keys)):  # small-loop(the members of one list)
            var name = record.values[k].keys[p].copy()
            if _has_param(e, name) or _member_value(e, record.keys, record.values, name) != k:
                continue  # a key of this level already, or a member another list names first
            texts.append(prefix + name)
            handles.append(0)
            if record.values[k].handles[p] > 0:
                texts.append(prefix + name + "__")
                handles.append(Int(record.values[k].handles[p]))


def _push_reversed(texts: List[String], handles: List[Int], mut stack_text: List[String], mut stack_handle: List[Int]):
    var i = len(texts) - 1
    while i >= 0:  # small-loop(one state's keys)
        stack_text.append(texts[i].copy())
        stack_handle.append(handles[i])
        i -= 1


def member_host_framework_state(framework: String, model: String, mode: String, keys: List[String],
                                values: List[SchemaValue]) raises -> MemberNamed:
    """A state made from ANOTHER FRAMEWORK'S model description (lane core-params, row 33): "parsnip" (tidymodels'
    model, mode and named arguments: core/member_parsnip.mojo `parsnip_translate` chooses the estimator and converts the
    arguments, R's `.ml_parsnip_translate` moved), then the construction by name. WIRING: the C entry
    mojolearn_estimator_new_framework. Once per parsnip fit."""
    if framework != "parsnip":
        raise Error("ValueError: mojolearn core C API: no framework named '" + framework + "' (parsnip)")
    var call = parsnip_translate(model, mode, keys, values)
    var index = schema_find(call.name)
    if index < 0:
        raise Error("ValueError: mojolearn core: no estimator named '" + call.name + "'")
    return member_host_named_state(index, call.keys, call.values)


def member_host_lift_groups(params: List[SchemaParam], keys: List[String], mut values: List[SchemaValue],
                            mut minted: List[Int]) raises:
    """torch's param groups as the class's own spec values (lane core-params, row 12; was the Python adapter's
    `_held_groups` / `_lift_dicts`, template :1775-1785): a TREE value given to a param whose schema names a
    "dict_lift" class (WIRING: SchemaParam.dict_lift, from the manifest's "python_dict_lift"; ParamGroup) that is a
    list of dicts becomes an ESTIMATOR_LIST of states of that class made by name, one per dict (its options, its
    'params' the count of its arrays, which travel in the call's array block in group order:
    core/member_param_tree.mojo `tree_param_groups`). Their handles are appended to `minted`: the owner holds them
    while the state or the call needs them (a construction: `member_state_keep_owned`; a call: freed after it, with
    `member_host_free_minted`). Any other value as given. Once per construction or call that gives groups."""
    for k in range(len(values)):  # small-loop(the given values)
        if values[k].kind != SCHEMA_VALUE_TREE:
            continue
        var lift = String("")
        for j in range(len(params)):  # small-loop(the parameters)
            if params[j].name == keys[k]:
                lift = params[j].dict_lift.copy()
        if lift.byte_length() == 0:
            continue
        var groups = List[TreeGroup]()
        if not tree_param_groups(values[k], keys[k], groups):
            continue
        var index = schema_find(lift)
        if index < 0:
            raise Error("ValueError: mojolearn core: no estimator named '" + lift + "'")
        var handles = List[Int64]()
        var first = len(minted)
        try:
            for g in range(len(groups)):  # small-loop(the groups of one optimizer)
                var made = _named_state(index, groups[g].keys, groups[g].values)
                var kept = MemberSchemaRecord()
                swap(kept, made.record)
                var handle = member_state_mint_or_free(made.plan, made.state, kept^)
                minted.append(handle)
                handles.append(Int64(handle))
        except error:
            var undo = List[Int]()
            for m in range(first, len(minted)):  # small-loop(the groups made so far)
                undo.append(minted[m])
            minted.resize(first, 0)
            member_host_free_minted(undo)
            raise error^
        var lifted = SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST, handles^, List[String]())
        for h in range(len(lifted.handles)):  # small-loop(the groups of one optimizer)
            lifted.nested.append(tree_nested_of(lifted.handles[h]))
        values[k] = lifted^


def member_host_free_minted(minted: List[Int]):
    """The states `member_host_lift_groups` made, freed (after the call that read them, or on a refusal). Never
    raises."""
    for k in range(len(minted)):  # small-loop(the groups of one call)
        _free_clone(minted[k])


def member_host_spec_nested_fit(mut record: MemberSchemaRecord, values: List[SchemaValue]) raises:
    """Each ESTIMATOR value of role spec (MCMC's sampler, a sampler's model): its schema index and named values kept for
    THIS state's fit stages (core/member_host_door.mojo `member_host_nested_fit`, `_nested_stage`), then the
    specification's own kept ones, as Python reads them at that fit (audit-p3-n-mixbayes R1-H); a copy of the named
    values: the caller may free the handle at once. The owner calls it after the construction. Once per construction;
    a state given no estimator value pays one pass over its values' kinds.

    Lane w19-core (w17-jrm cause 4; Julia testsets "nested estimators are state handles; the core clones them":
    GaussianProcessRegressor(kernel=LinearRegression()) closed its LinearRegression, then save_state refused "was freed
    and the meta-estimator kept no copy"): an ESTIMATOR value of another role given to a state that neither holds nor
    owns its nested estimators (not CONFORMAL / EXPLAIN / CAUSAL; ENSEMBLE never calls here) is kept too, its settings
    only, so the save, as Python's pickle of the object it holds, never needs the caller's handle; its role is still
    refused at the fit in the parameter's words. Once per such value per construction."""
    var family = schema_estimator_ref(record.index)[].family if record.index >= 0 else -1
    var keeps_others = (family != MEMBER_FAMILY_CONFORMAL and family != MEMBER_FAMILY_EXPLAIN
                        and family != MEMBER_FAMILY_CAUSAL)
    for i in range(len(values)):  # small-loop(the named values of one construction)
        if values[i].kind != SCHEMA_VALUE_ESTIMATOR or len(values[i].nested) == 0 or len(values[i].handles) == 0:
            continue
        if values[i].nested[0].role != SCHEMA_ESTIMATOR_SPEC:
            if keeps_others:
                try:
                    var other = member_state_find_held(Int(values[i].handles[0]))
                    if other[].record.named():
                        member_host_nested_fit(record, other[].record.index, other[].record.keys,
                                               other[].record.values)
                except:
                    pass  # another library's state or a passthrough word: saved by its own route, as before
            continue
        # lane w824: a kernel its caller freed while this state holds it (a set_params of the state reads it again)
        var entry = member_state_find_held(Int(values[i].handles[0]))
        ref spec = entry[].record
        member_host_nested_fit(record, spec.index, spec.keys, spec.values)
        for n in range(len(spec.nested_index)):  # small-loop(the specification's own kept specifications)
            record.nested_index.append(spec.nested_index[n])
            record.nested_stages.append(spec.nested_stages[n])
            record.nested_keys.append(spec.nested_keys[n].copy())
            record.nested_values.append(spec.nested_values[n].copy())


def member_host_lend_specs(values: List[SchemaValue], holder: String):
    """A specification given by handle to a holder that copies it now (a ParticleFilter's model, a GP kernel): its own
    state is marked (`record.lent_to`), so its later set_params is refused in words (audit-p3-n-seqss SN2 (c): it was
    silently ignored). The owner calls it after the construction. Once per construction."""
    for i in range(len(values)):  # small-loop(the given values, once per construction)
        if (values[i].kind == SCHEMA_VALUE_ESTIMATOR and len(values[i].nested) > 0
                and values[i].nested[0].role == SCHEMA_ESTIMATOR_SPEC):
            try:
                var lent = member_state_find(Int(values[i].nested[0].handle))
                lent[].record.lent_to = holder.copy()
            except:
                pass  # a drop / passthrough word or another library's state: nothing to mark


def member_host_class(record: MemberSchemaRecord) raises -> String:
    """The Python class name of a state made by name, loaded, cloned or handed out (decision (m): mojolearn_estimator_
    class; audit-a3-rust SN5, audit-a3-go SN1): its record's name. A state of mojolearn_member_new is refused in words
    (it has no class). Once per read. (A state another class's construction made answered that class through
    `MemberSchemaRecord.made_as` until HostForest, its one user, was deleted 2026-12-17.)"""
    if not record.named():
        raise Error("ValueError: mojolearn core C API: the state was made by mojolearn_member_new, not by name: it has no "
            + "class name (make it with mojolearn_estimator_new_named)")
    return record.user_class()


# ---- lane core-asks (AC-3, adapters4 / genfix4 G4-2): an IN-PROCESS state as an ESTIMATOR value
#
# A nested estimator travels as a state-table handle (C_LIBRARY_PASS3_SPEC.md 3.3): the members that take one
# (GradScaler.step / unscale_'s optimizer: training/optim_member.mojo `_scaler_optimizer`; a META's nested estimators;
# a decode session's block) find it with `member_state_find`. The Mojo API's Member holds a TABLE state (lane
# thin4-g3), so its value is its own handle through `member_host_estimator_value`. (Deleted, lane thin4-core, thin4-g3
# NEEDS FROM CORE 3: `member_host_state_register` / `_refresh` / `_unregister`, the registration of a state the Mojo
# API owned outside the table; that API was their only caller.)


def member_host_estimator_value(handle: Int) raises -> SchemaValue:
    """An ESTIMATOR value (SCHEMA_VALUE_ESTIMATOR, one handle) of a state-table state, resolved as the C library
    resolves a caller's handle (`member_host_nested`: its family, kind, class, role, mask and whether it is fitted), so
    the reader's ESTIMATOR checks and the member's `member_state_find` see it exactly as a C handle. Once per call that
    passes it (the C library resolves its handles once per call too)."""
    var entry = member_state_find(handle)
    var handles: List[Int64] = [Int64(handle)]
    var value = SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]())
    value.nested.append(member_host_nested(entry[].plan, entry[].state, entry[].record, handle))
    return value^
