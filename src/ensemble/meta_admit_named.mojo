# SPDX-License-Identifier: Apache-2.0
"""THE META KINDS' ADMISSION, BY NAME (lane P3-W1, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 3.5, lane E0's wiring
W-3): the one place the C library asks a META kind's admission for the plan of a meta-estimator made by name
(capi/mojolearn_core_capi.mojo `mojolearn_estimator_new_with_handles`, after the reader checked its construct stage
and resolved its nested estimator handles into `SchemaValue.nested`).

THE CONTRACT EACH E1 KIND LANE WRITES (core/meta_admit_<x>.mojo, its own file):

    def meta_admit_<x>_serves(e: SchemaEstimator) -> Bool
        whether its admission serves schema estimator `e` (by `e.kind`, the ENSEMBLE kinds of
        core/ensemble_member.mojo); one compare, no state
    def meta_admit_<x>(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                       mut nested: List[MetaNested]) raises -> MemberPlan
        the admitted plan: each nested handle cloned (core/meta_admit.mojo `meta_nested_of_handle`, or
        `meta_nested_of_plan` for a schema default), tested (`meta_nested_serves`, refused in the Python class's
        words), the kind's settings words, then `meta_admit_plan(...)`'s plan (six NEW words in `plan.params`). Every
        clone it used is appended to `nested` (the C owner keeps each one's fit-stage checks:
        core/member_host_door.mojo `member_host_nested_fit`). A refusal before `meta_admit_plan` releases the clones it
        made (`meta_nested_release`); `meta_admit_plan` releases them itself when it raises.

and the wiring lane (W1 for wave 1, W2 for wave 2) adds one import line and two dispatch lines below per lane. The
caller (the C library) then makes the state with core/member_host_door.mojo `member_host_new_admitted` (NEW reads the
six words, the record keeps them), keeps each nested estimator's fit-stage checks in its record, and releases the plan
store entry (`meta_admit_release`) when anything after the admission refuses, and when the state is freed.

A META estimator no kind lane serves yet is refused here in words (never a second path). SECOND BINARY: compiled into
the C library only (core/meta_admit.mojo reads the C state table); no state of its own. Cost: once per META
construction (a handful of compares); nothing per call, fit or row. Serial by nature.
"""
from core.member_abi import MemberPlan
from core.member_schema_types import SchemaValue, SchemaEstimator
from ensemble.meta_admit import MetaNested
# ---- the E1 kind lanes' imports (W1 / W2 add one line per core/meta_admit_<x>.mojo; wave 1 wired by lane p3-e0b,
#      the owner of this file, from the four lanes' WIRING LINES)
from ensemble.meta_admit_vote import meta_admit_vote_serves, meta_admit_vote, meta_vote_renews, meta_vote_renew
from ensemble.meta_admit_boost import meta_admit_boost_serves, meta_admit_boost
from model_selection.meta_admit_search import (
    meta_admit_search_serves, meta_admit_search, meta_search_renews, meta_search_renew, meta_search_attribute,
)
from ensemble.meta_admit_result import meta_nested_result
from core.result_store import ResultArray
from ensemble.ensemble_member import META_SEARCH_CLASSIFIER, META_SEARCH_REGRESSOR
from model_selection.meta_admit_select import meta_admit_select_serves, meta_admit_select
from core.member_abi import MemberMatrix
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.member_schema_cache import schema_estimator_ref
from core.member_state_table import MemberStatePtr
from ensemble.meta_admit import MetaAdmitFit
from ensemble.meta_admit_causal import meta_admit_causal_serves, meta_admit_causal  # lane causal (W3)
from core.meta_words import meta_admit_renews  # lane split-seams-a (moved unchanged)
# lane w4-core-owed: THE FIT-TIME ADMISSION OF AN RFE OVER A SEARCH
from core.meta_words import meta_rfe_renews, meta_admit_handle
from core.member_abi import member_kind_capabilities
from core.member_schema_types import SCHEMA_VALUE_ESTIMATOR
from core.member_state_table import member_state_find, member_state_find_held
from core.process_lock import ProcessLockScope  # w7-audit: the search's entry read under its own lock
from ensemble.meta_admit import meta_admit_release
from model_selection.meta_admit_search import meta_search_nested_plan, meta_renew_state
from model_selection.meta_admit_select import meta_admit_rfe_over

#: The META classes the kind lanes wired here serve, for the refusal's words (W1 / W2 keep it current).
comptime META_ADMIT_SERVED = ("VotingClassifier, VotingRegressor, StackingClassifier, StackingRegressor, "
    + "OneVsRestClassifier, CalibratedClassifierCV, MultiOutputClassifier, MultiOutputRegressor, BaggingClassifier, "
    + "BaggingRegressor, AdaBoostClassifier, AdaBoostRegressor, GridSearchCV, RandomizedSearchCV, RFE, "
    + "IterativeImputer, LogisticRegressionPropensityModel, IPWEstimator, DRLearner, NearestNeighborMatch, SLearner, "
    + "TLearner, XLearner")


def meta_admit_named(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                     mut nested: List[MetaNested]) raises -> MemberPlan:
    """The admitted plan of META schema estimator `e` from its checked named values (module note), or its refusal in
    words when no kind lane serves it. Once per META construction."""
    # ---- the E1 kind lanes' dispatch (W1 wires wave 1's, W2 wave 2's: two lines per core/meta_admit_<x>.mojo)
    #     if meta_admit_<x>_serves(e):
    #         return meta_admit_<x>(e, keys, values, nested)
    if meta_admit_vote_serves(e):
        return meta_admit_vote(e, keys, values, nested)
    if meta_admit_boost_serves(e):
        return meta_admit_boost(e, keys, values, nested)
    if meta_admit_search_serves(e):
        return meta_admit_search(e, keys, values, nested)
    if meta_admit_select_serves(e):
        return meta_admit_select(e, keys, values, nested)
    # lane causal (W3; applied by lane wire-core): the seven causal classes (family CAUSAL 54)
    if meta_admit_causal_serves(e):
        return meta_admit_causal(e, keys, values, nested)
    raise Error("NotImplementedError: mojolearn core C API: " + e.name + " is a meta-estimator whose admission the C "
        + "path does not serve yet (its kind's core/meta_admit_<kind>.mojo, lanes E1a-E1d; served: "
        + META_ADMIT_SERVED + ")")


# ------------------------------------------------------------ THE FIT-TIME ADMISSION (lane p3-e0b)


# `meta_admit_renews` (one compare per fit, asked by the shared code) moved unchanged to core/meta_words.mojo (lane
# split-seams-a); imported at the top


def meta_admit_renew(entry: MemberStatePtr, y: MemberMatrix, classes: Int, rows: Int, cols: Int,
                     fit_keys: List[String], fit_values: List[SchemaValue]) raises -> MetaAdmitFit:
    """THE FIT-TIME ADMISSION, ONE ENTRY for every kind (the C owner calls it once per fit of a state
    `meta_admit_renews` names, BEFORE the member fit, after the fit keywords are read): what only the fit knows,
    read as the Python door reads it at every fit. A search is admitted whole again (core/meta_admit_search.mojo
    `meta_search_renew`: the entry's plan and state are swapped for this fit's); a Stacking / Calibrated reads the
    folds given after construction or its SPLIT cv again, a calibrated LabelPropagation its unlabeled marker, a
    MultiOutputClassifier each output's labels (core/meta_admit_vote.mojo `meta_vote_renew`: written into the
    state). The answer (core/meta_admit.mojo `MetaAdmitFit`) hands the fit its labels encoded ONCE (rows x outputs
    class codes, the class count, each output's count) and a group splitter's groups; the C owner keeps it alive
    through the fit and keeps its labels as the fit's (RESULT p3-e0b WIRING LINES). Shared parts: core/meta_admit.mojo
    `meta_admit_encode`, `meta_admit_encode_outputs`, `meta_admit_folds`, `meta_admit_groups`."""
    if meta_search_renews(entry[].plan):
        return meta_search_renew(entry, y, classes, rows, cols, fit_keys, fit_values)
    if meta_rfe_renews(entry[].plan):
        return meta_rfe_renew(entry, y, classes, rows, cols, fit_keys, fit_values)
    return meta_vote_renew(entry, y, classes, rows, cols, fit_keys, fit_values)


def meta_rfe_renew(entry: MemberStatePtr, y: MemberMatrix, classes: Int, rows: Int, cols: Int,
                   fit_keys: List[String], fit_values: List[SchemaValue]) raises -> MetaAdmitFit:
    """THE FIT-TIME ADMISSION OF AN RFE OVER A SEARCH (lane w4-core-owed; parity_a meta2 rows 11, 13; scikit-learn's
    RFE fits a clone of its estimator at each fit, and a search reads its grid, cv and labels at its fit): the search
    state the RFE was made with (its "estimator" value: the search's settings are its state's, read at this fit, so it
    must still be live) admitted again for THIS fit (model_selection/meta_admit_search.mojo `meta_search_nested_plan`:
    the search's own admission, its plan minted, the search's state untouched; its labels encoded once into the
    answer, the codes the RFE's fit takes), the RFE admitted again over that plan (model_selection/meta_admit_select
    .mojo `meta_admit_rfe_over`: the same words, a dotted getter's leaf importance word set in the new plan), then THE
    SWAP (`meta_renew_state`: a NEW RFE state, the old one freed with its plan store entry). Once per RFE fit: one
    search admission (its candidates' metadata), one RFE admission, one NEW and one FREE; nothing per round or row."""
    ref record = entry[].record
    ref e = schema_estimator_ref(record.index)[]
    var handle = 0
    for i in range(len(record.keys)):  # small-loop(the RFE's named values)
        if record.keys[i] == "estimator" and record.values[i].kind == SCHEMA_VALUE_ESTIMATOR:
            handle = Int(record.values[i].integer)
    if handle == 0:
        raise Error("RuntimeError: mojolearn core C API: the RFE holds no search estimator to admit at its fit")
    # w7-audit: the RFE HOLDS its search (core/member_state_ops.mojo `member_state_hold_callers`), so a C free of the
    # search handle (a garbage-collected adapter's finalizer, in any order) is deferred and the entry is read here
    # free-pending (`member_state_find_held`; was `member_state_find`, which refused it). Refused only when no holder
    # kept it (a state made before the hold, or a handle that never named a live search)
    var search: MemberStatePtr
    try:
        search = member_state_find_held(handle)
    except:
        raise Error("ValueError: mojolearn core C API: the search given to this RFE was freed; RFE admits its search "
                    + "again at each fit (scikit-learn fits a clone of it), so keep the search's handle alive while "
                    + "the RFE fits")
    var fit = MetaAdmitFit()
    var minted = MemberPlan()
    var index = 0
    var name = String("")
    var keys = List[String]()
    var values = List[SchemaValue]()
    # w7-audit: the search's entry is READ under its own lock, taken as the search's own fit takes it
    # (capi/mojolearn_core_capi.mojo: ProcessLockScope(process_lock, record.mask, state_lock)), held for the read only
    # (its admission and its record's values), never across the RFE's admission or fit; a concurrent fit of the search
    # swaps its plan and record under the same lock
    with ProcessLockScope(search[].process_lock, search[].record.mask, search[].state_lock):
        if search[].plan.family != MEMBER_FAMILY_ENSEMBLE or (search[].plan.kind != META_SEARCH_CLASSIFIER
                                                              and search[].plan.kind != META_SEARCH_REGRESSOR):
            raise Error("RuntimeError: mojolearn core C API: the RFE's estimator " + search[].record.name
                        + " is no longer a search")
        minted = meta_search_nested_plan(search, y, classes, rows, cols, fit_keys, fit_values, fit)
        index = search[].record.index
        name = search[].record.name.copy()
        keys = search[].record.keys.copy()
        values = search[].record.values.copy()
    var mask = 0
    try:
        mask = member_kind_capabilities(minted)
    except error:
        meta_admit_release(minted)
        raise error^
    var clone = MetaNested(minted.copy(), mask)
    clone.index = index
    clone.name = name^
    clone.keys = keys^
    clone.values = values^
    clone.owned.append(meta_admit_handle(minted))  # the RFE's plan store entry adopts it (`meta_admit_plan`)
    var nested = List[MetaNested]()
    var plan = MemberPlan()
    try:
        plan = meta_admit_rfe_over(e, record.keys, record.values, clone^, nested)
    except error:
        # w7-audit: a refusal before the admission's tail took the clone (`nested` still empty) leaves the minted
        # search plan's store entry to this caller (from the tail on, `meta_admit_plan` / its release frees it)
        if len(nested) == 0:
            meta_admit_release(minted)
        raise error^
    meta_renew_state(entry, plan)
    return fit^


# ------------------------------------------------------------ THE RESULT ATTRIBUTES (lane p3-e0b)


def meta_admit_result(entry: MemberStatePtr, name: String) raises -> List[ResultArray]:
    """A fitted meta-estimator's RESULT attribute `name` (the C entry `mojolearn_estimator_result`, RESULT p3-e0b
    WIRING LINES): a search's PACK attributes (cv_results_, best_params_, best_index_, best_score_, best_estimator_,
    n_splits_, multimetric_: core/meta_admit_search.mojo `meta_search_attribute`), every other META kind's
    handle-valued attributes (estimators_, named_estimators_, final_estimator_, calibrated_classifiers_, estimator_,
    imputation_sequence_, initial_imputer_: core/meta_admit_result.mojo `meta_nested_result`), each handle a NEW state
    the caller owns. Refused in Python's words for an attribute the class does not have. Once per read."""
    ref plan = entry[].plan
    var index = entry[].record.index
    if index < 0 or schema_estimator_ref(index)[].family != MEMBER_FAMILY_ENSEMBLE:
        raise Error("AttributeError: mojolearn core C API: " + entry[].record.name + " keeps no RESULT attribute ("
            + name + "): mojolearn_estimator_result reads a meta-estimator's")
    if plan.family == MEMBER_FAMILY_ENSEMBLE and len(plan.params) > 0:
        var kind = Int(plan.params[0])
        if kind == META_SEARCH_CLASSIFIER or kind == META_SEARCH_REGRESSOR:
            return meta_search_attribute(entry, name)
    return meta_nested_result(entry, name)
