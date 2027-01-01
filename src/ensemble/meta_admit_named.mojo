# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
from core.abi.abi_core import MemberPlan
from core.member_schema_types import SchemaValue, SchemaEstimator
from ensemble.meta_admit import MetaNested
# ---- the E1 kind lanes' imports (W1 / W2 add one line per core/meta_admit_<x>.mojo; wave 1 wired by lane p3-e0b,
#      the owner of this file, from the four lanes' WIRING LINES)
from ensemble.meta_admit_vote import meta_admit_vote_serves, meta_admit_vote, meta_vote_renews, meta_vote_renew
from ensemble.meta_admit_vote import meta_multi_label_one  # lane w708c
from ensemble.meta_admit_boost import meta_admit_boost_serves, meta_admit_boost
from model_selection.meta_admit_search import (
    meta_admit_search_serves, meta_admit_search, meta_search_renews, meta_search_renew, meta_search_attribute,
)
from ensemble.meta_admit_result import meta_nested_result
from core.result_store import ResultArray
from ensemble.ensemble_member import META_SEARCH_CLASSIFIER, META_SEARCH_REGRESSOR
from model_selection.meta_admit_select import meta_admit_select_serves, meta_admit_select
from core.abi.abi_core import MemberMatrix
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.member_schema_cache import schema_estimator_ref
from core.member_state_table import MemberStatePtr
from ensemble.meta_admit import MetaAdmitFit
from ensemble.meta_admit_causal import meta_admit_causal_serves, meta_admit_causal  # lane causal (W3)
from ensemble.meta_admit_pipeline import meta_admit_pipeline_serves, meta_admit_pipeline  # lane w25-pipeline
from ensemble.meta_admit_union import meta_admit_union_serves, meta_admit_union  # lane w25-pipeline
from ensemble.meta_admit_union import meta_columns_renew, meta_nested_columns_renew  # lane w28-compose
from core.meta_words import meta_columns_renews, meta_pipe_renews, meta_nested_names_renews
from ensemble.meta_admit_pipeline import meta_pipe_renew  # lane w28-compose
from ensemble.meta_admit_ttr import meta_admit_ttr_serves, meta_admit_ttr  # lane w25-pipeline
from ensemble.meta_admit_more import meta_admit_more_serves, meta_admit_more, meta_more_renew  # lane w550-a7
from ensemble.meta_admit_more import meta_more_over_search  # lane w965a
from model_selection.meta_admit_search import (  # one output of a MultiOutputClassifier; a calibration's folds (lane w973)
    meta_output_plan, meta_search_handed_plan, MetaHanded, HANDS_CODES, meta_calibrated_folds,
)
# lane w973: the label -1 as "no label" to the estimator below
from core.meta_words import meta_unlabelled_class, META_CHAIN_CLASSIFIER, META_PIPE_CLASSIFIER
# lane w983: the folds given after construction to a chain or a tuned threshold (`_cv_folds_given`)
from core.meta_words import meta_chain_kind, META_TUNED_THRESHOLD
# lane w983: the numbers of the labels, for a step below that reads y as numbers (`_values_given`)
from core.meta_words import META_PARAM_RENEW_VALUES, meta_iterimp_renews
from ensemble.ensemble_member import values_form, meta_state_label_values, VALUES_NUMBERS
from core.member_label_texts import member_label_values
from ensemble.meta_admit_pipeline import meta_label_texts_refused
from core.meta_words import META_PIPE_REGRESSOR, META_UNION, META_COLUMNS
from ensemble.ensemble_member import meta_state_cv_folds
from ensemble.meta_admit import meta_admit_folds
from ensemble.meta_unlabelled import meta_semi_admit
from ensemble.meta_admit import meta_admit_encode_outputs
from ensemble.meta_admit_vote import meta_calibrated_semi
from ensemble.ensemble_member import (
    meta_plan_semi, meta_plan_frozen_answers, meta_state_first_plan, meta_state_base_count, meta_state_kepts,
    meta_state_chain_codes, SEMI_NONE, SEMI_ENDS, SEMI_CALIBRATED,
)
# lane w971: A FROZEN CLASSIFIER'S CLASSES compared with those of the fit's y (`_carrier_marked`, `_frozen_renew`)
from ensemble.meta_frozen_admit import (
    meta_frozen_compares, meta_frozen_below, meta_frozen_admit, meta_outputs_admit, meta_labels_encode,
)
from ensemble.meta_admit_vote import meta_same_classes, meta_frozen_refusal
from ensemble.ensemble_member import meta_state_frozen_take, meta_state_base_answers
from core.meta_words import META_SELF_TRAINING, META_FIXED_THRESHOLD
from ensemble.ensemble_member import META_CALIBRATED
from model_selection.msel_search_run import msel_keeps_classes
from core.meta_words import meta_more_renews  # lane w550-a7: the threshold classifiers' labels at fit
from core.meta_words import meta_admit_renews  # lane split-seams-a (moved unchanged)
# lane w4-core-owed: THE FIT-TIME ADMISSION OF AN RFE OVER A SEARCH
from core.meta_words import meta_rfe_renews, meta_admit_handle
from core.abi.abi_core import member_kind_capabilities
from core.member_schema_types import SCHEMA_VALUE_ESTIMATOR
from core.member_state_table import member_state_find, member_state_find_held
from core.process_lock import ProcessLockScope  # w7-audit: the search's entry read under its own lock
from ensemble.meta_admit import meta_admit_release
from model_selection.meta_admit_search import meta_search_nested_plan, meta_renew_state
from model_selection.meta_admit_select import meta_admit_rfe_over
# lane w550-a2: THE FIT-TIME ADMISSION OF RFECV AND SEQUENTIALFEATURESELECTOR (`_selector_renew`)
from model_selection.meta_admit_select import selector_mode, meta_admit_selector_over
from model_selection.meta_admit_select import selector_carrier_keys  # lane w550-a2a: one body
from x_prep.rfe_fit_words import RFE_MODE_CV
from core.meta_words import META_RFE_RENEW_SEARCH, META_RFE_RENEW_CARRIER  # lane w931a
from ensemble.ensemble_member import meta_state_prefit_fit  # lane w931: SelectFromModel(prefit=True)
from ensemble.ensemble_member import meta_plan_give, meta_plan_given_member  # lane w931a: THE GIVEN ESTIMATORS
from model_selection.meta_admit_search import meta_selector_carrier
from ensemble.meta_admit import meta_nested_of_handle, meta_nested_release
from core.member_schema import schema_find
# lane w22-meta: THE NESTED SEARCH RENEW of every carrier
from model_selection.meta_admit_search import meta_search_fresh_plan
from model_selection.meta_admit_search import _candidate_carries, _candidate_renewed  # `_estimator_fresh`
# lane w35-core: a carrier's copy and renew (one body with an IterativeImputer's per-step renew)
from model_selection.meta_admit_search import meta_carrier_copy_renewed
from core.meta_words import (
    meta_carrier_renews, meta_vote_renews, META_PARAM_RENEW_NESTED, META_PARAM_COUNT, META_PARAM_SERVING,
    meta_carrier_compares, META_PARAM_RENEW_COMPARED,  # lane w971
)
from ensemble.ensemble_member import (
    meta_plan_clone, meta_plan_release, meta_plan_search_sources, meta_plan_nested_renew, meta_plan_adopt,
    meta_plan_nested_carriers,  # lane w24-audit: THE NESTED SEARCH RENEW, carriers deep
    META_ADA_CLASSIFIER,
    meta_state_output_plans, META_MULTI_CLASSIFIER, META_OVR, META_VOTE_CLASSIFIER, META_STACK_CLASSIFIER, META_BAG_CLASSIFIER, META_RFE_CLASSIFIER, META_RFE_REGRESSOR,
)
from ensemble.meta_admit import meta_admit_encode
from ensemble.meta_admit import meta_admit_encode_there  # lane w1143: labels in a slot (`_values_given`)
from core.io.io_core import member_is_handoff
from core.member_labels import MEMBER_CLASSES_LABELS
from core.member_labels_types import MemberLabels
from core.member_state_table import MEMBER_STATE_LIBRARY

#: The META classes the kind lanes wired here serve, for the refusal's words (W1 / W2 keep it current).
comptime META_ADMIT_SERVED = ("VotingClassifier, VotingRegressor, StackingClassifier, StackingRegressor, "
    + "OneVsRestClassifier, CalibratedClassifierCV, MultiOutputClassifier, MultiOutputRegressor, BaggingClassifier, "
    + "BaggingRegressor, AdaBoostClassifier, AdaBoostRegressor, GridSearchCV, RandomizedSearchCV, RFE, "
    + "SelectFromModel, RFECV, SequentialFeatureSelector, "
    + "IterativeImputer, LogisticRegressionPropensityModel, IPWEstimator, DRLearner, NearestNeighborMatch, SLearner, "
    + "TLearner, XLearner, Pipeline, FeatureUnion, ColumnTransformer, TransformedTargetRegressor, OneVsOneClassifier, "
    + "OutputCodeClassifier, ClassifierChain, RegressorChain, SelfTrainingClassifier, FixedThresholdClassifier, "
    + "TunedThresholdClassifierCV, FrozenEstimator")


def meta_admit_named(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                     mut nested: List[MetaNested]) raises -> MemberPlan:
    """The admitted plan of META schema estimator `e` from its checked named values (module note), or its refusal in
    words when no kind lane serves it. Once per META construction."""
    # ---- the E1 kind lanes' dispatch (W1 wires wave 1's, W2 wave 2's: two lines per core/meta_admit_<x>.mojo)
    #     if meta_admit_<x>_serves(e):
    #         return meta_admit_<x>(e, keys, values, nested)
    if meta_admit_vote_serves(e):
        return _carrier_marked(meta_admit_vote(e, keys, values, nested), nested)
    if meta_admit_boost_serves(e):
        return _carrier_marked(meta_admit_boost(e, keys, values, nested), nested)
    if meta_admit_search_serves(e):
        return meta_admit_search(e, keys, values, nested)
    if meta_admit_select_serves(e):
        return _carrier_marked(meta_admit_select(e, keys, values, nested), nested)
    # lane causal (W3; applied by lane wire-core): the seven causal classes (family CAUSAL 54)
    if meta_admit_causal_serves(e):
        return _carrier_marked(meta_admit_causal(e, keys, values, nested), nested)
    if meta_admit_pipeline_serves(e):  # lane w25-pipeline: a search step is renewed at each fit (`_carrier_marked`)
        return _carrier_marked(meta_admit_pipeline(e, keys, values, nested), nested)
    if meta_admit_union_serves(e):  # lane w25-pipeline: FeatureUnion, ColumnTransformer
        return _carrier_marked(meta_admit_union(e, keys, values, nested), nested)
    if meta_admit_ttr_serves(e):  # lane w25-pipeline: TransformedTargetRegressor
        return _carrier_marked(meta_admit_ttr(e, keys, values, nested), nested)
    if meta_admit_more_serves(e):  # lane w550-a7: OneVsOne .. FrozenEstimator
        return _carrier_marked(meta_admit_more(e, keys, values, nested), nested)
    raise Error("NotImplementedError: mojolearn core C API: " + e.name + " is a meta-estimator whose admission the C "
        + "path does not serve yet (served: "
        + META_ADMIT_SERVED + ")")


@always_inline
def _search_clone(n: MetaNested) -> Bool:
    """Nested clone `n` is a search of this library made from a state (`source`), not a serving plan: a carrier admits
    it again at each of its fits (`meta_carrier_renew`)."""
    if n.settings_only or n.source == 0 or n.plan.family != MEMBER_FAMILY_ENSEMBLE or len(n.plan.params) != META_PARAM_COUNT:
        return False
    var kind = Int(n.plan.params[0])
    return (kind == META_SEARCH_CLASSIFIER or kind == META_SEARCH_REGRESSOR) and n.plan.params[META_PARAM_SERVING] == 0.0


def _carrier_marked(var plan: MemberPlan, nested: List[MetaNested]) raises -> MemberPlan:
    """THE NESTED SEARCH RENEW's mark (lane w22-meta): a carrier whose nested estimators include a search (`_search_clone`)
    carries META_PARAM_RENEW_NESTED in its NEW word 5 (core/meta_words.mojo `meta_carrier_renews`), so the C owner's fit
    admits it again (`meta_carrier_renew`). An RFE keeps its own renew (`meta_rfe_renews`: its admission over the
    search clone). A plan refused first holds no member (its clones are settings only): unmarked. A carrier of no search
    over a frozen classifier, at any depth, carries META_PARAM_RENEW_COMPARED there instead (lane w971): each of its fits
    compares that classifier's classes with its y's (`_frozen_renew`). Two or three compares per nested estimator, once
    per construction of a meta-estimator; an estimator that nests none never comes here."""
    if plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) != META_PARAM_COUNT or meta_rfe_renews(plan):
        return plan^
    var kind = Int(plan.params[0])
    if kind == META_RFE_CLASSIFIER or kind == META_RFE_REGRESSOR:
        if kind == META_RFE_CLASSIFIER and values_form(plan):
            plan.params[META_PARAM_SERVING] = META_PARAM_RENEW_VALUES  # (lane w983: as below)
        return plan^
    var compares = meta_frozen_compares(kind)
    for u in range(len(nested)):  # small-loop(the nested estimators of one META)
        # lane w24-audit: a nested CARRIER of a search marks this one too (its renew walks down the chain); such a
        # clone was admitted only by a carrier kind (core/meta_admit.mojo `meta_nested_of_state`'s `carrier_ok`)
        var live = not nested[u].settings_only
        # (an IterativeImputer over a search admits it at each of its own steps, from that search's state: this one holds
        # the imputer, which holds the search)
        var searched = _search_clone(nested[u]) or (live and (meta_carrier_renews(nested[u].plan)
                                                              or meta_iterimp_renews(nested[u].plan)))
        # lane w971: a frozen classifier, itself or in a carrier marked for one
        var frozen = not searched and live and (meta_carrier_compares(nested[u].plan)
                                                or (compares and meta_frozen_below(nested[u].plan)))
        if not (searched or frozen):
            continue
        if (kind != META_CALIBRATED or searched) and meta_plan_given_member(meta_admit_handle(plan), u):
            continue  # lane w931a: an estimator used as it was fitted is admitted at no fit
        if searched:
            plan.params[META_PARAM_SERVING] = META_PARAM_RENEW_NESTED
            break
        plan.params[META_PARAM_SERVING] = META_PARAM_RENEW_COMPARED
    if plan.params[META_PARAM_SERVING] == 0.0 and values_form(plan):
        # lane w983: it hands its y on to a Pipeline with a step that reads y as numbers: its fits read the labels' numbers
        plan.params[META_PARAM_SERVING] = META_PARAM_RENEW_VALUES
    return plan^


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
    `meta_admit_encode`, `meta_admit_encode_outputs`, `meta_admit_folds`, `meta_admit_groups`. A ClassifierChain, a
    RegressorChain and a TunedThresholdClassifierCV read the folds given after construction too (`_cv_folds_given`)."""
    var fit = _kind_admit_renew(entry, y, classes, rows, cols, fit_keys, fit_values)
    _cv_folds_given(entry, rows)
    _values_given(entry, y, classes, fit)
    return fit^


def _values_given(entry: MemberStatePtr, y: MemberMatrix, classes: Int, mut fit: MetaAdmitFit) raises:
    """THE NUMBERS OF THIS FIT'S LABELS (lane w983; core/meta_words.mojo `meta_values_tell`), for a state that hands its y
    on to a Pipeline with a step that reads y as numbers: encoded into `fit` where its kind's admission did not (the fit
    takes the codes), and each class's number written into the state (none: a fit on class codes, which are the numbers).
    A Pipeline's own admission wrote its own (`meta_pipe_renew`), a search's too (`meta_search_renew`), and a chain reads
    y's values itself. A text label is refused in Python's float() words. A few compares and a locked read, once per fit
    of a state that is admitted at its fits. (audit w1055a) Or that holds, or hands its y on to, an estimator that reads
    which labels its codes are (UMAP), or a classifier with a class_weight dict keyed by them, told their numbers or their
    texts."""
    var kind = Int(entry[].plan.params[0])
    if (kind == META_PIPE_CLASSIFIER or kind == META_PIPE_REGRESSOR or kind == META_SEARCH_CLASSIFIER
            or kind == META_CHAIN_CLASSIFIER or not values_form(entry[].plan)):
        return
    var values = List[Float64]()
    # (class codes of several outputs are labels to each output, which its admission encoded: `meta_vote_renew`)
    if fit.encoded() or (classes == MEMBER_CLASSES_LABELS and y.given()):
        if not fit.encoded():
            if member_is_handoff(y):  # (lane w1143: the kinds of `meta_y_there` alone are lent one)
                meta_admit_encode_there(entry[].plan.route, y, entry[].record.name, fit)
            elif (kind == META_UNION or kind == META_COLUMNS) and y.cols == 1:
                meta_admit_encode(y, entry[].record.name, fit)  # (every entry that reads y reads classes: `union_mask`)
            elif kind == META_RFE_CLASSIFIER or kind == META_ADA_CLASSIFIER:
                # (no kind of `meta_labels_encode`'s: a selector below which a step reads y as numbers was told the codes)
                if y.cols > 1:
                    meta_admit_encode_outputs(y, entry[].record.name, fit)
                else:
                    meta_admit_encode(y, entry[].record.name, fit)
            else:
                meta_labels_encode(kind, y, entry[].record.name, fit)
        if len(fit.labels) > 0 and values_form(entry[].plan, VALUES_NUMBERS):
            meta_label_texts_refused(fit.labels[0])
        for j in range(len(fit.labels)):  # small-loop(the outputs: one's after another)
            values.extend(member_label_values(fit.labels[j]))
    meta_state_label_values(entry[].state, values^)


def _cv_folds_given(entry: MemberStatePtr, rows: Int) raises:
    """The folds given with mojolearn_estimator_folds to a ClassifierChain, a RegressorChain or a
    TunedThresholdClassifierCV (lane w983: they were kept and never read, so the fit ran its cv parameter's), into the state
    this fit runs on. One length test for a state given none, once per fit."""
    ref record = entry[].record
    if len(record.fold_test_ends) == 0:
        return
    if not (meta_chain_kind(entry[].plan) or Int(entry[].plan.params[0]) == META_TUNED_THRESHOLD):
        return
    var fold_train = List[List[Int32]]()
    var fold_test = List[List[Int32]]()
    meta_admit_folds(record, rows, fold_train, fold_test)
    meta_state_cv_folds(entry[].state, fold_train^, fold_test^)


def _kind_admit_renew(entry: MemberStatePtr, y: MemberMatrix, classes: Int, rows: Int, cols: Int,
                      fit_keys: List[String], fit_values: List[SchemaValue]) raises -> MetaAdmitFit:
    """`meta_admit_renew` by kind."""
    if meta_search_renews(entry[].plan):
        return meta_search_renew(entry, y, classes, rows, cols, fit_keys, fit_values)
    if meta_rfe_renews(entry[].plan):
        return meta_rfe_renew(entry, y, classes, rows, cols, fit_keys, fit_values)
    if meta_carrier_renews(entry[].plan):
        return meta_carrier_renew(entry, y, classes, rows, cols, fit_keys, fit_values)
    if meta_carrier_compares(entry[].plan):
        return _frozen_renew(entry, y, classes, rows, cols, fit_keys, fit_values)  # lane w971
    if meta_columns_renews(entry[].plan) or meta_pipe_renews(entry[].plan) or meta_nested_names_renews(entry[].plan):
        return _composition_renew(entry, y, classes, rows)  # lane w28-compose
    if meta_more_renews(entry[].plan):
        return meta_more_renew(entry, y, classes)  # lane w550-a7: a threshold classifier's labels
    if meta_chain_kind(entry[].plan):
        return MetaAdmitFit()  # (a chain codes y's values itself: `_cv_folds_given` is all its fit reads here)
    if not meta_vote_renews(entry[].plan):
        return MetaAdmitFit()  # lane w983: `meta_values_renews` (its labels: `_values_given`)
    var fit = meta_vote_renew(entry, y, classes, rows, cols, fit_keys, fit_values)
    if Int(entry[].plan.params[0]) == META_MULTI_CLASSIFIER:
        _outputs_frozen(entry, classes, fit)
    return fit^


def _outputs_frozen(entry: MemberStatePtr, classes: Int, mut fit: MetaAdmitFit) raises:
    """A MultiOutputClassifier over a frozen classifier (lane w971; ensemble/meta_frozen_admit.mojo): scikit-learn fits a
    clone of it on each column of y as given, which leaves it as it is, and predicts what it answers, so an output whose y
    holds other classes has the classifier's classes. Its codes stay y's own: no fit below reads them, and the member set
    makes no cover pass over them (`_unit_keeps_classes`). A meta-estimator between the two that reads y's labels itself has
    a plan for each output (`_outputs_renew`). One compare for a leaf base, once per fit; nothing per row.
    Over an estimator that reads the label -1 as no label (lane w973; ensemble/meta_unlabelled.mojo): an output that holds
    -1 has the other classes, and its rows of -1 the code -1; over a calibration of one, each output's is told where -1
    stands among that output's classes, with its fit."""
    var base = MemberPlan()
    var known = meta_state_base_answers(entry[].state, base)
    if len(known) != 1:
        var kepts = List[List[Int]]()
        var ends = meta_semi_admit(meta_state_first_plan(entry[].state), fit, kepts)  # (no labels: a fit on class codes)
        if ends != SEMI_NONE:
            meta_state_kepts(entry[].state, kepts)
        if ends == SEMI_ENDS and len(fit.labels) > 0:
            meta_multi_label_one(entry[].state, fit, classes)  # (the label 1's code moved with the classes)
        return
    if classes != MEMBER_CLASSES_LABELS or len(fit.labels) == 0:
        return
    var kind = Int(base.params[0])
    for j in range(len(fit.labels)):  # small-loop(the outputs)
        if meta_same_classes(known[0], fit.labels[j]):
            continue
        if not (msel_keeps_classes(base) or kind == META_FIXED_THRESHOLD):
            raise Error(meta_frozen_refusal(entry[].record.name, "its estimator reads the labels of y beside the frozen "
                                                                 + "estimator's"))
        if kind == META_FIXED_THRESHOLD and fit.labels[j].count() > 2:
            raise Error("ValueError: Only binary classification is supported. Unknown label type: multiclass")
        fit.labels[j] = known[0].copy()
        if j < len(fit.counts):
            fit.counts[j] = known[0].count()


def _frozen_renew(entry: MemberStatePtr, y: MemberMatrix, classes: Int, rows: Int, cols: Int,
                  fit_keys: List[String], fit_values: List[SchemaValue]) raises -> MetaAdmitFit:
    """THE FIT-TIME ADMISSION of a meta-estimator over frozen classifiers and no search (lane w971): its kind's own when it
    has one, y's labels encoded once (the fit takes the codes), then the comparison of the classes, whose words its entry
    and its state keep for this fit (ensemble/meta_frozen_admit.mojo). Nothing is copied and no state is made, but for a
    MultiOutputClassifier whose outputs need a plan each (`_outputs_renew`). Once per fit: one encode, which the C owner's
    fit then does not make, and the comparison's locked reads and writes."""
    ref name = entry[].record.name
    var fit = MetaAdmitFit()
    var kind = Int(entry[].plan.params[0])
    if kind == META_MULTI_CLASSIFIER:
        return _outputs_renew(entry, y, classes, rows, cols, fit_keys, fit_values)
    if meta_vote_renews(entry[].plan):
        fit = meta_vote_renew(entry, y, classes, rows, cols, fit_keys, fit_values)
    elif (meta_columns_renews(entry[].plan) or meta_pipe_renews(entry[].plan)
          or meta_nested_names_renews(entry[].plan)):
        fit = _composition_renew(entry, y, classes, rows)
    if classes == MEMBER_CLASSES_LABELS and y.given() and not fit.encoded():
        meta_labels_encode(kind, y, name, fit)
    var handle = meta_admit_handle(entry[].plan)
    if kind == META_CHAIN_CLASSIFIER and classes == 0 and y.given() and y.cols == 1:
        # lane w973: a chain reads y's values and codes each output itself: the one output's labels, for the comparison alone
        var column = MetaAdmitFit()
        meta_admit_encode(y, name, column)
        _ = meta_frozen_admit(entry[].plan, handle, column.labels, name)
    else:
        _ = meta_frozen_admit(entry[].plan, handle, fit.labels, name)
    meta_state_frozen_take(entry[].state, handle)
    if kind == META_CALIBRATED:
        # (the words just taken are the comparison's: where -1 is no label to its estimator is said again)
        meta_calibrated_semi(entry[].state, y, classes == MEMBER_CLASSES_LABELS and y.given(), name, fit)
    _estimator_classes(entry, y, classes, fit)
    return fit^


def _outputs_renew(entry: MemberStatePtr, y: MemberMatrix, classes: Int, rows: Int, cols: Int,
                   fit_keys: List[String], fit_values: List[SchemaValue]) raises -> MetaAdmitFit:
    """A MultiOutputClassifier over a meta-estimator that reads y's labels itself and ends in a frozen classifier (a
    self-training, a tuned threshold, a vote; `meta_carrier_compares`). Where every output holds the classes that classifier
    was fitted on, or all hold the same ones and its meta-estimator answers them, one plan serves all, as it stands.
    Otherwise (lane w973; refused until then) each output has its own (`_outputs_planned`), in a new state of a copy of
    this one's entry, which owns them: scikit-learn fits a clone per output. Once per fit: the outputs' encode and a
    compare of their classes; for other classes one plan copy per output, one NEW and one FREE."""
    ref name = entry[].record.name
    var fit = meta_vote_renew(entry, y, classes, rows, cols, fit_keys, fit_values)
    var base = MemberPlan()
    var known = meta_state_base_answers(entry[].state, base)
    var alike = True
    for j in range(len(fit.labels)):  # small-loop(the outputs)
        alike = alike and meta_same_classes(fit.labels[0], fit.labels[j]) and (
            len(known) != 1 or meta_same_classes(known[0], fit.labels[j]))
    if alike and meta_state_base_count(entry[].state) < 2:
        meta_outputs_admit(entry[].plan, meta_admit_handle(entry[].plan), fit.labels, name)
        return fit^
    _state_fresh(entry)
    meta_multi_label_one(entry[].state, fit, classes)  # (the new state's own; y stays encoded once: `fit`)
    if len(fit.labels) == 0:
        return fit^  # (codes: one plan, not an earlier fit's)
    return _outputs_planned(entry, 0, fit^, classes, rows, cols, fit_keys, fit_values)


def _state_fresh(entry: MemberStatePtr) raises:
    """`entry` on a new state of a copy of its own plan entry, which owns the plans this fit adopts: no plan of an earlier
    fit is left. One copy, one NEW and one FREE; once per fit of a state whose outputs may need a plan each."""
    var plan = entry[].plan.copy()
    plan.params[1] = Float64(meta_plan_clone(meta_admit_handle(entry[].plan), True))
    meta_renew_state(entry, plan)


def _outputs_planned(entry: MemberStatePtr, source: Int, var own: MetaAdmitFit, classes: Int, rows: Int, cols: Int,
                     fit_keys: List[String], fit_values: List[SchemaValue]) raises -> MetaAdmitFit:
    """THE OUTPUT PLANS of a MultiOutputClassifier's new state: each output's labels read once by the caller (`own`, a
    `meta_vote_renew`'s: rows x outputs codes, each output's count), then its base (the search of state `source`, or with
    0 any other meta-estimator) admitted once per output over that output's labels, or its codes when the fit was given
    codes; each plan store entry adopted by the state's entry (freed with it), the state's base plans one per output (ensemble/ensemble_member.mojo
    `meta_state_output_plans`). Once per such fit: one admission an output."""
    ref name = entry[].record.name
    var base = meta_state_first_plan(entry[].state)
    var outputs = len(own.counts) if len(own.counts) > 0 else 1
    var plans = List[MemberPlan](capacity=outputs)
    var masks = List[Int](capacity=outputs)
    var minted_handles = List[Int]()
    try:
        for j in range(outputs):  # small-loop(the outputs: one admission each, once per fit)
            var minted = MemberPlan()
            if classes == MEMBER_CLASSES_LABELS and j < len(own.labels):
                # lane w965a: the output's labels, as the estimator on its own reads them (was their codes: a frozen
                # classifier's classes were not compared, and a scorer's label 1 was read as the code 1)
                minted = meta_output_plan(base, source, j, own, rows, cols, fit_keys, fit_values, name)
            else:
                var count = own.counts[j] if len(own.counts) > 0 else max(classes, 0)
                var inner = MetaAdmitFit()
                minted = meta_search_fresh_plan(source, MemberMatrix(), count, rows, cols, fit_keys, fit_values, inner,
                                                name)
            minted_handles.append(meta_admit_handle(minted))
            masks.append(member_kind_capabilities(minted))
            plans.append(minted^)
        meta_plan_adopt(meta_admit_handle(entry[].plan), minted_handles)
    except error:
        for h in range(len(minted_handles)):  # small-loop(the outputs' plans minted before the refusal)
            meta_plan_release(minted_handles[h])
        raise error^
    meta_state_output_plans(entry[].state, plans^, masks^)
    meta_multi_label_one(entry[].state, own, classes)  # (lane w708c) on the outputs' own plans
    return own^


def _chain_planned(entry: MemberStatePtr, y: MemberMatrix, rows: Int, cols: Int, fit_keys: List[String],
                   fit_values: List[SchemaValue]) raises:
    """THE OUTPUT PLANS of a ClassifierChain of several outputs, some of which hold the label -1, over a search or a
    calibration that ends in an estimator that reads it as no label: scikit-learn's chain fits a clone on each output's
    column as given, so each output's estimator is admitted on that output's labels, which say where -1 stands among them
    (`meta_output_plan`; the new state's entry adopts the plans, one an output in y's order). Where the chain
    cross-validates its columns by probabilities or decisions, `cross_val_predict` codes y before it fits the folds, so to
    them -1 is a class like any other: a second plan an output, admitted on codes. The chain's fit codes y itself, so the
    codes made here are read for their labels alone.
    A CHAIN OVER A SEARCH, whatever y holds (lane w978; round r51, identity.w975.chain-fold-lacks-classes: refused "member
    ABI: scorer 'neg_mean_squared_error' does not score this kind of estimator"): the one plan a chain of several outputs
    had for its search was admitted on y's two columns with no class count (a chain codes each output itself), so that
    search knew no labels, and a scorer that reads them (a regression metric on the labels' values, the label 1 of a
    binary one) had none to read. scikit-learn fits a clone of the search on each output's column as given, so each
    output's search is admitted on that output's labels, as a MultiOutputClassifier's is (`_outputs_planned`), and its
    folds' on codes where the chain fills its columns by probabilities or decisions.
    Nothing for any other chain but the walk of `meta_plan_semi` and one read of its entry's searches; once per such
    fit, one encode and one admission (or two) an output."""
    ref name = entry[].record.name
    var base = meta_state_first_plan(entry[].state)
    var holder = 0
    var semi = meta_plan_semi(base, holder)
    var handle = meta_admit_handle(entry[].plan)
    var pairs = meta_plan_search_sources(handle)
    var source = pairs[1] if len(pairs) >= 2 else 0
    if source != 0 and member_state_find_held(source)[].library != MEMBER_STATE_LIBRARY:
        return  # a search the other library made keeps its clone
    if semi != SEMI_ENDS and semi != SEMI_CALIBRATED and source == 0:
        return
    var own = MetaAdmitFit()
    meta_admit_encode_outputs(y, name, own)
    var given = own.labels.copy()  # each output's labels, -1 among them
    var marked = False
    for j in range(len(given)):  # small-loop(the outputs)
        marked = marked or meta_unlabelled_class(given[j]) >= 0
    if not marked and source == 0:
        return
    _cv_folds_given(entry, rows)  # (whether the chain cross-validates its columns is asked next)
    var coded = meta_state_chain_codes(entry[].state)
    var plans = List[MemberPlan](capacity=2 * len(given))
    var masks = List[Int](capacity=2 * len(given))
    var minted_handles = List[Int]()
    try:
        for turn in range(2 if coded else 1):  # small-loop(the members' plans, then their folds')
            for j in range(len(given)):  # small-loop(the outputs: one admission each)
                var minted = MemberPlan()
                if turn == 0:
                    minted = meta_output_plan(base, source, j, own, rows, cols, fit_keys, fit_values, name, True)
                elif source != 0:
                    var handed = MetaHanded()
                    handed.classes.append(given[j].copy())
                    handed.how = HANDS_CODES
                    var inner = MetaAdmitFit()
                    minted = meta_search_handed_plan(source, MemberMatrix(), given[j].count(), rows, cols, fit_keys,
                                                     fit_values, inner, name, True, False, handed)
                else:
                    var inner = MetaAdmitFit()
                    minted = base.copy()
                    minted.params[1] = Float64(meta_carrier_copy_renewed(base, False, MemberMatrix(), given[j].count(),
                                                                         rows, cols, fit_keys, fit_values, name, inner,
                                                                         True))
                minted_handles.append(meta_admit_handle(minted))
                masks.append(member_kind_capabilities(minted))
                plans.append(minted^)
        meta_plan_adopt(handle, minted_handles)
    except error:
        for h in range(len(minted_handles)):  # small-loop(the plans minted before the refusal)
            meta_plan_release(minted_handles[h])
        raise error^
    meta_state_output_plans(entry[].state, plans^, masks^)


def _estimator_classes(entry: MemberStatePtr, y: MemberMatrix, classes: Int, mut fit: MetaAdmitFit) raises:
    """The kinds whose `classes_` are their one estimator's (scikit-learn: SelfTrainingClassifier and the threshold
    classifiers), after the comparison: over a frozen classifier of other classes than y's the fit is of that
    classifier's, its codes still y's own (the member places them: `MetaPlanSlot.search_from`). Once per fit of these."""
    if meta_more_renews(entry[].plan):
        # lane w965a: a threshold classifier over a search reads its labels' values too (pos_label's class, a scorer's
        # label 1: they were left out, and predict refused every pos_label)
        meta_more_over_search(entry, y, classes, fit)
    elif Int(entry[].plan.params[0]) == META_SELF_TRAINING or Int(entry[].plan.params[0]) == META_PIPE_CLASSIFIER:
        # (lane w973: a Pipeline's classes are its last step's: a self-training over a frozen classifier there was answered
        # in y's own)
        var known = meta_plan_frozen_answers(entry[].plan)
        if len(known) == 1 and len(fit.labels) == 1 and not meta_same_classes(known[0], fit.labels[0]):
            fit.labels[0] = known[0].copy()


def _composition_renew(entry: MemberStatePtr, y: MemberMatrix, classes: Int, rows: Int) raises -> MetaAdmitFit:
    """THE COMPOSITIONS' FIT-TIME ADMISSION (lane w28-compose; their marks in NEW word 3, core/meta_words.mojo
    META_PARAM_KIND_RENEW, so they live beside a nested search's word 5): a ColumnTransformer's own columns by name
    (`meta_columns_renew`), a nested ColumnTransformer by name on the carrier's X (`meta_nested_columns_renew`), a
    classifier Pipeline's labels' values for a step that reads y as numbers (`meta_pipe_renew`, whose encoded labels the
    fit takes). Once per fit: each only when its mark is set."""
    if meta_columns_renews(entry[].plan):
        _ = meta_columns_renew(entry)
    if meta_nested_names_renews(entry[].plan):
        meta_nested_columns_renew(entry)
    if meta_pipe_renews(entry[].plan):
        return meta_pipe_renew(entry, y, classes, rows)
    return MetaAdmitFit()


# (lane w35-core: `_nested_y`, `_CARRIER_DEPTH` and `_renew_carriers_deep` moved unchanged to
# model_selection/meta_admit_search.mojo, `meta_carrier_nested_y` and the walk there, with this kind's copy-and-renew of
# its entry, `meta_carrier_copy_renewed`: one body for a carrier's fit and an IterativeImputer's per-step renew)


def meta_carrier_renew(entry: MemberStatePtr, y: MemberMatrix, classes: Int, rows: Int, cols: Int,
                       fit_keys: List[String], fit_values: List[SchemaValue]) raises -> MetaAdmitFit:
    """THE NESTED SEARCH RENEW OF A CARRIER (lane w22-meta; was refused at construction: "this meta-estimator admits
    nothing at its fit, so it would fit the search's last candidates"): a Voting, Stacking, Bagging, OneVsRest,
    MultiOutput, CalibratedClassifierCV, selector or causal learner one of whose nested estimators is a search
    (`meta_carrier_renews`). At each of its fits, BEFORE the member fit: a deep copy of the carrier's own plan entry
    (core/ensemble_member.mojo `meta_plan_clone`: every nested clone as its construction made it, so no nested handle
    need still be live), each nested search plan in it replaced by the search admitted again for THIS fit from the state
    it was cloned from (`meta_plan_search_sources`; model_selection/meta_admit_search.mojo `meta_search_fresh_plan`, the
    one body an RFE's renew and a search over a search use) with the y the carrier hands it (`meta_carrier_nested_y`),
    as scikit-learn fits a clone of the search inside the carrier (`meta_plan_nested_renew`; the copy and renew are
    model_selection/meta_admit_search.mojo `meta_carrier_copy_renewed`, lane w35-core), then THE SWAP
    (model_selection/meta_admit_search.mojo `meta_renew_state`: a NEW state of the copy, the old state and entry go),
    then the carrier's own fit-time admission when it has one (a Stacking's or Calibrated's folds, a
    MultiOutputClassifier's labels: `meta_vote_renew`). The carrier HOLDS its searches (core/member_state_ops.mojo
    `member_state_hold_callers`). Once per carrier fit: one plan copy and one search admission per nested search
    (metadata), one NEW and one FREE; nothing per round or row. A search the other library made keeps its clone (its
    plan store entry is that library's: open doubt)."""
    ref record = entry[].record
    var kind = Int(entry[].plan.params[0])
    var fit = MetaAdmitFit()
    var multi = kind == META_MULTI_CLASSIFIER
    var multi_source = 0
    if multi:
        # a MultiOutputClassifier's base search is admitted once per OUTPUT after the outputs' labels are read
        # (below); the copy keeps its clone, which the output plans replace in the new state (the copy's sources are
        # its entry's: read here, before the copy)
        var pairs = meta_plan_search_sources(meta_admit_handle(entry[].plan))
        if len(pairs) >= 2 and member_state_find_held(pairs[1])[].library == MEMBER_STATE_LIBRARY:
            multi_source = pairs[1]
    var copy = meta_carrier_copy_renewed(entry[].plan, multi, y, classes, rows, cols, fit_keys, fit_values,
                                         record.name, fit, True)
    try:
        if not multi:  # (each output's own: `meta_output_plan`)
            meta_calibrated_folds(entry[].plan, copy, y, classes, rows, cols, fit_keys, fit_values, record.name)
        # lane w931a: a Stacking(cv='prefit') whose final estimator is a search hands its fitted bases to the new state
        # (they were lost at the swap, and the fit was refused as given unfitted estimators)
        meta_plan_give(copy, entry[].state, List[MemberLabels](), True)
    except error:
        meta_plan_release(copy)
        raise error^
    var plan = entry[].plan.copy()
    plan.params[1] = Float64(copy)
    meta_renew_state(entry, plan)
    if multi and (multi_source != 0 or (classes == MEMBER_CLASSES_LABELS and y.given())):
        # (over any other meta-estimator with a search below it too: lane w973, whose nested searches are admitted there)
        var own = meta_vote_renew(entry, y, classes, rows, cols, fit_keys, fit_values)
        return _outputs_planned(entry, multi_source, own^, classes, rows, cols, fit_keys, fit_values)
    if kind == META_CHAIN_CLASSIFIER and classes == 0 and y.given() and y.cols > 1:
        _chain_planned(entry, y, rows, cols, fit_keys, fit_values)
        return fit^  # (its fit codes y's values itself)
    if meta_vote_renews(entry[].plan):
        # the carrier's own fit-time admission on the new state (folds, a SPLIT cv, a LabelPropagation base's marker,
        # a MultiOutputClassifier's per-output labels); its labels win when it encoded any
        var own = meta_vote_renew(entry, y, classes, rows, cols, fit_keys, fit_values)
        if len(own.labels) > 0:
            return own^
    # lane w28-compose: a composition with its own fit-time marks (word 3) that ALSO nests a search (word 5): its own
    # renew on the new state
    if meta_columns_renews(entry[].plan) or meta_pipe_renews(entry[].plan) or meta_nested_names_renews(entry[].plan):
        var own = _composition_renew(entry, y, classes, rows)
        if len(own.labels) > 0:
            return own^
    _estimator_classes(entry, y, classes, fit)
    return fit^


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
    var renews = entry[].plan.params[2]  # what this selector's fit admits, said once by its admission (lane w931a)
    if renews != META_RFE_RENEW_SEARCH:
        if renews == META_RFE_RENEW_CARRIER:
            return _selector_renew(entry, handle, y, classes, rows, cols, fit_keys, fit_values)
        # lane w931: SelectFromModel(prefit=True) fits nothing, whatever its estimator is (a search too): the fit takes
        # the adopted estimator's classes
        var adopted = MetaAdmitFit()
        meta_state_prefit_fit(entry[].state, rows, adopted)
        if adopted.encoded() and len(record.labels) > 0:
            # the record holds them since the adoption, or since its load (whose member state knows codes alone)
            adopted.labels = record.labels.copy()
        return adopted^
    if handle == 0:
        raise Error("RuntimeError: mojolearn core C API: the RFE holds no search estimator to admit at its fit")
    var fit = MetaAdmitFit()
    var clone = _estimator_fresh(handle, y, classes, rows, cols, fit_keys, fit_values, String("RFE"), fit)
    var kept = clone.plan.copy()
    var nested = List[MetaNested]()
    var plan = MemberPlan()
    try:
        plan = meta_admit_rfe_over(e, record.keys, record.values, clone^, nested)
    except error:
        # w7-audit: a refusal before the admission's tail took the clone (`nested` still empty) leaves the minted
        # search plan's store entry to this caller (from the tail on, `meta_admit_plan` / its release frees it)
        if len(nested) == 0:
            meta_admit_release(kept)
        raise error^
    meta_renew_state(entry, plan)
    return fit^


def _estimator_fresh(handle: Int, y: MemberMatrix, classes: Int, rows: Int, cols: Int, fit_keys: List[String],
                     fit_values: List[SchemaValue], owner: String, mut fit: MetaAdmitFit) raises -> MetaNested:
    """A selector's estimator, the state `handle`, as THIS fit of the selector `owner` fits it: a search admitted again
    (its labels encoded into `fit`, the codes the selector's fit takes); a meta-estimator over a search cloned, with
    every search below it admitted again (`_candidate_renewed`, the one body with a search's candidate); any other
    estimator cloned. Its plan store entry is the clone's (`owned`): the selector's plan adopts it, or the caller releases
    it. Once per fit of a selector over a search.

    w7-audit: the selector HOLDS its search (core/member_state_ops.mojo `member_state_hold_callers`), so a C free of the
    search handle (a garbage-collected adapter's finalizer, in any order) is deferred and the entry is read
    free-pending; read under its own lock for the admission only. ONE BODY (lane w22-meta): the read and the
    admission are model_selection/meta_admit_search.mojo `meta_search_fresh_plan`, which every carrier's renew and a
    search over a search share; a freed search is refused in that body's words, with `owner` as its owner."""
    var given = member_state_find_held(handle)
    var kind = given[].plan.kind
    if given[].plan.family != MEMBER_FAMILY_ENSEMBLE or (kind != META_SEARCH_CLASSIFIER
                                                         and kind != META_SEARCH_REGRESSOR):
        var carried = meta_nested_of_handle(handle, 0, True, True)
        try:
            if _candidate_carries(carried):
                _candidate_renewed(carried, y, classes, rows, cols, fit_keys, fit_values, owner)
        except error:
            meta_nested_release(carried)
            raise error^
        return carried^
    # (each round's fit of the search is given its own seeds; every round hands it all of y, in the codes `fit` answers)
    var minted = meta_search_fresh_plan(handle, y, classes, rows, cols, fit_keys, fit_values, fit, owner, True, True)
    var index = 0
    var name = String("")
    var keys = List[String]()
    var values = List[SchemaValue]()
    try:
        var search = member_state_find_held(handle)
        with ProcessLockScope(search[].process_lock, search[].record.mask, search[].state_lock):
            index = search[].record.index
            name = search[].record.name.copy()
            keys = search[].record.keys.copy()
            values = search[].record.values.copy()
    except error:
        meta_admit_release(minted)
        raise error^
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
    clone.source = handle  # (lane w983: a fitted RFE over a search nested in another meta-estimator: admitted again there)
    clone.owned.append(meta_admit_handle(minted))  # the selector's plan store entry adopts it (`meta_admit_plan`)
    return clone^


def _selector_renew(entry: MemberStatePtr, handle: Int, y: MemberMatrix, classes: Int, rows: Int, cols: Int,
                    fit_keys: List[String], fit_values: List[SchemaValue]) raises -> MetaAdmitFit:
    """THE FIT-TIME ADMISSION OF RFECV AND SEQUENTIALFEATURESELECTOR (lane w550-a2): their cross-validation is the
    search kind's, so each fit admits it as a search's fit is admitted (model_selection/meta_admit_search.mojo
    `meta_selector_carrier`, whose encoded labels are the codes the selector's fit takes); then the selector admitted
    again over its estimator's clone with that plan as base plan 1 (model_selection/meta_admit_select.mojo
    `meta_admit_selector_over`), THE SWAP (`meta_renew_state`). Once per fit: one construction and one search
    admission (its one candidate's metadata), one selector admission, one NEW and one FREE; nothing per fold or row."""
    ref record = entry[].record
    ref e = schema_estimator_ref(record.index)[]
    if handle == 0:
        raise Error("RuntimeError: mojolearn core C API: the " + e.name + " holds no estimator to admit at its fit")
    var index = schema_find(String("GridSearchCV"))
    if index < 0:
        raise Error("RuntimeError: mojolearn core: no estimator named 'GridSearchCV' in this library's schema")
    # RFECV fits its estimator itself, in each fold's rounds and at the end: over a search, or a meta-estimator over one, on
    # this fit's admission of it (its folds fitted the search's base alone, with no grid, on the plan its state was made
    # with). SequentialFeatureSelector fits it nowhere: its cross-validation admits it (`meta_selector_carrier`)
    var own = MetaAdmitFit()  # (the labels a search encodes: the cross-validation's are the fit's)
    var clone: MetaNested
    if selector_mode(e.name) == RFE_MODE_CV:
        clone = _estimator_fresh(handle, y, classes, rows, cols, fit_keys, fit_values, e.name, own)
    else:
        clone = meta_nested_of_handle(handle, 0, True, True)
    var fit = MetaAdmitFit()
    var minted = MemberPlan()
    try:
        minted = meta_selector_carrier(e.name, record.keys, record.values, clone.classifier(), record.fold_train.copy(),
                                       record.fold_train_ends.copy(), record.fold_test.copy(),
                                       record.fold_test_ends.copy(), y, classes, rows, cols, fit_keys, fit_values, fit,
                                       e.name, MetaHanded())
    except error:
        meta_nested_release(clone)
        raise error^
    var mask = 0
    try:
        mask = member_kind_capabilities(minted)
    except error:
        meta_nested_release(clone)
        meta_admit_release(minted)
        raise error^
    var carrier_clone = MetaNested(minted.copy(), mask)
    carrier_clone.index = index
    carrier_clone.name = String("GridSearchCV")
    selector_carrier_keys(record.keys, record.values, selector_mode(e.name) == RFE_MODE_CV, clone.classifier(),
                          carrier_clone.keys, carrier_clone.values)
    carrier_clone.owned.append(meta_admit_handle(minted))  # the selector's plan store entry adopts it
    var nested = List[MetaNested]()
    var plan = MemberPlan()
    var kept = clone.plan.copy()
    try:
        var carriers = List[MetaNested]()
        carriers.append(carrier_clone^)
        plan = meta_admit_selector_over(e, record.keys, record.values, clone^, carriers^, nested)
    except error:
        if len(nested) == 0:
            meta_admit_release(kept)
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
