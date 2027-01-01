# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""FIT NOTICES of a member state: the ONE mechanism through which a member
fit's warnings reach the user (lane fx-audit, audit-trees F1 and
audit-classical-2 F1).

A family's own fit door raises some warnings at fit (RandomForest's
`max_samples` and partial out-of-bag notices, Nystroem's `n_components > n_samples`, the
GaussianProcessRegressor ridge retries, the PLS constant residual). On a member route the fit runs in
RUN with the GIL released, so the state keeps them as WORDS, set by FIT and
cleared by the next fit, import or free, and a family with any sets
`MEMBER_CAN_NOTICES` and exports them by name as `MEMBER_BLOCK_NOTICES`:
float64, rows = notices, `MEMBER_NOTICE_WORDS` columns
`[code, operand a, operand b]` (rows 0: none).

Every caller (model selection units, the member set behind bagging, voting,
stacking and AdaBoost, recursive feature elimination) takes the words once
per fitted unit (`member_notices_take`, no GIL, one mask test for a family
without the bit) and raises them on the public thread once its publication
can no longer fall back to the estimator's own doors
(bindings/member_fit_notices_pack.mojo `member_fit_notices_raise`), whether
or not it packs the unit. A family's PACK never raises them itself.

SERIAL BY NATURE: a handful of words per unit, read on the unit's own worker.

A NEW CODE IS A LEAF (lane w622-untangle-hubs, 2026-12-21; AGENTS.md part 5 "Compilation and verification are
untangled"): this module is in 15 of the split library's 29 libraries, so a code appended here rebuilt all 15. The
codes below (1 .. 31) stay; a code added from now on is its own module core/member_notice_code_<name>.mojo holding
`comptime MEMBER_NOTICE_<NAME> = <the next free number>` and nothing else, imported by the producer that sets it and
by core/member_notice_text.mojo (its category and words) only. tools/ops/gen_member_schema.py `notice_lines` writes
the header's MOJOLEARN_NOTICE_<NAME> from the leaves too and refuses two modules giving one number. A producer reads
the code as the compile-time constant it always was.
"""
from core.abi.abi_core import (
    MemberCall, MemberPlan, member_call, MEMBER_OP_EXPORT, MEMBER_BLOCK_NOTICES, MEMBER_CAN_NOTICES,
)
from core.member_dtypes import MEMBER_F64

comptime MEMBER_NOTICE_WORDS = 3
#: RandomForest (the RF layout): a = the `ensemble/rf_notices.mojo` bit mask of the fit. DecisionTree has
#: no notice since the n_bins clamp went silent (lane w3-fix-h, 2026-11-24).
comptime MEMBER_NOTICE_FOREST = 1
#: Nystroem: n_components was clamped to the rows (a = requested, b = rows).
comptime MEMBER_NOTICE_NYSTROEM_COMPONENTS = 2
#: GaussianProcessRegressor: the ridge was raised tenfold (a = the starting alpha, b = the alpha used).
comptime MEMBER_NOTICE_GP_RIDGE = 3
#: PLS: the fit stopped before n_components, the y residual constant (a = the components fitted).
comptime MEMBER_NOTICE_PLS_RESIDUAL = 4
#: A meta member's cv splitter (lane mf-split4; StratifiedKFold's plan,
#: core/msel_split_plan_run.mojo `msel_plan_stratified`): the least
#: populated class holds fewer rows than n_splits (a = its rows, b = n_splits).
comptime MEMBER_NOTICE_SPLIT_LEAST = 5
# THE SCORERS' METRIC WARNINGS (lane mf-score5): a search unit's scores
# (core/msel_search_run.mojo) keep, after the unit's fit notices, the
# warnings the public metric its scorer calls raises on that side, one per
# occurrence in the scorer's order, as scikit-learn's scorer raises them
# during the search. The PACK raises them in the public metric's class and
# words (bindings/member_fit_notices_pack.mojo).
#: precision / recall / f-score with a zero denominator (bindings/mcls_classify_door.mojo
#: `_prf`; a = 0 precision, 1 recall, 2 f-score).
comptime MEMBER_NOTICE_METRIC_PRF = 6
#: jaccard_score with a label of no true and no predicted samples (bindings/metrics_exp_cls_door.mojo `_jaccard`).
comptime MEMBER_NOTICE_METRIC_JACCARD = 7
#: balanced_accuracy_score: y_pred holds classes y_true does not (`_balanced_accuracy`).
comptime MEMBER_NOTICE_METRIC_BALANCED = 8
#: r2_score (a = 0) or d2_absolute_error_score (a = 1) of fewer than two samples (bindings/metrics_reg_door.mojo).
comptime MEMBER_NOTICE_METRIC_FEW = 9
#: top_k_accuracy_score with k >= n_classes (a = k, b = n_classes; bindings/metrics_exp_curve_door.mojo `_top_k`).
comptime MEMBER_NOTICE_METRIC_TOP_K = 10
#: RidgeCV's split path (lane mf-split5, core/xlinear_member.mojo): a cv
#: split with fewer than two test rows, whose R^2 scikit-learn leaves
#: undefined with an UndefinedMetricWarning (no operands). Kept apart from
#: MEMBER_NOTICE_METRIC_FEW (same words): that one is a search scorer's
#: notice raised with the search's metrics context; this one is the x_linear
#: member's own fit notice, raised with the x_linear context's category.
comptime MEMBER_NOTICE_R2_FEW = 11
#: cross_val_predict (lane mf-msel5b, core/msel_search_run.mojo): a fold
#: whose train rows hold a = m of the b = k classes, scikit-learn's
#: `_enforce_prediction_order` RuntimeWarning (`member_lacking_warning`).
comptime MEMBER_NOTICE_FOLD_LACKING = 12
#: OneHotEncoder (lane mf-enc6, x_prep/prep_member.mojo kind 11): column a held
#: unknown categories in a transform that warns (handle_unknown='warn', or
#: 'ignore' / 'infrequent_if_exist' with a drop); b = 1: encoded as all
#: zeros ('ignore'), 0: as the infrequent category. Consecutive triples are
#: ONE warning over their columns, the encode door's `_onehot_transform`
#: words. A TRANSFORM notice: the state's notices are the last fit_transform's
#: or transform's (a caller of MEMBER_OP_TRANSFORM takes them after the call
#: as it does after FIT).
comptime MEMBER_NOTICE_ONEHOT_UNKNOWN = 13
#: cohen_kappa_score (lane mf-score8; bindings/metrics_exp_cls_door.mojo
#: `_kappa`): a = 1 no label of y2 is in both y1 and the labels, a = 2 only
#: one label in common (a search scorer's metric warning, raised at PACK).
comptime MEMBER_NOTICE_METRIC_KAPPA = 14
#: class_likelihood_ratios (lane mf-score8 round b; `_likelihood_ratios`): a =
#: the slot's flag bits (1 no positive sample; 2 LR+ undefined; 4 LR-
#: undefined), each bit one UndefinedMetricWarning in that order.
comptime MEMBER_NOTICE_METRIC_CLR = 15
#: roc_auc_score with options (lane mf-score8 round b; bindings/mcls_ranking_door.mojo
#: `_ROC_ONE_CLASS`): a = how many folds or classes saw one class, one warning each.
comptime MEMBER_NOTICE_METRIC_ROC_ONE = 16
#: Bagging fitted with sample_weight and bootstrap=False (lane w3f3-h;
#: scikit-learn 1.9.1 sklearn/ensemble/_bagging.py:380-384): a = 1 for
#: BaggingClassifier, 0 for BaggingRegressor; scikit-learn's UserWarning
#: (`member_bag_bootstrap_warning`), raised at PACK.
comptime MEMBER_NOTICE_BAG_NO_BOOTSTRAP = 17
#: A search or cv tool score that failed under a numeric error_score (lane
#: w3f3-b; core/msel_search_run.mojo, the error rule): a = the failure's index
#: in the result's `score_failed` words. Its PACK raises scikit-learn's
#: "Scoring failed. ..." UserWarning (sklearn 1.9 model_selection/
#: _validation.py `_score`) with those words, in the unit's order.
comptime MEMBER_NOTICE_SCORE_FAILED = 18
#: UMAP with init='multi_component' only (core/manifold_member.mojo; every UMAP plan advertises
#: `MEMBER_CAN_NOTICES` since 2026-12-06 for MEMBER_NOTICE_UMAP_NEIGHBORS): the spectral start fell back to the
#: uniform draw for a of the graph's b connected components (umap/spectral_init.mojo; the door's UserWarning,
#: umap/spectral_init_notice.mojo).
comptime MEMBER_NOTICE_UMAP_INIT = 19
#: UMAP (core/manifold_member.mojo, every plan; Andrew 2026-12-06): n_neighbors was at or above the fit's row
#: count and was truncated, as umap-learn truncates it (a = the n_neighbors given, b = the rows; the value used
#: is umap/spectral_init_notice.mojo `umap_neighbors_kept(a, b)`, the words `umap_neighbors_truncated_words`,
#: raised as a UserWarning, umap-learn's class). A C caller reads it as this numeric triple from
#: MOJOLEARN_BLOCK_NOTICES after the fit; the C library serves no text, category or code constant for a
#: notice yet (every family's notice alike).
comptime MEMBER_NOTICE_UMAP_NEIGHBORS = 20
# ---- pass 3 wave 1 (orchestrator's decision (h), wired by lane W1C-CORE): 21 the HDBSCAN notice, 22 the sampler's,
# then the next free numbers in order
#: RESERVED for lane M-HDB (its branch is not merged here): HDBSCAN approximate_predict of a clusterer with no
#: cluster (hdbscan/hdbscan_admit.mojo HDBSCAN_NOTICE_NO_CLUSTERS, a query notice: the state's last query's). Its
#: text is rendered once that branch lands (core/member_notice_text.mojo); until then the code is unknown there.
comptime MEMBER_NOTICE_HDBSCAN_NO_CLUSTERS = 21
#: ParameterSampler (core/split_member.mojo SPLIT_NOTICE_SAMPLER_SPACE): the grid holds fewer candidates than n_iter
#: (a = the grid's size, b = n_iter); scikit-learn's UserWarning (bindings/msel_candidates_door.mojo:132-134).
comptime MEMBER_NOTICE_SAMPLER_SPACE = 22
#: RadiusNeighborsRegressor's member form (audit-p3-m-nbr SN4, core/neighbors_member.mojo `_member_radius_vote`): a
#: PREDICT notice, the state's last predict's: a query row had no training row within the radius and predicts NaN
#: (no operands).
comptime MEMBER_NOTICE_RADIUS_NAN = 23
#: lane old-python-core r2 F9: a CONSTRUCTION notice of CausalLM / the retired layer-placed causal LM class (transformer/causal_member.mojo
#: `_speed_notices`, exported once as MEMBER_BLOCK_NOTICES after the construction: core/member_state_ops.mojo
#: `member_state_construction_notices`): the model's numeric profile was measured slower than fp32_v1 on the vendor it
#: runs on, raised once per (profile, vendor) per process (core/numeric_profile_table.mojo `np_speed_notices`; a = its
#: word, the text `np_speed_text(a)`), the old package's NumericProfileSpeedWarning
#: (bindings/mojolearn/_numeric_profile.py:258).
comptime MEMBER_NOTICE_NUMERIC_SPEED = 24
#: lane doors-meta D4 (doors-audit-ADDITIONS.md, G5-reread row 15): RadiusNeighborsClassifier's member form
#: (cluster/neighbors_member.mojo `_member_radius_vote`), a PREDICT notice, the state's last predict's: a query row had
#: no training row within the radius and output a's outlier_label is not one of its classes, so its probabilities are
#: all zero; scikit-learn's UserWarning "Outlier label <repr> is not in training classes. All class probabilities of
#: outliers will be assigned with 0." (the deleted door's e8b04101e1^ bindings/radius_estimators_door.mojo:564-570),
#: one per such output. The label's repr is read from the state's record by the renderer (core/member_notice_text.mojo
#: `member_notices_render_named`, core/outlier_label_decode.mojo `outlier_label_reprs`); b unused.
comptime MEMBER_NOTICE_RADIUS_OUTLIER = 25
#: lane w29-device-io (THE DEVICE HAND-OFF, core/member_abi.mojo): a carrier on a GPU route (a Pipeline's fit) keeps step
#: a's operation b (a MEMBER_OP_* code) on host views because that step's member has no device form of it (its
#: MEMBER_DEVICE_* capability bit is clear): that step's input or output crosses the bus between two device steps. One
#: notice per (step, operation) of the fitted chain, raised once per fit in the step's context (the remaining host steps
#: are visible, never silent). Never raised on the host column. A UserWarning (core/member_notice_text.mojo).
comptime MEMBER_NOTICE_HOST_STEP = 26
#: TransformedTargetRegressor (lane w28-compose; ensemble/meta_ttr_run.mojo `ttr_fit`): with check_inverse, the
#: transformer's inverse_transform of its transform of every max(1, n // 10)-th target row is not np.allclose to those
#: rows; scikit-learn's UserWarning "The provided functions or transformer are not strictly inverse of each other. If
#: you are sure you want to proceed regardless, set 'check_inverse=False'" (sklearn/compose/_target.py
#: `_fit_transformer`). a, b unused.
comptime MEMBER_NOTICE_TTR_INVERSE = 27
#: RandomStream.multivariate_normal (lane w530-t18; randstreams/stream_member.mojo `_mvn_factor`) with
#: check_valid='warn': the covariance failed NumPy's positive-semidefinite test (numpy/random/_generator.pyx
#: multivariate_normal); NumPy's RuntimeWarning "covariance is not symmetric positive-semidefinite.". A TRANSFORM
#: notice: the state's notices are its last call's (every call but the seed query clears them). a, b unused.
comptime MEMBER_NOTICE_MVN_NOT_PSD = 28
#: FunctionTransformer (lane w550-a1; x_prep/prep_member.mojo `_fit_sc_pointwise`, x_prep/prep_scprep_run.mojo
#: `func_check_inverse_stage`): with check_inverse and both functions given, inverse_func(func(X[::step])) for step =
#: max(1, n // 100) is not np.allclose to X[::step]; scikit-learn's UserWarning "The provided functions are not
#: strictly inverse of each other. If you are sure you want to proceed regardless, set 'check_inverse=False'."
#: (sklearn/preprocessing/_function_transformer.py `_check_inverse_transform`). a, b unused.
comptime MEMBER_NOTICE_FUNC_INVERSE = 29
#: SelfTrainingClassifier.fit (audit w550-a7a; ensemble/ensemble_member.mojo `_fit_self`): y holds no unlabelled row
#: (no -1); scikit-learn's UserWarning "y contains no unlabeled samples" (sklearn/semi_supervised/_self_training.py
#: fit). a, b unused.
comptime MEMBER_NOTICE_SELF_NO_UNLABELED = 30
#: SelfTrainingClassifier.fit with criterion='k_best' and k_best above the unlabelled rows; scikit-learn's UserWarning
#: "k_best is larger than the amount of unlabeled samples. All unlabeled samples will be labeled in the first
#: iteration". a, b unused.
comptime MEMBER_NOTICE_SELF_K_BEST = 31

#: The words scikit-learn's cross_val_predict adds to its imbalanced-fold
#: warning and refusals (model_selection/_validation.py
#: `_enforce_prediction_order`, scikit-learn 1.9). The one copy: the
#: calibration's fold placement (xtrees/trees_calibrated_fit_run.mojo) and
#: the search RUN read it.
comptime MEMBER_LACKING_STRATIFY = "To fix this, use a cross-validation technique resulting in properly stratified folds"


def member_lacking_warning(m: Int, k: Int) -> String:
    """The RuntimeWarning of `_enforce_prediction_order` for a fold whose
    train rows hold `m` of the `k` classes."""
    return ("Number of classes in training fold (" + String(m) + ") does not match total number of classes ("
            + String(k) + "). Results may not be appropriate for your use case. " + MEMBER_LACKING_STRATIFY)


def member_bag_bootstrap_warning(classifier: Bool) -> String:
    """scikit-learn 1.9.1's words for a weighted Bagging fit without
    bootstrap (`BaseBagging.fit`)."""
    return ("When fitting " + (String("BaggingClassifier") if classifier else String("BaggingRegressor"))
            + " with sample_weight it is recommended to use bootstrap=True, got False.")


def member_notice_add(mut words: List[Float64], code: Int, a: Float64 = 0.0, b: Float64 = 0.0):
    """Append one notice to a state's notice words (a family's FIT)."""
    words.append(Float64(code))
    words.append(a)
    words.append(b)


def member_notices_take(plan: MemberPlan, state: Int, mut dst: List[Float64]) raises:
    """Append the notice words of the fitted state `state` to `dst` (empty
    for a family without `MEMBER_CAN_NOTICES`: nothing is called). Needs no
    GIL; the view the export hands out is copied before the state can be
    freed."""
    if state == 0 or not plan.member.can(MEMBER_CAN_NOTICES):
        return
    member_notices_read(plan, state, dst)


def member_notices_read(plan: MemberPlan, state: Int, mut dst: List[Float64]) raises:
    """`member_notices_take` for a caller that has tested the state's own mask (a kept plan's member carries none). A state
    whose fit left no notice answers rows 0: one member call, nothing copied."""
    var call = MemberCall(plan.route, state)
    call.block = MEMBER_BLOCK_NOTICES
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var count = call.dst.rows * call.dst.cols
    if count == 0 or call.dst.data == 0 or call.dst.dtype != MEMBER_F64:
        return
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    for i in range(count):  # small-loop(a state's notice words: a few triples)
        dst.append(words[unsafe_offset=i])
