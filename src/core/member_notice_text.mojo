# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TEXT OF A STATE'S FIT NOTICES (lane RECONCILE, 2026-12-06; the DECISIONS audit's NEED: a C caller saw UMAP's
n_neighbors truncation only as the numeric triple (20, given, rows) of MOJOLEARN_BLOCK_NOTICES). The core's ONE
table of notice code -> warning text with its values filled in, and its category, in the words, order and number
the Python door raises them (bindings/member_fit_notices_pack.mojo `member_fit_notices_raise_with`, the source of
every text below, file:line beside each), so every adapter shows the same warnings:

  member_notice_texts(words)          the warnings of notice words (core/member_notices.mojo triples [code, a, b],
                                      `member_notices_take`'s), in the PACK's order: one notice may give several
                                      warnings (a ridge retry per tenfold step, a one-class fold each, the likelihood
                                      ratios' bits) and consecutive OneHotEncoder triples give ONE
  member_notices_render(plan, state)  the warnings of a fitted state's pending notices (its export, then the texts):
                                      what the C entry `mojolearn_estimator_notice` (W1) reads
  member_notices_render_named(plan, state, record)  the same, reading a notice's named value from the state's record
                                      (MEMBER_NOTICE_RADIUS_OUTLIER's label repr; lane doors-meta D4)

THE CATEGORIES (a category's number, its Python class, and the texts no code carries) are
core/member_notice_category.mojo's (lane w755): an entry that wants only those imports that leaf, never this file, so
a new notice code rebuilds only the libraries that render notices.

The header constants (MOJOLEARN_NOTICE_<CODE>, MOJOLEARN_NOTICE_CATEGORY_<NAME>) are generated from core/
member_notices.mojo, its code leaves and core/member_notice_category.mojo by tools/ops/gen_member_schema.py into
capi/mojolearn_estimators.h.

ONE COPY: the Python PACK still holds its own copy of these words (bindings/ is not edited before the Python pass,
AGENTS.md "The order"); the Python pass deletes it and raises these texts (REMOVAL OWED, recorded in the lane's
RESULT). A text a code cannot give from its triple alone (MEMBER_NOTICE_SCORE_FAILED: the failure's words live in
the search result's `score_failed` list) says scikit-learn's first sentence.

Cost: once per notices read, a handful of notices per fitted state; nothing per row. Serial by nature. No state.
"""
from core.abi.abi_core import MemberPlan
from core.member_notices import (
    MEMBER_NOTICE_WORDS, MEMBER_NOTICE_FOREST, MEMBER_NOTICE_NYSTROEM_COMPONENTS, MEMBER_NOTICE_GP_RIDGE,
    MEMBER_NOTICE_PLS_RESIDUAL, MEMBER_NOTICE_SPLIT_LEAST, MEMBER_NOTICE_METRIC_PRF, MEMBER_NOTICE_METRIC_JACCARD,
    MEMBER_NOTICE_METRIC_BALANCED, MEMBER_NOTICE_METRIC_FEW, MEMBER_NOTICE_METRIC_TOP_K, MEMBER_NOTICE_R2_FEW,
    MEMBER_NOTICE_FOLD_LACKING, MEMBER_NOTICE_ONEHOT_UNKNOWN, MEMBER_NOTICE_METRIC_KAPPA, MEMBER_NOTICE_METRIC_CLR,
    MEMBER_NOTICE_METRIC_ROC_ONE, MEMBER_NOTICE_BAG_NO_BOOTSTRAP, MEMBER_NOTICE_SCORE_FAILED, MEMBER_NOTICE_UMAP_INIT,
    MEMBER_NOTICE_UMAP_NEIGHBORS, MEMBER_NOTICE_SAMPLER_SPACE, MEMBER_NOTICE_RADIUS_NAN, member_lacking_warning,
    member_bag_bootstrap_warning, member_notices_take, MEMBER_NOTICE_NUMERIC_SPEED, MEMBER_NOTICE_RADIUS_OUTLIER,
    MEMBER_NOTICE_HOST_STEP,
)
from core.abi.abi_core import (
    MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION, MEMBER_OP_SCORE,
    MEMBER_OP_SCORE_SAMPLES, MEMBER_OP_TRANSFORM,
)
from core.member_notices import MEMBER_NOTICE_TTR_INVERSE  # lane w28-compose
from core.member_notices import MEMBER_NOTICE_FUNC_INVERSE  # lane w550-a1
from core.member_notices import MEMBER_NOTICE_MVN_NOT_PSD  # lane w530-t18
from core.member_notices import MEMBER_NOTICE_SELF_NO_UNLABELED, MEMBER_NOTICE_SELF_K_BEST  # audit w550-a7a
from core.member_notice_code_warm_start import MEMBER_NOTICE_WARM_NO_TREES  # lane w665: a leaf
from core.member_notice_code_warm_balanced import MEMBER_NOTICE_WARM_BALANCED  # lane w665: a leaf
from core.member_notice_code_friedman_mse import MEMBER_NOTICE_FRIEDMAN_MSE  # lane w1048: a leaf
from core.member_notice_code_ridge_positive import MEMBER_NOTICE_RIDGE_POSITIVE_CUT  # lane w708: a leaf
from core.member_notice_code_ridge_singular import MEMBER_NOTICE_RIDGE_SINGULAR  # lane w1096: a leaf
from core.member_notice_code_sag_max_iter import MEMBER_NOTICE_SAG_MAX_ITER  # lane w1336: a leaf
from core.member_notice_code_cv_score import MEMBER_NOTICE_CV_SCORE_FAILED  # lane w708a: a leaf
from core.member_notice_code_spearman_zero import MEMBER_NOTICE_SPEARMAN_SPANS_ZERO  # lane w1092: a leaf
from core.member_notice_code_gram_recomputed import MEMBER_NOTICE_GRAM_RECOMPUTED  # lane w732: a leaf
from core.member_notice_code_lars_cv_gram import MEMBER_NOTICE_LARS_CV_GRAM  # lane w850: a leaf
from core.member_notice_code_gee_projection import MEMBER_NOTICE_GEE_PROJECTION  # audit w1005a: a leaf
from core.member_notice_code_glasso import MEMBER_NOTICE_GLASSO_CUT  # lane w734: a leaf
from core.member_notice_code_birch_subclusters import MEMBER_NOTICE_BIRCH_SUBCLUSTERS  # lane w735: a leaf
from core.member_notice_code_agglo_components import MEMBER_NOTICE_AGGLO_COMPONENTS  # lane w735: a leaf
from core.member_notice_code_not_symmetric import MEMBER_NOTICE_NOT_SYMMETRIC  # audit w1025a: a leaf
from core.member_notice_code_max_iter import MEMBER_NOTICE_MAX_ITER_REACHED  # audit w736a: a leaf
from core.member_notice_code_nmf_nndsvd import MEMBER_NOTICE_NMF_NNDSVD_ZEROS  # audit w736a: a leaf
from core.member_notice_code_ica_small import MEMBER_NOTICE_ICA_SMALL_VALUES  # audit w768a: a leaf
from core.member_notice_code_mcd_rank import MEMBER_NOTICE_MCD_RANK  # audit w1037a: a leaf
from core.member_notice_code_mcd_rose import MEMBER_NOTICE_MCD_ROSE  # audit w1037a: a leaf
from core.robust_covariance_words import mcd_rose_text  # audit w1037a: a leaf
from core.member_notice_code_nlme_queue import MEMBER_NOTICE_NLME_QUEUE  # lane w802: a leaf
from core.member_notice_code_cluster_continuous import MEMBER_NOTICE_CLUSTER_CONTINUOUS  # lane w1001: a leaf
from core.member_notice_code_score_unweighted import MEMBER_NOTICE_SCORE_UNWEIGHTED  # lane w1001: a leaf
from core.member_notice_code_calibration_weights import MEMBER_NOTICE_CALIBRATION_WEIGHTS  # lane w1034: a leaf
from core.member_notice_code_boost_overflow import MEMBER_NOTICE_BOOST_OVERFLOW  # audit w1034a: a leaf
from core.member_notice_code_proba_sum import MEMBER_NOTICE_PROBA_SUM  # lane w1033: a leaf
from core.member_notice_code_no_positive import MEMBER_NOTICE_NO_POSITIVE  # lane w1052: a leaf
from core.member_notice_code_hdbscan_missing import MEMBER_NOTICE_HDBSCAN_MISSING  # audit w1012a: a leaf
from core.member_notice_code_host_ran import MEMBER_NOTICE_HOST_RAN  # lane w749: a leaf
from core.member_notice_code_ridge_home import MEMBER_NOTICE_RIDGE_HOME  # lane w1090h: a leaf
from core.ridge_home_words import ridge_home_text  # lane w1090h: a leaf
from core.host_ran import host_ran_text, host_ran_part_owner, host_ran_part_name, host_ran_part_why  # lane w749
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_cache import schema_estimator_ref  # a calibration's estimator, by name
from core.outlier_label_decode import outlier_label_reprs  # lane doors-meta D4 (a leaf)
from core.member_schema_text import schema_float_g
from core.member_schema_types import SCHEMA_VALUE_ESTIMATOR
from core.scorer_ignored_words import scorer_ignored_text  # a tuned threshold's make_scorer
from core.float_text import schema_float_e  # lane w734a: the graphical lasso's '%.3e'
from core.numeric_profile_table import np_speed_text
from core.rf_notices import rf_notice_text, RF_NOTICE_MAX_SAMPLES_IGNORED, RF_NOTICE_OOB_PARTIAL, RF_NOTICE_ALL
from core.spectral_init_notice import umap_init_fallback_words, umap_neighbors_truncated_words
# lane w755: the categories, their Python classes and the texts no code carries are core/member_notice_category.mojo's
from core.member_notice_category import (
    MEMBER_NOTICE_CATEGORY_USER, MEMBER_NOTICE_CATEGORY_RUNTIME, MEMBER_NOTICE_CATEGORY_UNDEFINED_METRIC,
    MEMBER_NOTICE_CATEGORY_NUMERIC_SPEED,
)
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_FUTURE  # lane w1048: criterion='friedman_mse'
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_CONVERGENCE  # lane w1336: scikit-learn's ConvergenceWarning


struct MemberNoticeTexts(Movable):
    """The warnings of some notice words, in order: `categories[i]` (MEMBER_NOTICE_CATEGORY_*) and `texts[i]`."""
    var categories: List[Int]
    var texts: List[String]

    def __init__(out self):
        self.categories = List[Int]()
        self.texts = List[String]()

    def add(mut self, category: Int, var text: String):
        self.categories.append(category)
        self.texts.append(text^)

    def count(self) -> Int:
        return len(self.texts)


def _gp_ridge(mut found: MemberNoticeTexts, start: Float64, used: Float64):
    """`_gpr_fit`'s ridge retries (bindings/member_fit_notices_pack.mojo:29-41): one RuntimeWarning per tenfold step
    from the starting alpha to the one used, the alphas as Python's format(alpha, "g")."""
    var alpha = start
    while alpha < used and alpha > 0.0:  # small-loop(the tenfold ridge retries: at most a few)
        var raised = min(alpha * 10.0, 1.0)
        found.add(MEMBER_NOTICE_CATEGORY_RUNTIME, String("mojolearn GaussianProcessRegressor: K + alpha*I is not positive ")
            + "definite in float32 with alpha=" + schema_float_g(alpha) + "; refitting with alpha="
            + schema_float_g(raised) + ". Pass a larger alpha to skip this step.")
        alpha = raised


def _metric(mut found: MemberNoticeTexts, code: Int, a: Float64, b: Float64):
    """A scorer's metric warning (bindings/member_fit_notices_pack.mojo:50-90 `_metric_notice`)."""
    comptime undefined = MEMBER_NOTICE_CATEGORY_UNDEFINED_METRIC
    if code == MEMBER_NOTICE_METRIC_PRF:
        var which = Int(a)
        var name = String("Precision") if which == 0 else (String("Recall") if which == 1 else String("F-score"))
        found.add(undefined, name + " is ill-defined and being set to 0.0 due to zero denominator; use zero_division to "
            + "control this behavior.")
    elif code == MEMBER_NOTICE_METRIC_JACCARD:
        found.add(undefined, String("Jaccard is ill-defined and being set to 0.0 in labels with no true or predicted ")
            + "samples. Use `zero_division` parameter to control this behavior.")
    elif code == MEMBER_NOTICE_METRIC_BALANCED:
        found.add(MEMBER_NOTICE_CATEGORY_USER, String("y_pred contains classes not in y_true"))
    elif code == MEMBER_NOTICE_METRIC_FEW:
        var shown = String("R^2") if Int(a) == 0 else String("D^2")
        found.add(undefined, shown + " score is not well-defined with less than two samples.")
    elif code == MEMBER_NOTICE_METRIC_KAPPA:
        if Int(a) == 1:
            found.add(undefined, String("`y2` contains no labels that are present in both `y1` and `labels`."))
        else:
            found.add(undefined, String("`y1`, `y2` and `labels` have only one label in common."))
    elif code == MEMBER_NOTICE_METRIC_ROC_ONE:
        for _ in range(Int(a)):  # small-loop(the one-class folds or classes: one warning each)
            found.add(undefined, String("Only one class is present in y_true. ROC AUC score is not defined in that case."))
    elif code == MEMBER_NOTICE_METRIC_CLR:
        var bits = Int(a)
        if (bits & 1) != 0:
            found.add(undefined, String("No samples of the positive class are present in `y_true`."))
        else:
            if (bits & 2) != 0:
                found.add(undefined, String("`positive_likelihood_ratio` is ill-defined and set to `np.nan`."))
            if (bits & 4) != 0:
                found.add(undefined, String("`negative_likelihood_ratio` is ill-defined and set to `np.nan`."))
    else:
        found.add(undefined, "'k' (" + String(Int(a)) + ") greater than or equal to 'n_classes' (" + String(Int(b))
            + ") will result in a perfect score and is therefore meaningless.")


def _target_kind(kind: Float64) -> String:
    """scikit-learn's `type_of_target` word of MEMBER_NOTICE_CLUSTER_CONTINUOUS's a or b."""
    return String("binary") if kind == 0.0 else (String("multiclass") if kind == 1.0 else String("continuous"))


def _host_step_operation(operation: Int) -> String:
    """The public method name of a MEMBER_OP_* code in MEMBER_NOTICE_HOST_STEP's words."""
    if operation == MEMBER_OP_FIT:
        return String("fit")
    if operation == MEMBER_OP_TRANSFORM:
        return String("transform")
    if operation == MEMBER_OP_PREDICT:
        return String("predict")
    if operation == MEMBER_OP_PREDICT_PROBA:
        return String("predict_proba")
    if operation == MEMBER_OP_DECISION:
        return String("decision_function")
    if operation == MEMBER_OP_SCORE:
        return String("score")
    if operation == MEMBER_OP_SCORE_SAMPLES:
        return String("score_samples")
    return "operation " + String(operation)


def member_notice_texts(words: List[Float64]) raises -> MemberNoticeTexts:
    """The warnings of `words` (module note), in the order and number the Python PACK raises them
    (bindings/member_fit_notices_pack.mojo:93-177). An unknown code is refused in the PACK's words."""
    var none = List[String]()
    return _notice_texts(words, none, String("the estimator"))


def _notice_texts(words: List[Float64], outlier_reprs: List[String], estimator: String) raises -> MemberNoticeTexts:
    """`member_notice_texts`' body; `outlier_reprs` each output's outlier_label repr (MEMBER_NOTICE_RADIUS_OUTLIER,
    `member_notices_render_named`; empty: the output's number is shown); `estimator` the name of a calibration's estimator
    (MEMBER_NOTICE_CALIBRATION_WEIGHTS, read there too)."""
    var found = MemberNoticeTexts()
    var count = len(words) // MEMBER_NOTICE_WORDS
    var onehot_columns = List[Int]()
    for i in range(count):  # small-loop(a state's notices: a few)
        var code = Int(words[MEMBER_NOTICE_WORDS * i])
        var a = words[MEMBER_NOTICE_WORDS * i + 1]
        var b = words[MEMBER_NOTICE_WORDS * i + 2]
        if code == MEMBER_NOTICE_ONEHOT_UNKNOWN:
            # one UserWarning over the run of consecutive columns (pack :104-117)
            onehot_columns.append(Int(a))
            if i + 1 == count or Int(words[MEMBER_NOTICE_WORDS * (i + 1)]) != MEMBER_NOTICE_ONEHOT_UNKNOWN:
                var where = String("encoded as all zeros") if b != 0.0 else String("encoded as the infrequent category")
                var shown = String("[")
                for c in range(len(onehot_columns)):  # small-loop(the warned columns of one transform)
                    shown += (", " if c > 0 else "") + String(onehot_columns[c])
                found.add(MEMBER_NOTICE_CATEGORY_USER, "Found unknown categories in columns " + shown + "]"
                    + " during transform. These unknown categories will be " + where + ".")
                onehot_columns = List[Int]()
        elif code == MEMBER_NOTICE_FOREST:
            # the forest's notice bits in the fit's order (bindings/rf_fit_notices_pack.mojo, xtrees/trees_forest_run
            # .mojo `forest_fit_notice_codes`: max_samples ignored, then partial OOB)
            var mask = Int(a)
            if mask < 0 or (mask & ~RF_NOTICE_ALL) != 0:
                raise Error("forest fit returned unknown notice bits " + String(mask))
            if (mask & RF_NOTICE_MAX_SAMPLES_IGNORED) != 0:
                found.add(MEMBER_NOTICE_CATEGORY_USER, rf_notice_text(RF_NOTICE_MAX_SAMPLES_IGNORED))
            if (mask & RF_NOTICE_OOB_PARTIAL) != 0:
                found.add(MEMBER_NOTICE_CATEGORY_USER, rf_notice_text(RF_NOTICE_OOB_PARTIAL))
        elif code == MEMBER_NOTICE_NYSTROEM_COMPONENTS:
            found.add(MEMBER_NOTICE_CATEGORY_USER, String("n_components > n_samples. This is not possible.\n")
                + "n_components was set to n_samples, which results in inefficient evaluation of the full kernel.")
        elif code == MEMBER_NOTICE_GP_RIDGE:
            _gp_ridge(found, a, b)
        elif code == MEMBER_NOTICE_PLS_RESIDUAL:
            found.add(MEMBER_NOTICE_CATEGORY_USER, "y residual is constant at iteration " + String(Int(a)))
        elif code == MEMBER_NOTICE_SPLIT_LEAST:
            found.add(MEMBER_NOTICE_CATEGORY_USER, "The least populated class in y has only " + String(Int(a))
                + " members, which is less than n_splits=" + String(Int(b)) + ".")
        elif ((code >= MEMBER_NOTICE_METRIC_PRF and code <= MEMBER_NOTICE_METRIC_TOP_K)
              or code == MEMBER_NOTICE_METRIC_KAPPA or code == MEMBER_NOTICE_METRIC_CLR
              or code == MEMBER_NOTICE_METRIC_ROC_ONE):
            _metric(found, code, a, b)
        elif code == MEMBER_NOTICE_R2_FEW:
            found.add(MEMBER_NOTICE_CATEGORY_UNDEFINED_METRIC,
                    String("R^2 score is not well-defined with less than two samples."))
        elif code == MEMBER_NOTICE_FOLD_LACKING:
            found.add(MEMBER_NOTICE_CATEGORY_RUNTIME, member_lacking_warning(Int(a), Int(b)))
        elif code == MEMBER_NOTICE_BAG_NO_BOOTSTRAP:
            found.add(MEMBER_NOTICE_CATEGORY_USER, member_bag_bootstrap_warning(a != 0.0))
        elif code == MEMBER_NOTICE_SCORE_FAILED:
            # scikit-learn's "Scoring failed. ..." UserWarning carries the failure's own words, kept in the search
            # result's `score_failed` list at index a (core/msel_search_run.mojo); the triple alone does not hold them: a
            # search inside another meta-estimator, whose warnings travel as triples, says the first sentence alone
            found.add(MEMBER_NOTICE_CATEGORY_USER, String("Scoring failed. The score on this train-test partition for "
                + "these parameters will be set to error_score."))
        elif code == MEMBER_NOTICE_UMAP_INIT:
            found.add(MEMBER_NOTICE_CATEGORY_USER, umap_init_fallback_words(Int(a), Int(b)))
        elif code == MEMBER_NOTICE_UMAP_NEIGHBORS:
            found.add(MEMBER_NOTICE_CATEGORY_USER, umap_neighbors_truncated_words(Int(a), Int(b)))
        elif code == MEMBER_NOTICE_SAMPLER_SPACE:
            # ParameterSampler (lane N-SPLIT R1-4; scikit-learn's UserWarning, bindings/msel_candidates_door.mojo:132-134)
            found.add(MEMBER_NOTICE_CATEGORY_USER, "The total space of parameters " + String(Int(a))
                + " is smaller than n_iter=" + String(Int(b)) + ". Running " + String(Int(a))
                + " iterations. For exhaustive searches, use GridSearchCV.")
        elif code == MEMBER_NOTICE_RADIUS_NAN:
            # RadiusNeighborsRegressor (audit-p3-m-nbr SN4; scikit-learn's UserWarning)
            found.add(MEMBER_NOTICE_CATEGORY_USER,
                      String("One or more samples have no neighbors within specified radius; predicting NaN."))
        elif code == MEMBER_NOTICE_RADIUS_OUTLIER:
            # lane doors-meta D4: RadiusNeighborsClassifier, an outlier_label that is no class (scikit-learn's
            # UserWarning; the deleted door's e8b04101e1^ bindings/radius_estimators_door.mojo:564-570)
            var j = Int(a)
            var shown = outlier_reprs[j].copy() if j < len(outlier_reprs) else ("of output " + String(j))
            found.add(MEMBER_NOTICE_CATEGORY_USER, "Outlier label " + shown + " is not in training classes. All "
                + "class probabilities of outliers will be assigned with 0.")
        elif code == MEMBER_NOTICE_MVN_NOT_PSD:
            # lane w530-t18: RandomStream.multivariate_normal(check_valid='warn'), NumPy's RuntimeWarning
            found.add(MEMBER_NOTICE_CATEGORY_RUNTIME, String("covariance is not symmetric positive-semidefinite."))
        elif code == MEMBER_NOTICE_SELF_NO_UNLABELED:
            # audit w550-a7a: SelfTrainingClassifier.fit (sklearn/semi_supervised/_self_training.py)
            found.add(MEMBER_NOTICE_CATEGORY_USER, String("y contains no unlabeled samples"))
        elif code == MEMBER_NOTICE_WARM_NO_TREES:
            # lane w665: a forest's warm fit with n_estimators unchanged (sklearn/ensemble/_forest.py BaseForest.fit)
            found.add(MEMBER_NOTICE_CATEGORY_USER,
                      String("Warm-start fitting without increasing n_estimators does not fit new trees."))
        elif code == MEMBER_NOTICE_WARM_BALANCED:
            # lane w665: ForestClassifier._validate_y_class_weight under warm_start (sklearn/ensemble/_forest.py)
            found.add(MEMBER_NOTICE_CATEGORY_USER, String("class_weight presets \"balanced\" or \"balanced_subsample\" "
                + "are not recommended for warm_start if the fitted data differs from the full dataset. In order to use "
                + "\"balanced\" weights, use compute_class_weight (\"balanced\", classes, y). In place of y you can use "
                + "a large enough sample of the full training set target to properly estimate the class frequency "
                + "distributions. Pass the resulting weights as the class_weight parameter."))
        elif code == MEMBER_NOTICE_FRIEDMAN_MSE:
            # lane w1048: criterion='friedman_mse' of the tree and forest regressors (sklearn/tree/_classes.py
            # DecisionTreeRegressor.__init__, scikit-learn 1.9.1: its FutureWarning, word for word)
            found.add(MEMBER_NOTICE_CATEGORY_FUTURE, String("Value `\"friedman_mse\"` for `criterion` is deprecated and will be ")
                + "removed in 1.11. It maps to `\"squared_error\"` as both were always equivalent. Use "
                + "`criterion=\"squared_error\"` to remove this warning.")
        elif code == MEMBER_NOTICE_RIDGE_POSITIVE_CUT:
            # lane w708: Ridge / RidgeClassifier with positive=True (sklearn/linear_model/_ridge.py `_solve_lbfgs`)
            found.add(MEMBER_NOTICE_CATEGORY_CONVERGENCE, "The lbfgs solver did not converge. Try increasing max_iter or tol. "
                + "Currently: max_iter=" + (String("None") if a < 0.0 else String(Int(a))) + " and tol="
                + schema_float_g(b))
        elif code == MEMBER_NOTICE_SAG_MAX_ITER:
            # lane w1336: 'sag' and 'saga' (sklearn/linear_model/_sag.py `sag_solver`)
            found.add(MEMBER_NOTICE_CATEGORY_CONVERGENCE,
                      String("The max_iter was reached which means the coef_ did not converge"))
        elif code == MEMBER_NOTICE_RIDGE_SINGULAR:
            # lane w1096: KernelRidge (sklearn/linear_model/_ridge.py `_solve_cholesky_kernel`)
            found.add(MEMBER_NOTICE_CATEGORY_USER, String("Singular matrix in solving dual problem. Using "
                + "least-squares solution instead."))
        elif code == MEMBER_NOTICE_GRAM_RECOMPUTED:
            # lane w732: Lasso / ElasticNet with a Gram matrix as precompute (sklearn/linear_model/_base.py `_pre_fit`)
            found.add(MEMBER_NOTICE_CATEGORY_USER, String("Gram matrix was provided but X was centered to fit ")
                + "intercept: recomputing Gram matrix.")
        elif code == MEMBER_NOTICE_LARS_CV_GRAM:
            # lane w850: LarsCV / LassoLarsCV (sklearn/linear_model/_least_angle.py LarsCV.fit)
            found.add(MEMBER_NOTICE_CATEGORY_USER, String("Parameter \"precompute\" cannot be an array in ")
                + ("LassoLarsCV" if a != 0.0 else "LarsCV") + ". Automatically switch to \"auto\" instead.")
        elif code == MEMBER_NOTICE_GEE_PROJECTION:
            # audit w1005a: GEE's Nested (statsmodels genmod/cov_struct.py `covariance_matrix_solve`: its words, then
            # what this fit did)
            if a == 1.0:
                found.add(MEMBER_NOTICE_CATEGORY_USER, String("At least one covariance matrix was not PSD and required ")
                    + "projection.")
            else:
                found.add(MEMBER_NOTICE_CATEGORY_USER, String("Unable to condition covariance matrix to an SPD matrix. ")
                    + "(It was projected 19 times without a Cholesky factor, and the identity was used.)")
        elif code == MEMBER_NOTICE_GLASSO_CUT:
            # lane w734: GraphicalLasso / GraphicalLassoCV (sklearn/covariance/_graph_lasso.py `_graphical_lasso`)
            found.add(MEMBER_NOTICE_CATEGORY_CONVERGENCE, "graphical_lasso: did not converge after " + String(Int(a))
                + " iteration: dual gap: " + schema_float_e(b, 3))
        elif code == MEMBER_NOTICE_BIRCH_SUBCLUSTERS:
            # lane w735: Birch (sklearn/cluster/_birch.py `_global_clustering`)
            found.add(MEMBER_NOTICE_CATEGORY_CONVERGENCE, "Number of subclusters found (" + String(Int(a)) + ") by BIRCH is less "
                + "than (" + String(Int(b)) + "). Decrease the threshold.")
        # (Birch's own code 43, MEMBER_NOTICE_BIRCH_TREE_HOST of lane w748, is gone: audit w749a made its producer add
        # MEMBER_NOTICE_HOST_RAN with HOST_RAN_PART_CF_TREE, the one notice of every family for that fact; 43 is
        # not reused)
        elif code == MEMBER_NOTICE_AGGLO_COMPONENTS:
            # lane w735: a connectivity matrix of several components (sklearn/cluster/_agglomerative.py
            # `_fix_connectivity`)
            found.add(MEMBER_NOTICE_CATEGORY_USER, "the number of connected components of the connectivity matrix is "
                + String(Int(a)) + " > 1. Completing it to avoid stopping the tree early.")
        elif code == MEMBER_NOTICE_NOT_SYMMETRIC:
            # audit w1025a: a precomputed affinity (sklearn/utils/validation.py `check_symmetric`)
            found.add(MEMBER_NOTICE_CATEGORY_USER, String("Array is not symmetric, and will be converted to symmetric by ")
                + "average with its transpose.")
        elif code == MEMBER_NOTICE_MAX_ITER_REACHED:
            # audit w736a: NMF and MiniBatchNMF (sklearn/decomposition/_nmf.py, both `_fit_transform`)
            # b 1: Xdawn's covariance estimate, whose iteration count is fixed, no parameter to increase
            found.add(MEMBER_NOTICE_CATEGORY_CONVERGENCE, "Maximum number of iterations " + String(Int(a)) + " reached. "
                + ("Increase it to improve convergence." if b == 0.0
                   else "A covariance estimate did not converge, and its last iteration was used."))
        elif code == MEMBER_NOTICE_NMF_NNDSVD_ZEROS:
            # audit w736a: NMF (sklearn/decomposition/_nmf.py NMF._check_params)
            found.add(MEMBER_NOTICE_CATEGORY_USER, String("The multiplicative update ('mu') solver cannot update zeros ")
                + "present in the initialization, and so leads to poorer results when used jointly with "
                + "init='nndsvd'. You may try init='nndsvda' or init='nndsvdar' instead.")
        elif code == MEMBER_NOTICE_NLME_QUEUE:
            # lane w802: NonlinearMixedEffects, a point of the search at which a subject's infusions overflowed the
            # dosing engine's queue (a: the subject's ID); the words of nlme/driver.mojo `nlme_overflow_cause`
            var who = String(Int(a)) if a == Float64(Int(a)) else String(a)
            found.add(MEMBER_NOTICE_CATEGORY_USER, "NonlinearMixedEffects: at a point the search tried, subject "
                + who + "'s infusions overlap beyond what the dosing engine holds (more than 32 running, or 32 dose "
                + "series pending, at once): the modelled duration D1 or rate R1, or the bioavailability F1, makes "
                + "each infusion last many dosing intervals (ADDL / II). The point was rejected, as every point "
                + "where the objective is not finite is; bounds on those parameters (theta_bounds) keep the search "
                + "away from it.")
        elif code == MEMBER_NOTICE_ICA_SMALL_VALUES:
            # audit w768a: FastICA (sklearn/decomposition/_fastica.py `_fit_transform`)
            found.add(MEMBER_NOTICE_CATEGORY_USER, String("There are some small singular values, using ")
                + "whiten_solver = 'svd' might lead to more accurate results.")
        elif code == MEMBER_NOTICE_MCD_RANK:
            # audit w1037a: MinCovDet, EllipticEnvelope (sklearn/covariance/_robust_covariance.py MinCovDet.fit)
            found.add(MEMBER_NOTICE_CATEGORY_USER, String("The covariance matrix associated to your dataset is not full ")
                + "rank")
        elif code == MEMBER_NOTICE_MCD_ROSE:
            # audit w1037a: the determinant search (sklearn/covariance/_robust_covariance.py `_c_step`)
            found.add(MEMBER_NOTICE_CATEGORY_RUNTIME, mcd_rose_text(Int(a)))
        elif code == MEMBER_NOTICE_HDBSCAN_MISSING:
            # audit w1012a: a precomputed matrix's missing distances (sklearn/cluster/_hdbscan/hdbscan.py `_hdbscan_brute`)
            found.add(MEMBER_NOTICE_CATEGORY_USER, String("The minimum spanning tree contains edge weights with value ")
                + "infinity. Potentially, you are missing too many distances in the initial distance matrix for the given "
                + "neighborhood size.")
        elif code == MEMBER_NOTICE_CLUSTER_CONTINUOUS:
            # lane w1001: a clustering scorer over numbers (sklearn/metrics/cluster/_supervised.py `check_clusterings`)
            found.add(MEMBER_NOTICE_CATEGORY_USER, "Clustering metrics expects discrete values but received "
                + _target_kind(a) + " values for label, and " + _target_kind(b) + " values for target")
        elif code == MEMBER_NOTICE_SCORE_UNWEIGHTED:
            # lane w1001: a weighted search (sklearn/model_selection/_search.py `_check_scorers_accept_sample_weight`)
            found.add(MEMBER_NOTICE_CATEGORY_USER, String("The scoring does not support sample_weight, which may lead to ")
                + "statistically incorrect results when fitting the search with sample_weight.")
        elif code == MEMBER_NOTICE_CALIBRATION_WEIGHTS:
            # lane w1034: CalibratedClassifierCV over an estimator whose fit takes no weights (sklearn/calibration.py)
            found.add(MEMBER_NOTICE_CATEGORY_USER, "Since " + estimator + " does not appear to accept sample_weight, "
                + "sample weights will only be used for the calibration itself. This can be caused by a limitation of the "
                + "current scikit-learn API. See the following issue for more details: "
                + "https://github.com/scikit-learn/scikit-learn/issues/21134. Be warned that the result of the "
                + "calibration is likely to be incorrect.")
        elif code == MEMBER_NOTICE_BOOST_OVERFLOW:
            # audit w1034a: AdaBoost (sklearn/ensemble/_weight_boosting.py `fit`)
            found.add(MEMBER_NOTICE_CATEGORY_USER, "Sample weights have reached infinite values, at iteration "
                + String(Int(a)) + ", causing overflow. Iterations stopped. Try lowering the learning rate.")
        elif code == MEMBER_NOTICE_PROBA_SUM:
            # lane w1033: a scorer over probabilities (sklearn/metrics/_classification.py
            # `_validate_multiclass_probabilistic_prediction`)
            found.add(MEMBER_NOTICE_CATEGORY_USER, String("The y_prob values do not sum to one. Make sure to pass "
                + "probabilities."))
        elif code == MEMBER_NOTICE_NO_POSITIVE:
            # lane w1052: an average_precision scorer (sklearn/metrics/_ranking.py `precision_recall_curve`)
            for _ in range(Int(a)):  # small-loop(the curves without a positive row: one warning each)
                found.add(MEMBER_NOTICE_CATEGORY_USER, String("No positive class found in y_true, recall is set to one for "
                    + "all thresholds."))
        elif code == MEMBER_NOTICE_SPEARMAN_SPANS_ZERO:
            # lane w1092: IsotonicRegression(increasing='auto') (sklearn/isotonic.py `check_increasing`)
            found.add(MEMBER_NOTICE_CATEGORY_USER, String("Confidence interval of the Spearman correlation coefficient "
                + "spans zero. Determination of ``increasing`` may be suspect."))
        elif code == MEMBER_NOTICE_CV_SCORE_FAILED:
            # lane w708a: RidgeCV / RidgeClassifierCV with a scoring and a cv (sklearn/model_selection/_validation.py
            # `_score`)
            found.add(MEMBER_NOTICE_CATEGORY_USER, "Scoring failed. The score on this train-test partition for these "
                + "parameters will be set to nan (split " + String(Int(a)) + ", alphas[" + String(Int(b)) + "]): the "
                + "metric does not accept these targets or predictions")
        elif code == MEMBER_NOTICE_SELF_K_BEST:
            found.add(MEMBER_NOTICE_CATEGORY_USER, String("k_best is larger than the amount of unlabeled samples. All "
                + "unlabeled samples will be labeled in the first iteration"))
        elif code == MEMBER_NOTICE_TTR_INVERSE:
            # lane w28-compose: TransformedTargetRegressor's check_inverse (sklearn/compose/_target.py)
            found.add(MEMBER_NOTICE_CATEGORY_USER, String("The provided functions or transformer are not strictly "
                + "inverse of each other. If you are sure you want to proceed regardless, set 'check_inverse=False'"))
        elif code == MEMBER_NOTICE_FUNC_INVERSE:
            # lane w550-a1: FunctionTransformer's check_inverse (sklearn/preprocessing/_function_transformer.py)
            found.add(MEMBER_NOTICE_CATEGORY_USER, String("The provided functions are not strictly inverse of each "
                + "other. If you are sure you want to proceed regardless, set 'check_inverse=False'."))
        elif code == MEMBER_NOTICE_HOST_STEP:
            # lane w29-device-io (THE DEVICE HAND-OFF): a step of a GPU chain kept on host views
            found.add(MEMBER_NOTICE_CATEGORY_USER, "mojolearn: step " + String(Int(a)) + " runs its "
                + _host_step_operation(Int(b)) + " on host views: its estimator has no device form of that "
                + "operation, so its input and output cross the bus between the GPU steps")
        elif code == MEMBER_NOTICE_HOST_RAN:
            # lane w749 (AGENTS.md "a GPU request is never silently served on the CPU"): a data-sized part a GPU
            # library computed on the CPU, in core/host_ran.mojo's one form of words (a: the part)
            found.add(MEMBER_NOTICE_CATEGORY_USER, host_ran_text(host_ran_part_owner(Int(a)),
                host_ran_part_name(Int(a)), host_ran_part_why(Int(a))))
        elif code == MEMBER_NOTICE_RIDGE_HOME:
            # lane w1090h: a named Ridge solver that takes host words was given X, y or sample_weight on the device
            # (a: whose fit, b: the solver)
            found.add(MEMBER_NOTICE_CATEGORY_USER, ridge_home_text(Int(a), Int(b)))
        elif code == MEMBER_NOTICE_NUMERIC_SPEED:
            # lane old-python-core r2 F9: a CausalLM construction's NumericProfileSpeedWarning (core/numeric_profile_
            # table.mojo `np_speed_text`, the door's words)
            found.add(MEMBER_NOTICE_CATEGORY_NUMERIC_SPEED, np_speed_text(Int(a)))
        else:
            raise Error("mojolearn: internal error (please report it): unknown fit notice code " + String(code))
    return found^


def member_notices_render(plan: MemberPlan, state: Int) raises -> MemberNoticeTexts:
    """The warnings of the fitted state `state`'s pending notices (core/member_notices.mojo `member_notices_take`:
    nothing is called for a family without MEMBER_CAN_NOTICES). Once per notices read."""
    var words = List[Float64]()
    member_notices_take(plan, state, words)
    return member_notice_texts(words)


def member_notices_render_named(plan: MemberPlan, state: Int, record: MemberSchemaRecord) raises -> MemberNoticeTexts:
    """`member_notices_render` for a state with its record (the C entry `mojolearn_estimator_notice`, the Mojo API's
    `Member.notices`): a notice whose words name a value of the state (MEMBER_NOTICE_RADIUS_OUTLIER: the outlier
    label's repr, core/outlier_label_decode.mojo `outlier_label_reprs`) reads it from `record`. One code compare per
    notice; the reprs only when such a notice is held."""
    var words = List[Float64]()
    member_notices_take(plan, state, words)
    return member_notice_words_told(words, record)


def member_notice_beside(record: MemberSchemaRecord) -> Bool:
    """Whether the state's last fit warns of something its notice words do not hold (`member_notice_words_told`)."""
    return record.fitted and record.name == "TunedThresholdClassifierCV"


def member_notice_words_told(words: List[Float64], record: MemberSchemaRecord) raises -> MemberNoticeTexts:
    """`member_notices_render_named` for a caller that has read the state's notice words."""
    var found = member_notice_texts_named(words, record)
    if member_notice_beside(record):
        # audit w1073a: its make_scorer's own warning, which each threshold's score raises
        for i in range(len(record.keys)):  # small-loop(the state's named values)
            if record.keys[i] == "scoring" and record.values[i].kind == SCHEMA_VALUE_ESTIMATOR and len(
                    record.values[i].handles) > 0:
                var ignored = scorer_ignored_text(Int(record.values[i].handles[0]))
                if ignored.byte_length() > 0:
                    found.add(MEMBER_NOTICE_CATEGORY_USER, ignored^)
    return found^


def member_notice_texts_named(words: List[Float64], record: MemberSchemaRecord) raises -> MemberNoticeTexts:
    """`member_notice_texts` of a state with its record: the words that name a value of the state, or its estimator, read
    it there. Shared by the notices of a fit that returned (`member_notices_render_named`) and of one that refused
    (core/member_state_ops.mojo `_refused_notices`)."""
    var reprs = List[String]()
    for i in range(len(words) // MEMBER_NOTICE_WORDS):  # small-loop(a state's notices: a few)
        if Int(words[MEMBER_NOTICE_WORDS * i]) == MEMBER_NOTICE_RADIUS_OUTLIER:
            reprs = outlier_label_reprs(record, max(len(record.labels), 1))
            break
    var estimator = String("the estimator")
    if record.name == "CalibratedClassifierCV" and len(record.nested_index) == 1 and record.nested_index[0] >= 0:
        estimator = schema_estimator_ref(record.nested_index[0])[].name.copy()
    return _notice_texts(words, reprs, estimator)
