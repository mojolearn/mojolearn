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
  member_notice_category_name(c)      the Python class of a category ("UserWarning", "RuntimeWarning",
                                      "UndefinedMetricWarning", "DataConversionWarning": scikit-learn's
                                      sklearn.exceptions classes)

The header constants (MOJOLEARN_NOTICE_<CODE>, MOJOLEARN_NOTICE_CATEGORY_<NAME>) are generated from core/
member_notices.mojo and this file by tools/ops/gen_member_schema.py into capi/mojolearn_estimators.h.

ONE COPY: the Python PACK still holds its own copy of these words (bindings/ is not edited before the Python pass,
AGENTS.md "The order"); the Python pass deletes it and raises these texts (REMOVAL OWED, recorded in the lane's
RESULT). A text a code cannot give from its triple alone (MEMBER_NOTICE_SCORE_FAILED: the failure's words live in
the search result's `score_failed` list) says where its words are.

Cost: once per notices read, a handful of notices per fitted state; nothing per row. Serial by nature. No state.
"""
from core.member_abi import MemberPlan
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
from core.member_abi import (
    MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION, MEMBER_OP_SCORE,
    MEMBER_OP_SCORE_SAMPLES, MEMBER_OP_TRANSFORM,
)
from core.member_notices import MEMBER_NOTICE_TTR_INVERSE  # lane w28-compose
from core.member_notices import MEMBER_NOTICE_FUNC_INVERSE  # lane w550-a1
from core.member_notices import MEMBER_NOTICE_MVN_NOT_PSD  # lane w530-t18
from core.member_notices import MEMBER_NOTICE_SELF_NO_UNLABELED, MEMBER_NOTICE_SELF_K_BEST  # audit w550-a7a
from core.member_notice_code_warm_start import MEMBER_NOTICE_WARM_NO_TREES  # lane w665: a leaf
from core.member_notice_code_warm_balanced import MEMBER_NOTICE_WARM_BALANCED  # lane w665: a leaf
from core.member_notice_code_ridge_positive import MEMBER_NOTICE_RIDGE_POSITIVE_CUT  # lane w708: a leaf
from core.member_notice_code_cv_score import MEMBER_NOTICE_CV_SCORE_FAILED  # lane w708a: a leaf
from core.member_notice_code_gram_recomputed import MEMBER_NOTICE_GRAM_RECOMPUTED  # lane w732: a leaf
from core.member_notice_code_glasso import MEMBER_NOTICE_GLASSO_CUT  # lane w734: a leaf
from core.member_notice_code_birch_subclusters import MEMBER_NOTICE_BIRCH_SUBCLUSTERS  # lane w735: a leaf
from core.member_notice_code_birch_tree_host import MEMBER_NOTICE_BIRCH_TREE_HOST  # lane w748: a leaf
from core.member_notice_code_agglo_components import MEMBER_NOTICE_AGGLO_COMPONENTS  # lane w735: a leaf
from core.member_notice_code_max_iter import MEMBER_NOTICE_MAX_ITER_REACHED  # audit w736a: a leaf
from core.member_notice_code_nmf_nndsvd import MEMBER_NOTICE_NMF_NNDSVD_ZEROS  # audit w736a: a leaf
from core.member_notice_code_host_ran import MEMBER_NOTICE_HOST_RAN  # lane w749: a leaf
from core.host_ran import host_ran_text, host_ran_part_owner, host_ran_part_name, host_ran_part_why  # lane w749
from core.member_schema_state import MemberSchemaRecord
from core.outlier_label_decode import outlier_label_reprs  # lane doors-meta D4 (a leaf)
from core.member_schema_text import schema_float_g
from core.float_text import schema_float_e  # lane w734a: the graphical lasso's '%.3e'
from core.numeric_profile_table import np_speed_text
from core.rf_notices import rf_notice_text, RF_NOTICE_MAX_SAMPLES_IGNORED, RF_NOTICE_OOB_PARTIAL, RF_NOTICE_ALL
from core.spectral_init_notice import umap_init_fallback_words, umap_neighbors_truncated_words

#: A warning's Python class (`member_notice_category_name`): builtins.UserWarning, builtins.RuntimeWarning, and
#: scikit-learn's sklearn.exceptions.UndefinedMetricWarning (a UserWarning subclass in scikit-learn).
comptime MEMBER_NOTICE_CATEGORY_USER = 1
comptime MEMBER_NOTICE_CATEGORY_RUNTIME = 2
comptime MEMBER_NOTICE_CATEGORY_UNDEFINED_METRIC = 3
#: lane old-python-core r2 F1: scikit-learn's sklearn.exceptions.DataConversionWarning (a UserWarning subclass there;
#: the Python runtime's own class of that name without scikit-learn): a column-vector y raveled for a fit whose y is a
#: vector (core/member_state_ops.mojo `member_state_fit`; the old package's bindings/mojolearn/_sk_validate.py:447-455)
comptime MEMBER_NOTICE_CATEGORY_DATA_CONVERSION = 4
#: lane old-python-core r2 F1: builtins.DeprecationWarning (a `.npy` header's invalid escape sequence, the old
#: package's bindings/classical_archive_output_door.mojo:24-43; KernelDensity's size-1 array bandwidth)
comptime MEMBER_NOTICE_CATEGORY_DEPRECATION = 5
#: lane old-python-core r2 F9: numpy's ComplexWarning (numpy.exceptions.ComplexWarning, a RuntimeWarning subclass;
#: the Python runtime's own class of that name without it): complex values cast to real, the imaginary part discarded
#: (Prophet's complex ds / y: sequence/prophet_member_form.mojo; the old bindings/mojolearn/_x_sequence_prophet.py:243)
comptime MEMBER_NOTICE_CATEGORY_COMPLEX = 6
#: lane old-python-core r2 F9: the old package's mojolearn.NumericProfileSpeedWarning (a UserWarning subclass; the
#: Python runtime's class of that name): MEMBER_NOTICE_NUMERIC_SPEED (bindings/mojolearn/_numeric_profile.py:258)
comptime MEMBER_NOTICE_CATEGORY_NUMERIC_SPEED = 7
#: lane deleted-api-audit: scikit-learn's sklearn.exceptions.FitFailedWarning (a RuntimeWarning subclass there; Python
#: raises scikit-learn's class when it is imported, else RuntimeWarning, as the old package's
#: bindings/msel_common_door.mojo:125-135 `msel_fit_failed_warn` did at e8b04101e1^; every other adapter names it
#: "FitFailedWarning"): a search or cross-validation whose numeric error_score kept going past failed fits
#: (model_selection/meta_admit_search.mojo `msel_some_fits_failed_words`'s warning)
comptime MEMBER_NOTICE_CATEGORY_FIT_FAILED = 8
#: lane w641 (T1 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md): SciPy's scipy.optimize.OptimizeWarning (a
#: UserWarning subclass there; the adapter's own class of that name): minimize's unknown solver options and an initial
#: guess outside the bounds (scipy/optimize/_optimize.py:176-182 `_check_unknown_options`, :785 and :3553)
comptime MEMBER_NOTICE_CATEGORY_OPTIMIZE = 9
#: audit w656a (T9 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md): SciPy's scipy.stats.ConstantInputWarning (a
#: RuntimeWarning subclass there, through DegenerateDataWarning: scipy/stats/_warnings_errors.py:4-18; SciPy's own
#: class when scipy.stats is imported, else the adapter's class of that name): pearsonr of a constant input
#: (scipy/stats/_stats_py.py:4712-4727; x_prep/stats_measures_entry.mojo `_pearsonr`, which writes the 10 itself)
comptime MEMBER_NOTICE_CATEGORY_CONSTANT_INPUT = 10

#: numpy's words when a complex array is cast to a real dtype (numpy/_core/src/multiarray/convert_datatype.c; the old
#: door bindings/prophet_buffers_pyapi_door.mojo:158 raised them through numpy's own astype), raised as
#: MEMBER_NOTICE_CATEGORY_COMPLEX
comptime MEMBER_NOTICE_COMPLEX_TEXT: StaticString = "Casting complex values to real discards the imaginary part"
#: lane old-python-core r2 F9: numpy's words for float() of a size-1 array of ndim > 0 (NumPy 1.25's deprecation; the
#: old bindings/host_kde_bandwidth_native_unpack.mojo:101), raised as MEMBER_NOTICE_CATEGORY_DEPRECATION by a fit whose
#: "scalar_from_size1" param was given one (core/member_state_ops.mojo `_size1_notices`)
comptime MEMBER_NOTICE_SIZE1_SCALAR_TEXT: StaticString = "Conversion of an array with ndim > 0 to a scalar is deprecated, and will error in future. Ensure you extract a single element from your array before performing this operation. (Deprecated NumPy 1.25.)"

#: scikit-learn's `column_or_1d(y, warn=True)` words (sklearn/utils/validation.py; the old package's
#: bindings/classical_warnings_unpack.mojo:11 COLUMN_WARNING), raised as MEMBER_NOTICE_CATEGORY_DATA_CONVERSION
comptime MEMBER_NOTICE_COLUMN_Y_TEXT: StaticString = "A column-vector y was passed when a 1d array was expected. Please change the shape of y to (n_samples, ), for example using ravel()."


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


def member_notice_category_name(category: Int) -> String:
    """The Python class name of a category ("" for an unknown one)."""
    if category == MEMBER_NOTICE_CATEGORY_USER:
        return String("UserWarning")
    if category == MEMBER_NOTICE_CATEGORY_RUNTIME:
        return String("RuntimeWarning")
    if category == MEMBER_NOTICE_CATEGORY_UNDEFINED_METRIC:
        return String("UndefinedMetricWarning")
    if category == MEMBER_NOTICE_CATEGORY_DATA_CONVERSION:
        return String("DataConversionWarning")
    if category == MEMBER_NOTICE_CATEGORY_DEPRECATION:
        return String("DeprecationWarning")
    if category == MEMBER_NOTICE_CATEGORY_COMPLEX:
        return String("ComplexWarning")
    if category == MEMBER_NOTICE_CATEGORY_NUMERIC_SPEED:
        return String("NumericProfileSpeedWarning")
    if category == MEMBER_NOTICE_CATEGORY_FIT_FAILED:
        return String("FitFailedWarning")
    if category == MEMBER_NOTICE_CATEGORY_OPTIMIZE:
        return String("OptimizeWarning")
    if category == MEMBER_NOTICE_CATEGORY_CONSTANT_INPUT:
        return String("ConstantInputWarning")
    return String("")


def member_npy_escape_text(kind: Int, value: Int) -> String:
    """The DeprecationWarning of a `.npy` header literal's invalid escape (core/native_archive_unicode.mojo
    `warning_kind` / `warning_value`), in Python's words as the old door built them
    (bindings/classical_archive_output_door.mojo `archive_warning_pack`): kind 2 an octal escape above 0o377 (its three
    digits), else the escaped character. Once per warning of a load."""
    var message = String("invalid escape sequence '\\")
    if kind == 2:
        message = String("invalid octal escape sequence '\\")
        message += chr(48 + ((value >> 6) & 7))
        message += chr(48 + ((value >> 3) & 7))
        message += chr(48 + (value & 7))
    else:
        message += chr(value)
    message += "'"
    return message^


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
    return _notice_texts(words, none)


def _notice_texts(words: List[Float64], outlier_reprs: List[String]) raises -> MemberNoticeTexts:
    """`member_notice_texts`' body; `outlier_reprs` each output's outlier_label repr (MEMBER_NOTICE_RADIUS_OUTLIER,
    `member_notices_render_named`; empty: the output's number is shown)."""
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
            # result's `score_failed` list at index a (core/msel_search_run.mojo); the triple alone does not hold them
            found.add(MEMBER_NOTICE_CATEGORY_USER, "Scoring failed: the words of this failure are entry "
                + String(Int(a)) + " of the search result's score_failed field")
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
        elif code == MEMBER_NOTICE_RIDGE_POSITIVE_CUT:
            # lane w708: Ridge / RidgeClassifier with positive=True (sklearn/linear_model/_ridge.py `_solve_lbfgs`)
            found.add(MEMBER_NOTICE_CATEGORY_USER, "The lbfgs solver did not converge. Try increasing max_iter or tol. "
                + "Currently: max_iter=" + (String("None") if a < 0.0 else String(Int(a))) + " and tol="
                + schema_float_g(b))
        elif code == MEMBER_NOTICE_GRAM_RECOMPUTED:
            # lane w732: Lasso / ElasticNet with a Gram matrix as precompute (sklearn/linear_model/_base.py `_pre_fit`)
            found.add(MEMBER_NOTICE_CATEGORY_USER, String("Gram matrix was provided but X was centered to fit ")
                + "intercept: recomputing Gram matrix.")
        elif code == MEMBER_NOTICE_GLASSO_CUT:
            # lane w734: GraphicalLasso / GraphicalLassoCV (sklearn/covariance/_graph_lasso.py `_graphical_lasso`)
            found.add(MEMBER_NOTICE_CATEGORY_USER, "graphical_lasso: did not converge after " + String(Int(a))
                + " iteration: dual gap: " + schema_float_e(b, 3))
        elif code == MEMBER_NOTICE_BIRCH_SUBCLUSTERS:
            # lane w735: Birch (sklearn/cluster/_birch.py `_global_clustering`)
            found.add(MEMBER_NOTICE_CATEGORY_USER, "Number of subclusters found (" + String(Int(a)) + ") by BIRCH is less "
                + "than (" + String(Int(b)) + "). Decrease the threshold.")
        elif code == MEMBER_NOTICE_BIRCH_TREE_HOST:
            # lane w748: a GPU library's Birch says where its tree was built (hierarchy/cf_tree.mojo); not scikit-learn's
            found.add(MEMBER_NOTICE_CATEGORY_USER, "Birch: the clustering feature tree was built on the CPU (" + String(Int(a))
                + " rows inserted one after the other: each row's place depends on every row before it). The grouping "
                + "of the subclusters, the labels and the distances ran on the GPU.")
        elif code == MEMBER_NOTICE_AGGLO_COMPONENTS:
            # lane w735: a connectivity matrix of several components (sklearn/cluster/_agglomerative.py
            # `_fix_connectivity`)
            found.add(MEMBER_NOTICE_CATEGORY_USER, "the number of connected components of the connectivity matrix is "
                + String(Int(a)) + " > 1. Completing it to avoid stopping the tree early.")
        elif code == MEMBER_NOTICE_MAX_ITER_REACHED:
            # audit w736a: NMF and MiniBatchNMF (sklearn/decomposition/_nmf.py, both `_fit_transform`)
            found.add(MEMBER_NOTICE_CATEGORY_USER, "Maximum number of iterations " + String(Int(a)) + " reached. "
                + "Increase it to improve convergence.")
        elif code == MEMBER_NOTICE_NMF_NNDSVD_ZEROS:
            # audit w736a: NMF (sklearn/decomposition/_nmf.py NMF._check_params)
            found.add(MEMBER_NOTICE_CATEGORY_USER, String("The multiplicative update ('mu') solver cannot update zeros ")
                + "present in the initialization, and so leads to poorer results when used jointly with "
                + "init='nndsvd'. You may try init='nndsvda' or init='nndsvdar' instead.")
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
        elif code == MEMBER_NOTICE_NUMERIC_SPEED:
            # lane old-python-core r2 F9: a CausalLM construction's NumericProfileSpeedWarning (core/numeric_profile_
            # table.mojo `np_speed_text`, the door's words)
            found.add(MEMBER_NOTICE_CATEGORY_NUMERIC_SPEED, np_speed_text(Int(a)))
        else:
            raise Error("member ABI: unknown fit notice code " + String(code))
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
    var reprs = List[String]()
    for i in range(len(words) // MEMBER_NOTICE_WORDS):  # small-loop(a state's notices: a few)
        if Int(words[MEMBER_NOTICE_WORDS * i]) == MEMBER_NOTICE_RADIUS_OUTLIER:
            reprs = outlier_label_reprs(record, max(len(record.labels), 1))
            break
    return _notice_texts(words, reprs)
