# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RFE'S WORDS AND ITS IMPORTANCE SOURCE (lane seams, 2026-12-10; layer-ens-audit.md 'Owed': "RFE words/types
(RfeSource, RFE_*, rfe_block_of) to a core words module"): moved UNCHANGED out of x_prep/prep_select_run.mojo, which
imports them back. Shared by the RFE fit's RUN (x_prep/prep_select_run.mojo, the prep group), the meta admission
(model_selection/meta_admit_select.mojo: an RFE's importance source, its counts' kinds) and the META member's RFE kind
(ensemble/ensemble_member.mojo: the resolved counts, the final plan), so neither group imports the other's module for
them. Everything here reads only core words (core/member_abi.mojo, core/member_families.mojo): the counts, the block
codes, the named-array table and the source rule are pure functions of their arguments, called once per construction
or per RFE fit; nothing here loops over rows or rounds. No state.
"""
from core.member_abi import (
    MemberPlan, MEMBER_CAN_COEF, MEMBER_CAN_IMPORTANCES, MEMBER_CAN_CLASSIFIER, MEMBER_BLOCK_COEF,
    MEMBER_BLOCK_FEATURE_IMPORTANCES, MEMBER_BLOCK_FAMILY,
)
from core.member_families import (
    MEMBER_FAMILY_NAIVE_BAYES, MEMBER_FAMILY_DISCRIMINANT, MEMBER_FAMILY_KERNEL_SVM, MEMBER_FAMILY_KERNEL_RIDGE,
    MEMBER_FAMILY_KERNEL_APPROX, MEMBER_FAMILY_GP, MEMBER_FAMILY_KMEANS, MEMBER_FAMILY_XCLUSTER, MEMBER_FAMILY_MIXTURE,
    MEMBER_FAMILY_DECOMPOSITION, MEMBER_FAMILY_XDECOMP, MEMBER_FAMILY_SCALER, MEMBER_FAMILY_PREP, MEMBER_FAMILY_SELECT,
    MEMBER_FAMILY_XLINEAR, MEMBER_FAMILY_PLS, MEMBER_FAMILY_XNEIGHBORS,
)


# ---------------------------------------------------------------- RFE
comptime RFE_SELECT_HALF = 0      # n_features_to_select None: d // 2
comptime RFE_SELECT_FRACTION = 1  # a float in (0, 1): int(fraction * d)
comptime RFE_SELECT_COUNT = 2     # anything else: int(value)


def rfe_select_count(d: Int, kind: Int, fraction: Float64, count: Int) -> Int:
    """n_features_to_select: None -> d // 2; a float in (0, 1) ->
    int(fraction * d); else int(value); then at least 1."""
    var nsel = count
    if kind == RFE_SELECT_HALF:
        nsel = d // 2
    elif kind == RFE_SELECT_FRACTION:
        nsel = Int(fraction * Float64(d))
    return max(1, nsel)


def rfe_step_count(d: Int, is_fraction: Bool, fraction: Float64, count: Int) raises -> Int:
    """step: a float below 1 -> int(max(1, step * d)); else int(step)."""
    var step = count
    if is_fraction:
        var v = fraction * Float64(d)
        step = 1 if v <= 1.0 else Int(v)
    if step <= 0:
        raise Error("ValueError: mojolearn: step must be > 0")
    return step


#: The refusal of an estimator with neither coef_ nor feature_importances_ under importance_getter='auto' (the
#: door's own words, before and after lane mf-shaprfe).
comptime RFE_NO_IMPORTANCES = "mojolearn: RFE needs an estimator with coef_ or feature_importances_"


struct RfeSource(Copyable, Movable):
    """Where a native member's round importances come from: `block` (0: no block this kind exports; the door
    keeps the estimator's own doors) and `squared` (a coefficient block, or a named attribute path, squared and
    summed over its rows); or `refusal`, non-empty: the words RFE raises before any round is fitted."""
    var block: Int
    var squared: Bool
    var refusal: String

    def __init__(out self, block: Int, squared: Bool, var refusal: String):
        self.block = block
        self.squared = squared
        self.refusal = refusal^


def rfe_member_source(family: Int, mask: Int, getter: String, estimator: String) -> RfeSource:
    """The importance block of a member KIND (`mask`: its kind-exact capabilities) for importance_getter
    `getter` ('auto', 'coef_' or 'feature_importances_'): 'auto' takes MEMBER_BLOCK_COEF (squared) when the
    kind exports it, else MEMBER_BLOCK_FEATURE_IMPORTANCES as given; a named attribute takes that block, squared,
    as the attribute path squares it. A kind with neither block is REFUSED, and the caller raises the words
    only when an elimination round reads importances (scikit-learn reads none when n_features_to_select keeps
    every column): 'auto' in the door's words (RFE_NO_IMPORTANCES: neither attribute exists on the fitted
    estimator, scikit-learn's `_get_feature_importances` raises there too), a named attribute in scikit-learn's
    attrgetter's (`estimator` the class name). The kernel SVM kinds (SVC, SVR) export MEMBER_BLOCK_COEF only
    with kernel='linear' (lane mf-rfe7); any other kernel answers 'auto' and 'coef_' in the SVM coef_
    operation's words (bindings/svc_kernel_query_unpack.mojo `svc_coef_unpack`, as the door's attribute read
    raised them; scikit-learn's `coef_` property raises an AttributeError there too).
    History: lane mf-shaprfe refused the naive Bayes and discriminant kinds, mf-meta5b the XNeighbors kinds,
    mf-imp6 gave the Gbdt kinds their importance block. Lane mf-rfe7: every other kind without either block
    is refused in the same words (block 0 with no words, which kept the estimator's own doors, is gone with
    them: the doors' attribute reads found neither attribute on those kinds either)."""
    var auto = getter == "auto"
    if getter != "feature_importances_" and (mask & MEMBER_CAN_COEF) != 0:
        return RfeSource(MEMBER_BLOCK_COEF, True, String(""))
    if getter != "coef_" and (mask & MEMBER_CAN_IMPORTANCES) != 0:
        return RfeSource(MEMBER_BLOCK_FEATURE_IMPORTANCES, not auto, String(""))
    if family == MEMBER_FAMILY_KERNEL_SVM and getter != "feature_importances_":
        var svm = String("SVC") if (mask & MEMBER_CAN_CLASSIFIER) != 0 else String("SVR")
        return RfeSource(0, False, "AttributeError: mojolearn " + svm + ": coef_ is only available for kernel='linear'")
    if auto:
        return RfeSource(0, False, String(RFE_NO_IMPORTANCES))
    return RfeSource(0, False, "AttributeError: '" + estimator + "' object has no attribute '" + getter + "'")


# A fitted attribute named by importance_getter that a member exports as one block, or one row of a block
# (lanes mf-rfe7, mf-rfe7b): THE NAMED-ARRAY TABLE, one entry per family, built from the attributes each
# family's PACK writes from an exported block (providers/python/member_<family>_boundary_door.mojo). The block
# names are mirrored here so this RUN imports no member module; each line names its source. An entry is a
# BLOCK CODE: the block, plus (row + 1) << 16 when the attribute is one row of a multi-row block
# (`rfe_block_code`, decoded by `rfe_member_importances`). A width other than the round's columns raises the
# deleted door's words there (`_keys_of`: "RFE importances have k columns, expected m").
comptime _ROW_SHIFT = 65536
comptime _F = MEMBER_BLOCK_FAMILY
# Round b (lane mf-member8): attributes a PACK computes rather than copies, served natively by the getter (no
# block code): BayesianRidge's sigma_ (V diag(1 / (alpha_ ev + lambda_)) V', formed from the factor block and the
# scalars as its first read forms it: x_linear/bayes_sigma_run.mojo `xl_bayes_sigma_run`), and the X_scale_ of
# BayesianRidge / ARDRegression (ones, as PACK writes them).
comptime RFE_COMPUTED_BAYES_SIGMA = 1099511627776   # 2^40
comptime RFE_COMPUTED_ONES = 2199023255552          # 2^41


def rfe_block_code(block: Int, row: Int) -> Int:
    """The block code of `block` (row -1: the whole block; else that row of it)."""
    return block + (row + 1) * _ROW_SHIFT


def rfe_block_of(code: Int) -> Int:
    """The member block of a block code."""
    return code % _ROW_SHIFT


def rfe_row_of(code: Int) -> Int:
    """The row of a block code (-1: the whole block)."""
    return code // _ROW_SHIFT - 1


def _nb_named(kind: Int, name: String) -> Int:
    # core/naive_bayes_member.mojo NB_KIND_* / NB_BLOCK_*; member_naive_bayes_boundary_door PACK.
    if kind == 0:  # GaussianNB
        if name == "theta_":
            return _F  # NB_BLOCK_THETA
        if name == "var_":
            return _F + 1  # NB_BLOCK_VAR
        return 0
    if kind == 4:  # CategoricalNB: its arrays are lists per feature in scikit-learn
        return 0
    if name == "feature_log_prob_":
        return _F + 6  # NB_BLOCK_LOG_PROB
    if name == "feature_count_":
        return _F + 8  # NB_BLOCK_FEATURE_COUNT
    return 0


def _da_named(kind: Int, name: String) -> Int:
    # core/discriminant_member.mojo DA_BLOCK_*: means_ both kinds, LDA (kind 0) xbar_.
    if name == "means_":
        return _F  # DA_BLOCK_MEANS
    if kind == 0 and name == "xbar_":
        return _F + 2  # DA_BLOCK_XBAR
    if kind == 0 and name == "covariance_":
        # Round b (lane mf-member8): DA_BLOCK_COV, d x d, published by PACK for solver 'lsqr' / 'eigen' or
        # store_covariance=True (as scikit-learn's LDA); otherwise refused at admission in attrgetter's words.
        return _F + 7
    return 0


def _xdecomp_named(kind: Int, name: String) -> Int:
    # core/xdecomp_member.mojo XDECOMP_KIND_* / XDECOMP_BLOCK_COMPONENTS (+ k); member_xdecomp_boundary_door PACK.
    if kind == 14:  # EllipticEnvelope / MinCovDet
        if name == "location_":
            return _F
        if name == "raw_location_":
            return _F + 2
        if name == "raw_covariance_":
            return _F + 3
        if name == "covariance_":
            return _F + 4
        if name == "precision_":
            # Round b (lane mf-member8): the stored precision block (d x d); store_precision=False publishes None,
            # refused at admission in the words scikit-learn's `_get_feature_importances` fails with.
            return _F + 1
        return 0
    if kind == 0 and name == "mean_":  # IncrementalPCA (lane mf-member8): XDECOMP_BLOCK_MEAN, 1 x features
        return _F + 2
    if kind == 0 and name == "var_":  # XDECOMP_BLOCK_VAR, 1 x features
        return _F + 3
    # IncrementalPCA, NMF, Gaussian / Sparse RandomProjection, FastICA, FactorAnalysis, (MiniBatch)DictionaryLearning,
    # (MiniBatch)SparsePCA, LatentDirichletAllocation: components_ (components x features).
    if name == "components_" and (kind == 0 or kind == 3 or kind == 5 or kind == 6 or kind == 7 or kind == 8
                                  or kind == 9 or kind == 10 or kind == 12 or kind == 13 or kind == 15):
        return _F
    return 0


def _scaler_named(kind: Int, name: String) -> Int:
    # core/scaler_member.mojo SCALER_BLOCK_STATS (MEMBER_BLOCK_FAMILY): StandardScaler 3 x features (mean_, var_,
    # scale_); MinMaxScaler 5 x features (data_min_, data_max_, data_range_, scale_, min_).
    if kind == 0:
        if name == "mean_":
            return rfe_block_code(_F, 0)
        if name == "var_":
            return rfe_block_code(_F, 1)
        if name == "scale_":
            return rfe_block_code(_F, 2)
        return 0
    if kind == 1:
        if name == "data_min_":
            return rfe_block_code(_F, 0)
        if name == "data_max_":
            return rfe_block_code(_F, 1)
        if name == "data_range_":
            return rfe_block_code(_F, 2)
        if name == "scale_":
            return rfe_block_code(_F, 3)
        if name == "min_":
            return rfe_block_code(_F, 4)
    return 0


def _prep_named(kind: Int, name: String) -> Int:
    # core/prep_member.mojo PREP_KIND_* / PREP_BLOCK_*; member_prep_boundary_door PACK.
    if kind == 0:  # RobustScaler
        if name == "center_":
            return _F  # PREP_BLOCK_CENTER
        if name == "scale_":
            return _F + 1  # PREP_BLOCK_SCALE
        return 0
    if kind == 1:  # MaxAbsScaler
        if name == "max_abs_":
            return _F  # PREP_BLOCK_MAX_ABS
        if name == "scale_":
            return _F + 1
        return 0
    if kind == 7 and name == "statistics_":  # SimpleImputer (round b, lane mf-member8): PREP_BLOCK_CENTER, 1 x features
        return _F
    if kind == 5 and name == "quantiles_":  # QuantileTransformer
        return _F + 2  # PREP_BLOCK_EXTRA
    if kind == 6 and name == "lambdas_":  # PowerTransformer
        return _F + 2
    return 0


def _select_named(kind: Int, name: String) -> Int:
    # core/select_member.mojo SELECT_KIND_* / SELECT_BLOCK_*.
    if kind == 0 and name == "variances_":
        return _F  # SELECT_BLOCK_VARIANCES
    # SelectKBest (kind 1) and the univariate selectors on its body (kinds 2 .. 6, lane w550-a2): the same blocks
    if kind >= 1 and kind <= 6 and name == "scores_":
        return _F  # SELECT_BLOCK_SCORES
    if kind >= 1 and kind <= 6 and name == "pvalues_":
        return _F + 2  # SELECT_BLOCK_PVALUES
    return 0


def rfe_named_block(family: Int, kind: Int, name: String) -> Int:
    """THE NAMED-ARRAY TABLE (module note above): the block code a kind exports under the public attribute
    `name` when its PACK writes that attribute from the block (or one row of it), else 0. scikit-learn's RFE
    reads any attribute by name (attrgetter), squares it and sums it over rows; the deleted door read the
    fitted estimator's fields the same way. Families: naive Bayes, discriminant, kernel SVM (support_vectors_),
    kernel ridge (X_fit_), Nystroem (components_), Gaussian processes (X_train_), KMeans and MiniBatchKMeans /
    BisectingKMeans / MeanShift (cluster_centers_), mixtures (means_), PCA / TruncatedSVD (components_, PCA
    mean_), the extra decompositions and MinCovDet, StandardScaler / MinMaxScaler (their rows), RobustScaler,
    MaxAbsScaler, QuantileTransformer, PowerTransformer, VarianceThreshold / SelectKBest, ARD / BayesianRidge
    (lambda_, X_offset_), PLS (_x_mean, _x_std)."""
    if family == MEMBER_FAMILY_NAIVE_BAYES:
        return _nb_named(kind, name)
    if family == MEMBER_FAMILY_DISCRIMINANT:
        return _da_named(kind, name)
    if family == MEMBER_FAMILY_KERNEL_SVM:
        return _F + 1 if name == "support_vectors_" else 0  # svm/kernel_svm_member.mojo _B_VECTORS
    if family == MEMBER_FAMILY_KERNEL_RIDGE:
        return _F if name == "X_fit_" else 0  # kernel_methods/kernel_ridge_member.mojo _B_X_FIT
    if family == MEMBER_FAMILY_KERNEL_APPROX:
        return _F if (kind == 0 and name == "components_") else 0  # Nystroem FAMILY+0
    if family == MEMBER_FAMILY_GP:
        return _F if name == "X_train_" else 0  # gaussian_process/gp_member.mojo _B_X
    if family == MEMBER_FAMILY_KMEANS:
        return _F if name == "cluster_centers_" else 0  # core/kmeans_member.mojo _BLOCK_CENTERS
    if family == MEMBER_FAMILY_XCLUSTER:
        # MiniBatchKMeans, BisectingKMeans, MeanShift, AffinityPropagation: PACK's cluster_centers_ is FAMILY+0
        # (lane mf-member8: AffinityPropagation's centers are the centroid-fit entry's exemplar rows, kept in the
        # state and exported as that block, x_cluster/xcluster_member.mojo `_affinity_fit`; an affinity='precomputed'
        # fit publishes none: bindings/member_rfe_boundary_door.mojo refuses the name there in
        # attrgetter's words, and a fit with no exemplar exports a 0 x features block, squared and summed to
        # zeros as scikit-learn's `_get_feature_importances` sums its empty cluster_centers_).
        if kind == 5 and name == "means_":
            # Round b (lane mf-member8): BayesianGaussianMixture (and GaussianMixture on this kind's plain words):
            # means_ is the entry's f[1] block (_BLOCK_BGMM + 1 = FAMILY+9), n_components x features.
            return _F + 9
        return _F if ((kind == 0 or kind == 1 or kind == 2 or kind == 4) and name == "cluster_centers_") else 0
    if family == MEMBER_FAMILY_MIXTURE:
        return _F + 1 if name == "means_" else 0  # member_mixture_boundary_door PACK: means_ (k x d)
    if family == MEMBER_FAMILY_DECOMPOSITION:
        if name == "components_":
            return _F  # DECOMP_BLOCK_COMPONENTS
        return _F + 1 if (kind == 0 and name == "mean_") else 0  # PCA DECOMP_BLOCK_MEAN
    if family == MEMBER_FAMILY_XDECOMP:
        return _xdecomp_named(kind, name)
    if family == MEMBER_FAMILY_SCALER:
        return _scaler_named(kind, name)
    if family == MEMBER_FAMILY_PREP:
        return _prep_named(kind, name)
    if family == MEMBER_FAMILY_SELECT:
        return _select_named(kind, name)
    if family == MEMBER_FAMILY_XLINEAR:
        if kind == 5 and name == "lambda_":
            return _F + 1  # XL_MEMBER_BLOCK_LAMBDA (ARDRegression)
        if kind == 5 and name == "sigma_":
            return _F + 8  # XL_MEMBER_BLOCK_SIGMA (ARDRegression, kept x kept: the width check decides)
        if kind == 4 and name == "sigma_":
            return RFE_COMPUTED_BAYES_SIGMA
        if (kind == 4 or kind == 5) and name == "X_scale_":
            return RFE_COMPUTED_ONES
        return _F + 9 if ((kind == 4 or kind == 5) and name == "X_offset_") else 0  # XL_MEMBER_BLOCK_X_OFFSET
    if family == MEMBER_FAMILY_XNEIGHBORS and kind == 0:
        # Round b (lane mf-member8): NearestCentroid (core/xneighbors_member.mojo NC_BLOCK_*): centroids_ and
        # deviations_ (classes x features), within_class_std_dev_ (features); scikit-learn publishes all three.
        if name == "centroids_":
            return _F
        if name == "within_class_std_dev_":
            return _F + 1
        return _F + 2 if name == "deviations_" else 0
    if family == MEMBER_FAMILY_PLS:
        if name == "_x_mean":
            return _F
        return _F + 1 if name == "_x_std" else 0
    return 0


def rfe_member_source_named(family: Int, kind: Int, mask: Int, getter: String, estimator: String) -> RfeSource:
    """`rfe_member_source` for any importance_getter attribute name (lane mf-rfe7): 'auto', 'coef_' and
    'feature_importances_' as there; any other name the block `rfe_named_block` gives it (squared, as the
    attribute path squares it), else scikit-learn's attrgetter words, raised before the first round fits."""
    if getter == "auto" or getter == "coef_" or getter == "feature_importances_":
        return rfe_member_source(family, mask, getter, estimator)
    var block = rfe_named_block(family, kind, getter)
    if block != 0:
        return RfeSource(block, True, String(""))
    return RfeSource(0, False, "AttributeError: '" + estimator + "' object has no attribute '" + getter + "'")


def rfe_final_plan(plan: MemberPlan, importance_word: Bool) -> MemberPlan:
    """The final fit's plan: the estimator's plain fit, with the importance
    word the rounds set cleared (nobody reads the final fit's importances,
    and computing them costs a column-major copy of the block)."""
    var final = plan.copy()
    if importance_word:
        final.params[10] = 0.0
    return final^
