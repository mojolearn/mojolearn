# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PREP LANE'S PUBLIC DOOR.

Owned by the `prep` expansion lane. `mojolearn/__init__.py` imports this
module and makes every name in `__all__` public as `mojolearn.<name>`; a name
that is already public is refused at import. Put the classes here, or import
them here from the lane's own modules. Two optional hooks route a SAVED model
to the CPU (`mojolearn.host_model`); `_classical_host.py` merges them when it is
first imported, after the package, so both may rely on every module existing:

  CLASSICAL_HOST_BASENAMES     {"_mojolearn_x_prep": "_mojolearn_x_prep_host"}
  def classical_host_formats() -> {"mojolearn-<format>-1": {"Estimator": HostEstimator}}
                               import `_classical_host` INSIDE it and subclass
                               its `_HostBound`; never import it at module level

HOW THE CLASSES COMPUTE. Every number these estimators produce comes out of
ONE binding entry, `x_prep_run`, which runs a PROGRAM of units
(x_prep/common.mojo) over one float32 arena: the GPU binding
(`_mojolearn_x_prep`) launches a thread per unit, the host binding
(`_mojolearn_x_prep_host`, what `_backend.binding` returns on a CPU-only
install) runs the same units in a loop. Python here only lays out the arena,
lists the stages and reads results back; the only arithmetic it does is
integer bookkeeping and IEEE basic operations on scalar parameters.

EXCEPTIONS, named (python_work_audit prep; each is host float64 Python today
and none is covered by a ledger row yet): KBinsDiscretizer's cumulative sample
weights and 53-bit uniform scaling (`_draw`-driven subsample); IterativeImputer's
truncated-normal posterior draw (in Mojo since lane py-runtime round 3:
bindings/normal_dist_helpers_pack.mojo) and the O(d^2) `_abs_corr` /
`_neighbours` normalisation (n_nearest_features). IterativeImputer with a
user `estimator` otherwise runs its data-sized plumbing as x_prep units
(x_prep/iterative.mojo `ii_rcount` .. `ii_scatter`: row selection, gathers,
the clipped float32 store; the stop is `ii_rowabs` / `ii_conv`).
"""

__all__ = ["f_classif", "rank_genes_groups", "f_regression", "r_regression", "chi2", "mutual_info_classif", "mutual_info_regression", "RobustScaler", "MaxAbsScaler", "OrdinalEncoder", "OneHotEncoder", "TargetEncoder", "SimpleImputer", "KBinsDiscretizer",
           "GaussianNB", "MultinomialNB", "BernoulliNB",
           "LinearDiscriminantAnalysis", "QuadraticDiscriminantAnalysis",
           "QuantileTransformer", "PowerTransformer", "Normalizer", "PolynomialFeatures", "SplineTransformer", "Binarizer", "LabelEncoder", "LabelBinarizer", "MultiLabelBinarizer", "IterativeImputer", "VarianceThreshold", "SelectKBest", "RFE", "ComplementNB", "CategoricalNB",
           # lane sc-prep-1: the count-data transformers
           "TotalCountNormalizer", "Log1pTransformer", "ClippedStandardScaler", "HighlyVariableGenes", "RegressOut",
           # lane sc-scrublet-1: the doublet detector
           "Scrublet",
           # lane sc-cyto-1: the cytometry arcsinh
           "ArcsinhTransformer",
           # lane survival-1: the survival functions
           "KaplanMeierFitter", "logrank_test", "multivariate_logrank_test",
           # lane scorecard-1: the scorecard and inference functions
           "woe_binning", "woe_transform", "select_features_by_iv", "scorecard_points", "scorecard_score",
           "population_stability_index", "characteristic_stability_index", "ks_2samp", "scorecard_ks",
           "logistic_inference",
           # lane stats-kit-1: the statistics functions
           "mannwhitneyu", "ranksums", "wilcoxon", "ttest_ind", "ttest_rel", "ttest_1samp", "false_discovery_control",
           "multipletests"]

# ONE MODULE PER NATIVE OWNER (lane py-algo-b, 2026-11-28). This door held every
# prep estimator, so an edit to one estimator's glue was an edit to the file
# every prep lane (and every lane of a family whose members are prep
# estimators) runs. The classes and functions now live, moved whole, in the
# module of the native owner they call (`_prep_common.py` holds what they
# share); this door imports NONE of them at its top. A name is resolved here by
# importing its one module at its first read (`__getattr__`) and is then kept
# in this namespace, so `from mojolearn._expansion_prep import X`, the package's
# lazy table (`_LAZY_NAMES` routes these names here) and `__all__` are what
# they were. Module NAMES only, never a static import: tools/lane_select.py
# seeds a lane that names a class with the module that defines it, and a static
# edge here would hand every lane that reaches this door the whole family.
#: name -> the module that defines it (every top-level name this module had).
_EXPORTS = {
    **dict.fromkeys((
        "array", "math", "numbers", "operator", "os", "_backend", "_pm", "Array", "_labels", "_arena_io",
        "SklearnTagsMixin", "available_if", "_PARAMS_METADATA", "_PARAMS_METADATA_CONTEXT", "_sklearn_tags",
        "_DECLARED_PARAMS_SET", "_DECLARED_PARAMS_CONTEXT", "_native_robust_method", "_BINDING", "_OPS",
        "_prep_binding", "_optional_prep_entry", "_XB", "_switch", "_blocked", "_X_PREP2_QSELECT", "_Scratch",
        "_Prog", "_mode", "encode_labels", "decode_labels", "_PrepBase"), "_prep_common"),
    **dict.fromkeys((
        "MaxAbsScaler", "_connect_maxabs_scaler", "_register_maxabs_scaler", "_MAXABS_CALL",
        "_MAXABS_CONTEXT"), "_prep_maxabs"),
    **dict.fromkeys((
        "RobustScaler", "_connect_robust_scaler", "_register_robust_scaler", "_ROBUST_CALL",
        "_ROBUST_CONTEXT"), "_prep_robust"),
    **dict.fromkeys((
        "_StatelessFitTransform", "QuantileTransformer", "PowerTransformer", "Normalizer", "PolynomialFeatures",
        "Binarizer", "_SelectorMixin", "VarianceThreshold", "_CountTransformer", "TotalCountNormalizer",
        "Log1pTransformer", "ClippedStandardScaler", "HighlyVariableGenes", "RegressOut", "_connect_stateless",
        "_STATELESS_CALL", "_STATELESS_CONTEXT", "ArcsinhTransformer"), "_prep_stateless"),
    **dict.fromkeys((
        "_Classifier", "GaussianNB", "_DiscreteNB", "MultinomialNB", "BernoulliNB", "LinearDiscriminantAnalysis",
        "QuadraticDiscriminantAnalysis", "ComplementNB", "CategoricalNB", "_connect_arena_prog", "_PROG_CALL",
        "_PROG_CONTEXT", "_connect_classify", "_CLS_CALL", "_CLS_CONTEXT"), "_prep_classify"),
    **dict.fromkeys((
        "_EncodeFitTransform", "OrdinalEncoder", "OneHotEncoder", "TargetEncoder", "SimpleImputer",
        "KBinsDiscretizer", "SplineTransformer", "LabelEncoder", "LabelBinarizer", "MultiLabelBinarizer",
        "IterativeImputer", "f_classif", "chi2", "rank_genes_groups", "f_regression", "r_regression",
        "SelectKBest", "_MI_WORK", "mutual_info_classif", "mutual_info_regression", "RFE", "_connect_encode",
        "_ENCODE_CALL", "_ENCODE_CONTEXT", "_connect_composition", "_COMPOSITION_CALL"), "_prep_encode"),
    # lane sc-scrublet-1: defined in `_prep_stateless` (its native kind), read through `_prep_scrublet`, which
    # connects the PCA and k-NN bindings its fit calls when the name is first read (no other prep import pays it)
    "Scrublet": "_prep_scrublet",
    # lane survival-1: the survival functions (one native call each, the prep door's survival codes)
    **dict.fromkeys(("KaplanMeierFitter", "StatisticalResult", "logrank_test", "multivariate_logrank_test"),
                    "_survival"),
    # lane scorecard-1: the scorecard and inference functions, one module (it imports the encode owner only)
    **dict.fromkeys((
        "woe_binning", "woe_transform", "select_features_by_iv", "scorecard_points", "scorecard_score",
        "population_stability_index", "characteristic_stability_index", "ks_2samp", "scorecard_ks",
        "logistic_inference"), "_prep_scorecard"),
    # lane stats-kit-1: the statistics functions (one native call each, the prep door's statistics codes)
    **dict.fromkeys(("mannwhitneyu", "ranksums", "wilcoxon", "ttest_ind", "ttest_rel", "ttest_1samp",
                     "false_discovery_control", "multipletests", "MannwhitneyuResult", "RanksumsResult",
                     "WilcoxonResult", "TtestResult"), "_stats"),
}
#: what `dir()` of this module listed before the split
_DIR = frozenset(_EXPORTS) | {"__all__", "__builtins__", "__cached__", "__doc__", "__file__", "__loader__",
                              "__name__", "__package__", "__spec__"}


def __getattr__(name):
    # glue: once per name, at its first read: import the one module that defines it
    where = _EXPORTS.get(name)
    if where is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    value = getattr(import_module(f"{__package__}.{where}"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(_DIR)  # glue: module attribute names for dir


# `_families.load_all()` (verify, the worker processes) loads every prep
# estimator through `_families.EAGER_BEFORE`, which names the six `_prep_*`
# modules (lane py-tables-1); this door loads none of them itself.

