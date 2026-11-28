# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TREES LANE'S PUBLIC DOOR.

Owned by the `trees` expansion lane. `mojolearn/__init__.py` imports this
module and makes every name in `__all__` public as `mojolearn.<name>`; a name
that is already public is refused at import. Put the classes here, or import
them here from the lane's own modules. Two optional hooks route a SAVED model
to the CPU (`mojolearn.host_model`); `_classical_host.py` merges them when it is
first imported, after the package, so both may rely on every module existing:

  CLASSICAL_HOST_BASENAMES     {"<the lane's GPU binding>": "<its host binding>"}
  def classical_host_formats() -> {"mojolearn-<format>-1": {"Estimator": HostEstimator}}
                               import `_classical_host` INSIDE it and subclass
                               its `_HostBound`; never import it at module level

PASS 1 (2026-09-27): every class here fits its trees through the EXISTING
forest entry points (the rf and gbdt bindings), which carry the
identical contract on the GPU and on their CPU host bindings. The numeric glue
between fits (votes, weights, drops, calibration) runs in `xtrees/ops.mojo`
(rows 160-169); Python keeps only O(estimators) scalars in fixed order.
KernelExplainer's coalition schedule, Bagging's oob R^2 and AdaBoost's
sample_weight normalization are Mojo (lane cgr4-py-compute).
CalibratedClassifierCV's per-class epilogue moved to xtrees on lane
py-misc-prep (strided platt/isotonic apply, `complement_pairs`, native class
columns and 0/1 targets; its Python reference arm is deleted).

The classes are defined one module per algorithm (`_trees_decision_tree.py`,
`_trees_bagging.py`, `_trees_adaboost.py`, `_trees_dart.py`,
`_trees_embedding.py`, `_trees_voting.py`, `_trees_stacking.py`,
`_trees_multioutput.py`, `_trees_one_vs_rest.py`, `_trees_calibration.py`,
`_trees_explainers.py`) over the shared part `_trees_common.py`; this door
imports every one of them once, at its import, holds every name it held when
the classes were defined here (same identity, `__module__`
`mojolearn._expansion_trees`), and then registers the ensembles and
meta-estimators and connects the native constructors, as it did after them.
"""
from ._trees_common import (  # noqa: F401 - the shared names this door always held
    weakref, _mojolearn_rf, _mojolearn_x_trees, Array, NumericModeMixin, available_if, _trees_x_bind,
    _connect_native_init, forest_estimator, ExtraTreesRegressor, _ET_CLS,
    RandomForestClassifier, RandomForestRegressor, _RF_MODEL_FORMATS, _RF_SAVE_SCHEMA,
    _digest_fields, _native_archive_bridge, _native_trees_bridge,
    _ARCHIVE, _ARCHIVE_CONTEXT, _TREES, _TREES_CONTEXT, _operation_codes, _OP,
    _TE_NATIVE_SPLITS, _TE_ADA_SESSION_SHARE, _KSHAP_FAST_BATCH, _AGN_IDN_SYN_POOL, _PSHAP_DELTA,
    _TreesEnsembleBase, _BoostClassifierScore, _BoostRegressorScore,
    _FitTransformMixin, _MetaClassifierScore, _MetaRegressorScore, _TreesWrapperBase,
)

__all__ = [
    "DecisionTreeClassifier",
    "DecisionTreeRegressor",
    "BaggingClassifier",
    "BaggingRegressor",
    "AdaBoostClassifier",
    "AdaBoostRegressor",
    "DARTRegressor",
    "DARTClassifier",
    "RandomTreesEmbedding",
    "VotingClassifier",
    "VotingRegressor",
    "StackingClassifier",
    "StackingRegressor",
    "MultiOutputClassifier",
    "MultiOutputRegressor",
    "OneVsRestClassifier",
    "CalibratedClassifierCV",
    "TreeExplainer",
    "KernelExplainer",
    "PermutationExplainer",
]

#: name -> the algorithm module that defines it, in the order the names were
#: defined in this file before the classes moved to one module per algorithm.
_PARTS = {
    "_TreeSave": "_trees_decision_tree", "DecisionTreeClassifier": "_trees_decision_tree",
    "DecisionTreeRegressor": "_trees_decision_tree", "_TREE_SAVE_SCHEMA": "_trees_decision_tree",
    "_TREE_DIGEST_SCHEMA": "_trees_decision_tree",
    "_BaggingBase": "_trees_bagging", "BaggingClassifier": "_trees_bagging", "BaggingRegressor": "_trees_bagging",
    "_AdaBoostBase": "_trees_adaboost", "AdaBoostClassifier": "_trees_adaboost",
    "AdaBoostRegressor": "_trees_adaboost",
    "_DARTBase": "_trees_dart", "DARTRegressor": "_trees_dart", "DARTClassifier": "_trees_dart",
    "RandomTreesEmbedding": "_trees_embedding",
    "VotingClassifier": "_trees_voting", "VotingRegressor": "_trees_voting",
    "_StackingBase": "_trees_stacking", "StackingClassifier": "_trees_stacking",
    "StackingRegressor": "_trees_stacking",
    "MultiOutputRegressor": "_trees_multioutput", "MultiOutputClassifier": "_trees_multioutput",
    "OneVsRestClassifier": "_trees_one_vs_rest",
    "CalibratedClassifierCV": "_trees_calibration",
    "TreeExplainer": "_trees_explainers", "KernelExplainer": "_trees_explainers",
    "PermutationExplainer": "_trees_explainers", "_connect_explainers": "_trees_explainers",
}


def _load_parts(namespace):
    # glue: once at import, the door's fixed algorithm modules, then their
    # names in their old order. By a name built at run time, not a static
    # import: tools/lane_select.py follows static imports, and a static edge
    # from this door (which every tree lane reaches through `__init__.py`)
    # would hand every lane that runs one tree algorithm every other one's
    # module. Each algorithm module imports this door back
    # (`__package__ + "._expansion_trees"`, an edge the selector follows).
    import importlib
    modules = {}
    for part in dict.fromkeys(_PARTS.values()):  # glue: the door's algorithm modules, once at import
        modules[part] = vars(importlib.import_module(f"{__package__}.{part}"))
    for name, part in _PARTS.items():  # glue: the names this door holds, once at import
        namespace[name] = modules[part][name]


_load_parts(globals())
del _load_parts, _PARTS


# The registrations below name classes of several algorithm modules; they run
# here, once at import, after every class exists (the names are this door's,
# bound by `_load_parts`).
# The bagged and boosted ensembles' native owner (bindings/trees_public_boost_door.mojo):
# each class's schema, the member classes it assembles and their fixed tables.
_BOOST_MEMBERS = dict(trees_dt_classifier=DecisionTreeClassifier, trees_dt_regressor=DecisionTreeRegressor,
                      trees_rf_classifier=RandomForestClassifier, trees_rf_regressor=RandomForestRegressor,
                      trees_ada_losses=AdaBoostRegressor._LOSSES)
_native_trees_bridge.register_boost(BaggingClassifier, "bagging_classifier", **_BOOST_MEMBERS)
_native_trees_bridge.register_boost(BaggingRegressor, "bagging_regressor")
_native_trees_bridge.register_boost(AdaBoostClassifier, "ada_classifier")
_native_trees_bridge.register_boost(AdaBoostRegressor, "ada_regressor")
_native_trees_bridge.register_boost(DARTClassifier, "dart_classifier")
_native_trees_bridge.register_boost(DARTRegressor, "dart_regressor")
_native_trees_bridge.register_boost(RandomTreesEmbedding, "rte")


# The meta-estimators' native owner (bindings/trees_public_meta_door.mojo): each
# class's schema.
_native_trees_bridge.register_meta(VotingClassifier, "voting_classifier")
_native_trees_bridge.register_meta(VotingRegressor, "voting_regressor")
_native_trees_bridge.register_meta(StackingClassifier, "stacking_classifier")
_native_trees_bridge.register_meta(StackingRegressor, "stacking_regressor")
_native_trees_bridge.register_meta(MultiOutputRegressor, "multioutput_regressor")
_native_trees_bridge.register_meta(MultiOutputClassifier, "multioutput_classifier")
_native_trees_bridge.register_meta(OneVsRestClassifier, "ovr")
_native_trees_bridge.register_meta(CalibratedClassifierCV, "calibrated")


# glue: set_params rebuilds these through their native constructors with no
# Python __init__ frame (python/mojolearn/_mode.py `_connect_native_init`);
# each argument tuple mirrors the __init__ body of its class above.
_DART_INIT_ARGS = (
    "n_estimators", "learning_rate", "num_leaves", "max_depth", "min_child_samples", "reg_lambda", "max_bin",
    "drop_rate", "max_drop", "skip_drop", "xgboost_dart_mode", "uniform_drop", "drop_seed", "random_state",
    "reg_alpha", "max_delta_step", "colsample_bytree", "subsample", "subsample_freq", "feature_fraction_seed",
    "bagging_seed", "numeric_mode", "device")
_connect_native_init(DARTRegressor, _TREES, _OP.trees_dart_construct, _DART_INIT_ARGS, _TREES_CONTEXT)
_connect_native_init(DARTClassifier, _TREES, _OP.trees_dart_construct, _DART_INIT_ARGS, _TREES_CONTEXT)
_connect_native_init(TreeExplainer, _TREES, _OP.trees_explainer_init,
                     ("model", "data", "feature_perturbation", "model_output", "numeric_mode", "device"), _TREES_CONTEXT)
_connect_native_init(KernelExplainer, _TREES, _OP.trees_agnostic_kernel_init,
                     ("model", "data", "random_state", "link", "numeric_mode", "device"), _TREES_CONTEXT)
_connect_native_init(PermutationExplainer, _TREES, _OP.trees_agnostic_permutation_init,
                     ("model", "data", "random_state", None, "numeric_mode", "device"), _TREES_CONTEXT)
