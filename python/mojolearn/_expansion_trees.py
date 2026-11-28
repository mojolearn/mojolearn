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
loads every one of them once, at its import (`_hub_parts.load`, the declared
hub part load), and holds every name it held when the classes were defined
here, with the same identity. Each class's `__module__` is the module that
defines it, and each module registers its own classes with the native owners
(the boost and meta schemas, the native constructors) at its end, in the
order this file registered them.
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

# THE DECLARED HUB PART LOAD (python/mojolearn/_hub_parts.py): name -> the
# algorithm module that defines it, a literal, in the order the names were
# defined in this file before the classes moved to one module per algorithm.
# tools/lane_select.py charges a name a lane uses to its module, and nothing
# else of this table; tools/release_families.py check keeps every listed
# module's top level to definitions and its own registrations.
from . import _hub_parts  # noqa: E402
_hub_parts.load(__name__, {
    "_TreeSave": "_trees_decision_tree", "DecisionTreeClassifier": "_trees_decision_tree",
    "DecisionTreeRegressor": "_trees_decision_tree", "_TREE_SAVE_SCHEMA": "_trees_decision_tree",
    "_TREE_DIGEST_SCHEMA": "_trees_decision_tree",
    "_BaggingBase": "_trees_bagging", "BaggingClassifier": "_trees_bagging", "BaggingRegressor": "_trees_bagging",
    "_AdaBoostBase": "_trees_adaboost", "AdaBoostClassifier": "_trees_adaboost",
    "AdaBoostRegressor": "_trees_adaboost",
    "_DARTBase": "_trees_dart", "DARTRegressor": "_trees_dart", "DARTClassifier": "_trees_dart",
    "_DART_INIT_ARGS": "_trees_dart",
    "RandomTreesEmbedding": "_trees_embedding",
    "VotingClassifier": "_trees_voting", "VotingRegressor": "_trees_voting",
    "_StackingBase": "_trees_stacking", "StackingClassifier": "_trees_stacking",
    "StackingRegressor": "_trees_stacking",
    "MultiOutputRegressor": "_trees_multioutput", "MultiOutputClassifier": "_trees_multioutput",
    "OneVsRestClassifier": "_trees_one_vs_rest",
    "CalibratedClassifierCV": "_trees_calibration",
    "TreeExplainer": "_trees_explainers", "KernelExplainer": "_trees_explainers",
    "PermutationExplainer": "_trees_explainers", "_connect_explainers": "_trees_explainers",
})
del _hub_parts

# The tree meta-estimators' default members (Ridge, LogisticRegression,
# LinearSVC), built once by the estimator hub's pass after every constructor
# is connected (`_native_msel_prep.connect_estimator_defaults`). This door
# enters it (lane hub-reach-1, 2026-11-28): `_families` used to call it for
# every family, which made `import mojolearn` reach the linear model and SVM
# modules in tools/lane_select.py. The same call at the same place of the
# same pass; the names are removed again so the door's namespace is unchanged.
from ._families import after_constructors as _after_constructors  # noqa: E402
from ._native_msel_prep import connect_estimator_defaults as _connect_estimator_defaults  # noqa: E402
_after_constructors(_connect_estimator_defaults)
del _after_constructors, _connect_estimator_defaults
