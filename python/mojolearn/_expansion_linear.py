# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LINEAR LANE'S PUBLIC DOOR.

Owned by the `linear` expansion lane. `mojolearn/__init__.py` imports this
module and makes every name in `__all__` public as `mojolearn.<name>`; a name
that is already public is refused at import. Put the classes here, or import
them here from the lane's own modules. Two optional hooks route a SAVED model
to the CPU (`mojolearn.host_model`); `_classical_host.py` merges them when it is
first imported, after the package, so both may rely on every module existing:

  CLASSICAL_HOST_BASENAMES     {"_mojolearn_x_linear": "_mojolearn_x_linear_host"}
  def classical_host_formats() -> {"mojolearn-<format>-1": {"Estimator": HostEstimator}}
                               import `_classical_host` INSIDE it and subclass
                               its `_HostBound`; never import it at module level

Every fit here is one call into `_mojolearn_x_linear` (`x_linear_fit`), whose
source is x_linear/ (one sequential schedule, the same on the CPU host
binding and on the device); every score is `x_linear_decision`. The public
methods are one call into the native owner (bindings/x_linear_native_door.mojo),
which validates, encodes labels, assigns CV folds (integers) and unpacks the
flat float32 result. NumPy-free (NUMPY_FREE_CONTRACT.md).

The classes are defined one module per algorithm (`_linear_sgd.py`,
`_linear_glm.py`, `_linear_huber.py`, `_linear_bayes.py`, `_linear_lars.py`,
`_linear_quantile.py`, `_linear_ridge.py`, `_linear_cv.py`,
`_linear_logistic_cv.py`, `_linear_isotonic.py`) over the shared part
`_linear_common.py`; this door imports every one of them once, at its import,
and holds every name it held when the classes were defined here, with the
same identity and `__module__` (`mojolearn._expansion_linear`).
"""
from ._linear_common import (  # noqa: F401 - the shared names this door always held
    _backend, NumericModeMixin, available_if, NativeParamsSetter, _BINDING,
    ALGO_SGD, ALGO_GLM, ALGO_HUBER, ALGO_BAYES, ALGO_ARD,
    ALGO_LARS, ALGO_QUANTILE, ALGO_RIDGE, ALGO_ENETCV, ALGO_LOGCV, ALGO_ISOTONIC,
    ALGO_ISOTONIC_PREDICT, ALGO_RIDGE_KFOLD, LINK_IDENTITY, LINK_EXP, LINK_SIGMOID,
    _ROWS_SGD_PROBA, _ROWS_LRCV_PROBA, _ROWS_HUBER_OUT, _LinearClassifierMixin, _LinearRegressorMixin,
    _SGD_CLF_LOSS, _SGD_REG_LOSS, _SGD_PENALTY, _SGD_LR, _SGD_SUM_LOSSES,
    _native_x_linear_bridge, _XL_CALL, _XL_CONTEXT,
)

__all__ = ["SGDClassifier", "SGDRegressor", "PoissonRegressor", "GammaRegressor", "TweedieRegressor",
           "HuberRegressor",
           "BayesianRidge", "ARDRegression",
           "Lars", "LassoLars",
           "QuantileRegressor",
           "Perceptron", "PassiveAggressiveClassifier",
           "PassiveAggressiveRegressor", "SGDOneClassSVM",
           "RidgeClassifier", "RidgeCV",
           "LassoCV", "ElasticNetCV", "LogisticRegressionCV",
           "IsotonicRegression"]

#: name -> the algorithm module that defines it, in the order the names were
#: defined in this file before the classes moved to one module per algorithm.
_PARTS = {
    "SGDClassifier": "_linear_sgd", "SGDRegressor": "_linear_sgd",
    "_GLMBase": "_linear_glm", "_glm_init": "_linear_glm", "PoissonRegressor": "_linear_glm",
    "GammaRegressor": "_linear_glm", "TweedieRegressor": "_linear_glm",
    "HuberRegressor": "_linear_huber",
    "BayesianRidge": "_linear_bayes", "ARDRegression": "_linear_bayes",
    "Lars": "_linear_lars", "LassoLars": "_linear_lars",
    "QuantileRegressor": "_linear_quantile",
    "Perceptron": "_linear_sgd", "PassiveAggressiveClassifier": "_linear_sgd",
    "PassiveAggressiveRegressor": "_linear_sgd", "SGDOneClassSVM": "_linear_sgd",
    "RidgeClassifier": "_linear_ridge", "RidgeCV": "_linear_ridge",
    "LassoCV": "_linear_cv", "ElasticNetCV": "_linear_cv",
    "LogisticRegressionCV": "_linear_logistic_cv",
    "IsotonicRegression": "_linear_isotonic",
}


def _load_parts(namespace):
    # glue: once at import, the door's fixed algorithm modules, then their
    # names in their old order. By a name built at run time, not a static
    # import: tools/lane_select.py follows static imports, and a static edge
    # from this door (which every linear lane reaches through `__init__.py`)
    # would hand every lane that runs one linear algorithm every other one's
    # module. Each algorithm module imports this door back
    # (`__package__ + "._expansion_linear"`, an edge the selector follows).
    import importlib
    modules = {}
    for part in dict.fromkeys(_PARTS.values()):  # glue: the door's algorithm modules, once at import
        modules[part] = vars(importlib.import_module(f"{__package__}.{part}"))
    for name, part in _PARTS.items():  # glue: the names this door holds, once at import
        namespace[name] = modules[part][name]


_load_parts(globals())
del _load_parts, _PARTS
