# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE METRICS LANE'S DOOR.

Owned by the `metrics` expansion lane. `mojolearn/__init__.py` imports this
module and makes every name in `__all__` public as `mojolearn.<name>`. The
lane's functions belong to `mojolearn.metrics` (and, for the splitters,
`mojolearn.model_selection`), the way scikit-learn places them, so `__all__`
here is EMPTY on purpose and `_metrics_impl.py` re-exports the functions
below under `mojolearn.metrics`.

HOW THE FUNCTIONS COMPUTE. Every O(n) quantity comes out of ONE binding
entry, `x_metrics_run`, which runs a PROGRAM of units (x_metrics/common.mojo)
over one float32 arena: the GPU binding (`_mojolearn_x_metrics`) launches a
thread per unit, the host binding (`_mojolearn_x_metrics_host`, what
`_backend.binding` returns on a CPU-only install) runs the same units in a
loop. The native owners lay out the arena, list the stages and read the
per-class / per-column Float32 results back; this module only connects them.

THE EPILOGUE (DEVIATION 6106, narrowed 2026-09-28). What is left after the
O(n) folds is O(classes) arithmetic on those Float32 results: ratios,
averages, a square root. It runs here, in IEEE binary64 with ONLY + - * / and
sqrt, each correctly rounded on every host Python runs on, in a fixed
left-to-right order (and `_portable_math` for the rare logarithm), and only on
O(classes), O(outputs) or O(candidates x folds) scalars; `**`, `pow` and libm
transcendentals are not allowed. Any epilogue whose term count scales with
rows, curve points, contingency cells or k^2 * d runs in
x_metrics/epilogue.mojo under the same operation rules, the only route (lane
pyglue-sweep, 2026-10-03: the Python fallbacks and the
MOJOLEARN_METRICS_EPILOGUE=python reference arm are gone). That is bitwise the same on every machine by the IEEE standard, and it
is scikit-learn's own precision for the same step.

THE FILES (lane py-algo-a3, 2026-11-28). The functions live one module per
group of native operations (`_metrics_classification.py`,
`_metrics_regression.py`, `_metrics_curves.py`, `_metrics_ranking.py`,
`_metrics_cluster.py`, `_metrics_reports.py`) over `_metrics_common.py`
(`UndefinedMetricWarning` and the program runner) and `_metrics_door.py` (the
one native owner connection). This door
loads them once, at its import (`_hub_parts.load`, the declared hub part load),
and holds every name it held when they were defined here, with the same
identity, including `_PROG_CONTEXT` (bindings/classical_labels_door.mojo reads
it from `_metrics_common.py`, which the estimator hub imports without this
door; lane hub-reach-2). Each function's `__module__` is the module that
defines it.
"""
__all__ = []

_BINDING = "_mojolearn_x_metrics"

# TOMBSTONE: `_OPS` (the x_metrics op name -> id dict, handed to every native metric program as a Python
# context table and snapshotted per program) deleted 2026-11-12 by lane metric-programs-2: the codes are
# the typed table core/metrics_program_plan.mojo `metric_opcode`; code recoverable at 4f5a5ae6d8.


# TOMBSTONE: `_binding` (the Python numeric_mode string check and binding load; no product caller: every
# function below is one native call and its mode is resolved and refused natively,
# bindings/classical_labels_door.mojo `_metrics_mode`) and the unused Python copies of the x_metrics kind
# tables `_CM_*`, `_WSUM_BLOCK`, `_NORM_MODES`, `_KAPPA_W`, `_ROW`, `_CF_OUT`, `_CF_CHUNK`, `_CO_*`, `_RANK_*`,
# `_ROC_ONE_CLASS`, `_OVO_WORDS`, `_ROWS_MSG` (their owners are bindings/metrics_exp_cls_door.mojo and
# core/metrics_program_plan.mojo) deleted 2026-11-15 by lane py-metrics; code recoverable at fcc934a37c.


# TOMBSTONE: P1_DEAD_PY_CURVE_DRIVERS (removed: the unreachable Python curve/metric drivers _FoldCurve, _curves, _fold_curves, _curve_out, _ovr, roc_auc_options, ... and the other unreferenced work functions of _expansion_metrics, _expansion_decomp, _expansion_prep, preprocessing, linear_model, _linalg_impl, _expansion_neighbors, _labels; their native owners are bindings/metrics_exp_curve.mojo and bindings/mcls_ranking.mojo) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
# Restore: experiments/removed/P1_DEAD_PY_CURVE_DRIVERS.patch.


# The shared part (bindings/mojolearn/_metrics_common.py: the warning class and
# the program runner's score tables; bindings/mojolearn/_metrics_door.py: the
# metrics door), run once, before any metrics module.
from ._metrics_common import (  # noqa: F401 - the shared names this door always held
    UndefinedMetricWarning, _connect_arena_prog, _PROG_CONTEXT, _native_family_bridge,
)
from ._metrics_door import (  # noqa: F401,E402 - the shared names this door always held
    _NATIVE, _NATIVE_CONTEXT, _operation_codes, _OP, _connect_metric_owners,
)

# THE DECLARED HUB PART LOAD (bindings/mojolearn/_hub_parts.py): name -> the
# metrics module that defines it, a literal, in the order the names were
# defined in this file before the functions moved to one module per group.
# tools/lane_select.py charges a name a lane uses to its module, and nothing
# else of this table; tools/release_families.py check keeps every listed
# module's top level to definitions.
from . import _hub_parts  # noqa: E402
_hub_parts.load(__name__, {
    "multilabel_confusion_matrix": "_metrics_classification",
    "precision_recall_fscore_support": "_metrics_classification",
    "fbeta_score": "_metrics_classification", "jaccard_score": "_metrics_classification",
    "balanced_accuracy_score": "_metrics_classification", "matthews_corrcoef": "_metrics_classification",
    "cohen_kappa_score": "_metrics_classification", "hamming_loss": "_metrics_classification",
    "zero_one_loss": "_metrics_classification", "accuracy_fraction": "_metrics_classification",
    "class_likelihood_ratios": "_metrics_classification",
    "positive_likelihood_ratio": "_metrics_classification",
    "negative_likelihood_ratio": "_metrics_classification",
    "classification_report": "_metrics_classification",
    "regression_error_options": "_metrics_regression", "mean_squared_log_error": "_metrics_regression",
    "root_mean_squared_log_error": "_metrics_regression",
    "mean_absolute_percentage_error": "_metrics_regression", "mean_pinball_loss": "_metrics_regression",
    "median_absolute_error": "_metrics_regression", "max_error": "_metrics_regression",
    "explained_variance_score": "_metrics_regression", "r2_score_options": "_metrics_regression",
    "mean_tweedie_deviance": "_metrics_regression", "mean_poisson_deviance": "_metrics_regression",
    "mean_gamma_deviance": "_metrics_regression", "d2_tweedie_score": "_metrics_regression",
    "d2_pinball_score": "_metrics_regression", "d2_absolute_error_score": "_metrics_regression",
    "roc_curve": "_metrics_curves", "det_curve": "_metrics_curves", "auc": "_metrics_curves",
    "average_precision_score": "_metrics_curves", "top_k_accuracy_score": "_metrics_curves",
    "brier_score_loss": "_metrics_ranking", "d2_log_loss_score": "_metrics_ranking",
    "d2_brier_score": "_metrics_ranking", "hinge_loss": "_metrics_ranking", "dcg_score": "_metrics_ranking",
    "ndcg_score": "_metrics_ranking", "coverage_error": "_metrics_ranking",
    "label_ranking_average_precision_score": "_metrics_ranking", "label_ranking_loss": "_metrics_ranking",
    "contingency_matrix": "_metrics_cluster", "pair_confusion_matrix": "_metrics_cluster",
    "normalized_mutual_info_score": "_metrics_cluster", "adjusted_mutual_info_score": "_metrics_cluster",
    "calinski_harabasz_score": "_metrics_cluster", "davies_bouldin_score": "_metrics_cluster",
    "regression_report": "_metrics_reports", "ranking_report": "_metrics_reports",
})
del _hub_parts
