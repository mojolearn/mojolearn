# SPDX-License-Identifier: Apache-2.0
"""Neural-network estimators in scikit-learn's layout.

`mojolearn.neural_network.MLPClassifier` and `mojolearn.neural_network.MLPRegressor` are the
scikit-learn style multi-layer perceptrons, also available as `mojolearn.MLPClassifier` and
`mojolearn.MLPRegressor`.
"""
# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net) deleted 2026-12-01 by e8d019abd5; code recoverable at e8d019abd5^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SMALL_MLP_TRAINER.patch
# (`SmallMLPTrainer`, the fixed 8-16-3 trainer; `Sequential().linear(16).relu().linear(3)` serves its use.)

__all__ = []


# scikit-learn keeps MLPClassifier and MLPRegressor in this module; they resolve from
# the package at first use (`_sklearn_modules`).
from ._sklearn_modules import LAYOUT as _SKLEARN_LAYOUT, lazy_exports as _lazy_exports  # noqa: E402
__getattr__ = _lazy_exports("neural_network")
__all__ += _SKLEARN_LAYOUT["neural_network"]
