# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The metrics' score tables: `UndefinedMetricWarning` and the one
import-time connection of the shared x_metrics program runner
(`_PROG_CONTEXT`), with the shared-context tables every estimator's `score`
reads (`family_metrics_prog_context`, `family_metrics_undefined`, the
`_mojolearn_metrics` binding connection).

An estimator's `score` (R^2, accuracy) runs inside its own family's compiled
owner: the label door reads `_PROG_CONTEXT` from this module
(bindings/classical_labels_door.mojo `_accuracy_context`) and the family
doors read the shared-context keys (bindings/metrics_program_door.mojo,
bindings/metrics_native_support_door.mojo). None of them calls the metrics
door, so this module does not connect it: the metric FUNCTIONS' native owner
is `_metrics_door.py`, imported by the metric function modules only (lane
hub-reach-2, 2026-11-28). The estimator hub imports this module
(`_families._connect_pass`), so an edit to a metric function selects the
lanes that run metric functions, not every estimator lane.

`_expansion_metrics.py` is the door that holds the public names; each group
of metric functions lives in its own module (`_metrics_<group>.py`) so an edit
to one group is an edit to that group's file only.
"""


class UndefinedMetricWarning(UserWarning):
    """scikit-learn's `UndefinedMetricWarning` (a UserWarning): a metric that
    is ill-defined for the input and was set to a fallback value. Defined
    here so the metrics do not import scikit-learn."""


# Import-time connection of the shared native program runner. Every x_metrics
# program is built in Mojo (bindings/metrics_program_door.mojo `MetricDoorProg`, bindings/metrics_reg_run.mojo `_Reg`,
# bindings/msel_split_door.mojo `_fold_rows_run`, core/metrics_program_plan.mojo);
# no Python program object exists, so the runner gets no Python program class.
# TOMBSTONE: the Python program builders `_Prog`, `_Reg`, `_group`, `_counts`, `_scan_flag`, `_proba`,
# `_targets`, `_pos_label`, `fold_rows`, `_fold_rows_run`, `_r2_sums_of` and their helpers (dead copies of the
# native owners above; lane pyout-metrics-cnn) deleted 2026-11-11; code recoverable at 6f82d0255d.
from ._native_arena_prog import connect as _connect_arena_prog
_PROG_CONTEXT = _connect_arena_prog("x_metrics", None)[1]

# The tables the family doors read from the shared context, once, at import.
from . import _native_family_bridge  # noqa: E402
_native_family_bridge.tables(family_metrics_prog_context=_PROG_CONTEXT,
                             family_metrics_undefined=UndefinedMetricWarning)
# TOMBSTONE: family_metrics_real, family_mexp_integral (dead context entries: no native owner read them) deleted 2026-11-09 by cb99d1b18c; code recoverable at cb99d1b18c^.
# Restore: git apply experiments/removed/dead_code_p5_20261109.patch
# The metrics binding's connection in the shared context (its device and CPU
# images by mode, `family_binding_connections`), which estimator doors resolve
# by name (`estimator_binding*("_mojolearn_metrics", ...)`). It was connected
# by `_metrics_impl`'s import, which the estimator hub ran for every estimator
# family; connected here, at the same point, so every family reads what it read.
_native_family_bridge.connect_bindings("_mojolearn_metrics")
