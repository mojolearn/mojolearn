# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The metrics expansion's shared part: `UndefinedMetricWarning` and the one
import-time connection of the native metric owners (`_NATIVE`,
`_NATIVE_CONTEXT`, `_OP`, `_PROG_CONTEXT`) every metric function calls.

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

# The compiled family owner (bindings/metrics_reg_door.mojo, reached from
# the classical door): the regression metrics above are one native call each.
# It builds each x_metrics program in Mojo, with the typed op and term codes
# (core/metrics_program_plan.mojo), and runs it through the shared program
# runner connected above.
from . import _native_family_bridge  # noqa: E402
_NATIVE, _NATIVE_CONTEXT = _native_family_bridge.connect("metrics")
# Lane ne1-h-labels: operations pass as integer codes from the one native
# table (bindings/native_operation_codes.mojo), read once at import.
from ._native_ops import codes as _operation_codes  # noqa: E402
_OP = _operation_codes()
_native_family_bridge.tables(family_metrics_prog_context=_PROG_CONTEXT,
                             family_metrics_undefined=UndefinedMetricWarning)
# TOMBSTONE: family_metrics_real, family_mexp_integral (dead context entries: no native owner read them) deleted 2026-11-09 by cb99d1b18c; code recoverable at cb99d1b18c^.
# Restore: git apply experiments/removed/dead_code_p5_20261109.patch

from ._native_owner_lifetime import connect_owner_context as _connect_metric_owners
_connect_metric_owners(_NATIVE_CONTEXT)
