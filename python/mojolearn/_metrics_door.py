# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The metric functions' one native owner connection (`_NATIVE`,
`_NATIVE_CONTEXT`, `_OP`): the metrics door (bindings/classical_metrics_door.mojo,
`family_metrics_native_call` of the metrics runtime host), through which every
public metric function is one call.

Imported by the metric function modules (`_metrics_<group>.py`) and the door
that holds their names (`_expansion_metrics.py`), never by the estimator hub:
an estimator's `score` runs inside its own family's owner and reads only the
score tables of `_metrics_common.py` (lane hub-reach-2, 2026-11-28). Until then
this connection was part of `_metrics_common.py`, which the hub imports.
"""

# The shared program runner first, as before: the metrics door runs every
# x_metrics program through it.
from . import _metrics_common  # noqa: F401

# The metrics binding's connection in the shared context (its device and CPU
# images by mode, `family_binding_connections`), which the metric functions'
# doors resolve by name (`estimator_binding*("_mojolearn_metrics", ...)`:
# providers/python/metric_binding_pyapi_pack.mojo, bindings/metric_resident_labels_door.mojo).
# `_metrics_common.py` made it until lane metrics-split-1 (2026-11-28), at this
# point of this import; it now connects the score binding only, so the metric
# functions connect their own binding here, once, before their door.
from . import _native_family_bridge  # noqa: E402
_native_family_bridge.connect_bindings("_mojolearn_metrics")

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

from ._native_owner_lifetime import connect_owner_context as _connect_metric_owners  # noqa: E402
_connect_metric_owners(_NATIVE_CONTEXT)
