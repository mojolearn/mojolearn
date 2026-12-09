# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN piece of `bindings/_mojolearn_x_metrics.mojo`: the native publication of the metrics
program entry table at module init. Typed Mojo only, no Python import
(tools/python_free_dirs.sh); moved byte for byte from the binding (lane
rs-metrics-estimators, 2026-11-12)."""
from glm.linear_entry_table import LinearEntryKey, linear_table_publish, LINEAR_TABLE_METRICS
from core.xmetrics_descriptor_schema import METRICS_PROGRAM_ABI, MP_OPERATION_COUNT
from checks.numerics import GLOBAL_NUMERIC_MODE
from x_metrics.descriptor_device import metrics_program_device_v1, METRICS_PROGRAM_DEVICE_API
from checks.vendor import COMPILED_VENDOR

def _publish_linear_entry_table() raises:
    # Native publication only; the existing capsule ABI remains for clients
    # not yet converted. The original descriptor owner has image lifetime.
    var api = METRICS_PROGRAM_DEVICE_API.get_or_create_ptr()
    var key = LinearEntryKey(GLOBAL_NUMERIC_MODE, (1 if COMPILED_VENDOR == "metal" else 2 if COMPILED_VENDOR == "cuda" else 3 if COMPILED_VENDOR == "hip" else -1))
    linear_table_publish[LINEAR_TABLE_METRICS](key,
        Int(api[].entries.unsafe_ptr()), [String(METRICS_PROGRAM_ABI)], [MP_OPERATION_COUNT], [metrics_program_device_v1])
