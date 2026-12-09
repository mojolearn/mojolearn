# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN half of `bindings/_mojolearn_x_linear.mojo` (wave 8 run split,
2026-11-12): the native publication of the GPU binding's linear entry tables,
called once from the module builder. Typed Mojo only, no Python import
(tools/python_free_dirs.sh). Moved word for word."""
from glm.linear_entry_table import LinearEntryKey, linear_table_publish, LINEAR_TABLE_X_LINEAR, LINEAR_TABLE_TSQR
from x_decomp.descriptor_schema import XD_ABI_NAME, XD_OPERATION_COUNT
from x_decomp.tsqr_descriptor_device import x_linear_tsqr_device_v1, X_LINEAR_TSQR_DEVICE_API  # moved (split-stack-linalg)
from glm.linear_fit_types import RIDGE_FIT_ABI
from x_linear.linear_entry_table_ext import xl_ops_publish
from x_linear.xlinear_member import xlinear_member_publish
from x_linear.sgd_member import sgd_member_publish
from x_linear.ridge_descriptor_device import ridge_fit_device_v1, RIDGE_FIT_DEVICE_API
from x_linear.ops_entry_device import x_linear_ops_device_v1, XLINEAR_OPS_DEVICE_API
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE


def _publish_linear_entry_table() raises:
    # Native publication only; the existing capsule ABI remains for clients
    # not yet converted. The original descriptor owner has image lifetime.
    var api = RIDGE_FIT_DEVICE_API.get_or_create_ptr()
    var key = LinearEntryKey(GLOBAL_NUMERIC_MODE, (1 if COMPILED_VENDOR == "metal" else 2 if COMPILED_VENDOR == "cuda" else 3 if COMPILED_VENDOR == "hip" else -1))
    linear_table_publish[LINEAR_TABLE_X_LINEAR](key,
        Int(api[].entries.unsafe_ptr()), [String(RIDGE_FIT_ABI)], [1], [ridge_fit_device_v1])
    # LinearRegression's TSQR table (x_linear/tsqr_descriptor_device.mojo; lane untangle-loads-2, 2026-12-02):
    # the fit's route reads it here, not from the decomposition binding's LINEAR_TABLE_DECOMP.
    var tsqr = X_LINEAR_TSQR_DEVICE_API.get_or_create_ptr()
    linear_table_publish[LINEAR_TABLE_TSQR](key,
        Int(tsqr[].entries.unsafe_ptr()), [String(XD_ABI_NAME)], [XD_OPERATION_COUNT], [x_linear_tsqr_device_v1])
    # The x_linear operations table (core/linear_entry_table_ext.mojo): the
    # native owner of the linear expansion estimators calls these entries.
    var ops = XLINEAR_OPS_DEVICE_API.get_or_create_ptr()
    xl_ops_publish(key, Int(ops[].entries.unsafe_ptr()), x_linear_ops_device_v1)
    # The XLinear family's member entry (core/xlinear_member.mojo); a build
    # with no vendor (-1) publishes no member entry.
    if key.vendor >= 0:
        xlinear_member_publish(key.mode, key.vendor, Int(ops[].entries.unsafe_ptr()))
        sgd_member_publish(key.mode, key.vendor, Int(ops[].entries.unsafe_ptr()))
