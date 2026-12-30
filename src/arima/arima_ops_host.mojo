# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CPU column of the ARIMA operations entry (arima/arima_entry_table.mojo
has its operations and layouts). The fit is `arima/host/`'s restatement
(`arima_host_fit_into`); prediction and forecast are
arima/arima_ops_host_inference.mojo's. One request is one fit or one prediction; it has no
independent units to split here.
"""
from arima.arima_ops_host_inference import arima_ops_host_absent, arima_ops_host_inference
from arima.host.arima_host_entries import arima_host_fit_into
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from arima.arima_entry_table import (
    ARIMA_OP_FLAGS, ARIMA_OP_VENDOR, ARIMA_OP_MODE, ARIMA_OP_FIT, ARIMA_OP_ORDER_CAPS, ARIMA_HAS_FIT,
    arima_ops_check_spans,
)
from core.hostptr import f32_ptr, i32_ptr
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report


def arima_ops_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        arima_ops_check_spans(operation, aa, na, pp, np, ff, nf, result)
        var r = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)
        if operation == ARIMA_OP_FLAGS:
            r[] = ARIMA_HAS_FIT
        elif operation == ARIMA_OP_VENDOR:
            r[] = 0
        elif operation == ARIMA_OP_MODE:
            r[] = Int(GLOBAL_NUMERIC_MODE)
        elif operation == ARIMA_OP_ORDER_CAPS:
            # Bit 2 (the float32 criterion) only; no grouped search runs here.
            r[] = 4 if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else 0
        elif operation == ARIMA_OP_FIT:
            var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
            var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
            var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
            _ = f32_ptr(a[unsafe_offset=0])
            _ = f32_ptr(a[unsafe_offset=1])
            r[] = arima_host_fit_into(
                a[unsafe_offset=0], a[unsafe_offset=1], f32_ptr(a[unsafe_offset=2]), f32_ptr(a[unsafe_offset=3]), f32_ptr(a[unsafe_offset=4]), f32_ptr(a[unsafe_offset=5]), i32_ptr(a[unsafe_offset=6]),
                p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6], p[unsafe_offset=7], p[unsafe_offset=8], p[unsafe_offset=9], p[unsafe_offset=10], p[unsafe_offset=12],
                a[unsafe_offset=7], f[unsafe_offset=0], f[unsafe_offset=1], p[unsafe_offset=11],
            )
        elif not arima_ops_host_inference(operation, aa, pp, result):
            arima_ops_host_absent(operation)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
