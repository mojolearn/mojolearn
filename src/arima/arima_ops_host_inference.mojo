# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The host prediction, forecast and the fixed answers of the ARIMA
operations table (core/arima_entry_table.mojo) that the two CPU images'
entries share (arima/arima_ops_host.mojo, arima/arima_ops_forecast_host.mojo).
No fit is imported here. One request is one prediction; it has no
independent units to split.
"""
from arima.host.arima_host_predict_run import arima_forecast_run, arima_predict_run
from arima.arima_entry_table import (
    ARIMA_OP_PREDICT, ARIMA_OP_FORECAST, ARIMA_OP_RESIDENT_COUNT, ARIMA_OP_FAST_SEARCH_MODE,
    ARIMA_OP_SEARCH_SWITCHES,
)
from core.hostptr import f32_ptr


def arima_ops_host_inference(operation: Int, aa: Int, pp: Int, result: Int) raises -> Bool:
    """The prediction and the forecast on the host, and the answers every
    CPU image gives (no resident copy, no fast search arm, no grouped
    search); False when `operation` is none of them (the caller dispatches or
    refuses it). The spans were checked by the caller."""
    var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
    var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
    var r = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)
    if operation == ARIMA_OP_PREDICT:
        # Every address is live; the exog pair is read only when n_exog > 0.
        _ = f32_ptr(a[unsafe_offset=0])
        _ = f32_ptr(a[unsafe_offset=1])
        _ = f32_ptr(a[unsafe_offset=2])
        _ = f32_ptr(a[unsafe_offset=3])
        r[] = arima_predict_run(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], f32_ptr(a[unsafe_offset=4]), p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3],
            p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6], p[unsafe_offset=7], p[unsafe_offset=8], p[unsafe_offset=9], p[unsafe_offset=10], p[unsafe_offset=11], p[unsafe_offset=12])
        return True
    if operation == ARIMA_OP_FORECAST:
        _ = f32_ptr(a[unsafe_offset=0])
        _ = f32_ptr(a[unsafe_offset=1])
        _ = f32_ptr(a[unsafe_offset=2])
        _ = f32_ptr(a[unsafe_offset=3])
        r[] = arima_forecast_run(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], f32_ptr(a[unsafe_offset=4]), p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2],
            p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6], p[unsafe_offset=7], p[unsafe_offset=8], p[unsafe_offset=9], p[unsafe_offset=10], p[unsafe_offset=11])
        return True
    if (operation == ARIMA_OP_RESIDENT_COUNT or operation == ARIMA_OP_FAST_SEARCH_MODE
            or operation == ARIMA_OP_SEARCH_SWITCHES):
        r[] = 0
        return True
    return False


def arima_ops_host_absent(operation: Int) raises:
    """Refuse an operation no CPU image holds, by the name the former
    by-name lookup refused it with."""
    raise Error("AttributeError: the ARIMA binding has no native operation " + String(operation)
                + " on the CPU (no resident device copy, no grouped order search)")
