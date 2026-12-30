# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device column of the Holt-Winters operations entry
(tsa/tsa_entry_table.mojo has its operations and layouts).

One request is one fit, forecast or query; it has no independent units to
split here (the kernels below batch the series themselves).
"""
from checks.numerics import GLOBAL_NUMERIC_MODE
from checks.vendor import COMPILED_VENDOR
from core.hostptr import f32_ptr, i32_ptr
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from tsa.tsa_entry_table import (
    TSA_OP_FLAGS, TSA_OP_VENDOR, TSA_OP_MODE, TSA_OP_HW_FIT, TSA_OP_HW_FORECAST, TSA_OP_HW_PREDICT,
    TSA_OP_HW_RESIDENT_PREPARE, TSA_OP_HW_RESIDENT_RELEASE, TSA_OP_HW_RESIDENT_COUNT,
    TSA_OP_HW_QUERY_RESIDENT, TSA_OP_KPSS_TEST, TSA_OP_SELECT_D, TSA_HAS_FIT, TSA_HAS_RESIDENT,
    TSA_OP_HW_QUERY_KEPT, TSA_OP_HW_PARTS_JOIN, TSA_OP_HW_PARTS_CUT, tsa_ops_check_spans,
)
from holtwinters.series_parts_device import hw_fit_resident, hw_parts_cut, hw_parts_join, hw_query_kept
from holtwinters.estimator import holtwinters_fit_ptr, holtwinters_forecast_ptr, holtwinters_predict_ptr
from holtwinters.impl.tsa.holtwinters_params import seasonal_name
from holtwinters.resident_state import (
    holtwinters_resident_prepare, holtwinters_resident_release, holtwinters_resident_count,
    holtwinters_query_resident,
)

from tsa.estimator import kpss_test_host, select_d_host
from core.hostptr import f32_ptr as _f32_ptr, i32_ptr as _i32_ptr
from core.hostptr_wide import u8_ptr as _u8_ptr  # kpss_test's uint8 flags (core/tsa_entry_table.mojo TSA_OP_KPSS_TEST)

comptime _VENDOR_CODE = (1 if COMPILED_VENDOR == "metal" else 2 if COMPILED_VENDOR == "cuda" else 3 if COMPILED_VENDOR == "hip" else -1)


from core.device_work_lock import DeviceWorkHold, device_work_entry


def tsa_hw_ops_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _tsa_hw_ops_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _tsa_hw_ops_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        tsa_ops_check_spans(operation, aa, na, pp, np, ff, nf, result)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        var r = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)
        if operation == TSA_OP_FLAGS:
            r[] = TSA_HAS_FIT | TSA_HAS_RESIDENT
        elif operation == TSA_OP_VENDOR:
            r[] = _VENDOR_CODE
        elif operation == TSA_OP_MODE:
            r[] = Int(GLOBAL_NUMERIC_MODE)
        elif operation == TSA_OP_HW_FIT:
            if p[unsafe_offset=4] != 0 and p[unsafe_offset=4] != 1:
                raise Error("holtwinters_fit: init_method must be 0 (heuristic) or 1 (estimated), got " + String(p[unsafe_offset=4]))
            if a[unsafe_offset=1] == 0:
                # lane w1142: the components stay on this thread's device
                if na != 4:
                    raise Error("holtwinters_fit: a fit that keeps its components on the device answers no start states")
                r[] = hw_fit_resident(f32_ptr(a[unsafe_offset=0]), f32_ptr(a[unsafe_offset=2]), i32_ptr(a[unsafe_offset=3]),
                    p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], seasonal_name(p[unsafe_offset=5]),
                    Float32(f[unsafe_offset=0]), p[unsafe_offset=4])
                return 0
            r[] = holtwinters_fit_ptr(f32_ptr(a[unsafe_offset=0]), f32_ptr(a[unsafe_offset=1]), f32_ptr(a[unsafe_offset=2]), i32_ptr(a[unsafe_offset=3]),
                p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], seasonal_name(p[unsafe_offset=5]), Float32(f[unsafe_offset=0]), p[unsafe_offset=4],
                a[unsafe_offset=4] if na == 5 else 0)  # lane w1116: the start states, where a fifth address asks them
        elif operation == TSA_OP_HW_FORECAST:
            r[] = holtwinters_forecast_ptr(f32_ptr(a[unsafe_offset=0]), f32_ptr(a[unsafe_offset=1]), p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], seasonal_name(p[unsafe_offset=4]), p[unsafe_offset=3])
        elif operation == TSA_OP_HW_PREDICT:
            r[] = holtwinters_predict_ptr(f32_ptr(a[unsafe_offset=0]), f32_ptr(a[unsafe_offset=1]), p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], seasonal_name(p[unsafe_offset=5]), p[unsafe_offset=3], p[unsafe_offset=4])
        elif operation == TSA_OP_HW_RESIDENT_PREPARE:
            r[] = holtwinters_resident_prepare(f32_ptr(a[unsafe_offset=0]), p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2])
        elif operation == TSA_OP_HW_RESIDENT_RELEASE:
            holtwinters_resident_release(p[unsafe_offset=0])
            r[] = 0
        elif operation == TSA_OP_HW_RESIDENT_COUNT:
            r[] = holtwinters_resident_count()
        elif operation == TSA_OP_HW_QUERY_RESIDENT:
            r[] = holtwinters_query_resident(p[unsafe_offset=0], f32_ptr(a[unsafe_offset=0]), seasonal_name(p[unsafe_offset=3]), p[unsafe_offset=1], p[unsafe_offset=2],
                p[unsafe_offset=4] if np == 5 else -1)
        elif operation == TSA_OP_HW_QUERY_KEPT:
            r[] = hw_query_kept(p[unsafe_offset=0], seasonal_name(p[unsafe_offset=3]), p[unsafe_offset=1], p[unsafe_offset=2])
        elif operation == TSA_OP_HW_PARTS_JOIN:
            r[] = hw_parts_join(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3])
        elif operation == TSA_OP_HW_PARTS_CUT:
            r[] = hw_parts_cut(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4],
                p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4])
        elif operation == TSA_OP_KPSS_TEST:
            # p[5], p[6] (optional, lane gd-resident-2): the door's `resident()`
            # scope block and the series layout (1: the caller's C order)
            r[] = kpss_test_host(_f32_ptr(a[unsafe_offset=0]), _u8_ptr(a[unsafe_offset=1]), _f32_ptr(a[unsafe_offset=2]), p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4],
                Float32(f[unsafe_offset=0]), p[unsafe_offset=5] if np > 5 else 0, p[unsafe_offset=6] if np > 5 else 0)
        elif operation == TSA_OP_SELECT_D:
            r[] = select_d_host(_f32_ptr(a[unsafe_offset=0]), _i32_ptr(a[unsafe_offset=1]), p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], Float32(f[unsafe_offset=0]),
                p[unsafe_offset=5] if np > 5 else 0, p[unsafe_offset=6] if np > 5 else 0)
        else:
            raise Error("tsa ops: unknown operation " + String(operation))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
