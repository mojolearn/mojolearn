# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native metrics program entry, sharing the existing GPU execution routes."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from checks.vendor import COMPILED_VENDOR
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot
from x_decomp.descriptor_schema import xd_vendor_code
from core.xmetrics_descriptor_schema import (
    METRICS_PROGRAM_ABI, MP_MODE, MP_VENDOR, MP_CAPABILITIES, MP_RUN,
    MP_RUN_OUT, MP_RUN_RANGES, MP_HAS_RANGES, MP_HAS_STORE, MP_DEV_FIRST_NONFINITE, MP_DEV_FIRST_NEGATIVE,
    metrics_check_spans,
)
from metrics.metric_labels_device import metric_first_nonfinite_resident, metric_first_negative_resident
from x_metrics.device import run_program_device, run_program_device_out, run_program_device_ranges, metrics_ctx
from x_prep.store_slot import X_PREP_STORE


from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


def metrics_program_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter.
    Lane pin-rest: the programs run on x_metrics/device.mojo `metrics_ctx` = the x_prep context, fixed at device 0,
    so the entry holds the caller's record and device 0's (DEVICE_WORK_ROOT0)."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _metrics_program_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _metrics_program_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        metrics_check_spans(operation, aa, na, pp, np, nf, result)
        # TOMBSTONE: MP_DEV_PUT / _FREE / _TAKE_ROWS / _LIVE (a second resident store, x_metrics-only; lane
        # vdf-xm-transport) deleted 2026-11-24 by lane vdf-xm-wire: the one store is the x_prep image's, reached
        # through its transport entry (XP_DEV_*). Never on main: recoverable at
        # lane/vd-functions 55fed275ea (no patch, AGENTS.md "Deleting an experiment" part 3).
        var value = 0
        if operation == MP_MODE:
            value = GLOBAL_NUMERIC_MODE
        elif operation == MP_VENDOR:
            value = xd_vendor_code(String(COMPILED_VENDOR))
        elif operation == MP_CAPABILITIES:
            value = MP_HAS_RANGES | MP_HAS_STORE
        elif operation == MP_DEV_FIRST_NONFINITE or operation == MP_DEV_FIRST_NEGATIVE:
            # A door's refusal scan over a resident slot, in place (one
            # 4-byte readback): no word of the slot comes to the host.
            var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
            if p[unsafe_offset=1] == 0:
                value = -1
            elif operation == MP_DEV_FIRST_NONFINITE:
                value = metric_first_nonfinite_resident(
                    metrics_ctx(), Int(X_PREP_STORE.get_or_create_ptr()[].ptr(p[unsafe_offset=0], p[unsafe_offset=1])), p[unsafe_offset=1])
            else:
                value = metric_first_negative_resident(
                    metrics_ctx(), Int(X_PREP_STORE.get_or_create_ptr()[].ptr(p[unsafe_offset=0], p[unsafe_offset=1])), p[unsafe_offset=1])
        else:
            var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
            var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
            if operation == MP_RUN:
                run_program_device(a[unsafe_offset=0], p[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=1])
            elif operation == MP_RUN_OUT:
                run_program_device_out(a[unsafe_offset=0], p[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=1], a[unsafe_offset=2], p[unsafe_offset=2])
            elif operation == MP_RUN_RANGES:
                run_program_device_ranges(a[unsafe_offset=0], p[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=1], a[unsafe_offset=2], p[unsafe_offset=2], a[unsafe_offset=3], p[unsafe_offset=3])
            value = p[unsafe_offset=1]
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct MetricsProgramDeviceAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(METRICS_PROGRAM_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(metrics_program_device_v1)


comptime _API_SLOT = "MojolearnMetricsProgramDeviceIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnMetricsProgramDeviceFastV1"
comptime METRICS_PROGRAM_DEVICE_API = SharedSlot[MetricsProgramDeviceAPI, _API_SLOT]
