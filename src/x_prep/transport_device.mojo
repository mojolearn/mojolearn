# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The x_prep transport entry of a GPU column (core/transport_abi.mojo has its operations): the device program runner
and the resident store. The store operations run `store_transport_op` (x_prep/store_transport_device.mojo), the body
the store entry runs too: one store, two entries."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from x_prep.device import run_program_device, run_program_device_ranges
from x_prep.store_transport_device import store_transport_op  # lane untangle-front: git mv out of core/
from core.transport_abi import XP_RUN, XP_RUN_SCRATCH, XP_RUN_OUT, XP_RUN_RANGES, XP_MAXABS_FIT_DIRECT
# (lane w1371) this entry runs the store's operations too, the leaves' among them: the store's validation
from x_prep.store_transport_schema import xp_dev_validate_call
from x_prep.prep3 import PREP3_MAXABS
from x_prep.fastmaxabs import maxabs_fit_direct


def _xp_device_op(op: Int, a: List[Int], p: List[Int]) raises -> Int:
    if op == XP_RUN:
        if a[0] == 0 or a[1] == 0 or p[0] < 0 or p[1] < 0:
            raise Error("x_prep: invalid program buffers")
        run_program_device(a[0], p[0], a[1], p[1])
        return p[1]
    if op == XP_RUN_SCRATCH:
        if a[0] == 0 or a[1] == 0 or p[0] < 0 or p[1] < 0 or p[2] < 0:
            raise Error("x_prep: invalid program buffers")
        run_program_device(a[0], p[0], a[1], p[2], p[1])
        return p[2]
    if op == XP_RUN_OUT:
        if a[0] == 0 or a[1] == 0 or p[0] < 0 or p[1] < 0 or p[2] < 0 or p[3] < 0 or (p[2] > 0 and a[2] == 0):
            raise Error("x_prep: invalid program buffers")
        run_program_device(a[0], p[0], a[1], p[3], p[1], a[2], p[2])
        return p[3]
    if op == XP_RUN_RANGES:
        if (a[0] == 0 or a[1] == 0 or p[0] < 0 or p[1] < 0 or p[2] < 0 or p[3] < 0 or (p[2] > 0 and a[2] == 0)
                or p[4] < 0 or p[5] < 0):
            raise Error("x_prep: invalid program buffers")
        run_program_device_ranges(a[0], p[0], a[1], p[3], p[1], a[2], p[2], a[3], p[4], a[4], p[5])
        return p[3]
    comptime if PREP3_MAXABS:
        if op == XP_MAXABS_FIT_DIRECT:
            # The body of bindings/_mojolearn_x_prep.mojo `maxabs_fit_direct_binding` on typed words (lane
            # pyout-w4-L6: the Prep member's MaxAbsScaler fit runs this measured route): the same checks, the same
            # call. Registered where that entry is (PREP3_MAXABS); elsewhere the store's "unknown operation".
            var n = p[0]
            var d = p[1]
            if a[0] == 0 or a[1] == 0 or n <= 0 or d <= 0 or n > (2 ** 31 - 1) // d:
                raise Error("x_prep maxabs_fit_direct: invalid buffers or shape")
            maxabs_fit_direct(a[0], n, d, a[1])
            return 2 * d
    # The store operations (XP_DEV_PUT, _FREE, _TAKE_ROWS, _LIVE, _READ): the five branches that stood here
    # moved byte for byte to core/store_transport_device.mojo `store_transport_op` (lane lane-loads-3,
    # 2026-11-28), the one body this entry and the base binding's store entry both run on the one store. It
    # ends with this function's "unknown operation" refusal, in the same words.
    return store_transport_op(op, a, p)


from core.device_work_lock import DeviceWorkHold, device_work_entry, device_work_entry_root0
from x_prep.program_place import program_on_plan_device


def _runs_there(operation: Int, aa: Int, na: Int, pp: Int, np: Int) -> Bool:
    """Whether the request is a program that runs on the calling thread's device, not on device 0 (x_prep/program_place.mojo).
    A malformed request is not one: the body refuses it in its words."""
    if operation < XP_RUN or operation > XP_RUN_RANGES:
        return False
    try:
        if operation != XP_RUN_RANGES:
            return program_on_plan_device(0, 0, 0, 0)
        if na != 5 or np != 6 or aa == 0 or pp == 0:
            return False
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        return program_on_plan_device(a[unsafe_offset=3], p[unsafe_offset=4], a[unsafe_offset=4], p[unsafe_offset=5])
    except:
        return False


def x_prep_transport_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter: device
    0's, where the store and the session are, or for a program of a thread bound to another device that one's alone, so the
    column blocks of a fit over several devices do not wait for one another (lane w1142)."""
    var hold = DeviceWorkHold(device_work_entry() if _runs_there(operation, aa, na, pp, np) else device_work_entry_root0())
    var status = _x_prep_transport_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _x_prep_transport_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
                               ff: Int, nf: Int, result: Int, context: Int,
                               sink: NativeDescriptorError) abi("C") -> Int:
    try:
        xp_dev_validate_call(operation, na, np, nf, result)
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = _xp_device_op(operation, a, p)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
