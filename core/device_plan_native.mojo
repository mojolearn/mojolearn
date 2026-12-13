# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device plan as a typed operations table ("mojolearn.device_plan.v1"; lane MG, 2026-12-04).

Every image with a multi-GPU owner loop publishes this table (bindings/device_plan_binding_pack.mojo
`device_plan_native_api_v1_binding`; it replaced the Python entries `device_plan_enter` / `device_plan_exit`). The public multi-GPU drivers
bind the plan in each image their owner reaches through it (bindings/parallel_plan_door.mojo `plan_enter`), one
typed call each, instead of a `getattr` and a PyObject_Call of the image's Python entry. The plan itself is
core/device_plan.mojo, unchanged: the same `device_plan_enter` / `device_plan_exit`, in the same image, once per
driver call, GIL held.

    op  operation   addresses   ints                                                    floats
    0   enter       (none)      families (DEVICE_PLAN_* bits), count, device of rank r   (none)
    1   exit        (none)      (none)                                                  (none)

Typed Mojo only, no Python import."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.shared_slot import SharedSlot
from core.device_plan import device_plan_enter, device_plan_exit
from checks.numerics import GLOBAL_NUMERIC_MODE

comptime DEVICE_PLAN_NATIVE_ABI_NAME = "mojolearn.device_plan.v1"
comptime DEVICE_PLAN_OP_ENTER = 0
comptime DEVICE_PLAN_OP_EXIT = 1
comptime DEVICE_PLAN_NATIVE_OPERATION_COUNT = 2


def device_plan_native_operation(op: Int, a: List[Int], p: List[Int]) raises -> Int:
    if len(a) != 0:
        raise Error("device plan native ABI: no addresses")
    if op == DEVICE_PLAN_OP_ENTER:
        if len(p) < 2 or len(p) != 2 + p[1]:
            raise Error("device plan native ABI: enter takes the families word, the device count and the devices")
        var ids = List[Int](capacity=p[1])
        for r in range(p[1]):  # driver-loop: over the plan's ranks
            ids.append(p[2 + r])
        device_plan_enter(ids, p[0])
        return 0
    if op == DEVICE_PLAN_OP_EXIT:
        if len(p) != 0:
            raise Error("device plan native ABI: exit takes no descriptors")
        device_plan_exit()
        return 0
    raise Error("device plan native ABI: unknown operation")


def device_plan_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                          result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if result == 0:
            raise Error("device plan native ABI: null result")
        if nf != 0:
            raise Error("device plan native ABI: no scalars")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[0] = device_plan_native_operation(op, a, p)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct DevicePlanNativeTable(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(DEVICE_PLAN_NATIVE_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(device_plan_native_v1)


comptime DEVICE_PLAN_NATIVE_TABLE = SharedSlot[DevicePlanNativeTable, ("MojolearnDevicePlanNativeTableIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnDevicePlanNativeTableOtherV1")]
