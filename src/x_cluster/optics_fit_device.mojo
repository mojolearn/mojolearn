# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
from core.shared_slot import SharedSlot
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from x_cluster.optics_fit_api import OPTICS_FIT_ABI
from checks.numerics import GLOBAL_NUMERIC_MODE
from x_cluster.variants_device import VariantsDeviceBackend
from x_cluster.optics_fit_dispatch import optics_fit_dispatch


from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


def optics_fit_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _optics_fit_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _optics_fit_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    return optics_fit_dispatch[VariantsDeviceBackend](operation, aa, na, pp, np, ff, nf, result, context, sink)


struct OpticsFitDeviceAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(OPTICS_FIT_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(optics_fit_device_v1)


comptime OPTICS_FIT_DEVICE_API = SharedSlot[OpticsFitDeviceAPI,
    ("MojolearnOpticsFitDeviceIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnOpticsFitDeviceFastV1")]
