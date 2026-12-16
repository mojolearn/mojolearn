# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Image-owned GP descriptor table for the existing provider implementations."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from gaussian_process.gp_native_api import GP_NATIVE_ABI, GPNativeKernels, gp_native_dispatch
from core.device_work_lock import DeviceWorkHold, device_work_entry


def gp_native_v1[K: GPNativeKernels](operation: Int,
    aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
    context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    # THE DEVICE-WORK LOCK (audit-device-lock, core/device_work_lock.mojo): the GP provider's published entry (the
    # resident lease close a finalizer makes included) holds the device's lock around its dispatch in a binary
    # compiled for a GPU (0, nothing, in a host one); the dispatch touches no Python
    var hold = DeviceWorkHold(device_work_entry())
    var status = gp_native_dispatch[K](operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


struct GPProviderAPI[K: GPNativeKernels](Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(GP_NATIVE_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(gp_native_v1[Self.K])
