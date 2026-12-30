# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The GP entry of each column: `gp_native_v1` over its kernels, named by the route rows."""
from core.native_descriptor_abi import NativeDescriptorError
from gaussian_process.gp_native_api import GPNativeKernels, gp_native_dispatch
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
