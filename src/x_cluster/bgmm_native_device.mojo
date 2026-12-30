# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
from core.native_descriptor_abi import NativeDescriptorError
from x_cluster.variants_device import VariantsDeviceBackend
from x_cluster.bgmm_native_dispatch import bgmm_native_dispatch


from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


def bgmm_native_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _bgmm_native_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _bgmm_native_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    return bgmm_native_dispatch[VariantsDeviceBackend](operation, aa, na, pp, np, ff, nf, result, context, sink)
