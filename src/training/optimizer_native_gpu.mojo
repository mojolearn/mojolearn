# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The gpu optimizer descriptor; typed dispatch preserves existing kernels."""
from core.device_work_lock import DeviceWorkHold, device_work_entry
from core.native_descriptor_abi import NativeDescriptorError
from training.optimizer_kernels_gpu import GpuOptKernels
from training.optimizer_native_api import optimizer_native_dispatch
from training.optimizer_native_extra import optimizer_extra_operation
from training.optimizer_native_extra_gpu import optimizer_extra_gpu


def optimizer_gpu_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _optimizer_gpu_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _optimizer_gpu_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    # the public training operations that are not optimizer steps (lane dw-autograd-seq)
    if optimizer_extra_operation(operation):
        return optimizer_extra_gpu(operation, aa, na, pp, np, ff, nf, result, context, sink)
    return optimizer_native_dispatch[GpuOptKernels](operation, aa, na, pp, np, ff, nf, result, context, sink)
