# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The gpu optimizer descriptor; typed dispatch preserves existing kernels."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.shared_slot import SharedSlot
from training.optimizer_kernels_gpu import GpuOptKernels
from training.optimizer_native_api import OPTIMIZER_NATIVE_ABI, optimizer_native_dispatch
from training.optimizer_native_extra import optimizer_extra_operation
from training.optimizer_native_extra_gpu import optimizer_extra_gpu


from core.device_work_lock import DeviceWorkHold, device_work_entry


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


struct OptimizerGpuAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(OPTIMIZER_NATIVE_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(optimizer_gpu_v1)


comptime _API_SLOT = "MojolearnOptimizerGpuIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnOptimizerGpuFastV1"
comptime OPTIMIZER_NATIVE_GPU_API = SharedSlot[OptimizerGpuAPI, _API_SLOT]
