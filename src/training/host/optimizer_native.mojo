# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The host optimizer descriptor; typed dispatch preserves existing kernels."""
from core.native_descriptor_abi import NativeDescriptorError
from training.host.optimizer_kernels import HostOptKernels
from training.optimizer_native_api import optimizer_native_dispatch
from training.optimizer_native_extra import optimizer_extra_operation
from training.host.optimizer_native_extra import optimizer_extra_host


def optimizer_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    # the public training operations that are not optimizer steps (lane dw-autograd-seq)
    if optimizer_extra_operation(operation):
        return optimizer_extra_host(operation, aa, na, pp, np, ff, nf, result, context, sink)
    return optimizer_native_dispatch[HostOptKernels](operation, aa, na, pp, np, ff, nf, result, context, sink)
