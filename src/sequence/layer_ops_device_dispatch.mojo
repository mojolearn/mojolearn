# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEQUENCE MODEL TABLE'S LAYER OPERATIONS ON THE DEVICE EXECUTOR (`layer_ops_native_v1`; audit w981a, 2026-12-28:
a file of its own, the statements sequence/model_device_dispatch.mojo had for these operations; the host twin is
sequence/layer_ops_host_dispatch.mojo): LayerNorm, the MoE block, the class-code cross entropy and the resident tensor
operations (sequence/sequence_ops_device_dispatch.mojo). State: none of its own; the resident tensors and MoE weights
are named shared slots.

COST (Care): as the host twin; the device-work lock is taken once per call, as the one table took it."""
from core.device_work_lock import DeviceWorkHold, device_work_entry_root0
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from sequence.sequence_ops_device_dispatch import sequence_ops_device_execute
from sequence.sequence_ops_dispatch import sequence_ops_operation


def layer_ops_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                        result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The layer operations' descriptor entry on a GPU column (module note).

    THE DEVICE-WORK LOCK (audit-device-lock, core/device_work_lock.mojo): the published GPU entry holds the
    device's lock around its body, for every adapter (0, nothing, in a host binary); the body touches no Python."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = 0
    try:
        if result == 0:
            raise Error("native model: null result")
        if not sequence_ops_operation(op):
            raise Error("native model: operation " + String(op) + " is not one of the layer operations this entry "
                + "serves (the whole-model operations and the estimators' fits have entries of their own)")
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = sequence_ops_device_execute(
            op, aa, na, pp, np, ff, nf)
    except problem:
        native_descriptor_report(problem, context, sink)
        status = 1
    hold.give()
    return status
