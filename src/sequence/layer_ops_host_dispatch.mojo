# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEQUENCE MODEL TABLE'S LAYER OPERATIONS ON THE HOST EXECUTOR (`layer_ops_native_v1`; audit w981a, 2026-12-28: a
file of its own, the statements sequence/model_host_dispatch.mojo had for these operations;
sequence/neural_model_ops.mojo THE TABLE'S THREE GROUPS): LayerNorm, the MoE block's forward and backward and the
class-code cross entropy (sequence/sequence_ops_dispatch.mojo); the eleven operations that need device tensors, and an
operation of another group, are refused in words. No state.

COST (Care): a route or function plan asks for this entry once and calls it through its EntryRef."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from sequence.exec import HostExec
from sequence.sequence_ops_dispatch import sequence_ops_operation, sequence_ops_execute, sequence_ops_host_refusal


def layer_ops_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                        result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The layer operations' descriptor entry on the CPU column (module note)."""
    try:
        if result == 0:
            raise Error("native model: null result")
        if not sequence_ops_operation(op):
            raise Error("native model: operation " + String(op) + " is not one of the layer operations this entry "
                + "serves (the whole-model operations and the estimators' fits have entries of their own)")
        sequence_ops_host_refusal(op, np, pp)
        var ex = HostExec()
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = sequence_ops_execute(
            ex, op, aa, na, pp, np, ff, nf)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
