# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE REDUCED-FORMAT MODEL TABLES ON A GPU COLUMN (lane w951, 2026-12-26, FP8; lane w970, 2026-12-27, every operand
format): `fp8_model_native_v1` and its five siblings, the device twins of sequence/operand_model_host_dispatch.mojo: one
model descriptor entry a format (sequence/model_device_dispatch.mojo `model_native_v1`'s request and result words),
each serving MLP_FIT and MLP_PREDICT with that format's operands in the layer products (sequence/operand_model_run.mojo;
sequence/operand_mlp_step.mojo has THE SCALING RULE). The format is chosen once, by the member, through the entry it
calls; each entry is its format's own instantiation of the one body below.

It takes what the float32 table's MLP operations take, with the same bodies: the device-work lock around its body
(core/device_work_lock.mojo), a pooled executor on the shared sequence context, an X held in the image's member store
read in place (`seq_x_slot_resolve`), and a predict's fitted block from its resident device copy, pinned until the
launches that read it are queued (sequence/perf3_seq_resident.mojo). The fitted block is the float32 master weights:
the same resident copy the float32 table reads. No host step inside a fit or a predict: the packs, their scale words
and the products stay on the device (sequence/operand_mlp_step.mojo). No state of its own."""
from core.device_work_lock import DeviceWorkHold, device_work_entry_root0
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from sequence.exec_device import DeviceExec
from sequence.operand_model_run import operand_model_execute, operand_model_refusal, operand_model_served
from sequence.model_device_dispatch import seq_x_slot_resolve
from sequence.neural_model_dispatch import NeuralModelRequest
from sequence.neural_model_ops import MLP_PREDICT
from sequence.operand_mlp_step import (
    OPERAND_FORMAT_BF16, OPERAND_FORMAT_F16, OPERAND_FORMAT_FP4, OPERAND_FORMAT_FP8, OPERAND_FORMAT_INT15,
    OPERAND_FORMAT_INT8,
)
from sequence.perf3_seq_resident import seq_resident_resolve, seq_resident_unpin


@always_inline
def _model_native[FORMAT: Int](op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                               result: Int, context: Int, sink: NativeDescriptorError) -> Int:
    """THE DEVICE-WORK LOCK: a published GPU entry holds the device's lock around its body, as the float32 table's
    entry does. The operand format is a compile-time parameter (the statements of the FP8 entry before the other formats
    came; inlined into each entry)."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _model_native_body[FORMAT](op, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _model_native_body[FORMAT: Int](op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                    result: Int, context: Int, sink: NativeDescriptorError) -> Int:
    try:
        if result == 0:
            raise Error("native model: null result")
        if not operand_model_served(op):
            raise operand_model_refusal(op, FORMAT)
        var request = NeuralModelRequest(op, aa, na, pp, np, ff, nf)
        var ex = DeviceExec()
        # an X held in the member store (a fold taken on the device) is read in place
        seq_x_slot_resolve(op, request)
        # a predict that names its fitted block reads the block's resident device copy; the slot stays pinned from
        # the lookup until the launches that read its address are queued (and here run)
        var pinned = 0
        if op == MLP_PREDICT:
            pinned = seq_resident_resolve(ex, request.addresses, 3)
        var value = 0
        try:
            value = operand_model_execute[FORMAT](ex, op, request)
        except launch_error:
            seq_resident_unpin(pinned)
            raise launch_error^
        seq_resident_unpin(pinned)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[0] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def fp8_model_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                        result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """operand_format='fp8'."""
    return _model_native[OPERAND_FORMAT_FP8](op, aa, na, pp, np, ff, nf, result, context, sink)


def bf16_model_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                         result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """operand_format='bfloat16'."""
    return _model_native[OPERAND_FORMAT_BF16](op, aa, na, pp, np, ff, nf, result, context, sink)


def f16_model_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                        result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """operand_format='float16'."""
    return _model_native[OPERAND_FORMAT_F16](op, aa, na, pp, np, ff, nf, result, context, sink)


def fp4_model_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                        result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """operand_format='fp4'."""
    return _model_native[OPERAND_FORMAT_FP4](op, aa, na, pp, np, ff, nf, result, context, sink)


def int8_model_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                         result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """operand_format='int8'."""
    return _model_native[OPERAND_FORMAT_INT8](op, aa, na, pp, np, ff, nf, result, context, sink)


def int15_model_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                          result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """operand_format='int15'."""
    return _model_native[OPERAND_FORMAT_INT15](op, aa, na, pp, np, ff, nf, result, context, sink)
