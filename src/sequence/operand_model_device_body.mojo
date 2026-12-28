# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""AN OPERAND-FORMAT MODEL TABLE'S ENTRY BODY ON A GPU COLUMN (lane w951, 2026-12-26, FP8; lane w970, 2026-12-27, every
reduced format; lane w972, 2026-12-27: ONE body, generic over the step's form, where six named entries stood; it was
sequence/operand_model_device_dispatch.mojo): the device twin of sequence/operand_model_host_body.mojo
(sequence/model_device_dispatch.mojo `model_native_v1`'s request and result words), serving MLP_FIT and MLP_PREDICT in a
form S of sequence/mlp_fit.mojo `MLPStep` (sequence/operand_model_run.mojo). The format is chosen once, by the member,
through the entry it calls (sequence/operand_model_entries.mojo, sequence/f64_model_entries.mojo: one C function
generic over the format's word, each naming its own form). IMPORTS NO STEP FORM.

It takes what the float32 table's MLP operations take, with the same bodies: the device-work lock around its body
(core/device_work_lock.mojo), a pooled executor on the shared sequence context, an X held in the image's member store
read in place (`seq_x_slot_resolve`), and a predict's fitted block from its resident device copy, pinned until the
launches that read it are queued (sequence/perf3_seq_resident.mojo). The fitted block is the state's master weights as
the member holds them (float32 words, or the 64-bit words of a binary64 state: the resident store keeps the float32
word count the member names, twice the parameters for such a state). No host step inside a fit or a predict. No state
of its own."""
from core.device_work_lock import DeviceWorkHold, device_work_entry_root0
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from sequence.exec_device import DeviceExec
from sequence.mlp_fit import MLPStep
from sequence.seq_x_slot import seq_x_slot_resolve  # audit w981a: without the Sequential's table beside it
from sequence.neural_model_dispatch import NeuralModelRequest
from sequence.neural_model_ops import MLP_PREDICT
from sequence.operand_model_run import operand_model_execute, operand_model_refusal, operand_model_served
from sequence.perf3_seq_resident import seq_resident_resolve, seq_resident_unpin


@always_inline
def operand_model_native_device[S: MLPStep & Defaultable & Deinitable, FORMAT: Int](
    op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
    sink: NativeDescriptorError,
) -> Int:
    """THE DEVICE-WORK LOCK: a published GPU entry holds the device's lock around its body, as the float32 table's
    entry does. The form and its format's word are compile-time parameters (the statements of the FP8 entry before the
    other formats came; inlined into each entry)."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _model_native_body[S, FORMAT](op, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _model_native_body[S: MLPStep & Defaultable & Deinitable, FORMAT: Int](
    op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
    sink: NativeDescriptorError,
) -> Int:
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
            value = operand_model_execute[S, FORMAT](ex, op, request)
        except launch_error:
            seq_resident_unpin(pinned)
            raise launch_error^
        seq_resident_unpin(pinned)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
