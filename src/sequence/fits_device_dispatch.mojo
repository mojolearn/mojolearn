# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEQUENCE MODEL TABLE'S FITS ENTRY ON THE DEVICE EXECUTOR (`fits_native_v1`; audit w981a, 2026-12-28: a file of
its own, the statements sequence/model_device_dispatch.mojo had for these operations in their order; the host twin
sequence/fits_host_dispatch.mojo says what it holds). State: none of its own; the member device store, the resident
blocks, the CNN sessions and the device contexts are named shared slots.

COST (Care): as the host twin; the device-work lock is taken once per call, as the one table took it."""
from autograd.ops_api import ops_session_close, ops_session_registry_token, OPS_DEVICE
from core.device_work_lock import DeviceWorkHold, device_work_entry_root0
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report, native_descriptor_words
from sequence.cnn_classifier_program import cnn_fit_program, cnn_open_program, cnn_predict_program
from sequence.exec_device import DeviceExec
from sequence.label_cast_device import device_unique_inverse_cast
from sequence.model_outputs_device import model_output_device
from sequence.neural_model_dispatch import NeuralModelRequest, neural_model_execute
from sequence.neural_model_ops import (
    SESSION_CLOSE, RNN_FIT, RNN_PREDICT, MLP_FIT, MLP_PREDICT, CNN_FIT, CNN_PREDICT, CNN_OPEN, MODEL_LABELS, MODEL_ARGMAX,
)
from sequence.perf3_seq_resident import seq_resident_resolve, seq_resident_unpin
from sequence.seq_x_slot import seq_x_slot_resolve
from x_cnn.device import cnn_ctx


def _cnn_exec() raises -> DeviceExec:
    """The CNN sessions' executor. It wraps the x_cnn context, so the session's
    launches and the x_cnn entries the tuned ops call (autograd/cnn_block_op.mojo)
    share one in-order queue."""
    # TOMBSTONE: MOJOLEARN_CNN_GENERIC_OPS (opt-in arm) named here; deleted 2026-11-15 by lane/expdel2-23-neural (owner); this
    # docstring note removed by lane/expdel2-29-neural, code recoverable at cdff18f6c8.
    # Restore: git apply experiments/removed/MOJOLEARN_CNN_GENERIC_OPS.expdel2-29-neural.patch
    # RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
    # TOMBSTONE: MOJOLEARN_CNN_GENERIC_OPS (LOSER: NV L40S cnn-clf fit 161 -> 395 ms (2.45), infer 1.45) deleted 2026-11-24 by lane/ab2-nseq (ab-outcome-2); code recoverable at ba83d4655f.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_CNN_GENERIC_OPS.ab-outcome-2.patch
    return DeviceExec(cnn_ctx())


def fits_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                   result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The fits group's descriptor entry on a GPU column (module note).

    THE DEVICE-WORK LOCK (audit-device-lock, core/device_work_lock.mojo): the published GPU entry holds the
    device's lock around its body, for every adapter (0, nothing, in a host binary); the body touches no Python."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _fits_body(op, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _fits_body(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
               result: Int, context: Int, sink: NativeDescriptorError) -> Int:
    try:
        if result == 0:
            raise Error("native model: null result")
        var value = 0
        if op == SESSION_CLOSE:
            var addresses = native_descriptor_words(aa, na)
            var options = native_descriptor_words(pp, np)
            if na != 1 or np != 2 or nf != 0:
                raise Error("native session: invalid close descriptor")
            if options[0] != ops_session_registry_token() or options[1] != OPS_DEVICE:
                raise Error("native session: resource belongs to another registry or executor")
            ops_session_close[DeviceExec, OPS_DEVICE](addresses[0])
        elif op == CNN_FIT or op == CNN_PREDICT or op == CNN_OPEN:
            # lane x8-cnn-on-executor: CNNClassifier as one captured program
            # (Program.fit) on a fresh executor; lane x8b: predict replays the
            # forward on the resident registry session CNN_OPEN made
            var cnn = NeuralModelRequest(op, aa, na, pp, np, ff, nf)
            # Lane vdf-scope-neural2: a CNN X held in the x_sequence member
            # store (a fold taken on the device) is read in place. The store
            # lives on the sequence context; its put / take synchronize that
            # context before returning, and the member frees the slot only
            # after this call's downloads (which synchronize the x_cnn
            # context) are done.
            if op == CNN_FIT or op == CNN_PREDICT:
                seq_x_slot_resolve(op, cnn)
            if op == CNN_FIT:
                value = cnn_fit_program[DeviceExec](_cnn_exec(), cnn.addresses, cnn.options, cnn.floats,
                                                    cnn.x_device)
            elif op == CNN_OPEN:
                if nf != 0:
                    raise Error("native CNN: the resident open takes no scalar descriptors")
                value = cnn_open_program[DeviceExec, OPS_DEVICE](_cnn_exec(), cnn.addresses, cnn.options)
            else:
                if nf != 0:
                    raise Error("native CNN: predict takes no scalar descriptors")
                value = cnn_predict_program[DeviceExec, OPS_DEVICE](cnn.addresses, cnn.options, cnn.x_device)
        else:
            # (an operation of another group or of no group: NeuralModelRequest refuses every code but RNN_FIT ..
            # MODEL_UNIFORM and the three CNN ones, "native model: unknown operation")
            var ex = DeviceExec()
            var auxiliary = NeuralModelRequest(op, aa, na, pp, np, ff, nf)
            if op == MODEL_LABELS:
                var labels = auxiliary.labels()
                value = device_unique_inverse_cast(ex.ctx, labels[0], labels[1], auxiliary.addresses[0], auxiliary.addresses[1])
                if value == -2:
                    raise Error("mojolearn: y contains a NaN label; NaN is not a class")
            elif op >= MODEL_ARGMAX:
                value = model_output_device(ex, op, auxiliary)
            else:
                # perf3-seq-neural: a predict that names its fitted block
                # reads the block's resident device copy (uploaded on the
                # model's first predict) instead of uploading it per call.
                # The slot stays pinned from the lookup until the launches
                # that read its address are queued (and here run), so no
                # other thread frees it in between (ne1-a-cluster-spectral).
                # Lane vdf-scope-neural: an MLP X held in the member store
                # (a fold taken on the device) is read in place.
                if op == MLP_FIT or op == MLP_PREDICT or op == RNN_FIT or op == RNN_PREDICT:
                    seq_x_slot_resolve(op, auxiliary)
                var pinned = 0
                if op == RNN_PREDICT:
                    pinned = seq_resident_resolve(ex, auxiliary.addresses, 4)
                elif op == MLP_PREDICT:
                    pinned = seq_resident_resolve(ex, auxiliary.addresses, 3)
                try:
                    value = neural_model_execute(ex, op, auxiliary)
                except launch_error:
                    seq_resident_unpin(pinned)
                    raise launch_error^
                seq_resident_unpin(pinned)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
