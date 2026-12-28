# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Target-specific ownership only; both doors share the same whole-model engine.
from checks.numerics import GLOBAL_NUMERIC_MODE
from autograd.ops_api import ops_session_open, ops_session_close, ops_session_registry_token, ops_session, OPS_DEVICE
from autograd.program_import_request import program_import_request
from autograd.program_host_request import program_host_request
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report, native_descriptor_words
from autograd.model_descriptor import MODEL_ABI_NAME, MODEL_FIT_LABELS, NativeModelRequest, model_request_execute
from autograd.model_descriptor import MODEL_PREDICT, MODEL_PREDICT_LABELS
from sequence.neural_model_dispatch import PROGRAM_HOST_RUN, PROGRAM_IMPORT, PROGRAM_DEVICE_RUN, SESSION_OPEN, SESSION_CLOSE, RNN_FIT, RNN_PREDICT, MLP_FIT, MLP_PREDICT, MODEL_LABELS, MODEL_ARGMAX, NeuralModelRequest, neural_model_execute
from sequence.neural_model_dispatch import CNN_FIT, CNN_PREDICT, CNN_OPEN
from sequence.neural_model_dispatch import MODEL_IMPORT_PARAMS, MODEL_EXPORT_PARAMS
from sequence.model_file_dispatch import model_file_operation, model_file_execute, model_import_execute, model_export_execute
from sequence.sequence_ops_dispatch import sequence_ops_operation
from sequence.sequence_ops_device_dispatch import sequence_ops_device_execute
from sequence.cnn_classifier_program import cnn_fit_program, cnn_open_program, cnn_predict_program
from x_cnn.device import cnn_ctx

from sequence.perf3_seq_resident import seq_resident_resolve, seq_resident_unpin
from sequence.model_resident_device import model_resident_resolve  # lane fp16-infer-2
from sequence.model_train_session_device import (  # lane p090n-resident
    model_train_session_resolve, model_train_session_unpin, TRAIN_SESSION_HANDLED,
)
from sequence.seq_member_store import seq_member_store_ptr
from sequence.model_outputs_device import model_output_device
from autograd.program_device_execution import program_device_request
from sequence.exec_device import DeviceExec
from sequence.label_cast_device import device_unique_inverse_cast
from sequence.model_plan_device import model_plan_device_execute  # lane dist-train
from sequence.neural_model_ops import MODEL_LIVE_STEP  # lane w605
from sequence.model_live_device import model_live_device  # lane w605
from core.shared_slot import SharedSlot


def seq_x_slot_resolve(op: Int, mut r: NeuralModelRequest) raises:
    """Lane vdf-scope-neural: an MLP_FIT / MLP_PREDICT whose X word is
    `-(slot + 1)` reads slot `slot` of the image's member store
    (sequence/seq_member_store.mojo) in place: the word becomes the slot's
    device address (checked to hold the N x D words the options name) and
    `r.x_device` is set. Any other X word is left as it is."""
    if len(r.addresses) == 0 or r.addresses[0] >= 0:
        return
    # MLP: ip = [N, D, ...]; RNN: ip = [cell, D, H, L, O, task, N, T, ...];
    # CNN_FIT (lane vdf-scope-neural2): ip = [n, C, H, W, ...]; CNN_PREDICT:
    # ip = [token, kind, sid, n, codes, chunk, row] (the seventh word only
    # with a device-store X).
    var words = 0
    if op == CNN_FIT:
        if len(r.options) < 4:
            raise Error("native CNN: a device-store X needs the row and image words")
        words = r.options[0] * r.options[1] * r.options[2] * r.options[3]
    elif op == CNN_PREDICT:
        if len(r.options) != 7:
            raise Error("native CNN: a device-store X needs the row width word")
        words = r.options[3] * r.options[6]
    elif op == RNN_FIT or op == RNN_PREDICT:
        if len(r.options) < 8:
            raise Error("native model: a device-store X needs the row, step and feature words")
        words = r.options[6] * r.options[7] * r.options[1]
    else:
        if len(r.options) < 2:
            raise Error("native model: a device-store X needs the row and column words")
        words = r.options[0] * r.options[1]
    r.addresses[0] = seq_member_store_ptr(-r.addresses[0] - 1, words)
    r.x_device = True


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


from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


def model_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (audit-device-lock, core/device_work_lock.mojo): the published GPU entry holds the
    device's lock around its body, for every adapter (0, nothing, in a host binary); the body touches no Python."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _model_native_v1_body(op, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _model_native_v1_body(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if result == 0:
            raise Error("native model: null result")
        # lane dw-autograd-seq: the Sequential model-file operations
        # (sequence/model_file_dispatch.mojo); only the weight import takes
        # an executor, so the other eight build none.
        if model_file_operation(op):
            var value = model_file_execute(op, aa, na, pp, np, ff, nf)
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = value
            return 0
        if op == MODEL_IMPORT_PARAMS:
            var import_ex = DeviceExec()
            var value = model_import_execute(import_ex, aa, na, pp, np, ff, nf)
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = value
            return 0
        if op == MODEL_EXPORT_PARAMS:
            var export_ex = DeviceExec()
            var value = model_export_execute(export_ex, aa, na, pp, np, ff, nf)
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = value
            return 0
        # lane dw-autograd-seq: the sequence layer and resident-tensor
        # operations (sequence/sequence_ops_device_dispatch.mojo).
        if sequence_ops_operation(op):
            var value = sequence_ops_device_execute(op, aa, na, pp, np, ff, nf)
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = value
            return 0
        if op == PROGRAM_HOST_RUN:
            if nf != 0:
                raise Error("native program: host execution takes no scalar descriptors")
            var value = program_host_request[DeviceExec, OPS_DEVICE](native_descriptor_words(aa, na), native_descriptor_words(pp, np))
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = value
            return 0
        if op == PROGRAM_IMPORT:
            if nf != 0:
                raise Error("native import: operation takes no scalar descriptors")
            var value = program_import_request[DeviceExec, OPS_DEVICE](native_descriptor_words(aa, na), native_descriptor_words(pp, np))
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = value
            return 0
        if op == PROGRAM_DEVICE_RUN:
            if nf != 0:
                raise Error("native program: device execution takes no scalar descriptors")
            var value = program_device_request(native_descriptor_words(aa, na), native_descriptor_words(pp, np))
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = value
            return 0
        if op == SESSION_OPEN:
            var addresses = native_descriptor_words(aa, na)
            var options = native_descriptor_words(pp, np)
            if na != 1 or np != 2 or nf != 0 or addresses[0] == 0:
                raise Error("native session: invalid open descriptor")
            if options[1] != Int(GLOBAL_NUMERIC_MODE):
                raise Error("ValueError: selected session binding does not implement the requested numeric mode")
            var scope = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=addresses[0])
            scope[unsafe_offset=0] = ops_session_registry_token()
            scope[unsafe_offset=1] = OPS_DEVICE
            var sid = ops_session_open[DeviceExec, OPS_DEVICE](DeviceExec(), options[0] != 0)
            # The public ops.Session's executor is on the sequence context, not the x_cnn one
            # (`cnn_ctx()`), so its CNN block ops (conv_block, conv_linear, forward and backward) must drain
            # this session's queue before each x_cnn entry and the entry must wait for its own results
            # (autograd/block_step_ops.mojo BlockStepScratch.cnn_other_queue, autograd/cnn_block_op.mojo Waits).
            # Lane r17-session-cnn (2026-12-01): this door, the one Session() opens through since the shared
            # native provider (ec806eaf6f), never set the flag (only the ops_session_create_py pack did),
            # so the image upload on the session queue was not ordered before the conv on the x_cnn queue and
            # `numpy(block)` was not ordered after it: nn-pg-session-blocks part `conv` differed on every column
            # and between NVIDIA native and PTX on one GPU (a race).
            var opened = ops_session[DeviceExec, OPS_DEVICE](sid)
            opened[].steps.cnn_other_queue = True
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = sid
            return 0
        if op == SESSION_CLOSE:
            var addresses = native_descriptor_words(aa, na)
            var options = native_descriptor_words(pp, np)
            if na != 1 or np != 2 or nf != 0:
                raise Error("native session: invalid close descriptor")
            if options[0] != ops_session_registry_token() or options[1] != OPS_DEVICE:
                raise Error("native session: resource belongs to another registry or executor")
            ops_session_close[DeviceExec, OPS_DEVICE](addresses[0])
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = 0
            return 0
        if op == MODEL_LIVE_STEP:
            # lane w605: a standalone optimizer's step of a Sequential's own parameters, in the model's training
            # session (sequence/model_live_device.mojo); one compare for every operation after it
            var live = model_live_device(aa, na, pp, np, ff, nf)
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = live
            return 0
        if op == CNN_FIT or op == CNN_PREDICT or op == CNN_OPEN:
            # lane x8-cnn-on-executor: CNNClassifier as one captured program
            # (Program.fit) on a fresh executor; lane x8b: predict replays the
            # forward on the resident registry session CNN_OPEN made (the
            # binding opens it with the GIL held, as SESSION_OPEN)
            var cnn = NeuralModelRequest(op, aa, na, pp, np, ff, nf)
            # Lane vdf-scope-neural2: a CNN X held in the x_sequence member
            # store (a fold taken on the device) is read in place. The store
            # lives on the sequence context; its put / take synchronize that
            # context before returning, and the member frees the slot only
            # after this call's downloads (which synchronize the x_cnn
            # context) are done.
            if op == CNN_FIT or op == CNN_PREDICT:
                seq_x_slot_resolve(op, cnn)
            var written = 0
            if op == CNN_FIT:
                written = cnn_fit_program[DeviceExec](_cnn_exec(), cnn.addresses, cnn.options, cnn.floats,
                                                      cnn.x_device)
            elif op == CNN_OPEN:
                if nf != 0:
                    raise Error("native CNN: the resident open takes no scalar descriptors")
                written = cnn_open_program[DeviceExec, OPS_DEVICE](_cnn_exec(), cnn.addresses, cnn.options)
            else:
                if nf != 0:
                    raise Error("native CNN: predict takes no scalar descriptors")
                written = cnn_predict_program[DeviceExec, OPS_DEVICE](cnn.addresses, cnn.options, cnn.x_device)
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = written
            return 0
        var ex = DeviceExec()
        var value = 0
        if op >= RNN_FIT:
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
        else:
            var request = NativeModelRequest(op, aa, na, pp, np, ff, nf)
            if len(request.sources) > 0 and request.sources[0].addr < 0:
                # lane w833: a predict's X in a slot of the image's member store (`seq_x_slot_resolve`'s rule): read in
                # place, never uploaded; the member frees the slot after this call's download
                if op != MODEL_PREDICT and op != MODEL_PREDICT_LABELS:
                    raise Error("native model: only a predict reads a device-store X")
                request.x_at = seq_member_store_ptr(-request.sources[0].addr - 1, request.sources[0].count())
            if len(request.plan_devices) > 0:
                # lane dist-train: Sequential.fit(devices=), one executor a named device (one test a request)
                value = model_plan_device_execute(op, request)
            elif op == MODEL_FIT_LABELS:
                var kind = request.label_kind()
                var codes = ex.alloc(request.sources[1].rows)
                var count = device_unique_inverse_cast(ex.ctx, request.sources[1], kind, request.classes, Int(codes), True)
                value = model_request_execute(ex, op, request, Int(codes), count)
            elif request.resident_owner != 0:
                # lane fp16-infer-2: a predict naming the model's resident weight block (float16; lane
                # fp16-storage-1: float32 too, every Sequential predict) (sequence/model_resident_device.mojo); the
                # block stays pinned until the launches that read it are queued (here: run), on every path. A
                # predict that names none takes the branch below, one compare more a call.
                var pinned = model_resident_resolve(ex, request)
                try:
                    value = model_request_execute(ex, op, request)
                except launch_error:
                    seq_resident_unpin(pinned)
                    raise launch_error^
                seq_resident_unpin(pinned)
            elif request.session_owner != 0:
                # lane p090n-resident: a training step naming the model's training session
                # (sequence/model_train_session_device.mojo): a settle or a drop is done in the store; a step runs on
                # the session's buffers in place, pinned until it has run, on every path. The result word is 1 when
                # the session holds the training state after the call. One compare more a call for a request naming
                # none.
                var held = model_train_session_resolve(ex, request)
                if held != TRAIN_SESSION_HANDLED:
                    try:
                        _ = model_request_execute(ex, op, request)
                    except launch_error:
                        model_train_session_unpin(held)
                        raise launch_error^
                    model_train_session_unpin(held)
                    value = 1 if held > 0 else 0
            else:
                value = model_request_execute(ex, op, request)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct NativeModelAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(MODEL_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(model_native_v1)


comptime NATIVE_MODEL_API = SharedSlot[NativeModelAPI, ("MojolearnWholeModelDeviceNativeAPIIdenticalV3" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnWholeModelDeviceNativeAPIFastV3")]
