# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Target-specific ownership only; both doors share the same whole-model engine.
#
# THE TABLE IN THREE ENTRIES (lane w981 and its audit, 2026-12-28): the host twin's note
# (sequence/model_host_dispatch.mojo) says what each holds and what was removed, with the proof. On a GPU column the
# fits are sequence/fits_device_dispatch.mojo `fits_native_v1` and the layer operations
# sequence/layer_ops_device_dispatch.mojo `layer_ops_native_v1`; an X held in the member store is resolved by
# sequence/seq_x_slot.mojo. One indirect call and the device-work lock it took; nothing is added per call.
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.device_work_lock import DeviceWorkHold, device_work_entry_root0
from autograd.model_descriptor import MODEL_FIT_LABELS, NativeModelRequest, model_request_execute
from autograd.model_descriptor import MODEL_PREDICT, MODEL_PREDICT_LABELS
from sequence.neural_model_ops import RNN_FIT, MODEL_IMPORT_PARAMS, MODEL_EXPORT_PARAMS
from sequence.neural_model_ops import MODEL_LIVE_STEP  # lane w605
from sequence.model_file_dispatch import model_import_execute, model_export_execute
from sequence.perf3_seq_resident import seq_resident_unpin
from sequence.model_resident_device import model_resident_resolve  # lane fp16-infer-2
from sequence.model_train_session_device import (  # lane p090n-resident
    model_train_session_resolve, model_train_session_unpin, TRAIN_SESSION_HANDLED,
)
from sequence.seq_member_store import seq_member_store_ptr
from sequence.exec_device import DeviceExec
from sequence.label_cast_device import device_unique_inverse_cast
from sequence.model_plan_device import model_plan_device_execute  # lane dist-train
from sequence.model_live_device import model_live_device  # lane w605
from core.launch_log import activity_counting, activity_executor  # lane w1131
from core.fold_x_device import FOLD_X_STORE  # lane w1198: a fit's validation rows in slots
from core.fold_x_word import fold_x_slot


def model_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The whole-model operations' descriptor entry on a GPU column (the host twin's docstring).

    THE DEVICE-WORK LOCK (audit-device-lock, core/device_work_lock.mojo): the published GPU entry holds the
    device's lock around its body, for every adapter (0, nothing, in a host binary); the body touches no Python."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _model_body(op, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _model_body(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                result: Int, context: Int, sink: NativeDescriptorError) -> Int:
    try:
        if result == 0:
            raise Error("native model: null result")
        var value = 0
        # lane dw-autograd-seq: the Sequential's weight transfers
        # (sequence/model_file_dispatch.mojo)
        if op == MODEL_IMPORT_PARAMS:
            var import_ex = DeviceExec()
            value = model_import_execute(import_ex, aa, na, pp, np, ff, nf)
        elif op == MODEL_EXPORT_PARAMS:
            var export_ex = DeviceExec()
            value = model_export_execute(export_ex, aa, na, pp, np, ff, nf)
        elif op == MODEL_LIVE_STEP:
            # lane w605: a standalone optimizer's step of a Sequential's own parameters, in the model's training
            # session (sequence/model_live_device.mojo); one compare for every operation after it
            value = model_live_device(aa, na, pp, np, ff, nf)
        elif op >= RNN_FIT:
            raise Error("native model: operation " + String(op) + " is not one of the whole-model operations "
                + "this entry serves (the estimators' fits and the layer operations have entries of their own)")
        else:
            var ex = DeviceExec()
            # lane w1131: a call made while an activity record is taken counts its executor's waits, buffers, fills and
            # copies into it (one read of the record's switch a call; a refused call adds nothing)
            var counted = activity_counting()
            if counted:
                ex.execution_profile_begin()
            var request = NativeModelRequest(op, aa, na, pp, np, ff, nf)
            if len(request.sources) > 0 and request.sources[0].addr < 0:
                # lane w833: a predict's X in a slot of the image's member store (`seq_x_slot_resolve`'s rule): read in
                # place, never uploaded; the member frees the slot after this call's download
                var x_there = seq_member_store_ptr(-request.sources[0].addr - 1, request.sources[0].count())
                if op == MODEL_PREDICT or op == MODEL_PREDICT_LABELS:
                    request.x_at = x_there
                elif request.source_out != 0 or request.step_part >= 0 or not request.sources[0].is_f32_c():
                    raise Error("native model: only a predict and a fit on arrays read a device-store X")
                else:
                    # a fit's rows (sequential_member.mojo `_fit_from`): `upload_cast` copies them on the executor; a fit
                    # on named devices moves them to its first one before that (sequence/model_plan_device.mojo)
                    request.sources[0].addr = x_there
                    request.sources[0].there = True
            if len(request.sources) > 1 and request.sources[1].addr < 0:
                # and its targets, or its labels, beside them: cast, or encoded, where they lie
                if not request.sources[0].there or request.sources[1].itemsize != 4 or not request.sources[1].is_c_order():
                    raise Error("native model: a device-store y is read beside a fit's device-store X")
                request.sources[1].addr = seq_member_store_ptr(-request.sources[1].addr - 1, request.sources[1].count())
                request.sources[1].there = True
            for k in range(2, min(4, len(request.sources))):  # small-loop(validation_data's rows and targets)
                if request.sources[k].addr < 0:
                    # (lane w1198) in slots of the HAND-OFF store, which the call holds past this entry
                    # (core/member_keyword_slot.mojo): on this queue's context, read in place as the two above are
                    request.sources[k].addr = Int(FOLD_X_STORE.get_or_create_ptr()[].ptr(
                        fold_x_slot(request.sources[k].addr), request.sources[k].words()))
                    request.sources[k].there = True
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
            if counted:
                var did = ex.execution_profile_end()  # (it waits once itself: not the call's)
                activity_executor(did.sync_calls - 1, did.allocations, did.made, did.fill_calls, did.upload_calls,
                                  did.upload_bytes, did.download_calls, did.download_bytes)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
