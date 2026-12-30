# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Target-specific ownership only; both doors share the same whole-model engine.
#
# THE TABLE IN THREE ENTRIES (lane w981 and its audit, 2026-12-28; sequence/neural_model_ops.mojo THE TABLE'S THREE
# GROUPS). `model_native_v1` here serves a Sequential's whole-model operations; the estimators' fits are
# sequence/fits_host_dispatch.mojo `fits_native_v1`, the layer operations sequence/layer_ops_host_dispatch.mojo
# `layer_ops_native_v1`: three plain C entries in three files, so that a library unit of the split C library holds one
# and reads neither the code nor the imports of the other two (an MLP fit's edit moves the fits unit's build key alone).
# A route asks for the entry its member calls (autograd/seam_nnrt_entries.mojo), once per route, and calls it through
# its EntryRef as it called the one table: one indirect call, with fewer compares before its operation. Nothing is
# added per call.
#
# REMOVED (dead code): PROGRAM_HOST_RUN, PROGRAM_IMPORT, PROGRAM_DEVICE_RUN and SESSION_OPEN, the entry points of the
# Python session doors (a program and a session are the NnSession member's, autograd/session_member.mojo, which calls
# the same autograd functions itself), the request modules only they read (autograd/program_host_request.mojo,
# program_import_request.mojo, program_device_execution.mojo `program_device_request`), and the published table
# NATIVE_MODEL_API with its struct. PROOF (audit w981a, by the consumers, not by the names): the operation number of a
# call is always one of the names of sequence/neural_model_ops.mojo, never a digit (every `xseq_neural_run_call` and
# `fn_table_call` on this table); the numbers did not move (the leaf keeps all 47); the entry is reached only through
# autograd/seam_nnrt_entries.mojo, inside the library (the C interface exports no such table, so no language adapter can
# name an operation); the slot was found by its name string alone, and no text of the repository holds that string.
# Each entry refuses the four numbers in words. Code recoverable at 517bea21ff.
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from autograd.model_descriptor import MODEL_FIT_LABELS, NativeModelRequest, model_request_execute
from sequence.neural_model_ops import RNN_FIT, MODEL_IMPORT_PARAMS, MODEL_EXPORT_PARAMS
from sequence.neural_model_ops import MODEL_LIVE_STEP  # lane w605
from sequence.model_file_dispatch import model_import_execute, model_export_execute
from sequence.exec import HostExec
from sequence.model_resident_host import model_resident_host_resolve, model_resident_host_unpin  # lane fp16-storage-1
from autograd.model import STEP_PART_SETTLE, STEP_PART_DROP  # lane p090n-resident
from core.label_cast import host_unique_inverse_cast
from sequence.model_live_host import model_live_host  # lane w605
from core.launch_log import activity_counting, activity_executor  # lane w1131


def model_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The whole-model operations' descriptor entry on the CPU column (file note): MODEL_FIT, MODEL_PREDICT and their
    label forms, the parameter import and export, the live optimizer step."""
    try:
        if result == 0:
            raise Error("native model: null result")
        var value = 0
        # lane dw-autograd-seq: the Sequential's weight transfers
        # (sequence/model_file_dispatch.mojo)
        if op == MODEL_IMPORT_PARAMS:
            var import_ex = HostExec()
            value = model_import_execute(import_ex, aa, na, pp, np, ff, nf)
        elif op == MODEL_EXPORT_PARAMS:
            var export_ex = HostExec()
            value = model_export_execute(export_ex, aa, na, pp, np, ff, nf)
        elif op == MODEL_LIVE_STEP:
            # lane w605: a standalone optimizer's step of a Sequential's own parameters, on params_ in place
            # (sequence/model_live_host.mojo); one compare for every operation after it
            value = model_live_host(aa, na, pp, np, ff, nf)
        elif op >= RNN_FIT:
            raise Error("native model: operation " + String(op) + " is not one of the whole-model operations "
                + "this entry serves (the estimators' fits and the layer operations have entries of their own)")
        else:
            var ex = HostExec()
            var counted = activity_counting()  # lane w1131: as the device twin's
            if counted:
                ex.execution_profile_begin()
            var request = NativeModelRequest(op, aa, na, pp, np, ff, nf)
            if op == MODEL_FIT_LABELS:
                var kind = request.label_kind()
                var codes = ex.alloc(request.sources[1].rows)
                var count = host_unique_inverse_cast(request.sources[1], kind, request.classes, Int(codes))
                value = model_request_execute(ex, op, request, Int(codes), count)
            elif request.resident_owner != 0:
                # lane fp16-storage-1: a Sequential predict naming its resident block: the float32 block is params_
                # read in place, the float16 block is kept in the host store (sequence/model_resident_host.mojo),
                # pinned until the predict has run, on every path. One compare more a call for a predict naming none.
                var pinned = model_resident_host_resolve(ex, request)
                try:
                    value = model_request_execute(ex, op, request)
                except launch_error:
                    model_resident_host_unpin(pinned)
                    raise launch_error^
                model_resident_host_unpin(pinned)
            elif request.session_owner != 0:
                # lane p090n-resident: a training step naming the model's training session. On the host the session
                # is the model's own arrays (params_, optimizer_m_, optimizer_v_, optimizer_w_), read and written in
                # place by the step: no copy in or out, and nothing is ever stale, so a settle or a drop has nothing
                # to do and the result word is 0 (the binding holds no session). One compare more a call for a
                # request naming none.
                if request.step_part != STEP_PART_SETTLE and request.step_part != STEP_PART_DROP:
                    request.session_bufs = [request.addresses[2], request.addresses[4], request.addresses[5],
                                            request.state3]
                    _ = model_request_execute(ex, op, request)
                value = 0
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
