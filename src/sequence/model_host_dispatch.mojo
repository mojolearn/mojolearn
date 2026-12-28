# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Target-specific ownership only; both doors share the same whole-model engine.
#
# THE TABLE IN THREE GROUPS (lane w981, 2026-12-28; sequence/neural_model_ops.mojo THE TABLE'S THREE GROUPS).
# `model_native_v1[GROUP]` is ONE source: an instance compiles the statements of its group's operations, the ones this
# file had for them in their order, and refuses every other operation in words. A route asks for the instance its
# member calls (autograd/seam_nnrt_entries.mojo), once per route, and calls it through its EntryRef as it called the
# one table: one indirect call, with fewer compares before its operation than the one table made. Nothing is added per
# call. In a split build each instance is a library unit of its own, so no unit instantiates the engine of another
# group; the single library holds the three instances, the same code the one table held.
#
# REMOVED with the cut (dead code, proof: no file of the repository names the four operations or reads the slot but
# this file, its device twin and the leaf of the codes; `rg -w "PROGRAM_HOST_RUN|PROGRAM_IMPORT|PROGRAM_DEVICE_RUN|
# SESSION_OPEN|NATIVE_MODEL_API"`): PROGRAM_HOST_RUN, PROGRAM_IMPORT, PROGRAM_DEVICE_RUN and SESSION_OPEN, the entry
# points of the Python session doors (a program and a session are the NnSession member's, autograd/session_member.mojo,
# which calls the same autograd functions itself), and the published table NATIVE_MODEL_API with its struct, which no
# code read. They made this table instantiate the program runner, the importer and the session opener that the session
# unit also holds. Each instance now refuses the four codes in words. Code recoverable at 517bea21ff.
from autograd.ops_api import ops_session_close, ops_session_registry_token, OPS_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report, native_descriptor_words
from autograd.model_descriptor import MODEL_FIT_LABELS, NativeModelRequest, model_request_execute
from sequence.neural_model_dispatch import SESSION_CLOSE, RNN_FIT, MODEL_LABELS, MODEL_ARGMAX, NeuralModelRequest, neural_model_execute
from sequence.neural_model_dispatch import CNN_FIT, CNN_PREDICT, CNN_OPEN
from sequence.neural_model_dispatch import MODEL_IMPORT_PARAMS, MODEL_EXPORT_PARAMS
from sequence.model_file_dispatch import model_file_operation, model_file_execute, model_import_execute, model_export_execute
from sequence.sequence_ops_dispatch import sequence_ops_operation, sequence_ops_execute, sequence_ops_host_refusal
from sequence.cnn_classifier_program import cnn_fit_program, cnn_open_program, cnn_predict_program
from sequence.model_outputs_host import model_output_host
from sequence.exec import HostExec
from sequence.model_resident_host import model_resident_host_resolve, model_resident_host_unpin  # lane fp16-storage-1
from autograd.model import STEP_PART_SETTLE, STEP_PART_DROP  # lane p090n-resident
from core.label_cast import host_unique_inverse_cast
from sequence.neural_model_ops import MODEL_LIVE_STEP  # lane w605
from sequence.neural_model_ops import MODEL_TABLE_MODEL, MODEL_TABLE_FITS, MODEL_TABLE_OPS  # lane w981
from sequence.model_live_host import model_live_host  # lane w605


@always_inline
def _put(result: Int, value: Int):
    """The entry's result word."""
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = value


def model_native_v1[GROUP: Int](op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The sequence model table's entry of one group of operations (MODEL_TABLE_MODEL, MODEL_TABLE_FITS or
    MODEL_TABLE_OPS: sequence/neural_model_ops.mojo) on the host executor. An operation of another group, and a
    code no group holds, is refused in words."""
    try:
        if result == 0:
            raise Error("native model: null result")
        comptime if GROUP == MODEL_TABLE_MODEL:
            # lane dw-autograd-seq: the Sequential model-file operations
            # (sequence/model_file_dispatch.mojo); only the weight import takes
            # an executor, so the other eight build none.
            if model_file_operation(op):
                _put(result, model_file_execute(op, aa, na, pp, np, ff, nf))
                return 0
            if op == MODEL_IMPORT_PARAMS:
                var import_ex = HostExec()
                _put(result, model_import_execute(import_ex, aa, na, pp, np, ff, nf))
                return 0
            if op == MODEL_EXPORT_PARAMS:
                var export_ex = HostExec()
                _put(result, model_export_execute(export_ex, aa, na, pp, np, ff, nf))
                return 0
            if op == MODEL_LIVE_STEP:
                # lane w605: a standalone optimizer's step of a Sequential's own parameters, on params_ in place
                # (sequence/model_live_host.mojo); one compare for every operation after it
                _put(result, model_live_host(aa, na, pp, np, ff, nf))
                return 0
            if op >= RNN_FIT:
                raise Error("native model: operation " + String(op) + " is not one of the whole-model operations "
                    + "this entry serves (the estimators' fits and the layer operations have entries of their own)")
            var ex = HostExec()
            var value = 0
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
            _put(result, value)
            return 0
        elif GROUP == MODEL_TABLE_OPS:
            # lane dw-autograd-seq: the sequence layer operations
            # (sequence/sequence_ops_dispatch.mojo). This image serves LayerNorm
            # and the MoE forward / backward on the host executor; the eleven
            # that need device tensors are refused in words.
            if sequence_ops_operation(op):
                sequence_ops_host_refusal(op, np, pp)
                var sequence_ex = HostExec()
                _put(result, sequence_ops_execute(sequence_ex, op, aa, na, pp, np, ff, nf))
                return 0
            raise Error("native model: operation " + String(op) + " is not one of the layer operations this entry "
                + "serves (the whole-model operations and the estimators' fits have entries of their own)")
        else:
            comptime assert GROUP == MODEL_TABLE_FITS, "the sequence model table has three groups"
            if op == SESSION_CLOSE:
                var addresses = native_descriptor_words(aa, na)
                var options = native_descriptor_words(pp, np)
                if na != 1 or np != 2 or nf != 0:
                    raise Error("native session: invalid close descriptor")
                if options[0] != ops_session_registry_token() or options[1] != OPS_HOST:
                    raise Error("native session: resource belongs to another registry or executor")
                ops_session_close[HostExec, OPS_HOST](addresses[0])
                _put(result, 0)
                return 0
            if op == CNN_FIT or op == CNN_PREDICT or op == CNN_OPEN:
                # lane x8-cnn-on-executor: CNNClassifier as one captured program
                # (Program.fit) on a fresh executor; lane x8b: predict replays the
                # forward on the resident registry session CNN_OPEN made
                var cnn = NeuralModelRequest(op, aa, na, pp, np, ff, nf)
                var written = 0
                if op == CNN_FIT:
                    written = cnn_fit_program[HostExec](HostExec(), cnn.addresses, cnn.options, cnn.floats)
                elif op == CNN_OPEN:
                    if nf != 0:
                        raise Error("native CNN: the resident open takes no scalar descriptors")
                    written = cnn_open_program[HostExec, OPS_HOST](HostExec(), cnn.addresses, cnn.options)
                else:
                    if nf != 0:
                        raise Error("native CNN: predict takes no scalar descriptors")
                    written = cnn_predict_program[HostExec, OPS_HOST](cnn.addresses, cnn.options)
                _put(result, written)
                return 0
            # (an operation of another group or of no group: NeuralModelRequest refuses every code but RNN_FIT ..
            # MODEL_UNIFORM and the three CNN ones, "native model: unknown operation")
            var ex = HostExec()
            var value = 0
            var auxiliary = NeuralModelRequest(op, aa, na, pp, np, ff, nf)
            if op == MODEL_LABELS:
                var labels = auxiliary.labels()
                value = host_unique_inverse_cast(labels[0], labels[1], auxiliary.addresses[0], auxiliary.addresses[1])
                if value == -2:
                    raise Error("mojolearn: y contains a NaN label; NaN is not a class")
            elif op >= MODEL_ARGMAX:
                value = model_output_host(op, auxiliary)
            else:
                value = neural_model_execute(ex, op, auxiliary)
            _put(result, value)
            return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
