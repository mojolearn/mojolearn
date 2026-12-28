# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEQUENCE MODEL TABLE'S FITS ENTRY ON THE HOST EXECUTOR (`fits_native_v1`; audit w981a, 2026-12-28: a file of its
own, the statements sequence/model_host_dispatch.mojo had for these operations in their order;
sequence/neural_model_ops.mojo THE TABLE'S THREE GROUPS): the estimators' fits and predicts (RNN_FIT .. MLP_PREDICT),
their consumed outputs (MODEL_LABELS .. MODEL_UNIFORM), the CNN classifier's fit, resident open and predict, and the
close of its session. An operation of another group is refused in words. State: none of its own; the CNN sessions live
in autograd/ops_api.mojo's named registry.

COST (Care): a route asks for this entry once (autograd/seam_nnrt_entries.mojo) and calls it through its EntryRef: one
indirect call, with fewer compares before an operation than the one table made."""
from autograd.ops_api import ops_session_close, ops_session_registry_token, OPS_HOST
from core.label_cast import host_unique_inverse_cast
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report, native_descriptor_words
from sequence.cnn_classifier_program import cnn_fit_program, cnn_open_program, cnn_predict_program
from sequence.exec import HostExec
from sequence.model_outputs_host import model_output_host
from sequence.neural_model_dispatch import NeuralModelRequest, neural_model_execute
from sequence.neural_model_ops import SESSION_CLOSE, CNN_FIT, CNN_PREDICT, CNN_OPEN, MODEL_LABELS, MODEL_ARGMAX


def fits_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                   result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The fits group's descriptor entry on the CPU column (module note)."""
    try:
        if result == 0:
            raise Error("native model: null result")
        var value = 0
        if op == SESSION_CLOSE:
            var addresses = native_descriptor_words(aa, na)
            var options = native_descriptor_words(pp, np)
            if na != 1 or np != 2 or nf != 0:
                raise Error("native session: invalid close descriptor")
            if options[0] != ops_session_registry_token() or options[1] != OPS_HOST:
                raise Error("native session: resource belongs to another registry or executor")
            ops_session_close[HostExec, OPS_HOST](addresses[0])
        elif op == CNN_FIT or op == CNN_PREDICT or op == CNN_OPEN:
            # lane x8-cnn-on-executor: CNNClassifier as one captured program
            # (Program.fit) on a fresh executor; lane x8b: predict replays the
            # forward on the resident registry session CNN_OPEN made
            var cnn = NeuralModelRequest(op, aa, na, pp, np, ff, nf)
            if op == CNN_FIT:
                value = cnn_fit_program[HostExec](HostExec(), cnn.addresses, cnn.options, cnn.floats)
            elif op == CNN_OPEN:
                if nf != 0:
                    raise Error("native CNN: the resident open takes no scalar descriptors")
                value = cnn_open_program[HostExec, OPS_HOST](HostExec(), cnn.addresses, cnn.options)
            else:
                if nf != 0:
                    raise Error("native CNN: predict takes no scalar descriptors")
                value = cnn_predict_program[HostExec, OPS_HOST](cnn.addresses, cnn.options)
        else:
            # (an operation of another group or of no group: NeuralModelRequest refuses every code but RNN_FIT ..
            # MODEL_UNIFORM and the three CNN ones, "native model: unknown operation")
            var ex = HostExec()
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
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
