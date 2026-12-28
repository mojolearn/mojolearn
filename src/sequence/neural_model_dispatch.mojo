# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Whole-model/consumed-output operation names for the common descriptor provider.
# These are internal native engine entries, not public per-operation adapters.
from core.cast_in import CastIn, label_kind_of
from core.native_descriptor_call import native_descriptor_words
from sequence.exec_trait import Exec
from sequence.ops_impl import rnn_fit_impl, rnn_predict_impl, mlp_fit_impl, mlp_predict_impl
# the operation codes: moved unchanged to the leaf sequence/neural_model_ops.mojo (sub-lane split-stack-nn: a member
# names an operation without compiling these kernels)
from sequence.neural_model_ops import (
    RNN_FIT, RNN_PREDICT, MLP_FIT, MLP_PREDICT, MODEL_LABELS, MODEL_ARGMAX, MODEL_MIN, MODEL_THRESHOLD, MODEL_UNIFORM,
    SESSION_OPEN, SESSION_CLOSE, PROGRAM_DEVICE_RUN, PROGRAM_IMPORT, PROGRAM_HOST_RUN, CNN_FIT, CNN_PREDICT, CNN_OPEN,
    MODEL_SAVE_CHECKPOINT, MODEL_CHECKPOINT_INFO, MODEL_LOAD_CHECKPOINT, MODEL_VERIFY_DIGEST, MODEL_VERIFY_FILL,
    MODEL_VERIFY_FILE_SHA256, MODEL_VERIFY_MODEL_INFO, MODEL_N_PARAMS, MODEL_IMPORT_PARAMS, SEQ_LAYER_NORM,
    SEQ_MOE_FORWARD, SEQ_MOE_BACKWARD, SEQ_TENSOR_ALLOC, SEQ_TENSOR_FREE, SEQ_TENSOR_UPLOAD, SEQ_TENSOR_DOWNLOAD,
    SEQ_TENSOR_COPY, SEQ_LAYER_NORM_DEV, SEQ_LAYER_NORM_DEV_ALLOC, SEQ_MOE_FORWARD_DEV, SEQ_MOE_FORWARD_DEV_ALLOC,
    SEQ_MOE_WEIGHTS_PUT, SEQ_MOE_WEIGHTS_FREE, MODEL_EXPORT_PARAMS, MODEL_OPERATION_COUNT,
)


struct NeuralModelRequest(Movable):
    var addresses: List[Int]
    var options: List[Int]
    var floats: List[Float64]
    # Lane vdf-scope-neural: True when `addresses[0]` (X) is a device
    # address of the image's member store (sequence/seq_member_store.mojo),
    # set only by the device dispatch's `seq_x_slot_resolve`.
    var x_device: Bool

    def __init__(out self, op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int) raises:
        if op < RNN_FIT or (op >= SESSION_OPEN and op != CNN_FIT and op != CNN_PREDICT and op != CNN_OPEN) or op >= MODEL_SAVE_CHECKPOINT:
            raise Error("native model: unknown operation")
        self.addresses = native_descriptor_words(aa, na)
        self.options = native_descriptor_words(pp, np)
        self.floats = List[Float64]()
        self.x_device = False
        if nf < 0 or (nf > 0 and ff == 0):
            raise Error("native model: invalid scalar span")
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        for i in range(nf):  # driver-loop: admitted execution metadata
            self.floats.append(scalars[unsafe_offset=i])
        # lane w1041: scores in a slot (a negative address, a GPU column's only) name their width in one more word
        var slotted = 1 if na > 0 and self.addresses[0] < 0 else 0
        if ((op == MODEL_LABELS and (na != 2 or np != 7 or nf != 0)) or
            (op == MODEL_ARGMAX and (na != 2 or np != 2 + slotted or nf != 0)) or
            (op == MODEL_MIN and (na != 2 or np != 1 or nf != 0)) or
            (op == MODEL_THRESHOLD and (na != 2 or np != 1 + slotted or nf != 0)) or
            (op == MODEL_UNIFORM and (na != 1 or np != 4 or nf != 2))):
            raise Error("native model: invalid consumed-output descriptor")

    def labels(self) raises -> Tuple[CastIn, Int]:
        ref p = self.options
        var src = CastIn(p[0], p[1], p[2], p[3], p[4], p[5], p[6])
        src.check("y")
        if src.cols != 1:
            raise Error("model_labels: the labels must be one per row")
        if self.addresses[0] == 0 or self.addresses[1] == 0:
            raise Error("model_labels: null buffer address")
        return (src, label_kind_of(src.kind, src.itemsize, "y"))


def neural_model_execute[E: Exec](mut ex: E, op: Int, r: NeuralModelRequest) raises -> Int:
    if op == RNN_FIT:
        return rnn_fit_impl(ex, r.addresses, r.options, r.floats, r.x_device)
    if op == RNN_PREDICT:
        return rnn_predict_impl(ex, r.addresses, r.options, r.x_device)
    if op == MLP_FIT:
        return mlp_fit_impl(ex, r.addresses, r.options, r.floats, r.x_device)
    if op == MLP_PREDICT:
        return mlp_predict_impl(ex, r.addresses, r.options, r.x_device)
    raise Error("native model: operation requires target output owner")
