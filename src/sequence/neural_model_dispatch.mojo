# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Whole-model/consumed-output operation names for the common descriptor provider.
# These are internal native engine entries, not public per-operation adapters.
from core.native_descriptor_call import native_descriptor_words
from sequence.exec_trait import Exec
from sequence.ops_impl import rnn_fit_impl, rnn_predict_impl, mlp_fit_impl, mlp_predict_impl
# the operation codes: moved unchanged to the leaf sequence/neural_model_ops.mojo (sub-lane split-stack-nn: a member
# names an operation without compiling these kernels); only the codes this file reads and its importers take from it
from sequence.neural_model_ops import (
    RNN_FIT, RNN_PREDICT, MLP_FIT, MLP_PREDICT, MODEL_ARGMAX, MODEL_MIN, MODEL_THRESHOLD, MODEL_UNIFORM,
    SESSION_OPEN, CNN_FIT, CNN_PREDICT, CNN_OPEN,
)


struct NeuralModelRequest(Movable):
    var addresses: List[Int]
    var options: List[Int]
    var floats: List[Float64]
    # Lane vdf-scope-neural: True when `addresses[0]` (X) is a device
    # address of the image's member store (sequence/seq_member_store.mojo),
    # set only by the device dispatch's `seq_x_slot_resolve`.
    var x_device: Bool
    # (lane w1108) and MLP_FIT's `addresses[1]` (the target) beside it; (lane w1121) RNN_FIT's too.
    var y_device: Bool
    # (lane w1121a) and RNN_FIT's validation words `addresses[11]` / `addresses[12]`, which the member gathered into
    # slots of that store on the device (an early-stopping hold-out whose rows never visit the host).
    var vx_device: Bool
    var vy_device: Bool

    def __init__(out self, op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int) raises:
        if op < RNN_FIT or (op >= SESSION_OPEN and op != CNN_FIT and op != CNN_PREDICT and op != CNN_OPEN):
            raise Error("native model: unknown operation")
        self.addresses = native_descriptor_words(aa, na)
        self.options = native_descriptor_words(pp, np)
        self.floats = List[Float64]()
        self.x_device = False
        self.y_device = False
        self.vx_device = False
        self.vy_device = False
        if nf < 0 or (nf > 0 and ff == 0):
            raise Error("native model: invalid scalar span")
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        for i in range(nf):  # driver-loop: admitted execution metadata
            self.floats.append(scalars[unsafe_offset=i])
        if ((op == MODEL_ARGMAX and (na != 2 or np != 2 or nf != 0)) or
            (op == MODEL_MIN and (na != 2 or np != 1 or nf != 0)) or
            (op == MODEL_THRESHOLD and (na != 2 or np != 1 or nf != 0)) or
            (op == MODEL_UNIFORM and (na != 1 or np != 4 or nf != 2))):
            raise Error("native model: invalid consumed-output descriptor")


def neural_model_execute[E: Exec](mut ex: E, op: Int, r: NeuralModelRequest) raises -> Int:
    if op == RNN_FIT:
        return rnn_fit_impl(ex, r.addresses, r.options, r.floats, r.x_device, r.y_device, r.vx_device, r.vy_device)
    if op == RNN_PREDICT:
        return rnn_predict_impl(ex, r.addresses, r.options, r.x_device)
    if op == MLP_FIT:
        return mlp_fit_impl(ex, r.addresses, r.options, r.floats, r.x_device, r.y_device)
    if op == MLP_PREDICT:
        return mlp_predict_impl(ex, r.addresses, r.options, r.x_device)
    raise Error("native model: operation requires target output owner")
