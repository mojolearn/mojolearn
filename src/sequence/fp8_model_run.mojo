# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FP8 MODEL TABLE'S TWO OPERATIONS (lane w951, 2026-12-26): MLP_FIT and MLP_PREDICT of the sequence model
descriptor (sequence/neural_model_ops.mojo), with the layer products in the FP8 operand form
(sequence/fp8_mlp_step.mojo `MLPStepFP8`, which has THE SCALING RULE). The request's words, its refusals and the fit
are the float32 table's own bodies (sequence/ops_impl.mojo `mlp_fit_impl_step`, `mlp_predict_impl_step`,
sequence/mlp_fit.mojo `mlp_fit_step`): one loop, instantiated here with another step type. The two column entries
(sequence/fp8_model_host_dispatch.mojo, fp8_model_device_dispatch.mojo) call this with their executor.

Every other operation of the model descriptor is refused in words: it has no FP8 form, and none is run in float32 in
its place. No state."""
from sequence.exec_trait import Exec
from sequence.fp8_mlp_step import MLPStepFP8
from sequence.neural_model_dispatch import NeuralModelRequest
from sequence.neural_model_ops import MLP_FIT, MLP_PREDICT
from sequence.ops_impl import mlp_fit_impl_step, mlp_predict_impl_step


def fp8_model_served(op: Int) -> Bool:
    """Whether the FP8 model table serves `op`: the multi-layer perceptron's fit and predict."""
    return op == MLP_FIT or op == MLP_PREDICT


def fp8_model_refusal(op: Int) -> Error:
    """The refusal of an operation the FP8 form does not serve (never a float32 run in its place)."""
    return Error("NotImplementedError: mojolearn: operand_format='fp8' is served by MLPRegressor and MLPClassifier "
        + "(fit, partial_fit, predict, predict_proba, predict_log_proba, score); model operation " + String(op)
        + " has no FP8 operand form, and it is not run in float32 in its place")


def fp8_model_execute[E: Exec](mut ex: E, op: Int, r: NeuralModelRequest) raises -> Int:
    """MLP_FIT (the epochs run) or MLP_PREDICT (the words written) of request `r` on executor `ex`, in the FP8 operand
    form. One step value a call: its code and scale buffers are the executor's."""
    var step = MLPStepFP8()
    if op == MLP_FIT:
        return mlp_fit_impl_step(ex, step, r.addresses, r.options, r.floats, r.x_device)
    if op == MLP_PREDICT:
        return mlp_predict_impl_step(ex, step, r.addresses, r.options, r.x_device)
    raise fp8_model_refusal(op)
