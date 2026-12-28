# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE REDUCED-FORMAT MODEL TABLES' TWO OPERATIONS (lane w951, 2026-12-26, FP8; lane w970, 2026-12-27, every operand
format): MLP_FIT and MLP_PREDICT of the sequence model descriptor (sequence/neural_model_ops.mojo), with the layer
products in a reduced operand form (sequence/operand_mlp_step.mojo `MLPStepOperands[FORMAT]`, which has THE SCALING
RULE). The request's words, its refusals and the fit are the float32 table's own bodies (sequence/ops_impl.mojo
`mlp_fit_impl_step`, `mlp_predict_impl_step`, sequence/mlp_fit.mojo `mlp_fit_step`): one loop, instantiated here with
another step type. The format is a compile-time parameter: each column's entries
(sequence/operand_model_host_dispatch.mojo, operand_model_device_dispatch.mojo), one a format, call this with their executor
and their format, and nothing here branches on it at run time.

Every other operation of the model descriptor is refused in words: it has no reduced-format form, and none is run in
float32 in its place. No state."""
from sequence.exec_trait import Exec
from sequence.neural_model_dispatch import NeuralModelRequest
from sequence.neural_model_ops import MLP_FIT, MLP_PREDICT
from sequence.operand_mlp_step import MLPStepOperands, operand_format_name
from sequence.ops_impl import mlp_fit_impl_step, mlp_predict_impl_step


def operand_model_served(op: Int) -> Bool:
    """Whether a reduced-format model table serves `op`: the multi-layer perceptron's fit and predict."""
    return op == MLP_FIT or op == MLP_PREDICT


def operand_model_refusal(op: Int, format: Int) -> Error:
    """The refusal of an operation the reduced operand forms do not serve (never a float32 run in its place)."""
    var name = operand_format_name(format)
    return Error("NotImplementedError: mojolearn: operand_format='" + name + "' is served by MLPRegressor and "
        + "MLPClassifier (fit, partial_fit, predict, predict_proba, predict_log_proba, score); model operation "
        + String(op) + " has no '" + name + "' operand form, and it is not run in float32 in its place")


def operand_model_execute[E: Exec, //, FORMAT: Int](mut ex: E, op: Int, r: NeuralModelRequest) raises -> Int:
    """MLP_FIT (the epochs run) or MLP_PREDICT (the words written) of request `r` on executor `ex`, in the operand
    form FORMAT (sequence/operand_mlp_step.mojo OPERAND_FORMAT_*). One step value a call: its code and scale buffers
    are the executor's."""
    var step = MLPStepOperands[FORMAT]()
    if op == MLP_FIT:
        return mlp_fit_impl_step(ex, step, r.addresses, r.options, r.floats, r.x_device)
    if op == MLP_PREDICT:
        return mlp_predict_impl_step(ex, step, r.addresses, r.options, r.x_device)
    raise operand_model_refusal(op, FORMAT)
