# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE OPERAND-FORMAT MODEL TABLES' TWO OPERATIONS (lane w951, 2026-12-26, FP8; lane w970, 2026-12-27, every reduced
format; lane w972, 2026-12-27: generic over the step's form, so the binary64 form is the same body): MLP_FIT and
MLP_PREDICT of the sequence model descriptor (sequence/neural_model_ops.mojo) in the form S of sequence/mlp_fit.mojo
`MLPStep` (a reduced operand form, sequence/operand_mlp_step.mojo `MLPStepOperands[FORMAT]`, or the binary64 form,
sequence/mlp_f64_step.mojo `MLPStepF64`). The request's words, its refusals and the fit are the float32 table's own bodies
(sequence/ops_impl.mojo `mlp_fit_impl_step`, `mlp_predict_impl_step`, sequence/mlp_fit.mojo `mlp_fit_step`): one loop,
instantiated here with another step type. The form is a compile-time parameter: each column's entry body
(sequence/operand_model_host_body.mojo, operand_model_device_body.mojo) calls this with its executor and the form its
unit's entries name (sequence/operand_model_entries.mojo, sequence/f64_model_entries.mojo), and nothing here branches
on a format at run time.

IMPORTS NO STEP FORM: a unit that holds one form's table compiles that form and not the other's (the reduced formats'
unit holds no software double; the binary64 unit no reduced cell).

Every other operation of the model descriptor is refused in words: it has no such form, and none is run in float32 in
its place. No state."""
from core.operand_formats import operand_format_name
from sequence.exec_trait import Exec
from sequence.mlp_fit import MLPStep
from sequence.neural_model_dispatch import NeuralModelRequest
from sequence.neural_model_ops import MLP_FIT, MLP_PREDICT
from sequence.ops_impl import mlp_fit_impl_step, mlp_predict_impl_step


def operand_model_served(op: Int) -> Bool:
    """Whether an operand-format model table serves `op`: the multi-layer perceptron's fit and predict."""
    return op == MLP_FIT or op == MLP_PREDICT


def operand_model_refusal(op: Int, format: Int) -> Error:
    """The refusal of an operation the format of word `format` (core/operand_formats.mojo) does not serve (never a
    float32 run in its place)."""
    var name = operand_format_name(format)
    return Error("NotImplementedError: mojolearn: operand_format='" + name + "' is served by MLPRegressor and "
        + "MLPClassifier (fit, partial_fit, predict, predict_proba, predict_log_proba, score); model operation "
        + String(op) + " has no '" + name + "' operand form, and it is not run in float32 in its place")


def operand_model_execute[E: Exec, //, S: MLPStep & Defaultable & Deinitable, FORMAT: Int](
    mut ex: E, op: Int, r: NeuralModelRequest
) raises -> Int:
    """MLP_FIT (the epochs run) or MLP_PREDICT (the words written) of request `r` on executor `ex`, in the form S of the
    format whose word is FORMAT. One step value a call: its buffers are the executor's."""
    var step = S()
    if op == MLP_FIT:
        return mlp_fit_impl_step(ex, step, r.addresses, r.options, r.floats, r.x_device, r.y_device)
    if op == MLP_PREDICT:
        return mlp_predict_impl_step(ex, step, r.addresses, r.options, r.x_device)
    raise operand_model_refusal(op, FORMAT)
