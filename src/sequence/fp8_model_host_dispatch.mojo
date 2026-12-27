# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FP8 MODEL TABLE ON THE CPU COLUMN (lane w951, 2026-12-26): `fp8_model_native_v1`, a model descriptor entry
(sequence/model_host_dispatch.mojo `model_native_v1`'s request and result words) that serves MLP_FIT and MLP_PREDICT
with FP8 operands in the layer products (sequence/fp8_model_run.mojo; sequence/fp8_mlp_step.mojo has THE SCALING
RULE). MLPRegressor's and MLPClassifier's member calls it in place of the float32 table when the model was built with
operand_format='fp8' (training/mlp_member.mojo, through sequence/seam_fp8_model.mojo).

A fresh host executor a call, as the float32 table's MLP operations take; the fitted block is the caller's host words,
read in place. No state."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from sequence.exec import HostExec
from sequence.fp8_model_run import fp8_model_execute, fp8_model_refusal, fp8_model_served
from sequence.neural_model_dispatch import NeuralModelRequest


def fp8_model_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                        result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if result == 0:
            raise Error("native model: null result")
        if not fp8_model_served(op):
            raise fp8_model_refusal(op)
        var request = NeuralModelRequest(op, aa, na, pp, np, ff, nf)
        var ex = HostExec()
        var value = fp8_model_execute(ex, op, request)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[0] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
