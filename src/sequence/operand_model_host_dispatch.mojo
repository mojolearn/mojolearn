# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE REDUCED-FORMAT MODEL TABLES ON THE CPU COLUMN (lane w951, 2026-12-26, FP8; lane w970, 2026-12-27, every operand
format): `fp8_model_native_v1` and its five siblings, one model descriptor entry a format
(sequence/model_host_dispatch.mojo `model_native_v1`'s request and result words), each serving MLP_FIT and MLP_PREDICT
with that format's operands in the layer products (sequence/operand_model_run.mojo; sequence/operand_mlp_step.mojo has THE
SCALING RULE). MLPRegressor's and MLPClassifier's member calls the entry of the state's `operand_format` in place of the
float32 table (training/mlp_member.mojo, through sequence/seam_operand_model.mojo): the format is chosen there, once, and
each entry is its format's own instantiation of the one body below.

A fresh host executor a call, as the float32 table's MLP operations take; the fitted block is the caller's host words,
read in place. No state."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from sequence.exec import HostExec
from sequence.operand_model_run import operand_model_execute, operand_model_refusal, operand_model_served
from sequence.neural_model_dispatch import NeuralModelRequest
from sequence.operand_mlp_step import (
    OPERAND_FORMAT_BF16, OPERAND_FORMAT_F16, OPERAND_FORMAT_FP4, OPERAND_FORMAT_FP8, OPERAND_FORMAT_INT15,
    OPERAND_FORMAT_INT8,
)


@always_inline
def _model_native[FORMAT: Int](op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                               result: Int, context: Int, sink: NativeDescriptorError) -> Int:
    """THE entry's body, the operand format a compile-time parameter (the statements of the FP8 entry before the other
    formats came; inlined into each entry)."""
    try:
        if result == 0:
            raise Error("native model: null result")
        if not operand_model_served(op):
            raise operand_model_refusal(op, FORMAT)
        var request = NeuralModelRequest(op, aa, na, pp, np, ff, nf)
        var ex = HostExec()
        var value = operand_model_execute[FORMAT](ex, op, request)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[0] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def fp8_model_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                        result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """operand_format='fp8'."""
    return _model_native[OPERAND_FORMAT_FP8](op, aa, na, pp, np, ff, nf, result, context, sink)


def bf16_model_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                         result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """operand_format='bfloat16'."""
    return _model_native[OPERAND_FORMAT_BF16](op, aa, na, pp, np, ff, nf, result, context, sink)


def f16_model_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                        result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """operand_format='float16'."""
    return _model_native[OPERAND_FORMAT_F16](op, aa, na, pp, np, ff, nf, result, context, sink)


def fp4_model_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                        result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """operand_format='fp4'."""
    return _model_native[OPERAND_FORMAT_FP4](op, aa, na, pp, np, ff, nf, result, context, sink)


def int8_model_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                         result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """operand_format='int8'."""
    return _model_native[OPERAND_FORMAT_INT8](op, aa, na, pp, np, ff, nf, result, context, sink)


def int15_model_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                          result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """operand_format='int15'."""
    return _model_native[OPERAND_FORMAT_INT15](op, aa, na, pp, np, ff, nf, result, context, sink)
