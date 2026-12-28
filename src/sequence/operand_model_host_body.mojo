# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""AN OPERAND-FORMAT MODEL TABLE'S ENTRY BODY ON THE CPU COLUMN (lane w951, 2026-12-26, FP8; lane w970, 2026-12-27, every
reduced format; lane w972, 2026-12-27: ONE body, generic over the step's form, where six named entries stood; it was
sequence/operand_model_host_dispatch.mojo): what a model descriptor entry
(sequence/model_host_dispatch.mojo `model_native_v1`'s request and result words) does for MLP_FIT and MLP_PREDICT in a
form S of sequence/mlp_fit.mojo `MLPStep` (sequence/operand_model_run.mojo). MLPRegressor's and MLPClassifier's member
calls the entry of the state's `operand_format` in place of the float32 table (training/mlp_member.mojo, through
sequence/seam_operand_model.mojo): the format is chosen there, once; the entries themselves, one C function generic over
the format's word, are sequence/operand_model_entries.mojo (the reduced formats) and sequence/f64_model_entries.mojo
(binary64), each naming its own form. IMPORTS NO STEP FORM (the note of sequence/operand_model_run.mojo).

A fresh host executor a call, as the float32 table's MLP operations take; the fitted block is the caller's host words,
read in place. No state."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from sequence.exec import HostExec
from sequence.mlp_fit import MLPStep
from sequence.neural_model_dispatch import NeuralModelRequest
from sequence.operand_model_run import operand_model_execute, operand_model_refusal, operand_model_served


@always_inline
def operand_model_native_host[S: MLPStep & Defaultable & Deinitable, FORMAT: Int](
    op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
    sink: NativeDescriptorError,
) -> Int:
    """THE entry's body, the form and its format's word compile-time parameters (the statements of the FP8 entry before
    the other formats came; inlined into each entry)."""
    try:
        if result == 0:
            raise Error("native model: null result")
        if not operand_model_served(op):
            raise operand_model_refusal(op, FORMAT)
        var request = NeuralModelRequest(op, aa, na, pp, np, ff, nf)
        var ex = HostExec()
        var value = operand_model_execute[S, FORMAT](ex, op, request)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
