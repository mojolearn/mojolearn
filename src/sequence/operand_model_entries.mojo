# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE REDUCED OPERAND FORMATS' MODEL TABLE ENTRIES (lane w972, 2026-12-27; they were six named functions in each of
sequence/operand_model_host_dispatch.mojo and operand_model_device_dispatch.mojo, lanes w951 and w970): ONE C entry,
`operand_model_native_v1[FORMAT]`, generic over the format's word (core/operand_formats.mojo), and the answer to "the
entry of word w" (`operand_model_entry`), written by `comptime for` over that table's rows of this unit. A new reduced
format is a row of the table: this file gains no line.

Each instantiation is its format's own compiled fit and predict: the family's one loop (sequence/mlp_fit.mojo) with
sequence/operand_mlp_step.mojo `MLPStepOperands[FORMAT]`, in the column's entry body
(sequence/operand_model_host_body.mojo on the CPU library, operand_model_device_body.mojo on a GPU one: imported inside
its own compile-time branch, so a CPU library parses no device module here). Held by unit operandsnn
(capi/split/unit_operandsnn.mojo) and by the single library's seam (sequence/seam_operand_model.mojo).

CARE: `operand_model_entry` is asked once a fit or predict call of a model built with a reduced operand format (never by
a float32 model): at most one compare a reduced format, as the six compares of the functions it replaces; the entry it
answers is then called exactly as the float32 table's is. No state."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.operand_formats import OPERAND_FORMAT_LAST, OPERAND_UNIT_REDUCED, operand_format_unit
from sequence.operand_mlp_step import MLPStepOperands


def operand_model_native_v1[FORMAT: Int](
    op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
    sink: NativeDescriptorError,
) abi("C") -> Int:
    """The model descriptor entry of the reduced operand format whose word is FORMAT, on this library's column."""
    comptime assert operand_format_unit(FORMAT) == OPERAND_UNIT_REDUCED, "a reduced operand format's word"
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        from sequence.operand_model_host_body import operand_model_native_host
        return operand_model_native_host[MLPStepOperands[FORMAT], FORMAT](
            op, aa, na, pp, np, ff, nf, result, context, sink
        )
    else:
        from sequence.operand_model_device_body import operand_model_native_device
        return operand_model_native_device[MLPStepOperands[FORMAT], FORMAT](
            op, aa, na, pp, np, ff, nf, result, context, sink
        )


def operand_model_entry(word: Int) raises -> NativeDescriptorCall:
    """The entry of the reduced operand format whose word is `word` (every row of core/operand_formats.mojo whose unit
    is the reduced formats', by `comptime for`); another word is refused."""
    comptime for format in range(1, OPERAND_FORMAT_LAST + 1):
        comptime if operand_format_unit(format) == OPERAND_UNIT_REDUCED:
            if word == format:
                return operand_model_native_v1[format]
    raise Error("RuntimeError: mojolearn core: no reduced-format model entry for operand format word " + String(word))
