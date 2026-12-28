# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE BINARY64 MODEL TABLE'S ENTRY (lane w972, 2026-12-27): operand_format='float64' of MLPRegressor and MLPClassifier.
`f64_model_native_v1[FORMAT]` is the model descriptor entry of a format whose unit is the binary64 one
(core/operand_formats.mojo OPERAND_UNIT_DOUBLES: 'float64' today), and `f64_model_entry` answers "the entry of word w" by
`comptime for` over that table's rows of this unit: sequence/operand_model_entries.mojo's twin for the other step form.

Each instantiation is the family's one loop (sequence/mlp_fit.mojo) with sequence/mlp_f64_step.mojo `MLPStepF64`, in the
column's entry body (sequence/operand_model_host_body.mojo, operand_model_device_body.mojo: the reduced formats' own
bodies, generic over the form; imported inside its own compile-time branch). Held by unit doublesnn
(capi/split/unit_doublesnn.mojo) and by the single library's seam (sequence/seam_operand_model.mojo). This file imports
no reduced-format module, and sequence/operand_model_entries.mojo no binary64 one: an edit of either form rebuilds its
own unit.

CARE: asked once a fit or predict call of a model built with operand_format='float64'. No state."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.operand_formats import OPERAND_FORMAT_LAST, OPERAND_UNIT_DOUBLES, operand_format_unit
from sequence.mlp_f64_step import MLPStepF64


def f64_model_native_v1[FORMAT: Int](
    op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
    sink: NativeDescriptorError,
) abi("C") -> Int:
    """The model descriptor entry of the binary64 operand format whose word is FORMAT, on this library's column."""
    comptime assert operand_format_unit(FORMAT) == OPERAND_UNIT_DOUBLES, "a binary64 operand format's word"
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        from sequence.operand_model_host_body import operand_model_native_host
        return operand_model_native_host[MLPStepF64, FORMAT](op, aa, na, pp, np, ff, nf, result, context, sink)
    else:
        from sequence.operand_model_device_body import operand_model_native_device
        return operand_model_native_device[MLPStepF64, FORMAT](op, aa, na, pp, np, ff, nf, result, context, sink)


def f64_model_entry(word: Int) raises -> NativeDescriptorCall:
    """The entry of the binary64 operand format whose word is `word` (every row of core/operand_formats.mojo whose unit
    is the binary64 one, by `comptime for`); another word is refused."""
    comptime for format in range(1, OPERAND_FORMAT_LAST + 1):
        comptime if operand_format_unit(format) == OPERAND_UNIT_DOUBLES:
            if word == format:
                return f64_model_native_v1[format]
    raise Error("RuntimeError: mojolearn core: no binary64 model entry for operand format word " + String(word))
