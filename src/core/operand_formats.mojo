# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE OPERAND FORMATS OF THE MULTI-LAYER PERCEPTRON, ONE TABLE (lane w972, 2026-12-27): `operand_format` of
MLPRegressor and MLPClassifier (core/schema/mlp.json), a row a format: its public spelling, its word (the member's NEW
word 21, training/mlp_member.mojo), the library unit that holds its model table, and the kind of its forward operands (a
layer's activations and weights) and of its backward operand (the gradient). What a kind is (the width of its codes, its
accumulation, its scale rule, the bound of an exact sum) is core/operand_kinds.mojo's row of that kind; the arithmetic is
the kind's cell, in gemm/.

A NEW FORMAT IS ONE ROW HERE (`operand_format`), its spelling in core/schema/mlp.json and its tests. From the rows
follow, with no line of their own a format:
  the member's parsing and refusal     training/mlp_member.mojo reads OPERAND_FORMAT_LAST, `operand_format_refusal`,
                                       `operand_format_wide` and `operand_format_unit`
  the entry of a format's model table  sequence/operand_model_entries.mojo and sequence/f64_model_entries.mojo: one C
                                       entry, generic over the word, instantiated by `comptime for` over this table
  the seam and its two forms           sequence/seam_operand_model.mojo, capi/split/front/sequence/seam_operand_model.mojo:
                                       the entry of a word is asked of the word's unit; the table's length sizes the store
  the unit roots                       capi/split/unit_operandsnn.mojo, unit_doublesnn.mojo answer the words of their unit
  the step's kinds                     sequence/operand_mlp_step.mojo reads `operand_format_forward` / `_gradient` / `_blocks`
  the gradient of a prediction in X    sequence/rule_rows_perceptron.mojo `_rounded` reads the same three from the spelling
                                       (a new KIND names the product that rounds to it there)
  the opt-in values of the units       tools/ops/opt_in_units.py reads the rows of this file ("values_of" in
                                       tools/ops/capi_units.json), so the verify tests of a format lie in its unit's table
A format whose kind is new adds that kind's row (core/operand_kinds.mojo) and its cell (gemm/mx_cells.mojo).

THE ROWS ARE READ BY A TOOL: each row below is ONE line of the form
    return OperandFormat("<spelling>", <word>, OPERAND_UNIT_<NAME>, <forward kind>, <gradient kind>)
with `, True` last where the scales are the blocks' (tools/ops/opt_in_units.py `table_values`). The words are 0, 1, 2 ... with no gap, in the order of the rows.

A LEAF of the shared floor: it imports the kinds and nothing else; no state. Every reader with a compile-time word
evaluates these functions at compile time; the member reads a row once a public call, as it read its constants."""
from core.operand_kinds import (
    OPERAND_KIND_BF16, OPERAND_KIND_E2M1, OPERAND_KIND_E4M3, OPERAND_KIND_E5M2, OPERAND_KIND_F16, OPERAND_KIND_F32,
    OPERAND_KIND_F64, OPERAND_KIND_I15, OPERAND_KIND_I4, OPERAND_KIND_I8, OPERAND_SUM_F64, operand_kind_sum,
)

#: the library unit that holds a format's model table: none ('float32': the route's own float32 table), the reduced
#: formats' (capi/split/unit_operandsnn.mojo), the binary64 form's (capi/split/unit_doublesnn.mojo)
comptime OPERAND_UNIT_NONE = 0
comptime OPERAND_UNIT_REDUCED = 1
comptime OPERAND_UNIT_DOUBLES = 2


struct OperandFormat(Copyable, Movable):
    """A format's row (module note). `blocks`: a tensor has a scale for every 32 elements of a row (the block-scaled MX
    formats), so its codes belong to one orientation; otherwise one scale, or none, for the whole tensor."""
    var spelling: StaticString
    var word: Int
    var unit: Int
    var forward: Int
    var gradient: Int
    var blocks: Bool

    def __init__(
        out self, spelling: StaticString, word: Int, unit: Int, forward: Int, gradient: Int, blocks: Bool = False
    ):
        self.spelling = spelling
        self.word = word
        self.unit = unit
        self.forward = forward
        self.gradient = gradient
        self.blocks = blocks


def operand_format(word: Int) -> OperandFormat:
    """THE TABLE: the row of the format whose word is `word`; a word past the last row has the word -1."""
    if word == 0:
        return OperandFormat("float32", 0, OPERAND_UNIT_NONE, OPERAND_KIND_F32, OPERAND_KIND_F32)
    if word == 1:
        return OperandFormat("fp8", 1, OPERAND_UNIT_REDUCED, OPERAND_KIND_E4M3, OPERAND_KIND_E5M2)
    if word == 2:
        return OperandFormat("bfloat16", 2, OPERAND_UNIT_REDUCED, OPERAND_KIND_BF16, OPERAND_KIND_BF16)
    if word == 3:
        return OperandFormat("float16", 3, OPERAND_UNIT_REDUCED, OPERAND_KIND_F16, OPERAND_KIND_F16)
    if word == 4:
        return OperandFormat("fp4", 4, OPERAND_UNIT_REDUCED, OPERAND_KIND_E2M1, OPERAND_KIND_E2M1)
    if word == 5:
        return OperandFormat("int8", 5, OPERAND_UNIT_REDUCED, OPERAND_KIND_I8, OPERAND_KIND_I8)
    if word == 6:
        return OperandFormat("int15", 6, OPERAND_UNIT_REDUCED, OPERAND_KIND_I15, OPERAND_KIND_I15)
    if word == 7:
        return OperandFormat("float64", 7, OPERAND_UNIT_DOUBLES, OPERAND_KIND_F64, OPERAND_KIND_F64)
    if word == 8:
        return OperandFormat("int4", 8, OPERAND_UNIT_REDUCED, OPERAND_KIND_I4, OPERAND_KIND_I4)
    if word == 9:
        return OperandFormat("mxfp8", 9, OPERAND_UNIT_REDUCED, OPERAND_KIND_E4M3, OPERAND_KIND_E5M2, True)
    if word == 10:
        return OperandFormat("mxfp4", 10, OPERAND_UNIT_REDUCED, OPERAND_KIND_E2M1, OPERAND_KIND_E2M1, True)
    return OperandFormat("", -1, OPERAND_UNIT_NONE, OPERAND_KIND_F32, OPERAND_KIND_F32)


def _operand_format_last() -> Int:
    """The last row's word: the rows are counted, so the table has no length to keep beside it."""
    var word = 0
    while operand_format(word + 1).word == word + 1:
        word += 1
    return word


#: the word of the last format (0 is 'float32'; every word 0 .. OPERAND_FORMAT_LAST has a row)
comptime OPERAND_FORMAT_LAST = _operand_format_last()


@always_inline
def operand_format_unit(word: Int) -> Int:
    """The unit that holds the model table of the format (OPERAND_UNIT_*)."""
    return operand_format(word).unit


@always_inline
def operand_format_forward(word: Int) -> Int:
    """THE KIND (core/operand_kinds.mojo) of a format's forward operands, a layer's activations and weights."""
    return operand_format(word).forward


@always_inline
def operand_format_gradient(word: Int) -> Int:
    """THE KIND of a format's backward operand, the gradient: E5M2 for 'fp8' and 'mxfp8' (the wider exponent range for
    gradients), the forward kind for every other format, which has one kind."""
    return operand_format(word).gradient


@always_inline
def operand_format_blocks(word: Int) -> Bool:
    """Whether the format's tensors have one scale for every 32 elements of a row (`OperandFormat.blocks`)."""
    return operand_format(word).blocks


@always_inline
def operand_format_wide(word: Int) -> Bool:
    """Whether a fit in the format is binary64 throughout: its masters, its optimizer's state, its loss and its answers
    are 64-bit words (the fitted blocks of such a state are float64). The accumulation of its forward kind says so."""
    return operand_kind_sum(operand_format(word).forward) == OPERAND_SUM_F64


def operand_format_name(word: Int) -> String:
    """The public spelling of a format (core/schema/mlp.json `operand_format`): refusals only."""
    return String(operand_format(word).spelling)


def operand_format_refusal() -> String:
    """The refusal of a word that is no format: the schema's own text for a spelling it does not know, with every
    spelling of the table in the rows' order. The refusal path only."""
    var text = String("ValueError: operand_format must be one of [")
    for word in range(OPERAND_FORMAT_LAST + 1):  # small-loop(the formats, on a refusal)
        if word > 0:
            text += ", "
        text += "'" + operand_format_name(word) + "'"
    return text + "]"
