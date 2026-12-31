# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE OPERAND KINDS OF A MATRIX PRODUCT, ONE TABLE (lane w972, 2026-12-27): the number of every kind of operand a product
of this library reads (the element formats of gemm/mx_words.mojo, the kinds of gemm/operand_cells.mojo, the binary64
words of gemm/f64_cells.mojo) and, a row a kind, the FACTS every reader of a kind asks: how wide a code is, whether it is
an integer, how a product of two such operands is accumulated, whether a tensor of them has a scale word, and the
longest sum that is exact. The arithmetic of a kind (its rounding, its decode, its scan) is its cell's, in gemm/; this
file states no arithmetic.

WHY HERE. A format of the multi-layer perceptron names its kinds (core/operand_formats.mojo, the formats' table), and the
member that reads that table compiles no file of gemm/: the numbers and the facts are therefore a leaf of the shared
floor. gemm/mx_words.mojo and gemm/operand_cells.mojo take their numbers from here (one definition of each number), and
gemm/operand_cells.mojo's predicates (`operand_is_integer`, `operand_has_scale`, `operand_max_k`, `operand_bytes`,
`operand_code_count`) read the rows.

A NEW KIND is one number and one row here, and its cell (gemm/mx_cells.mojo for an element with a scale).

A LEAF: no import, no state. Every function is evaluated at compile time where its kind is a compile-time parameter
(every product and every pack of this library), so no caller pays a branch for it."""

#: the kinds (0, 1, 2 and 4 are the element formats gemm/mx_words.mojo names MX_E4M3, MX_E5M2, MX_E2M1 and MX_F16; 3 and
#: 5 .. 7 are gemm/operand_cells.mojo's FP8_F32, OPERAND_BF16, OPERAND_I8, OPERAND_I15)
comptime OPERAND_KIND_E4M3 = 0
comptime OPERAND_KIND_E5M2 = 1
comptime OPERAND_KIND_E2M1 = 2
comptime OPERAND_KIND_F32 = 3
comptime OPERAND_KIND_F16 = 4
comptime OPERAND_KIND_BF16 = 5
comptime OPERAND_KIND_I8 = 6
comptime OPERAND_KIND_I15 = 7
#: IEEE 754 binary64 words (gemm/f64_cells.mojo): no codes, no scale; the product is one chain of fused
#: multiply-adds
comptime OPERAND_KIND_F64 = 8
#: signed 4-bit integer codes, two a byte (gemm/operand_cells.mojo OPERAND_I4)
comptime OPERAND_KIND_I4 = 9

#: how a product of two operands of a kind is accumulated
#: float32, the float32 profile's leaves of 128 steps and balanced tree (gemm/fold_cell.mojo `fold_cell`)
comptime OPERAND_SUM_F32 = 0
#: exact Int32, float32 once at the rescale (gemm/fold_cell.mojo `int_sum`)
comptime OPERAND_SUM_I32 = 1
#: exact Int64, float32 once at the rescale
comptime OPERAND_SUM_I64 = 2
#: one binary64 chain in the order of the contracted index, one fused multiply-add a step (gemm/f64_cells.mojo `f64_cell`)
comptime OPERAND_SUM_F64 = 3

#: what a tensor of a kind carries beside its codes
comptime OPERAND_SCALE_NONE = 0
#: one scale byte s, standing for 2^(s - 127) (the scale type of the block-scaled formats, the tensor its one block)
comptime OPERAND_SCALE_BYTE = 1
#: one exponent e, an Int32: a code q stands for q 2^e
comptime OPERAND_SCALE_EXPONENT = 2


@fieldwise_init
struct OperandKind(ImplicitlyCopyable, Movable):
    """A kind's row. `bits`: the bits of one code (4: two codes a byte; 32 and 64: the words of the numbers themselves);
    `integer`: signed integer codes; `sum`: OPERAND_SUM_*; `scale`: OPERAND_SCALE_*; `bound`: the longest sum of products
    that is exact (0: the accumulation is floating and has no such bound)."""
    var bits: Int
    var integer: Bool
    var sum: Int
    var scale: Int
    var bound: Int


@always_inline
def operand_kind(kind: Int) -> OperandKind:
    """THE TABLE: kind `kind`'s row. A number that is no kind has the row of no code (0 bits)."""
    if kind == OPERAND_KIND_E4M3:
        return OperandKind(8, False, OPERAND_SUM_F32, OPERAND_SCALE_BYTE, 0)
    if kind == OPERAND_KIND_E5M2:
        return OperandKind(8, False, OPERAND_SUM_F32, OPERAND_SCALE_BYTE, 0)
    if kind == OPERAND_KIND_E2M1:
        return OperandKind(4, False, OPERAND_SUM_F32, OPERAND_SCALE_BYTE, 0)
    if kind == OPERAND_KIND_F32:
        return OperandKind(32, False, OPERAND_SUM_F32, OPERAND_SCALE_NONE, 0)
    if kind == OPERAND_KIND_F16:
        return OperandKind(16, False, OPERAND_SUM_F32, OPERAND_SCALE_BYTE, 0)
    if kind == OPERAND_KIND_BF16:
        return OperandKind(16, False, OPERAND_SUM_F32, OPERAND_SCALE_NONE, 0)
    if kind == OPERAND_KIND_I8:
        return OperandKind(8, True, OPERAND_SUM_I32, OPERAND_SCALE_EXPONENT, 131072)
    if kind == OPERAND_KIND_I15:
        return OperandKind(16, True, OPERAND_SUM_I64, OPERAND_SCALE_EXPONENT, 65536)
    if kind == OPERAND_KIND_F64:
        return OperandKind(64, False, OPERAND_SUM_F64, OPERAND_SCALE_NONE, 0)
    if kind == OPERAND_KIND_I4:
        # (64 * 33554430 = 2^31 - 128: a caller's own codes may hold -8, which no pack writes; an even count, for rows of
        # such codes are whole bytes)
        return OperandKind(4, True, OPERAND_SUM_I32, OPERAND_SCALE_EXPONENT, 33554430)
    return OperandKind(0, False, OPERAND_SUM_F32, OPERAND_SCALE_NONE, 0)


@always_inline
def operand_kind_bits(kind: Int) -> Int:
    """The bits of one code of the kind."""
    return operand_kind(kind).bits


@always_inline
def operand_kind_integer(kind: Int) -> Bool:
    """Whether the kind's codes are signed integers with an exponent (an exact integer accumulation)."""
    return operand_kind(kind).integer


@always_inline
def operand_kind_sum(kind: Int) -> Int:
    """The accumulation of a product of two operands of the kind (OPERAND_SUM_*)."""
    return operand_kind(kind).sum


@always_inline
def operand_kind_scale(kind: Int) -> Int:
    """What a tensor of the kind carries beside its codes (OPERAND_SCALE_*)."""
    return operand_kind(kind).scale


@always_inline
def operand_kind_bound(kind: Int) -> Int:
    """The longest exact sum of the kind's products (0: none)."""
    return operand_kind(kind).bound
