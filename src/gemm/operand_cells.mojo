# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""REDUCED OPERANDS OF A MATRIX PRODUCT, FP8 AND EVERY OTHER FORMAT: the one body (lane w950, 2026-12-26, FP8; lane w970,
2026-12-27, the others; docs/plans/OPEN_WORK_0.9.2.md section E1c). The host column (gemm/host/operand_host.mojo) and the
device kernels (gemm/operand_device.mojo) inline these functions, so their bits agree by construction. A leaf: it imports
the element cells (gemm/mx_cells.mojo), the shared accumulations (gemm/fold_cell.mojo: the float32 fold of
linalg.matmul_bf16, the exact sum of linalg.matmul_int8 and matmul_int15), the low-bit profiles' seams and no GPU module.
A name that begins with `fp8_` serves FP8's own product (linalg.matmul_fp8: its request's check) and nothing else;
`operand_convert_check` was `fp8_convert_check` while to_fp8 and from_fp8 were alone; what serves every kind is named `operand_*` (lane w972, 2026-12-27: `operand_bytes`,
`operand_strides`, `operand_scaled_load`, `operand_fold_cell`, `operand_largest` were `fp8_operand_bytes`, `fp8_strides`,
`fp8_load`, `fp8_cell`, `fp8_largest`; `operand_scale_byte` and `operand_element_code`, the elements' rule under
`operand_scale` and `operand_pack_word`, were `fp8_scale` and `fp8_pack_word`).
THE FACTS OF A KIND (the width of a code, integer or not, the accumulation, the scale word, the exact bound) are its row
of core/operand_kinds.mojo, the one table; the predicates below read it.

UNTANGLED. The table mojolearn.fp8.functions.v1 (gemm/operand_fn_entry.mojo) is a library unit of its own
(capi/split/unit_operands.mojo) and the multi-layer perceptron's reduced-format tables are another
(capi/split/unit_operandsnn.mojo): the float32 product's kernels, tables and entries import nothing of this file, so an
edit here rebuilds those two units and no unit of the float32 product or of the float32 models.

THE DEFINITION, once. An FP8 operand is an array of uint8 element codes in ONE element format, MX_E4M3 or MX_E5M2
exactly as gemm/mx_cells.mojo defines them, with ONE scale byte for the whole tensor: s = 0 .. 254 stands for 2^(s - 127),
255 for NaN (the scale type E8M0 of the block-scaled formats, the tensor being its one block). The value of an element is
`mx_unpack_value[ELEMENT](code, s)`: the block-scaled conversions' own decode, the only one. It is exact: every finite
value is a float32 (at most four significant bits, none below 2^-143), one of 2^128 or more is the infinity of its sign,
an element's NaN or infinity stays one, and the NaN is 0x7FC00000. No vendor's hardware FP8 encoding is read and no
hardware FP8 instruction is used.

WHY ONE SCALE A TENSOR, and not one a block of 32 along the last axis or one a row. A product reads an operand along its
rows or down its columns (the three operations of the float32 profile: OP_NN, OP_NT, OP_TN). With one scale a tensor a
transposed operand is the same codes and the same scale, read with other strides: nothing is copied, nothing is packed
again, and the scale is one word a thread reads once, never an array. A scale a block or a row is an array, and read
down a column it changes at every step: one more load a step, for the layers that need the transposed product (a layer's
input gradient and weight gradient, ~/mojolearn-evidence/w950/PHASE2_INTERFACE.md).

THE PRODUCT. C = op(A) . op(B) with A and B each an FP8 operand or float32 (FP8_F32), C float32. Each element is decoded
at its load, in registers; there is no float32 image of an operand. The accumulation is the float32 profile's
(mojolearn.identical.gemm.fp32.v1, gemm/IDENTICAL_FP32_CONTRACT.md), statement for statement
gemm/checks/gemm_identical.mojo `_flat_cell_body`: the k steps cut into the leaves of `contract_partition(k)`; in a leaf
p ascending from +0.0, one `rtf_mul_add` a step on the two flushed operands; the leaf partials folded by the fixed
balanced tree (`_fold_push`, `_fold_drain`); the cell flushed. So

    product_fp8(A8, B8) == product_f32(decode(A8), decode(B8))      bit for bit, on every column,

and that equality is the contract (checks/native_tests/fp8_gemm_check.mojo, fp8_gemm_gpu.mojo).

THE SCALE IS APPLIED TO EVERY ELEMENT, inside the decode, never to a sum: 2^s (a . b) rounds as a . b does only while no
operand, step or partial is subnormal or overflows, and the float32 profile flushes a subnormal operand to zero (seam 5a,
5b), which a factored scale would not see.

WHAT IS SHARED WITH THE float32 PRODUCT, and what is not. Shared, one body: the fold (`_fold_push`, `_fold_drain`), the
leaf rule (`contract_partition`, `_leaf_bounds`, `_leaf_at_block`), the step (`rtf_mul_add`) and the flush (`ftz`). The
leaf loop over them stands once for every widened operand, linalg.matmul_bf16's included (gemm/fold_cell.mojo
`fold_cell`), and once more in `_flat_cell_body`, which loads its operands through float32 pointers: giving it a second
kind of load would be an edit of the float32 kernel's code. An operand's pointer
has its own storage type (uint8 codes, uint32 words of float32 numbers): none is recast. The operand strides
(`operand_strides`) restate `gemm_operand_strides`, which lives in that same GPU module; the check compares the two.

PACKING A TENSOR (`operand_largest`, `operand_scale`, `operand_pack_word`): the block-scaled conversions' rule with the tensor as its
one block. The scale is `mx_scale_byte` of the tensor's largest finite magnitude (an infinity counts as float32's largest
finite value, a NaN as nothing); each element is `mx_pack_value`. A maximum is exact and has no order, so the tensor's
largest magnitude does not depend on how it is cut into runs.

THE OTHER OPERAND FORMATS (lane w970, 2026-12-27): the same cell and the same pack with another load. An operand KIND is
a compile-time parameter of every function below, so each format is its own instantiation and the 8-bit ones are the
statements they were. Every format is OUR numerical definition: operands rounded by a stated rule, widened exactly, then
one fixed accumulation; no vendor's reduced-precision matrix hardware and no hardware conversion is used, which is why
the bits are the same on every column.

  kind            codes                       the rounding to a code                        scale of a tensor
  MX_E4M3 (0)     uint8                       nearest, ties to even, saturating             one byte: 2^(s - 127)
  MX_E5M2 (1)     uint8                       the same                                      the same
  MX_E2M1 (2)     4 bits, two a byte, the     the same                                      the same; a NaN in the tensor makes
                  first in the low four                                                     the scale NaN (the element has none)
  FP8_F32 (3)     the float32 words           none                                          none
  MX_F16 (4)      uint16, IEEE binary16       the same (IEEE's overflow to the infinity     the same, never below byte 2
                                              with saturate False)
  OPERAND_BF16 (5) uint16, the top half of    nearest, ties to even, on the 16 bits         none: it has float32's range
                  a float32                   dropped (`f32_to_bf16_bits_rne`, the one
                                              rule of linalg.to_bf16)
  OPERAND_I8 (6)  int8, -127 .. 127           `quantize_int8_value` (contract L-4 of        one exponent e, the value q 2^e:
                                              gemm/IDENTICAL_LOWBIT_CONTRACT.md)            `int8_row_exponent` of the tensor's
                                                                                            largest magnitude (L-3), the tensor
                                                                                            its one row
  OPERAND_I15 (7) int16, -16383 .. 16383      `quantize_int15_value` (clause W-2)           `int15_row_exponent` (W-1), the same
  OPERAND_I4 (9)  4 bits, two a byte, the     `quantize_int8_value[7]`: int8's rounding     one exponent e: floor(log2) of the
                  first in the low four:      with the clamp 7                              largest magnitude, less 2, so the
                  -7 .. 7, two's complement                                                 largest code lies in 4 .. 7

THE RANGE OF INT4 is symmetric, -7 .. 7, for int8's reason: minus a code is a code, so negating a tensor negates its codes.
The sixteenth bit pattern, -8, is written by no pack; in codes a caller made it is read as -8, and the bound of an exact
sum counts it (64 * 33554430 < 2^31).

ROWS OF INTEGER CODES (linalg.quantize_int4, dequantize_int4 and matmul_int4). The exponent's group is then a row, as in
linalg.quantize_int8: each row is packed as a tensor of its own (the same scan, exponent and codes), begins on a byte, and an
odd row leaves the high four bits of its last byte 0. In the product of rows by rows a step is therefore a whole byte of each
side, two products (`PairedStep`), and the 0 past an odd row adds nothing. With `ROWS` False a tensor has one exponent and any
strides, and a step is one 4-bit code of each side (`PackedStep`): the perceptron's layer products.

ROWS OF BLOCKS (linalg.matmul_mxfp8 and matmul_mxfp4): the operands are gemm/mx_cells.mojo's block-scaled tensors, codes and
scale bytes as linalg.to_mxfp8 and to_mxfp4 answer them, one scale every 32 elements of a row. A block belongs to a row, so
the product is rows by rows, C = A . B^T, as the integer rows' is: both operands' blocks then lie along the sum and end at the
same steps. The cell is THE PRODUCT's above with a scale that changes every 32 steps (`operand_block_cell`): each element is
decoded at its block's scale, exactly, and flushed; the k steps, the leaves of 128 and the tree are the float32 profile's, so

    product_mx(A, B) == product_f32(from_mx(A), from_mx(B)^T)      bit for bit, on every column.

The two scales of a step are applied to its two elements and never to a block's sum, for THE SCALE IS APPLIED TO EVERY
ELEMENT's reason. A NaN scale makes every element of its block NaN. A row of 4-bit elements is multiplied as its whole
bytes: past an odd count stands the element 0, at the block's scale, on both sides.

ONE ARRAY, ONE SCALE, 4-BIT CODES (linalg.to_fp4, from_fp4). The scale is the array's; the codes of each row of the last axis
begin on a byte, as the block conversions lay them out, so an array keeps its shape but for its last extent. (Inside the
library a tensor of 4-bit codes is one run without such an end: matmul_fp4 and the perceptron read it with any strides.)

THE ACCUMULATION. Kinds 0 .. 5: float32, `operand_fold_cell` above: the float32 profile's leaves and tree. Kinds 6, 7 and 9:
EXACT integers, `operand_int_cell`: the int8 products in Int32 (k steps of at most 127 * 127 = 16129 stay below 2^31 for
k up to INT8_MAX_K = 131072: 2114060288; a longer product is refused), the int4 products in Int32 too (k up to 33554430),
the int15 products in Int64 (INT15_MAX_K = 65536, the int15 profile's bound); an exact sum has no order, so no fold is
stated. Int64 additions are what the int15 flat plan of linalg.matmul_int15 asks of every GPU, Apple's included (gemm/checks/gemm_int15.mojo). Float32 enters once, at the
rescale: the profile's own seam (`dequant_int8_pinned`, `dequant_int15_pinned`) of the sum at the exponent e_a + e_b.

int8 IS ONE DEFINITION with linalg.matmul_int8 (the profile int8i32.v1, and int15 with linalg.matmul_int15's): a code q
stands for q 2^e, e from the largest magnitude of the group of elements that shares it, the same rounding, the same sum
(gemm/fold_cell.mojo `int_sum`) and the same rescale at e_a + e_b. What differs is the GROUP: a row there (one exponent
for each row of `quantize_int8`'s answer), the whole tensor here, which is that rule with the tensor as its one row.

WHY ONE EXPONENT A TENSOR HERE: the reason of WHY ONE SCALE A TENSOR above. A row's exponent belongs to one orientation
of the operand; a layer's backward reads the same tensor transposed, where the rows' exponents would differ along the sum
and the sum would no longer be one integer.
A power of two keeps `q 2^e` exact, and one a tensor makes all three products of a layer integer sums.

THE ENDS OF THE INTEGER FORMATS, which a gradient can reach. A tensor that holds a NaN has the exponent word
OPERAND_EXPONENT_NAN and every cell it enters is NaN: an integer has no NaN code, and one read as 0 would turn a diverged
weight into a number. (A caller of linalg.quantize_int8 meets the profile's own rule: a NaN is the code 0.) The int15
profile's seams stop at the ends of 2^e as a float32 (its contract, W-2 and W-7: below 2^-126 the product is 0, above
2^127 a zero is a NaN, and a tensor whose largest magnitude is below 2^-114 has no scale); a training product goes on
there exactly, as the int8 seams do (`operand_int15_code`, `operand_int15_rescale`): in range they are the profile's.

THE bfloat16 PRODUCT IS THE PROFILE mojolearn.identical.gemm.bf16f32.v1 (gemm/IDENTICAL_LOWBIT_CONTRACT.md), and on a
device it is linalg.matmul_bf16's own kernel (gemm/bf16_kernel.mojo); the host's cell is the same `fold_cell`."""
# PROVENANCE: ~/mojolearn-evidence/w950/PROVENANCE.md. The element formats and the scale type are those gemm/mx_cells.mojo
# took from the "OCP Microscaling Formats (MX) Specification", Version 1.0 (sections 5.1, 5.3.1, 5.4.1, 6.3), through that
# file's functions; nothing of it is restated here. The public ONNX page "Float stored in 8 bits" (ONNX 1.25.0
# documentation, https://onnx.ai/onnx/technical/float8.html, read 2026-12-26) was read for names only: ours are the forms
# it calls E4M3FN (bias 7, no infinity, the NaN S.1111.111, a negative zero) and E5M2 (bias 15, infinities, NaNs); its
# FNUZ forms (bias 8 and 16, one zero, one NaN pattern) are not these. No MAX source, MAX documentation or other
# MAX-licensed material was read.
from std.memory import bitcast

from checks.numerics import f32_to_bf16_bits_rne, ftz, identical_mul, int8_row_exponent, pow2_f32
from checks.numerics_int15 import dequant_int15_pinned, int15_row_exponent, quantize_int15_value
from core.operand_kinds import (
    OPERAND_KIND_BF16, OPERAND_KIND_F32, OPERAND_KIND_I15, OPERAND_KIND_I4, OPERAND_KIND_I8, OPERAND_SCALE_BYTE,
    OPERAND_SCALE_NONE, OPERAND_SUM_F32, operand_kind_bits, operand_kind_bound, operand_kind_integer, operand_kind_scale,
    operand_kind_sum,
)
from gemm.contract import INT15_MAX_K, INT8_MAX_K, OP_NN, OP_NT, OP_TN
from core.step_words import StepWords
from gemm.fold_cell import FoldLoad, FoldScale, IntStep, WordLoad, fold_cell, fold_cell_scaled, int_sum
from gemm.int8_seams import dequant_int8_pinned, quantize_int8_value
from gemm.mx_cells import (
    MX_BLOCK, MX_E2M1, MX_E4M3, MX_E5M2, MX_F16, MX_MAX_COUNT, mx_least_scale_byte, mx_limit, mx_pack_value, mx_scale_byte,
    mx_unpack_value,
)

#: an operand that is float32 words (the other kinds are MX_E4M3 = 0 and MX_E5M2 = 1); the numbers are
#: core/operand_kinds.mojo's (lane w972: one definition)
comptime FP8_F32 = OPERAND_KIND_F32
#: the scale byte of 2^0, the default of a call
comptime FP8_SCALE_ONE = 127
#: the kinds beside gemm/mx_cells.mojo's elements and FP8_F32 (module note, THE OTHER OPERAND FORMATS)
comptime OPERAND_BF16 = OPERAND_KIND_BF16
comptime OPERAND_I8 = OPERAND_KIND_I8
comptime OPERAND_I15 = OPERAND_KIND_I15
#: the largest magnitude of a 4-bit code, and what its exponent adds to int8's: the largest code of a tensor lies in 4 .. 7
#: where int8's lies in 64 .. 127, four powers of two lower
comptime _I4_LIMIT = 7
comptime _I4_ABOVE_I8 = 4
comptime OPERAND_I4 = OPERAND_KIND_I4

#: how a tensor's largest magnitude is scanned (`operand_largest`): the 8-bit formats' rule (an infinity counts as float32's
#: largest finite value, a NaN as nothing); the same with a NaN winning (MX_E2M1, which has no NaN code: the answer is
#: then the word 0xFFFFFFFF); the integer formats' absmax (contract L-3: after the flush, an infinity wins), a NaN winning
#: over all with that same word (the integer formats have no NaN code either)
comptime OPERAND_SCAN_FINITE = 0
comptime OPERAND_SCAN_NAN = 1
comptime OPERAND_SCAN_ABSMAX = 2
#: the exponent word of an integer tensor that holds a NaN (no tensor of numbers has it: an exponent lies in -139 .. 122)
comptime OPERAND_EXPONENT_NAN = UInt32(0x7FFFFFFF)

comptime _FP8_MAGNITUDE = UInt32(0x7FFFFFFF)
comptime _FP8_INFINITY = UInt32(0x7F800000)
comptime _FP8_LARGEST = UInt32(0x7F7FFFFF)
comptime _FP8_SMALLEST_NORMAL = UInt32(0x00800000)
comptime _FP8_ANY_NAN = UInt32(0xFFFFFFFF)
comptime _FP8_NAN = UInt32(0x7FC00000)


@always_inline
def operand_bytes(kind: Int, count: Int) -> Int:
    """The bytes of an operand of `count` elements: one a code, four a float32 word; two a 16-bit code, and one for two
    4-bit codes: the bits of the kind's code (core/operand_kinds.mojo), whole bytes."""
    return (count * operand_kind_bits(kind) + 7) // 8


@always_inline
def operand_code_count(kind: Int, count: Int) -> Int:
    """The storage elements of the codes of `count` elements of a packed kind: one each, and one byte for two 4-bit
    codes."""
    return (count + 1) // 2 if operand_kind_bits(kind) == 4 else count


@always_inline
def operand_is_integer(kind: Int) -> Bool:
    """Whether the kind's codes are integers with an exponent (exact integer accumulation), not floating elements: its
    row's (core/operand_kinds.mojo)."""
    return operand_kind_integer(kind)


@always_inline
def operand_has_scale(kind: Int) -> Bool:
    """Whether a tensor of the kind has a scale word (a scale byte, or an integer format's exponent): its row's."""
    return operand_kind_scale(kind) != OPERAND_SCALE_NONE


@always_inline
def operand_scan(kind: Int) -> Int:
    """The scan of the kind's tensors (OPERAND_SCAN_*)."""
    if operand_kind_integer(kind):
        return OPERAND_SCAN_ABSMAX
    return OPERAND_SCAN_NAN if kind == MX_E2M1 else OPERAND_SCAN_FINITE


@always_inline
def operand_is_element(kind: Int) -> Bool:
    """Whether the kind is a floating element of gemm/mx_cells.mojo read with one scale byte a tensor (E4M3, E5M2,
    E2M1, binary16, and any element that file is given later): a float32 accumulation and a scale byte, its row says."""
    return operand_kind_sum(kind) == OPERAND_SUM_F32 and operand_kind_scale(kind) == OPERAND_SCALE_BYTE


@always_inline
def operand_limit(kind: Int, saturate: Bool) -> Int:
    """The pack's `limit` word of the kind: gemm/mx_cells.mojo `mx_limit`'s for an element, 0 (not read) otherwise."""
    if not operand_is_element(kind):
        return 0
    return mx_limit(kind, saturate)


@always_inline
def operand_max_k(kind: Int) -> Int:
    """The longest sum of an integer kind's products: its profile's bound (module note, THE ACCUMULATION), its row's
    (core/operand_kinds.mojo states the number a row; gemm/contract.mojo owns the profiles' two, compared here)."""
    comptime assert operand_kind_bound(OPERAND_I8) == INT8_MAX_K, "int8's exact bound is the profile's INT8_MAX_K"
    comptime assert operand_kind_bound(OPERAND_I15) == INT15_MAX_K, "int15's exact bound is the profile's INT15_MAX_K"
    return operand_kind_bound(kind)


@always_inline
def operand_strides(op: Int, m: Int, n: Int, k: Int) -> Tuple[Int, Int, Int, Int]:
    """`(a_si, a_sp, b_sp, b_sj)` of the float32 contract's section 3: A_eff[i, p] = a[i * a_si + p * a_sp] and
    B_eff[p, j] = b[p * b_sp + j * b_sj] (gemm/checks/gemm_identical.mojo `gemm_operand_strides`, the same four cases)."""
    var a_si = k
    var a_sp = 1
    if op == OP_TN:
        a_si = 1
        a_sp = m
    var b_sp = n
    var b_sj = 1
    if op == OP_NT:
        b_sp = 1
        b_sj = k
    return (a_si, a_sp, b_sp, b_sj)


@always_inline
def operand_scaled_load[o: MutOrigin, T: DType, //, KIND: Int](
    operand: MutPointer[Scalar[T], o], index: Int, scale: UInt32
) -> Float32:
    """Element `index` of an operand of scaled codes as the float32 product reads one: decoded (`mx_unpack_value`, exact),
    then flushed (seams 5a and 5b). `operand` holds one code an element (T uint8, or uint16 for MX_F16), or, KIND MX_E2M1,
    two codes a byte: element `index` in byte `index` // 2, the even one in the low four bits. The pointer has the
    operand's own storage type: no pointer is recast."""
    comptime assert operand_is_element(KIND), "a kind of scaled codes"
    comptime assert (T == DType.uint16) == (operand_kind_bits(KIND) == 16), "16-bit codes are uint16, any other uint8"
    comptime if operand_kind_bits(KIND) == 4:
        var pair = operand.unsafe_load(index >> 1).cast[DType.uint32]()
        return ftz(bitcast[DType.float32](mx_unpack_value[KIND](pair >> UInt32(4 * (index & 1)), scale)))
    else:
        var word = operand.unsafe_load(index).cast[DType.uint32]()
        return ftz(bitcast[DType.float32](mx_unpack_value[KIND](word, scale)))


struct CodeLoad[KIND: Int](FoldLoad):
    """How the shared cell reads an operand of a floating KIND: scaled codes by `operand_scaled_load`; the two kinds without a scale,
    float32 words (T uint32) and bfloat16 codes (T uint16), as every bfloat16 product reads them."""

    @staticmethod
    @always_inline
    def at[o: MutOrigin, T: DType, //](operand: MutPointer[Scalar[T], o], index: Int, scale: UInt32) -> Float32:
        comptime if Self.KIND == FP8_F32 or Self.KIND == OPERAND_BF16:
            comptime assert (T == DType.uint32) == (Self.KIND == FP8_F32), "float32 words are uint32, bfloat16 codes uint16"
            return WordLoad.at(operand, index, scale)
        else:
            return operand_scaled_load[Self.KIND](operand, index, scale)


@always_inline
def operand_fold_cell[oa: MutOrigin, ob: MutOrigin, TA: DType, TB: DType, //, KA: Int, KB: Int](
    a: MutPointer[Scalar[TA], oa],
    b: MutPointer[Scalar[TB], ob],
    a_scale: UInt32,
    b_scale: UInt32,
    a_row: Int,
    a_sp: Int,
    b_col: Int,
    b_sp: Int,
    k: Int,
    leaf: Int,
    leaves: Int,
) -> Float32:
    """C[i, j]: `a_row` = i * a_si, `b_col` = j * b_sj; `leaf`, `leaves`: `contract_partition(k)`. The float32 profile's
    cell (module note; gemm/fold_cell.mojo `fold_cell`), its two loads decoded."""
    return fold_cell[CodeLoad[KA], CodeLoad[KB]](a, b, a_scale, b_scale, a_row, a_sp, b_col, b_sp, k, leaf, leaves, 0)


struct BlockScales[T: DType](FoldScale):
    """The scale bytes of one row of blocks: the word of step p is the byte of block p // MX_BLOCK, read once a block."""
    comptime RUN = MX_BLOCK
    var scales: StepWords[Self.T]

    @always_inline
    def __init__[o: MutOrigin, //](out self, scales: MutPointer[Scalar[Self.T], o]):
        self.scales = StepWords[Self.T](scales)

    @always_inline
    def word(self, p: Int) -> UInt32:
        return self.scales.load(p // MX_BLOCK).cast[DType.uint32]()


@always_inline
def operand_block_cell[
    oa: MutOrigin, ob: MutOrigin, osa: MutOrigin, osb: MutOrigin, TA: DType, TB: DType, TS: DType, //, KA: Int, KB: Int
](
    a: MutPointer[Scalar[TA], oa],
    b: MutPointer[Scalar[TB], ob],
    a_scales: MutPointer[Scalar[TS], osa],
    b_scales: MutPointer[Scalar[TS], osb],
    a_row: Int,
    b_row: Int,
    k: Int,
    leaf: Int,
    leaves: Int,
) -> Float32:
    """C[i, j] of rows by rows of block-scaled codes (module note, ROWS OF BLOCKS): `a_row` and `b_row` are the indexes of the
    two rows' first elements, `a_scales` and `b_scales` the scale bytes of those rows. `operand_fold_cell` with a scale
    that changes every MX_BLOCK steps: the same decode, step and fold."""
    return fold_cell_scaled[CodeLoad[KA], CodeLoad[KB]](
        a, b, BlockScales[TS](a_scales), BlockScales[TS](b_scales), a_row, 1, b_row, 1, k, leaf, leaves, 0
    )


@always_inline
def operand_row_elements(kind: Int, bytes: Int) -> Int:
    """The elements a row of `bytes` code bytes is multiplied as: two a byte for a 4-bit kind (a row of an odd count ends with
    the element 0 of its last byte's high half), else one."""
    return 2 * bytes if operand_kind_bits(kind) == 4 else bytes


@always_inline
def operand_int15_code(x: Float32, e: Int) -> Int16:
    """The int15 code of `x` at the tensor's exponent `e`: the profile's (`quantize_int15_value`, clause W-2), and for
    e below -127, where 2^-e is no float32, the profile's of x 2^64 at e + 64: exact on a normal x, which there is below
    2^-114 (module note, THE ENDS)."""
    if e < -127:
        return quantize_int15_value(identical_mul(ftz(x), pow2_f32(64)), e + 64)
    return quantize_int15_value(x, e)


@always_inline
def operand_int15_rescale(total: Int64, e_sum: Int) -> Float32:
    """The float32 of `total` 2^e_sum, flushed: the profile's (`dequant_int15_pinned`, clauses W-6 and W-7) where 2^e_sum
    is a normal float32. Outside: a zero is zero, above it is the infinity of its sign, below it is scaled in two exact
    steps, as gemm/int8_seams.mojo `dequant_int8_pinned` does (|total| < 2^44, so under 2^-190 it flushes to zero)."""
    if e_sum >= -126 and e_sum <= 127:
        return dequant_int15_pinned(total, e_sum)
    if total == Int64(0):
        return Float32(0.0)
    if e_sum > 127:
        return dequant_int15_pinned(total, 128)
    return ftz(identical_mul(dequant_int15_pinned(total, max(e_sum + 64, -126)), pow2_f32(-64)))


@always_inline
def operand_int4_code(pair: Int32, upper: Int) -> Int32:
    """The signed code in the low (`upper` 0) or the high (1) four bits of a byte: two's complement, -8 .. 7. `pair` is
    the byte with any bits above it."""
    var code = (pair >> Int32(4 * upper)) & Int32(15)
    code = (code ^ Int32(8)) - Int32(8)
    return code


struct PackedStep(IntStep):
    """One 4-bit code of each side: index i is code i of the tensor, in byte i // 2, the even one in the low four bits."""

    @staticmethod
    @always_inline
    def at[oa: MutOrigin, ob: MutOrigin, T: DType, //](
        a: MutPointer[Scalar[T], oa], i: Int, b: MutPointer[Scalar[T], ob], j: Int
    ) -> Int32:
        var x = operand_int4_code(a.unsafe_load(i >> 1).cast[DType.int32](), i & 1)
        var y = operand_int4_code(b.unsafe_load(j >> 1).cast[DType.int32](), j & 1)
        return x * y


struct PairedStep(IntStep):
    """The two 4-bit codes of a byte of each side: index i is byte i, and the step adds both products (at most 128)."""

    @staticmethod
    @always_inline
    def at[oa: MutOrigin, ob: MutOrigin, T: DType, //](
        a: MutPointer[Scalar[T], oa], i: Int, b: MutPointer[Scalar[T], ob], j: Int
    ) -> Int32:
        var x = a.unsafe_load(i).cast[DType.int32]()
        var y = b.unsafe_load(j).cast[DType.int32]()
        var first = operand_int4_code(x, 0) * operand_int4_code(y, 0)
        var second = operand_int4_code(x, 1) * operand_int4_code(y, 1)
        return first + second


@always_inline
def operand_int_cell[oa: MutOrigin, ob: MutOrigin, T: DType, //, KIND: Int, ROWS: Bool = False](
    a: MutPointer[Scalar[T], oa],
    b: MutPointer[Scalar[T], ob],
    a_exponent: UInt32,
    b_exponent: UInt32,
    a_row: Int,
    a_sp: Int,
    b_col: Int,
    b_sp: Int,
    k: Int,
) -> Float32:
    """C[i, j] of two integer operands of one kind (OPERAND_I8: T int8; OPERAND_I15: T int16): the exact sum over p of
    A[a_row + p * a_sp] * B[p * b_sp + b_col], then the profile's rescale at the exponent e_a + e_b, each the Int32 a pack
    left as a word (module note, THE ACCUMULATION). The sum is gemm/fold_cell.mojo `int_sum`, the flat plans' of
    linalg.matmul_int8 and matmul_int15 (the caller holds k within `operand_max_k`). NaN when an operand holds one.
    OPERAND_I4 (T uint8): the indexes count codes; with ROWS both sides are whole rows of packed bytes and `a_row`, `b_col`,
    the strides and `k` count bytes (module note, ROWS OF INTEGER CODES). A kind of one code an element has the same
    indexes either way."""
    comptime assert operand_is_integer(KIND), "operand_int_cell reads integer codes"
    comptime assert (T == DType.uint8) == (KIND == OPERAND_I4), "4-bit codes are pairs in uint8 bytes"
    comptime assert (T == DType.int8) == (KIND == OPERAND_I8), "int8 codes are int8, int15 codes int16"
    comptime assert (T == DType.int16) == (KIND == OPERAND_I15), "int8 codes are int8, int15 codes int16"
    if a_exponent == OPERAND_EXPONENT_NAN or b_exponent == OPERAND_EXPONENT_NAN:
        return bitcast[DType.float32](_FP8_NAN)
    var e_sum = Int(bitcast[DType.int32](a_exponent)) + Int(bitcast[DType.int32](b_exponent))
    comptime if KIND == OPERAND_I15:
        return operand_int15_rescale(int_sum[DType.int64](a, b, a_row, a_sp, b_col, b_sp, k), e_sum)
    else:
        comptime if KIND != OPERAND_I4:
            return dequant_int8_pinned(int_sum[DType.int32](a, b, a_row, a_sp, b_col, b_sp, k), e_sum)
        elif ROWS:
            return dequant_int8_pinned(int_sum[DType.int32, PairedStep](a, b, a_row, a_sp, b_col, b_sp, k), e_sum)
        else:
            return dequant_int8_pinned(int_sum[DType.int32, PackedStep](a, b, a_row, a_sp, b_col, b_sp, k), e_sum)


@always_inline
def operand_int4_value(pair: UInt32, upper: Int, exponent: UInt32) -> Float32:
    """The float32 of the 4-bit code in the low (`upper` 0) or the high four bits of a byte, at its row's exponent word: the
    code times 2^e, flushed (`dequant_int8_pinned`, the rescale of every sum of such codes), NaN for a row that holds one."""
    if exponent == OPERAND_EXPONENT_NAN:
        return bitcast[DType.float32](_FP8_NAN)
    return dequant_int8_pinned(operand_int4_code(pair.cast[DType.int32](), upper), Int(bitcast[DType.int32](exponent)))


@always_inline
def operand_largest[o: MutOrigin, //, SCAN: Int = OPERAND_SCAN_FINITE](
    words: MutPointer[UInt32, o], first: Int, count: Int
) -> UInt32:
    """The largest finite magnitude among the float32 words `first` .. `first + count - 1`, as a word: an infinity counts
    as float32's largest finite value, a NaN as nothing, and 0 says there is none (gemm/mx_cells.mojo `mx_pack_block`'s
    scan of a block). Its answer is such a word itself, so the largest of the answers of runs is the tensor's.
    SCAN (OPERAND_SCAN_*, a compile-time choice; the 8-bit formats' is the default and the statements above):
    OPERAND_SCAN_NAN answers 0xFFFFFFFF when a word is a NaN, and that word read again is a NaN, so the runs' answers
    fold by the same scan; OPERAND_SCAN_ABSMAX is the integer formats' absmax as a word: a subnormal counts as zero (the
    flush), an infinity wins (`quantize_rows_int8`'s scan), and a NaN answers 0xFFFFFFFF as OPERAND_SCAN_NAN's does."""
    var largest = UInt32(0)
    for i in range(first, first + count):
        var magnitude = words.unsafe_load(i) & _FP8_MAGNITUDE
        comptime if SCAN == OPERAND_SCAN_ABSMAX:
            if magnitude > _FP8_INFINITY:
                largest = _FP8_ANY_NAN
            elif magnitude >= _FP8_SMALLEST_NORMAL:
                largest = max(largest, magnitude)
        elif SCAN == OPERAND_SCAN_NAN:
            if magnitude <= _FP8_INFINITY:
                largest = max(largest, min(magnitude, _FP8_LARGEST))
            else:
                largest = _FP8_ANY_NAN
        else:
            if magnitude <= _FP8_INFINITY:
                largest = max(largest, min(magnitude, _FP8_LARGEST))
    return largest


@always_inline
def operand_scale_byte[ELEMENT: Int](largest: UInt32) -> UInt32:
    """The scale byte of a tensor of elements whose largest finite magnitude is the word `largest`: the block rule,
    `mx_scale_byte`, for every element of gemm/mx_cells.mojo (it was `fp8_scale`)."""
    return mx_scale_byte[ELEMENT](largest)


@always_inline
def operand_element_code[ELEMENT: Int](word: UInt32, scale: UInt32, limit: UInt32) -> UInt32:
    """The code of the float32 `word` at the tensor's scale byte: `mx_pack_value` (nearest, ties to even; `limit`:
    gemm/mx_cells.mojo `mx_limit`'s, once a call), for every element of gemm/mx_cells.mojo (it was `fp8_pack_word`)."""
    return mx_pack_value[ELEMENT](word, scale, limit)


@always_inline
def operand_scale[KIND: Int](largest: UInt32) -> UInt32:
    """The scale word of a tensor of kind KIND whose scan (`operand_largest` with `operand_scan(KIND)`) answered `largest`:
    ONE RULE for every scaled floating kind, `operand_scale_byte` (the largest power of two not above the
    largest magnitude, over the element's largest power of two), with two ends of it stated: MX_F16 never below scale
    byte 2 (gemm/mx_cells.mojo `mx_least_scale_byte`), and MX_E2M1's NaN scale 255 for a tensor that holds a NaN. For
    an integer kind the word is its profile's exponent, an Int32 (`int8_row_exponent`, `int15_row_exponent` of the
    absmax), or OPERAND_EXPONENT_NAN for a tensor that holds a NaN. OPERAND_BF16 has no scale: the word is 0 and nothing
    reads it."""
    comptime if operand_is_integer(KIND):
        if largest > _FP8_INFINITY:
            return OPERAND_EXPONENT_NAN
    comptime if KIND == OPERAND_I8:
        return bitcast[DType.uint32](Int32(int8_row_exponent(bitcast[DType.float32](largest))))
    elif KIND == OPERAND_I15:
        return bitcast[DType.uint32](Int32(int15_row_exponent(bitcast[DType.float32](largest))))
    elif KIND == OPERAND_BF16:
        return UInt32(0)
    elif KIND == MX_E2M1:
        if largest > _FP8_INFINITY:
            return UInt32(255)
        return operand_scale_byte[KIND](largest)
    elif KIND == MX_F16:
        return max(operand_scale_byte[KIND](largest), UInt32(mx_least_scale_byte(KIND)))
    elif KIND == OPERAND_I4:
        if largest == 0:  # (a tensor of zeros has the exponent 0, as int8's)
            return UInt32(0)
        return bitcast[DType.uint32](Int32(int8_row_exponent(bitcast[DType.float32](largest)) + _I4_ABOVE_I8))
    else:
        return operand_scale_byte[KIND](largest)


@always_inline
def operand_pack_word[KIND: Int](word: UInt32, scale: UInt32, limit: UInt32) -> UInt32:
    """The code of the float32 `word` in a tensor of kind KIND whose scale word is `scale`, in the low bits of the
    answer (an integer code sign-extended; the store narrows it): `operand_element_code` for every element
    kind, the low-bit profiles' own rounding for the others (module note, the table)."""
    comptime if KIND == OPERAND_I8:
        return quantize_int8_value(bitcast[DType.float32](word), Int(bitcast[DType.int32](scale))).cast[DType.uint32]()
    elif KIND == OPERAND_I4:  # (its low four bits alone: two share a byte)
        var code = quantize_int8_value[_I4_LIMIT](bitcast[DType.float32](word), Int(bitcast[DType.int32](scale)))
        return code.cast[DType.uint32]() & UInt32(15)
    elif KIND == OPERAND_I15:
        return operand_int15_code(bitcast[DType.float32](word), Int(bitcast[DType.int32](scale))).cast[DType.uint32]()
    elif KIND == OPERAND_BF16:
        return f32_to_bf16_bits_rne(bitcast[DType.float32](word)).cast[DType.uint32]()
    else:
        return operand_element_code[KIND](word, scale, limit)


@always_inline
def operand_pack_run[oc: MutOrigin, ox: MutOrigin, T: DType, //, KIND: Int](
    codes: MutPointer[Scalar[T], oc], x: MutPointer[UInt32, ox], first: Int, last: Int, scale: UInt32, limit: UInt32
):
    """Elements `first` .. `last` - 1 of a tensor into their codes: the one loop of both columns' packs. MX_E2M1 and
    OPERAND_I4 write two codes a byte, so their runs start at an even element (a thread or a task owns whole bytes) and
    the last byte of an odd tensor keeps its high four bits 0, as the block conversions leave them. A tensor of either
    that holds a NaN has the codes 0 (its exponent word or its scale byte says NaN)."""
    comptime if operand_kind_bits(KIND) == 4:
        comptime NAN_SCALE = OPERAND_EXPONENT_NAN if operand_is_integer(KIND) else UInt32(255)
        if scale == NAN_SCALE:
            for at in range(first >> 1, (last + 1) >> 1):
                codes.unsafe_store(at, Scalar[T](0))
            return
        for at in range(first >> 1, (last + 1) >> 1):
            var low = operand_pack_word[KIND](x.unsafe_load(2 * at), scale, limit)
            var high = UInt32(0)
            if 2 * at + 1 < last:
                high = operand_pack_word[KIND](x.unsafe_load(2 * at + 1), scale, limit)
            codes.unsafe_store(at, (low | (high << 4)).cast[T]())
    else:
        var s = scale
        comptime if operand_is_integer(KIND):
            if s == OPERAND_EXPONENT_NAN:  # the codes of a tensor that holds a NaN are read by no sum: any exponent does
                s = UInt32(0)
        for i in range(first, last):
            codes.unsafe_store(i, operand_pack_word[KIND](x.unsafe_load(i), s, limit).cast[T]())


def _fp8_kind_check(who: String, name: String, kind: Int, scale: Int) raises:
    if kind != MX_E4M3 and kind != MX_E5M2 and kind != FP8_F32:
        raise Error("RuntimeError: mojolearn fp8 entry: " + who + ": unknown kind " + String(kind) + " of " + name)
    if scale < 0 or scale > 255:
        raise Error("ValueError: " + who + ": the scale of " + name + " is a byte, 0 to 255 (127 stands for 1, 255 for "
                    + "NaN), got " + String(scale))


def operand_product_check(who: String, addresses: List[Int], params: List[Int]) raises:
    """The request of a product of two float32 arrays ROUNDED to one operand format, on both columns: addresses (c, a,
    b), all float32 words; params (m, n, k, op, kind). The kind is MX_E2M1, MX_F16, OPERAND_BF16, OPERAND_I8, OPERAND_I4
    or OPERAND_I15: each operand is packed whole by the format's rule (module note), then multiplied."""
    if len(addresses) != 3 or len(params) != 5:
        raise Error("RuntimeError: mojolearn fp8 entry: " + who + " takes 3 addresses (c, a, b) and the params m, n, k, op, kind")
    var m = params[0]
    var n = params[1]
    var k = params[2]
    var op = params[3]
    var kind = params[4]
    if m <= 0 or n <= 0 or k <= 0:
        raise Error(who + ": m, n and k must all be positive, got m=" + String(m) + " n=" + String(n) + " k=" + String(k))
    if op != OP_NN and op != OP_NT and op != OP_TN:
        raise Error(who + ": op must be 0 (OP_NN), 1 (OP_NT) or 2 (OP_TN), got " + String(op))
    if m > MX_MAX_COUNT // n or m > MX_MAX_COUNT // k or n > MX_MAX_COUNT // k:
        raise Error(who + ": the product and each operand hold at most 2^30 elements, got m=" + String(m) + " n="
                    + String(n) + " k=" + String(k))
    if (kind != MX_E2M1 and kind != MX_F16 and kind != OPERAND_BF16 and kind != OPERAND_I8
            and kind != OPERAND_I15 and kind != OPERAND_I4):
        raise Error("RuntimeError: mojolearn fp8 entry: " + who + ": unknown kind " + String(kind))
    if operand_is_integer(kind) and k > operand_max_k(kind):
        raise Error("ValueError: " + who + ": the contracted extent is " + String(k) + ", and a sum of integer products "
                    + "is exact for at most " + String(operand_max_k(kind)) + " of them")
    if addresses[0] == 0 or addresses[1] == 0 or addresses[2] == 0:
        raise Error("mojolearn: null buffer address")


def operand_rows_check(who: String, addresses: List[Int], params: List[Int], product: Bool, blocks: Bool = False) raises:
    """The requests of rows of codes, on both columns. The product: addresses (c, a, scales of a, b, scales of
    b), params (m, n, the code bytes of a row, the numbers of a row of a, of b): an operand is codes with its scales
    where its last word is 0, and float32 numbers, which the call packs (its scales' address 0), where it is their
    count a row. The scales are the exponents of 4-bit integers, one a row; with `blocks` they are the scale bytes of
    block-scaled elements, and two more params are the elements of a and of b (MX_E4M3 and MX_E5M2 in any pairing, or
    MX_E2M1 on both sides). A conversion (4-bit integers alone): three addresses and params (rows, cols)."""
    if len(addresses) != (5 if product else 3) or len(params) != ((7 if blocks else 5) if product else 2):
        var words = String(" takes 3 addresses and the params rows, cols")
        if product:
            words = String(" takes 5 addresses and the params m, n, bytes, a numbers, b numbers")
        if blocks:
            words += ", a element, b element"
        raise Error("RuntimeError: mojolearn fp8 entry: " + who + words)
    var kind = params[5] if blocks else OPERAND_I4
    if blocks and (kind < MX_E4M3 or kind > MX_E2M1 or params[6] < MX_E4M3 or params[6] > MX_E2M1
                   or (kind == MX_E2M1) != (params[6] == MX_E2M1)):
        raise Error("RuntimeError: mojolearn fp8 entry: " + who + ": unknown elements " + String(kind) + " and "
                    + String(params[6]))
    var rows = params[0]
    var width = operand_row_elements(kind, params[2]) if product else params[1]  # the elements of a row
    if rows <= 0 or params[1] <= 0 or width <= 0:
        raise Error(who + ": the extents must all be positive")
    if rows > MX_MAX_COUNT // width or (product and (rows > MX_MAX_COUNT // params[1] or params[1] > MX_MAX_COUNT // width)):
        raise Error(who + ": a matrix holds at most 2^30 elements")
    if product and operand_is_integer(kind) and width > operand_max_k(kind):
        raise Error("ValueError: " + who + ": a sum of products of 4-bit codes is exact for at most "
                    + String(operand_max_k(kind)) + " of them, and the rows hold " + String(width))
    if product:
        for side in range(2):  # small-loop(the two operands)
            var numbers = params[3 + side]
            if numbers != 0 and operand_code_count(kind, numbers) != params[2]:
                raise Error("RuntimeError: mojolearn fp8 entry: " + who + ": rows of " + String(numbers)
                            + " numbers are not " + String(params[2]) + " code bytes")
    for i in range(len(addresses)):  # small-loop(a request's addresses)
        var packed_here = product and (i == 2 or i == 4) and params[2 + i // 2] != 0
        if addresses[i] == 0 and not packed_here:
            raise Error("mojolearn: null buffer address")


def fp8_gemm_check(who: String, addresses: List[Int], params: List[Int]) raises:
    """The product's request, on both columns: addresses (c, a, b); params (m, n, k, op, the kind of a, the kind of b,
    the scale byte of a, the scale byte of b). A kind is MX_E4M3, MX_E5M2 or FP8_F32, and one operand at least is FP8."""
    if len(addresses) != 3 or len(params) != 8:
        raise Error("RuntimeError: mojolearn fp8 entry: " + who + " takes 3 addresses (c, a, b) and the params m, n, k, op, a kind, b kind, "
                    + "a scale, b scale")
    var m = params[0]
    var n = params[1]
    var k = params[2]
    var op = params[3]
    if m <= 0 or n <= 0 or k <= 0:
        raise Error(who + ": m, n and k must all be positive, got m=" + String(m) + " n=" + String(n) + " k=" + String(k))
    if op != OP_NN and op != OP_NT and op != OP_TN:
        raise Error(who + ": op must be 0 (OP_NN), 1 (OP_NT) or 2 (OP_TN), got " + String(op))
    if m > MX_MAX_COUNT // n or m > MX_MAX_COUNT // k or n > MX_MAX_COUNT // k:
        raise Error(who + ": the product and each operand hold at most 2^30 elements, got m=" + String(m) + " n="
                    + String(n) + " k=" + String(k))
    _fp8_kind_check(who, String("a"), params[4], params[6])
    _fp8_kind_check(who, String("b"), params[5], params[7])
    if params[4] == FP8_F32 and params[5] == FP8_F32:
        raise Error("RuntimeError: mojolearn fp8 entry: " + who + ": two float32 operands are the float32 product's")
    if addresses[0] == 0 or addresses[1] == 0 or addresses[2] == 0:
        raise Error("mojolearn: null buffer address")


def operand_convert_check(who: String, addresses: List[Int], params: List[Int], pack: Bool) raises -> Int:
    """The requests of the two conversions of an array with one scale, on both columns; returns the elements of a row. To
    pack: addresses (codes, scale, x), params (count, element, saturate); the scale byte is written into one uint32 word. To
    unpack: addresses (values, codes), params (count, element, scale). A fourth param is the elements of a row (absent: the
    whole array is one), which 4-bit codes alone read: their rows begin on a byte (module note)."""
    if pack and (len(addresses) != 3 or len(params) < 3 or len(params) > 4):
        raise Error("RuntimeError: mojolearn fp8 entry: " + who + " takes 3 addresses (codes, scale, x) and the params count, element, "
                    + "saturate, and the elements of a row")
    if not pack and (len(addresses) != 2 or len(params) < 3 or len(params) > 4):
        raise Error("RuntimeError: mojolearn fp8 entry: " + who + " takes 2 addresses (values, codes) and the params count, element, "
                    + "scale, and the elements of a row")
    if params[0] <= 0 or params[0] > MX_MAX_COUNT:
        raise Error(who + ": a tensor holds 1 to 2^30 elements, got " + String(params[0]))
    if params[1] != MX_E4M3 and params[1] != MX_E5M2 and params[1] != MX_E2M1 and params[1] != MX_F16:
        raise Error("RuntimeError: mojolearn fp8 entry: " + who + ": unknown element " + String(params[1]))
    if pack and params[1] == MX_E2M1 and params[2] == 0:
        raise Error("RuntimeError: mojolearn fp8 entry: " + who + ": a 4-bit element has no code past its largest and only saturates")
    var least = mx_least_scale_byte(params[1])
    if not pack and (params[2] < least or params[2] > 255):
        raise Error("ValueError: " + who + ": the scale is a byte, " + String(least)
                    + " to 255 (127 stands for 1, 255 for NaN), got " + String(params[2]))
    var cols = params[3] if len(params) == 4 else params[0]
    if cols <= 0 or params[0] % cols != 0:
        raise Error("RuntimeError: mojolearn fp8 entry: " + who + ": rows of " + String(cols) + " elements do not hold "
                    + String(params[0]))
    for i in range(len(addresses)):  # small-loop(a request's two or three addresses)
        if addresses[i] == 0:
            raise Error("mojolearn: null buffer address")
    return cols
