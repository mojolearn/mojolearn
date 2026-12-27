# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FP8 OPERANDS OF A MATRIX PRODUCT: the one body (lane w950, 2026-12-26; docs/plans/OPEN_WORK_0.9.2.md section E1c).
The host column (gemm/host/fp8_host.mojo) and the device kernels (gemm/fp8_device.mojo) inline these functions, so their
bits agree by construction. A leaf: it imports the element cells (gemm/mx_cells.mojo), the float32 product's fold
(gemm/checks/gemm_fold.mojo) and its two seams (checks/numerics.mojo `ftz`, checks/rtf_seam.mojo `rtf_mul_add`), and no
GPU module.

UNTANGLED. The table mojolearn.fp8.functions.v1 (gemm/fp8_fn_entry.mojo) is a library unit of its own (capi/split/unit_fpeight.mojo: unit `fpeight`, a unit name holds letters only):
the float32 product's kernels, tables and entries import nothing of these files, so an edit here rebuilds that unit and
no unit of the float32 product. This file reads the fold, the leaf rule and the two seams, which that product reads too.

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
leaf rule (`contract_partition`, `_leaf_bounds`, `_leaf_at`), the step (`rtf_mul_add`) and the flush (`ftz`). Restated
here: the four statements of the leaf loop, as the bfloat16 product restates them
(gemm/checks/gemm_lowbit.mojo `identical_gemm_bf16w_flat_kernel`), because `_flat_cell_body` loads its operands through
float32 pointers: giving it a second kind of load would be an edit of the float32 kernel's code. An operand's pointer
has its own storage type (uint8 codes, uint32 words of float32 numbers): none is recast. The operand strides
(`fp8_strides`) restate `gemm_operand_strides`, which lives in that same GPU module; the check compares the two.

PACKING A TENSOR (`fp8_largest`, `fp8_scale`, `fp8_pack_word`): the block-scaled conversions' rule with the tensor as its
one block. The scale is `mx_scale_byte` of the tensor's largest finite magnitude (an infinity counts as float32's largest
finite value, a NaN as nothing); each element is `mx_pack_value`. A maximum is exact and has no order, so the tensor's
largest magnitude does not depend on how it is cut into runs."""
# PROVENANCE: ~/mojolearn-evidence/w950/PROVENANCE.md. The element formats and the scale type are those gemm/mx_cells.mojo
# took from the "OCP Microscaling Formats (MX) Specification", Version 1.0 (sections 5.1, 5.3.1, 5.4.1, 6.3), through that
# file's functions; nothing of it is restated here. The public ONNX page "Float stored in 8 bits" (ONNX 1.25.0
# documentation, https://onnx.ai/onnx/technical/float8.html, read 2026-12-26) was read for names only: ours are the forms
# it calls E4M3FN (bias 7, no infinity, the NaN S.1111.111, a negative zero) and E5M2 (bias 15, infinities, NaNs); its
# FNUZ forms (bias 8 and 16, one zero, one NaN pattern) are not these. No MAX source, MAX documentation or other
# MAX-licensed material was read.
from std.memory import bitcast

from checks.numerics import ftz
from checks.rtf_seam import rtf_mul_add
from gemm.checks.gemm_fold import GEMM_FOLD_SLOTS, _fold_drain, _fold_push, _leaf_at, _leaf_bounds
from gemm.contract import OP_NN, OP_NT, OP_TN
from gemm.mx_cells import MX_E4M3, MX_E5M2, MX_MAX_COUNT, mx_pack_value, mx_scale_byte, mx_unpack_value

#: an operand that is float32 words (the other kinds are MX_E4M3 = 0 and MX_E5M2 = 1)
comptime FP8_F32 = 3
#: the scale byte of 2^0, the default of a call
comptime FP8_SCALE_ONE = 127

comptime _FP8_MAGNITUDE = UInt32(0x7FFFFFFF)
comptime _FP8_INFINITY = UInt32(0x7F800000)
comptime _FP8_LARGEST = UInt32(0x7F7FFFFF)


@always_inline
def fp8_operand_bytes(kind: Int, count: Int) -> Int:
    """The bytes of an operand of `count` elements: one a code, four a float32 word."""
    return 4 * count if kind == FP8_F32 else count


@always_inline
def fp8_strides(op: Int, m: Int, n: Int, k: Int) -> Tuple[Int, Int, Int, Int]:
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
def fp8_load[o: MutOrigin, T: DType, //, KIND: Int](
    operand: MutPointer[Scalar[T], o], index: Int, scale: UInt32
) -> Float32:
    """Element `index` of an operand as the float32 product reads one: decoded (`mx_unpack_value`, exact), then flushed
    (seams 5a and 5b). `operand` holds one code byte an element (T uint8), or, KIND FP8_F32, the words of float32 numbers
    (T uint32; `scale` is then not read). The pointer has the operand's own storage type: no pointer is recast."""
    comptime assert (T == DType.uint32) == (KIND == FP8_F32), "an FP8 operand is uint8 codes, a float32 one uint32 words"
    var word = operand.unsafe_load(index).cast[DType.uint32]()
    comptime if KIND == FP8_F32:
        return ftz(bitcast[DType.float32](word))
    else:
        return ftz(bitcast[DType.float32](mx_unpack_value[KIND](word, scale)))


@always_inline
def fp8_cell[oa: MutOrigin, ob: MutOrigin, TA: DType, TB: DType, //, KA: Int, KB: Int](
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
    cell (module note), its two loads decoded."""
    var stack = SIMD[DType.float32, GEMM_FOLD_SLOTS](0.0)
    var occ = 0
    for t in range(leaves):
        var bounds = _leaf_bounds(_leaf_at(t, leaves), leaf, k)
        var acc = Float32(0.0)
        for p in range(bounds[0], bounds[1]):
            acc = rtf_mul_add(
                fp8_load[KA](a, a_row + p * a_sp, a_scale),
                fp8_load[KB](b, p * b_sp + b_col, b_scale),
                acc,
            )
        _ = _fold_push(stack, occ, ftz(acc))
    return ftz(_fold_drain(stack, occ))


@always_inline
def fp8_largest[o: MutOrigin](words: MutPointer[UInt32, o], first: Int, count: Int) -> UInt32:
    """The largest finite magnitude among the float32 words `first` .. `first + count - 1`, as a word: an infinity counts
    as float32's largest finite value, a NaN as nothing, and 0 says there is none (gemm/mx_cells.mojo `mx_pack_block`'s
    scan of a block). Its answer is such a word itself, so the largest of the answers of runs is the tensor's."""
    var largest = UInt32(0)
    for i in range(first, first + count):
        var magnitude = words.unsafe_load(i) & _FP8_MAGNITUDE
        if magnitude <= _FP8_INFINITY:
            largest = max(largest, min(magnitude, _FP8_LARGEST))
    return largest


@always_inline
def fp8_scale[ELEMENT: Int](largest: UInt32) -> UInt32:
    """The scale byte of a tensor whose largest finite magnitude is the word `largest`: the block rule, `mx_scale_byte`."""
    return mx_scale_byte[ELEMENT](largest)


@always_inline
def fp8_pack_word[ELEMENT: Int](word: UInt32, scale: UInt32, limit: UInt32) -> UInt32:
    """The code of the float32 `word` at the tensor's scale byte: `mx_pack_value` (nearest, ties to even; `limit`:
    gemm/mx_cells.mojo `mx_limit`'s, once a call)."""
    return mx_pack_value[ELEMENT](word, scale, limit)


def _fp8_kind_check(who: String, name: String, kind: Int, scale: Int) raises:
    if kind != MX_E4M3 and kind != MX_E5M2 and kind != FP8_F32:
        raise Error("RuntimeError: mojolearn fp8 entry: " + who + ": unknown kind " + String(kind) + " of " + name)
    if scale < 0 or scale > 255:
        raise Error("ValueError: " + who + ": the scale of " + name + " is a byte, 0 to 255 (127 stands for 1, 255 for "
                    + "NaN), got " + String(scale))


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


def fp8_convert_check(who: String, addresses: List[Int], params: List[Int], pack: Bool) raises:
    """The requests of the two conversions, on both columns. To pack: addresses (codes, scale, x), params (count, element,
    saturate); the scale byte is written into one uint32 word. To unpack: addresses (values, codes), params (count, element, scale)."""
    if pack and (len(addresses) != 3 or len(params) != 3):
        raise Error("RuntimeError: mojolearn fp8 entry: " + who + " takes 3 addresses (codes, scale, x) and the params count, element, "
                    + "saturate")
    if not pack and (len(addresses) != 2 or len(params) != 3):
        raise Error("RuntimeError: mojolearn fp8 entry: " + who + " takes 2 addresses (values, codes) and the params count, element, scale")
    if params[0] <= 0 or params[0] > MX_MAX_COUNT:
        raise Error(who + ": a tensor holds 1 to 2^30 elements, got " + String(params[0]))
    if params[1] != MX_E4M3 and params[1] != MX_E5M2:
        raise Error("RuntimeError: mojolearn fp8 entry: " + who + ": unknown element " + String(params[1]))
    if not pack and (params[2] < 0 or params[2] > 255):
        raise Error("ValueError: " + who + ": the scale is a byte, 0 to 255 (127 stands for 1, 255 for NaN), got "
                    + String(params[2]))
    for i in range(len(addresses)):  # small-loop(a request's two or three addresses)
        if addresses[i] == 0:
            raise Error("mojolearn: null buffer address")
