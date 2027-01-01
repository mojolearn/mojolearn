# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REDUCED OPERAND FORMATS BESIDE FP8 (lane w970, 2026-12-27): bfloat16, float16, fp4, int8, int15 and int4 in a matrix
product, and these with mxfp8 and mxfp4 in the multi-layer perceptron's layer products (gemm/operand_cells.mojo has each format's rule;
sequence/operand_mlp_step.mojo THE FORMATS, THE SCALING RULE and THE CONTRACT; FP8 is
checks/native_tests/fp8_gemm_check.mojo and fp8_mlp_check.mojo).

  the codes by hand        binary16 at the scale 1: every one of the 65536 codes reads as IEEE's value (the widening
                           gemm/f16_widen.mojo wrote on its own; a NaN is the one quiet NaN), and every code that is no
                           NaN packs back to itself; the E2M1 elements 0, 0.5, 1, 1.5, 2, 3, 4, 6; a tie, a saturation;
                           the integer tensors' one exponent and codes
  the product's contract   product_F(a, b) == the product of the widened operands, bit for bit, for every format and the
                           three orientations, on shapes with an inner extent of 130 (past the float32 profile's leaf of
                           128 steps) and odd element counts: a floating format against the float32 profile's product
                           (gemm/host/linalg_native.mojo `gemm_native`) of operands decoded HERE by another body
                           (bfloat16: the low-bit profile's oracle `narrow_bf16` / `widen_bf16`; binary16: the scale
                           applied to `f16_bits_to_f32`; E2M1: the table of its eight values); an integer format against
                           the low-bit profile's own quantizer (`quantize_rows_int8`, `quantize_rows_int15`, the
                           tensor as its one row), sums added here in 64 bits and the profile's rescale
  bfloat16 is the profile  the bfloat16 product of this file equals `gemm_bf16_both_oracle`, the normative answer of
                           mojolearn.identical.gemm.bf16f32.v1, which linalg.matmul_bf16 answers to
  the layer contract       the step's forward and one batch's gradients, every format, against a chain of those products
                           and the family's own float32 followers (mxfp8 and mxfp4: of the public products of rows,
                           linalg.matmul_mxfp8's and matmul_mxfp4's, over operands transposed HERE; those products
                           against the float32 one are fp8_gemm_check.mojo's)
  a fit by hand            one input 1, one target, one weight and one intercept (the request of fp8_mlp_check.mojo
                           `test_fit_by_hand`): each format's own rounding of the gradient decides the weights
  a subnormal row by hand  an input below float32's normal range is 0 to a fit, gathered (shuffled) or read where it lies
  int4's step by hand      a 2-2-1 network's forward, gradients, parameters after one optimizer step and next forward, a
                           saturated weight among them; the losses of five epochs on a separable set, each below the last
  a scale a block by hand  mxfp8: one step of a 33-2-1 network whose rows hold two blocks 2^20 apart, and whose tensors
                           round differently by rows and by columns; mxfp4: a NaN and the block it takes with it; both:
                           five falling losses
  a device is the host     on a GPU column: the products, the forward, the gradients and a short fit of every format
                           give the host executor's words
  the formats' table       core/operand_formats.mojo's rows and core/operand_kinds.mojo's, written out here by hand (lane
                           w972: the one place a format is added; this is its second copy, on purpose)
  the refusals             an integer format's sum longer than its exact bound, in words

Small fixtures: some hundred thousand scalar steps on the host, some tens of launches a format on a device. No file.
This file holds no kernel; a two-column file names its tests."""
from std.memory import bitcast
from std.testing import TestSuite
from autograd.tape import Tape, Tensor
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require
from checks.numerics import pow2_f32
from checks.numerics_int15 import dequant_int15_pinned
from gemm.contract import OP_NN, OP_NT, OP_TN
from gemm.f16_widen import f16_bits_to_f32, f16_bits_to_f32_bits
from gemm.operand_cells import OPERAND_BF16, OPERAND_I15, OPERAND_I4, OPERAND_I8, operand_rows_check, operand_strides, operand_is_integer
from gemm.host.operand_host import (
    int4_rows_gemm_native, int4_rows_pack_native, int4_rows_unpack_native, mx_rows_gemm_native, operand_pack_host_run,
    operand_product_native,
)
from gemm.host.gemm_int15_oracle import quantize_rows_int15
from gemm.host.gemm_lowbit_oracle import gemm_bf16_both_oracle, narrow_bf16, quantize_rows_int8, widen_bf16
from gemm.host.linalg_native import gemm_native
from gemm.int8_seams import dequant_int8_pinned
from gemm.mx_cells import MX_E2M1, MX_F16, mx_code_bytes, mx_pack_value, mx_unpack_value
from sequence.act_values import ACT_IDENTITY, ACT_SOFTMAX
from sequence.exec import Exec, HostExec
from sequence.exec_device import DeviceExec
from sequence.mlp import EPI_ACT_BWD, EPI_BIAS_ACT, EPI_L2GRAD
from sequence.mlp_fit import MLPNet, MLPStep, MLPStepF32
from core.operand_formats import (
    OPERAND_FORMAT_LAST, OPERAND_UNIT_DOUBLES, OPERAND_UNIT_NONE, OPERAND_UNIT_REDUCED, operand_format_blocks,
    operand_format_forward, operand_format_gradient, operand_format_name, operand_format_refusal, operand_format_unit, operand_format_wide,
)
from core.operand_kinds import (
    OPERAND_KIND_F32, OPERAND_KIND_F64, OPERAND_SCALE_BYTE, OPERAND_SCALE_EXPONENT, OPERAND_SCALE_NONE, OPERAND_SUM_F32,
    OPERAND_SUM_F64, OPERAND_SUM_I32, OPERAND_SUM_I64, operand_kind_bits, operand_kind_bound, operand_kind_integer,
    operand_kind_scale, operand_kind_sum,
)
from gemm.mx_cells import MX_E4M3, MX_E5M2
from sequence.operand_mlp_step import MLPStepOperands

#: the words of the formats this file tests, as the formats' one table has them (core/operand_formats.mojo, lane w972:
#: the product names no format; `test_the_formats_table` below holds each word to its spelling and kinds)
comptime OPERAND_FORMAT_FP8 = 1
comptime OPERAND_FORMAT_BF16 = 2
comptime OPERAND_FORMAT_F16 = 3
comptime OPERAND_FORMAT_FP4 = 4
comptime OPERAND_FORMAT_INT8 = 5
comptime OPERAND_FORMAT_INT15 = 6
comptime OPERAND_FORMAT_F64 = 7
comptime OPERAND_FORMAT_INT4 = 8
comptime OPERAND_FORMAT_MXFP8 = 9
comptime OPERAND_FORMAT_MXFP4 = 10
from sequence.ops import FP, Args, OP_COLSUM_DIV, OP_GEMM_EPI_TAIL, OP_SOFTMAX, dummy_ptr
from sequence.ops_impl import mlp_fit_impl_step


def _next(mut state: UInt32) -> UInt32:
    state = state * 1664525 + 1013904223
    return state ^ (state >> 13)


def _values(count: Int, mut state: UInt32, size: Float32) -> List[Float32]:
    """`count` float32 numbers in [-size, size), every seventh one 0."""
    var v = List[Float32](length=max(count, 1), fill=Float32(0.0))
    for i in range(count):  # small-loop(a fixture)
        var unit = Float32(Int(_next(state) >> 8)) / Float32(8388608.0) - Float32(1.0)
        if i % 7 != 3:
            v[i] = unit * size
    return v^


def _ptr(v: List[Float32]) -> FP:
    return FP(unsafe_from_address=Int(v.unsafe_ptr()))


def _is_nan(x: Float32) -> Bool:
    return (bitcast[DType.uint32](x) & 0x7FFFFFFF) > 0x7F800000


def _same(what: String, got: List[Float32], want: List[Float32]) raises:
    """The same words (two NaNs count as the same: a NaN's sign and payload are the processor's)."""
    require(len(got) == len(want), what + ": " + String(len(got)) + " words against " + String(len(want)))
    for i in range(len(got)):  # small-loop(a fixture's answer)
        require(bitcast[DType.uint32](got[i]) == bitcast[DType.uint32](want[i]) or (_is_nan(got[i]) and _is_nan(want[i])),
                what + ": word " + String(i) + " is " + String(got[i]) + ", expected " + String(want[i]))


# ---- the operands decoded HERE, by another body than the product's load

def _e2m1_table() -> List[Float32]:
    """The eight magnitudes of the E2M1 codes 0 .. 7 (the specification's Table 5), written out."""
    var table: List[Float32] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    return table^


def _scaled(value: Float32, scale: Int) -> Float32:
    """`value` * 2^(scale - 127), exact for the fixtures' scales (two exact power-of-two steps keep 2^(scale - 127)
    itself a float32 where the product is one)."""
    var half = (scale - 127) // 2
    return value * pow2_f32(half) * pow2_f32(scale - 127 - half)


def _decoded[KIND: Int](x: List[Float32], count: Int) raises -> List[Float32]:
    """decode(pack(x)) of a floating kind: the tensor packed by the host column's pack, then read by another body."""
    var out = List[Float32](length=max(count, 1), fill=Float32(0.0))
    comptime if KIND == OPERAND_BF16:
        var wide = widen_bf16(narrow_bf16(x))
        for i in range(count):  # small-loop(a fixture's tensor)
            out[i] = wide[i]
    elif KIND == MX_F16:
        var codes = List[UInt16](length=max(count, 1), fill=UInt16(0))
        var scale = List[UInt32](length=1, fill=UInt32(0))
        operand_pack_host_run[MX_F16, DType.uint16](Int(codes.unsafe_ptr()), Int(scale.unsafe_ptr()), Int(x.unsafe_ptr()),
                                                count, True)
        for i in range(count):  # small-loop(a fixture's tensor)
            out[i] = _scaled(f16_bits_to_f32(codes[i]), Int(scale[0]))
    else:
        var bytes = List[UInt8](length=max((count + 1) // 2, 1), fill=UInt8(0))
        var scale = List[UInt32](length=1, fill=UInt32(0))
        operand_pack_host_run[MX_E2M1, DType.uint8](Int(bytes.unsafe_ptr()), Int(scale.unsafe_ptr()), Int(x.unsafe_ptr()),
                                                count, True)
        var table = _e2m1_table()
        for i in range(count):  # small-loop(a fixture's tensor)
            var code = (Int(bytes[i // 2]) >> (4 * (i % 2))) & 15
            var magnitude = _scaled(table[code & 7], Int(scale[0]))
            out[i] = -magnitude if code >= 8 else magnitude
    _ = len(x)  # read through its address above
    return out^


struct _Int4(Movable):
    """The 4-bit integers of the `count` numbers of `x` from `first`, one group with one exponent, by another body than the
    product's: the exponent found by halving and doubling a power of two in Float64, the nearest integer by its distance."""
    var q: List[Int]
    var e: Int

    def __init__(out self, x: List[Float32], first: Int, count: Int):
        var largest = Float64(0)
        for i in range(first, first + count):  # small-loop(a fixture's group)
            largest = max(largest, abs(Float64(x[i])))
        var e = 0
        var unit = Float64(1)
        while largest > 0 and largest >= 8 * unit:
            unit *= 2
            e += 1
        while largest > 0 and largest < 4 * unit:
            unit *= 0.5
            e -= 1
        self.e = e
        self.q = List[Int](capacity=count)
        for i in range(first, first + count):  # small-loop(a fixture's group)
            var v = abs(Float64(x[i])) / unit  # (exact: a power of two)
            var code = Int(v)
            var over = v - Float64(code)
            if over > 0.5 or (over == 0.5 and code % 2 == 1):
                code += 1
            code = min(code, 7)
            self.q.append(-code if x[i] < 0 else code)


def _int_product[KIND: Int](
    a: List[Float32], b: List[Float32], m: Int, n: Int, k: Int, op: Int
) raises -> List[Float32]:
    """The integer formats' product by the low-bit profile's own quantizer with the tensor as its one row, the sums
    added here in 64 bits, the profile's rescale."""
    var strides = operand_strides(op, m, n, k)
    var out = List[Float32](length=m * n, fill=Float32(0.0))
    comptime if KIND == OPERAND_I8:
        var qa = quantize_rows_int8(a, 1, m * k)
        var qb = quantize_rows_int8(b, 1, n * k)
        for i in range(m):  # small-loop(a fixture's product)
            for j in range(n):
                var total = Int64(0)
                for p in range(k):
                    total += Int64(qa.q[i * strides[0] + p * strides[1]]) * Int64(qb.q[p * strides[2] + j * strides[3]])
                out[i * n + j] = dequant_int8_pinned(Int32(total), Int(qa.e[0]) + Int(qb.e[0]))
    elif KIND == OPERAND_I4:
        var qa = _Int4(a, 0, m * k)
        var qb = _Int4(b, 0, n * k)
        for i in range(m):  # small-loop(a fixture's product)
            for j in range(n):
                var total = 0
                for p in range(k):
                    total += qa.q[i * strides[0] + p * strides[1]] * qb.q[p * strides[2] + j * strides[3]]
                out[i * n + j] = dequant_int8_pinned(Int32(total), qa.e + qb.e)
    else:
        var qa = quantize_rows_int15(a, 1, m * k)
        var qb = quantize_rows_int15(b, 1, n * k)
        for i in range(m):  # small-loop(a fixture's product)
            for j in range(n):
                var total = Int64(0)
                for p in range(k):
                    total += Int64(qa.q[i * strides[0] + p * strides[1]]) * Int64(qb.q[p * strides[2] + j * strides[3]])
                out[i * n + j] = dequant_int15_pinned(total, Int(qa.e[0]) + Int(qb.e[0]))
    return out^


def _chain_product[KIND: Int](
    a: List[Float32], b: List[Float32], m: Int, n: Int, k: Int, op: Int
) raises -> List[Float32]:
    """THE CONTRACT's right side for one product of two tensors of the kind KIND (module note)."""
    comptime if operand_is_integer(KIND):
        return _int_product[KIND](a, b, m, n, k, op)
    else:
        var da = _decoded[KIND](a, m * k)
        var db = _decoded[KIND](b, n * k)
        var out = List[Float32](length=m * n, fill=Float32(0.0))
        _ = gemm_native(Int(out.unsafe_ptr()), Int(da.unsafe_ptr()), Int(db.unsafe_ptr()), [m, n, k, op])
        _ = len(da)  # read through their addresses above
        _ = len(db)
        return out^


def _host_product(kind: Int, a: List[Float32], b: List[Float32], m: Int, n: Int, k: Int, op: Int) raises -> List[Float32]:
    """The host column's product of two float32 arrays rounded to the kind (`operand_product_native`)."""
    var out = List[Float32](length=m * n, fill=Float32(0.0))
    _ = operand_product_native([Int(out.unsafe_ptr()), Int(a.unsafe_ptr()), Int(b.unsafe_ptr())], [m, n, k, op, kind])
    _ = len(a)  # read through their addresses above
    _ = len(b)
    return out^


# ---- the codes by hand

def test_binary16_codes() raises:
    """Every binary16 code at the scale 1 (byte 127) against IEEE's value, and back."""
    for code in range(65536):  # small-loop(the 65536 codes)
        var got = mx_unpack_value[MX_F16](UInt32(code), UInt32(127))
        var want = f16_bits_to_f32_bits(UInt16(code))
        if (code & 0x7FFF) > 0x7C00:
            require(got == UInt32(0x7FC00000), "binary16 NaN code " + String(code) + " reads as " + String(got))
        else:
            require(got == want, "binary16 code " + String(code) + " reads as the word " + String(got) + ", IEEE's is "
                    + String(want))
            var back = mx_pack_value[MX_F16](got, UInt32(127), UInt32(0x7C00))
            require(back == UInt32(code), "the value of binary16 code " + String(code) + " packs to " + String(back))


def test_by_hand() raises:
    """Products whose answers are worked by hand (core/schema/verify_lanes.d/linalg_w970.json has the working of the
    first four; the integer ones are below)."""
    var ones: List[Float32] = [1.0, 1.0]
    var one: List[Float32] = [1.0]
    # binary16: 2049 is a tie between 2048 and 2050, to the even one; 4095.9 rounds past the largest finite number
    var tie: List[Float32] = [2049.0]
    _same("matmul_fp16(2049, 1)", _host_product(MX_F16, tie, one, 1, 1, 1, OP_NN), [Float32(2048.0)])
    var top: List[Float32] = [4095.9]
    _same("matmul_fp16(4095.9, 1)", _host_product(MX_F16, top, one, 1, 1, 1, OP_NN), [Float32(4094.0)])
    # E2M1: 5 is a tie between 4 and 6, to the even code 4; 7 rounds past 6 and becomes it
    var row: List[Float32] = [5.0, 7.0]
    _same("matmul_fp4((5, 7), (1, 1))", _host_product(MX_E2M1, row, ones, 1, 1, 2, OP_NN), [Float32(10.0)])
    var odd: List[Float32] = [1.0, 2.0, 3.0, 4.0, 6.0, 0.5]
    var column: List[Float32] = [1.0, 2.0, 4.0]
    _same("matmul_fp4 of rows of three", _host_product(MX_E2M1, odd, column, 2, 1, 3, OP_NN),
          [Float32(17.0), Float32(18.0)])
    # bfloat16 keeps 8 significant bits: 257 is a tie between 256 and 258, to the even one (256 = 128 * 2); 259 is a tie
    # between 258 and 260, to 260 (130 * 2)
    var wide: List[Float32] = [257.0, 259.0]
    _same("the bfloat16 product of (257, 259) and (1, 1)", _host_product(OPERAND_BF16, wide, ones, 1, 1, 2, OP_NN),
          [Float32(516.0)])
    # int8: the tensor (1.4, 1.5, 0.5, 100) has the largest magnitude 100 in [64, 128): exponent 0, codes 1, 2, 0, 100
    # (1.5 and 0.5 are ties, to the even integers 2 and 0); a column of ones has the exponent -6 and the codes 64. The
    # sum 103 * 64 at the exponent -6 is 103 (the unrounded sum is 103.4)
    var mixed: List[Float32] = [1.4, 1.5, 0.5, 100.0]
    var four: List[Float32] = [1.0, 1.0, 1.0, 1.0]
    _same("the int8 product of (1.4, 1.5, 0.5, 100) and ones", _host_product(OPERAND_I8, mixed, four, 1, 1, 4, OP_NN),
          [Float32(103.0)])
    # int15: the same tensor has the exponent 6 - 13 = -7: the codes 179 (179.2), 192, 64 and 12800, the values
    # 1.3984375, 1.5, 0.5 and 100; ones have the exponent -13 and the codes 8192: 103.3984375, exact
    _same("the int15 product of (1.4, 1.5, 0.5, 100) and ones", _host_product(OPERAND_I15, mixed, four, 1, 1, 4, OP_NN),
          [Float32(103.3984375)])
    # int4: (1.4, 1.5, 0.5, 7.5) has the exponent 0: the codes 1, 2, 0 and 7 (7.5 is a tie, to the even 8, held to 7); ones
    # have the exponent -2 and the codes 4: 10 * 4 / 4 = 10
    var small: List[Float32] = [1.4, 1.5, 0.5, 7.5]
    _same("the int4 product of (1.4, 1.5, 0.5, 7.5) and ones", _host_product(OPERAND_I4, small, four, 1, 1, 4, OP_NN),
          [Float32(10.0)])


def test_rows_of_int4() raises:
    """linalg.quantize_int4, dequantize_int4 and matmul_int4 on the host column against `_Int4` a row at a time: rows of an
    odd count and of 130, magnitudes a power of two apart from row to row, and an operand given as numbers or as codes."""
    var state = UInt32(1319)
    var widths: List[Int] = [1, 5, 33, 130]
    for w in range(len(widths)):  # small-loop(the widths)
        var k = widths[w]
        var bytes = (k + 1) // 2
        var m = 3
        var n = 4
        var a = _values(m * k, state, Float32(3.0))
        var b = _values(n * k, state, Float32(0.75))
        for i in range(k):  # small-loop(a fixture's row)
            a[k + i] = a[k + i] * Float32(16.0)
            b[2 * k + i] = b[2 * k + i] * Float32(0.125)
        var codes = List[UInt8](length=m * bytes, fill=UInt8(255))
        var exponents = List[Int32](length=m, fill=Int32(0))
        _ = int4_rows_pack_native(
            [Int(codes.unsafe_ptr()), Int(exponents.unsafe_ptr()), Int(a.unsafe_ptr())], [m, k])
        var back = List[Float32](length=m * k, fill=Float32(0.0))
        _ = int4_rows_unpack_native(
            [Int(back.unsafe_ptr()), Int(codes.unsafe_ptr()), Int(exponents.unsafe_ptr())], [m, k])
        var want_back = List[Float32](length=m * k, fill=Float32(0.0))
        var want = List[Float32](length=m * n, fill=Float32(0.0))
        for i in range(m):  # small-loop(a fixture's rows)
            var qa = _Int4(a, i * k, k)
            require(Int(exponents[i]) == qa.e, "int4 rows of " + String(k) + ": row " + String(i) + " has the exponent "
                    + String(exponents[i]) + ", expected " + String(qa.e))
            for p in range(k):
                want_back[i * k + p] = Float32(qa.q[p]) * pow2_f32(qa.e)
            for j in range(n):
                var qb = _Int4(b, j * k, k)
                var total = 0
                for p in range(k):
                    total += qa.q[p] * qb.q[p]
                want[i * n + j] = Float32(total) * pow2_f32(qa.e + qb.e)
        _same("int4 rows of " + String(k) + " there and back", back, want_back)
        if k % 2 == 1:
            require(codes[bytes - 1] < 16, "an odd row of int4 codes leaves its last high half 0")
        var by_numbers = List[Float32](length=m * n, fill=Float32(0.0))
        _ = int4_rows_gemm_native(
            [Int(by_numbers.unsafe_ptr()), Int(a.unsafe_ptr()), 0, Int(b.unsafe_ptr()), 0], [m, n, bytes, k, k])
        _same("the int4 product of rows of " + String(k), by_numbers, want)
        var by_codes = List[Float32](length=m * n, fill=Float32(0.0))
        _ = int4_rows_gemm_native(
            [Int(by_codes.unsafe_ptr()), Int(codes.unsafe_ptr()), Int(exponents.unsafe_ptr()), Int(b.unsafe_ptr()), 0],
            [m, n, bytes, 0, k])
        _same("the int4 product of codes by rows of " + String(k), by_codes, want)
        _ = len(a)  # read through their addresses above
        _ = len(b)
        _ = len(codes)
        _ = len(exponents)


# ---- the product's contract

def _contract[KIND: Int](name: String) raises:
    """Three orientations on shapes that cross a leaf (130 steps) and have odd element counts."""
    var state = UInt32(970)
    var a = _values(3 * 130, state, Float32(4.0))
    var b = _values(130 * 5, state, Float32(0.75))
    _same(name + ": a (3, 130) by b (130, 5)", _host_product(KIND, a, b, 3, 5, 130, OP_NN),
          _chain_product[KIND](a, b, 3, 5, 130, OP_NN))
    # a stored (130, 3), read transposed: the weight gradient's orientation
    _same(name + ": a (130, 3) transposed by b (130, 5)", _host_product(KIND, a, b, 3, 5, 130, OP_TN),
          _chain_product[KIND](a, b, 3, 5, 130, OP_TN))
    # b stored (5, 130), read transposed: the gradient below's orientation
    _same(name + ": a (3, 130) by b (5, 130) transposed", _host_product(KIND, a, b, 3, 5, 130, OP_NT),
          _chain_product[KIND](a, b, 3, 5, 130, OP_NT))
    var c = _values(7 * 3, state, Float32(100.0))
    var d = _values(3, state, Float32(1.0e-3))
    _same(name + ": a (7, 3) by b (3, 1)", _host_product(KIND, c, d, 7, 1, 3, OP_NN),
          _chain_product[KIND](c, d, 7, 1, 3, OP_NN))


def test_product_contract() raises:
    _contract[OPERAND_BF16]("bfloat16")
    _contract[MX_F16]("float16")
    _contract[MX_E2M1]("fp4")
    _contract[OPERAND_I8]("int8")
    _contract[OPERAND_I15]("int15")
    _contract[OPERAND_I4]("int4")


def test_bf16_is_the_profile() raises:
    """The bfloat16 product against the normative answer of mojolearn.identical.gemm.bf16f32.v1 on both operands."""
    var state = UInt32(9701)
    var a = _values(3 * 130, state, Float32(4.0))
    var b = _values(130 * 5, state, Float32(0.75))
    _same("the bfloat16 product against gemm_bf16_both_oracle", _host_product(OPERAND_BF16, a, b, 3, 5, 130, OP_NN),
          gemm_bf16_both_oracle(narrow_bf16(a), narrow_bf16(b), OP_NN, 3, 5, 130))
    _same("the bfloat16 product against gemm_bf16_both_oracle, a transposed",
          _host_product(OPERAND_BF16, a, b, 3, 5, 130, OP_TN),
          gemm_bf16_both_oracle(narrow_bf16(a), narrow_bf16(b), OP_TN, 3, 5, 130))


def test_special_values() raises:
    """A NaN in an E2M1 tensor makes its scale, and so every cell it enters, NaN; an integer tensor of zeros is zeros."""
    var nan = bitcast[DType.float32](UInt32(0x7FC00000))
    var poisoned: List[Float32] = [1.0, nan]
    var ones: List[Float32] = [1.0, 1.0]
    var got = _host_product(MX_E2M1, poisoned, ones, 1, 1, 2, OP_NN)
    require(_is_nan(got[0]), "an E2M1 tensor that holds a NaN gives " + String(got[0]) + ", expected a NaN")
    var zeros: List[Float32] = [0.0, 0.0]
    _same("an int8 tensor of zeros", _host_product(OPERAND_I8, zeros, ones, 1, 1, 2, OP_NN), [Float32(0.0)])
    _same("an int15 tensor of zeros", _host_product(OPERAND_I15, zeros, ones, 1, 1, 2, OP_NN), [Float32(0.0)])
    _same("an E2M1 tensor of zeros", _host_product(MX_E2M1, zeros, ones, 1, 1, 2, OP_NN), [Float32(0.0)])
    _same("a binary16 tensor of zeros", _host_product(MX_F16, zeros, ones, 1, 1, 2, OP_NN), [Float32(0.0)])


def _integer_ends(kind: Int, name: String) raises:
    """BY HAND. (1) A NaN in either operand makes the cell NaN (an integer code cannot say it).
    (2) Small: a = (2^-120, 1.5 * 2^-120), b = (1, 1): 2.5 * 2^-120, a normal float32, although no 2^(e_a + e_b) is one.
        int8: e_a = -120 - 6 = -126, the codes 64 and 96; e_b = -6, the codes 64: 160 * 64 * 2^-132 = 10240 * 2^-132 =
        1.25 * 2^13 * 2^-132 = 2.5 * 2^-120.
        int15: e_a = -133 (2^133 is no float32: the code is taken in two steps), the codes 8192 and 12288; e_b = -13, the
        codes 8192: 20480 * 8192 * 2^-146 = 1.25 * 2^27 * 2^-146 = 2.5 * 2^-120.
    (3) Large: a = (2^100, 0) as a column, b = (2^100): 2^200 is the infinity and the zero stays zero (e_a + e_b is 188 or
        174, past the largest power of two a float32 holds)."""
    var nan = bitcast[DType.float32](UInt32(0x7FC00000))
    var poisoned: List[Float32] = [1.0, nan]
    var ones: List[Float32] = [1.0, 1.0]
    var left = _host_product(kind, poisoned, ones, 1, 1, 2, OP_NN)
    var right = _host_product(kind, ones, poisoned, 1, 1, 2, OP_NN)
    require(_is_nan(left[0]) and _is_nan(right[0]), name + ": a tensor that holds a NaN gives " + String(left[0]) + " and "
            + String(right[0]) + ", expected two NaNs")
    var small: List[Float32] = [pow2_f32(-120), Float32(1.5) * pow2_f32(-120)]
    _same(name + ": (2^-120, 1.5 * 2^-120) by (1, 1)", _host_product(kind, small, ones, 1, 1, 2, OP_NN),
          [Float32(2.5) * pow2_f32(-120)])
    var large: List[Float32] = [pow2_f32(100), 0.0]
    var one: List[Float32] = [pow2_f32(100)]
    _same(name + ": (2^100, 0) by 2^100", _host_product(kind, large, one, 2, 1, 1, OP_NN), [pow2_f32(128), Float32(0.0)])


def test_the_ends_of_the_integer_formats() raises:
    _integer_ends(OPERAND_I8, "int8")
    _integer_ends(OPERAND_I15, "int15")
    # (int4, by the same hand: e_a = -122 and the codes 4 and 6, e_b = -2 and the codes 4: 40 * 2^-124 = 2.5 * 2^-120)
    _integer_ends(OPERAND_I4, "int4")


# ---- the layer contract: the step against a chain of those products and the family's float32 followers

def _net(which: Int) -> MLPNet:
    """Two networks: an inner extent of 130 with a softmax output, and a relu net with an identity output."""
    if which == 0:
        var wide: List[Int] = [130, 5, 3]
        return MLPNet(wide^, 2, ACT_SOFTMAX)
    var relu: List[Int] = [3, 4, 2]
    return MLPNet(relu^, 3, ACT_IDENTITY)


def _rows(which: Int) -> Int:
    return 131 if which == 0 else 2


def _step_forward[E: Exec, //, FORMAT: Int](
    mut ex: E, net: MLPNet, x: List[Float32], p: List[Float32], B: Int
) raises -> List[Float32]:
    """The step's forward of B rows: the layers' outputs acts[1 .. L], one after the other."""
    var L = net.n_layers()
    var acts = List[FP]()
    var dx = ex.alloc(B * net.sizes[0])
    ex.upload(dx, _ptr(x), B * net.sizes[0])
    acts.append(dx)
    var total = 0
    for j in range(L):  # driver-loop: over layers
        acts.append(ex.alloc(B * net.sizes[j + 1]))
        total += B * net.sizes[j + 1]
    var dp = ex.alloc(net.n_params())
    ex.upload(dp, _ptr(p), net.n_params())
    var step = MLPStepOperands[FORMAT]()
    step.forward(ex, net, dp, acts, B)
    ex.sync()
    var got = List[Float32](length=total, fill=Float32(0.0))
    var at = 0
    for j in range(L):  # driver-loop: over layers
        ex.download(_ptr(got) + at, acts[j + 1], B * net.sizes[j + 1])
        at += B * net.sizes[j + 1]
    _ = len(x)  # read through their addresses above
    _ = len(p)
    return got^


def _step_gradients[E: Exec, //, FORMAT: Int](
    mut ex: E, net: MLPNet, x: List[Float32], p: List[Float32], delta: List[Float32], B: Int, alpha: Float32,
) raises -> List[Float32]:
    """One training batch of the step (forward, then backward from `delta`): every parameter's gradient."""
    var L = net.n_layers()
    var count = net.n_params()
    var acts = List[FP]()
    var dx = ex.alloc(B * net.sizes[0])
    ex.upload(dx, _ptr(x), B * net.sizes[0])
    acts.append(dx)
    for j in range(L):  # driver-loop: over layers
        acts.append(ex.alloc(B * net.sizes[j + 1]))
    var dp = ex.alloc(count)
    ex.upload(dp, _ptr(p), count)
    var gr = ex.alloc(count)
    var dd = ex.alloc(B * net.sizes[L])
    ex.upload(dd, _ptr(delta), B * net.sizes[L])
    var step = MLPStepOperands[FORMAT]()
    var tape = Tape()
    var logits = step.train_forward(tape, ex, net, dp, gr, acts, B, alpha)
    step.train_backward(tape, ex, net, logits, dd, dp, gr, acts, B, alpha)
    ex.sync()
    var got = List[Float32](length=count, fill=Float32(0.0))
    ex.download(_ptr(got), gr, count)
    _ = len(x)  # read through their addresses above
    _ = len(p)
    _ = len(delta)
    return got^


def _slice(v: List[Float32], first: Int, count: Int) -> List[Float32]:
    var part = List[Float32](length=max(count, 1), fill=Float32(0.0))
    for i in range(count):  # small-loop(a fixture's tensor)
        part[i] = v[first + i]
    return part^


def _transposed(v: List[Float32], rows: Int, cols: Int) -> List[Float32]:
    """The rows x cols matrix `v` with its rows and columns exchanged."""
    var turned = List[Float32](length=max(rows * cols, 1), fill=Float32(0.0))
    for i in range(rows):  # small-loop(a fixture's tensor)
        for j in range(cols):
            turned[j * rows + i] = v[i * cols + j]
    return turned^


def _layer_product[FORMAT: Int, KA: Int, KB: Int](
    a: List[Float32], b: List[Float32], m: Int, n: Int, k: Int, op: Int
) raises -> List[Float32]:
    """THE CONTRACT's right side for one product of a layer. A format with a scale a block: the public product of rows by
    rows, each operand laid out here with its rows along the k steps."""
    comptime if operand_format_blocks(FORMAT):
        var left = a.copy()
        if op == OP_TN:
            left = _transposed(a, k, m)
        var right = b.copy()
        if op != OP_NT:
            right = _transposed(b, k, n)
        var out = List[Float32](length=m * n, fill=Float32(0.0))
        _ = mx_rows_gemm_native(
            [Int(out.unsafe_ptr()), Int(left.unsafe_ptr()), 0, Int(right.unsafe_ptr()), 0],
            [m, n, mx_code_bytes(KA, k), k, k, KA, KB],
        )
        _ = len(left)  # read through their addresses above
        _ = len(right)
        return out^
    else:
        comptime assert KA == KB, "the other formats of this file have one kind"
        return _chain_product[KA](a, b, m, n, k, op)


def _chain_acts[FORMAT: Int](net: MLPNet, x: List[Float32], p: List[Float32], B: Int) raises -> List[List[Float32]]:
    """[x, a_1, .., a_L]: a_{j+1} = act(product_F(a_j, W_j) + b_j), the product THE CONTRACT's right side, the
    intercept, the activation and the softmax the family's own launches on host words."""
    comptime FWD = operand_format_forward(FORMAT)
    var host = HostExec()
    var L = net.n_layers()
    var acts = List[List[Float32]]()
    acts.append(x.copy())
    for j in range(L):  # driver-loop: over layers
        var fi = net.sizes[j]
        var fo = net.sizes[j + 1]
        var z = _layer_product[FORMAT, FWD, FWD](acts[j], _slice(p, net.w_off(j), fi * fo), B, fo, fi, OP_NN)
        var act = net.out_act if j == L - 1 else net.act
        var a = Args()
        a.p2 = _ptr(z)
        a.p3 = _ptr(p) + net.b_off(j)
        a.i1 = fo
        a.i8 = fo
        a.i9 = EPI_BIAS_ACT
        a.i10 = 0 if act == ACT_SOFTMAX else act
        host.launch[OP_GEMM_EPI_TAIL](a, B * fo)
        if act == ACT_SOFTMAX:
            var s = Args()
            s.p0 = _ptr(z)
            s.p1 = _ptr(z)
            s.i0 = act
            s.i1 = fo
            host.launch[OP_SOFTMAX](s, B)
        acts.append(z^)
    _ = len(p)
    return acts^


def _chain_gradients[FORMAT: Int](
    net: MLPNet, x: List[Float32], p: List[Float32], delta: List[Float32], B: Int, alpha: Float32,
) raises -> List[Float32]:
    """Every parameter's gradient by the chain, the output layer first."""
    comptime FWD = operand_format_forward(FORMAT)
    comptime GRAD = operand_format_gradient(FORMAT)
    var host = HostExec()
    var L = net.n_layers()
    var acts = _chain_acts[FORMAT](net, x, p, B)
    var gr = List[Float32](length=net.n_params(), fill=Float32(0.0))
    var g = delta.copy()
    var j = L - 1
    while j >= 0:  # driver-loop: over layers, the output layer first
        var fi = net.sizes[j]
        var fo = net.sizes[j + 1]
        var weights = _slice(p, net.w_off(j), fi * fo)
        # dW = (A^T . G + alpha W) / B: OP_TN reads the left operand, stored (B, fi), transposed
        var dw = _layer_product[FORMAT, FWD, GRAD](acts[j], g, fi, fo, B, OP_TN)
        for i in range(fi * fo):  # small-loop(a fixture's layer)
            gr[net.w_off(j) + i] = dw[i]
        var w = Args()
        w.p2 = _ptr(gr) + net.w_off(j)
        w.p3 = _ptr(p) + net.w_off(j)
        w.i1 = fo
        w.i8 = fo
        w.i9 = EPI_L2GRAD
        w.f0 = alpha
        w.f1 = Float32(B)
        host.launch[OP_GEMM_EPI_TAIL](w, fi * fo)
        # db = the column sums of the float32 gradient / B
        var c = Args()
        c.p0 = _ptr(g)
        c.p1 = _ptr(gr) + net.b_off(j)
        c.i0 = B
        c.i2 = fo
        c.f0 = Float32(B)
        host.launch[OP_COLSUM_DIV](c, fo)
        if j > 0:
            # the gradient below = (G . W^T) act'(a_j): OP_NT reads the right operand, stored (fi, fo), transposed
            var below = _layer_product[FORMAT, GRAD, FWD](g, weights, B, fi, fo, OP_NT)
            if net.act != ACT_IDENTITY:
                var e = Args()
                e.p2 = _ptr(below)
                e.p3 = _ptr(acts[j])
                e.i1 = fi
                e.i8 = fi
                e.i9 = EPI_ACT_BWD
                e.i10 = net.act
                host.launch[OP_GEMM_EPI_TAIL](e, B * fi)
            g = below^
        j -= 1
    _ = len(p)
    _ = len(acts)
    return gr^


def _flat(acts: List[List[Float32]]) -> List[Float32]:
    var v = List[Float32]()
    for j in range(1, len(acts)):  # driver-loop: over layers
        for i in range(len(acts[j])):  # small-loop(a fixture's layer)
            v.append(acts[j][i])
    return v^


comptime _PART_X = 0
comptime _PART_PARAMS = 1
comptime _PART_DELTA = 2


def _fixture(which: Int, part: Int) -> List[Float32]:
    var net = _net(which)
    var B = _rows(which)
    var state = UInt32(9700 + which)
    var x = _values(B * net.sizes[0], state, Float32(1.0))
    if part == _PART_X:
        return x^
    var p = _values(net.n_params(), state, Float32(0.5))
    if part == _PART_PARAMS:
        return p^
    return _values(B * net.sizes[net.n_layers()], state, Float32(0.25))


def _layer_contract[FORMAT: Int]() raises:
    for which in range(2):  # driver-loop: over the networks
        var net = _net(which)
        var B = _rows(which)
        var alpha = Float32(0.125)
        var x = _fixture(which, _PART_X)
        var p = _fixture(which, _PART_PARAMS)
        var delta = _fixture(which, _PART_DELTA)
        var host = HostExec()
        var label = operand_format_name(FORMAT) + ", network " + String(which)
        _same(label + ", the forward against the chain of the widened operands' products",
              _step_forward[FORMAT](host, net, x, p, B), _flat(_chain_acts[FORMAT](net, x, p, B)))
        _same(label + ", the gradients against the chain",
              _step_gradients[FORMAT](host, net, x, p, delta, B, alpha),
              _chain_gradients[FORMAT](net, x, p, delta, B, alpha))


def test_layer_contract() raises:
    """THE CONTRACT (1) and the backward of every format, on this binary's host executor."""
    _layer_contract[OPERAND_FORMAT_BF16]()
    _layer_contract[OPERAND_FORMAT_F16]()
    _layer_contract[OPERAND_FORMAT_FP4]()
    _layer_contract[OPERAND_FORMAT_INT8]()
    _layer_contract[OPERAND_FORMAT_INT15]()
    _layer_contract[OPERAND_FORMAT_INT4]()
    _layer_contract[OPERAND_FORMAT_MXFP8]()
    _layer_contract[OPERAND_FORMAT_MXFP4]()


# ---- a fit by hand

@fieldwise_init
struct _Fitted(Movable):
    var params: List[Float32]
    var n_iter: Int


def _fit_one_row[E: Exec, S: MLPStep](mut ex: E, mut step: S, target: Float32, epochs: Int) raises -> _Fitted:
    """A net of one weight 0.5 and one intercept 0.25 (no hidden layer, identity output, squared loss), SGD, constant
    rate 1, momentum 0, alpha 1, the one row x = 1, no shuffling (fp8_mlp_check.mojo `_fit_one_row`'s request)."""
    var x: List[Float32] = [1.0]
    var y: List[Float32] = [target]
    var params: List[Float32] = [0.5, 0.25]
    var curve = List[Float32](length=epochs, fill=Float32(0.0))
    var ip: List[Int] = [1, 1, 1, 0, 0, 0, 1, 0, 0, 1, epochs, 0, 0, 64, 0]
    var fp: List[Float64] = [1.0, 0.9, 0.999, 1e-8, 0.0, 0.5, 1.0, 0.0]
    var addrs: List[Int] = [Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), Int(params.unsafe_ptr()),
                            Int(curve.unsafe_ptr())]
    var n_iter = mlp_fit_impl_step(ex, step, addrs, ip, fp)
    _ = len(x)  # read and written through their addresses above
    _ = len(y)
    _ = len(params)
    _ = len(curve)
    return _Fitted(params^, n_iter)


def _fit_by_hand[E: Exec](mut ex: E) raises:
    """BY HAND, with none of the library's code. x = 1 packs exactly in every format; w = 0.5, b = 0.25; ONE step:
    the prediction is 0.5 + 0.25 = 0.75 (0.5 packs exactly in every format), the gradient g = 0.75 - target, the weight
    gradient dW = (1 * round_F(g) + alpha w) / 1 = round_F(g) + 0.5, so w = 0.5 - round_F(g) - 0.5 = -round_F(g), and the
    intercept's gradient is g itself: b = 0.25 - g = target - 0.5.
      bfloat16 (8 significant bits), target 1380: g = -1379.25 lies in [1024, 2048), last place 8: 1379.25 / 8 = 172.4,
                 round_F = 172 * 8 = 1376: w = 1376, b = 1379.5
      float16 (11 bits), target 1380: last place 1: 1379.25 rounds to 1379: w = 1379, b = 1379.5
      fp4 (the mantissas 1 and 1.5), target 1380: 1379.25 = 1.347 * 2^10 rounds to 1.5 * 2^10 = 1536 (the tie with 1024
                 is at 1280): w = 1536, b = 1379.5
      int8 (the code round(m * 64) at the exponent 4), target 1380: 1379.25 / 16 = 86.2, code 86: w = 1376, b = 1379.5
      int15 (the code at the exponent -3), target 1380: 1379.25 * 8 = 11034, exact: w = 1379.25, b = 1379.5.
      int4 (the code round(m * 4) at the exponent 8), target 1380: 1379.25 / 256 = 5.4, code 5: w = 1280, b = 1379.5.
      int4, a code past the largest: target 2000: g = -1999.25, 1999.25 / 256 = 7.8, which rounds to 8 and is held to 7:
                 w = 1792, b = 1999.5.
    Every number above is a float32 exactly."""
    var bf16 = MLPStepOperands[OPERAND_FORMAT_BF16]()
    var a = _fit_one_row(ex, bf16, Float32(1380.0), 1)
    require(a.n_iter == 1 and a.params[0] == Float32(1376.0) and a.params[1] == Float32(1379.5),
            "the bfloat16 fit ends at " + String(a.params[0]) + " and " + String(a.params[1]) + ", by hand 1376 and 1379.5")
    var f16 = MLPStepOperands[OPERAND_FORMAT_F16]()
    var b = _fit_one_row(ex, f16, Float32(1380.0), 1)
    require(b.params[0] == Float32(1379.0) and b.params[1] == Float32(1379.5),
            "the float16 fit ends at " + String(b.params[0]) + " and " + String(b.params[1]) + ", by hand 1379 and 1379.5")
    var fp4 = MLPStepOperands[OPERAND_FORMAT_FP4]()
    var c = _fit_one_row(ex, fp4, Float32(1380.0), 1)
    require(c.params[0] == Float32(1536.0) and c.params[1] == Float32(1379.5),
            "the fp4 fit ends at " + String(c.params[0]) + " and " + String(c.params[1]) + ", by hand 1536 and 1379.5")
    var int8 = MLPStepOperands[OPERAND_FORMAT_INT8]()
    var d = _fit_one_row(ex, int8, Float32(1380.0), 1)
    require(d.params[0] == Float32(1376.0) and d.params[1] == Float32(1379.5),
            "the int8 fit ends at " + String(d.params[0]) + " and " + String(d.params[1]) + ", by hand 1376 and 1379.5")
    var int15 = MLPStepOperands[OPERAND_FORMAT_INT15]()
    var e = _fit_one_row(ex, int15, Float32(1380.0), 1)
    require(e.params[0] == Float32(1379.25) and e.params[1] == Float32(1379.5),
            "the int15 fit ends at " + String(e.params[0]) + " and " + String(e.params[1]) + ", by hand 1379.25 and 1379.5")
    var int4 = MLPStepOperands[OPERAND_FORMAT_INT4]()
    var f = _fit_one_row(ex, int4, Float32(1380.0), 1)
    require(f.params[0] == Float32(1280.0) and f.params[1] == Float32(1379.5),
            "the int4 fit ends at " + String(f.params[0]) + " and " + String(f.params[1]) + ", by hand 1280 and 1379.5")
    var int4_top = MLPStepOperands[OPERAND_FORMAT_INT4]()
    var g = _fit_one_row(ex, int4_top, Float32(2000.0), 1)
    require(g.params[0] == Float32(1792.0) and g.params[1] == Float32(1999.5),
            "the int4 fit to 2000 ends at " + String(g.params[0]) + " and " + String(g.params[1])
            + ", by hand 1792 and 1999.5")


def test_fit_by_hand() raises:
    var host = HostExec()
    _fit_by_hand(host)
    comptime if not CPU_COLUMN_BUILD:
        var device = DeviceExec()
        _fit_by_hand(device)


def _subnormal_row[E: Exec, S: MLPStep](mut ex: E, mut step: S, shuffle: Int, what: String) raises:
    """BY HAND: one row whose input is the largest subnormal float32 (the word 0x007FFFFF), one weight 2^60, one intercept
    0, the target 0, SGD at rate 1, alpha 0, one epoch. A fit reads a subnormal input as 0: the prediction is 0, so is its
    gradient, and nothing moves. A pack given the word itself rounds it up to 2^-126, a normal number: the prediction would
    be 2^-126 * 2^60 = 2^-66 and the intercept would end at -2^-66. The same with the row gathered (shuffled) and read where
    it lies (not shuffled)."""
    var x: List[Float32] = [bitcast[DType.float32](UInt32(0x007FFFFF))]
    var y: List[Float32] = [0.0]
    var weight = pow2_f32(60)
    var params: List[Float32] = [weight, 0.0]
    var curve = List[Float32](length=1, fill=Float32(0.0))
    var ip: List[Int] = [1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 1, shuffle, 0, 64, 0]
    var fp: List[Float64] = [1.0, 0.9, 0.999, 1e-8, 0.0, 0.5, 0.0, 0.0]
    var addrs: List[Int] = [Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), Int(params.unsafe_ptr()),
                            Int(curve.unsafe_ptr())]
    _ = mlp_fit_impl_step(ex, step, addrs, ip, fp)
    _ = len(y)  # read and written through their addresses above
    _ = len(curve)
    require(params[0] == weight and params[1] == Float32(0.0),
            what + ", shuffle " + String(shuffle) + ": the fit of a subnormal row ends at " + String(params[0]) + " and "
            + String(params[1]) + ", by hand 2^60 and 0")
    require(bitcast[DType.uint32](x[0]) == UInt32(0x007FFFFF), what + ": the fit wrote the caller's row")


def _subnormal_rows[E: Exec](mut ex: E) raises:
    for shuffle in range(2):  # small-loop(not shuffled, shuffled)
        var f32 = MLPStepF32()
        _subnormal_row(ex, f32, shuffle, "float32")
        var bf16 = MLPStepOperands[OPERAND_FORMAT_BF16]()
        _subnormal_row(ex, bf16, shuffle, "bfloat16")
        var f16 = MLPStepOperands[OPERAND_FORMAT_F16]()
        _subnormal_row(ex, f16, shuffle, "float16")
        var fp4 = MLPStepOperands[OPERAND_FORMAT_FP4]()
        _subnormal_row(ex, fp4, shuffle, "fp4")
        var int8 = MLPStepOperands[OPERAND_FORMAT_INT8]()
        _subnormal_row(ex, int8, shuffle, "int8")
        var mxfp8 = MLPStepOperands[OPERAND_FORMAT_MXFP8]()
        _subnormal_row(ex, mxfp8, shuffle, "mxfp8")


def test_subnormal_rows_by_hand() raises:
    """A subnormal input is 0 to a fit, shuffled or not, on the host and, built for a GPU column, on the device."""
    var host = HostExec()
    _subnormal_rows(host)
    comptime if not CPU_COLUMN_BUILD:
        var device = DeviceExec()
        _subnormal_rows(device)


def _int4_step_by_hand[E: Exec](mut ex: E) raises:
    """BY HAND, with none of the library's code: one optimizer step of a 2-2-1 network in 4-bit integers. Two inputs, two
    relu units, one identity output; the rows x = (1, 0), (0, 1); alpha 1/2, SGD at rate 1 without momentum, one batch.
    A tensor's exponent is e = floor(log2 of its largest magnitude) - 2, a code round(value / 2^e), ties to even, held
    to -7 .. 7.
      W1 = ((1.5, 0.3125), (0.6875, 1)): e = -2, the codes 6, 1 (1.25), 3 (2.75), 4. b1 = (0.25, 0.25).
      A1 = x: e = -2, the codes 4, 0, 0, 4. A1 W1 = (24, 4; 12, 16) / 16 = (1.5, 0.25; 0.75, 1).
      A2 = relu(A1 W1 + b1) = (1.75, 0.5; 1, 1.25): e = -2, the codes 7, 2, 4, 5.
      W2 = (1.90625, -0.40625): e = -2: 7.625 rounds to 8 and is held to 7 (A SATURATING WEIGHT), -1.625 is -2.
      A2 W2 = (49 - 4; 28 - 10) / 16 = (2.8125; 1.125), and with b2 = 0.1875 the predictions are 3 and 1.3125.
      The targets 2 and 1.90625 make the gradient G2 = (1, -0.59375): e = -2, the codes 4, -2 (-2.375).
      dW2 = (A2' G2 + W2 / 2) / 2: A2' G2 = (28 - 8; 8 - 10) / 16 = (1.25; -0.125); (1.25 + 0.953125) / 2 = 1.1015625 and
        (-0.125 - 0.203125) / 2 = -0.1640625. The saturated weight has its gradient as every other has.
      db2 = (1 - 0.59375) / 2 = 0.203125, the float32 gradient's mean.
      G1 = G2 W2' (each unit is above 0) = (28, -8; -14, 4) / 16 = (1.75, -0.5; -0.875, 0.25): e = -2, the codes 7, -2, -4
        (-3.5 is a tie, to the even -4), 1.
      dW1 = (A1' G1 + W1 / 2) / 2, A1' G1 = (1.75, -0.5; -1, 0.25): 1.25, -0.171875, -0.328125, 0.375.
      db1 = the means of G1 before its rounding: 0.4375, -0.125.
      The step takes each off its float32 number: W1 = (0.25, 0.484375; 1.015625, 0.625), b1 = (-0.1875, 0.375),
        W2 = (0.8046875, -0.2421875), b2 = -0.015625.
    The next forward packs the new weights, with new exponents:
      W1: e = -2, the codes 1, 2 (1.9375), 4 (4.0625), 2 (2.5 is a tie, to 2): A1 W1 + b1 = (0.0625, 0.875; 0.8125, 0.875).
      A2: e = -3, the codes 0 (0.5 is a tie, to 0), 7, 6 (6.5 is a tie, to 6), 7. W2: e = -3, the codes 6 (6.4375), -2.
      A2 W2 = (-14; 36 - 14) / 64 = (-0.21875; 0.34375): the predictions -0.234375 and 0.328125.
    Every number above is a float32 exactly."""
    var x: List[Float32] = [1.0, 0.0, 0.0, 1.0]
    var y: List[Float32] = [2.0, 1.90625]
    var start: List[Float32] = [1.5, 0.3125, 0.6875, 1.0, 0.25, 0.25, 1.90625, -0.40625, 0.1875]
    var sizes: List[Int] = [2, 2, 1]
    var net = MLPNet(sizes^, 3, ACT_IDENTITY)
    var delta: List[Float32] = [1.0, -0.59375]
    var acts_want: List[Float32] = [1.75, 0.5, 1.0, 1.25, 3.0, 1.3125]
    var gradients_want: List[Float32] = [1.25, -0.171875, -0.328125, 0.375, 0.4375, -0.125, 1.1015625, -0.1640625,
                                         0.203125]
    var after_want: List[Float32] = [0.25, 0.484375, 1.015625, 0.625, -0.1875, 0.375, 0.8046875, -0.2421875, -0.015625]
    var next_want: List[Float32] = [0.0625, 0.875, 0.8125, 0.875, -0.234375, 0.328125]
    _same("the int4 forward of a 2-2-1 network", _step_forward[OPERAND_FORMAT_INT4](ex, net, x, start, 2), acts_want)
    _same("the int4 gradients of a 2-2-1 network",
          _step_gradients[OPERAND_FORMAT_INT4](ex, net, x, start, delta, 2, Float32(0.5)), gradients_want)
    # the same step through the family's own fit: its loss, its backward and its optimizer
    var params = start.copy()
    var curve = List[Float32](length=1, fill=Float32(0.0))
    var ip: List[Int] = [2, 2, 1, 3, 0, 0, 1, 0, 0, 2, 1, 0, 0, 64, 1, 2]
    var fp: List[Float64] = [1.0, 0.9, 0.999, 1e-8, 0.0, 0.5, 0.5, 0.0]
    var addrs: List[Int] = [Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), Int(params.unsafe_ptr()),
                            Int(curve.unsafe_ptr())]
    var step = MLPStepOperands[OPERAND_FORMAT_INT4]()
    _ = mlp_fit_impl_step(ex, step, addrs, ip, fp)
    _ = len(y)  # read and written through their addresses above
    _ = len(curve)
    _same("the parameters after one int4 step of a 2-2-1 network", params, after_want)
    _same("the int4 forward after the step", _step_forward[OPERAND_FORMAT_INT4](ex, net, x, params, 2), next_want)
    _ = len(x)


def _loss_goes_down[E: Exec, //, FORMAT: Int](mut ex: E, want: List[Float32], end: Float32) raises:
    """BY HAND: a separable set of two rows, x = 1 of class 1 and x = -1 of class 0; one weight and one intercept from 0, a
    logistic output, SGD at rate 1, alpha 0, one batch, five epochs. With q the format's value of the weight and
    s(z) = 1 / (1 + exp(-z)), the output's gradient is -s(-q) and s(-q), so the intercept stays at 0 (within float32's
    rounding, far from every tie below that a gradient meets) and the weight grows by the format's value of s(-q); the
    epoch's loss is log(1 + exp(-q)). `want`: the five losses; `end`: the weight after them.
    int4:
      q = 0:    the loss 0.6931472; s = 0.5, code 4 of 1/8: 0.5;            W = 0.5
      q = 0.5:   the loss 0.4740770; s = 0.3775407 = 6.04 / 16: 6 / 16;      W = 0.875
      q = 0.875: the loss 0.3484446; s = 0.2942150 = 4.71 / 16: 5 / 16;      W = 1.1875 = 4.75 / 4, code 5
      q = 1.25:  the loss 0.2519291; s = 0.2227001 = 7.13 / 32: 7 / 32;      W = 1.40625 = 5.625 / 4, code 6
      q = 1.5:   the loss 0.2014133; s = 0.1824255 = 5.84 / 32: 6 / 32;      W = 1.59375
    mxfp8 (the weight in E4M3, the mantissas 1, 1.125, .. 1.875; the gradient, two numbers of one block, in E5M2, 1, 1.25,
    1.5, 1.75):
      q = 0:     the loss 0.6931472; s = 0.5;                                W = 0.5
      q = 0.5:   the loss 0.4740770; s = 0.3775407 = 1.51 / 4: 1.5 / 4;      W = 0.875
      q = 0.875: the loss 0.3484446; s = 0.2942150 = 1.18 / 4: 1.25 / 4;     W = 1.1875, a tie, to the even 1.25
      q = 1.25:  the loss 0.2519291; s = 0.2227001 = 1.78 / 8: 1.75 / 8;     W = 1.40625, to 1.375
      q = 1.375: the loss 0.2254127; s = 0.2018132 = 1.614 / 8: 1.5 / 8;     W = 1.59375
    mxfp4 (E2M1, the mantissas 1 and 1.5; a weight alone in its block is never rounded past 1.5):
      q = 0:     the loss 0.6931472; s = 0.5;                                W = 0.5
      q = 0.5:   the loss 0.4740770; s = 0.3775407 = 1.51 / 4: 1.5 / 4;      W = 0.875 = 1.75 / 2, held to 1.5 / 2
      q = 0.75:  the loss 0.3868710; s = 0.3208213 = 1.283 / 4: 1.5 / 4;     W = 1.25, a tie, to the even 1
      q = 1:     the loss 0.3132617; s = 0.2689414 = 1.08 / 4: 1 / 4;        W = 1.5
      q = 1.5:   the loss 0.2014133; s = 0.1824255 = 1.46 / 8: 1.5 / 8;      W = 1.6875"""
    var name = operand_format_name(FORMAT)
    var x: List[Float32] = [1.0, -1.0]
    var y: List[Float32] = [1.0, 0.0]
    var params: List[Float32] = [0.0, 0.0]
    var curve = List[Float32](length=5, fill=Float32(0.0))
    var ip: List[Int] = [2, 1, 1, 0, 1, 1, 1, 0, 0, 2, 5, 0, 0, 64, 0]
    var fp: List[Float64] = [1.0, 0.9, 0.999, 1e-8, 0.0, 0.5, 0.0, 0.0]
    var addrs: List[Int] = [Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), Int(params.unsafe_ptr()),
                            Int(curve.unsafe_ptr())]
    var step = MLPStepOperands[FORMAT]()
    var n_iter = mlp_fit_impl_step(ex, step, addrs, ip, fp)
    _ = len(x)  # read and written through their addresses above
    _ = len(y)
    require(n_iter == 5, "the " + name + " fit of a separable set ran " + String(n_iter) + " epochs, asked 5")
    for i in range(5):  # small-loop(the epochs)
        require(abs(curve[i] - want[i]) < Float32(1.0e-5), "epoch " + String(i) + " of the " + name + " fit has the loss "
                + String(curve[i]) + ", by hand " + String(want[i]))
        if i > 0:
            require(curve[i] < curve[i - 1], "the " + name + " fit's loss goes down at epoch " + String(i))
    require(params[0] == end and abs(params[1]) < Float32(1.0e-5),
            "the " + name + " fit of a separable set ends at " + String(params[0]) + " and " + String(params[1])
            + ", by hand " + String(end) + " and 0")


def _losses_go_down[E: Exec](mut ex: E) raises:
    var int4: List[Float32] = [0.6931472, 0.4740770, 0.3484446, 0.2519291, 0.2014133]
    _loss_goes_down[OPERAND_FORMAT_INT4](ex, int4, Float32(1.59375))
    var mxfp8: List[Float32] = [0.6931472, 0.4740770, 0.3484446, 0.2519291, 0.2254127]
    _loss_goes_down[OPERAND_FORMAT_MXFP8](ex, mxfp8, Float32(1.59375))
    var mxfp4: List[Float32] = [0.6931472, 0.4740770, 0.3868710, 0.3132617, 0.2014133]
    _loss_goes_down[OPERAND_FORMAT_MXFP4](ex, mxfp4, Float32(1.6875))


def test_int4_training_by_hand() raises:
    """One step of a 2-2-1 network in 4-bit integers, on the host and, built for a GPU column, on the device."""
    var host = HostExec()
    _int4_step_by_hand(host)
    comptime if not CPU_COLUMN_BUILD:
        var device = DeviceExec()
        _int4_step_by_hand(device)


# ---- a scale a block, by hand

def _mxfp8_step_by_hand[E: Exec](mut ex: E) raises:
    """BY HAND, with none of the library's code: one optimizer step of a 33-2-1 network with operand_format='mxfp8'. Two rows,
    two relu units, one identity output, alpha 0, SGD at rate 1 without momentum, one batch. A row of 33 inputs is two
    blocks: the inputs 0 .. 31, and input 32 alone. Every input but 0 and 32 is 0, and so is its weight.
    An E4M3 element keeps the mantissas 1, 1.125, .. 1.875 and has 2^8 for the leading power of two of its block, where 1.75 is
    the largest mantissa: a number of 1.9375 * 2^e beside a larger one of its block is 2 * 2^e, and as its block's largest is held to
    1.75 * 2^e. E5M2 (the gradient) keeps 1, 1.25, 1.5, 1.75 and is held in the same way.
      X = (2^20, .., 1), (0, .., 2): exact by rows and by columns. With one scale for the tensor the 1 and the 2 would be 0
        (2^-20 of the largest; the least element is 2^-17 of it).
      W1: unit 1 has 1.5 * 2^-20 on input 0 and 1.9375 on input 32; unit 2 has 0 and 1. The forward reads a unit's 33 weights:
        1.5 * 2^-20 is exact in its own block, 1.9375 alone in the second is held to 1.75. b1 = (0.25, -0.5).
      Z1 + b1 = (1.5 + 1.75 + 0.25, 1 - 0.5; 3.5 + 0.25, 2 - 0.5) = (3.5, 0.5; 3.75, 1.5) = H (relu).
      H by rows: 3.75 = 1.875 * 2 is held to 3.5; 3.5, 0.5 and 1.5 are exact.
      W2 = (1, 0.96875), read by the forward as one block: 0.96875 beside 1 rounds to 1. The predictions (b2 = 0) are
        3.5 + 0.5 = 4 and 3.5 + 1.5 = 5.
      The targets 3 and 4.03125 make the gradient G2 = (1, 0.96875).
      dW2 = H' G2 / 2, H and G2 by their columns: H is (3.5, 3.5) and (0.5, 1.5), G2 one block, (1, 1): 7 / 2 = 3.5 and 1.
      db2 = 1.96875 / 2 = 0.984375, of the float32 gradient.
      G1 = G2 W2', G2 and W2 by their rows, each number its own block: 0.96875 is held to 0.875 in both. So
        G1 = (1, 0.875; 0.875, 0.765625): another W2 than the forward's, rounded from the same float32 weight.
      dW1 = X' G1 / 2, G1 by its columns: (1, 0.875) exact, (0.875, 0.765625) is (0.875, 0.75). Input 0: 2^20 (1, 0.875) / 2 =
        524288 and 458752. Input 32: (1 + 2 * 0.875) / 2 = 1.375 and (0.875 + 1.5) / 2 = 1.1875. Every other input: 0.
      db1 = the means of G1: 0.9375 and 0.8203125.
      After the step: input 0's weights -524288 (1.5 * 2^-20 is lost beside it) and -458752, input 32's 0.5625 and -0.1875,
        b1 = (-0.6875, -1.3203125), W2 = (-2.5, -0.03125), b2 = -0.984375.
    Every number above is a float32 exactly."""
    var x = List[Float32](length=66, fill=Float32(0.0))
    x[0] = 1048576.0
    x[32] = 1.0
    x[65] = 2.0
    var start = List[Float32](length=71, fill=Float32(0.0))
    start[0] = Float32(1.5) * pow2_f32(-20)
    start[64] = 1.9375
    start[65] = 1.0
    start[66] = 0.25
    start[67] = -0.5
    start[68] = 1.0
    start[69] = 0.96875
    var gradients_want = List[Float32](length=71, fill=Float32(0.0))
    gradients_want[0] = 524288.0
    gradients_want[1] = 458752.0
    gradients_want[64] = 1.375
    gradients_want[65] = 1.1875
    gradients_want[66] = 0.9375
    gradients_want[67] = 0.8203125
    gradients_want[68] = 3.5
    gradients_want[69] = 1.0
    gradients_want[70] = 0.984375
    var after_want = List[Float32](length=71, fill=Float32(0.0))
    after_want[0] = -524288.0
    after_want[1] = -458752.0
    after_want[64] = 0.5625
    after_want[65] = -0.1875
    after_want[66] = -0.6875
    after_want[67] = -1.3203125
    after_want[68] = -2.5
    after_want[69] = -0.03125
    after_want[70] = -0.984375
    var acts_want: List[Float32] = [3.5, 0.5, 3.75, 1.5, 4.0, 5.0]
    var delta: List[Float32] = [1.0, 0.96875]
    var sizes: List[Int] = [33, 2, 1]
    var net = MLPNet(sizes^, 3, ACT_IDENTITY)
    _same("the mxfp8 forward of a 33-2-1 network", _step_forward[OPERAND_FORMAT_MXFP8](ex, net, x, start, 2), acts_want)
    _same("the mxfp8 gradients of a 33-2-1 network",
          _step_gradients[OPERAND_FORMAT_MXFP8](ex, net, x, start, delta, 2, Float32(0.0)), gradients_want)
    # the same step through the family's own fit: its loss, its backward and its optimizer
    var y: List[Float32] = [3.0, 4.03125]
    var params = start.copy()
    var curve = List[Float32](length=1, fill=Float32(0.0))
    var ip: List[Int] = [2, 33, 1, 3, 0, 0, 1, 0, 0, 2, 1, 0, 0, 64, 1, 2]
    var fp: List[Float64] = [1.0, 0.9, 0.999, 1e-8, 0.0, 0.5, 0.0, 0.0]
    var addrs: List[Int] = [Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), Int(params.unsafe_ptr()),
                            Int(curve.unsafe_ptr())]
    var step = MLPStepOperands[OPERAND_FORMAT_MXFP8]()
    _ = mlp_fit_impl_step(ex, step, addrs, ip, fp)
    _ = len(x)  # read and written through their addresses above
    _ = len(y)
    _ = len(curve)
    for i in range(71):  # small-loop(a fixture's parameters: by value, for a weight of 0 may keep either sign)
        require(params[i] == after_want[i], "after one mxfp8 step of a 33-2-1 network parameter " + String(i) + " is "
                + String(params[i]) + ", by hand " + String(after_want[i]))


def _mxfp4_nan_takes_its_block[E: Exec](mut ex: E) raises:
    """BY HAND: E2M1 has no NaN, so a NaN makes its block of 32 NaN and nothing else. A 33-1 network of the weights 1 on
    inputs 0 and 32 and 0 elsewhere, the intercept 0, identity output. The rows: a NaN on input 0; a NaN on input 32; 1 on both.
      Forward, by rows of X: the first two rows have a block of NaN each and predict NaN; the third is 1 + 1 = 2, where one scale
        for the whole batch ('fp4') makes every row NaN.
      Weight gradient, by columns of X, from the gradient (1, 1, 1): the columns 0 and 32 hold a NaN and their gradients are
        NaN; the 31 others are 0."""
    var nan = bitcast[DType.float32](UInt32(0x7FC00000))
    var x = List[Float32](length=99, fill=Float32(0.0))
    x[0] = nan
    x[33 + 32] = nan
    x[66] = 1.0
    x[66 + 32] = 1.0
    var params = List[Float32](length=34, fill=Float32(0.0))
    params[0] = 1.0
    params[32] = 1.0
    var delta: List[Float32] = [1.0, 1.0, 1.0]
    var sizes: List[Int] = [33, 1]
    var net = MLPNet(sizes^, 0, ACT_IDENTITY)
    var got = _step_forward[OPERAND_FORMAT_MXFP4](ex, net, x, params, 3)
    require(_is_nan(got[0]) and _is_nan(got[1]) and got[2] == Float32(2.0),
            "the mxfp4 predictions of two rows with a NaN and one without are " + String(got[0]) + ", " + String(got[1])
            + ", " + String(got[2]) + ", by hand NaN, NaN, 2")
    var whole = _step_forward[OPERAND_FORMAT_FP4](ex, net, x, params, 3)
    require(_is_nan(whole[2]), "with one scale for the batch the third row is NaN too, not " + String(whole[2]))
    var gradients = _step_gradients[OPERAND_FORMAT_MXFP4](ex, net, x, params, delta, 3, Float32(0.0))
    for i in range(33):  # small-loop(a fixture's weights)
        if i == 0 or i == 32:
            require(_is_nan(gradients[i]), "the gradient of input " + String(i) + "'s weight is " + String(gradients[i])
                    + ", by hand NaN")
        else:
            require(gradients[i] == Float32(0.0), "the gradient of input " + String(i) + "'s weight is "
                    + String(gradients[i]) + ", by hand 0")


def test_block_scaled_training_by_hand() raises:
    """'mxfp8' and 'mxfp4' by hand, and the losses that go down in 'int4' and in both, on the host and, built for a GPU
    column, on the device."""
    var host = HostExec()
    _mxfp8_step_by_hand(host)
    _mxfp4_nan_takes_its_block(host)
    _losses_go_down(host)
    comptime if not CPU_COLUMN_BUILD:
        var device = DeviceExec()
        _mxfp8_step_by_hand(device)
        _mxfp4_nan_takes_its_block(device)
        _losses_go_down(device)


# ---- a device is the host

def _fit_classes[E: Exec, //, FORMAT: Int](mut ex: E) raises -> _Fitted:
    """A three-class fit: 23 rows of 5 features, hidden layers 6 and 4 (tanh), softmax, Adam at 0.01, alpha 1e-4,
    batches of 8 (the last of 7), 4 epochs, shuffling by seed 3 (fp8_mlp_check.mojo `_fit_classes`'s request)."""
    var state = UInt32(9702)
    var x = _values(23 * 5, state, Float32(1.0))
    var y = List[Int32](length=23, fill=Int32(0))
    for i in range(23):  # small-loop(a fixture's labels)
        y[i] = Int32((i * 7) % 3)
    var params = _values(5 * 6 + 6 + 6 * 4 + 4 + 4 * 3 + 3, state, Float32(0.5))
    var curve = List[Float32](length=4, fill=Float32(0.0))
    var ip: List[Int] = [23, 5, 3, 2, 4, 2, 0, 0, 1, 8, 4, 1, 3, 10, 2, 6, 4, 1]
    var fp: List[Float64] = [1e-2, 0.9, 0.999, 1e-8, 0.9, 0.5, 1e-4, 0.0]
    var addrs: List[Int] = [Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), Int(params.unsafe_ptr()),
                            Int(curve.unsafe_ptr())]
    var step = MLPStepOperands[FORMAT]()
    var n_iter = mlp_fit_impl_step(ex, step, addrs, ip, fp)
    _ = len(x)  # read and written through their addresses above
    _ = len(y)
    _ = len(curve)
    return _Fitted(params^, n_iter)


def _device_is_the_host[FORMAT: Int]() raises:
    comptime if not CPU_COLUMN_BUILD:
        var name = operand_format_name(FORMAT)
        for which in range(2):  # driver-loop: over the networks, on the one device
            var net = _net(which)
            var B = _rows(which)
            var alpha = Float32(0.125)
            var x = _fixture(which, _PART_X)
            var p = _fixture(which, _PART_PARAMS)
            var delta = _fixture(which, _PART_DELTA)
            var host = HostExec()
            var device = DeviceExec()
            var label = name + ", network " + String(which)
            _same(label + ", the forward on the device against the host",
                  _step_forward[FORMAT](device, net, x, p, B), _step_forward[FORMAT](host, net, x, p, B))
            _same(label + ", the gradients on the device against the host",
                  _step_gradients[FORMAT](device, net, x, p, delta, B, alpha),
                  _step_gradients[FORMAT](host, net, x, p, delta, B, alpha))
        var host_a = HostExec()
        var device_a = DeviceExec()
        var want = _fit_classes[FORMAT](host_a)
        var got = _fit_classes[FORMAT](device_a)
        require(got.n_iter == want.n_iter, name + ": the three-class fit ran " + String(got.n_iter)
                + " epochs on the device, " + String(want.n_iter) + " on the host")
        _same(name + ": the three-class fit's weights on the device against the host", got.params, want.params)


def test_device_is_the_host() raises:
    """On a GPU column: the device executor's words are the host executor's, every format. (The device column's
    `operand_product_native` against the host's is checks/native_tests/operand_formats_gpu.mojo.)"""
    _device_is_the_host[OPERAND_FORMAT_BF16]()
    _device_is_the_host[OPERAND_FORMAT_F16]()
    _device_is_the_host[OPERAND_FORMAT_FP4]()
    _device_is_the_host[OPERAND_FORMAT_INT8]()
    _device_is_the_host[OPERAND_FORMAT_INT15]()
    _device_is_the_host[OPERAND_FORMAT_INT4]()
    _device_is_the_host[OPERAND_FORMAT_MXFP8]()
    _device_is_the_host[OPERAND_FORMAT_MXFP4]()


# ---- the refusals

def _too_wide[FORMAT: Int](width: Int, bound: String) raises:
    var sizes: List[Int] = [width, 1]
    var net = MLPNet(sizes^, 3, ACT_IDENTITY)
    var acts: List[FP] = [dummy_ptr(), dummy_ptr()]
    var host = HostExec()
    var step = MLPStepOperands[FORMAT]()
    var refused = False
    try:
        step.forward(host, net, dummy_ptr(), acts, 1)
    except problem:
        var text = String(problem)
        refused = ("exact for at most " + bound + " products") in text and "operand_format='float32'" in text
    require(refused, operand_format_name(FORMAT) + ": a layer of " + String(width)
            + " inputs is refused in words that name the bound and the float32 form")


def test_the_formats_table() raises:
    """THE ONE TABLE OF THE FORMATS AND THE ONE OF THE KINDS (core/operand_formats.mojo, core/operand_kinds.mojo; lane
    w972), written out here a second time, by hand: every word's spelling, unit and kinds, every kind's facts, the last
    word and the refusal's text. A row that moves, a spelling that changes or a format added without its line here
    fails; the product reads the table and names no format."""
    var spellings: List[String] = ["float32", "fp8", "bfloat16", "float16", "fp4", "int8", "int15", "float64", "int4",
                                    "mxfp8", "mxfp4"]
    require(OPERAND_FORMAT_LAST == len(spellings) - 1,
            "the table's last word is " + String(OPERAND_FORMAT_LAST) + ", by hand " + String(len(spellings) - 1))
    for word in range(len(spellings)):  # small-loop(the formats)
        require(operand_format_name(word) == spellings[word],
                "word " + String(word) + " is spelled '" + operand_format_name(word) + "', by hand '" + spellings[word]
                + "'")
    require(operand_format_name(len(spellings)) == "", "a word past the table has no spelling")
    require(operand_format_unit(0) == OPERAND_UNIT_NONE, "'float32' is the route's own table: no unit")
    for word in range(1, 11):  # small-loop(the reduced formats: every word from 1 but 7, 'float64')
        if word == 7:
            continue
        require(operand_format_unit(word) == OPERAND_UNIT_REDUCED and not operand_format_wide(word),
                "'" + spellings[word] + "' is a reduced format: unit operandsnn, float32 masters")
    require(operand_format_unit(7) == OPERAND_UNIT_DOUBLES and operand_format_wide(7) and not operand_format_wide(0),
            "'float64' is the binary64 unit's and is binary64 throughout; 'float32' is not")
    # the kinds: 'fp8' and 'mxfp8' alone have two (E4M3 forward, E5M2 for the gradient)
    require(operand_format_gradient(1) == MX_E5M2 and operand_format_gradient(9) == MX_E5M2,
            "the gradient of 'fp8' and 'mxfp8' is E5M2")
    var kinds: List[Int] = [OPERAND_KIND_F32, MX_E4M3, OPERAND_BF16, MX_F16, MX_E2M1, OPERAND_I8, OPERAND_I15,
                            OPERAND_KIND_F64, OPERAND_I4, MX_E4M3, MX_E2M1]
    for word in range(len(spellings)):  # small-loop(the formats)
        require(operand_format_forward(word) == kinds[word],
                "'" + spellings[word] + "' has the forward kind " + String(operand_format_forward(word)) + ", by hand "
                + String(kinds[word]))
        if word != 1 and word != 9:
            require(operand_format_gradient(word) == kinds[word], "'" + spellings[word] + "' has one kind")
        require(operand_format_blocks(word) == (word >= 9), "'mxfp8' and 'mxfp4' alone have a scale a block, not '"
                + spellings[word] + "'")
    # the kinds' facts: (kind, bits, integer, sum, scale, bound)
    var bits: List[Int] = [8, 8, 4, 32, 16, 16, 8, 16, 64, 4]
    var sums: List[Int] = [OPERAND_SUM_F32, OPERAND_SUM_F32, OPERAND_SUM_F32, OPERAND_SUM_F32, OPERAND_SUM_F32,
                           OPERAND_SUM_F32, OPERAND_SUM_I32, OPERAND_SUM_I64, OPERAND_SUM_F64, OPERAND_SUM_I32]
    var scales: List[Int] = [OPERAND_SCALE_BYTE, OPERAND_SCALE_BYTE, OPERAND_SCALE_BYTE, OPERAND_SCALE_NONE,
                             OPERAND_SCALE_BYTE, OPERAND_SCALE_NONE, OPERAND_SCALE_EXPONENT, OPERAND_SCALE_EXPONENT,
                             OPERAND_SCALE_NONE, OPERAND_SCALE_EXPONENT]
    var bounds: List[Int] = [0, 0, 0, 0, 0, 0, 131072, 65536, 0, 33554430]
    for kind in range(10):  # small-loop(the kinds: E4M3, E5M2, E2M1, float32, binary16, bfloat16, int8, int15, binary64, int4)
        require(operand_kind_bits(kind) == bits[kind] and operand_kind_sum(kind) == sums[kind]
                and operand_kind_scale(kind) == scales[kind] and operand_kind_bound(kind) == bounds[kind]
                and operand_kind_integer(kind) == (kind == 6 or kind == 7 or kind == 9),
                "kind " + String(kind) + "'s row is not the one written here")
    require(operand_kind_bits(10) == 0, "a number that is no kind has the row of no code")
    require(operand_format_refusal() == "ValueError: operand_format must be one of ['float32', 'fp8', 'bfloat16', "
            + "'float16', 'fp4', 'int8', 'int15', 'float64', 'int4', 'mxfp8', 'mxfp4']",
            "the refusal of an unknown word is the schema's own text: " + operand_format_refusal())


def test_refusals() raises:
    # a sum over more inputs than the format's exact bound is refused before any buffer is taken or read
    _too_wide[OPERAND_FORMAT_INT8](131073, "131072")
    _too_wide[OPERAND_FORMAT_INT15](65537, "65536")
    _too_wide[OPERAND_FORMAT_INT4](33554431, "33554430")
    var refused = False
    try:
        var a: List[Float32] = [1.0]
        _ = operand_product_native([Int(a.unsafe_ptr()), Int(a.unsafe_ptr()), Int(a.unsafe_ptr())],
                                   [1, 1, 131073, OP_NN, OPERAND_I8])
        _ = len(a)
    except problem:
        refused = "is exact for at most 131072" in String(problem)
    require(refused, "an int8 product of 131073 steps is refused in words that name the bound")
    # the rows of 4-bit integers: two codes a byte, |code| at most 8 in a caller's own bytes: 64 * 33554430 = 2^31 - 128
    # is an Int32, and the next whole byte's 64 * 33554432 = 2^31 is none. (The check reads no address.)
    operand_rows_check("matmul_int4", [1, 1, 1, 1, 1], [1, 1, 16777215, 0, 0], True)
    refused = False
    try:
        operand_rows_check("matmul_int4", [1, 1, 1, 1, 1], [1, 1, 16777216, 0, 0], True)
    except problem:
        refused = "is exact for at most 33554430" in String(problem)
    require(refused, "a product of rows of 33554432 4-bit integers is refused in words that name the bound")


def main() raises:
    # A two-column file names its tests (discovery elaborates the device helpers in the host build).
    var suite = TestSuite()
    suite.test[test_binary16_codes]()
    suite.test[test_by_hand]()
    suite.test[test_rows_of_int4]()
    suite.test[test_product_contract]()
    suite.test[test_bf16_is_the_profile]()
    suite.test[test_special_values]()
    suite.test[test_the_ends_of_the_integer_formats]()
    suite.test[test_layer_contract]()
    suite.test[test_fit_by_hand]()
    suite.test[test_subnormal_rows_by_hand]()
    suite.test[test_int4_training_by_hand]()
    suite.test[test_block_scaled_training_by_hand]()
    suite.test[test_the_formats_table]()
    suite.test[test_refusals]()
    comptime if not CPU_COLUMN_BUILD:
        suite.test[test_device_is_the_host]()
    suite^.run()
