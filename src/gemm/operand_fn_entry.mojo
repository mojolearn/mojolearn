# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED FUNCTION ENTRY OF THE REDUCED OPERAND FORMATS, fp8, fp4 and float16 (lane w950, 2026-12-26; docs/plans/OPEN_WORK_0.9.2.md sections E1b
and E1c): the table mojolearn.fp8.functions.v1, which the generic C function call (core/function_call.mojo) reaches
through the route row of decomposition/function_rows_operands.mojo. The definition of an FP8 operand and the one body of the
product are gemm/operand_cells.mojo's, the block-scaled conversions, their layout and their rules gemm/mx_cells.mojo's; here
are the shapes, the refusals and where the words lie.

  op  public function        what it runs on this library's column
   0  linalg.matmul_fp8      the product (gemm/host/operand_host.mojo, gemm/operand_device.mojo `fp8_gemm_native`)
   1  linalg.to_fp8          the tensor's pack (`operand_pack_native`)
   2  linalg.from_fp8        the tensor's unpack (`operand_unpack_native`)
   3  linalg.to_mxfp8        the blocks' pack (gemm/host/mx_host.mojo, gemm/mx_device.mojo `mx_pack_native`)
   4  linalg.from_mxfp8      the blocks' unpack (`mx_unpack_native`)
   5  linalg.to_mxfp4        op 3 with 4-bit elements
   6  linalg.from_mxfp4      op 4 with 4-bit elements
   7  linalg.matmul_fp16     two float32 arrays rounded to IEEE binary16 with one scale an array, then the product
                             (lane w970: gemm/host/operand_host.mojo, gemm/operand_device.mojo `operand_product_native`: the pack
                             and the product a multi-layer perceptron's layer runs with operand_format='float16')
   8  linalg.matmul_fp4      op 7 with 4-bit E2M1 elements (operand_format='fp4')
   9  linalg.quantize_int4   rows of signed 4-bit integers, two a byte, one exponent a row (gemm/operand_cells.mojo ROWS OF
                             INTEGER CODES; `int4_rows_pack_native` of the two columns)
  10  linalg.dequantize_int4 their float32 numbers (`int4_rows_unpack_native`)
  11  linalg.matmul_int4     a @ b.T of such rows, or of float32 rows packed by the call (`int4_rows_gemm_native`)
  12  linalg.matmul_mxfp8    a @ b.T of block-scaled rows, ops 3's, or of float32 rows packed by the call (gemm/operand_cells.mojo
                             ROWS OF BLOCKS; `mx_rows_gemm_native`)
  13  linalg.matmul_mxfp4    op 12 with 4-bit elements, op 5's
  14  linalg.to_fp16         op 1 with IEEE binary16 elements: the numbers matmul_fp16 multiplies, as float16
  15  linalg.from_fp16       op 2 with them
  16  linalg.to_fp4          op 1 with 4-bit elements, two a byte, each row of the last axis from a byte on
  17  linalg.from_fp4        op 2 with them

A TABLE AND A LIBRARY UNIT OF ITS OWN (capi/split/unit_operands.mojo: unit `operands`), not more operations of the linear
algebra's entry: that entry (gemm/linalg_fn_entry.mojo) and its operations table are compiled with the float32 product, and an edit
of an FP8 file would rebuild their units and make their verify tests stale (ops 3 .. 6 were there: lane w946; moved here
by lane w954). This file imports the floor (core/), the cells and the two columns' runs; it is the same on every column
and calls its column's run directly (a compile-time choice: no table, no companion entry, no seam).

BOTH NUMERIC MODES run this one computation: nothing here or below reads the mode, and there is no fast-only branch, route
or kernel (AGENTS.md "Separate `fast` at the first divergence": there is no divergence).

THE REQUEST (descriptor; all words borrowed for the call; the generic call keeps the buffers):
  addresses (FP8_FN_ADDRESSES): 0 input 0 (a; x; codes), 1 input 1 (b; scales), 2 from_mxfp8's `values`, the one output
    with a buffer of the call (the caller's dst or the core's; 0: a call lent an array without a dst, answered as a field),
    3 and 4 matmul_int4's exponents, or the block-scaled products' scales, of a and of b (0: not given; dequantize_int4's
    exponents are input 1)
  ints (FP8_FN_INTS): 0 input 0's rank, 1 .. 8 its extents; 9 input 1's rank, 10 .. 17 its extents; 18 19 the inputs'
    dtype words (core/device_write.mojo DEVICE_ARRAY_BIT where an array is lent on the device); 20 transpose_a,
    21 transpose_b; 22 element_a, or the conversions' element (0 None, 1 'e4m3', 2 'e5m2'); 23 element_b; 24 scale_a, or
    from_fp8's scale, or the count of from_mxfp8, from_mxfp4 and dequantize_int4, with 25 its given flag (1 given, 0
    None); 26 scale_b with 27 its flag, or from_fp4's count with its; 28 saturate; 29 the rank of the exponents or scales of
    a (-1: not given), 30 .. 37 their extents, 38 their dtype word; 39 .. 48 the same of b
  floats: none
  result: the handle of the RESULT minted here (the product; codes and scale or scales; values), 0 where the answer is
    written at address 2

CARE: once per call: two shapes of at most eight axes, a handful of compares, the answer's buffer at its real size, one
run, one RESULT. Codes and scales to unpack given as int32 or int64 (a language with no unsigned byte) are converted
once, over the host's cores, and range-checked; the product takes uint8 codes alone. Nothing per element in this file.
State: none."""
from core.device_result import DeviceAnswer
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_f5_shared import (
    F5IntPtr, f5_addr, f5_count, f5_field, f5_fill, f5_ints, f5_mint, f5_rank_shape, f5_shape_text,
)
from core.lent_call import lent_fill
from core.member_convert import member_convert
from core.member_dtypes import (
    MEMBER_F16, MEMBER_F32, MEMBER_I32, MEMBER_I64, MEMBER_U16, MEMBER_U8, member_dtype_bytes,
)
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from core.session_context import sequence_ctx
from gemm.operand_cells import (
    FP8_F32, FP8_SCALE_ONE, OPERAND_I4, operand_code_count, operand_is_integer, operand_max_k, operand_row_elements,
)
from gemm.operand_device import (
    fp8_gemm_native as fp8_gemm_device, int4_rows_gemm_native as int4_gemm_device,
    int4_rows_pack_native as int4_pack_device, int4_rows_unpack_native as int4_unpack_device,
    mx_rows_gemm_native as mx_gemm_device, operand_pack_native as pack_device,
    operand_product_native as operand_product_device, operand_unpack_native as unpack_device,
)
from gemm.host.operand_host import (
    fp8_gemm_native as fp8_gemm_host, int4_rows_gemm_native as int4_gemm_host, int4_rows_pack_native as int4_pack_host,
    int4_rows_unpack_native as int4_unpack_host, mx_rows_gemm_native as mx_gemm_host, operand_pack_native as pack_host,
    operand_product_native as operand_product_host, operand_unpack_native as unpack_host,
)
from gemm.host.mx_host import mx_pack_native as mx_pack_host, mx_unpack_native as mx_unpack_host
from gemm.mx_cells import (
    MX_E2M1, MX_E4M3, MX_E5M2, MX_F16, MX_MAX_COUNT, mx_blocks, mx_code_bytes, mx_least_scale_byte,
)
from gemm.mx_device import mx_pack_native as mx_pack_device, mx_unpack_native as mx_unpack_device
from gemm.product_request import product_request_extents

comptime FP8_FN_ABI = "mojolearn.fp8.functions.v1"
comptime FP8_FN_OPERATION_COUNT = 18
comptime FP8_FN_ADDRESSES = 5
comptime FP8_FN_INTS = 49
comptime FP8_FN_FLOATS = 0
#: The operation list a tool reads (code, public name, the float words' parameter).
comptime FP8_FN_OPERATIONS = "0 matmul_fp8 -;1 to_fp8 -;2 from_fp8 -;3 to_mxfp8 -;4 from_mxfp8 -;5 to_mxfp4 -;6 from_mxfp4 -;7 matmul_fp16 -;8 matmul_fp4 -;9 quantize_int4 -;10 dequantize_int4 -;11 matmul_int4 -;12 matmul_mxfp8 -;13 matmul_mxfp4 -;14 to_fp16 -;15 from_fp16 -;16 to_fp4 -;17 from_fp4 -"

comptime FP8_FN_MATMUL = 0
comptime FP8_FN_TO = 1
comptime FP8_FN_FROM = 2
comptime FP8_FN_TO_MXFP8 = 3
comptime FP8_FN_FROM_MXFP8 = 4
comptime FP8_FN_TO_MXFP4 = 5
comptime FP8_FN_FROM_MXFP4 = 6
comptime FP8_FN_MATMUL_FP16 = 7
comptime FP8_FN_MATMUL_FP4 = 8
comptime FP8_FN_QUANTIZE_INT4 = 9
comptime FP8_FN_DEQUANTIZE_INT4 = 10
comptime FP8_FN_MATMUL_INT4 = 11
comptime FP8_FN_MATMUL_MXFP8 = 12
comptime FP8_FN_MATMUL_MXFP4 = 13
comptime FP8_FN_TO_FP16 = 14
comptime FP8_FN_FROM_FP16 = 15
comptime FP8_FN_TO_FP4 = 16
comptime FP8_FN_FROM_FP4 = 17

#: the address slot of from_mxfp8's `values` (module note)
comptime _A_VALUES = 2
#: the address slots of matmul_int4's exponents, and of the block-scaled products' scales
comptime _A_EXPONENTS_A = 3
comptime _A_EXPONENTS_B = 4

# the request's int slots (module note)
comptime _I_RANK0 = 0
comptime _I_RANK1 = 9
comptime _I_DTYPE0 = 18
comptime _I_DTYPE1 = 19
comptime _I_TRANSPOSE_A = 20
comptime _I_TRANSPOSE_B = 21
comptime _I_ELEMENT_A = 22
comptime _I_ELEMENT_B = 23
comptime _I_SCALE_A = 24
comptime _I_SCALE_A_GIVEN = 25
comptime _I_SCALE_B = 26
comptime _I_SCALE_B_GIVEN = 27
comptime _I_SATURATE = 28
# (from_mxfp8 and from_mxfp4 have no scale parameter: their count stands in scale_a's two words)
comptime _I_COUNT = 24
comptime _I_COUNT_GIVEN = 25
# (from_fp4 has a scale there: its count stands in scale_b's two words)
comptime _I_FP4_COUNT = 26
comptime _I_FP4_COUNT_GIVEN = 27
# the exponents of matmul_int4's operands, the scales of matmul_mxfp8's and matmul_mxfp4's: rank, eight extents, dtype word
comptime _I_EXPONENTS_A = 29
comptime _I_EXPONENTS_B = 39
comptime _I_EXPONENTS_DTYPE = 9  # (from the rank's slot)

comptime _MATMUL = "mojolearn.linalg.matmul_fp8"


def _is_codes(dtype: Int) -> Bool:
    return dtype == MEMBER_U8 or dtype == MEMBER_I32 or dtype == MEMBER_I64


def _kind(who: String, name: String, dtype_word: Int, element: Int) raises -> Int:
    """What operand `name` of the product holds: uint8 codes of its element format (None: 'e4m3'), or float32 numbers,
    which have no element format. An integer array of another width is refused, never read as codes: it may as well hold
    numbers."""
    var dtype = dtype_word & ~DEVICE_ARRAY_BIT
    if dtype == MEMBER_U8:
        return MX_E5M2 if element == 2 else MX_E4M3
    if dtype != MEMBER_F32:
        raise Error("TypeError: " + who + ": " + name + " must be uint8 codes (to_fp8's) or float32 numbers")
    if element != 0:
        raise Error("ValueError: " + who + ": element_" + name + " is given and " + name + " holds float32 numbers:"
            + " an element format belongs to uint8 codes")
    return FP8_F32


def _scale(who: String, name: String, is_codes: Bool, value: Int, given: Int) raises -> Int:
    """The scale byte of a codes operand: the one given, or 127, which stands for 1. Float32 numbers have none."""
    if given == 0:
        return FP8_SCALE_ONE
    if not is_codes:
        raise Error("ValueError: " + who + ": " + name + " is given for float32 numbers: a scale belongs to uint8 codes")
    if value < 0 or value > 255:
        raise Error("ValueError: " + who + ": " + name + " is a byte, 0 to 255 (127 stands for 1, 255 for NaN), got "
            + String(value))
    return value


def _codes_at(address: Int, dtype_word: Int, count: Int, who: String, name: String, mut owned: List[UInt8]) raises -> Int:
    """The address of `count` code bytes: the caller's own, or, given as int32 or int64, `owned`, converted once and
    range-checked, never wrapped. An array lent on the device is uint8 (its schema row reads no other there)."""
    var dtype = dtype_word & ~DEVICE_ARRAY_BIT
    if dtype == MEMBER_U8 or count == 0:
        return address
    owned = List[UInt8](unsafe_uninit_length=max(count, 8))
    try:
        member_convert(address, dtype, count, Int(owned.unsafe_ptr()), MEMBER_U8, 1, count, False)
    except e:
        if not String(e).startswith("OverflowError"):
            raise e
        raise Error("OverflowError: " + who + ": " + name + " holds a value outside 0 to 255")
    return Int(owned.unsafe_ptr())


def _lent(q: F5IntPtr) -> Int:
    """Bit 0: input 0 lies on the device; bit 1: input 1. A CPU library is lent nothing."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return 0
    return (1 if on_device(q[unsafe_offset=_I_DTYPE0]) else 0) | (2 if on_device(q[unsafe_offset=_I_DTYPE1]) else 0)


def _gemm(addresses: List[Int], params: List[Int], there: Int) raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _ = fp8_gemm_host(addresses, params)
    else:
        _ = fp8_gemm_device(addresses, params, there)


def _rounded(addresses: List[Int], params: List[Int], there: Int) raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _ = operand_product_host(addresses, params)
    else:
        _ = operand_product_device(addresses, params, there)


def _pack(addresses: List[Int], params: List[Int], there: Int) raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _ = pack_host(addresses, params)
    else:
        _ = pack_device(addresses, params, there)


def _unpack(addresses: List[Int], params: List[Int], there: Int) raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _ = unpack_host(addresses, params)
    else:
        _ = unpack_device(addresses, params, there)


def _mx_pack(addresses: List[Int], params: List[Int], there: Int) raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _ = mx_pack_host(addresses, params)
    else:
        _ = mx_pack_device(addresses, params, there)


def _mx_unpack(addresses: List[Int], params: List[Int], there: Int) raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _ = mx_unpack_host(addresses, params)
    else:
        _ = mx_unpack_device(addresses, params, there)


def _matmul(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """Op 0 `matmul_fp8(a, b, *, scale_a, scale_b, element_a, element_b, transpose_a, transpose_b, device)`: each of a
    and b uint8 codes with its scale byte and element format, or float32 numbers; one at least is codes. The field
    `product`, float32 (m, n)."""
    var who = String(_MATMUL)
    var ka = _kind(who, String("a"), q[unsafe_offset=_I_DTYPE0], q[unsafe_offset=_I_ELEMENT_A])
    var kb = _kind(who, String("b"), q[unsafe_offset=_I_DTYPE1], q[unsafe_offset=_I_ELEMENT_B])
    if ka == FP8_F32 and kb == FP8_F32:
        raise Error("TypeError: " + who + ": a and b both hold float32 numbers, and one at least must be uint8 codes"
            + " (to_fp8's); linalg.matmul multiplies two float32 arrays")
    var scale_a = _scale(who, String("scale_a"), ka != FP8_F32, q[unsafe_offset=_I_SCALE_A], q[unsafe_offset=_I_SCALE_A_GIVEN])
    var scale_b = _scale(who, String("scale_b"), kb != FP8_F32, q[unsafe_offset=_I_SCALE_B], q[unsafe_offset=_I_SCALE_B_GIVEN])
    var e = _product_extents(who, q)
    var m = e[0]
    var n = e[1]
    var k = e[2]
    var shape: List[Int] = [m, n]
    var cells = m * n
    var lent = _lent(q)
    var fields = List[ResultArray]()
    var a_at = a[unsafe_offset=0]
    var b_at = a[unsafe_offset=1]
    var params: List[Int] = [m, n, k, e[3], ka, kb, scale_a, scale_b]
    if lent == 0 or cells == 0:
        # a host field: every call of the CPU library, a call lent nothing, and a product of no element. The empty sum
        # (k of 0) is zeros and runs nothing
        fields.append(f5_field(String("product"), MEMBER_F32, shape, k == 0))
        if cells > 0 and k > 0:
            _gemm([f5_addr(fields[0]), a_at, b_at], params, 0)
    else:
        # an operand lies on the device: the product is made there and stays (the empty sum: zeros written there)
        var answer = DeviceAnswer(sequence_ctx(), 4 * cells)
        if k == 0:
            lent_fill(answer.address, cells, Float32(0.0))
        else:
            _gemm([answer.address, a_at, b_at], params, 1 | (lent << 1))
        fields.append(answer.field(String("product"), MEMBER_F32, shape))
    f5_mint(fields^, result)


def _product_extents(who: String, q: F5IntPtr) raises -> List[Int]:
    """`[m, n, k, op]` of a product request (ops 0, 7 and 8) at this table's int slots: gemm/product_request.mojo's one
    reading, with its refusals. Once a call."""
    return product_request_extents(who, q, _I_RANK0, _I_RANK1, _I_TRANSPOSE_A, _I_TRANSPOSE_B)


def _matmul_rounded(a: F5IntPtr, q: F5IntPtr, kind: Int, who: String, result: Int) raises:
    """Ops 7 `matmul_fp16(a, b, *, transpose_a, transpose_b, device)` and 8 `matmul_fp4(...)` (lane w970): a and b
    float32 numbers (cast once by the call), each ROUNDED whole to the format `kind` with its one power-of-two scale
    (gemm/operand_cells.mojo), then multiplied with float32 sums: the pack and the product a layer of a multi-layer
    perceptron with that operand format runs. The field `product`, float32 (m, n)."""
    if (q[unsafe_offset=_I_DTYPE0] & ~DEVICE_ARRAY_BIT) != MEMBER_F32 or (q[unsafe_offset=_I_DTYPE1] & ~DEVICE_ARRAY_BIT) != MEMBER_F32:
        raise Error("TypeError: " + who + ": a and b must hold float32 numbers (the function rounds them itself)")
    var e = _product_extents(who, q)
    var m = e[0]
    var n = e[1]
    var k = e[2]
    var shape: List[Int] = [m, n]
    var cells = m * n
    var lent = _lent(q)
    var fields = List[ResultArray]()
    var params: List[Int] = [m, n, k, e[3], kind]
    if lent == 0 or cells == 0:
        fields.append(f5_field(String("product"), MEMBER_F32, shape, k == 0))
        if cells > 0 and k > 0:
            _rounded([f5_addr(fields[0]), a[unsafe_offset=0], a[unsafe_offset=1]], params, 0)
    else:
        var answer = DeviceAnswer(sequence_ctx(), 4 * cells)
        if k == 0:
            lent_fill(answer.address, cells, Float32(0.0))
        else:
            _rounded([answer.address, a[unsafe_offset=0], a[unsafe_offset=1]], params, 1 | (lent << 1))
        fields.append(answer.field(String("product"), MEMBER_F32, shape))
    f5_mint(fields^, result)


def _element(who: String, word: Int) raises -> Int:
    """A conversion's element format from its request word (1 'e4m3', 2 'e5m2')."""
    if word == 1:
        return MX_E4M3
    if word == 2:
        return MX_E5M2
    raise Error("RuntimeError: " + who + ": the request names no element format")


def _scale_field(value: Int) raises -> ResultArray:
    """The scale byte as an int64 field of rank 0: an integer of the calling language. Written by the typed fill, never
    through an address (once a call)."""
    var field = f5_field(String("scale"), MEMBER_I64, List[Int](), True)
    var words: List[Int64] = [Int64(value)]
    f5_fill(field, words)
    return field^


def _last_axis(shape: List[Int], name: String, who: String) raises -> Int:
    """The last axis of an array whose rows are of 4-bit codes, two a byte."""
    if len(shape) == 0:
        raise Error("ValueError: " + who + ": " + name + " must have at least one axis (two codes share a byte along the last "
            + "one)")
    return len(shape) - 1


def _to(a: F5IntPtr, q: F5IntPtr, element: Int, who: String, result: Int) raises:
    """Ops 1 `to_fp8(x, element, *, saturate, device)`, 14 `to_fp16(x, *, saturate, device)` and 16 `to_fp4(x, *, device)`: x of
    any rank (cast once to float32 by the call); the fields `codes` (uint8, or float16 for binary16; x's shape, its last
    extent halved for 4-bit codes) and `scale` (the tensor's one scale byte, an integer)."""
    var shape = f5_rank_shape(q, _I_RANK0, _I_RANK0 + 1)
    var count = f5_count(shape)
    if count == 0:
        raise Error("ValueError: " + who + ": x has no element, shape " + f5_shape_text(shape))
    if count > MX_MAX_COUNT:
        raise Error("ValueError: " + who + ": x holds " + String(count) + " elements; at most 2^30 are packed in one call")
    var saturate = 1 if q[unsafe_offset=_I_SATURATE] != 0 or element == MX_E2M1 else 0  # (a 4-bit element only saturates)
    var params: List[Int] = [count, element, saturate, count]
    if element == MX_E2M1:
        var last = _last_axis(shape, String("x"), who)
        params[3] = shape[last]
        shape[last] = mx_code_bytes(element, shape[last])
    var held = MEMBER_F16 if element == MX_F16 else MEMBER_U8
    var word = List[UInt32](length=1, fill=UInt32(0))
    var word_at = Int(word.unsafe_ptr())
    var fields = List[ResultArray]()
    if _lent(q) == 0:
        fields.append(f5_field(String("codes"), held, shape, False))
        _pack([f5_addr(fields[0]), word_at, a[unsafe_offset=0]], params, 0)
    else:
        # x lies on the device: the codes are made there and stay; whole 64-bit words, as every device answer
        var answer = DeviceAnswer(sequence_ctx(), (f5_count(shape) * member_dtype_bytes(held) + 7) // 8 * 8)
        _pack([answer.address, word_at, a[unsafe_offset=0]], params, 1 | 4)
        fields.append(answer.field(String("codes"), held, shape))
    fields.append(_scale_field(Int(word[0])))
    f5_mint(fields^, result)


def _row_count(q: F5IntPtr, given_slot: Int, count: Int, held: Int, least: Int, bytes: Int, who: String) raises -> Int:
    """The elements of a row of `bytes` code bytes: `count` where int `given_slot` says it was given, which must be `least` or
    `held`; else `held`."""
    if q[unsafe_offset=given_slot] != 0 and (count < least or count > held):
        raise Error("ValueError: " + who + ": count is " + String(count) + ", and rows of "
            + String(bytes) + " code bytes hold " + (String(least) + " or " if least != held else String(""))
            + String(held) + " elements")
    return count if q[unsafe_offset=given_slot] != 0 else held


def _from(a: F5IntPtr, q: F5IntPtr, element: Int, who: String, result: Int) raises:
    """Ops 2 `from_fp8(codes, scale, element, *, device)`, 15 `from_fp16(codes, scale, *, device)` and 17
    `from_fp4(codes, scale, *, count, device)`: the field `values`, float32, codes' shape (4-bit codes: its last extent
    `count`, the elements of a row)."""
    var dtype = q[unsafe_offset=_I_DTYPE0] & ~DEVICE_ARRAY_BIT
    if element == MX_F16:
        if dtype != MEMBER_F16 and dtype != MEMBER_U16:
            raise Error("TypeError: " + who + ": codes must be float16 numbers, or their bits as uint16")
    elif not _is_codes(dtype):
        raise Error("TypeError: " + who + ": codes must be uint8 (int32 and int64 codes are converted once)")
    var scale = _scale(who, String("scale"), True, q[unsafe_offset=_I_SCALE_A], 1)
    if scale < mx_least_scale_byte(element):
        raise Error("ValueError: " + who + ": scale is a byte, 2 to 255 (127 stands for 1, 255 for NaN), got " + String(scale))
    var shape = f5_rank_shape(q, _I_RANK0, _I_RANK0 + 1)
    var held = f5_count(shape)  # the code words
    var cols = held
    if element == MX_E2M1:
        var last = _last_axis(shape, String("codes"), who)
        var bytes = shape[last]
        cols = _row_count(q, _I_FP4_COUNT_GIVEN, q[unsafe_offset=_I_FP4_COUNT], 2 * bytes, max(2 * bytes - 1, 0), bytes, who)
        shape[last] = cols
    var count = f5_count(shape)
    if count > MX_MAX_COUNT:
        raise Error("ValueError: " + who + ": codes holds " + String(count) + " elements; at most 2^30 are unpacked in one"
            + " call")
    var params: List[Int] = [count, element, scale, cols]
    var fields = List[ResultArray]()
    if count == 0 or _lent(q) == 0:
        fields.append(f5_field(String("values"), MEMBER_F32, shape, False))
        if count > 0:
            var owned = List[UInt8]()
            var codes_at = a[unsafe_offset=0]
            if element != MX_F16:
                codes_at = _codes_at(codes_at, q[unsafe_offset=_I_DTYPE0], held, who, String("codes"), owned)
            _unpack([f5_addr(fields[0]), codes_at], params, 0)
            _ = len(owned)  # read through its address above
    else:
        var answer = DeviceAnswer(sequence_ctx(), (4 * count + 7) // 8 * 8)
        _unpack([answer.address, a[unsafe_offset=0]], params, 1 | 2)
        fields.append(answer.field(String("values"), MEMBER_F32, shape))
    f5_mint(fields^, result)


# THE BLOCK-SCALED FORMATS (lane w946; ops 3 .. 6). Both numeric modes serve them: every step is integer arithmetic, so
# there is one answer.


def _mx_extents(q: F5IntPtr, rank_slot: Int, name: String, who: String) raises -> List[Int]:
    """The shape of the input whose rank word is `rank_slot`: at least one axis, and an element."""
    var shape = f5_rank_shape(q, rank_slot, rank_slot + 1)
    if len(shape) == 0:
        raise Error("ValueError: " + who + ": " + name + " must have at least one axis (the blocks lie "
            + "along the last one)")
    if f5_count(shape) == 0:
        # (the words of core/admitted_f32_plan.mojo `admitted_empty_refuse`, not imported: it brings the shared float32
        # admission and its casts into this unit)
        var text = f5_shape_text(shape)
        raise Error("ValueError: mojolearn: " + name + " is empty, shape " + text + ": Found array with 0 "
            + (String("feature(s)") if len(shape) == 2 and shape[0] != 0 else String("sample(s)")) + " (shape=" + text
            + ") while a minimum of 1 is required.")
    return shape^


def _to_mx(a: F5IntPtr, q: F5IntPtr, element: Int, saturate: Int, who: String, result: Int) raises:
    """Ops 3 `to_mxfp8(x, element, *, saturate, device)` and 5 `to_mxfp4(x, *, device)`: x of any rank from 1 (cast once
    to float32 by the call); the fields `codes` and `scales` (uint8), x's shape with its last extent the row's code bytes
    and blocks. `saturate` is 0 for the specification's overflow method (an 8-bit element's only), else 1."""
    var shape = _mx_extents(q, _I_RANK0, String("x"), who)
    var last = len(shape) - 1
    var cols = shape[last]
    var count = f5_count(shape)
    if count > MX_MAX_COUNT:
        raise Error("ValueError: " + who + ": x holds " + String(count) + " elements; at most 2^30 are packed in one call")
    var rows = count // cols
    var code_shape = shape.copy()
    code_shape[last] = mx_code_bytes(element, cols)
    var scale_shape = shape.copy()
    scale_shape[last] = mx_blocks(cols)
    var params: List[Int] = [rows, cols, element, saturate]
    var fields = List[ResultArray]()
    if _lent(q) == 0:
        fields.append(f5_field(String("codes"), MEMBER_U8, code_shape, False))
        fields.append(f5_field(String("scales"), MEMBER_U8, scale_shape, False))
        _mx_pack([f5_addr(fields[0]), f5_addr(fields[1]), a[unsafe_offset=0]], params, 0)
    else:
        # x lies on the device: both answers are made there and stay; whole 64-bit words, as every device answer
        var ctx = sequence_ctx()
        var codes = DeviceAnswer(ctx, (f5_count(code_shape) + 7) // 8 * 8)
        var scales = DeviceAnswer(ctx, (f5_count(scale_shape) + 7) // 8 * 8)
        _mx_pack([codes.address, scales.address, a[unsafe_offset=0]], params, 1 | 2 | 4)
        fields.append(codes.field(String("codes"), MEMBER_U8, code_shape))
        fields.append(scales.field(String("scales"), MEMBER_U8, scale_shape))
    f5_mint(fields^, result)


def _from_mx(a: F5IntPtr, q: F5IntPtr, element: Int, who: String, result: Int) raises:
    """Ops 4 `from_mxfp8(codes, scales, element, *, count, device)` and 6 `from_mxfp4(codes, scales, *, count, device)`:
    `values` (float32), the codes' shape with its last extent the row's elements, which `count` states: one form for both
    widths, though only two 4-bit elements a byte leave a choice. Written at address 2 where the call has a buffer for
    it, else a field of the RESULT."""
    var shape = _mx_extents(q, _I_RANK0, String("codes"), who)
    var given = _mx_extents(q, _I_RANK1, String("scales"), who)
    var last = len(shape) - 1
    var code_count = f5_count(shape)
    var rows = code_count // shape[last]
    var held = 2 * shape[last] if element == MX_E2M1 else shape[last]
    var least = held - 1 if element == MX_E2M1 else held
    var cols = _row_count(q, _I_COUNT_GIVEN, q[unsafe_offset=_I_COUNT], held, least, shape[last], who)
    if rows > MX_MAX_COUNT // cols:
        raise Error("ValueError: " + who + ": codes holds " + String(rows * cols) + " elements; at most 2^30 are unpacked"
            + " in one call")
    shape[last] = cols
    var wanted = shape.copy()
    wanted[last] = mx_blocks(cols)
    _beside_check(given, wanted, String("scales"), _ONE_SCALE, who)
    var owned_codes = List[UInt8]()
    var owned_scales = List[UInt8]()
    var codes = _codes_at(a[unsafe_offset=0], q[unsafe_offset=_I_DTYPE0], code_count, who, String("codes"), owned_codes)
    var scales = _codes_at(a[unsafe_offset=1], q[unsafe_offset=_I_DTYPE1], f5_count(wanted), who, String("scales"), owned_scales)
    var params: List[Int] = [rows, cols, element]
    var lent = _lent(q)
    var fields = List[ResultArray]()
    if a[unsafe_offset=_A_VALUES] != 0:
        _mx_unpack([a[unsafe_offset=_A_VALUES], codes, scales], params, lent << 1)
    elif lent == 0:
        fields.append(f5_field(String("values"), MEMBER_F32, shape, False))
        _mx_unpack([f5_addr(fields[0]), codes, scales], params, 0)
    else:
        var answer = DeviceAnswer(sequence_ctx(), (4 * rows * cols + 7) // 8 * 8)
        _mx_unpack([answer.address, codes, scales], params, 1 | (lent << 1))
        fields.append(answer.field(String("values"), MEMBER_F32, shape))
    _ = len(owned_codes)  # read through their addresses above
    _ = len(owned_scales)
    if len(fields) > 0:
        f5_mint(fields^, result)


# ROWS OF 4-BIT INTEGERS (ops 9 .. 11) and the products of block-scaled rows (12 and 13). One computation in both numeric
# modes: the integers' sums are exact, the others' the float32 product's in its one order.


def _int4_pack(addresses: List[Int], params: List[Int], there: Int) raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _ = int4_pack_host(addresses, params)
    else:
        _ = int4_pack_device(addresses, params, there)


def _int4_unpack(addresses: List[Int], params: List[Int], there: Int) raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _ = int4_unpack_host(addresses, params)
    else:
        _ = int4_unpack_device(addresses, params, there)


def _rows_gemm(addresses: List[Int], params: List[Int], there: Int, integer: Bool) raises:
    """A product of rows of codes: of 4-bit integers, or of block-scaled elements."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _ = int4_gemm_host(addresses, params) if integer else mx_gemm_host(addresses, params)
    else:
        _ = int4_gemm_device(addresses, params, there) if integer else mx_gemm_device(addresses, params, there)


def _matrix_shape(q: F5IntPtr, rank_slot: Int, name: String, who: String) raises -> List[Int]:
    """The shape of an input that is a matrix."""
    var shape = f5_rank_shape(q, rank_slot, rank_slot + 1)
    if len(shape) != 2:
        raise Error("ValueError: " + who + ": " + name + " must have two axes, got shape " + f5_shape_text(shape))
    return shape^


comptime _ONE_EXPONENT: StaticString = "one exponent a row"
comptime _ONE_SCALE: StaticString = "one scale for every 32 elements of a row"


def _beside_check(given: List[Int], wanted: List[Int], name: String, what: StaticString, who: String) raises:
    """The shape of the array that goes beside an array of codes: its exponents or its scales (`what`)."""
    var fits = len(given) == len(wanted)
    if fits:
        for axis in range(len(wanted)):  # small-loop(the array's axes: at most 8)
            fits = fits and given[axis] == wanted[axis]
    if not fits:
        raise Error("ValueError: " + who + ": " + name + " has shape " + f5_shape_text(given) + ", want "
            + f5_shape_text(wanted) + ": " + String(what))


def _quantize_int4(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """Op 9 `quantize_int4(x, *, device)`: x a matrix (cast once to float32 by the call); the fields `codes` (uint8, (rows,
    half the columns rounded up)) and `exponents` (int32, one a row)."""
    var who = String("mojolearn.linalg.quantize_int4")
    _ = _matrix_shape(q, _I_RANK0, String("x"), who)
    var shape = _mx_extents(q, _I_RANK0, String("x"), who)
    if shape[0] > MX_MAX_COUNT // shape[1]:
        raise Error("ValueError: " + who + ": x holds more than 2^30 elements, shape " + f5_shape_text(shape))
    var code_shape: List[Int] = [shape[0], (shape[1] + 1) // 2]
    var exponent_shape: List[Int] = [shape[0]]
    var fields = List[ResultArray]()
    if _lent(q) == 0:
        fields.append(f5_field(String("codes"), MEMBER_U8, code_shape, False))
        fields.append(f5_field(String("exponents"), MEMBER_I32, exponent_shape, False))
        _int4_pack([f5_addr(fields[0]), f5_addr(fields[1]), a[unsafe_offset=0]], shape, 0)
    else:
        # x lies on the device: both answers are made there and stay; whole 64-bit words, as every device answer
        var ctx = sequence_ctx()
        var codes = DeviceAnswer(ctx, (f5_count(code_shape) + 7) // 8 * 8)
        var exponents = DeviceAnswer(ctx, (4 * shape[0] + 7) // 8 * 8)
        _int4_pack([codes.address, exponents.address, a[unsafe_offset=0]], shape, 1 | 2 | 4)
        fields.append(codes.field(String("codes"), MEMBER_U8, code_shape))
        fields.append(exponents.field(String("exponents"), MEMBER_I32, exponent_shape))
    f5_mint(fields^, result)


def _dequantize_int4(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """Op 10 `dequantize_int4(codes, exponents, *, count, device)`: the field `values`, float32, `count` numbers a row (None:
    two a byte)."""
    var who = String("mojolearn.linalg.dequantize_int4")
    _ = _matrix_shape(q, _I_RANK0, String("codes"), who)
    var shape = _mx_extents(q, _I_RANK0, String("codes"), who)
    var rows = shape[0]
    var held = 2 * shape[1]
    _beside_check(f5_rank_shape(q, _I_RANK1, _I_RANK1 + 1), [rows], String("exponents"), _ONE_EXPONENT, who)
    var cols = _row_count(q, _I_COUNT_GIVEN, q[unsafe_offset=_I_COUNT], held, held - 1, shape[1], who)
    if rows > MX_MAX_COUNT // cols:
        raise Error("ValueError: " + who + ": codes holds more than 2^30 elements, shape " + f5_shape_text(shape))
    var owned = List[UInt8]()
    var codes = _codes_at(a[unsafe_offset=0], q[unsafe_offset=_I_DTYPE0], f5_count(shape), who, String("codes"), owned)
    var value_shape: List[Int] = [rows, cols]
    var lent = _lent(q)
    var fields = List[ResultArray]()
    if lent == 0:
        fields.append(f5_field(String("values"), MEMBER_F32, value_shape, False))
        _int4_unpack([f5_addr(fields[0]), codes, a[unsafe_offset=1]], value_shape, 0)
    else:
        var answer = DeviceAnswer(sequence_ctx(), (4 * rows * cols + 7) // 8 * 8)
        _int4_unpack([answer.address, codes, a[unsafe_offset=1]], value_shape, 1 | (lent << 1))
        fields.append(answer.field(String("values"), MEMBER_F32, value_shape))
    _ = len(owned)  # read through its address above
    f5_mint(fields^, result)


def _rows_operand(
    q: F5IntPtr, name: String, rank_slot: Int, dtype_slot: Int, scales_slot: Int, kind: Int, maker: String, who: String
) raises -> List[Int]:
    """`[rows, code bytes a row, numbers a row]` of an operand of a product of rows of codes of kind `kind` (`maker`: the
    function that packs them): uint8 codes with their scales (the last word 0), or float32 numbers."""
    var shape = _matrix_shape(q, rank_slot, name, who)
    var given = q[unsafe_offset=scales_slot] >= 0
    var integer = operand_is_integer(kind)
    var words = String("exponents") if integer else String("scales")
    var beside = name + "_exponents" if integer else "scales_" + name  # (the parameter that holds them)
    if (q[unsafe_offset=dtype_slot] & ~DEVICE_ARRAY_BIT) == MEMBER_U8:
        if not given:
            raise Error("TypeError: " + who + ": " + name + " is uint8 codes; give its " + words + " as " + beside
                + " (the pair (codes, " + words + ") of " + maker + ")")
        var wanted: List[Int] = [shape[0]]
        if not integer:
            wanted.append(mx_blocks(operand_row_elements(kind, shape[1])))
        _beside_check(f5_rank_shape(q, scales_slot, scales_slot + 1), wanted, beside,
                      _ONE_EXPONENT if integer else _ONE_SCALE, who)
        var codes: List[Int] = [shape[0], shape[1], 0]
        return codes^
    if (q[unsafe_offset=dtype_slot] & ~DEVICE_ARRAY_BIT) != MEMBER_F32:
        raise Error("TypeError: " + who + ": " + name + " must be uint8 codes (" + maker + "'s) or float32 numbers")
    if given:
        raise Error("TypeError: " + who + ": " + beside + " goes with uint8 codes in " + name + "; a float32 "
            + name + " is quantized by the call")
    var numbers: List[Int] = [shape[0], operand_code_count(kind, shape[1]), shape[1]]
    return numbers^


def _matmul_rows(a: F5IntPtr, q: F5IntPtr, ka: Int, kb: Int, maker: String, who: String, result: Int) raises:
    """Ops 11 `matmul_int4(a, b, *, device)`, 12 `matmul_mxfp8(a, b, *, element_a, element_b, device)` and 13
    `matmul_mxfp4(a, b, *, device)`: a @ b.T of rows of codes, of kinds `ka` and `kb` (one width of code), each operand codes
    with its exponents or its blocks' scales, or float32 numbers the call rounds. The field `product`, float32 (m, n)."""
    var left = _rows_operand(q, String("a"), _I_RANK0, _I_DTYPE0, _I_EXPONENTS_A, ka, maker, who)
    var right = _rows_operand(q, String("b"), _I_RANK1, _I_DTYPE1, _I_EXPONENTS_B, kb, maker, who)
    var integer = operand_is_integer(ka)
    if left[1] != right[1] or (left[2] != 0 and right[2] != 0 and left[2] != right[2]):
        raise Error("ValueError: " + who + ": the contracted extents differ, a.shape="
            + f5_shape_text(_matrix_shape(q, _I_RANK0, String("a"), who)) + " and b.shape="
            + f5_shape_text(_matrix_shape(q, _I_RANK1, String("b"), who)) + " (the product is a @ b.T"
            + (String("; uint8 codes hold two numbers a byte)") if operand_code_count(ka, 2) == 1 else String(")")))
    var m = left[0]
    var n = right[0]
    var bytes = left[1]
    if integer and operand_row_elements(ka, bytes) > operand_max_k(ka):
        raise Error("ValueError: " + who + ": the contracted extent is " + String(2 * bytes) + ", and a sum of products of "
            + "4-bit integers is exact for at most " + String(operand_max_k(ka)) + " of them")
    if bytes > 0 and max(m, n) > MX_MAX_COUNT // operand_row_elements(ka, bytes):
        raise Error("ValueError: " + who + ": an operand holds more than 2^30 elements")
    var cells = m * n
    var shape: List[Int] = [m, n]
    var there = 0
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var slots: List[Int] = [
            _I_DTYPE0, _I_EXPONENTS_A + _I_EXPONENTS_DTYPE, _I_DTYPE1, _I_EXPONENTS_B + _I_EXPONENTS_DTYPE
        ]
        var given: List[Bool] = [True, left[2] == 0, True, right[2] == 0]
        for k in range(4):  # small-loop(the four arrays)
            if given[k] and on_device(q[unsafe_offset=slots[k]]):
                there |= 2 << k
    var fields = List[ResultArray]()
    var params: List[Int] = [m, n, bytes, left[2], right[2]]
    if not integer:
        params.append(ka)
        params.append(kb)
    if there == 0 or cells == 0:
        fields.append(f5_field(String("product"), MEMBER_F32, shape, bytes == 0))
        if cells > 0 and bytes > 0:
            _rows_gemm([f5_addr(fields[0]), a[unsafe_offset=0], a[unsafe_offset=_A_EXPONENTS_A], a[unsafe_offset=1],
                        a[unsafe_offset=_A_EXPONENTS_B]], params, 0, integer)
    else:
        var answer = DeviceAnswer(sequence_ctx(), (4 * cells + 7) // 8 * 8)
        if bytes == 0:
            lent_fill(answer.address, cells, Float32(0.0))
        else:
            _rows_gemm([answer.address, a[unsafe_offset=0], a[unsafe_offset=_A_EXPONENTS_A], a[unsafe_offset=1],
                        a[unsafe_offset=_A_EXPONENTS_B]], params, 1 | there, integer)
        fields.append(answer.field(String("product"), MEMBER_F32, shape))
    f5_mint(fields^, result)


def fp8_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                    sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.fp8.functions.v1" (module note)."""
    try:
        if na != FP8_FN_ADDRESSES or np != FP8_FN_INTS or nf != FP8_FN_FLOATS or not aa or not pp or not result:
            raise Error("RuntimeError: mojolearn fp8 entry: the request layout differs")
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        var a = f5_ints(aa)
        var q = f5_ints(pp)
        if operation == FP8_FN_MATMUL:
            _matmul(a, q, result)
        elif operation == FP8_FN_TO:
            var who = String("mojolearn.linalg.to_fp8")
            _to(a, q, _element(who, q[unsafe_offset=_I_ELEMENT_A]), who, result)
        elif operation == FP8_FN_FROM:
            var who = String("mojolearn.linalg.from_fp8")
            _from(a, q, _element(who, q[unsafe_offset=_I_ELEMENT_A]), who, result)
        elif operation == FP8_FN_TO_MXFP8:
            var who = String("mojolearn.linalg.to_mxfp8")
            _to_mx(a, q, _element(who, q[unsafe_offset=_I_ELEMENT_A]), 1 if q[unsafe_offset=_I_SATURATE] != 0 else 0, who, result)
        elif operation == FP8_FN_FROM_MXFP8:
            var who = String("mojolearn.linalg.from_mxfp8")
            _from_mx(a, q, _element(who, q[unsafe_offset=_I_ELEMENT_A]), who, result)
        elif operation == FP8_FN_TO_MXFP4:
            _to_mx(a, q, MX_E2M1, 1, String("mojolearn.linalg.to_mxfp4"), result)
        elif operation == FP8_FN_FROM_MXFP4:
            _from_mx(a, q, MX_E2M1, String("mojolearn.linalg.from_mxfp4"), result)
        elif operation == FP8_FN_MATMUL_FP16:
            _matmul_rounded(a, q, MX_F16, String("mojolearn.linalg.matmul_fp16"), result)
        elif operation == FP8_FN_MATMUL_FP4:
            _matmul_rounded(a, q, MX_E2M1, String("mojolearn.linalg.matmul_fp4"), result)
        elif operation == FP8_FN_QUANTIZE_INT4:
            _quantize_int4(a, q, result)
        elif operation == FP8_FN_DEQUANTIZE_INT4:
            _dequantize_int4(a, q, result)
        elif operation == FP8_FN_MATMUL_INT4:
            _matmul_rows(a, q, OPERAND_I4, OPERAND_I4, String("quantize_int4"), String("mojolearn.linalg.matmul_int4"), result)
        elif operation == FP8_FN_MATMUL_MXFP8:
            var who = String("mojolearn.linalg.matmul_mxfp8")
            _matmul_rows(a, q, _element(who, q[unsafe_offset=_I_ELEMENT_A]), _element(who, q[unsafe_offset=_I_ELEMENT_B]),
                         String("to_mxfp8"), who, result)
        elif operation == FP8_FN_MATMUL_MXFP4:
            _matmul_rows(a, q, MX_E2M1, MX_E2M1, String("to_mxfp4"), String("mojolearn.linalg.matmul_mxfp4"), result)
        elif operation == FP8_FN_TO_FP16:
            _to(a, q, MX_F16, String("mojolearn.linalg.to_fp16"), result)
        elif operation == FP8_FN_FROM_FP16:
            _from(a, q, MX_F16, String("mojolearn.linalg.from_fp16"), result)
        elif operation == FP8_FN_TO_FP4:
            _to(a, q, MX_E2M1, String("mojolearn.linalg.to_fp4"), result)
        elif operation == FP8_FN_FROM_FP4:
            _from(a, q, MX_E2M1, String("mojolearn.linalg.from_fp4"), result)
        else:
            raise Error("RuntimeError: mojolearn fp8 entry: unknown operation " + String(operation))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
