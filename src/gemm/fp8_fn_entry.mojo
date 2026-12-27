# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED FUNCTION ENTRY OF THE FP8 OPERANDS (lane w950, 2026-12-26; docs/plans/OPEN_WORK_0.9.2.md section E1c): the
table mojolearn.fp8.functions.v1, which the generic C function call (core/function_call.mojo) reaches through the route
row of decomposition/function_rows_fp8.mojo. The definition of an FP8 operand and the one body of the product are
gemm/fp8_cells.mojo's; here are the shapes, the refusals and where the words lie.

  op  public function        what it runs on this library's column
   0  linalg.matmul_fp8      the product (gemm/host/fp8_host.mojo, gemm/fp8_device.mojo `fp8_gemm_native`)
   1  linalg.to_fp8          the tensor's pack (`fp8_pack_native`)
   2  linalg.from_fp8        the tensor's unpack (`fp8_unpack_native`)

A TABLE AND A LIBRARY UNIT OF ITS OWN (capi/split/unit_fp8.mojo), not three more operations of the linear algebra's
entry: that entry (gemm/linalg_fn_entry.mojo) and its operations table are compiled with the float32 product, and an edit
of an FP8 file would rebuild their units and make their verify tests stale. This file imports the floor (core/), the cells
and the two columns' runs; it is the same on every column and calls its column's run directly (a compile-time choice:
no table, no companion entry, no seam).

BOTH NUMERIC MODES run this one computation: nothing here or below reads the mode, and there is no fast-only branch, route
or kernel (AGENTS.md "Separate `fast` at the first divergence": there is no divergence).

THE REQUEST (descriptor; all words borrowed for the call; the generic call keeps the buffers):
  addresses (FP8_FN_ADDRESSES): 0 input 0 (a; x; codes), 1 input 1 (b)
  ints (FP8_FN_INTS): 0 input 0's rank, 1 .. 8 its extents; 9 input 1's rank, 10 .. 17 its extents; 18 19 the inputs'
    dtype words (core/device_write.mojo DEVICE_ARRAY_BIT where an array is lent on the device); 20 transpose_a,
    21 transpose_b; 22 element_a, or the conversions' element (0 None, 1 'e4m3', 2 'e5m2'); 23 element_b; 24 scale_a, or
    from_fp8's scale, with 25 its given flag (1 given, 0 None); 26 scale_b with 27 its flag; 28 saturate
  floats: none
  result: the handle of the RESULT minted here (the product; codes and scale; values)

CARE: once per call: two shapes of at most eight axes, a handful of compares, the answer's buffer at its real size, one
run, one RESULT. Codes given as int32 or int64 (a language with no unsigned byte) are converted once, over the host's
cores, and range-checked. Nothing per element in this file. State: none."""
from core.device_result import DeviceAnswer
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_f5_shared import F5IntPtr, f5_addr, f5_count, f5_field, f5_ints, f5_mint, f5_rank_shape, f5_shape_text
from core.lent_call import lent_fill
from core.member_convert import member_convert
from core.member_dtypes import MEMBER_F32, MEMBER_I32, MEMBER_I64, MEMBER_U8
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from core.session_context import sequence_ctx
from gemm.contract import OP_NN, OP_NT, OP_TN
from gemm.fp8_cells import FP8_F32, FP8_SCALE_ONE
from gemm.fp8_device import (
    fp8_gemm_native as fp8_gemm_device, fp8_pack_native as fp8_pack_device, fp8_unpack_native as fp8_unpack_device,
)
from gemm.host.fp8_host import (
    fp8_gemm_native as fp8_gemm_host, fp8_pack_native as fp8_pack_host, fp8_unpack_native as fp8_unpack_host,
)
from gemm.mx_cells import MX_E4M3, MX_E5M2, MX_MAX_COUNT

comptime FP8_FN_ABI = "mojolearn.fp8.functions.v1"
comptime FP8_FN_OPERATION_COUNT = 3
comptime FP8_FN_ADDRESSES = 2
comptime FP8_FN_INTS = 29
comptime FP8_FN_FLOATS = 0
#: The operation list a tool reads (code, public name, the float words' parameter).
comptime FP8_FN_OPERATIONS = "0 matmul_fp8 -;1 to_fp8 -;2 from_fp8 -"

comptime FP8_FN_MATMUL = 0
comptime FP8_FN_TO = 1
comptime FP8_FN_FROM = 2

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

comptime _MATMUL = "mojolearn.linalg.matmul_fp8"
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


def _bool_text(v: Bool) -> String:
    return String("True") if v else String("False")


def _is_codes(dtype: Int) -> Bool:
    return dtype == MEMBER_U8 or dtype == MEMBER_I32 or dtype == MEMBER_I64


def _kind(who: String, name: String, dtype_word: Int, element: Int) raises -> Int:
    """What operand `name` of the product holds: codes of its element format (None: 'e4m3'), or float32 numbers, which
    have no element format."""
    var dtype = dtype_word & ~DEVICE_ARRAY_BIT
    if _is_codes(dtype):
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
    return (1 if on_device(q[_I_DTYPE0]) else 0) | (2 if on_device(q[_I_DTYPE1]) else 0)


def _gemm(addresses: List[Int], params: List[Int], there: Int) raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _ = fp8_gemm_host(addresses, params)
    else:
        _ = fp8_gemm_device(addresses, params, there)


def _pack(addresses: List[Int], params: List[Int], there: Int) raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _ = fp8_pack_host(addresses, params)
    else:
        _ = fp8_pack_device(addresses, params, there)


def _unpack(addresses: List[Int], params: List[Int], there: Int) raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _ = fp8_unpack_host(addresses, params)
    else:
        _ = fp8_unpack_device(addresses, params, there)


def _matmul(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """Op 0 `matmul_fp8(a, b, *, scale_a, scale_b, element_a, element_b, transpose_a, transpose_b, device)`: each of a
    and b uint8 codes with its scale byte and element format, or float32 numbers; one at least is codes. The field
    `product`, float32 (m, n)."""
    var who = String(_MATMUL)
    var ka = _kind(who, String("a"), q[_I_DTYPE0], q[_I_ELEMENT_A])
    var kb = _kind(who, String("b"), q[_I_DTYPE1], q[_I_ELEMENT_B])
    if ka == FP8_F32 and kb == FP8_F32:
        raise Error("TypeError: " + who + ": a and b both hold float32 numbers, and one at least must be uint8 codes"
            + " (to_fp8's); linalg.matmul multiplies two float32 arrays")
    var scale_a = _scale(who, String("scale_a"), ka != FP8_F32, q[_I_SCALE_A], q[_I_SCALE_A_GIVEN])
    var scale_b = _scale(who, String("scale_b"), kb != FP8_F32, q[_I_SCALE_B], q[_I_SCALE_B_GIVEN])
    var sa = f5_rank_shape(q, _I_RANK0, _I_RANK0 + 1)
    var sb = f5_rank_shape(q, _I_RANK1, _I_RANK1 + 1)
    if len(sa) != 2 or len(sb) != 2:
        raise Error("ValueError: " + who + ": a and b must each have two axes, got a.shape=" + f5_shape_text(sa)
            + " and b.shape=" + f5_shape_text(sb))
    var ta = q[_I_TRANSPOSE_A] != 0
    var tb = q[_I_TRANSPOSE_B] != 0
    if ta and tb:
        raise Error("ValueError: " + who + ": transpose_a and transpose_b together is not one of the three products"
            + " served (a @ b, a @ b.T, a.T @ b); write (b @ a).T with the flags swapped")
    var op = OP_NN
    var m = sa[0]
    var k = sa[1]
    var kb_extent = sb[0]
    var n = sb[1]
    if ta:
        op = OP_TN
        k = sa[0]
        m = sa[1]
    elif tb:
        op = OP_NT
        n = sb[0]
        kb_extent = sb[1]
    if k != kb_extent:
        raise Error("ValueError: " + who + ": the contracted extents differ, a gives " + String(k) + " and b gives "
            + String(kb_extent) + " (a.shape=" + f5_shape_text(sa) + ", b.shape=" + f5_shape_text(sb) + ", transpose_a="
            + _bool_text(ta) + ", transpose_b=" + _bool_text(tb) + ")")
    if m > 0 and n > 0 and k > 0 and (m > MX_MAX_COUNT // n or m > MX_MAX_COUNT // k or n > MX_MAX_COUNT // k):
        raise Error("ValueError: " + who + ": the product and each operand hold at most 2^30 elements, got a.shape="
            + f5_shape_text(sa) + " and b.shape=" + f5_shape_text(sb))
    var shape: List[Int] = [m, n]
    var cells = m * n
    var lent = _lent(q)
    var fields = List[ResultArray]()
    # codes given as int32 or int64 on the host are converted once (an operand lent on the device is uint8)
    var owned_a = List[UInt8]()
    var owned_b = List[UInt8]()
    var a_at = a[0]
    var b_at = a[1]
    if cells > 0 and k > 0:
        if ka != FP8_F32 and (lent & 1) == 0:
            a_at = _codes_at(a[0], q[_I_DTYPE0], m * k, who, String("a"), owned_a)
        if kb != FP8_F32 and (lent & 2) == 0:
            b_at = _codes_at(a[1], q[_I_DTYPE1], n * k, who, String("b"), owned_b)
    var params: List[Int] = [m, n, k, op, ka, kb, scale_a, scale_b]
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
    _ = len(owned_a)  # read through their addresses above
    _ = len(owned_b)
    f5_mint(fields^, result)


def _element(who: String, word: Int) raises -> Int:
    """A conversion's element format from its request word (1 'e4m3', 2 'e5m2')."""
    if word == 1:
        return MX_E4M3
    if word == 2:
        return MX_E5M2
    raise Error("RuntimeError: " + who + ": the request names no element format")


def _scale_field(value: Int) -> ResultArray:
    """The scale byte as an int64 field of rank 0: an integer of the calling language."""
    var data = List[UInt8](length=8, fill=UInt8(0))
    _I64P(unsafe_from_address=Int(data.unsafe_ptr()))[] = Int64(value)
    return ResultArray(String("scale"), MEMBER_I64, 0, 1, 0, data^)


def _to(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """Op 1 `to_fp8(x, element, *, saturate, device)`: x of any rank (cast once to float32 by the call); the fields `codes`
    (uint8, x's shape) and `scale` (the tensor's one scale byte, an integer)."""
    var who = String("mojolearn.linalg.to_fp8")
    var element = _element(who, q[_I_ELEMENT_A])
    var shape = f5_rank_shape(q, _I_RANK0, _I_RANK0 + 1)
    var count = f5_count(shape)
    if count == 0:
        raise Error("ValueError: " + who + ": x has no element, shape " + f5_shape_text(shape))
    if count > MX_MAX_COUNT:
        raise Error("ValueError: " + who + ": x holds " + String(count) + " elements; at most 2^30 are packed in one call")
    var saturate = 1 if q[_I_SATURATE] != 0 else 0
    var word = List[UInt32](length=1, fill=UInt32(0))
    var word_at = Int(word.unsafe_ptr())
    var fields = List[ResultArray]()
    if _lent(q) == 0:
        fields.append(f5_field(String("codes"), MEMBER_U8, shape, False))
        _pack([f5_addr(fields[0]), word_at, a[0]], [count, element, saturate], 0)
    else:
        # x lies on the device: the codes are made there and stay; whole 64-bit words, as every device answer
        var answer = DeviceAnswer(sequence_ctx(), (count + 7) // 8 * 8)
        _pack([answer.address, word_at, a[0]], [count, element, saturate], 1 | 4)
        fields.append(answer.field(String("codes"), MEMBER_U8, shape))
    fields.append(_scale_field(Int(word[0])))
    f5_mint(fields^, result)


def _from(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """Op 2 `from_fp8(codes, scale, element, *, device)`: the field `values`, float32, codes' shape."""
    var who = String("mojolearn.linalg.from_fp8")
    var element = _element(who, q[_I_ELEMENT_A])
    var dtype = q[_I_DTYPE0] & ~DEVICE_ARRAY_BIT
    if not _is_codes(dtype):
        raise Error("TypeError: " + who + ": codes must be uint8 (int32 and int64 codes are converted once)")
    var scale = _scale(who, String("scale"), True, q[_I_SCALE_A], 1)
    var shape = f5_rank_shape(q, _I_RANK0, _I_RANK0 + 1)
    var count = f5_count(shape)
    if count > MX_MAX_COUNT:
        raise Error("ValueError: " + who + ": codes holds " + String(count) + " elements; at most 2^30 are unpacked in one"
            + " call")
    var fields = List[ResultArray]()
    if count == 0 or _lent(q) == 0:
        fields.append(f5_field(String("values"), MEMBER_F32, shape, False))
        if count > 0:
            var owned = List[UInt8]()
            var codes_at = _codes_at(a[0], q[_I_DTYPE0], count, who, String("codes"), owned)
            _unpack([f5_addr(fields[0]), codes_at], [count, element, scale], 0)
            _ = len(owned)  # read through its address above
    else:
        var answer = DeviceAnswer(sequence_ctx(), 4 * count)
        _unpack([answer.address, a[0]], [count, element, scale], 1 | 2)
        fields.append(answer.field(String("values"), MEMBER_F32, shape))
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
            _to(a, q, result)
        elif operation == FP8_FN_FROM:
            _from(a, q, result)
        else:
            raise Error("RuntimeError: mojolearn fp8 entry: unknown operation " + String(operation))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
