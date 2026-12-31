# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED FUNCTION ENTRY OF THE BINARY64 PRODUCT (lane w970, 2026-12-27; docs/plans/OPEN_WORK_0.9.2.md section E1c):
the table mojolearn.fp64.functions.v1, which the generic C function call (core/function_call.mojo) reaches through the
route row of decomposition/function_rows_doubles.mojo. The definition of the product and its one body are
gemm/f64_cells.mojo's; here are the shapes, the refusals and the answer's field.

  op  public function        what it runs on this library's column
   0  linalg.matmul_fp64     the product (gemm/host/f64_host.mojo, gemm/f64_device.mojo `f64_gemm_native`)

A TABLE AND A LIBRARY UNIT OF ITS OWN (capi/split/unit_doubles.mojo: unit `doubles`): its closure
holds the float64 words and their software arithmetic (core/d64_words.mojo, core/soft_f64.mojo),
which no file of the reduced operand formats or of the float32 product imports, so an edit of the soft arithmetic
rebuilds this library and neither of those, and an edit of those rebuilds nothing here. This file imports the floor
(core/), the request's shape reader, the cells and the two columns' runs; it is the same on every column and calls its
column's run directly (a compile-time choice: no table, no companion entry, no seam).

BOTH NUMERIC MODES run this one computation: nothing here reads the mode, and there is no fast-only branch, route or
kernel.

THE REQUEST (descriptor; all words borrowed for the call):
  addresses (FP64_FN_ADDRESSES): 0 a, 1 b, host binary64 words, or on the device binary64 or float32 ones (the dtype word)
  ints (FP64_FN_INTS): 0 a's rank, 1 .. 8 its extents; 9 b's rank, 10 .. 17 its extents; 18 19 the inputs' dtype words;
    20 transpose_a, 21 transpose_b
  floats: none
  result: the handle of the RESULT minted here (the field `product`, float64 (m, n))

CARE: once per call: two shapes of at most eight axes, a handful of compares, the answer's buffer at its real size, one
run, one RESULT. Nothing per element in this file. State: none."""
from core.device_lent import LentAnswers
from core.fn_f5_shared import F5IntPtr, f5_addr, f5_field, f5_ints, f5_mint
from core.lent_operand import LENT_RECAST, lent_bit
from core.member_dtypes import MEMBER_DTYPE_MASK, MEMBER_F32, MEMBER_F64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from gemm.f64_device import f64_gemm_native as f64_gemm_device
from gemm.host.f64_host import f64_gemm_native as f64_gemm_host
from gemm.product_request import product_request_extents

comptime FP64_FN_ABI = "mojolearn.fp64.functions.v1"
comptime FP64_FN_OPERATION_COUNT = 1
comptime FP64_FN_ADDRESSES = 2
comptime FP64_FN_INTS = 22
comptime FP64_FN_FLOATS = 0
#: The operation list a tool reads (code, public name, the float words' parameter).
comptime FP64_FN_OPERATIONS = "0 matmul_fp64 -"

comptime FP64_FN_MATMUL = 0

# the request's int slots (module note)
comptime _I_RANK0 = 0
comptime _I_RANK1 = 9
comptime _I_DTYPE0 = 18
comptime _I_DTYPE1 = 19
comptime _I_TRANSPOSE_A = 20
comptime _I_TRANSPOSE_B = 21


def _gemm(addresses: List[Int], params: List[Int], lent: Int) raises:
    """`lent` 0: host operands and a host answer; else the operands that lie on the device, and the answer there."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _ = f64_gemm_host(addresses, params)
    else:
        _ = f64_gemm_device(addresses, params, lent, lent != 0)


def _lent_of(dtype: Int, slot: Int, who: String) raises -> Int:
    """The lent word's bits of operand `slot` with this dtype word (core/lent_operand.mojo): 0 for a host array, which the
    call cast to float64; a float32 one on the device is widened there."""
    var kind = dtype & MEMBER_DTYPE_MASK
    var lent = lent_bit(dtype, slot)
    if kind != MEMBER_F64 and (lent == 0 or kind != MEMBER_F32):
        raise Error("TypeError: " + who + ": a and b must hold float64 numbers")
    return lent | (lent << LENT_RECAST if kind == MEMBER_F32 else 0)


def _matmul(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """Op 0 `matmul_fp64(a, b, *, transpose_a, transpose_b, device)`: a and b float64 numbers (cast once by the call; one
    that lies on the device is read there and the product stays there). The field `product`, float64 (m, n). The empty sum
    (a contracted extent of 0) is zeros and runs nothing."""
    var who = String("mojolearn.linalg.matmul_fp64")
    var lent = _lent_of(q[unsafe_offset=_I_DTYPE0], 0, who) | _lent_of(q[unsafe_offset=_I_DTYPE1], 1, who)
    var e = product_request_extents(who, q, _I_RANK0, _I_RANK1, _I_TRANSPOSE_A, _I_TRANSPOSE_B)
    var m = e[0]
    var n = e[1]
    var k = e[2]
    var shape: List[Int] = [m, n]
    var fields = List[ResultArray]()
    if lent != 0 and m * n > 0 and k > 0:
        var answers = LentAnswers(True)
        var product = answers.make(String("product"), MEMBER_F64, shape, 8 * m * n, 0)
        _gemm([product, a[unsafe_offset=0], a[unsafe_offset=1]], [m, n, k, e[3]], lent)
        answers.give_into(fields)
        f5_mint(fields^, result)
        return
    fields.append(f5_field(String("product"), MEMBER_F64, shape, k == 0))
    if m * n > 0 and k > 0:
        _gemm([f5_addr(fields[0]), a[unsafe_offset=0], a[unsafe_offset=1]], [m, n, k, e[3]], 0)
    f5_mint(fields^, result)


def fp64_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                     sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.fp64.functions.v1" (module note)."""
    try:
        if na != FP64_FN_ADDRESSES or np != FP64_FN_INTS or nf != FP64_FN_FLOATS or not aa or not pp or not result:
            raise Error("RuntimeError: mojolearn fp64 entry: the request layout differs")
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        var a = f5_ints(aa)
        var q = f5_ints(pp)
        if operation == FP64_FN_MATMUL:
            _matmul(a, q, result)
        else:
            raise Error("RuntimeError: mojolearn fp64 entry: unknown operation " + String(operation))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
