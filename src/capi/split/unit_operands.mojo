# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REDUCED OPERANDS' UNIT of the split C library (lane w950, 2026-12-26; core/split_unit.mojo): the function table
mojolearn.fp8.functions.v1 (linalg.matmul_fp8, matmul_fp16, matmul_fp4, to_fp8, from_fp8 and the block-scaled to_mxfp8,
from_mxfp8, to_mxfp4, from_mxfp4: gemm/operand_fn_entry.mojo) and nothing else. Its closure is the floor, the
reduced-format files (gemm/operand_cells.mojo, gemm/operand_device.mojo, gemm/host/operand_host.mojo, gemm/mx_cells.mojo,
gemm/mx_device.mojo, gemm/host/mx_host.mojo) and the leaves it shares with linalg's low-bit products (gemm/fold_cell.mojo,
gemm/bf16_kernel.mojo, the float32 product's fold and seams); it holds no table or entry of the float32 product, so an
edit of a reduced-format file rebuilds this library and the reduced-format models' (unit operandsnn) alone. It asks no
other unit and answers two, lmbyte (the host) and nntrain (the device): a byte language model's load of block-scaled tensors runs the same unpacking here
(training/seam_mx_unpack.mojo). No member family. Exports `mjunit_operands_v1` only."""
from core.function_schema_rows_operands import function_schema_rows_operands
from core.member_schema_seam import schema_rows_put
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_SEAM, split_int, split_not_here, split_put_result, split_table_at,
    split_unit_fail, split_unit_hello,
)
from core.split_unit_fn import split_put_function_route
from core.split_unit_names import SPLIT_UNIT_OPERANDS
from decomposition.function_rows_operands import fn_fp8_route_serves, fn_fp8_route
# a model's packed tensors unpacked (training/seam_mx_unpack.mojo's split form asks; its single form makes these calls)
from max.gpu.host import DeviceBuffer, DeviceContext
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.seam_ids_fpeight import SEAM_MX_UNPACK_HOST, SEAM_MX_UNPACK_DEVICE
from gemm.host.mx_host import mx_unpack_native
from gemm.mx_device import mx_unpack_into

comptime _U8Buf = MutPointer[DeviceBuffer[DType.uint8], MutUntrackedOrigin]


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """The calls of other binaries (core/split_unit.mojo SPLIT_OP_SEAM): a packed tensor of a model load unpacked, on the
    host or on the caller's device context, once a tensor; a function's packed rows, twice per function per process (its
    plan's build)."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_MX_UNPACK_HOST:
        var addresses: List[Int] = [split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3)]
        var params: List[Int] = [split_int(pp, np, 4), split_int(pp, np, 5), split_int(pp, np, 6)]
        _ = mx_unpack_native(addresses, params)
        return
    comptime if not MEMBER_ROUTE_COLUMN_HOST:  # (no launch is compiled in a CPU library)
        if seam == SEAM_MX_UNPACK_DEVICE:
            var ctx = MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
            var values = MutPointer[DeviceBuffer[DType.uint32], MutUntrackedOrigin](
                unsafe_from_address=split_int(aa, na, 1))
            var codes = _U8Buf(unsafe_from_address=split_int(aa, na, 2))
            var scales = _U8Buf(unsafe_from_address=split_int(aa, na, 3))
            mx_unpack_into(ctx[], values[], codes[], scales[], split_int(pp, np, 1), split_int(pp, np, 2),
                           split_int(pp, np, 3))
            return
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:
        schema_rows_put(function_schema_rows_operands(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    raise split_not_here("operands", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_fp8_route_serves(table[]):
        split_put_function_route(route_at, fn_fp8_route(table[]))
    else:
        raise split_not_here("operands", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_OPERANDS, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    else:
        raise split_not_here("operands", "operation " + String(operation) + " (it holds no member family)")


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_operands_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                  context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
