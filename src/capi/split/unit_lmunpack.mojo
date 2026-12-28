# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A LANGUAGE MODEL'S PACKED TENSORS UNPACKED, a STACK UNIT of the split C library (audit w969a, 2026-12-27: cut out of unit
operands; core/split_unit.mojo): the block-scaled FP8 and FP4 unpacking (gemm/host/mx_host.mojo, gemm/mx_device.mojo) that a
byte language model's load runs a tensor (training/seam_mx_unpack.mojo). Units lmbyte (the host) and nntrain (the device) ask
it; it asks none.

WHY A UNIT. A unit's verify tests are recorded together. In unit operands the tests of a language model given packed tensors
made every edit of the language model record that unit's function tests again, and in the language model's unit an edit of the
formats recorded every one of its tests. Here they are alone: OPT-IN (tools/ops/capi_units.json "lmunpack",
tools/ops/opt_in_units.py). An edit of gemm/mx_*.mojo rebuilds this library and operands.

It serves no member family and no function table. Exports `mjunit_lmunpack_v1` only."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_lmunpack import SEAM_MX_UNPACK_HOST, SEAM_MX_UNPACK_DEVICE
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_not_here, split_unit_fail, split_unit_hello,
)
from core.split_unit_names import SPLIT_UNIT_LMUNPACK
from gemm.host.mx_host import mx_unpack_native
from gemm.mx_device import mx_unpack_into

comptime _U8Buf = MutPointer[DeviceBuffer[DType.uint8], MutUntrackedOrigin]


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """A packed tensor of a model load unpacked, on the host or on the caller's device context, once a tensor: the calls of
    the single form."""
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
    raise split_not_here("lmunpack", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_LMUNPACK, aa, na)
    else:
        raise split_not_here("lmunpack", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_lmunpack_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                       context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
