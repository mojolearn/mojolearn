# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""training/seam_mx_unpack.mojo IN A SPLIT BUILD (audit w965a, 2026-12-27; staged over it by tools/ops/capi_split.py,
overlay in tools/ops/capi_units.json): the same names, each one call of the FP8 functions' unit
(capi/split/unit_fpeight.mojo answers with the direct call on the caller's addresses), so the unit that holds the byte
language model compiles no block-scaled conversion. The unit is opened at its first use and kept. Imports no family or
stack module."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.seam_ids_fpeight import SEAM_MX_UNPACK_HOST, SEAM_MX_UNPACK_DEVICE
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_OPERANDS


def seam_mx_unpack_host(values: Int, codes: Int, scales: Int, rows: Int, cols: Int, element: Int) raises:
    var addresses = List[Int]()
    var ints: List[Int] = [values, codes, scales, rows, cols, element]
    _ = split_unit_seam(SPLIT_UNIT_OPERANDS, SEAM_MX_UNPACK_HOST, addresses, ints^)


def seam_mx_unpack_device(
    ctx: DeviceContext, mut values: DeviceBuffer[DType.uint32], mut codes: DeviceBuffer[DType.uint8],
    mut scales: DeviceBuffer[DType.uint8], rows: Int, cols: Int, element: Int,
) raises:
    var addresses: List[Int] = [Int(UnsafePointer(to=ctx)), Int(UnsafePointer(to=values)), Int(UnsafePointer(to=codes)),
                                Int(UnsafePointer(to=scales))]
    var ints: List[Int] = [rows, cols, element]
    _ = split_unit_seam(SPLIT_UNIT_OPERANDS, SEAM_MX_UNPACK_DEVICE, addresses, ints^)
    _ = ctx  # read through their addresses by the unit
    _ = values
    _ = codes
    _ = scales
