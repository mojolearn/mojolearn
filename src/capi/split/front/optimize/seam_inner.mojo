# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""optimize/seam_inner.mojo IN A SPLIT BUILD (lane w860, 2026-12-25; staged over it by tools/ops/capi_split.py, overlay
"optimize/seam_inner.mojo", for the front and every unit): the same names, asked of the optimize unit
(capi/split/unit_optimize.mojo answers SEAM_OPTIMIZE_INNER with optimize/inner_run.mojo's run and SEAM_OPTIMIZE_TABLE with the
code address of its own table). The run once per public call that makes one, the table once per function plan. The request
words and the handle's word are the caller's, held past the call. Imports no optimize module."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.seam_ids_series import SEAM_OPTIMIZE_INNER, SEAM_OPTIMIZE_TABLE
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_OPTIMIZE


def seam_optimize_inner(operation: Int, aa: Int, pp: Int, ff: Int, result: Int) raises:
    var addresses: List[Int] = [aa, pp, ff, result]
    var ints: List[Int] = [operation]
    _ = split_unit_seam(SPLIT_UNIT_OPTIMIZE, SEAM_OPTIMIZE_INNER, addresses, ints^)


def seam_optimize_table() raises -> NativeDescriptorCall:
    var code = 0
    var addresses: List[Int] = [Int(UnsafePointer(to=code))]
    var ints = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_OPTIMIZE, SEAM_OPTIMIZE_TABLE, addresses, ints^)
    if code == 0:
        raise Error("RuntimeError: mojolearn core: the optimize unit answered no operation table")
    var entry = UnsafePointer(to=code).bitcast[NativeDescriptorCall]()[]
    _ = code
    return entry
