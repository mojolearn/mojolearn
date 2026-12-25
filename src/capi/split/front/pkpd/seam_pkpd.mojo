# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""pkpd/seam_pkpd.mojo IN A SPLIT BUILD (lane untangle2-map, 2026-12-09; staged over it by tools/ops/capi_split.py,
overlay "pkpd/seam_pkpd.mojo"): the same name, the entry's code address asked of the pharma unit (core/split_unit.mojo
SPLIT_OP_SEAM, id core/seam_ids_map.mojo SEAM_STATS_PKPD_ENTRY; pkpd/seam_pkpd_answer.mojo answers with the address of
its own compiled table). Once per function plan (the single form's note): one unit call with two small request lists;
the plan keeps the entry. Imports no pkpd module."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_PHARMA
from core.seam_ids_map import SEAM_STATS_PKPD_ENTRY


def seam_pkpd_entry() raises -> NativeDescriptorCall:
    var code = 0
    var addresses: List[Int] = [Int(UnsafePointer(to=code))]
    var ints = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_PHARMA, SEAM_STATS_PKPD_ENTRY, addresses, ints^)
    if code == 0:
        raise Error("RuntimeError: mojolearn core: the pharma unit answered no pkpd operations table")
    var entry = UnsafePointer(to=code).bitcast[NativeDescriptorCall]()[]
    _ = code
    return entry
