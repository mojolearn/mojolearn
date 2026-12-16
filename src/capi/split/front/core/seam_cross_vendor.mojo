# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_cross_vendor.mojo IN A SPLIT BUILD (lane split-seams-a, round 3, 2026-12-08; staged over it by
tools/ops/capi_split.py): the same name through the meta unit's entry (core/split_unit.mojo SPLIT_OP_SEAM;
capi/split/unit_meta.mojo answers with the direct call). Once per loopback verify lane run. Imports no cross_vendor
member."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_META
from core.seam_ids_a import SEAM_CROSS_VENDOR_PORT_WORD


def seam_cross_vendor_port_word(handle: Int) raises -> Int:
    var answer = 0
    var addresses: List[Int] = [Int(UnsafePointer(to=answer))]
    var ints: List[Int] = [handle]
    _ = split_unit_seam(SPLIT_UNIT_META, SEAM_CROSS_VENDOR_PORT_WORD, addresses, ints^)
    return answer
