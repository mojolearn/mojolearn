# SPDX-License-Identifier: Apache-2.0
"""core/seam_meta.mojo IN A SPLIT BUILD (lane split-seams-a, round 3, 2026-12-08; staged over it by
tools/ops/capi_split.py): the same names, each call made through the meta unit's entry (core/split_unit.mojo
SPLIT_OP_SEAM; capi/split/unit_meta.mojo answers with the direct call). Once per lane run, construction or admission
(the single form's note); the unit is opened at its first use and kept, then each call is one acquire load and one
indirect call. Imports no meta module."""
from core.split_unit import split_unit_seam
from core.split_unit_map import SPLIT_UNIT_META
from core.seam_ids_a import SEAM_CROSS_VENDOR_PORT_WORD


def seam_cross_vendor_port_word(handle: Int) raises -> Int:
    var answer = 0
    var addresses: List[Int] = [Int(UnsafePointer(to=answer))]
    var ints: List[Int] = [handle]
    _ = split_unit_seam(SPLIT_UNIT_META, SEAM_CROSS_VENDOR_PORT_WORD, addresses, ints^)
    return answer
