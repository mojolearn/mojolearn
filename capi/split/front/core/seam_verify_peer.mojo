# SPDX-License-Identifier: Apache-2.0
"""core/seam_verify_peer.mojo IN A SPLIT BUILD (sub-lane split-verify; staged over it by tools/ops/capi_split.py): the
CrossVendor Coordinator's bound-port word asked of the meta unit, which holds the CrossVendor family (p1c). Once per
loopback verify lane run. Imports no family."""
from core.split_unit import split_unit_seam
from core.split_unit_map import SPLIT_UNIT_META
from core.split_verify import SEAM_VERIFY_PEER_PORT_WORD


def seam_cross_vendor_port_word(server: Int) raises -> Int:
    var addresses = List[Int]()
    var ints: List[Int] = [server]
    return split_unit_seam(SPLIT_UNIT_META, SEAM_VERIFY_PEER_PORT_WORD, addresses, ints^)
