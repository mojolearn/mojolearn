# SPDX-License-Identifier: Apache-2.0
"""THE STATS UNIT'S ANSWER TO THE PKPD TABLE SEAM (lane untangle2-map, 2026-12-09; asked by capi/split/unit_stats.mojo
`_seam`): the split form of pkpd/seam_pkpd.mojo asks for this column's pkpd operations table (layout:
core/seam_ids_map.mojo SEAM_STATS_PKPD_ENTRY), answered with the code address of the same table the single form
names. Each table is referenced only on its column (THE COLUMN GUARD of capi/split/unit_nbr.mojo: a host build would
elaborate device code). Once per function plan."""
from core.split_unit import split_int
from core.native_descriptor_abi import NativeDescriptorCall
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.seam_ids_map import SEAM_STATS_PKPD_ENTRY
from pkpd.pkpd_host import pkpd_host_v1
from pkpd.pkpd_device import pkpd_device_v1


def _code_of(entry: NativeDescriptorCall) -> Int:
    """The code address of a thin C entry (core/split_unit.mojo `_split_locate`'s form)."""
    var held = entry
    var code = UnsafePointer(to=held).bitcast[Int]()[]
    _ = held
    return code


def pkpd_seam_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """True when `seam` is the pkpd table seam (answered: the entry's code address written into the caller's word);
    False otherwise."""
    if seam != SEAM_STATS_PKPD_ENTRY:
        return False
    var at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        at[] = _code_of(pkpd_host_v1)
    else:
        at[] = _code_of(pkpd_device_v1)
    return True
