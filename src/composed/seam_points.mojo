# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ENTRY OF A SAVED PROGRAM'S LAUNCHES, HANDED OUT (lane w1474): composed/points.mojo `points_entry_v1` on this library's column, for the families
whose launch evaluates a caller's program at many points and does nothing else, which compile no evaluator for it.

In the single library this is the direct reference. A split build stages capi/split/front/composed/seam_points.mojo over this file: the same name,
one call of the composed unit, which answers SEAM_COMPOSED_POINTS with the entry's address.

COST (Care): once per call of the family's function; each launch is then one indirect call (core/points_ask.mojo `points_launch`), its request on
the caller's frame."""
from composed.points import points_entry_v1
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall
# the id the split form and the composed unit use (imported here too so tools/ops/capi_split.py's staging walk stages it)
from core.seam_ids_composed import SEAM_COMPOSED_POINTS


@always_inline
def seam_points() raises -> NativeDescriptorCall:
    """The entry on this column."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var call: NativeDescriptorCall = points_entry_v1[False]
        return call
    else:
        var call: NativeDescriptorCall = points_entry_v1[True]
        return call
