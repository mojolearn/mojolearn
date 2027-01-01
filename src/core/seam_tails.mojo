# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DISTRIBUTIONS' METHOD LOOPS, HANDED OUT (lane w822, 2026-12-24). The tail table (core/special_tails_host.mojo,
core/special_tails_device.mojo) holds one compiled loop, and on a GPU column one kernel, per distribution and method family.
The summaries' quantiles and draws (core/stats_dist_host.mojo, core/stats_dist_device.mojo) run the same loops and name them
here by the range of their law (core/law_ranges.mojo). In the single library these are the entries themselves, inlined.

SPLIT BUILD: tools/ops/capi_units.json stages capi/split/front/core/seam_tails.mojo over this file: the same names, each
entry's address asked of the unit of its range once per process and section.

COST (Care): asked once per answered array of a public call; an entry runs the whole array."""
from core.dist_method_loop import NoTeam
from core.law_further import FurtherLaws
from core.law_last import LastLaws
from core.law_maps import MapsOf
from core.law_maps_first import FirstMaps
from core.law_maps_more import MoreMaps
from core.law_ranges import LAW_RANGE_FIRST, LAW_RANGE_FURTHER, LAW_RANGES
from core.law_six import SixLaws
from core.native_descriptor_abi import NativeDescriptorCall
from core.special_tails_device import dist_method_device_v1
from core.special_tails_host import dist_method_host_v1
from core.special_tails_range import BlockRange


@always_inline
def seam_dist_method_host[RANGE: Int]() raises -> NativeDescriptorCall:
    """One method of one distribution of the range over an array, across the host's cores."""
    comptime assert RANGE < LAW_RANGES, "no such range of the laws"
    comptime if RANGE == LAW_RANGE_FIRST:
        return dist_method_host_v1[RANGE, SixLaws, FurtherLaws]
    elif RANGE == LAW_RANGE_FURTHER:
        return dist_method_host_v1[RANGE, MapsOf[FirstMaps], MapsOf[MoreMaps]]
    else:
        return dist_method_host_v1[RANGE, LastLaws, LastLaws]


@always_inline
def seam_dist_method_device[RANGE: Int]() raises -> NativeDescriptorCall:
    """The same on a GPU column: the operands up, one launch, the answer down."""
    comptime assert RANGE < LAW_RANGES, "no such range of the laws"
    comptime if RANGE == LAW_RANGE_FIRST:
        return dist_method_device_v1[RANGE, SixLaws, FurtherLaws, NoTeam]
    elif RANGE == LAW_RANGE_FURTHER:
        return dist_method_device_v1[RANGE, MapsOf[FirstMaps], MapsOf[MoreMaps], NoTeam]
    else:
        return dist_method_device_v1[RANGE, LastLaws, LastLaws, BlockRange]
