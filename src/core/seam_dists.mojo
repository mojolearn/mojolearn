# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DISTRIBUTIONS' SUMMARY LOOPS, HANDED OUT (lane w822, 2026-12-24): the mean .. entropy of one law over an array of
parameters, as the distribution objects' steps run them (core/dist_law_host.mojo, core/dist_law_device.mojo). In the single
library these are the summaries' own entries, one per range of the laws (core/law_ranges.mojo).

SPLIT BUILD: tools/ops/capi_units.json stages capi/split/front/core/seam_dists.mojo over this file: the same names, each
entry's address asked of the unit of its range once per process and section.

COST (Care): asked once per range of the laws per run of an object's method, which keeps the answer (core/dist_law_host.mojo
`SummaryLoops`); then one call per summary step, which runs a whole array. No such step stands in a search
(core/dist_law_run.mojo: the two repeats hold a law's tails, quantiles and densities only). The law comes with the call, so its
range is chosen at run time."""
from core.law_further import FurtherLaws
from core.law_last import LastLaws
from core.law_maps import MapsOf
from core.law_maps_first import FirstMaps
from core.law_maps_more import MoreMaps
from core.law_moments_further import FurtherMoments
from core.law_moments_last import LastMoments
from core.law_moments_maps import MapMoments
from core.law_ranges import LAW_RANGE_FIRST, LAW_RANGE_FURTHER, LAW_RANGE_LAST
from core.law_six import SixLaws
from core.native_descriptor_abi import NativeDescriptorCall
from core.stats_dist_device import dist_summary_launch_v1
from core.stats_dist_host import dist_summary_host_v1

#: the objects' own method loops (core/dist_law_host.mojo, core/dist_law_device.mojo) hold the summaries' two quantile methods
#: too, which no step of an object names: here they are the tail table's own bodies, compiled once for both. The split form says
#: False: the unit of the objects compiles its loops for itself alone.
comptime OBJECT_LOOPS_DRAW = True


def seam_dist_summary_host(which: Int) raises -> NativeDescriptorCall:
    """The summary loop of the laws of range `which`, across the host's cores."""
    if which == LAW_RANGE_FIRST:
        return dist_summary_host_v1[LAW_RANGE_FIRST, SixLaws, FurtherLaws, FurtherMoments]
    if which == LAW_RANGE_FURTHER:
        return dist_summary_host_v1[LAW_RANGE_FURTHER, MapsOf[FirstMaps], MapsOf[MoreMaps], MapMoments]
    return dist_summary_host_v1[LAW_RANGE_LAST, LastLaws, LastLaws, LastMoments]


def seam_dist_summary_device(which: Int) raises -> NativeDescriptorCall:
    """The one launch of a summary of the laws of range `which` over arrays that are in device memory already."""
    if which == LAW_RANGE_FIRST:
        return dist_summary_launch_v1[LAW_RANGE_FIRST, SixLaws, FurtherLaws, FurtherMoments]
    if which == LAW_RANGE_FURTHER:
        return dist_summary_launch_v1[LAW_RANGE_FURTHER, MapsOf[FirstMaps], MapsOf[MoreMaps], MapMoments]
    return dist_summary_launch_v1[LAW_RANGE_LAST, LastLaws, LastLaws, LastMoments]
