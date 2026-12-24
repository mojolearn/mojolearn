# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DISTRIBUTIONS' SUMMARY LOOPS, HANDED OUT (lane w822, 2026-12-24): the mean .. entropy of one law over an array of
parameters, as the distribution objects' steps run them (core/dist_law_host.mojo, core/dist_law_device.mojo). In the single
library these are the summaries' own entries, one per range of the laws (core/law_ranges.mojo).

SPLIT BUILD: tools/ops/capi_units.json stages capi/split/front/core/seam_dists.mojo over this file: the same names, each
entry's address asked of the unit of its range once per process and section.

COST (Care): once per summary step of an object's method. No such step stands in a search (core/dist_law_run.mojo: the two
repeats hold a law's tails, quantiles and densities only), and the law comes with the call, so its range is chosen here."""
from core.law_ranges import LAW_RANGE_FIRST, LAW_RANGE_FURTHER, LAW_RANGE_LAST
from core.native_descriptor_abi import NativeDescriptorCall
from core.stats_dist_device import dist_summary_launch_v1
from core.stats_dist_host import dist_summary_host_v1


def seam_dist_summary_host(which: Int) raises -> NativeDescriptorCall:
    """The summary loop of the laws of range `which`, across the host's cores."""
    if which == LAW_RANGE_FIRST:
        return dist_summary_host_v1[LAW_RANGE_FIRST]
    if which == LAW_RANGE_FURTHER:
        return dist_summary_host_v1[LAW_RANGE_FURTHER]
    return dist_summary_host_v1[LAW_RANGE_LAST]


def seam_dist_summary_device(which: Int) raises -> NativeDescriptorCall:
    """The one launch of a summary of the laws of range `which` over arrays that are in device memory already."""
    if which == LAW_RANGE_FIRST:
        return dist_summary_launch_v1[LAW_RANGE_FIRST]
    if which == LAW_RANGE_FURTHER:
        return dist_summary_launch_v1[LAW_RANGE_FURTHER]
    return dist_summary_launch_v1[LAW_RANGE_LAST]
