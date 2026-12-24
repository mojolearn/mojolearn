# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DISTRIBUTIONS' METHOD LOOPS, HANDED OUT (lane w822, 2026-12-24). The tail table (core/special_tails_host.mojo,
core/special_tails_device.mojo) holds one compiled loop, and on a GPU column one kernel, per distribution and method family.
The summaries' quantiles and draws (core/stats_dist_host.mojo, core/stats_dist_device.mojo) and the distribution objects'
steps (core/dist_law_host.mojo, core/dist_law_device.mojo) run the same loops and name them here. In the single library these
are the entries themselves, inlined.

SPLIT BUILD: tools/ops/capi_units.json stages capi/split/front/core/seam_tails.mojo over this file: the same names, each
entry's address asked of the `tails` unit once per process and section, so the `dists` unit compiles none of those loops and
kernels a second time.

COST (Care): asked once per public call; an entry runs a whole array."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.special_tails_device import dist_launch_device_v1, dist_method_device_v1
from core.special_tails_host import dist_method_host_v1


@always_inline
def seam_dist_method_host() raises -> NativeDescriptorCall:
    """One method of one distribution over an array, across the host's cores."""
    return dist_method_host_v1


@always_inline
def seam_dist_method_device() raises -> NativeDescriptorCall:
    """The same on a GPU column: the operands up, one launch, the answer down."""
    return dist_method_device_v1


@always_inline
def seam_dist_launch_device() raises -> NativeDescriptorCall:
    """The one launch of a distribution's method over arrays that are in device memory already."""
    return dist_launch_device_v1
