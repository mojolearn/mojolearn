# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DISTRIBUTION OBJECTS' COMPUTE ENTRY, HANDED OUT (lane w822, 2026-12-24): sobol_indices (the table
mojolearn.stats.kde.v1, metricsfn/function_rows_f2a.mojo) runs the quantiles of its variables' distributions by it. In the single
library it is the entry itself, inlined.

SPLIT BUILD: tools/ops/capi_units.json stages capi/split/front/core/seam_law_objects.mojo over this file: the same names, the
entry's address asked of the laws unit, so the unit of the statistics compiles none of the objects' loops.

COST (Care): once per function per process, at its plan, which keeps the pointer."""
from core.dist_law_device import dist_law_device_v1
from core.dist_law_host import dist_law_host_v1
from core.native_descriptor_abi import NativeDescriptorCall


@always_inline
def seam_law_objects_host() raises -> NativeDescriptorCall:
    return dist_law_host_v1


@always_inline
def seam_law_objects_device() raises -> NativeDescriptorCall:
    return dist_law_device_v1
