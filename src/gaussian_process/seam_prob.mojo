# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PROB FAMILY'S GP DEVICE TABLE, HANDED OUT (lane untangle-classical, 2026-12-09). The decomposition rows
(decomposition/member_route_rows_fam2e.mojo) put the GP image's table into a Cholesky state's DeviceRoute on a GPU
column and read the profile's pinned jitter through it; every later call of the member goes through that pointer.

In the single library the function here is the table itself, inlined (@always_inline: the same value the rows took
from the import before, no call added). A split build stages capi/split/front/gaussian_process/seam_prob.mojo over
this file: the same name, asking the prob unit (capi/split/unit_prob.mojo) for the table's address through
core/split_unit.mojo SPLIT_OP_SEAM, so the decomposition unit compiles none of the GP kernels.

COST (Care): called once per Cholesky route (a state's construction) and once per route-word fill on a GPU column,
as the rows already ran; the member's calls afterwards are the same indirect call through the same kind of pointer,
now into the prob unit's code. Nothing per call, per row or per iteration. Ids: core/seam_ids_prob.mojo.
"""
from core.native_descriptor_abi import NativeDescriptorCall
# the ids the split form and the prob unit use (imported here too so both read the same leaf)
from core.seam_ids_prob import SEAM_PROB_GP_DEVICE_TABLE
from gaussian_process.gp_native_provider import gp_native_v1
from gaussian_process.gp_native_device import GPDeviceKernels


@always_inline
def prob_gp_device_table() raises -> NativeDescriptorCall:
    """gaussian_process/gp_native_provider.mojo `gp_native_v1[GPDeviceKernels]` (a GPU column's GP table)."""
    return gp_native_v1[GPDeviceKernels]
