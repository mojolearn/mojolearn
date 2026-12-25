# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RANDOM SURVIVAL FOREST'S TABLES, HANDED OUT (lane untangle2-meta, 2026-12-09; OWED O1 of untangle-series-stats).
The RSF is the forest's fit (ensemble/randomforest.mojo `fit_forest`, its level kernels) over the RSF objective, so its
code is the trees family's (ensemble/rsf_*.mojo, moved from survx/ unchanged). The Survx route row
(survival/member_route_rows_surv.mojo `survx_route_row`) puts the RSF tables into the state's DeviceRoute (third:
the host or device table; fourth: the resident release entry); every later call of the Survx member goes through those
pointers.

In the single library the functions here are the tables themselves, inlined (@always_inline: the same value the row
named before, no call added). A split build stages capi/split/front/ensemble/seam_rsf.mojo over this file: the same
names, each asking the trees unit (capi/split/unit_trees.mojo) for the table's address once per process and section,
so the survival unit compiles none of the forest kernels.

COST (Care): called once per Survx route (a state's construction), as the row already ran; the member's calls afterwards
are the same indirect call through the same kind of pointer, now into the trees unit's code. Nothing per call, per row,
per tree or per level. Ids: core/seam_ids_meta.mojo.
"""
from core.native_descriptor_abi import NativeDescriptorCall
# the ids the split form and the trees unit use (imported here too so both read the same leaf)
from core.seam_ids_meta import SEAM_RSF_HOST_TABLE, SEAM_RSF_DEVICE_TABLE, SEAM_RSF_RELEASE
from ensemble.rsf_host_native import rsf_native_v1 as rsf_host_native_v1
from ensemble.rsf_native import rsf_native_v1 as rsf_device_native_v1
from ensemble.rsf_release_entry import survx_rsf_release_v1


@always_inline
def seam_rsf_host_table() raises -> NativeDescriptorCall:
    """ensemble/rsf_host_native.mojo `rsf_native_v1` (the CPU column's RSF table)."""
    return rsf_host_native_v1


@always_inline
def seam_rsf_device_table() raises -> NativeDescriptorCall:
    """ensemble/rsf_native.mojo `rsf_native_v1` (a GPU column's RSF table)."""
    return rsf_device_native_v1


@always_inline
def seam_rsf_release() raises -> NativeDescriptorCall:
    """ensemble/rsf_release_entry.mojo `survx_rsf_release_v1` (a GPU column's resident-forest release)."""
    return survx_rsf_release_v1
