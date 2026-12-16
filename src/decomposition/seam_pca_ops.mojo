# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PCA OWNED-FIT TABLE, HANDED OUT (lane untangle-classical, 2026-12-09). Scrublet's route
(metricsfn/member_route_rows_fam2f.mojo `fam2f_scrublet_tables`) publishes the PCA ops table under its key the first time
a Scrublet is built on a column, exactly as it publishes the neighbors table through neighbors/seam_entries.mojo.

In the single library each function here is the table's entry or its publisher word itself, inlined (@always_inline:
the same values the rows took from the import before, no call added). A split build stages
capi/split/front/decomposition/seam_pca_ops.mojo over this file: the same names, each asking the decomposition unit
(capi/split/unit_decomposition.mojo) through core/split_unit.mojo SPLIT_OP_SEAM; the publisher word is a named
SharedSlot (one value per process, whichever binary creates it). So the prepsel unit compiles none of the PCA fit.

COST (Care): once per Scrublet construction that finds the table unpublished (at most one publication per column in
the process's life). Ids: core/seam_ids_decomp.mojo.
"""
from core.native_descriptor_abi import NativeDescriptorCall
from core.seam_ids_decomp import SEAM_DECOMP_PCA_OPS_ENTRY, SEAM_DECOMP_PCA_OPS_PUBLISHER
from decomposition.pca_ops_entry_host import PCA_OPS_HOST_API, pca_ops_host_v1
from decomposition.pca_ops_entry_device import PCA_OPS_DEVICE_API, pca_ops_device_v1


@always_inline
def decomp_pca_ops_host_entry() raises -> NativeDescriptorCall:
    """decomposition/pca_ops_entry_host.mojo `pca_ops_host_v1` (the CPU column's PCA owned-fit entry)."""
    return pca_ops_host_v1


@always_inline
def decomp_pca_ops_device_entry() raises -> NativeDescriptorCall:
    """decomposition/pca_ops_entry_device.mojo `pca_ops_device_v1` (a GPU column's PCA owned-fit entry)."""
    return pca_ops_device_v1


@always_inline
def decomp_pca_ops_host_publisher() raises -> Int:
    """The address of `PCA_OPS_HOST_API`'s entry words (x_decomp/decomp_entry_table_pca.mojo `pca_ops_publish`'s
    publisher word; a named SharedSlot: one value per process)."""
    var api = PCA_OPS_HOST_API.get_or_create_ptr()
    return Int(api[].entries.unsafe_ptr())


@always_inline
def decomp_pca_ops_device_publisher() raises -> Int:
    """The address of `PCA_OPS_DEVICE_API`'s entry words."""
    var api = PCA_OPS_DEVICE_API.get_or_create_ptr()
    return Int(api[].entries.unsafe_ptr())
