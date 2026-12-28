# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE UMAP OPERATIONS ENTRY, HANDED OUT (lane w981, 2026-12-28). The graph functions' row
(decomposition/function_rows_graph.mojo) names the UMAP operations entry of its column as a companion, the entry the
Manifold family's route row names (decomposition/member_route_rows_fam2e.mojo), so the bits are that member's.

In the single library each function here is the entry itself, inlined (@always_inline: the value the row took from
the import before, no call added). A split build stages capi/split/front/decomposition/seam_umap_ops.mojo over this
file: the same names, each asking the decomposition unit (capi/split/unit_decomposition.mojo, which compiles the entry
for the Manifold family's rows) through core/split_unit.mojo SPLIT_OP_SEAM. So the graph functions' unit
(capi/split/unit_graphfn.mojo) compiles none of UMAP, and an edit of UMAP does not rebuild it.

COST (Care): once per function of the graph table per process, at its plan (core/function_route.mojo `_plan_build`);
every later call goes through the plan's companion word as before. Id: core/seam_ids_decomp.mojo."""
from core.native_descriptor_abi import NativeDescriptorCall
# the id the split form and the decomposition unit use (imported here too so tools/ops/capi_split.py's staging walk
# stages it)
from core.seam_ids_decomp import SEAM_DECOMP_UMAP_OPS_ENTRY
from umap.ops_entry_host import umap_ops_host_v1
from umap.ops_entry_device import umap_ops_device_v1


@always_inline
def decomp_umap_ops_host_entry() raises -> NativeDescriptorCall:
    """umap/ops_entry_host.mojo `umap_ops_host_v1` (the CPU column's UMAP operations entry)."""
    return umap_ops_host_v1


@always_inline
def decomp_umap_ops_device_entry() raises -> NativeDescriptorCall:
    """umap/ops_entry_device.mojo `umap_ops_device_v1` (a GPU column's UMAP operations entry)."""
    return umap_ops_device_v1
