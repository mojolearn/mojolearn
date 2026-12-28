# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DECOMPOSITION UNIT'S STACK-STYLE SEAM IDS (lane untangle-classical, 2026-12-09): the ids the decomposition
family unit (capi/split/unit_decomposition.mojo) answers under core/split_unit.mojo SPLIT_OP_SEAM for another
family's coarse use of its tables, in this lane's range 410-419 (the front's admission / archive seams of that unit
are core/seam_ids_b.mojo's). A leaf: no imports, so the single form (decomposition/seam_pca_ops.mojo), its split form
(capi/split/front/decomposition/seam_pca_ops.mojo) and the unit root read the same words.

THE RULE: the PCA owned-fit table Scrublet's route publishes (metricsfn/member_route_rows_fam2f.mojo) is handed out once
per Scrublet construction (at most one publication per column in the process's life); nothing here is called per
row, per element or per iteration.
"""

#: ints[1] 0 host / 1 device; the answer the code address of decomposition/pca_ops_entry_{host,device}.mojo's entry.
comptime SEAM_DECOMP_PCA_OPS_ENTRY = 410
#: ints[1] 0 host / 1 device; the answer the address of the PCA ops API slot's entry words (the publisher word).
comptime SEAM_DECOMP_PCA_OPS_PUBLISHER = 411
#: ints[1] 0 host / 1 device; the answer the code address of umap/ops_entry_{host,device}.mojo's entry (lane w981: the
#: graph functions' row names it as a companion; decomposition/seam_umap_ops.mojo). Once per function plan of the graph
#: table (once per function per process).
comptime SEAM_DECOMP_UMAP_OPS_ENTRY = 412
