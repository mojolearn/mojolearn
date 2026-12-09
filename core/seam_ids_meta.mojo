# SPDX-License-Identifier: Apache-2.0
"""THE SEAM IDS OF LANE untangle2-meta (2026-12-09), in its range 540-579: the ids the trees, linear, cluster and
linalg units answer under core/split_unit.mojo SPLIT_OP_SEAM for the meta / model-selection / stats / series families'
coarse uses of their code. A leaf: no imports, so each single form, its split form (capi/split/front/<same path>,
staged over it in a split build) and the unit root read the same words.

THE RULE: a coarse use (an entry address named once per construction or plan, a whole fit's step run once per fit or
per fold) goes through these seams; nothing here is called per row, per element, per iteration or per tree node.
"""

# ---- xtrees/seam_trees_glue.mojo: the x_trees glue entry (the META plan's second route, the trees glue every META
# kind calls through an EntryRef), handed out once per META construction / model-selection operation
#: no ints after the seam id; the answer (result word) the code address of `x_trees_glue_v1`.
comptime SEAM_TREES_GLUE = 540

# ---- ensemble/seam_rsf.mojo: the random survival forest's tables (the Survx route's third and fourth slots; the RSF
# fit and predict are the forest's level kernels over the RSF objective, compiled in the trees unit), handed out once
# per Survx route (construction)
#: no ints after the seam id; the answer the code address of the table. The host table on the CPU column only, the
#: device table and the resident release entry on a GPU column only (the rows name each on that column only).
comptime SEAM_RSF_HOST_TABLE = 541
comptime SEAM_RSF_DEVICE_TABLE = 542
comptime SEAM_RSF_RELEASE = 543
#: the number of RSF entries a split build keeps per section (capi/split/front/ensemble/seam_rsf.mojo)
comptime SEAM_RSF_ENTRIES = 3
