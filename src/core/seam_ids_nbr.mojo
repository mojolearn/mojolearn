# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NEIGHBOR STACK'S SEAM IDS (sub-lane split-stack-nbr, round 3, 2026-12-08): the ids the nbr stack unit
(capi/split/unit_nbr.mojo) answers under core/split_unit.mojo SPLIT_OP_SEAM, in this stack's range 300-349. A leaf:
no imports, so the single forms (neighbors/seam_*.mojo), their split forms (capi/split/front/neighbors/seam_*.mojo,
staged over them in a split build) and the unit root all read the same words.

THE RULE (which calls cross, which do not): a family's call into the neighbor stack that is COARSE (a route's entry
table, a whole k-NN search over all query rows, a whole k-NN graph build) goes through these seams, resolved once
per route or once per search; a per-row / per-element / per-tile helper inside a family's own loop (the distance
bodies, the ball-cover scan, the fingerprint cells, the k-NN item) is a LEAF the family imports directly.
"""

# ---- neighbors/seam_entries.mojo: the stack's entry tables, handed out once per route (state construction / plan)
#: ints[1] the table (NBR_TABLE_* below); the answer (result word) the entry's code address.
comptime SEAM_NBR_ENTRY = 300
#: ints[1] 0 host / 1 device; the answer the address of the neighbors ops API slot's entry words (the publisher).
comptime SEAM_NBR_OPS_PUBLISHER = 301

comptime NBR_TABLE_XN_HOST = 0
comptime NBR_TABLE_XN_DEVICE = 1
comptime NBR_TABLE_ANN_HOST = 2
comptime NBR_TABLE_ANN_DEVICE = 3
comptime NBR_TABLE_NB_HOST = 4
comptime NBR_TABLE_NB_DEVICE = 5
comptime NBR_TABLE_IVF_HOST = 6
comptime NBR_TABLE_IVF_DEVICE = 7
#: OneClassSVM's resident solve on a FAST device column (svm/ocsvm_resident_api.mojo `OcResidentAPI[OcDeviceResident]`,
#: x_neighbors/ocsvm_resident_native_device.mojo): the XNeighbors OCSVM route's `second`, asked once per such route
#: (lane untangle2-map, 2026-12-09: the cluster unit's rows no longer link the nbr stack's SMO kernels)
comptime NBR_TABLE_OC_RESIDENT_DEVICE = 8
comptime NBR_TABLE_COUNT = 9

# ---- neighbors/seam_knn.mojo: one whole exact k-NN search (every query row) per call
comptime SEAM_NBR_KNN_SEARCH = 310
comptime SEAM_NBR_KNN_SEARCH_SLOT_QUERIES = 311
comptime SEAM_NBR_KNN_SELF_SEARCH_SLOT = 312
comptime SEAM_NBR_KNN_SELF_SEARCH_RESIDENT = 313
comptime SEAM_NBR_KNN_SEARCH_DEVICE_RESIDENT = 314
comptime SEAM_NBR_KNN_SELF_SEARCH_DEVICE_INDICES = 315
#: the trustworthiness metric's embedded k-NN (neighbors/trust_knn_run.mojo): one whole search per metric call
comptime SEAM_NBR_TRUST_EMBEDDED_KNN = 316

# ---- x_ann/seam_graph.mojo: one whole approximate k-NN graph build per call
comptime SEAM_NBR_IVF_GRAPH_ENQUEUE = 320
comptime SEAM_NBR_IVF_GRAPH_HOST = 321

# ---- lane untangle2-map (its id range 500-539; 2026-12-09)
#: neighbors/seam_knn.mojo `seam_host_knn_search`: the host column's whole exact k-NN search (neighbors/knn_host_predict.mojo
#: `host_knn_search`: every query row, the selection and the sort inside it), once per search of a family's host oracle
#: (hdbscan core distances / approximate predict, spectral affinity / predict, UMAP fit / transform, trustworthiness).
#: Layout: addresses [index List[Float32], queries List[Float32], out_dist List[Float32], out_idx List[UInt32],
#: metric_arg Float32] | ints [n_index, n_queries, d, k, metric, return_sqrt]. Every column (a host search).
comptime SEAM_NBR_HOST_KNN_SEARCH = 500
