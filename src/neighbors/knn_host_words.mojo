# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The host k-NN search's metric words (lane untangle2-map, 2026-12-09): moved unchanged out of
neighbors/knn_host_predict.mojo, which imports them back. A leaf of the nbr stack (tools/ops/layering.json): no
imports, so the host oracles of other families (hdbscan, spectral, umap, the trustworthiness metric) pass the metric
word to the stack's whole host search (neighbors/seam_knn.mojo `seam_host_knn_search`, once per search) without
linking the search. Words only."""

#: cuVS `DistanceType` values (`neighbors/impl/distance/detail/distance_ops.
#: mojo:212-219`), the two this file computes, plus the sentinel every
#: pre-metric caller passes (`knn_brute_force.mojo:297`).
comptime KNN_HOST_DIST_L2_EXPANDED = 0
comptime KNN_HOST_DIST_L2_SQRT_EXPANDED = 1
comptime KNN_HOST_METRIC_FROM_IS_SQRT = -1
