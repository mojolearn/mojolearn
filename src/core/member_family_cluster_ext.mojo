# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MEMBER FAMILY CLUSTER_EXT (lane w738, 2026-12-23; core/member_families.mojo's module note, A NEW FAMILY IS A
LEAF): NeighborhoodComponentsAnalysis, KDTree, BallTree, SpectralCoclustering and SpectralBiclustering,
cluster/clext_member.mojo, routed by cluster/member_route_rows_clext.mojo and held by the cluster unit of the split
library (tools/ops/capi_units.json). Imported by that family's own files only, so the family rebuilds no other unit. A
leaf: constants only, no import. core/member_family_count.mojo's MEMBER_FAMILY_COUNT is 82 with it.

WHY A FAMILY OF ITS OWN (audit w738a; AGENTS.md "No duplicates"): no numerical body is second here; what differs is the
member's form. Neighbors (11) and Spectral (30) hold a search index or an embedding, pack their NEW words for it, and
their route rows hand out one image's tables. These five need the classifier-program, PCA, x_decomp, KMeans and
MiniBatchKMeans entries together, keep a map, a host tree or two label arrays, and answer queries (get_submatrix,
two_point_correlation) no other member has; as kinds of an existing family each of its states would carry their words
and its row their slots."""

comptime MEMBER_FAMILY_CLUSTER_EXT = 81
comptime MEMBER_FAMILY_CLUSTER_EXT_NAME = "ClusterExt"
