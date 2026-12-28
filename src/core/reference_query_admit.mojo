# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The finite test of a stored-rows predict's queries (DBSCAN, SpectralClustering, AgglomerativeClustering), in
the words of the old query admission (origin/main bindings/cluster_native_door.mojo:31-34 `_reference_queries`,
`density._check_queries`). The members call it after their own state, width and row refusals, in the old door's
order, and only when the caller hands X untested (MEMBER_X_UNTESTED: the C entry, `member_host_x_flags`); a caller
that admitted X finite pays nothing. One parallel host scan per public call, never inside a loop (lane
old-python-core r2 F11)."""
from core.host_finite_scan import host_all_finite_f32

comptime _RQ_F32P = MutPointer[Float32, MutUntrackedOrigin]


def reference_query_refuse(where: StaticString) raises:
    """The refusal of queries that hold a NaN or an infinity, for a member that tested them where they lie."""
    raise Error("mojolearn " + String(where) + ": X contains a NaN or an infinity; a non-finite "
                + "query has no distance order to take a nearest row from, so it is "
                + "refused by name")


def reference_affinity_refuse(where: StaticString) raises:
    """The refusal of a precomputed affinity query that holds a NaN or an infinity (`reference_query_refuse`)."""
    raise Error("mojolearn " + String(where) + ": the affinity has a non-finite entry; refused by name")


def reference_query_finite(address: Int, count: Int, where: StaticString) raises:
    """Refuse a NaN or an infinity among the `count` host float32 words at `address` (the query rows), by name.
    `where`: the public method ("DBSCAN.predict"). The text is built on the refusal path only."""
    if count <= 0:
        return
    if not host_all_finite_f32(_RQ_F32P(unsafe_from_address=address), count):
        reference_query_refuse(where)


def reference_affinity_finite(address: Int, count: Int, where: StaticString) raises:
    """A precomputed affinity query's finite test (origin/main bindings/member_spectral_boundary_door.mojo:1177-1179,
    `admit_family(..., finite=True, refusal=...)`): the same scan, the affinity's words."""
    if count <= 0:
        return
    if not host_all_finite_f32(_RQ_F32P(unsafe_from_address=address), count):
        reference_affinity_refuse(where)
