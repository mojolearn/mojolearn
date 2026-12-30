# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed rules of the neighbor searches (RUN): the count, fill, radius and sort refusals read by the neighbors member
(cluster/neighbors_member.mojo) once per call."""
from std.math import isfinite


def neighbor_features_admit(columns: Int, fitted: Int) raises:
    if columns != fitted:
        raise Error("ValueError: input feature count differs from fit")


def neighbor_k_admit(k: Int, reference_rows: Int) raises:
    if k < 1 or k > reference_rows:
        raise Error("ValueError: n_neighbors must be in [1, reference rows]")


def neighbor_filled_admit(lowest_id: Int) raises:
    if lowest_id < 0:
        raise Error("RuntimeError: RBC returned an unfilled neighbor slot")


def neighbor_radius_admit(radius: Float64) raises:
    if not isfinite(radius) or radius <= 0:
        raise Error("ValueError: radius must be positive and finite")


def neighbor_sort_admit(sort: Bool, distances: Bool) raises:
    if sort and not distances:
        raise Error("ValueError: sort_results=True requires return_distance=True")


# The fill-count refusal and the sort network's shape of the radius query are
# neighbors/radius_run.mojo (radius_fill_run, radius_sort_run).


# The worker's stored IVF shards (IvfShardRecord, IvfShardStore `MojolearnParallelIvfShardStoreV1`, ivf_shard_keep /
# _record / _drop; audit lane AMG, 2026-12-04) were deleted by lane lock-device (2026-12-09): their only callers were the
# deleted Python door's (bindings/parallel_neighbor_worker_door.mojo); the C library's the retired distributed IVF holder keeps its
# shards in its own state (parallel/parallel_member.mojo, THE IVF SHARDS). Recoverable at 693bcc627b.
