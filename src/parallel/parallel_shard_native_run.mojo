# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed rules of the several-device drivers (RUN): the width, feature-count and count refusals of the forest,
reference-shard and distributed IVF drivers, the reference shard width plan under the signed-int32 shape contract,
and the status words of the merges. Every function is a word comparison made once per driver call; the partition's
bounds are in `parallel_shard_common_run.mojo`."""

comptime SHARD_INT32_LIMIT = 2147483647


# ------------------------------------------------------------ shared rules
def shard_positive_admit(exact: Bool, value: Int, refusal: String) raises:
    """`exact`: the value is an exact int (`value` is read only then)."""
    if not exact or value < 1:
        raise Error("ValueError: " + refusal)


def shard_features_admit(given: Int, fitted: Int) raises:
    if given != fitted:
        raise Error("ValueError: input feature count differs from fit")


# (lane w520-d2a: `scaler_weight_admit`, the scalers' multi-device refusal of sample_weight, deleted: the column blocks
# carry StandardScaler's weights, parallel/parallel_devices_shard.mojo `devices_fit_scaler`)


# ------------------------------------------------------------ forest
def forest_count_admit(count: Int) raises:
    if count < 1:
        raise Error("ValueError: n_estimators must be positive")


# ------------------------------------------------------------ reference shards
def reference_algorithm_admit(exact: Bool, algorithm: String) raises:
    if not exact or (algorithm != "auto" and algorithm != "brute"):
        raise Error("ValueError: reference sharding requires the IDENTICAL brute-force arm")


# (audit deleted-doors-audit, 2026-12-09: `reference_knn_admit`, the identical-only KNN admission of the reference
# shards, deleted: fast-refusals (2026-12-07) lifted it and left it with no caller; recoverable at 1dcf96d112.)


def reference_k_admit(exact: Bool, k: Int, rows: Int) raises:
    """`exact`: k is an exact int (`k` is read only then)."""
    if not exact or k < 1 or k > rows:
        raise Error("ValueError: n_neighbors must be an integer in [1, reference rows]")


def reference_cell_limit(rows: Int, features: Int) raises -> Int:
    """The most rows one shard may hold so that rows * features stays a
    signed int32 (the native shape contract of the brute-force kernels)."""
    if rows > SHARD_INT32_LIMIT:
        raise Error("ValueError: reference row count exceeds the native signed-int32 shape contract")
    var cell_limit = SHARD_INT32_LIMIT // features
    if cell_limit < 1:
        raise Error("ValueError: feature count exceeds the native signed-int32 shape contract")
    return cell_limit


def reference_width(cell_limit: Int, rows: Int, devices: Int, given: Bool, width: Int) raises -> Int:
    """Rows per reference shard: the caller's width, or an even split over
    the devices capped by the cell limit; a shard above the limit is refused."""
    var chosen = width if given else min(cell_limit, (rows + devices - 1) // devices)
    if min(chosen, rows) > cell_limit:
        raise Error("ValueError: reference shard exceeds the native signed-int32 cell-count contract")
    return chosen


def reference_block_k(k: Int, start: Int, stop: Int) -> Int:
    """Candidates asked of one reference block: k, or the block's rows when fewer."""
    return min(k, stop - start)


def reference_merge_admit(status: Int) raises:
    if status == 1:
        raise Error("RuntimeError: reference worker returned an invalid neighbor index")
    if status == 2:
        raise Error("RuntimeError: reference shards returned too few neighbors")


# ------------------------------------------------------------ distributed IVF
def ivf_offsets_admit(status: Int) raises:
    if status == 1:
        raise Error("ValueError: IVF original IDs must be a permutation of stored row IDs")
    if status != 0:
        raise Error("ValueError: invalid global IVF list offsets")


def ivf_parts_count(devices: Int, rows: Int) -> Int:
    """Stored shards of a distributed index: one per device, never more than rows."""
    return min(devices, rows)


def ivf_part_start(part: Int, rows: Int, parts: Int) -> Int:
    """Shard `part`'s first stored row (shard `part + 1`'s start is its end):
    contiguous, balanced to one row."""
    return part * rows // parts


def ivf_cosine_finalize(metric: Int) -> Bool:
    """Metric code 1 (cosine) finalizes the merged distances natively."""
    return metric == 1


def ivf_queries_admit(rows: Int) raises:
    if rows < 1:
        raise Error("ValueError: at least one query is required")


def ivf_features_admit(given: Int, fitted: Int) raises:
    if given != fitted:
        raise Error("ValueError: query features differ from index")


def ivf_merge_admit(status: Int) raises:
    if status == 0:
        return
    if status == 1:
        raise Error("ValueError: invalid IVF candidate count")
    if status == 2:
        raise Error("ValueError: invalid IVF local row id")
    if status == 4:
        raise Error("ValueError: NaN distance in an IVF shard result")
    raise Error("ValueError: IVF shard merge failed")
