# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed rules of the several-device drivers (RUN): the width, feature-count and count refusals of the forest,
reference-shard and distributed IVF drivers, the reference shard width plan under the signed-int32 shape contract,
and how many queries one merge takes. Every function is a word comparison made once per driver call; the partition's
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


# ------------------------------------------------------------ the room of a search over several parts (both drivers')
#: the most candidates one room holds (neighbors/parts_merge_device.mojo THE ROOM), eight bytes each (a float32 distance
#: and a uint32 row); a search with more takes its queries in stretches, a room each. WHY A BOUND: the room lies beside the
#: first device's own fitted rows and its size is the caller's queries times parts times k, so without one a long list of
#: queries takes all the memory that is left. WHY 2^27 (one GiB; reckoned, not measured): what a stretch costs besides its
#: candidates is fixed (one more room, a few waits, one merge launch), while a full room's candidates alone take tens of
#: milliseconds to cross a PCIe link (one GiB at some 25 GB/s), so a larger room saves next to nothing; and one GiB fits
#: beside the rows on a device of eight. It is a bound on bytes: no count of queries, parts or neighbors is special, and a
#: merge's int32 cell index reaches far past it
comptime ROOM_CELLS = 1 << 27


def room_queries(parts: Int, k: Int, step: Int) -> Int:
    """The queries one room takes: as many as keep its parts x queries x k candidates within ROOM_CELLS, in whole blocks
    of `step` queries where one fits; at least one. A query's answer reads no other query, so the stretches of a search
    give the words of one room."""
    var fit = max(ROOM_CELLS // (parts * k), 1)
    return fit // step * step if fit >= step else fit


# ------------------------------------------------------------ distributed IVF
def ivf_parts_count(devices: Int, rows: Int) -> Int:
    """Stored shards of a distributed index: one per device, never more than rows."""
    return min(devices, rows)


def ivf_queries_admit(rows: Int) raises:
    if rows < 1:
        raise Error("ValueError: at least one query is required")


def ivf_features_admit(given: Int, fitted: Int) raises:
    if given != fitted:
        raise Error("ValueError: query features differ from index")
