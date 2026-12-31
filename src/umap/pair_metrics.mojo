# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE NEIGHBOR GRAPH'S METRICS THAT THE k-NN SEARCH DOES NOT MEASURE (lane w1289d): umap-learn's hamming, its metrics of
truth values, seuclidean and mahalanobis, and the search over them: every query against every fitted row, the k nearest kept
in order, a tie to the lower row number. One body for the host column (umap/host/pair_metrics_host.mojo) and the devices
(umap/pair_metrics_device.mojo), a row of queries at a time.

THE TRUTH VALUES (a coordinate is true when it is not 0) are umap-learn's own forms, which say 0 for two rows of the same
values where SciPy's russellrao does not and where its dice and sokalsneath of two rows without a true value have no value.

A leaf: the distance bodies, no device import, no state."""
from checks.numerics import ftz, identical_div, identical_mul, identical_sqrt
from neighbors.impl.distance.detail.distance_cells import DPtr, bool_counts, hamming_rows, mahalanobis_sq_rows
from core.sort_key_words import float_sort_key
from std.memory import bitcast, unsafe_memcpy

#: their codes in the metric's word (above every code of the k-NN search and of the targets' placed metrics)
comptime UM_HAMMING = 20
comptime UM_JACCARD = 21
comptime UM_DICE = 22
comptime UM_ROGERSTANIMOTO = 23  # (and 'sokalmichener', the same quotient)
comptime UM_RUSSELLRAO = 24
comptime UM_SOKALSNEATH = 25
comptime UM_YULE = 26
comptime UM_SEUCLIDEAN = 27
comptime UM_MAHALANOBIS = 28
comptime UM_FIRST = 20
comptime UM_LAST = 28
#: no search: the k-NN itself was given (precomputed_knn), at the address of the metric's numbers: n x k uint32 row numbers,
#: then n x k float32 distances
comptime UM_GIVEN = 29

comptime UM_IDX = MutPointer[UInt32, MutAnyOrigin]
#: a place of a list no row has taken yet
comptime UM_NO_DISTANCE = bitcast[DType.float32](UInt32(0x7F800000))
comptime UM_NO_ROW = UInt32(0xFFFFFFFF)


@always_inline
def um_served(metric: Int) -> Bool:
    return metric >= UM_FIRST and metric <= UM_LAST


def um_values_count(metric: Int, d: Int) -> Int:
    """The numbers a metric reads beside the rows: seuclidean's `sigma`, one variance a feature, and mahalanobis' `vinv`, the
    inverse covariance row by row."""
    if metric == UM_SEUCLIDEAN:
        return d
    return d * d if metric == UM_MAHALANOBIS else 0


def um_reads_address(metric: Int) -> Bool:
    """Whether a request's word for the metric's argument is an address."""
    return metric == UM_GIVEN or um_values_count(metric, 1) > 0


def um_take_given(at: Int, places: Int, distances_at: Int, ids_at: Int):
    """UM_GIVEN's `places` = n x k row numbers and distances at `at`, where the search writes its answer."""
    unsafe_memcpy(dest=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=ids_at),
                  src=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=at), count=places)
    unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=distances_at),
                  src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=at + 4 * places), count=places)


def um_keyword(metric: Int) -> String:
    """That keyword of metric_kwds; "" for a metric without one."""
    if metric == UM_SEUCLIDEAN:
        return String("sigma")
    return String("vinv") if metric == UM_MAHALANOBIS else String("")


@always_inline
def um_distance[METRIC: Int](x: DPtr, xo: Int, y: DPtr, yo: Int, d: Int, values: DPtr) -> Float32:
    """The distance of two rows of d features. `values`: `um_values_count`'s numbers, read by the last two metrics alone."""
    comptime if METRIC == UM_HAMMING:
        return hamming_rows[False](x, xo, y, yo, d, x)
    elif METRIC == UM_SEUCLIDEAN:
        var acc = Float32(0)
        for f in range(d):
            var t = ftz(ftz(x.unsafe_load(xo + f)) - ftz(y.unsafe_load(yo + f)))
            acc = ftz(acc + ftz(identical_div(ftz(identical_mul(t, t)), ftz(values.unsafe_load(f)))))
        return ftz(identical_sqrt(acc))
    elif METRIC == UM_MAHALANOBIS:
        return ftz(identical_sqrt(mahalanobis_sq_rows(x, xo, y, yo, d, values, 0)))
    else:
        var both = Float32(0)
        var first = Float32(0)
        var second = Float32(0)
        var neither = Float32(0)
        bool_counts[False](x, xo, y, yo, d, x, both, first, second, neither)
        var differ = ftz(first + second)
        if differ == Float32(0):
            return Float32(0)
        comptime if METRIC == UM_JACCARD:
            return ftz(identical_div(differ, ftz(both + differ)))
        elif METRIC == UM_DICE:
            return ftz(identical_div(differ, ftz(ftz(identical_mul(Float32(2), both)) + differ)))
        elif METRIC == UM_ROGERSTANIMOTO:
            return ftz(identical_div(ftz(identical_mul(Float32(2), differ)), ftz(Float32(d) + differ)))
        elif METRIC == UM_RUSSELLRAO:
            return ftz(identical_div(ftz(Float32(d) - both), Float32(d)))
        elif METRIC == UM_SOKALSNEATH:
            return ftz(identical_div(differ, ftz(ftz(identical_mul(Float32(0.5), both)) + differ)))
        else:  # UM_YULE
            var cross = ftz(identical_mul(first, second))
            if cross == Float32(0):
                return Float32(0)
            return ftz(identical_div(ftz(identical_mul(Float32(2), cross)), ftz(ftz(identical_mul(both, neither)) + cross)))


@always_inline
def um_row_search[METRIC: Int](
    q: DPtr, i: Int, x: DPtr, first: Int, last: Int, d: Int, k: Int, values: DPtr, dist: DPtr, idx: UM_IDX
):
    """Query row i of `q` against the fitted rows `first` to `last` of `x`, taken in ascending order over the calls of one
    search: its k places of `dist` and `idx`, which hold the nearest rows before them (UM_NO_DISTANCE and UM_NO_ROW at the
    start), then hold the nearest of all. A distance that is no number stands above infinity (`float_sort_key`) and takes no
    place. O(k) a row that enters."""
    var base = i * k
    var worst = float_sort_key(dist.unsafe_load(base + k - 1))
    for j in range(first, last):  # native data loop (the fitted rows, in one query's thread)
        var v = um_distance[METRIC](q, i * d, x, j * d, d, values)
        var key = float_sort_key(v)
        if key >= worst:
            continue
        var at = k - 1
        while at > 0 and float_sort_key(dist.unsafe_load(base + at - 1)) > key:
            dist.unsafe_store(base + at, dist.unsafe_load(base + at - 1))
            idx.unsafe_store(base + at, idx.unsafe_load(base + at - 1))
            at -= 1
        dist.unsafe_store(base + at, v)
        idx.unsafe_store(base + at, UInt32(j))
        worst = float_sort_key(dist.unsafe_load(base + k - 1))


def um_check_values(metric: Int, d: Int, given: Int) raises:
    """The entry's refusal of a request whose numbers do not fit its rows (the member's admission sends them whole)."""
    if um_values_count(metric, d) > 0 and given == 0:
        raise Error("umap ops: a metric without the numbers it reads")
