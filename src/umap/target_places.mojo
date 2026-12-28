# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UMAP's ORDERED TARGETS (`target_metric` 'ordinal' and 'count'): a y whose distance is one number's difference. umap-learn
0.6.1 (umap_.py `fit`, distances.py `get_discrete_params`, `ordinal_distance`, `count_distance`; read for behaviour only)
builds no neighbor graph over such a y: it multiplies every edge i-j of the data's graph by exp(-scale d(y_i, y_j)), scale
= 2.5 / (1 - target_weight), then resets the local connectivity, as for 'categorical'.

BOTH DISTANCES ARE |u_i - u_j| of one place u a row, which this file computes once per fit; the edges are then weighed by
one cell (umap/sparse_graph_cells.mojo `ug_placed_weight`) on either column.

  ordinal   d = |y_i - y_j| / s, s half the range of y (1 when it is 0):     u = (y - least) / s
  count     d = P(y_i, y_j) / (P(least, greatest) / 2), P(lo, hi) the sum over k in [lo, hi) of the logarithm of the
            Poisson probability of k at y's mean:                            u = P(least, y) / (P(least, greatest) / 2)

so the least and the greatest value are 2 apart in either.

The places are read off y's host words, in float64, as the labels of a categorical y are (umap/manifold_member.mojo
`_codes_whole`): y is the caller's input and its rows are split across the host's cores. Every sum over the rows is of
whole numbers, exact in any split; the sum over k is one chain of at most the counts' range. One host body for both
columns: no device import."""
from checks.numerics import identical_log64, identical_mul64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_list_ptr, host_predict_chunk, host_predict_task_count_work
from core.tails64 import log_gamma

#: the two metrics, in the codes of UMAPParams.target_metric (above the k-NN metrics' 0 .. 9; the schema's
#: `target_metric` spellings are 2 more: core/schema/manifold.json)
comptime UMAP_TARGET_ORDINAL = 12
comptime UMAP_TARGET_COUNT = 13
#: 'string', the third target that weighs the graph's own edges: umap/text_target.mojo
comptime UMAP_TARGET_STRING = 14
#: float32 holds every whole number up to here
comptime _MOST_COUNT = Float32(16777216.0)


@always_inline
def umap_target_placed(metric: Int) -> Bool:
    """Whether a target's metric weighs the graph's own edges: the three above, whose codes are the highest."""
    return metric >= UMAP_TARGET_ORDINAL


def _count_steps(least: Int, greatest: Int, mean: Float64) -> List[Float64]:
    """P(least, v) for v = least .. greatest: the running sum of k log(mean) - mean - log k!."""
    var steps = List[Float64](capacity=greatest - least + 1)
    var log_mean = identical_log64(mean)
    var log_factorial = log_gamma(Float64(least + 1))
    var total = Float64(0.0)
    steps.append(total)
    for k in range(least, greatest):  # a chain: each term adds to the one before
        total = total + (identical_mul64(Float64(k), log_mean) - mean - log_factorial)
        steps.append(total)
        log_factorial = log_factorial + identical_log64(Float64(k + 1))
    return steps^


def umap_target_places(target: List[Float32], dims: Int, metric: Int) raises -> List[Float32]:
    """The place of every row of a finite y (module note). Refused: a y of more than one column; for 'count' a value that
    is no whole number of at least 0, and a y of one value, whose distances umap-learn divides by 0."""
    var counts = metric == UMAP_TARGET_COUNT
    var name = String("count") if counts else String("ordinal")
    if dims != 1:
        raise Error("ValueError: UMAP target_metric='" + name + "' reads one number per row of y")
    var n = len(target)
    var chunk = host_predict_chunk(n, host_predict_task_count_work(n, 8 * n))
    var tasks = (n + chunk - 1) // chunk
    # a task's least, greatest and sum of its rows; -1 for a sum over a value that is no count
    var folds = List[Float64](length=3 * tasks, fill=Float64(0.0))
    var held = folds.unsafe_ptr()

    def fold(t: Int) {imm}:
        var least = target[t * chunk]
        var greatest = least
        var total = Float64(0.0)
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # this task's rows
            var v = target[i]
            least = min(least, v)
            greatest = max(greatest, v)
            if counts:
                if not (v >= Float32(0.0) and v <= _MOST_COUNT) or Float32(Int(v)) != v:
                    total = Float64(-1.0)
                    break
                total += Float64(v)
        held.unsafe_store(3 * t, Float64(least))
        held.unsafe_store(3 * t + 1, Float64(greatest))
        held.unsafe_store(3 * t + 2, total)

    host_parallelize(fold, tasks)
    var least = folds[0]
    var greatest = folds[1]
    var total = Float64(0.0)
    for t in range(tasks):  # small-loop(three words a task)
        if folds[3 * t + 2] < 0.0:
            raise Error("ValueError: UMAP target_metric='count' reads whole numbers from 0 to 16777216 in y")
        least = min(least, folds[3 * t])
        greatest = max(greatest, folds[3 * t + 1])
        total += folds[3 * t + 2]
    var steps = List[Float64]()
    var half = (greatest - least) / 2.0 if greatest > least else Float64(1.0)
    if counts:
        if not (greatest > least):
            raise Error("ValueError: UMAP target_metric='count' needs two different counts in y")
        steps = _count_steps(Int(least), Int(greatest), total / Float64(n))
        half = steps[len(steps) - 1] / 2.0
    var places = List[Float32](length=n, fill=Float32(0.0))
    var dst = host_list_ptr(places)

    def place(t: Int) {imm}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # this task's rows
            var above = Float64(target[i]) - least
            if counts:
                above = steps[Int(above)]
            dst.unsafe_store(i, Float32(above / half))

    host_parallelize(place, tasks)
    return places^
