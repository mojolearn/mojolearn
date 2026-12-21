# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LINEAR SUM ASSIGNMENT, ONE BODY (lane w550-a6, 2026-12-20; w523-result.md task A6, consensus_score).

`lsa_min` is SciPy 1.x's `linear_sum_assignment(cost)` (scipy/optimize/rectangular_lsap/rectangular_lsap.cpp, Crouse's
shortest augmenting path with dual variables, the modified Jonker-Volgenant algorithm the reference names), step for
step: a tall matrix is transposed, every row is augmented in order by `_augmenting_path` (the remaining columns walked
from the last, the first lowest reduced cost taken, a column that is free preferred on a tie), the duals updated and
the path flipped; the pairs come back ordered by the original row. Every operation is a binary64 add, subtract or
compare (no product, no division), so the host gives one answer on every CPU. A NaN or -inf entry is refused in
SciPy's words, as an infeasible matrix is.

`numpy_pairwise_sum` is numpy's float64 `add.reduce` of a contiguous vector (numpy/_core/src/umath/loops_utils.h.src
`pairwise_sum`: fewer than 8 values in order, up to 128 with eight accumulators, more halved at a multiple of 8), the
sum scikit-learn takes of the matched similarities.

WHERE IT RUNS: on the host, after the similarity matrix is computed by the metric program (x_metrics/thresholds.mojo
bic_size / bic_pair, on the column's device). The matrix is k_a x k_b, one entry per pair of BICLUSTERS (model
structure, never rows or elements of the data): the assignment's loops are driver loops over that structure, serial
by nature (each augmentation reads the duals the previous one left). No state.
"""

from std.math import inf

comptime _INF = inf[DType.float64]()


def _augmenting_path(nc: Int, cost: List[Float64], u: List[Float64], v: List[Float64], mut path: List[Int],
                     row4col: List[Int], mut shortest: List[Float64], start: Int, mut SR: List[Bool],
                     mut SC: List[Bool], mut remaining: List[Int], mut min_val: Float64) -> Int:
    """rectangular_lsap.cpp `augmenting_path`: the sink column of the shortest augmenting path from row `start`, -1
    when the matrix is infeasible; `min_val` its length."""
    var minv = Float64(0.0)
    var num_remaining = nc
    for it in range(nc):  # driver-loop: over the columns (biclusters)
        remaining[it] = nc - it - 1
    for k in range(len(SR)):  # driver-loop: over the rows (biclusters)
        SR[k] = False
    for k in range(nc):  # driver-loop: over the columns (biclusters)
        SC[k] = False
        shortest[k] = _INF
    var i = start
    var sink = -1
    while sink == -1:  # driver-loop: one step of the path per row reached (biclusters)
        var index = -1
        var lowest = _INF
        SR[i] = True
        for it in range(num_remaining):  # driver-loop: over the remaining columns (biclusters)
            var j = remaining[it]
            var r = minv + cost[i * nc + j] - u[i] - v[j]
            if r < shortest[j]:
                path[j] = i
                shortest[j] = r
            # a free column is preferred among the lowest (SciPy's rule for integer-like costs)
            if shortest[j] < lowest or (shortest[j] == lowest and row4col[j] == -1):
                lowest = shortest[j]
                index = it
        minv = lowest
        if minv == _INF:
            return -1
        var j = remaining[index]
        if row4col[j] == -1:
            sink = j
        else:
            i = row4col[j]
        SC[j] = True
        num_remaining -= 1
        remaining[index] = remaining[num_remaining]
    min_val = minv
    return sink


def lsa_min(cost_in: List[Float64], nr_in: Int, nc_in: Int, mut rows: List[Int], mut cols: List[Int]) raises:
    """SciPy's `linear_sum_assignment(cost)` (minimize) of the row-major nr x nc matrix `cost_in`: `rows` (ascending)
    and `cols` the min(nr, nc) assigned pairs (module note)."""
    rows = List[Int]()
    cols = List[Int]()
    if nr_in == 0 or nc_in == 0:
        return
    var nr = nr_in
    var nc = nc_in
    var transpose = nc < nr
    var cost = List[Float64](capacity=nr * nc)
    if transpose:
        for j in range(nc):  # driver-loop: over the columns (biclusters)
            for i in range(nr):  # driver-loop: over the rows (biclusters)
                cost.append(cost_in[i * nc + j])
        nr = nc_in
        nc = nr_in
    else:
        for k in range(nr * nc):  # driver-loop: over the matrix's entries (bicluster pairs)
            cost.append(cost_in[k])
    for k in range(nr * nc):  # driver-loop: over the matrix's entries (bicluster pairs)
        if cost[k] != cost[k] or cost[k] == -_INF:
            raise Error("ValueError: matrix contains invalid numeric entries")
    var u = List[Float64](length=nr, fill=0.0)
    var v = List[Float64](length=nc, fill=0.0)
    var shortest = List[Float64](length=nc, fill=0.0)
    var path = List[Int](length=nc, fill=-1)
    var col4row = List[Int](length=nr, fill=-1)
    var row4col = List[Int](length=nc, fill=-1)
    var SR = List[Bool](length=nr, fill=False)
    var SC = List[Bool](length=nc, fill=False)
    var remaining = List[Int](length=nc, fill=0)
    for cur in range(nr):  # driver-loop: one augmentation per row (biclusters), in order
        var min_val = Float64(0.0)
        var sink = _augmenting_path(nc, cost, u, v, path, row4col, shortest, cur, SR, SC, remaining, min_val)
        if sink < 0:
            raise Error("ValueError: cost matrix is infeasible")
        u[cur] += min_val
        for i in range(nr):  # driver-loop: over the rows (biclusters)
            if SR[i] and i != cur:
                u[i] += min_val - shortest[col4row[i]]
        for j in range(nc):  # driver-loop: over the columns (biclusters)
            if SC[j]:
                v[j] -= min_val - shortest[j]
        var j = sink
        while True:  # driver-loop: back along the path (biclusters)
            var i = path[j]
            row4col[j] = i
            var swapped = col4row[i]
            col4row[i] = j
            j = swapped
            if i == cur:
                break
    if transpose:
        # argsort(col4row): the pairs ordered by the original row (col4row's values are distinct original rows)
        var by_row = List[Int](length=nr_in, fill=-1)
        for v_at in range(nr):  # driver-loop: over the transposed rows (biclusters)
            by_row[col4row[v_at]] = v_at
        for orig in range(nr_in):  # driver-loop: over the original rows (biclusters)
            if by_row[orig] >= 0:
                rows.append(orig)
                cols.append(by_row[orig])
    else:
        for i in range(nr):  # driver-loop: over the rows (biclusters)
            rows.append(i)
            cols.append(col4row[i])


def numpy_pairwise_sum(values: List[Float64], start: Int, n: Int) -> Float64:
    """numpy's float64 pairwise sum of values[start .. start + n) (module note)."""
    if n < 8:
        var res = Float64(-0.0)
        for i in range(n):  # driver-loop: over at most seven values
            res += values[start + i]
        return res
    if n <= 128:
        var r0 = values[start]
        var r1 = values[start + 1]
        var r2 = values[start + 2]
        var r3 = values[start + 3]
        var r4 = values[start + 4]
        var r5 = values[start + 5]
        var r6 = values[start + 6]
        var r7 = values[start + 7]
        var i = 8
        while i < n - (n % 8):  # driver-loop: over blocks of eight values (bicluster pairs)
            r0 += values[start + i]
            r1 += values[start + i + 1]
            r2 += values[start + i + 2]
            r3 += values[start + i + 3]
            r4 += values[start + i + 4]
            r5 += values[start + i + 5]
            r6 += values[start + i + 6]
            r7 += values[start + i + 7]
            i += 8
        var res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
        while i < n:  # driver-loop: over the last values (fewer than eight)
            res += values[start + i]
            i += 1
        return res
    var n2 = n // 2
    n2 -= n2 % 8
    return numpy_pairwise_sum(values, start, n2) + numpy_pairwise_sum(values, start + n2, n - n2)
