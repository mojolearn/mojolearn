# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LINEAR SUM ASSIGNMENT, ONE BODY (lane w550-a6, 2026-12-20; audit w550-a6a: moved here from metrics/ and made
public as `optimize.linear_sum_assignment`, operation 4 of optimize/optimize_fn_entry.mojo).

`lsa_min` is SciPy's `linear_sum_assignment(cost_matrix, maximize)` (scipy/optimize/rectangular_lsap/
rectangular_lsap.cpp `solve` and `augmenting_path`, Crouse's shortest augmenting path with dual variables, the
modified Jonker-Volgenant algorithm SciPy names), step for step: a tall matrix is transposed, `maximize` negates the
copy, a NaN or -inf entry is refused ("matrix contains invalid numeric entries"), every row is augmented in order by
`_augmenting_path` (the remaining columns walked from the last, the first lowest reduced cost taken, a free column
preferred on a tie), the duals updated and the path flipped; a row that no finite path reaches is refused ("cost matrix
is infeasible"); the pairs come back ordered by the original row.

SAME ANSWER EVERYWHERE: the costs are binary64 values used as given (the C call widens float32 and integer input to
binary64 exactly), and every floating operation is one IEEE add, subtract, negation or compare: no product, no
division, no fused operation, no reduction whose order could vary. The control flow is the comparisons'. So every CPU
returns the same pairs, ties included: the tie rule is the algorithm's own (SciPy's: the remaining columns are walked
from the last, a strictly lower reduced cost wins and an equal one wins only when its column is free).

WHY ONE HOST THREAD: the algorithm is serial by nature. Each row's augmentation reads the dual variables, the
assignment and the path the previous row's left, and each step of a path the step before it; nothing is independent
to split. It runs on the host for every column (CPU and GPU calls alike): consensus_score calls it on the
bicluster-by-bicluster similarity matrix (model structure, a few entries: a driver-level step after the matrix is
computed on the column's device), and the public `optimize.linear_sum_assignment` is a host function whatever its
matrix size (O(n^3) for n x n), as SciPy's is. State: none.
"""

from std.math import inf

comptime _INF = inf[DType.float64]()
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _augmenting_path(nc: Int, cost: List[Float64], u: List[Float64], v: List[Float64], mut path: List[Int],
                     row4col: List[Int], mut shortest: List[Float64], start: Int, mut SR: List[Bool],
                     mut SC: List[Bool], mut remaining: List[Int], mut min_val: Float64) -> Int:
    """rectangular_lsap.cpp `augmenting_path`: the sink column of the shortest augmenting path from row `start`, -1
    when the matrix is infeasible; `min_val` its length."""
    var minv = Float64(0.0)
    var num_remaining = nc
    for it in range(nc):  # driver-loop: serial, SciPy's reversed column order (the tie rule)
        remaining[it] = nc - it - 1
    for k in range(len(SR)):  # driver-loop: serial, the row marks reset (the matrix's rows)
        SR[k] = False
    for k in range(nc):  # driver-loop: serial, the column marks reset (the matrix's columns)
        SC[k] = False
        shortest[k] = _INF
    var i = start
    var sink = -1
    while sink == -1:  # driver-loop: serial, one step of the path per row reached (each reads the step before)
        var index = -1
        var lowest = _INF
        SR[i] = True
        for it in range(num_remaining):  # driver-loop: serial, the first lowest reduced cost in SciPy's column order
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


def lsa_min(cost_at: Int, nr_in: Int, nc_in: Int, maximize: Bool, mut rows: List[Int], mut cols: List[Int]) raises:
    """SciPy's `linear_sum_assignment(cost_matrix, maximize)` of the row-major nr x nc binary64 matrix at address
    `cost_at` (read, never written): `rows` (ascending) and `cols` the min(nr, nc) assigned pairs (module note)."""
    rows = List[Int]()
    cols = List[Int]()
    if nr_in == 0 or nc_in == 0:
        return
    var src = _F64P(unsafe_from_address=cost_at)
    var nr = nr_in
    var nc = nc_in
    var transpose = nc < nr
    var cost = List[Float64](capacity=nr * nc)
    if transpose:
        for j in range(nc):  # driver-loop: serial, the transposed copy SciPy makes (one pass over the matrix)
            for i in range(nr):
                cost.append(src[i * nc + j])
        nr = nc_in
        nc = nr_in
    else:
        for k in range(nr * nc):  # driver-loop: serial, the copy (one pass over the matrix)
            cost.append(src[k])
    if maximize:
        for k in range(nr * nc):  # driver-loop: serial, SciPy negates the copy for maximization (exact)
            cost[k] = -cost[k]
    for k in range(nr * nc):  # driver-loop: serial, SciPy's test for NaN and -inf entries, after the negation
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
    for cur in range(nr):  # driver-loop: serial, one augmentation per row, in order (each reads the last one's duals)
        var min_val = Float64(0.0)
        var sink = _augmenting_path(nc, cost, u, v, path, row4col, shortest, cur, SR, SC, remaining, min_val)
        if sink < 0:
            raise Error("ValueError: cost matrix is infeasible")
        u[cur] += min_val
        for i in range(nr):  # driver-loop: serial, the row duals of this augmentation
            if SR[i] and i != cur:
                u[i] += min_val - shortest[col4row[i]]
        for j in range(nc):  # driver-loop: serial, the column duals of this augmentation
            if SC[j]:
                v[j] -= min_val - shortest[j]
        var j = sink
        while True:  # driver-loop: serial, back along the path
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
        for v_at in range(nr):  # driver-loop: serial, over the transposed rows
            by_row[col4row[v_at]] = v_at
        for orig in range(nr_in):  # driver-loop: serial, over the original rows, ascending
            if by_row[orig] >= 0:
                rows.append(orig)
                cols.append(by_row[orig])
    else:
        for i in range(nr):  # driver-loop: serial, over the rows
            rows.append(i)
            cols.append(col4row[i])
