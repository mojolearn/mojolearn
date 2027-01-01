# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE AVERAGE OF AN ESTIMATOR'S ANSWER OVER THE ROWS OF EACH BLOCK (lane w830, 2026-12-24): numpy's
`average(response, axis=0, weights=sample_weight)` of partial_dependence (model_selection/inspection_run.mojo) for
`count` blocks of n rows and `outs` of the answer's `cols` columns (the first of them `take`).

ONE BODY, TWO PASSES, on every column (x_prep/inspection_device.mojo runs them as kernels, `row_averages_host` over the
host's cores): `average_part` sums one run of AVERAGE_RUN rows, ascending (the weighted values and the weights);
`average_whole` adds a cell's runs, ascending, and divides. Binary64 over core/d64_words.mojo words, every product
pinned, so the order of the additions is the arrays' and every column holds the same word.
"""
from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, dcanon, ddiv, dfrom_f32, dmul
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk

comptime AverageD64P = MutPointer[UInt64, MutAnyOrigin]
comptime AverageF32P = MutPointer[Float32, MutAnyOrigin]

#: the rows one unit of the first pass adds (a size rule: a run's record is a small part of its work)
comptime AVERAGE_RUN = 256


@always_inline
def average_runs(n: Int) -> Int:
    return (n + AVERAGE_RUN - 1) // AVERAGE_RUN


@always_inline
def average_number[V: DType](values: MutPointer[Scalar[V], MutAnyOrigin], at: Int) -> D64:
    """Number `at` of an answer: a float64's word, or a float32 widened exactly."""
    comptime if V == DType.float32:
        return dfrom_f32(rebind[Float32](values.unsafe_load(at)))
    else:
        return rebind[UInt64](values.unsafe_load(at))


@always_inline
def average_part[WEIGHTED: Bool, V: DType = DType.uint64](
        values: MutPointer[Scalar[V], MutAnyOrigin], weights: AverageF32P, n: Int, cols: Int, take: Int, outs: Int, runs: Int,
        dst: AverageD64P, u: Int):
    """Unit `u` = (block x outs + output) x runs + run: two words at dst[2 u], the run's weighted sum and its weight. V: the
    answer's numbers, float64 words or float32."""
    var cell = u // runs
    var run = u - cell * runs
    var block = cell // outs
    var column = take + cell - block * outs
    var total = D64_ZERO
    var weight = D64_ZERO
    for r in range(run * AVERAGE_RUN, min((run + 1) * AVERAGE_RUN, n)):  # native data loop (one run's rows)
        var v = average_number[V](values, (block * n + r) * cols + column)
        comptime if WEIGHTED:
            var w = dfrom_f32(weights.unsafe_load(r))
            total = dadd(total, dmul(w, v))
            weight = dadd(weight, w)
        else:
            total = dadd(total, v)
            weight = dadd(weight, D64_ONE)
    dst.unsafe_store(2 * u, total)
    dst.unsafe_store(2 * u + 1, weight)


@always_inline
def average_whole(parts: AverageD64P, runs: Int, cells: Int, dst: AverageD64P, cell: Int):
    """Cell `cell`: its runs added in order, the sum over the weight at dst[cell]; the weight itself (the same for every
    cell) at dst[cells], by cell 0."""
    var total = D64_ZERO
    var weight = D64_ZERO
    for run in range(runs):  # native data loop (one cell's runs)
        var at = 2 * (cell * runs + run)
        total = dadd(total, parts.unsafe_load(at))
        weight = dadd(weight, parts.unsafe_load(at + 1))
    dst.unsafe_store(cell, dcanon(ddiv(total, weight)))
    if cell == 0:
        dst.unsafe_store(cells, weight)


def row_averages_host(values: Int, weights: Int, n: Int, cols: Int, take: Int, outs: Int, count: Int, dst: Int) raises:
    """The host column (module note): count x outs averages and then the weights' sum, float64 words at `dst`, of the
    float64 answer at `values` (count x n rows of `cols`); `weights` n float32 words, 0: none."""
    var runs = average_runs(n)
    var cells = count * outs
    var parts = List[UInt64](length=max(2 * cells * runs, 1), fill=UInt64(0))
    var parts_at = Int(parts.unsafe_ptr())
    var units = cells * runs
    var tasks = max(host_predict_task_count_work(units, cells * n), 1)
    var chunk = host_predict_chunk(units, tasks)

    def add(t: Int) {imm values, imm weights, imm n, imm cols, imm take, imm outs, imm runs, imm parts_at, imm units,
                      imm chunk}:
        var v = AverageD64P(unsafe_from_address=values)
        var w = AverageF32P(unsafe_from_address=weights if weights != 0 else values)  # read when given only
        var p = AverageD64P(unsafe_from_address=parts_at)
        for u in range(t * chunk, min((t + 1) * chunk, units)):  # native data loop (one task's runs)
            if weights != 0:
                average_part[True, DType.uint64](v, w, n, cols, take, outs, runs, p, u)
            else:
                average_part[False, DType.uint64](v, w, n, cols, take, outs, runs, p, u)

    host_parallelize(add, tasks)

    def fold(cell: Int) {imm parts_at, imm runs, imm cells, imm dst}:
        average_whole(AverageD64P(unsafe_from_address=parts_at), runs, cells, AverageD64P(unsafe_from_address=dst), cell)

    host_parallelize(fold, cells, 4 * cells * (runs + 4))  # a cell: two sums over the runs and a division
    _ = len(parts)  # read through its address above
