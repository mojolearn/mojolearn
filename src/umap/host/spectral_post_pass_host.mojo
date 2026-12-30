# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""HOST COLUMN of the UMAP spectral-init post-pass.

The device form is `spectral/umap_spectral_init.mojo::_spectral_post_pass_device`.
This is the same arithmetic through the same cells
(umap/spectral_components_math.mojo THE START'S LAST STEPS), for the host oracle
(`umap_oracle.mojo::host_umap_spectral_initialize`): the first row of
largest magnitude per column is the pivot, `scale = identical_div(10, peak)`
negated when the pivot is negative, every cell becomes `sc_noised` of itself
and is then laid into [0, 10] by its column's least and greatest value.

The rows of each of the three passes are split across the host's cores in
contiguous tasks. A task keeps its own five integer words a column, folded in
task order after the pass, so the split moves no bit."""

from std.memory import bitcast

from checks.numerics import identical_div
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_list_ptr, host_predict_chunk, host_predict_task_count_work
from umap.spectral_components_math import (
    SC_SPAN_NONE, sc_boxed, sc_high, sc_high_word, sc_low, sc_low_word, sc_mag_bits, sc_noised, sc_nonfinite, sc_seed_lo,
)

#: scalar operations of one cell of a pass, for the tasks' grain: the draw's cipher, logarithm, root and cosine
comptime _CELL_WORK = 100


def host_spectral_post_pass(
    mut embedding: List[Float32], n_samples: Int, n_components: Int, seed: UInt64
) raises:
    """Row-major `n_samples x n_components`, in place. Refusals in the device
    route's order: column by column, a non-finite value before a zero peak."""
    var n = n_samples
    var nc = n_components
    var seed_lo = sc_seed_lo(seed)
    var chunk = host_predict_chunk(n, host_predict_task_count_work(n, n * nc * _CELL_WORK))
    var tasks = (n + chunk - 1) // chunk
    # five words a task and column: the peak's magnitude bits, its first row, 1 for a non-finite value, then the words
    # of the least and the greatest noised value
    var words = List[Int32](length=5 * nc * tasks, fill=Int32(0))
    var cells = host_list_ptr(embedding)
    var wp = words.unsafe_ptr()

    def peaks(t: Int) {imm}:
        for c in range(nc):
            var at = 5 * (t * nc + c)
            var peak = Int32(0)
            var pivot = Int32(0)
            for row in range(t * chunk, min((t + 1) * chunk, n)):  # this task's rows
                var v = cells.unsafe_load(row * nc + c)
                if sc_nonfinite(v):
                    wp.unsafe_store(at + 2, Int32(1))
                elif sc_mag_bits(v) > peak:
                    peak = sc_mag_bits(v)
                    pivot = Int32(row)
            wp.unsafe_store(at, peak)
            wp.unsafe_store(at + 1, pivot)

    host_parallelize(peaks, tasks)
    for c in range(nc):  # small-loop(five words a task, over the embedding's columns)
        var bad = words[5 * c + 2]
        for t in range(1, tasks):
            var at = 5 * (t * nc + c)
            bad = max(bad, words[at + 2])
            if words[at] > words[5 * c]:  # a tie keeps the earlier task's row, the first of the column
                words[5 * c] = words[at]
                words[5 * c + 1] = words[at + 1]
        if bad != Int32(0):
            raise Error("UMAP spectral solver returned a non-finite value")
        if words[5 * c] == Int32(0):
            raise Error("UMAP spectral solver returned a zero component")
        var scale = identical_div(Float32(10.0), bitcast[DType.float32](words[5 * c]))
        if (bitcast[DType.uint32](embedding[Int(words[5 * c + 1]) * nc + c]) >> UInt32(31)) != UInt32(0):
            scale = -scale
        words[5 * c + 1] = bitcast[DType.int32](scale)  # in the pivot's place, which nothing reads any more

    def scaled(t: Int) {imm}:
        for c in range(nc):
            var scale = bitcast[DType.float32](wp.unsafe_load(5 * c + 1))
            var low = SC_SPAN_NONE
            var high = SC_SPAN_NONE
            for row in range(t * chunk, min((t + 1) * chunk, n)):  # this task's rows
                var i = row * nc + c
                var v = sc_noised(cells.unsafe_load(i), scale, i, seed_lo)
                cells.unsafe_store(i, v)
                low = max(low, sc_low_word(v))
                high = max(high, sc_high_word(v))
            wp.unsafe_store(5 * (t * nc + c) + 3, low)
            wp.unsafe_store(5 * (t * nc + c) + 4, high)

    host_parallelize(scaled, tasks)
    for t in range(1, tasks):  # small-loop(two words a task and column)
        for c in range(nc):
            words[5 * c + 3] = max(words[5 * c + 3], words[5 * (t * nc + c) + 3])
            words[5 * c + 4] = max(words[5 * c + 4], words[5 * (t * nc + c) + 4])

    def boxed(t: Int) {imm}:
        for c in range(nc):
            var low = sc_low(wp.unsafe_load(5 * c + 3))
            var high = sc_high(wp.unsafe_load(5 * c + 4))
            for row in range(t * chunk, min((t + 1) * chunk, n)):  # this task's rows
                var i = row * nc + c
                cells.unsafe_store(i, sc_boxed(cells.unsafe_load(i), low, high))

    host_parallelize(boxed, tasks)
    _ = len(words)  # read and written through their addresses above
    _ = len(embedding)
