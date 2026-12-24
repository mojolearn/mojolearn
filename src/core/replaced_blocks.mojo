# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""COPIES OF X WITH SOME COLUMNS REPLACED (lane w830, 2026-12-24): what permutation_importance and partial_dependence
hand the estimator (model_selection/inspection_run.mojo). `count` blocks of the m x d float32 X lie one after another;
block b replaces its `k` columns cols[b * k + j], each either

  by X's own values at other rows (`TAKES_ROWS`): row i reads row table[words[b * k + j] * m + i] of the same column, or
  by one value for every row: the float32 whose bits are words[b * k + j].

A column named twice in a block takes its last replacement, as assigning them in order does.

ONE BODY PER WORD, `replaced_word`: the device's kernel (x_prep/replaced_blocks_device.mojo, one thread a word, the
blocks written into a hand-off slot the estimator reads) and the host column (`replaced_blocks_host`, one task a run of
words over the host's cores). Words are copied, never computed: the two columns hold the same bytes.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk

comptime ReplacedU32P = MutPointer[UInt32, MutAnyOrigin]
comptime ReplacedI32P = MutPointer[Int32, MutAnyOrigin]


@always_inline
def replaced_word[TAKES_ROWS: Bool](src: ReplacedU32P, table: ReplacedI32P, cols: ReplacedI32P, words: ReplacedU32P,
                                    m: Int, d: Int, k: Int, t: Int) -> UInt32:
    """THE ONE BODY: word `t` of the stacked blocks (module note). `table` is read with TAKES_ROWS only."""
    var cell = m * d
    var b = t // cell
    var inside = t - b * cell
    var i = inside // d
    var c = inside - i * d
    var word = src.unsafe_load(inside)
    for j in range(k):  # small-loop(the block's replaced columns)
        if Int(cols.unsafe_load(b * k + j)) == c:
            comptime if TAKES_ROWS:
                var row = Int(table.unsafe_load(Int(words.unsafe_load(b * k + j)) * m + i))
                word = src.unsafe_load(row * d + c)
            else:
                word = words.unsafe_load(b * k + j)
    return word


def replaced_blocks_host[TAKES_ROWS: Bool](dst: Int, src: Int, table: Int, cols: Int, words: Int, m: Int, d: Int,
                                           k: Int, count: Int) raises:
    """The host column: `count` blocks at `dst` (count x m x d float32 words) from the addresses of the module note's
    arrays, split over the host's cores."""
    var total = count * m * d
    if total <= 0:
        return
    var tasks = max(host_predict_task_count_work(total, total), 1)
    var chunk = host_predict_chunk(total, tasks)

    def task(u: Int) {imm dst, imm src, imm table, imm cols, imm words, imm m, imm d, imm k, imm total, imm chunk}:
        var to = ReplacedU32P(unsafe_from_address=dst)
        var x = ReplacedU32P(unsafe_from_address=src)
        var rows = ReplacedI32P(unsafe_from_address=table if TAKES_ROWS else cols)  # read with TAKES_ROWS only
        var names = ReplacedI32P(unsafe_from_address=cols)
        var given = ReplacedU32P(unsafe_from_address=words)
        for t in range(u * chunk, min((u + 1) * chunk, total)):  # native data loop (one task's words)
            to.unsafe_store(t, replaced_word[TAKES_ROWS](x, rows, names, given, m, d, k, t))

    host_parallelize(task, tasks)
