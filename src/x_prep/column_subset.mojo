# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A caller's column subset, converted ONCE at admission and split across the host cores (lane sc-kernels-fix-1,
2026-11-28): TotalCountNormalizer's `columns`, a boolean mask of n_features elements or a list of column indices, as
the float64 words the C library hands over.

  `column_mask_excl_words`       the mask's words become the float32 EXCL words the row totals read (1.0: the column is
                                 left out). No compaction: a word depends only on its own element.
  `column_indices_narrow_words`  the indices become int32 words, each tested against [0, d); the answer is the FIRST
                                 position holding an index outside it, or -1.

Each task writes its own words and one word of its own, and the tasks' words are read in the order of the columns: the
answer does not depend on the task count or order. No allocation beyond one word per task, no Python, no device. No
module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _WP = MutPointer[Int, MutUntrackedOrigin]


def column_mask_excl_words(words_address: Int, d: Int, excl_address: Int):
    """EXCL[c] = 0.0 where the mask's word c is nonzero (the column is counted), 1.0 where it is zero: the `d` float64
    words 0 / 1 at `words_address` (a boolean array's elements) into the `d` float32 words at `excl_address`."""
    if d <= 0:
        return
    var mp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=words_address)
    var ep = _F32P(unsafe_from_address=excl_address)
    var tasks = host_predict_task_count_work(d, 2 * d)  # a column: one comparison, one word stored
    var chunk = host_predict_chunk(d, tasks)

    def convert(t: Int) {imm mp, imm ep, imm chunk, imm d}:
        var hi = min(t * chunk + chunk, d)
        for c in range(t * chunk, hi):  # this task's columns: one word in, one word out
            ep.unsafe_store(c, Float32(0) if mp.unsafe_load(c) != 0.0 else Float32(1))

    host_parallelize(convert, tasks)


def column_indices_narrow_words(words_address: Int, count: Int, d: Int, indices_address: Int) -> Int:
    """The `count` column indices given as float64 words (whole numbers: the core's INTEGERS views, exact below 2**53) as
    int32 words at `indices_address`. Returns -1 when every index is in [0, d), else the first position whose index is
    not (its word and the words after it are not to be read)."""
    if count <= 0:
        return -1
    var tasks = host_predict_task_count_work(count, 4 * count)  # an index: three comparisons, one word stored
    var chunk = host_predict_chunk(count, tasks)
    var first = List[Int](length=tasks, fill=-1)
    var fp = _WP(unsafe_from_address=Int(first.unsafe_ptr()))
    var dp = _I32P(unsafe_from_address=indices_address)
    var sp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=words_address)

    def narrow(t: Int) {imm sp, imm dp, imm fp, imm chunk, imm count, imm d}:
        var hi = min(t * chunk + chunk, count)
        var bad = -1
        for j in range(t * chunk, hi):  # this task's indices: one test and one word each
            var v = sp.unsafe_load(j)
            if v != v or v < 0.0 or v >= Float64(d):
                if bad < 0:
                    bad = j
            else:
                dp.unsafe_store(j, Int32(Int(v)))
        fp.unsafe_store(t, bad)

    host_parallelize(narrow, tasks)
    var answer = -1
    for t in range(tasks):  # small-loop(one word per task, in the order of the columns)
        if answer < 0 and first[t] >= 0:
            answer = first[t]
    _ = len(first)
    return answer
