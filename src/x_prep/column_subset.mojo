# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A caller's column subset, converted ONCE at admission and split across the host cores (lane sc-kernels-fix-1,
2026-11-28): TotalCountNormalizer's `columns`, a boolean mask of n_features bytes or a list of column indices.

Before, the door walked the mask twice on one thread (count, then compact into indices) and the indices once (range
test and narrowing). Both passes here are independent per element:

  `column_mask_excl`       the mask's bytes become the float32 EXCL words the row totals read (1.0: the column is
                           left out). No compaction: a word depends only on its own byte.
  `column_indices_narrow`  int32 or int64 indices become int32 words, each tested against [0, d); the answer is
                           the FIRST position holding an index outside it (the one the serial walk refused), or -1.

Each task writes its own words and one word of its own; the answer does not depend on the task order. No
allocation beyond one word per task, no Python, no device. No module state.
"""
from std.sys.info import num_physical_cores
from core.host_parallel import host_parallelize

comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _WP = MutPointer[Int, MutUntrackedOrigin]

#: The fewest words a host task takes: below it a split costs more than the pass (a size rule over the word
#: count, the grain of core/csr_structure_check.mojo's tasks; not a dataset shape).
comptime _MIN_WORDS_PER_TASK = 65536


def _tasks(words: Int) -> Int:
    var tasks = (words + _MIN_WORDS_PER_TASK - 1) // _MIN_WORDS_PER_TASK
    var cores = num_physical_cores()
    if tasks > cores:
        tasks = cores
    return tasks if tasks > 1 else 1


def column_mask_excl(mask_address: Int, d: Int, excl_address: Int):
    """EXCL[c] = 0.0 where the mask byte c is set (the column is counted), 1.0 where it is zero, for the `d`
    bytes at `mask_address` into the `d` float32 words at `excl_address`."""
    if d <= 0:
        return
    var mp = _U8P(unsafe_from_address=mask_address)
    var ep = _F32P(unsafe_from_address=excl_address)
    var tasks = _tasks(d)
    var chunk = (d + tasks - 1) // tasks

    def convert(t: Int) {imm mp, imm ep, imm chunk, imm d}:
        var hi = min(t * chunk + chunk, d)
        for c in range(t * chunk, hi):  # this task's columns: one byte in, one word out
            ep.unsafe_store(c, Float32(0) if mp.unsafe_load(c) != UInt8(0) else Float32(1))

    host_parallelize(convert, tasks)


def column_mask_excl_words(words_address: Int, d: Int, excl_address: Int):
    """Lane wiring-rows (parity-main G06 W-G06-1; modelled on `column_mask_excl` above, the same split): the mask
    given through the C library, `d` float64 words 0 / 1 (a boolean array's elements, the state's NEW words), into the
    `d` float32 EXCL words at `excl_address`: 0.0 where the word is nonzero (counted), 1.0 where it is zero."""
    if d <= 0:
        return
    var mp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=words_address)
    var ep = _F32P(unsafe_from_address=excl_address)
    var tasks = _tasks(d)
    var chunk = (d + tasks - 1) // tasks

    def convert(t: Int) {imm mp, imm ep, imm chunk, imm d}:
        var hi = min(t * chunk + chunk, d)
        for c in range(t * chunk, hi):  # this task's columns: one word in, one word out
            ep.unsafe_store(c, Float32(0) if mp.unsafe_load(c) != 0.0 else Float32(1))

    host_parallelize(convert, tasks)


def column_indices_narrow_words(words_address: Int, count: Int, d: Int, indices_address: Int) -> Int:
    """Lane wiring-rows (parity-main G06 W-G06-1; modelled on `column_indices_narrow` below, the same split and
    answer): the `count` column indices given through the C library as float64 words (whole numbers: the core's
    INTEGERS views, exact below 2**53) as int32 words at `indices_address`; -1 when every index is in [0, d), else the
    first position whose index is not."""
    if count <= 0:
        return -1
    var tasks = _tasks(count)
    var chunk = (count + tasks - 1) // tasks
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
    for t in range(tasks):  # small-loop(one word per task, at most the core count)
        if answer < 0 and first[t] >= 0:
            answer = first[t]
    _ = len(first)
    return answer


def column_indices_narrow(source_address: Int, wide: Bool, count: Int, d: Int, indices_address: Int) -> Int:
    """The `count` column indices at `source_address` (int64 when `wide`, else int32) as int32 words at
    `indices_address`. Returns -1 when every index is in [0, d), else the first position whose index is not (its
    word and the words after it are not to be read)."""
    if count <= 0:
        return -1
    var tasks = _tasks(count)
    var chunk = (count + tasks - 1) // tasks
    var first = List[Int](length=tasks, fill=-1)
    var fp = _WP(unsafe_from_address=Int(first.unsafe_ptr()))
    var dp = _I32P(unsafe_from_address=indices_address)

    def narrow(t: Int) {imm source_address, imm wide, imm dp, imm fp, imm chunk, imm count, imm d}:
        var hi = min(t * chunk + chunk, count)
        var bad = -1
        # the width is tested once per task and the source's view made once (lane loop-audit-10: both ran
        # inside the loop, once per index); the same test and word per index on either width
        if wide:
            var sp64 = _I64P(unsafe_from_address=source_address)
            for j in range(t * chunk, hi):  # this task's indices: one test and one word each
                var c = Int(sp64.unsafe_load(j))
                if c < 0 or c >= d:
                    if bad < 0:
                        bad = j
                else:
                    dp.unsafe_store(j, Int32(c))
        else:
            var sp32 = _I32P(unsafe_from_address=source_address)
            for j in range(t * chunk, hi):  # this task's indices: one test and one word each
                var c = Int(sp32.unsafe_load(j))
                if c < 0 or c >= d:
                    if bad < 0:
                        bad = j
                else:
                    dp.unsafe_store(j, Int32(c))
        fp.unsafe_store(t, bad)

    host_parallelize(narrow, tasks)
    var answer = -1
    for t in range(tasks):  # small-loop(one word per task, at most the core count)
        if answer < 0 and first[t] >= 0:
            answer = first[t]
    _ = len(first)
    return answer
