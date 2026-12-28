# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host's `sort_cols` (op 0 of x_prep/units.mojo), lane prep-cpu
2026-09-28: the SAME OUTPUT WORDS as the device's heap sort, faster.

Why the words cannot move. `sort_cols_unit` (x_prep/prims.mojo) writes
column c's values, flushed (and canonicalised when asked), ordered by
`key` (x_prep/common.mojo, DEVIATION 5402). `key` is one-to-one on every
non-NaN word and sends every NaN word to 0xFFFFFFFF. So the non-NaN prefix
of ANY correct sort by `key` is one sequence of words, whatever algorithm
produced it, and the NaN suffix is n_nan copies of one word whenever the
column holds a single NaN word (always, with `canon`). This path sorts the
32-bit keys themselves (std `sort` on UInt32, a total order on integers)
and writes each key's word back (`unkey`, the inverse of `key` off NaN).

When a column holds two or more DIFFERENT NaN words without `canon`, their
order is the heap sort's own, so that column runs the device's unit
(`sort_cols_unit`) unchanged. The check x_prep/seams/host_sort_check.mojo
holds this path to the heap sort, word for word, on columns with -0.0/+0.0,
subnormals, infinities, ties, one NaN word and mixed NaN payloads.
"""
from std.builtin.sort import sort
from std.memory import bitcast
from checks.numerics import ftz
from x_prep.common import FP, IP, p, raw, canon, key
from x_prep.prims import sort_cols_unit
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work

comptime NAN_KEY = UInt32(0xFFFFFFFF)


@always_inline
def unkey(k: UInt32) -> Float32:
    """The word `key` sent to k (k != NAN_KEY)."""
    if (k & UInt32(0x80000000)) != UInt32(0):
        return bitcast[DType.float32](k & UInt32(0x7FFFFFFF))
    return bitcast[DType.float32](~k)


def sort_cols_host_unit(t: Int, f: FP, q: IP):
    """q = [X, n, d, S, canon]; t = column: `sort_cols_unit`'s words."""
    var X = p(q, 0)
    var n = p(q, 1)
    var d = p(q, 2)
    var S = p(q, 3)
    var do_canon = p(q, 4) != 0
    var c = t
    var keys = List[UInt32](capacity=n)
    var nan_word = UInt32(0)
    var nan_count = 0
    for i in range(n):
        var v = ftz(raw(f, X + i * d + c))
        if do_canon:
            v = canon(v)
        var k = key(v)
        if k == NAN_KEY:
            var w = bitcast[DType.uint32](v)
            if nan_count == 0:
                nan_word = w
            elif w != nan_word:
                sort_cols_unit(t, f, q)
                return
            nan_count += 1
        keys.append(k)
    sort(keys)
    var m = n - nan_count
    var out = S + c * n
    for i in range(m):
        f.unsafe_store(out + i, unkey(keys[i]))
    var nw = bitcast[DType.float32](nan_word)
    for i in range(m, n):
        f.unsafe_store(out + i, nw)


# ---------------------------------------------------------------- ONE COLUMN ACROSS THE CORES (lane sc-leftovers-2)
# A stage of one column (a median, a percentile) ran its whole sort on one core: x_prep/host/program.mojo runs a
# stage that fits one task on the calling thread. `sort_cols_host_column` is that one column split across the pool.
#
# WHY THE WORDS ARE `sort_cols_host_unit`'s, FOR EVERY INPUT (the proof).
#   1. The keys are the same: each word gets the same ftz, the same canon and the same `key` as above, in its own
#      position (a chunk computes the keys of its own rows; no arithmetic is folded across rows).
#   2. The NaN rule is the same: the serial pass falls back to `sort_cols_unit` iff two NaN words of the column
#      differ. Here each chunk records its first NaN word and whether a later NaN word of the chunk differs, and
#      the column falls back iff some chunk saw two different NaN words or two chunks' first NaN words differ:
#      that is again iff two NaN words of the column differ, and the fallback is `sort_cols_host_unit` itself on
#      the same, untouched arena words (which then takes `sort_cols_unit` by its own rule). Otherwise every NaN
#      word equals one word, written n_nan times at the end, as above.
#   3. The order is the same: the output is the multiset of keys in ascending order, written back as words. A
#      multiset of integers has exactly ONE ascending sequence, so the chunk sorts and the merge give the serial
#      `sort`'s sequence whatever the chunk bounds, the task count or the order the tasks run in. There is no
#      payload, so there is no order among equal keys to preserve: equal keys are equal words (`key` is
#      one-to-one off NaN; -0.0 and +0.0 have different keys and keep their key order; every NaN key is
#      0xFFFFFFFF, the largest, so NaN words fill the last n_nan places exactly as above).
#   4. The merge places each key at its rank: key x at local index j of chunk a goes to j + (the keys below x in
#      the chunks after a) + (the keys at most x in the chunks before a). Equal keys of different chunks get
#      distinct consecutive places (lower chunk first), so the places are a permutation of [0, n) and the result
#      is the ascending sequence of point 3.
# SIZE RULE (cost reasoning, never a shape): a column under SORT_PAR_MIN keys stays on `sort_cols_host_unit`
# (a pool dispatch costs tens of microseconds, a 64k-key sort about a millisecond); above it, one task per
# SORT_PAR_CHUNK keys at least (a chunk sort of 16k keys outweighs its task's dispatch many times), at most the
# pool's workers. The merge task of chunk a walks one cursor per other chunk forward (its keys ascend), so each
# task touches its own keys times the chunk count plus every key once: about 3 n operations per task against
# n log2 n for the one-core sort.
comptime SORT_PAR_MIN = 1 << 16
comptime SORT_PAR_CHUNK = 1 << 14
comptime _U32P = MutPointer[UInt32, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


def sort_cols_host_column(t: Int, f: FP, q: IP):
    """`sort_cols_host_unit(t, f, q)`'s words for column t, the column's sort split across the pool (the proof
    above). For a stage the host runs as one task (x_prep/host/stages.mojo `host_stage`)."""
    var n = p(q, 1)
    var tasks = host_predict_task_count_work(n // SORT_PAR_CHUNK, 64 * n) if n >= SORT_PAR_MIN else 1
    if tasks <= 1:
        sort_cols_host_unit(t, f, q)
        return
    var chunk = host_predict_chunk(n, tasks)
    var nch = (n + chunk - 1) // chunk
    var X = p(q, 0)
    var d = p(q, 2)
    var do_canon = p(q, 4) != 0
    var keys = List[UInt32](length=n, fill=UInt32(0))
    var kp = _U32P(unsafe_from_address=Int(keys.unsafe_ptr()))
    # per chunk: [first NaN word, NaN count, 1 when a later NaN word of the chunk differs from the first]
    var nan_info = List[Int](length=3 * nch, fill=0)
    var np_ = _IntP(unsafe_from_address=Int(nan_info.unsafe_ptr()))

    var col = t

    def keys_task(a: Int) {imm f, imm kp, imm np_, imm X, imm d, imm n, imm chunk, imm do_canon, imm col}:
        var lo = a * chunk
        var hi = min(n, lo + chunk)
        var first = UInt32(0)
        var count = 0
        var mixed = 0
        for i in range(lo, hi):
            var v = ftz(raw(f, X + i * d + col))
            if do_canon:
                v = canon(v)
            var k = key(v)
            if k == NAN_KEY:
                var w = bitcast[DType.uint32](v)
                if count == 0:
                    first = w
                elif w != first:
                    mixed = 1
                count += 1
            kp[unsafe_offset=i] = k
        np_[unsafe_offset=3 * a] = Int(first)
        np_[unsafe_offset=3 * a + 1] = count
        np_[unsafe_offset=3 * a + 2] = mixed
        if mixed == 0:
            var span = Span(unsafe_ptr=kp.unsafe_offset(lo), length=hi - lo)
            sort(span)

    host_parallelize(keys_task, nch)
    # two different NaN words: the one-core path, whose own rule then takes `sort_cols_unit` (one spelling of the
    # NaN rule; the arena words are untouched so far)
    var have = False
    var nan_word = UInt32(0)
    for a in range(nch):  # driver-loop: over the column's chunks (at most the pool's workers)
        if np_[unsafe_offset=3 * a + 2] != 0:
            _ = keys^
            _ = nan_info^
            sort_cols_host_unit(t, f, q)
            return
        if np_[unsafe_offset=3 * a + 1] > 0:
            var w = UInt32(np_[unsafe_offset=3 * a])
            if have and w != nan_word:
                _ = keys^
                _ = nan_info^
                sort_cols_host_unit(t, f, q)
                return
            have = True
            nan_word = w
    var dst0 = p(q, 3) + t * n
    var nw = bitcast[DType.float32](nan_word)
    var cursors = List[Int](length=nch * nch, fill=0)
    var cp = _IntP(unsafe_from_address=Int(cursors.unsafe_ptr()))

    def place_task(a: Int) {imm f, imm kp, imm cp, imm n, imm chunk, imm nch, imm dst0, imm nw}:
        var lo = a * chunk
        var hi = min(n, lo + chunk)
        var cur = cp.unsafe_offset(a * nch)  # this task's own row of cursors
        for b in range(nch):  # small-loop(chunks: at most the pool's workers)
            cur[unsafe_offset=b] = b * chunk
        var ahead = 0  # keys of the other chunks placed before the current key
        for i in range(lo, hi):
            var x = kp[unsafe_offset=i]
            for b in range(nch):  # small-loop(chunks: at most the pool's workers)
                if b == a:
                    continue
                var bh = min(n, (b + 1) * chunk)
                var c = cur[unsafe_offset=b]
                if b < a:
                    while c < bh and kp[unsafe_offset=c] <= x:
                        c += 1
                else:
                    while c < bh and kp[unsafe_offset=c] < x:
                        c += 1
                ahead += c - cur[unsafe_offset=b]
                cur[unsafe_offset=b] = c
            var at = (i - lo) + ahead
            if x == NAN_KEY:
                f.unsafe_store(dst0 + at, nw)
            else:
                f.unsafe_store(dst0 + at, unkey(x))

    host_parallelize(place_task, nch)
    _ = keys^
    _ = nan_info^
    _ = cursors^
