# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The operations, request layouts and typed calls of the parallel base entry
(lane calltable-parallel-archive, 2026-11-11), one entry a column:

  PARALLEL_TABLE_BASE  parallel/parallel_base_entry_{device,host}.mojo: the
                       cross-vendor coordinator's and workers' ordered fold
                       (training/cross_vendor_trainer_member.mojo), the forest
                       offset merge and the reference top-k merge.

(The parallel IVF table is gone, lane w1139: an index over several devices is
cut, searched and merged by the IVF entry's own operations, ivf/ivf_entry_table.mojo.)

Request layouts (a: addresses, p: Int words, no Float64 words):
  PB_REBASE_OFFSETS    a [raw, lens, out]           p [n_raw, parts, n_out]    -> 0
  PB_TOPK_MERGE_F32    a [table, out_dist, out_idx] p [shards, queries, k]     -> 0, 1 or 2
  PB_ORDERED_FOLD_F32  a [dst, shard_table]         p [n, shards]              -> fold status
                       (shard_table: an Int64 array of `shards` buffer addresses in logical
                       order; lane vdf-linalg)
"""
from core.entry_table import EntryRef, entry_ref_call

comptime PARALLEL_TABLE_BASE = 0

comptime PB_ORDERED_FOLD_F32 = 0
comptime PB_REBASE_OFFSETS = 1
comptime PB_TOPK_MERGE_F32 = 2
comptime PB_OPERATION_COUNT = 3


def parallel_entry_vendor(vendor: StaticString) -> Int:
    """The vendor word of an entry's layout word: 0 cpu, 1 metal, 2 cuda,
    3 hip, else -1."""
    if vendor == "cpu":
        return 0
    if vendor == "metal":
        return 1
    if vendor == "cuda":
        return 2
    if vendor == "hip":
        return 3
    return -1


def parallel_check_spans(family: Int, operation: Int, aa: Int, na: Int, pp: Int, np: Int,
                         nf: Int, result: Int) raises:
    """Refuse a request whose spans do not match the operation's layout
    before any word is read."""
    if not result:
        raise Error("native parallel entry: null result word")
    if na < 0 or np < 0 or nf != 0 or (na > 0 and not aa) or (np > 0 and not pp):
        raise Error("native parallel entry: null or invalid request span")
    var want_a = -1
    var want_p = -1
    if family == PARALLEL_TABLE_BASE:
        if operation == PB_REBASE_OFFSETS or operation == PB_TOPK_MERGE_F32:
            want_a = 3
            want_p = 3
        elif operation == PB_ORDERED_FOLD_F32:
            want_a = 2
            want_p = 2
    if want_a < 0:
        raise Error("native parallel entry: unknown operation " + String(operation))
    if na != want_a or np != want_p:
        raise Error("native parallel entry: request spans differ from operation " + String(operation))


# ---------------------------------------------------------------- typed calls
# The callers' side: plain addresses and words in the documented layout, one
# indirect call through the entry the caller names,
# the provider's refusal text raised unchanged. The caller keeps every
# addressed buffer alive until return.


def _parallel_call[NA: Int, NP: Int](entry: EntryRef, operation: Int, addrs: Array[Int, NA],
                                     ints: Array[Int, NP]) raises -> Int:
    var floats: Array[Float64, 0] = []
    return entry_ref_call(entry, operation, addrs, ints, floats)


def parallel_fold_pair_f32(entry: EntryRef, dst: Int, src: Int, count: Int) raises -> Int:
    """dst folded with one buffer: the ordered fold of one shard (the
    native checks' pair form; the product folds call the ordered fold)."""
    var table: List[Int64] = [Int64(src)]
    var result = parallel_ordered_fold_f32(entry, dst, Int(table.unsafe_ptr()), 1, count)
    _ = table^  # the address table outlives the call above
    return result


def parallel_ordered_fold_f32(entry: EntryRef, dst: Int, table: Int, shards: Int, count: Int) raises -> Int:
    var addrs: Array[Int, 2] = [dst, table]
    var ints: Array[Int, 2] = [count, shards]
    return _parallel_call(entry, PB_ORDERED_FOLD_F32, addrs, ints)


def parallel_rebase_offsets_i32(entry: EntryRef, raw: Int, n_raw: Int, lens: Int, parts: Int,
                                n_out: Int, dst: Int) raises -> Int:
    var addrs: Array[Int, 3] = [raw, lens, dst]
    var ints: Array[Int, 3] = [n_raw, parts, n_out]
    return _parallel_call(entry, PB_REBASE_OFFSETS, addrs, ints)


def parallel_topk_merge_f32(entry: EntryRef, table: Int, shards: Int, queries: Int, k: Int,
                            out_dist: Int, out_idx: Int) raises -> Int:
    var addrs: Array[Int, 3] = [table, out_dist, out_idx]
    var ints: Array[Int, 3] = [shards, queries, k]
    return _parallel_call(entry, PB_TOPK_MERGE_F32, addrs, ints)
