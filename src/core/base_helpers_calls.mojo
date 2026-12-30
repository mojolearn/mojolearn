# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed native calls of the base helpers (layouts core/base_entry_table.mojo;
lane calltable-base-helpers, 2026-11-11). A caller passes the entry its route
holds, buffer addresses and plain words, and keeps the buffers alive until
the call returns; `base_helper` is one indirect call through the entry."""
from std.memory import bitcast
from core.base_entry_table import (
    BH_STAT_WORDS,
    BH_CHECK_INDICES_I64, BH_BINCOUNT_I64, BH_REDUCE_STAT, BH_EQUAL_ELEMENTS,
    BH_ROW_MEANS_F64, BH_ASSIGN_FOLD_I64, BH_COUNT_FOLD_HITS_I64, BH_MARK_SPLIT_ROLES_F32, BH_GATHER_ROWS_BYTES,
    BH_ALL_FINITE_F32, BH_GATHER_I32,
)
from core.hotpath_stat import HpStat
from core.entry_table import EntryRef, entry_ref_call


def base_helper[NA: Int, NP: Int](entry: EntryRef, op: Int, addrs: Array[Int, NA], ints: Array[Int, NP]) raises -> Int:
    """One base helper operation through the resolved entry (no floats): one
    indirect call over the caller's inline request envelopes, no heap."""
    var floats: Array[Float64, 0] = []
    return entry_ref_call(entry, op, addrs, ints, floats)


def base_check_indices_i64(entry: EntryRef, idx: Int, n: Int, bound: Int) raises -> Int:
    """0 when the n int64 indices are in [0, bound) and distinct, 1 when one
    is out of range, else 2 (a duplicate)."""
    var addrs: Array[Int, 1] = [idx]
    var ints: Array[Int, 2] = [n, bound]
    return base_helper(entry, BH_CHECK_INDICES_I64, addrs, ints)


def base_bincount_i64(entry: EntryRef, src: Int, code: Int, n: Int, k: Int, counts: Int,
                      accumulate: Bool) raises -> Int:
    """counts[v] += 1 for the n int32 (code 2) or int64 (code 3) values
    (counts zeroed first unless accumulate); a value outside [0, k) raises."""
    var addrs: Array[Int, 2] = [src, counts]
    var ints: Array[Int, 4] = [code, n, k, 1 if accumulate else 0]
    return base_helper(entry, BH_BINCOUNT_I64, addrs, ints)


def base_reduce_stat(entry: EntryRef, src: Int, code: Int, n: Int, what: Int) raises -> HpStat:
    """`reduce_stat` (min 0, max 1, float sum 2, argmax 3, integral test 4,
    exact integer sum 5) as its typed answer."""
    var words = List[Int64](length=BH_STAT_WORDS, fill=0)
    var addrs: Array[Int, 2] = [src, Int(words.unsafe_ptr())]
    var ints: Array[Int, 3] = [code, n, what]
    var kind = base_helper(entry, BH_REDUCE_STAT, addrs, ints)
    var stat = HpStat(kind, Int(words[0]), bitcast[DType.float64](words[1]), Int(words[2]), Int(words[3]),
                      Int(words[4]))
    _ = words  # keep the out buffer alive past the call and the reads above
    return stat^


def base_reduce_stat_int(entry: EntryRef, src: Int, code: Int, n: Int, what: Int) raises -> Int:
    """`reduce_stat` for an integer answer (min/max of integers, argmax,
    the integral test)."""
    return base_reduce_stat(entry, src, code, n, what).i


def base_equal_elements(entry: EntryRef, a: Int, b: Int, code: Int, n: Int, dst: Int) raises -> Int:
    """dst[i] (uint8) = 1 where a[i] == b[i] (IEEE), one dtype code."""
    var addrs: Array[Int, 3] = [a, b, dst]
    var ints: Array[Int, 2] = [code, n]
    return base_helper(entry, BH_EQUAL_ELEMENTS, addrs, ints)


def base_row_means_f64(entry: EntryRef, src: Int, rows: Int, cols: Int, dst: Int) raises -> Int:
    """fsum(row) / cols per row of a C-order float64 table; returns the
    number of rows holding +inf and -inf."""
    var addrs: Array[Int, 2] = [src, dst]
    var ints: Array[Int, 2] = [rows, cols]
    return base_helper(entry, BH_ROW_MEANS_F64, addrs, ints)


def base_assign_fold_i64(entry: EntryRef, idx: Int, m: Int, n: Int, fold: Int, folds: Int) raises -> Int:
    var addrs: Array[Int, 2] = [idx, folds]
    var ints: Array[Int, 3] = [m, n, fold]
    return base_helper(entry, BH_ASSIGN_FOLD_I64, addrs, ints)


def base_count_fold_hits_i64(entry: EntryRef, idx: Int, m: Int, folds: Int, n: Int, fold: Int) raises -> Int:
    var addrs: Array[Int, 2] = [idx, folds]
    var ints: Array[Int, 3] = [m, n, fold]
    return base_helper(entry, BH_COUNT_FOLD_HITS_I64, addrs, ints)


def base_mark_split_roles_f32(entry: EntryRef, idx: Int, m: Int, n: Int, split: Int, role: Int,
                              roles: Int) raises -> Int:
    var addrs: Array[Int, 2] = [idx, roles]
    var ints: Array[Int, 4] = [m, n, split, role]
    return base_helper(entry, BH_MARK_SPLIT_ROLES_F32, addrs, ints)


def base_gather_rows_bytes(entry: EntryRef, src: Int, dst: Int, idx: Int, ns: Int, no: Int, width: Int) raises:
    """dst row r = src row idx[r] for the `no` int64 indices, `width` bytes a
    row, of the `ns` source rows (`gather_rows_bytes`; lane mf-split4b): an
    index outside [0, ns) raises before any write."""
    var addrs: Array[Int, 3] = [src, dst, idx]
    var ints: Array[Int, 3] = [ns, no, width]
    _ = base_helper(entry, BH_GATHER_ROWS_BYTES, addrs, ints)


def base_all_finite_f32(entry: EntryRef, src: Int, n: Int) raises -> Bool:
    """Every one of the `n` float32 words at `src` is finite (`all_finite_f32`:
    the device scan on the GPU binding, the host pass on the host one; lane
    L10, wave 6). One indirect call, no heap; the caller releases the GIL
    around it as the export released it."""
    var addrs: Array[Int, 1] = [src]
    var ints: Array[Int, 1] = [n]
    return base_helper(entry, BH_ALL_FINITE_F32, addrs, ints) != 0


def base_gather_i32(entry: EntryRef, table: Int, n_table: Int, codes: Int, n: Int, dst: Int) raises -> Int:
    """dst[i] = table[codes[i]], `n` int32 codes into an `n_table` int32 table (`gather_i32`: the device gather on
    the GPU binding, the host gather with its sabotage arm on the host one, as each binding's export runs it; audit
    lane ATB, wave 6); a code outside [0, n_table) raises before any write. Answers the export's status word. One
    indirect call, no heap; the caller releases the GIL around it as the export released it."""
    var addrs: Array[Int, 3] = [table, codes, dst]
    var ints: Array[Int, 2] = [n_table, n]
    return base_helper(entry, BH_GATHER_I32, addrs, ints)
