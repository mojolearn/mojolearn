# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed native calls of the model-selection helpers through the
model-selection helper table (core/msel_entry_table.mojo; lane
calltable-msel, 2026-11-11). No Python: a caller passes buffer addresses and
plain words and keeps the buffers alive until the call returns. The key is
the one the model-selection bridge recorded at import
(`python/mojolearn/_native_msel_inputs.py`, read at UNPACK by
`bindings/msel_helpers_key.mojo`).

The table is resolved once, at UNPACK (`msel_helpers_ref`, called by
`bindings/msel_helpers_key.mojo`), into an `EntryRef`; a missing or mismatched
publication refuses there with the table's error, and `msel_helper` is one
indirect call through the ref (lane entry-table-zero-alloc, 2026-11-11). A run's refusal text is the
text its former Python export raised. These calls do not touch the GIL.
"""
from model_selection.msel_entry_table import (
    MselEntryKey, msel_table_entry, MSEL_HELPERS_ABI, MH_OP_COUNT,
    MH_ARANGE_I64, MH_COUNT_MASK_U8, MH_SELECT_MASK_U8_I64, MH_MASK_FROM_INDICES_U8, MH_LEAVE_RANGE_I64,
    MH_FOLD_IDS, MH_SELECT_FOLD_I64, MH_SELECT_FOLDS_I64, MH_GATHER_I32,
    MH_STORE_FREE,
    MH_PROBA_COLUMN, MH_SPLIT_TABLE_I32, MH_GROUP_FOLD_PERM_I32,
    MH_STORE_PUT, MH_STORE_TAKE_ROWS,
    MH_FIRST_SEEN_RES, MH_STRAT_FOLD_ASSIGN_RES, MH_SELECT_FOLDS_RES, MH_FOLD_IDS_RES,
    MH_GROUP_CLASS_COUNTS_RES,
    MH_PLACE_I32, MH_ROWS_WHERE_I32, MH_SELF_ROUND, MH_F64_COLUMN, MH_PLACE_W64, MH_PAIR_ROWS, MH_ROWS_EQUAL,
    MH_CLASS_COUNTS_I32,
)
from std.memory import bitcast
from core.entry_table import EntryRef, entry_ref_call, entry_ref_word


def msel_helpers_ref(key: MselEntryKey) raises -> EntryRef:
    """The model-selection helper entry the key names, resolved once."""
    return EntryRef(msel_table_entry(key, 0, String(MSEL_HELPERS_ABI), MH_OP_COUNT),
                    entry_ref_word(key.mode, key.vendor, MH_OP_COUNT))


def msel_helper[NA: Int, NP: Int](entry: EntryRef, op: Int, addrs: Array[Int, NA], ints: Array[Int, NP]) raises -> Int:
    """One model-selection helper operation through the resolved entry: one
    indirect call over the caller's inline request envelopes, no heap."""
    var floats: Array[Float64, 0] = []
    return entry_ref_call(entry, op, addrs, ints, floats)


def msel_arange_i64(entry: EntryRef, dst: Int, start: Int, n: Int) raises -> Int:
    """dst[i] = start + i for i < n, int64."""
    var addrs: Array[Int, 1] = [dst]
    var ints: Array[Int, 2] = [start, n]
    return msel_helper(entry, MH_ARANGE_I64, addrs, ints)


def msel_count_mask_u8(entry: EntryRef, mask: Int, n: Int) raises -> Int:
    """The number of nonzero bytes of the n-byte mask."""
    var addrs: Array[Int, 1] = [mask]
    var ints: Array[Int, 1] = [n]
    return msel_helper(entry, MH_COUNT_MASK_U8, addrs, ints)


def msel_select_mask_u8_i64(entry: EntryRef, mask: Int, n: Int, test: Int, train: Int) raises -> Int:
    """Ascending int64 rows whose mask byte is nonzero into `test`, the rest
    into `train` (a zero address for an empty side); returns the test
    count."""
    var addrs: Array[Int, 3] = [mask, test, train]
    var ints: Array[Int, 1] = [n]
    return msel_helper(entry, MH_SELECT_MASK_U8_I64, addrs, ints)


def msel_mask_from_indices_u8(entry: EntryRef, idx: Int, k: Int, n: Int, mask: Int) raises -> Int:
    """mask[r] = 1 for every int64 index r of the k at `idx`; returns the
    number of distinct rows set."""
    var addrs: Array[Int, 2] = [idx, mask]
    var ints: Array[Int, 2] = [k, n]
    return msel_helper(entry, MH_MASK_FROM_INDICES_U8, addrs, ints)


def msel_leave_range_i64(entry: EntryRef, n: Int, lo: Int, hi: Int, train: Int, test: Int) raises -> Int:
    """test = rows [lo, hi), train = rows [0, lo) then [hi, n), ascending
    int64. Returns hi - lo."""
    var addrs: Array[Int, 2] = [train, test]
    var ints: Array[Int, 3] = [n, lo, hi]
    return msel_helper(entry, MH_LEAVE_RANGE_I64, addrs, ints)


def msel_fold_ids(entry: EntryRef, codes: Int, n: Int, n_classes: Int, n_splits: Int, counts: Int,
                  folds: Int, fold_counts: Int) raises -> Int:
    """The unshuffled default folds as one int32 fold id per row (`codes` 0:
    KFold; else the stratified dealing with int64 class counts)."""
    var addrs: Array[Int, 4] = [codes, counts, folds, fold_counts]
    var ints: Array[Int, 3] = [n, n_classes, n_splits]
    return msel_helper(entry, MH_FOLD_IDS, addrs, ints)


def msel_select_fold_i64(entry: EntryRef, folds: Int, n: Int, fold: Int, test: Int, train: Int) raises -> Int:
    """Ascending int64 rows with fold id `fold` into `test`, every other row
    into `train`; returns the test count."""
    var addrs: Array[Int, 3] = [folds, test, train]
    var ints: Array[Int, 2] = [n, fold]
    return msel_helper(entry, MH_SELECT_FOLD_I64, addrs, ints)


def msel_select_folds_i64(entry: EntryRef, folds: Int, n: Int, k: Int, sizes: Int, tests: Int,
                          trains: Int) raises -> Int:
    """`select_fold_i64` of every fold 0..k-1 into the arrays whose int64
    addresses are tests[f] / trains[f]; -1 when every test count equals
    sizes[f], else the first fold that differs."""
    var addrs: Array[Int, 4] = [folds, sizes, tests, trains]
    var ints: Array[Int, 2] = [n, k]
    return msel_helper(entry, MH_SELECT_FOLDS_I64, addrs, ints)


def msel_gather_i32(entry: EntryRef, table: Int, n_table: Int, codes: Int, n: Int, dst: Int) raises -> Int:
    """dst[i] = table[codes[i]], int32 codes into an int32 table."""
    var addrs: Array[Int, 3] = [table, codes, dst]
    var ints: Array[Int, 2] = [n_table, n]
    return msel_helper(entry, MH_GATHER_I32, addrs, ints)




# REMOVED (lane vdf-scope-cv, 2026-11-24): msel_gather_i64, msel_store_alloc, msel_store_read and
# msel_scatter_rows (operations 10, 13, 14, 16 retired, core/msel_entry_table.mojo).


# REMOVED (lane vdf-scope-split, 2026-11-24): msel_first_seen_i32 and msel_strat_fold_assign_i32
# (operations 11, 12 retired; their stored-code forms are msel_first_seen_res / msel_strat_fold_assign_res).


def msel_store_free(entry: EntryRef, id: Int) raises -> Int:
    """Release block `id`."""
    var addrs: Array[Int, 0] = []
    var ints: Array[Int, 1] = [id]
    return msel_helper(entry, MH_STORE_FREE, addrs, ints)




def msel_proba_column(entry: EntryRef, src: Int, code: Int, n: Int, k: Int, col: Int, dst: Int) raises -> Int:
    """Column `col` of an n x k float32/float64 buffer as float32."""
    var addrs: Array[Int, 2] = [src, dst]
    var ints: Array[Int, 4] = [code, n, k, col]
    return msel_helper(entry, MH_PROBA_COLUMN, addrs, ints)


def msel_split_table_i32(entry: EntryRef, perm: Int, m: Int, n_test: Int, n_train: Int, counts: Int,
                         table: Int, sums: Int) raises -> Int:
    """GroupShuffleSplit's per-group side table and side row sums."""
    var addrs: Array[Int, 4] = [perm, counts, table, sums]
    var ints: Array[Int, 3] = [m, n_test, n_train]
    return msel_helper(entry, MH_SPLIT_TABLE_I32, addrs, ints)


def msel_group_fold_perm_i32(entry: EntryRef, counts: Int, m: Int, n_folds: Int, perm: Int, dst: Int,
                             sizes: Int) raises -> Int:
    """Shuffled GroupKFold: the permuted groups in n_folds nearly equal runs,
    int32 dst[g] and int64 sizes[f]."""
    var addrs: Array[Int, 4] = [counts, perm, dst, sizes]
    var ints: Array[Int, 2] = [m, n_folds]
    return msel_helper(entry, MH_GROUP_FOLD_PERM_I32, addrs, ints)




def msel_store_put(entry: EntryRef, src: Int, nbytes: Int) raises -> Int:
    """A resident copy of `nbytes` host bytes at `src` in the publisher's
    fold store; returns its id."""
    var addrs: Array[Int, 1] = [src]
    var ints: Array[Int, 1] = [nbytes]
    return msel_helper(entry, MH_STORE_PUT, addrs, ints)


def msel_store_take_rows(entry: EntryRef, src_id: Int, n_src: Int, row_bytes: Int, idx_id: Int, n_idx: Int,
                         dst: Int) raises -> Int:
    """Rows `idx_id[0:n_idx]` (a resident int64 block) of resident block
    `src_id` (`n_src` rows of `row_bytes` bytes) into host memory at `dst`."""
    var addrs: Array[Int, 1] = [dst]
    var ints: Array[Int, 5] = [src_id, n_src, row_bytes, idx_id, n_idx]
    return msel_helper(entry, MH_STORE_TAKE_ROWS, addrs, ints)


# ---------------------------------------------------------------- layout V3 (lane vdf-scope-split, 2026-11-24)


def msel_first_seen_res(entry: EntryRef, codes_id: Int, n: Int, k: Int, counts: Int, rank: Int) raises -> Int:
    """The stored codes' k int64 class sizes in first-seen order and, when
    `rank` is not null, their k int32 first-seen positions rank_of[code];
    returns the number of classes present. Nothing n-long crosses."""
    var addrs: Array[Int, 2] = [counts, rank]
    var ints: Array[Int, 3] = [codes_id, n, k]
    return msel_helper(entry, MH_FIRST_SEEN_RES, addrs, ints)


def msel_strat_fold_assign_res(entry: EntryRef, codes_id: Int, n: Int, k: Int, n_folds: Int, rank: Int,
                               width: Int, alloc: Int, perms: Int, counts: Int, sizes: Int) raises -> Int:
    """StratifiedKFold's test fold of every row of the stored codes over k
    classes, the codes renumbered by the `width`-word table `rank` (null:
    already first-seen), into a new stored fold block whose id is returned
    (free it with `msel_store_free`); the n_folds int64 fold sizes to
    `sizes`."""
    var addrs: Array[Int, 5] = [rank, alloc, perms, counts, sizes]
    var ints: Array[Int, 5] = [codes_id, n, k, n_folds, width]
    return msel_helper(entry, MH_STRAT_FOLD_ASSIGN_RES, addrs, ints)


def msel_select_folds_res(entry: EntryRef, folds_id: Int, n: Int, k: Int, sizes: Int, tests: Int,
                          trains: Int) raises -> Int:
    """`msel_select_folds_i64` over a stored fold block."""
    var addrs: Array[Int, 3] = [sizes, tests, trains]
    var ints: Array[Int, 3] = [folds_id, n, k]
    return msel_helper(entry, MH_SELECT_FOLDS_RES, addrs, ints)


def msel_fold_ids_res(entry: EntryRef, codes_id: Int, n: Int, k: Int, n_splits: Int, counts: Int,
                      fold_counts: Int) raises -> Int:
    """The unshuffled stratified default folds of the stored codes into a new
    stored fold block whose id is returned; the k int64 class counts and the
    n_splits int64 fold sizes come back."""
    var addrs: Array[Int, 2] = [counts, fold_counts]
    var ints: Array[Int, 4] = [codes_id, n, k, n_splits]
    return msel_helper(entry, MH_FOLD_IDS_RES, addrs, ints)


# ---------------------------------------------------------------- layout V4 (lane vdf-scope-split2, 2026-11-24)


def msel_group_class_counts_res(entry: EntryRef, codes_id: Int, n: Int, k: Int, groups: Int, m: Int, rank: Int,
                                n_classes: Int, dist: Int) raises -> Int:
    """StratifiedGroupKFold's m x n_classes int64 group x class table of the
    stored codes, its classes in first-seen order by the k-word table `rank`
    (null: already first-seen): dist[g * n_classes + rank[code]]. The n
    group codes at `groups` go up; the codes are read where they are."""
    var addrs: Array[Int, 3] = [groups, rank, dist]
    var ints: Array[Int, 5] = [codes_id, n, k, m, n_classes]
    return msel_helper(entry, MH_GROUP_CLASS_COUNTS_RES, addrs, ints)


# ---------------------------------------------------------------- layout V5 (lane w973)


def msel_place_i32(entry: EntryRef, table: Int, n_table: Int, codes: Int, n: Int, dst: Int, tables: Int = 1,
                   width: Int = 1) raises -> Int:
    """dst[i] = table[codes[i] + 1]: the place of each row's class, the table's first word for a row of none (-1). For
    several `tables`, one after another at `table`, the n places by each one after another at `dst`, in one step. For
    codes of `width` columns, a table a column."""
    var addrs: Array[Int, 3] = [table, codes, dst]
    var ints: Array[Int, 4] = [n_table, n, tables, width]
    return msel_helper(entry, MH_PLACE_I32, addrs, ints)


def msel_rows_where_i32(entry: EntryRef, codes: Int, n: Int, want: Int, hit: Int, rest: Int) raises -> Int:
    """The int32 numbers of the rows whose code is `want`, ascending, into `hit`, the others' into `rest` (a zero
    address: not written); returns how many the first are."""
    var addrs: Array[Int, 3] = [codes, hit, rest]
    var ints: Array[Int, 2] = [n, want]
    return msel_helper(entry, MH_ROWS_WHERE_I32, addrs, ints)


def msel_self_round(entry: EntryRef, proba: Int, m: Int, k: Int, rows: Int, place: Int, n: Int, best_only: Bool,
                    threshold: Float64, k_best: Int, round: Int, marks: Int, iters: Int) raises -> Int:
    """One self-training round (model_selection/msel_rows_host.mojo `msel_self_round_host_run`); returns the rows it
    labelled."""
    var addrs: Array[Int, 5] = [proba, rows, place, marks, iters]
    var ints: Array[Int, 7] = [m, k, n, 1 if best_only else 0, Int(bitcast[DType.int64](threshold)), k_best, round]
    return msel_helper(entry, MH_SELF_ROUND, addrs, ints)


def msel_f64_column(entry: EntryRef, src: Int, n: Int, width: Int, col: Int, dst: Int, negated: Bool = False,
                    bounds: Int = 0) raises -> Int:
    """Column `col` of the float64 rows at `src` (n x width) into the n words at `dst`, its sign turned when `negated`;
    its least and largest word into the two at `bounds` (0: not asked)."""
    var addrs: Array[Int, 3] = [src, dst, bounds]
    var ints: Array[Int, 4] = [n, width, col, 1 if negated else 0]
    return msel_helper(entry, MH_F64_COLUMN, addrs, ints)


def msel_place_w64(entry: EntryRef, table: Int, n_table: Int, codes: Int, n: Int, dst: Int) raises -> Int:
    """`msel_place_i32` over a table of 64-bit words: each row's label, the table's first word for a row of none (-1)."""
    var addrs: Array[Int, 3] = [table, codes, dst]
    var ints: Array[Int, 2] = [n_table, n]
    return msel_helper(entry, MH_PLACE_W64, addrs, ints)


def msel_pair_rows(entry: EntryRef, codes: Int, n: Int, k: Int, rows: Int, starts: Int, upper: Int = 0) raises -> Int:
    """The rows of each pair of the `k` classes, i < j in order, ascending, one pair after another at `rows`
    ((k - 1) * n int32 words); where each pair's begin at `starts` (int64, one more than the pairs); at `upper` (0: not
    asked) 1 where the row is of class j."""
    var addrs: Array[Int, 4] = [codes, rows, starts, upper]
    var ints: Array[Int, 2] = [n, k]
    return msel_helper(entry, MH_PAIR_ROWS, addrs, ints)


def msel_rows_equal(entry: EntryRef, a: Int, b: Int, n: Int, t: Int, n_b: Int, numbers: Bool, index: Int = 0,
                    dst: Int = 0) raises -> Int:
    """How many of the `n` rows of `t` 4-byte words at `a` equal their row of the `n_b` at `b` (row index[i], or i for 0);
    each row's 1 or 0 at `dst` (0: not asked). float32 words when `numbers`, else integers."""
    var addrs: Array[Int, 4] = [a, b, index, dst]
    var ints: Array[Int, 4] = [n, t, n_b, 1 if numbers else 0]
    return msel_helper(entry, MH_ROWS_EQUAL, addrs, ints)


def msel_class_counts_lists(entry: EntryRef, codes: Int, n: Int, width: Int, k: Int, lists: List[Int],
                            mut counts: List[Int32]) raises:
    """The classes of the rows of several lists among the n x `width` codes at `codes`, in one step. `lists`: for each the
    address of its int32 row numbers (0: the first ones) and how many. `counts`: for each list and column k + 1 words, the
    rows of no class, then those of each of the `k`."""
    counts = List[Int32](length=(len(lists) // 2) * width * (k + 1), fill=Int32(0))
    var addrs: Array[Int, 3] = [codes, Int(lists.unsafe_ptr()), Int(counts.unsafe_ptr())]
    var ints: Array[Int, 4] = [n, width, k, len(lists) // 2]
    _ = msel_helper(entry, MH_CLASS_COUNTS_I32, addrs, ints)
    _ = len(lists)  # read through its address by the step


def msel_class_counts_i32(entry: EntryRef, codes: Int, n_codes: Int, k: Int, counts: Int, index: Int, n: Int) raises -> Int:
    """The rows of each of the `k` classes among the `n` rows whose int32 numbers are at `index` (0: the first n) of the
    `n_codes` codes at `codes`, int32 words at `counts`; returns the rows of none of them."""
    var lists: List[Int] = [index, n]
    var words = List[Int32]()
    msel_class_counts_lists(entry, codes, n_codes, 1, k, lists, words)
    for c in range(k):  # small-loop(the classes)
        MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=counts)[c] = words[c + 1]
    return Int(words[0])
