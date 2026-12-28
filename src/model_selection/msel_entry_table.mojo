# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The model-selection helper table: the fold, index, gather and fold-store
helpers the base bindings export for the native model-selection doors
(`bindings/msel_*.mojo`, compiled into `_mojolearn_runtime_model_selection_host`),
as one native entry per base binding, so a door calls them with plain words
instead of through CPython (lane calltable-msel, 2026-11-11).

Modeled on `core/trees_entry_table.mojo`: the same `core/entry_table.mojo`
publication and lookup, separate slot names. Two publishers share the
layout: the GPU base binding (`bindings/_mojolearn.mojo`, its device runs in
`core/msel_helpers_device.mojo`) and the core host binding
(`bindings/_mojolearn_core_host.mojo`, `core/msel_helpers_host.mojo`). The
base binding is built in the identical tier only, so the key's mode is the
tier the binary reports and the vendor its compiled vendor (0 cpu, 1 metal,
2 cuda, 3 hip). A door reads the key the model-selection bridge recorded at
import (`python/mojolearn/_native_msel_inputs.py`, `msel_native_key`) and
calls the pointer through `core/msel_helpers_calls.mojo`.

Request layouts (a: addresses, p: Int words; no float words). The caller
owns every buffer until the synchronous call returns; nothing is retained
except the fold-store blocks, which live in the publisher's process store
until MH_STORE_FREE. A zero address is legal where the former export took
one (an empty side, no codes, no permutation).
  MH_ARANGE_I64            a [dst]                        p [start, n]           -> 0
  MH_COUNT_MASK_U8         a [mask]                       p [n]                  -> nonzero bytes
  MH_SELECT_MASK_U8_I64    a [mask, test, train]          p [n]                  -> test count
  MH_MASK_FROM_INDICES_U8  a [idx, mask]                  p [k, n]               -> rows set
  MH_LEAVE_RANGE_I64       a [train, test]                p [n, lo, hi]          -> hi - lo
  (5 retired: the train/test overlap test; explicit folds may share rows, as scikit-learn allows)
  MH_FOLD_IDS              a [codes, counts, folds, fold_counts] p [n, k, n_splits] -> 0
  MH_SELECT_FOLD_I64       a [folds, test, train]         p [n, fold]            -> test count
  MH_SELECT_FOLDS_I64      a [folds, sizes, tests, trains] p [n, k]              -> -1 or first differing fold
  MH_GATHER_I32            a [table, codes, dst]          p [n_table, n]         -> 0
  (10 retired: MH_GATHER_I64, see MH_RETIRED_10)
  (11, 12 retired: MH_FIRST_SEEN_I32, MH_STRAT_FOLD_ASSIGN_I32, see MH_RETIRED_11; their stored-code
   forms are MH_FIRST_SEEN_RES and MH_STRAT_FOLD_ASSIGN_RES below)
  (13, 14 retired: MH_STORE_ALLOC, MH_STORE_READ, see MH_RETIRED_13)
  MH_STORE_FREE            a []                           p [id]                 -> 0
  (16 retired: MH_SCATTER_ROWS, see MH_RETIRED_13)
  MH_PROBA_COLUMN          a [src, dst]                   p [code, n, k, col]    -> 0
  MH_SPLIT_TABLE_I32       a [perm, counts, table, sums]  p [m, n_test, n_train] -> 0
  MH_GROUP_FOLD_PERM_I32   a [counts, perm, dst, sizes]   p [m, n_folds]         -> 0
  (20 retired: MH_STORE_FREE_BYTES, see MH_RETIRED_20)
  MH_STORE_PUT             a [src]                        p [nbytes]             -> block id (a resident copy of host bytes)
  MH_STORE_TAKE_ROWS       a [dst]                        p [src_id, n_src, row_bytes, idx_id, n_idx] -> 0 (rows idx of block src to host)
Layout V3 (lane vdf-scope-split, 2026-11-24): the stratified splitters' label
codes stay in the store. `codes_id` is a block of n int32 sorted-order class
codes in [0, k) (MH_STORE_PUT), `folds_id` a block of n int32 fold ids that
the operation itself allocates and returns (the caller frees both with
MH_STORE_FREE). `rank` is k int32 words rank_of[code] (the first-seen
position of each code; a zero address: the codes are already in first-seen
order). The device column runs on the store's context; the host column runs
the same core functions over the host store's bytes.
  MH_FIRST_SEEN_RES        a [counts, rank]               p [codes_id, n, k]     -> classes present
                           (counts: k int64 class sizes in first-seen order; rank: k int32)
  MH_STRAT_FOLD_ASSIGN_RES a [rank, alloc, perms, counts, sizes] p [codes_id, n, k, n_folds, width] -> folds_id
                           (strat_fold_assign_i32 over the k classes of rank[codes], the rank
                           table `width` words long, the codes' range; sizes: n_folds int64 fold sizes)
  MH_SELECT_FOLDS_RES      a [sizes, tests, trains]       p [folds_id, n, k]     -> -1 or first differing fold
  MH_FOLD_IDS_RES          a [counts, fold_counts]        p [codes_id, n, k, n_splits] -> folds_id
                           (MH_FOLD_IDS with codes; KFold has no codes and keeps MH_FOLD_IDS)
Layout V4 (lane vdf-scope-split2, 2026-11-24): StratifiedGroupKFold's group x
class table over the stored codes (was the base table's bincount2_i32 over
the codes uploaded again, then a host permutation of its class columns).
`groups` is n int32 group codes in [0, m), `rank` as above (k words; zero:
the codes are already in first-seen order), `dist` m x n_classes int64.
  MH_GROUP_CLASS_COUNTS_RES a [groups, rank, dist]        p [codes_id, n, k, m, n_classes] -> 0
                           (dist[g * n_classes + rank[code]]; a row whose rank >= n_classes is
                           dropped; a code or group out of range raises bincount2_i32's words)
Layout V5 (lane w973): the row steps of the meta-estimators (model_selection/msel_rows_host.mojo,
msel_rows_device.mojo), whose fits hold class codes in which -1 is a row of no class.
  MH_PLACE_I32             a [table, codes, dst]          p [n_table, n, tables] -> 0
                           (dst[j * n + i] = table[j * n_table + codes[i] + 1], int32, for each of the `tables` tables of
                           n_table words; a code outside a table is refused)
  MH_ROWS_WHERE_I32        a [codes, hit, rest]           p [n, want]            -> rows whose code is `want`
                           (their int32 numbers, ascending, into `hit`, the others' into `rest`; a zero address: not written)
  MH_SELF_ROUND            a [proba, rows, place, marks, iters] p [m, k, n, best_only, threshold, k_best, round] -> rows taken
                           (float64 proba m x k; int32 rows m, place k, marks and iters n; threshold a float64's bits)
  MH_F64_COLUMN            a [src, dst, bounds]           p [n, width, col, negated] -> 0
                           (one float64 column, and its least and largest word unless `bounds` is a zero address)
  MH_PLACE_W64             a [table, codes, dst]          p [n_table, n]         -> 0
                           (MH_PLACE_I32 by one table of 64-bit words: a class's label)
  MH_PAIR_ROWS             a [codes, rows, starts, upper] p [n, k]               -> 0
                           (each class pair's int32 rows, ascending, one pair after another: (k - 1) * n words; int64
                           `starts` one more than the pairs; `upper` 1 where the row is of the pair's second class)
  MH_ROWS_EQUAL            a [a, b, index, dst]           p [n, t, n_b, numbers] -> rows alike
                           (rows of t 4-byte words; b's row index[i], or i for a zero address; `dst` int32 1 or 0)
  MH_CLASS_COUNTS_I32      a [codes, index, counts]       p [n_codes, n, k]      -> rows of no class
                           (counts: k int32 words, the rows of each class among the n rows index[i], or i for a zero
                           address; a code outside 0 .. k - 1 is of no class, a row number outside n_codes is refused)
Layout V6 (lane w1001): a GPU library's train_test_split of arrays lent on the session's queue.
  MH_TAKE_LENT             a [src, index, dst]            p [n, words, m, stays] -> 0
                           (dst[r] = src[index[r]], rows of `words` 4-byte words: `src` a device address, `index` m host
                           int64 row numbers, `dst` a device address when `stays`, else a host one)
Each operation is the former Python export of the same name after its
arguments were unpacked: the same checks, kernels, words and refusals.

Extending the layout requires a new V suffix, never a new loader.
Publication and lookup are small metadata operations with no independent
numerical work to split.
"""
from core.entry_table import entry_table_publish, entry_table_read
from core.native_descriptor_abi import NativeDescriptorCall

comptime MSEL_HELPERS_ABI = "mojolearn.msel.helpers.v6"

comptime MH_ARANGE_I64 = 0
comptime MH_COUNT_MASK_U8 = 1
comptime MH_SELECT_MASK_U8_I64 = 2
comptime MH_MASK_FROM_INDICES_U8 = 3
comptime MH_LEAVE_RANGE_I64 = 4
#: 5 was MH_INDICES_OVERLAP_I64 (the explicit-fold train/test overlap
#: refusal, retired 2026-11-23 lane w3-fix-b: scikit-learn accepts folds whose
#: sides share rows). The number stays reserved and is refused.
comptime MH_RETIRED_5 = 5
comptime MH_FOLD_IDS = 6
comptime MH_SELECT_FOLD_I64 = 7
comptime MH_SELECT_FOLDS_I64 = 8
comptime MH_GATHER_I32 = 9
#: 10 was MH_GATHER_I64 (learning_curve's per-fold shuffle gather, now a
#: `take_rows64` stage of the one shuffle program, bindings/msel_search_door.mojo;
#: retired lane vdf-scope-cv, 2026-11-24). The number stays reserved and is refused.
comptime MH_RETIRED_10 = 10
#: 11 was MH_FIRST_SEEN_I32 and 12 MH_STRAT_FOLD_ASSIGN_I32: the stratified
#: splitters' address forms, whose one caller (core/msel_split_plan_run.mojo)
#: now runs their stored-code forms MH_FIRST_SEEN_RES / MH_STRAT_FOLD_ASSIGN_RES
#: (lane vdf-scope-split, 2026-11-24). The numbers stay reserved and are refused.
comptime MH_RETIRED_11 = 11
comptime MH_RETIRED_12 = 12
#: 13 was MH_STORE_ALLOC, 14 MH_STORE_READ and 16 MH_SCATTER_ROWS: the
#: cross_val_predict placement block (allocated, scattered into, read back),
#: whose last caller, the identity placement of decoded labels, was deleted
#: (lane vdf-scope-cv, 2026-11-24; bindings/msel_cv_door.mojo `_decoded_labels`). The numbers
#: stay reserved and are refused.
comptime MH_RETIRED_13 = 13
comptime MH_RETIRED_14 = 14
comptime MH_STORE_FREE = 15
comptime MH_RETIRED_16 = 16
comptime MH_PROBA_COLUMN = 17
comptime MH_SPLIT_TABLE_I32 = 18
comptime MH_GROUP_FOLD_PERM_I32 = 19
#: 20 was MH_STORE_FREE_BYTES (the free device bytes that bounded how many
#: Python cross-validation units ran at once; retired 2026-11-24 lane mf-r9b
#: with those units, bindings/msel_cv_door.mojo `msel_cv_units`). The number
#: stays reserved and is refused.
comptime MH_RETIRED_20 = 20
#: Layout V2 (lane arena, 2026-11-21): the two fold-store entries the arena
#: resident owner calls as typed RUN (formerly the Python exports `msel_put`
#: and `msel_take_rows` called through the instance dictionary).
comptime MH_STORE_PUT = 21
comptime MH_STORE_TAKE_ROWS = 22
#: Layout V3 (lane vdf-scope-split, 2026-11-24): the stratified splitters'
#: fold helpers over stored blocks, so a split call puts its label codes once
#: and the first-seen codes and fold ids never cross the bus.
comptime MH_FIRST_SEEN_RES = 23
comptime MH_STRAT_FOLD_ASSIGN_RES = 24
comptime MH_SELECT_FOLDS_RES = 25
comptime MH_FOLD_IDS_RES = 26
#: Layout V4 (lane vdf-scope-split2, 2026-11-24): StratifiedGroupKFold's
#: group x class count over the stored codes, so its codes go up once.
comptime MH_GROUP_CLASS_COUNTS_RES = 27
#: Layout V5 (lane w973): the row steps of the meta-estimators.
comptime MH_PLACE_I32 = 28
comptime MH_ROWS_WHERE_I32 = 29
comptime MH_SELF_ROUND = 30
comptime MH_F64_COLUMN = 31
comptime MH_PLACE_W64 = 32
comptime MH_PAIR_ROWS = 33
comptime MH_ROWS_EQUAL = 34
comptime MH_CLASS_COUNTS_I32 = 35
#: Layout V6 (lane w1001): rows of an array a caller lent on the device.
comptime MH_TAKE_LENT = 36
comptime MH_OP_COUNT = 37


@fieldwise_init
struct MselEntryKey(Copyable, Movable):
    var mode: Int
    var vendor: Int


def msel_entry_vendor(vendor: StaticString) -> Int:
    """The key's vendor word for a compiled vendor string ("cpu" for the
    host binding, `COMPILED_VENDOR` for the GPU one): 0 cpu, 1 metal, 2 cuda,
    3 hip, else -1. `python/mojolearn/_native_msel_inputs.py` applies the
    same mapping to the string the binary's `mojolearn_vendor` returns."""
    if vendor == "cpu":
        return 0
    if vendor == "metal":
        return 1
    if vendor == "cuda":
        return 2
    if vendor == "hip":
        return 3
    return -1


def _msel_entry_key_check(key: MselEntryKey) raises:
    if key.mode < 0 or key.mode > 1 or key.vendor < 0 or key.vendor > 3:
        raise Error("native model-selection helpers: invalid tier/vendor key")


def msel_table_publish(key: MselEntryKey, publisher: Int,
    schemas: List[String], operations: List[Int], entries: List[NativeDescriptorCall]) raises:
    _msel_entry_key_check(key)
    if key.vendor == 0 and key.mode == 1:
        comptime NAME = "MojolearnEntriesMselHelpersIdenticalCPUV6"
        entry_table_publish[NAME](key.mode, key.vendor, publisher, schemas, operations, entries)
        return
    if key.vendor == 0 and key.mode == 0:
        comptime NAME = "MojolearnEntriesMselHelpersFastCPUV6"
        entry_table_publish[NAME](key.mode, key.vendor, publisher, schemas, operations, entries)
        return
    if key.vendor == 1 and key.mode == 1:
        comptime NAME = "MojolearnEntriesMselHelpersIdenticalMetalV6"
        entry_table_publish[NAME](key.mode, key.vendor, publisher, schemas, operations, entries)
        return
    if key.vendor == 1 and key.mode == 0:
        comptime NAME = "MojolearnEntriesMselHelpersFastMetalV6"
        entry_table_publish[NAME](key.mode, key.vendor, publisher, schemas, operations, entries)
        return
    if key.vendor == 2 and key.mode == 1:
        comptime NAME = "MojolearnEntriesMselHelpersIdenticalCUDAV6"
        entry_table_publish[NAME](key.mode, key.vendor, publisher, schemas, operations, entries)
        return
    if key.vendor == 2 and key.mode == 0:
        comptime NAME = "MojolearnEntriesMselHelpersFastCUDAV6"
        entry_table_publish[NAME](key.mode, key.vendor, publisher, schemas, operations, entries)
        return
    if key.vendor == 3 and key.mode == 1:
        comptime NAME = "MojolearnEntriesMselHelpersIdenticalHIPV6"
        entry_table_publish[NAME](key.mode, key.vendor, publisher, schemas, operations, entries)
        return
    if key.vendor == 3 and key.mode == 0:
        comptime NAME = "MojolearnEntriesMselHelpersFastHIPV6"
        entry_table_publish[NAME](key.mode, key.vendor, publisher, schemas, operations, entries)
        return
    raise Error("native model-selection helpers: unsupported execution key")


def msel_table_entry(key: MselEntryKey, index: Int,
    schema: String, operations: Int) raises -> NativeDescriptorCall:
    _msel_entry_key_check(key)
    if key.vendor == 0 and key.mode == 1:
        comptime NAME = "MojolearnEntriesMselHelpersIdenticalCPUV6"
        return entry_table_read[NAME](key.mode, key.vendor, index, schema, operations)
    if key.vendor == 0 and key.mode == 0:
        comptime NAME = "MojolearnEntriesMselHelpersFastCPUV6"
        return entry_table_read[NAME](key.mode, key.vendor, index, schema, operations)
    if key.vendor == 1 and key.mode == 1:
        comptime NAME = "MojolearnEntriesMselHelpersIdenticalMetalV6"
        return entry_table_read[NAME](key.mode, key.vendor, index, schema, operations)
    if key.vendor == 1 and key.mode == 0:
        comptime NAME = "MojolearnEntriesMselHelpersFastMetalV6"
        return entry_table_read[NAME](key.mode, key.vendor, index, schema, operations)
    if key.vendor == 2 and key.mode == 1:
        comptime NAME = "MojolearnEntriesMselHelpersIdenticalCUDAV6"
        return entry_table_read[NAME](key.mode, key.vendor, index, schema, operations)
    if key.vendor == 2 and key.mode == 0:
        comptime NAME = "MojolearnEntriesMselHelpersFastCUDAV6"
        return entry_table_read[NAME](key.mode, key.vendor, index, schema, operations)
    if key.vendor == 3 and key.mode == 1:
        comptime NAME = "MojolearnEntriesMselHelpersIdenticalHIPV6"
        return entry_table_read[NAME](key.mode, key.vendor, index, schema, operations)
    if key.vendor == 3 and key.mode == 0:
        comptime NAME = "MojolearnEntriesMselHelpersFastHIPV6"
        return entry_table_read[NAME](key.mode, key.vendor, index, schema, operations)
    raise Error("native model-selection helpers: unsupported execution key")


def _msel_span_shape(operation: Int) -> Tuple[Int, Int]:
    """(addresses, Int words) of an operation's request."""
    if operation == MH_ARANGE_I64:
        return (1, 2)
    if operation == MH_COUNT_MASK_U8:
        return (1, 1)
    if operation == MH_SELECT_MASK_U8_I64:
        return (3, 1)
    if operation == MH_MASK_FROM_INDICES_U8:
        return (2, 2)
    if operation == MH_LEAVE_RANGE_I64:
        return (2, 3)
    if operation == MH_FOLD_IDS:
        return (4, 3)
    if operation == MH_SELECT_FOLD_I64:
        return (3, 2)
    if operation == MH_SELECT_FOLDS_I64:
        return (4, 2)
    if operation == MH_GATHER_I32:
        return (3, 2)
    if operation == MH_STORE_FREE:
        return (0, 1)
    if operation == MH_PROBA_COLUMN:
        return (2, 4)
    if operation == MH_SPLIT_TABLE_I32:
        return (4, 3)
    if operation == MH_STORE_PUT:
        return (1, 1)
    if operation == MH_STORE_TAKE_ROWS:
        return (1, 5)
    if operation == MH_FIRST_SEEN_RES:
        return (2, 3)
    if operation == MH_STRAT_FOLD_ASSIGN_RES:
        return (5, 5)
    if operation == MH_SELECT_FOLDS_RES:
        return (3, 3)
    if operation == MH_FOLD_IDS_RES:
        return (2, 4)
    if operation == MH_GROUP_CLASS_COUNTS_RES:
        return (3, 5)
    if operation == MH_ROWS_WHERE_I32 or operation == MH_PLACE_W64:
        return (3, 2)
    if operation == MH_PLACE_I32 or operation == MH_CLASS_COUNTS_I32:
        return (3, 3)
    if operation == MH_PAIR_ROWS:
        return (4, 2)
    if operation == MH_ROWS_EQUAL:
        return (4, 4)
    if operation == MH_SELF_ROUND:
        return (5, 7)
    if operation == MH_F64_COLUMN or operation == MH_TAKE_LENT:
        return (3, 4)
    return (4, 2)  # MH_GROUP_FOLD_PERM_I32


def msel_check_spans(operation: Int, aa: Int, na: Int, pp: Int, np: Int, nf: Int, result: Int) raises:
    """Refuse a request whose spans do not match the operation's layout
    before any word is read."""
    if (operation < 0 or operation >= MH_OP_COUNT or operation == MH_RETIRED_5 or operation == MH_RETIRED_10
            or operation == MH_RETIRED_11 or operation == MH_RETIRED_12 or operation == MH_RETIRED_13 or operation == MH_RETIRED_14 or operation == MH_RETIRED_16
            or operation == MH_RETIRED_20):
        raise Error("model-selection helpers: unknown operation " + String(operation))
    if not result:
        raise Error("model-selection helpers: null result word")
    if na < 0 or np < 0 or nf != 0 or (na > 0 and not aa) or (np > 0 and not pp):
        raise Error("model-selection helpers: null or invalid request span")
    var shape = _msel_span_shape(operation)
    if na != shape[0] or np != shape[1]:
        raise Error("model-selection helpers: request spans do not match operation " + String(operation))


def msel_word(span: Int, index: Int) -> Int:
    """Word `index` of an admitted request span."""
    return MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=span)[unsafe_offset=index]
