# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The base helpers' operations and request layouts: the index, count,
reduction and comparison helpers behind one native entry per column (lane
calltable-base-helpers, 2026-11-11), `base_helpers_device_v1`
(core/base_helpers_device.mojo) and `base_helpers_host_v1`
(core/base_helpers_host.mojo). The route rows name the entry;
core/base_helpers_calls.mojo calls it.

Request layouts (a: addresses, p: Int words; no float words). The caller
owns every buffer until the synchronous call returns; nothing is retained.
  BH_CHECK_INDICES_I64    a [idx]              p [n, bound]            -> 0, 1 out of range, 2 duplicate
  BH_BINCOUNT_I64         a [src, counts]      p [code, n, k, accumulate] -> 0
  BH_REDUCE_STAT          a [src, out]         p [code, n, what]       -> HpStat kind;
                          out: five Int64 words [i, f bits, hi, mid, low]
  BH_EQUAL_ELEMENTS       a [a, b, dst]        p [code, n]             -> 0
  BH_ROW_MEANS_F64        a [src, out]         p [rows, cols]          -> rows holding +inf and -inf
  BH_ASSIGN_FOLD_I64      a [idx, folds]       p [m, n, fold]          -> 0, 1, 2
  BH_COUNT_FOLD_HITS_I64  a [idx, folds]       p [m, n, fold]          -> hits
  BH_MARK_SPLIT_ROLES_F32 a [idx, roles]       p [m, n, split, role]   -> 0, 1, 2
  BH_GATHER_ROWS_BYTES    a [src, dst, idx]    p [ns, no, width]       -> 0 (an index outside [0, ns) raises)
  BH_ALL_FINITE_F32       a [src]              p [n]                   -> 1 every float32 word finite, else 0
                                                                          (n < 0 raises)
  BH_GATHER_I32           a [table, codes, dst] p [n_table, n]         -> a status word
                                                                          (a code outside [0, n_table) raises)
BH_GATHER_ROWS_BYTES, BH_ALL_FINITE_F32 and BH_GATHER_I32 run the device
kernels on a GPU column and the host bodies on the CPU column.
"""

comptime BH_CHECK_INDICES_I64 = 0
comptime BH_BINCOUNT_I64 = 1
comptime BH_REDUCE_STAT = 2
comptime BH_EQUAL_ELEMENTS = 3
comptime BH_ROW_MEANS_F64 = 4
comptime BH_ASSIGN_FOLD_I64 = 5
comptime BH_COUNT_FOLD_HITS_I64 = 6
comptime BH_MARK_SPLIT_ROLES_F32 = 7
comptime BH_GATHER_ROWS_BYTES = 8
comptime BH_ALL_FINITE_F32 = 9
comptime BH_GATHER_I32 = 10
comptime BH_OP_COUNT = 11

#: Words of the BH_REDUCE_STAT out buffer.
comptime BH_STAT_WORDS = 5


def base_check_spans(operation: Int, aa: Int, na: Int, pp: Int, np: Int, nf: Int, result: Int) raises:
    """Refuse a request whose spans do not match the operation's layout
    before any word is read."""
    if operation < 0 or operation >= BH_OP_COUNT:
        raise Error("base helpers: unknown operation " + String(operation))
    if not result:
        raise Error("base helpers: null result word")
    if na < 0 or np < 0 or nf != 0 or (na > 0 and not aa) or (np > 0 and not pp):
        raise Error("base helpers: null or invalid request span")
    var want_a = 2
    var want_p = 2
    if operation == BH_CHECK_INDICES_I64:
        want_a = 1
    elif operation == BH_BINCOUNT_I64:
        want_p = 4
    elif operation == BH_REDUCE_STAT:
        want_p = 3
    elif operation == BH_EQUAL_ELEMENTS:
        want_a = 3
    elif operation == BH_ASSIGN_FOLD_I64 or operation == BH_COUNT_FOLD_HITS_I64:
        want_p = 3
    elif operation == BH_MARK_SPLIT_ROLES_F32:
        want_p = 4
    elif operation == BH_GATHER_ROWS_BYTES:
        want_a = 3
        want_p = 3
    elif operation == BH_ALL_FINITE_F32:
        want_a = 1
        want_p = 1
    elif operation == BH_GATHER_I32:
        want_a = 3
    if na != want_a or np != want_p:
        raise Error("base helpers: request spans do not match operation " + String(operation))


def base_word(span: Int, index: Int) -> Int:
    """Word `index` of an admitted request span."""
    return MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=span)[unsafe_offset=index]
