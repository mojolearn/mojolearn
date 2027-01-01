# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RESIDENT STORE OPERATIONS, a leaf (core/transport_abi.mojo "A NEW OPERATION IS A LEAF"): labels, class codes and
category codes made where their words lie. No import, no state: the numbers, moved unchanged out of
core/transport_abi.mojo (lane w1371), imported by the callers that ask and by the store that answers
(x_prep/store_transport_device.mojo, x_prep/store_transport_schema.mojo) only. Same shippers as XP_DEV_CREATE."""

#: (lane w833) a fresh slot: a slot's n x d float32 rows with the categorical columns of a fitted category map (map_words
#: uint64 words, core/category_map.mojo's stored form) as their codes (x_prep/category_codes_device.mojo). Same shippers
#: as XP_DEV_CREATE.
comptime XP_DEV_CATEGORY_CODES = 21  # a: [map uint64]                 i: [src_id, n, d, map_words] -> slot id
#: (audit w1073a) a fresh slot: the rows of slot src (n x d words) whose int32 code in slot codes is `code`, in their order;
#: their count into `count`; none: -1 (x_prep/class_rows_device.mojo). Same shippers.
comptime XP_DEV_CLASS_ROWS = 27    # a: [count int32]                 i: [src_id, n, d, codes_id, code] -> slot id, or -1
#: (lane w1090) a fit's y in a slot (n four-byte words, int32 with `integer`, else float32) coded on the device
#: (x_prep/label_codes_device.mojo): a fresh slot of n int32 class codes, the ranks of the labels among the distinct ones;
#: into `said` (two int64 words) how many are distinct and the slot of their 64-bit words, ascending (two of its words
#: each). A label that is no class (a NaN, an infinity, a fraction): -1, no slot, `said` untouched. Same shippers.
comptime XP_DEV_LABEL_CODES = 29  # a: [said int64]                  i: [src_id, n, integer] -> slot id, or -1
#: (lane w1090) a fresh slot: the n int32 words of slot src as float32, each rounded once (the same file). Same shippers.
#: (lane w1150) a third integer, 1: the slot is of float64 words, every int32 exactly.
comptime XP_DEV_INTS_F32 = 30     # (none)                           i: [src_id, n(, wide)]  -> slot id
#: (lane w1090i) a fresh slot: the n int32 words table[code + 1] of the int32 class codes of a slot, each -1 (a row of no
#: class) or 0 .. k-1, read and written as integers (x_prep/fit_words_device.mojo); a code outside them: -1, no slot.
#: Same shippers.
comptime XP_DEV_CODES_MAPPED = 36 # a: [table int32 x (k + 1)]       i: [codes_id, n, k]     -> slot id, or -1
#: (lane w1132b) A PREDICTION'S LABELS on the device (x_prep/answer_labels_device.mojo): slot dst's n x cols labels of `words`
#: four-byte words each (1 or 2), read from a table of k labels a column as integers. The class codes: `width` 0, the n x cols
#: int32 words of slot src; else (cols 1) the class each of the n rows x width float32 words of slot src names, as a
#: classifier's predict reads its scores (core/largest_code.mojo). A code outside 0 .. k-1: -1. k 0, no table: the int32 words
#: themselves, widened to int64 for `words` 2. Same shippers.
comptime XP_DEV_LABELS = 41       # a: [table int32 x cols k words]  i: [src_id, n, cols, width, k, words, dst_id] -> 0, or -1
