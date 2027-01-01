# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RESIDENT STORE OPERATIONS, a leaf (core/transport_abi.mojo "A NEW OPERATION IS A LEAF"): a fit's sample weights
tested, its classes counted and its row weights made where they lie (lane w1090c; x_prep/fit_words_device.mojo). No
import, no state: the numbers, moved unchanged out of core/transport_abi.mojo (lane w1371), imported by the callers that
ask (core/member_device_io.mojo, sequence/sequence_member.mojo) and by the store that answers
(x_prep/store_transport_device.mojo, x_prep/store_transport_schema.mojo) only. Same shippers as XP_DEV_CREATE."""

#: (lane w1090c) what the n float32 words of a slot hold as a fit's SAMPLE WEIGHTS, in one pass (x_prep/fit_words_device.mojo):
#: 1 a NaN or an infinity, 2 a word below zero, 4 a word above zero (core/admitted_weights.mojo `admitted_weight_status`'s
#: three flags). Same shippers as XP_DEV_CREATE.
comptime XP_DEV_WEIGHT_MARKS = 32 # (none)                           i: [id, n]              -> the bits
#: (lane w1090c) how many of the n int32 class codes of a slot each of the k codes from `first` on has (0: the classes; -1:
#: the rows of no class too, in the first word), into `counts` (the same file); a code outside them: -1, and `counts` is not
#: written. Same shippers.
#: (lane w1150) a second address and a fifth integer: the n codes are sequences of `steps` steps each, and only the first
#: lengths[s] steps of sequence s are counted.
comptime XP_DEV_CLASS_COUNTS = 33 # a: [counts int32 x k(, lengths)] i: [codes_id, n, k, first(, steps)] -> 0, or -1
#: (lane w1090c) a fresh slot of n float32 ROW WEIGHTS: row i's class weight table[code i] times its sample weight (the
#: words of slot weights_id; -1: none, every row 1), ONE float32 product a row (core/member_class_weight.mojo
#: `member_cw_rows`' statement). Same shippers.
comptime XP_DEV_CLASS_WEIGHT_ROWS = 34 # a: [table float32 x k]      i: [codes_id, n, k, weights_id] -> slot id
