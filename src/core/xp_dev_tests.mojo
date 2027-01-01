# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RESIDENT STORE OPERATIONS, a leaf (core/transport_abi.mojo "A NEW OPERATION IS A LEAF"): the tests of a slot's numbers
beside the finite one (XP_DEV_FINITE, which stays with the transport's own words). No import, no state: the numbers,
moved unchanged out of core/transport_abi.mojo (lane w1371), imported by the wrappers that ask
(core/member_device_io.mojo) and by the store that answers (x_prep/store_transport_device.mojo,
x_prep/store_transport_schema.mojo) only. Same shippers as XP_DEV_CREATE."""

#: (lane w833; one pass for both since audit w1025a) what the slot's first n_words float32 words hold, the bits of
#: core/input_device.mojo `device_buffer_marks`: 1 a finite word below zero, 2 a NaN or an infinity. Same shippers.
comptime XP_DEV_MARKS = 22         # (none)                           i: [id, n_words]        -> the bits, 0 none
#: (audit w1107a) whether any of a slot's first n_words float32 words is an infinity (core/input_device.mojo
#: `device_buffer_any_infinite`): asked of an X already found not finite, to tell a NaN, a missing value, from an infinity.
#: Same shippers.
comptime XP_DEV_INFINITE = 38     # (none)                           i: [id, n_words]        -> 1 an infinity / 0 none
#: (lane w1132c) A SLOT OF FLOAT64 WORDS, n_values of them, two of its words each, low word first (core/fold_x_word.mojo
#: `fold_x_wide_word`; XP_DEV_LENT and XP_DEV_ANSWER make one from 2 n_values words): whether every one is finite
#: (x_prep/wide_slot_device.mojo). Same shippers.
comptime XP_DEV_FINITE_WIDE = 44  # (none)                           i: [id, n_values]       -> 1 / 0
#: (lane w1132c) whether an element of a column in a slot (`wide`: of float64 words) is below its float64 word at the host
#: address, or below 0 where that is 0; not `strict`: or equal to it (the same file). Same shippers.
comptime XP_DEV_BELOW = 45        # a: [values f64 x n, or 0]        i: [id, n, wide, strict] -> 1 / 0
