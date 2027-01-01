# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RESIDENT STORE OPERATIONS, a leaf (core/transport_abi.mojo "A NEW OPERATION IS A LEAF"): an answer's words put in the
layout and the width its caller reads (x_prep/placed_device.mojo). No import, no state: the numbers, moved unchanged out
of core/transport_abi.mojo (lane w1371), imported by the callers that ask (core/member_predict_dst.mojo,
core/member_device_io.mojo) and by the store that answers (x_prep/store_transport_device.mojo,
x_prep/store_transport_schema.mojo) only. Same shippers as XP_DEV_CREATE."""

#: (lane w1041) slot dst's rows x cols words, column c read from slot src at starts[c] + row * steps[c], or 0 for a
#: negative start (x_prep/placed_device.mojo, which tests the count of the integers): a prediction's class columns in the
#: member's own layout. Same shippers.
comptime XP_DEV_PLACED = 25        # i: [src_id, src_words, rows, cols, dst_id, starts (cols), steps (cols)] -> 0
#: (lane w1041) slot dst's n_words float32 words, the float64 words of slot src (two of its words each) rounded once (the
#: same file). Same shippers.
comptime XP_DEV_NARROWED = 26      # (none)                           i: [src_id, n_words, dst_id] -> 0
#: (lane w1132b) slot dst's n_words float64 words (two of its words each), the float32 words of slot src widened exactly
#: (x_prep/placed_device.mojo `widened_device`): the public float64 answer of a member that computes it in float32. Same
#: shippers.
comptime XP_DEV_WIDENED = 42      # (none)                           i: [src_id, n_words, dst_id] -> 0
