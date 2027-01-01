# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A RESIDENT STORE OPERATION, a leaf (core/transport_abi.mojo "A NEW OPERATION IS A LEAF"): the labels of padded
sequences, a label a step (lane w1150; x_prep/fit_words_device.mojo `steps_filled_device`). No import, no state: the
number and the two words that ask of the lengths alone, moved unchanged out of core/transport_abi.mojo (lane w1371),
imported by the callers that ask (core/member_device_io.mojo, core/member_lengths_there.mojo) and by the store that
answers (x_prep/store_transport_device.mojo, x_prep/store_transport_schema.mojo, x_prep/fit_words_device.mojo) only."""

#: (lane w1150) a fresh slot: the n four-byte labels of slot src, sequences of `steps` steps, each step from its sequence's
#: length on (float32 whole numbers, one a sequence, at the host address) as the sequence's first
#: (x_prep/fit_words_device.mojo `steps_filled_device`). Same shippers as XP_DEV_CREATE.
#: (lane w1183) The lengths' address, here and of XP_DEV_CLASS_COUNTS (core/xp_dev_fit_words.mojo), may be THE FOLD X WORD
#: of a slot that holds them (core/fold_x_word.mojo), below 0. And two values of src_id that name no slot, for what is asked
#: of the lengths alone: STEPS_OF_MARKS a fresh slot of n float32 words, 1 at a valid step and 0 at a padded one;
#: STEPS_OF_CHECK 1 when a length is no whole number from 1 to `steps`, else 0.
comptime XP_DEV_STEPS_FILLED = 46 # a: [lengths float32 x n / steps] i: [src_id, n, steps]   -> slot id
comptime STEPS_OF_MARKS = -1
comptime STEPS_OF_CHECK = -2
