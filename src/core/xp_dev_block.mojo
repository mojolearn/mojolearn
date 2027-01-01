# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A RESIDENT STORE OPERATION, a leaf (core/transport_abi.mojo "A NEW OPERATION IS A LEAF"): the one block a fit's
entry reads, laid out from slots and host words (lane w1090c; x_prep/fit_words_device.mojo `block_device`). No import,
no state: the number and the kinds of a part, moved unchanged out of core/transport_abi.mojo (lane w1371), imported by
the wrapper that asks (core/member_device_io.mojo) and by the store that answers (x_prep/store_transport_device.mojo,
x_prep/store_transport_schema.mojo, x_prep/fit_words_device.mojo) only."""

#: (lane w1090c) a fresh slot of `total` words laid out from `parts` parts, one behind another, each three integers
#: (kind, source, words): kind 0 the first `words` words of slot `source`; 1 the host words at the address `source`; 2 the
#: int32 words of slot `source` as float32, each rounded once; 3 zeros (`source` unread). The one block a fit's entry reads
#: as [targets | weights | ...] when some of it lies in slots (x_prep/fit_words_device.mojo). Same shippers as XP_DEV_CREATE.
comptime XP_DEV_BLOCK = 35        # i: [total, parts, then (kind, source, words) a part] -> slot id
comptime BLOCK_PART_SLOT = 0
comptime BLOCK_PART_HOST = 1
comptime BLOCK_PART_INTS = 2
comptime BLOCK_PART_ZEROS = 3
