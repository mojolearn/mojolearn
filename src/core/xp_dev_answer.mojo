# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RESIDENT STORE OPERATIONS, a leaf (core/transport_abi.mojo "A NEW OPERATION IS A LEAF"): an answer that stays on
the device (lane w1132; core/device_result.mojo). No import, no state: the numbers, moved unchanged out of
core/transport_abi.mojo (lane w1371), imported by the wrapper that asks (core/member_device_io.mojo `MemberAnswer`) and
by the store that answers (x_prep/store_transport_device.mojo, x_prep/store_transport_schema.mojo) only."""

#: (lane w1132) AN ANSWER THAT STAYS ON THE DEVICE: a slot over n_words fresh four-byte words that a RESULT's device field will
#: own (core/device_result.mojo), into `made` their device address, their owner, its free word and DLPack's device type. The
#: slot stands over the words themselves, so what a member writes into it is the answer. Ended by XP_DEV_ANSWERED alone,
#: never by XP_DEV_FREE. Same shippers as XP_DEV_CREATE.
comptime XP_DEV_ANSWER = 39       # a: [made int64 x 4]              i: [n_words]            -> slot id
#: (lane w1132) the end of such a slot. With `owner` 0 the answer is complete: the NaN words of its `count` elements of member
#: dtype `dtype` are published where they lie (an integer's words are left as they are), the queue is drained and the slot
#: given back, the words untouched. With the owner the call failed: the queue is drained, the slot given back and the words
#: freed. Same shippers.
comptime XP_DEV_ANSWERED = 40     # (none)                           i: [id, address, count, owner, dtype] -> 0
