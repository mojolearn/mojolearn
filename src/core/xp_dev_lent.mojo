# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A RESIDENT STORE OPERATION, a leaf (core/transport_abi.mojo "A NEW OPERATION IS A LEAF"): a Session's words given to
an estimator. No import, no state: one number, moved unchanged out of core/transport_abi.mojo (lane w1371), imported by
the callers that ask (core/member_device_io.mojo `MemberLent`, core/function_call.mojo) and by the store that answers
(x_prep/store_transport_device.mojo, x_prep/store_transport_schema.mojo) only."""

#: (lane w887) a fresh slot holding the n_words float32 words at device address `address` of this library's device, copied
#: device to device: a Session's tensor given to an estimator that reads a hand-off X (core/member_device_io.mojo
#: `MemberLent`). The words are complete (the Session's queue drained); waits. Same shippers as XP_DEV_CREATE.
comptime XP_DEV_LENT = 23          # (none)                           i: [address, n_words]   -> slot id
