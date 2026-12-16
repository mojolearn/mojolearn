# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The causal GPU image's typed-table words (lane typed-core-L8 wave 4f), apart from the entry so the door
(bindings/causal_unpack.mojo, compiled into the host image too) reads them without importing the device bodies
(audit lane A1 wave 5: the door imported causal/native_entry.mojo, which pulled causal/device.mojo into the host
image)."""

comptime CAUSAL_NATIVE_ABI = "mojolearn.causal.v1"
comptime CAUSAL_NATIVE_COUNT = 1
comptime CAUSAL_OP_DEVICE_RUN = 0
