# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The state-space images' typed-table words (lane typed-core-L9, wave 6), apart from the entries so the door
(bindings/statespace_door.mojo, compiled into both images) reads them without importing either column's bodies."""

comptime STATESPACE_NATIVE_ABI = "mojolearn.statespace.v1"
comptime STATESPACE_NATIVE_COUNT = 1
#: RUN of one request: a [words address], p [word count]; the entry answers 0.
comptime STATESPACE_OP_RUN_WORDS = 0
