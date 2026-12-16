# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The neuralops images' typed-table words (audit lane A1, wave 5), apart from the entries so the door
(bindings/neuralops_door.mojo, compiled into both images) reads them without importing either column's bodies."""

comptime NEURALOPS_NATIVE_ABI = "mojolearn.neuralops.v1"
comptime NEURALOPS_NATIVE_COUNT = 1
#: RUN of one program: a [words address], p [word count]; the entry answers 0.
comptime NEURALOPS_OP_RUN_WORDS = 0
