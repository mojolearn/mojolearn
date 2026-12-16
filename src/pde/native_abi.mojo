# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The pde images' typed-table words (audit lane A1, wave 5), apart from the entries so the door
(bindings/pde_door.mojo, compiled into both images) reads them without importing either column's bodies."""

comptime PDE_NATIVE_ABI = "mojolearn.pde.v1"
comptime PDE_NATIVE_COUNT = 1
#: RUN of one request: a [words address], p [word count]; the entry answers 0.
comptime PDE_OP_RUN_WORDS = 0
