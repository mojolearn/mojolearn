# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The (mode, vendor) key of the multi-target Ridge entry's table
(glm/linear_entry_table_multi.mojo). A leaf: no imports."""


@fieldwise_init
struct LinearEntryKey(Copyable, Movable):
    var mode: Int
    var vendor: Int
