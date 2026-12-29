# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The launch of one pass over the units of a hand-off slot (its rows or its words): 256 threads a block, at most 65535
blocks, and past those each thread takes the next unit a whole launch further on. The slot operations of
x_prep/store_transport_device.mojo launch so. A leaf, no import, no state."""

comptime PASS_TPB = 256
comptime PASS_MAX_BLOCKS = 65535


@always_inline
def pass_grid(units: Int) -> Int:
    """The blocks of a pass over `units` units, at least one."""
    return max(1, min((units + PASS_TPB - 1) // PASS_TPB, PASS_MAX_BLOCKS))
