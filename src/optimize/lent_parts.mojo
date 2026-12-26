# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LENT ARRAYS OF ONE scipy.optimize CALL (lane w922, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2, the
recipe's steps 2 and 4), a leaf: which arrays of a request lie on the device, and where in a run's one input block their
words go.

The searches, root finders and tools of the table "mojolearn.optimize.search.v1" read their call from ONE block of float32
words (optimize/search_run.mojo `a`: the settings, the starts, the programs), built on the host. An array the schema marks
"device_read" and a session lent is not read here: its place in the block is kept, and the run copies its words there, device
to device, on the session's queue before the first launch (`SearchRun.lend`). A host array goes into the block as it did.

CARE: one bit test an array a call. A call that was lent nothing holds three empty lists (no allocation). No state."""
from core.device_write import DEVICE_ARRAY_BIT, on_device

#: the dtype word of array k is int I_DTYPE + k of the table "mojolearn.optimize.functions.v1" and int S_DTYPE + k of
#: "mojolearn.optimize.search.v1" (words none of the marking functions uses for anything else)
comptime I_DTYPE = 56
comptime S_DTYPE = 64


struct LentParts(Movable):
    """The lent arrays of one block: each one's first word there, its device address and its word count."""

    var at: List[Int]
    var address: List[Int]
    var count: List[Int]
    var room: Int  # the words of the block's last part, when that one is lent: never made on the host

    def __init__(out self):
        self.at = List[Int]()
        self.address = List[Int]()
        self.count = List[Int]()
        self.room = 0

    @always_inline
    def any(self) -> Bool:
        return len(self.at) > 0

    def hold(mut self, mut block: List[Float32], address: Int, count: Int, last: Bool = False) -> Int:
        """`count` words of the block kept for the array at device `address`; where they start. `last`: nothing follows
        them, so the host makes none of them."""
        var first = len(block)
        self.at.append(first)
        self.address.append(address)
        self.count.append(count)
        if last:
            self.room = count
        else:
            block.resize(first + count, Float32(0))
        return first
