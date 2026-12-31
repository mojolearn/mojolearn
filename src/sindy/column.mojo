# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE AN IDENTIFICATION RUNS: the interface its driver (sindy/run.mojo) is written against. `SindyHost` (sindy/host_run.mojo) runs a
launch's units across the host's cores, `SindyDevice` (sindy/device.mojo) one GPU thread a unit; the unit is one function
(sindy/cells.mojo `sindy_cell`, sindy/regress.mojo `regress_cell`).

A column holds the programs' plans in 64-bit words and one run of 64-bit words, whose places the driver lays out before it makes it."""
from optimize.quad_words import QuadArgs


trait SindyColumn(Deinitable, Movable):
    def __init__(out self, var plans: List[UInt64], words: Int) raises:
        """A column of `words` words over the programs."""
        ...

    def put(mut self, at: Int, var values: List[UInt64]) raises:
        """Words from the host, from `at` on."""
        ...

    def load(mut self, at: Int, address: Int, count: Int, wide: Bool, there: Bool) raises:
        """`count` numbers at `address`, float32 or (`wide`) float64, on the host or (`there`) on the device, from `at` on."""
        ...

    def give(mut self, at: Int, count: Int, address: Int, there: Bool) raises:
        """`count` numbers from `at` on as float32 at `address`."""
        ...

    def run[CELL: Int](mut self, units: Int, slots: Int, work: Int, a: QuadArgs) raises:
        """The units of the launch CELL; `slots` the words of one unit's own, `work` its operations (it sizes the host's tasks)."""
        ...

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        """`count` words from `at`; waits."""
        ...

    def room(mut self, count: Int) raises -> Int:
        """`count` float32 numbers of the column's own, on its side of the interconnect, to `give` to and lend: their address, good until the
        next `finish`."""
        ...

    def finish(mut self) raises:
        """Waits for everything asked."""
        ...
