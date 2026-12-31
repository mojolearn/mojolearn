# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHERE THE QUADRATURE FUNCTIONS RUN (lane w751): the interface their drivers are written against, in the form of the
sample generators' (randstreams/datasets_column.mojo). `QuadHost` (optimize/host/host_quad.mojo) runs a launch's units
across the host's cores, `QuadDevice` (optimize/device_quad.mojo) one GPU thread a unit; the unit is one function
(optimize/quad_cells.mojo `quad_cell`).

A column holds the programs' plans in 64-bit words (usermodel/lower.mojo `um_widen_plan`; put once, by its construction),
the work words, the points of a sample and the words an evaluation needs. A driver keeps what every round reads (a rule,
the elements' words) in front of what a round writes, so a longer round moves nothing the next one still needs."""
from max.gpu.host import DeviceBuffer

from optimize.quad_words import QuadArgs
from randstreams.qmc import QmcTable

comptime QUAD_RAN_HOST = 1
comptime QUAD_RAN_DEVICE = 2

#: The most values one round holds (512 MiB of words): a longer one is taken in parts.
comptime QUAD_MOST_VALUES = 64 * 1024 * 1024


trait QuadColumn(Deinitable, Movable):
    #: a program of the call calls functions of the library and is replayed (optimize/quad_asked.mojo): its values are float32 numbers,
    #: so the entry raises the tolerances to what they show. A compile-time word: the other columns' calls hold no statement of it
    comptime ASKS: Bool

    def __init__(out self, var plans: List[UInt64]) raises:
        """A column over the programs, their plans one after another."""
        ...

    def __init__(out self, var plans: List[UInt64], asker: List[DeviceBuffer[DType.uint64]]) raises:
        """The same; with an asker's buffers, on the device context they were made on (none: the family's own)."""
        ...

    def room(mut self, keep: Int, total: Int) raises:
        """At least `total` work words, the first `keep` of them as they were."""
        ...

    def put(mut self, at: Int, var values: List[UInt64]) raises:
        """Words into the work words from `at`."""
        ...

    def put_array(mut self, at: Int, address: Int, count: Int) raises:
        """The caller's `count` float64 numbers at `address` into the work words from `at`."""
        ...

    def put_device(mut self, at: Int, src: DeviceBuffer[DType.uint64], count: Int) raises:
        """The first `count` words of an asker's buffer into the work words from `at`, on the device."""
        ...

    def take_device(mut self, at: Int, count: Int, dst: DeviceBuffer[DType.uint64]) raises:
        """`count` work words from `at` into the first words of an asker's buffer, on the device; waits."""
        ...

    def sample(mut self, table: QmcTable, first: Int, n: Int, at: Int, total: Int) raises:
        """Points first .. first + n - 1 of a sequence as the points at .. at + n - 1 of a sample of `total` points."""
        ...

    def run[CELL: Int](mut self, units: Int, slots: Int, work: Int, a: QuadArgs) raises:
        """The units of the launch CELL; `slots` the 64-bit words one of its evaluations holds (0: it makes none),
        `work` a unit's operations (it sizes the host's tasks)."""
        ...

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        """`count` work words from `at`; waits."""
        ...

    def take_array(mut self, at: Int, count: Int, address: Int) raises:
        """`count` work words from `at` into the caller's float64 array at `address`; waits."""
        ...

    def ran(self) -> Int:
        """Where the launches ran."""
        ...
