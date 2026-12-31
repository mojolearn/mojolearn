# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE mojolearn.bayesopt RUNS: the interface its drivers (bayesopt/fit.mojo, acquire.mojo, search.mojo) are written against, in the form of
odr/column.mojo. `BoHost` runs a launch's units across the host's cores, `BoDevice` one GPU thread a unit; the unit is one function
(bayesopt/cells.mojo). A column holds one run of 64-bit words laid out by bayesopt/words.mojo, one of float32 words for the searches, their
integers and a Sobol table."""
from optimize.quad_words import QuadArgs


trait BoColumn(Deinitable, Movable):
    def __init__(out self, words: Int, singles: Int) raises:
        """A column of that many words of both widths."""
        ...

    def put(mut self, at: Int, var values: List[UInt64]) raises:
        """Words from the host, from `at` on."""
        ...

    def put_singles(mut self, at: Int, var values: List[Float32]) raises:
        ...

    def put_integers(mut self, var values: List[Int32]) raises:
        """The searches' integers, all of them."""
        ...

    def put_table(mut self, var values: List[UInt32]) raises:
        """The Sobol table the launches after this read."""
        ...

    def load(mut self, at: Int, address: Int, count: Int, wide: Bool, there: Bool) raises:
        """`count` numbers at `address` (`wide`: float64, else float32; `there`: on the device) as words from `at` on."""
        ...

    def give(mut self, at: Int, count: Int, address: Int, wide: Bool, there: Bool) raises:
        """`count` words from `at` on as float64 or float32 numbers at `address`."""
        ...

    def run[CELL: Int, KIND: Int = 0](mut self, units: Int, slots: Int, singles: Int, work: Int, a: QuadArgs) raises:
        """The units of the launch CELL; `slots` and `singles` the 64-bit and the float32 words of one unit's own, `work` its operations (it
        sizes the host's tasks)."""
        ...

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        """`count` words from `at`; waits."""
        ...

    def take_singles(mut self, at: Int, count: Int) raises -> List[Float32]:
        """`count` float32 words from `at`; waits."""
        ...

    def finish(mut self) raises:
        """Waits for everything asked."""
        ...
