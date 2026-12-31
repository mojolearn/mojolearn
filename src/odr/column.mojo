# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHERE THE ORTHOGONAL DISTANCE REGRESSION RUNS: the interface its driver (odr/solve.mojo) is written against, in the form of the quadrature
functions' (optimize/quad_column.mojo). `OdrHost` (odr/host_run.mojo) runs a launch's units across the host's cores, `OdrDevice`
(odr/device.mojo) one GPU thread a unit; the unit is one function (odr/cells.mojo `odr_cell`, odr/adjoint_cells.mojo `adjoint_cell`).

A column holds the programs' plans, in 64-bit words and, for the gradient's second derivatives, in float32, and one run of 64-bit words laid
out by odr/words.mojo. An array of the caller is float32 with one number's observations side by side, (lead, n) as SciPy has it: `load` and
`give` turn it into an observation's numbers side by side and back, on the column."""
from optimize.quad_words import QuadArgs


trait OdrColumn(Deinitable, Movable):
    def __init__(out self, var plans: List[UInt64], var singles: List[Float32], words: Int) raises:
        """A column of `words` words over the programs."""
        ...

    def put(mut self, at: Int, var values: List[UInt64]) raises:
        """Words from the host, from `at` on."""
        ...

    def load(mut self, at: Int, address: Int, lead: Int, n: Int, there: Bool) raises:
        """The float32 array (lead, n) at `address` (`there`: on the device) as n rows of `lead` words from `at` on."""
        ...

    def give(mut self, at: Int, lead: Int, n: Int, address: Int, there: Bool) raises:
        """n rows of `lead` words from `at` on as the float32 array (lead, n) at `address`."""
        ...

    def load_words(mut self, at: Int, address: Int, lead: Int, n: Int, there: Bool) raises:
        """`load` of a float64 array, in 64-bit words."""
        ...

    def give_words(mut self, at: Int, lead: Int, n: Int, address: Int, there: Bool) raises:
        """`give` into a float64 array, in 64-bit words."""
        ...

    def run[CELL: Int](mut self, units: Int, slots: Int, singles: Int, work: Int, a: QuadArgs) raises:
        """The units of the launch CELL; `slots` and `singles` the 64-bit and the float32 words of one unit's own, `work` its operations (it
        sizes the host's tasks)."""
        ...

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        """`count` words from `at`; waits."""
        ...

    def finish(mut self) raises:
        """Waits for everything asked."""
        ...
