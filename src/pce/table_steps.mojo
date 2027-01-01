# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TWO STEPS THAT THE CALLS OF THE FAMILY SHARE: the table of the variables' polynomials at points, and a sum by runs
(pce/cells.mojo PC_TABLE, PC_FOLD). Used by pce/pce_fn_entry.mojo and pce/structure_pulls.mojo. Once a call each. No state."""
from core.cell_call import CellCall
from pce.cells import PC_FOLD, PC_RUN, PC_TABLE, PceCells
from pce.words import Basis


def tabled[KIND: Int, DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], basis: Basis, p: Int, x: Int, n: Int) raises -> Int:
    """The table of the variables' polynomials at the n points of array x."""
    var wide = basis.most + 1
    var stride = 2 * wide if KIND == 1 else (2 * basis.most + 1 if KIND == 2 else wide)
    var table = call.room(basis.variables * n * stride)
    call.run[PC_TABLE, KIND](basis.variables * n, 12 * stride, p, x, 0, 0, table, 0)
    return table


def summed[DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], first: Int, m: Int, many: Int, answer: Int) raises:
    """The m sums of `many` numbers each, a row a sum in array `first`, into `answer`, by runs, in order; `many` 1: `first` is it."""
    var sums = first
    var runs = many
    while runs > 1:  # driver-loop: over the levels of the sum
        var fewer = (runs + PC_RUN - 1) // PC_RUN
        var next = answer if fewer == 1 else call.room(m * fewer)
        call.run[PC_FOLD](m * fewer, PC_RUN, call.says([UInt64(runs), UInt64(fewer)]), sums, 0, 0, next, 0)
        sums = next
        runs = fewer
