# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE AN IDENTIFICATION RUNS: its drivers (sindy/run.mojo, simulate.mojo, asked.mojo) are written against optimize/word_column.mojo
`WordColumn`, whose two columns run the family's one unit (sindy/cells.mojo `sindy_cell`, sindy/regress.mojo `regress_cell`, trend.mojo `trend_cell`, weak.mojo `weak_cell`): `SindyHost`
across the host's cores, `SindyDevice` one GPU thread a unit.

A column holds the programs' plans in 64-bit words and one run of 64-bit words, whose places the driver lays out before it makes it; no
float32 or int32 word stands here."""
from optimize.quad_words import QuadArgs
from optimize.word_column import IntegerP, SingleP, TableP, WordBody, WordDevice, WordHost, WordP
from sindy.cells import sindy_cell
from sindy.regress import regress_cell
from sindy.trend import trend_cell
from sindy.weak import weak_cell
from sindy.words import SC_STLSQ, SC_TREND_FIRST, SC_WEAK_FIRST


struct SindyBody(WordBody):
    """The four cells as the body the columns run."""

    @staticmethod
    @always_inline
    def unit[CELL: Int, KIND: Int](u: Int, a: QuadArgs, plans: WordP, singles: SingleP, words: WordP, integers: IntegerP, table: TableP, own: WordP,
                                   own_singles: SingleP):
        comptime if CELL >= SC_WEAK_FIRST:
            weak_cell[CELL](u, a, words, own)
        elif CELL >= SC_TREND_FIRST:
            trend_cell[CELL](u, a, words, own)
        elif CELL >= SC_STLSQ:
            regress_cell[CELL](u, a, words, own)
        else:
            sindy_cell[CELL](u, a, plans, words, own)


comptime SindyHost = WordHost[SindyBody]
comptime SindyDevice = WordDevice[SindyBody]
