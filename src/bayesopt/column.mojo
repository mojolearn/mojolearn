# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE mojolearn.bayesopt RUNS: its drivers (bayesopt/fit.mojo, acquire.mojo, search.mojo) are written against optimize/word_column.mojo
`WordColumn`, whose two columns run the family's one unit (bayesopt/cells.mojo): `BoHost` across the host's cores, `BoDevice` one GPU thread a
unit. The 64-bit words are laid out by bayesopt/words.mojo; the float32 words are the searches', the int32 words their settings, the table a
Sobol table; no program's plan stands here. The driver brings home the searches' info rows and the few numbers it decides by."""
from optimize.quad_words import QuadArgs
from optimize.word_column import IntegerP, SingleP, TableP, WordBody, WordDevice, WordHost, WordP
from bayesopt.cells import bo_cell


struct BoBody(WordBody):
    """`bo_cell` as the body the columns run."""

    @staticmethod
    @always_inline
    def unit[CELL: Int, KIND: Int](u: Int, a: QuadArgs, plans: WordP, singles: SingleP, words: WordP, integers: IntegerP, table: TableP, own: WordP,
                                   own_singles: SingleP):
        bo_cell[CELL, KIND](u, a, words, singles, integers, table, own, own_singles)


comptime BoHost = WordHost[BoBody]
comptime BoDevice = WordDevice[BoBody]
