# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF THE STEPS OVER LISTS AND MATRICES (formats/list_cells.mojo is their body, formats/list_arena.mojo launches them) and of
the steps of a family over that arena. A step's number is OT_FIRST + its kind times OT_BITS + its bits; the kinds from 0 to 31 are the ones
below, a family's own begin at 32 (ot/words.mojo, tsml/words.mojo); under OT_FIRST the steps are the sparse constructors'
(formats/sparse_make_body.mojo MK_*), which the arena's sort and widening run over the same words. The names begin as the first family's
that used them did. A leaf: words alone, no state."""

comptime OT_FIRST = 1000
comptime OT_BITS = 64

#: the numbers one thread adds of a list
comptime OT_FOLD = 256

#: the arena's first int32 words, the flags of a call: a value that is not finite; one below 0
comptime OF_NUMBER = 0
comptime OF_NEGATIVE = 1
comptime OF_COUNT = 4

comptime OK_FILL = 0        # word a0 + t becomes the word a1 itself (it goes with the launch: no upload, no wait)
comptime OK_FILL_INTS = 1   # int a0 + t becomes a1
comptime OK_FOLD = 2        # sequences of a1 numbers from a0 on, one after another: runs of OT_FOLD of each summed (bit 1: the
# greatest) to a2 + t
comptime OK_MAP = 3         # word a1 + t of word a0 + t: bits OM_*
comptime OK_WITH = 4        # word a2 + t of words a0 + t and a1 + t (or, OW_ONE set, the one word at a1): bits OW_*
comptime OK_TURN = 5        # the transpose at a1 of the a2 x a3 matrix at a0
comptime OK_PRODUCT = 6     # A B': cell t of the a3 x a4 matrix at a2; A at a0, B at a1, rows of a5 numbers
comptime OK_SQUARES = 7     # the squared distance of row i at a0 and row j at a1, (.., a4), to cell t = i a3 + j at a2
comptime OK_CHECK = 8       # word a0 + t is finite, and (bit 1) not below 0, or a flag is raised
comptime OK_OUTER = 9       # cell t = i a3 + j at a2 of the numbers i at a0 and j at a1: bit 0 their product, 1 their sum
comptime OK_BLOCK = 10      # cell t of the a2 x a3 matrix at a1: that of the a4 x a5 one at a0 where it has it; else the word at a6
# inside its rows or its columns, the one at a6 + 1 in the corner
comptime OK_LABELS = 11     # cell t = i a3 + j at a0: at least the word at a4 where int a1 + i and int a2 + j differ and that is not -1
comptime OK_NORMAL = 12     # word a0 + t the standard normal draw t of stream 0 of the seed a1
comptime OK_UNIT = 13       # number t of the a2 x a3 matrix at a0, over its column's length (its square at a1 + column), to a4 + t
comptime OK_LEAST = 14      # int a2 + t the place of the least of row t of the a3-column matrix at a0
comptime OK_MOVE = 15       # row i, number k of the answer at a4 (t = i a5 + k): x_i + y_p - x_p for p = int a2 + i; x at a0 (points
# asked), images of the known rows at a1, the known rows at a3

comptime OM_LOG = 0
comptime OM_EXP = 1
comptime OM_XLOGX = 3       # x log(x) - x, 0 at 0
comptime OM_SQUARE = 4
comptime OM_ABS = 5
comptime OM_LOG1P = 6       # log(1 + x)

comptime OW_ADD = 0
comptime OW_SUB = 1
comptime OW_MUL = 2
comptime OW_DIV = 3         # 0 where the divisor is 0
comptime OW_OFF = 4         # (x - y)^2
comptime OW_KL = 5          # x log(x / y) - x + y, y where x is 0
comptime OW_AXPY = 6        # x + (the word at a3) y
comptime OW_POWER = 7       # x^y, 0 at x = 0
comptime OW_GREATEST = 8
comptime OW_ONE = 32        # the second is one word for all
