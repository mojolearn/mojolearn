# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF mojolearn.recsys (core/schema/functions/recsys.json): the request's places, and the whole numbers a launch over an
interaction matrix reads.

THE REQUEST: array k at address k, its rank at int k, its dtype at int 12 + k, its extents from int 24 + 8 k (A_*); address 12 the
matrix products' table, which the route row fills; the settings at the ints Q_* and the floats F_*.

THE MATRIX' INTS of a launch (recsys/matrix.mojo), one run of int32 words: the head RI_*; the offsets of the rows, then (a matrix held both
ways) of the columns; the columns of the entries by rows, then the rows of the entries by columns. "Side" 0 is the matrix by its rows, side
1 by its columns. A leaf: no state."""
from pkpd.bodies import IPtr

# ---------------------------------------------------------------- the request
comptime RS_FN_ADDRESSES = 13
comptime RS_FN_INTS = 152
comptime RS_FN_FLOATS = 21
comptime I_DTYPE = 12
comptime I_EXTENTS = 24

comptime A_MATRIX = 0    # the interactions, sparse or dense
comptime A_USERS = 1     # the user factors; a factorization machine's V
comptime A_ITEMS = 2     # the item factors; its w
comptime A_GRAD = 3
comptime A_USER_BIAS = 4
comptime A_ITEM_BIAS = 5
comptime A_IMPLICIT = 6  # SVD++'s factors of the rated items; a machine's fields (int32)
comptime A_ROWS = 7      # users asked for, whole numbers
comptime A_COLUMNS = 8   # items asked for, or the only ones looked among, whole numbers
comptime A_OTHERS = 9    # the items drawn against, or left out
comptime A_SECOND = 10   # targets; the neighbours' ids
comptime A_THIRD = 11    # the neighbours' similarities; a global mean
comptime A_TABLE = 12    # x_decomp's table

comptime Q_FACTORS = 120
comptime Q_ITERATIONS = 121
comptime Q_EXPLICIT = 122
comptime Q_CG = 123
comptime Q_CG_STEPS = 124
comptime Q_LOSSES = 125
comptime Q_SEED_GIVEN = 126
comptime Q_SEED = 127
comptime Q_N = 128
comptime Q_LEAVE_LIKED = 129
comptime Q_VERIFY = 130
comptime Q_NEGATIVES = 131
comptime Q_WEIGHTING = 132
comptime Q_BY_USER = 133
comptime Q_TASK = 134
comptime Q_BATCH = 135
comptime Q_BATCH_GIVEN = 136
comptime Q_BIASED = 137
comptime Q_FORM = 138        # fixed: which member of a family of functions
comptime Q_ITEM = 139
comptime Q_WITH_X = 140
comptime Q_ANSWER = 141
comptime Q_GIVEN = 142       # from here on ten flags: which of the floats F_EACH .. are given

comptime F_REG = 0
comptime F_ALPHA = 1
comptime F_RATE = 2
comptime F_K1 = 3
comptime F_B = 4
comptime F_MEAN = 5
comptime F_STD = 6
                             # (float 7 is l2_reg, 0 in every call the schema lets through, so nothing reads it)
comptime F_REG_W = 8
comptime F_REG_V = 9
comptime F_SHARE = 10
comptime F_EACH = 11         # the steps of the biases of users and items, of the factors of users and items, the four penalties, and the
                             # step and the penalty of the implicit factors: ten numbers

# ---------------------------------------------------------------- a matrix' ints
comptime RI_ROWS = 0
comptime RI_COLS = 1
comptime RI_ENTRIES = 2
comptime RI_PTR = 3          # where the offsets of side 0 begin, then of side 1
comptime RI_IDX = 5          # where the columns of side 0 begin, then the rows of side 1
comptime RI_SEED = 7         # the seed in four parts of 16 bits
comptime RI_K = 11           # the numbers of a factor row
comptime RI_FIXED = 12       # the column of a user's row that no step moves (-1: none), then of an item's
comptime RI_A = 14           # two more numbers of the run's own
comptime RI_B = 15
comptime RI_HEAD = 16


@always_inline
def ri(p: IPtr, place: Int) -> Int:
    return Int(p[unsafe_offset=place])


@always_inline
def ri_lines[SIDE: Int](p: IPtr) -> Int:
    """The rows of side SIDE."""
    return ri(p, RI_ROWS + SIDE)


@always_inline
def ri_from[SIDE: Int](p: IPtr, line: Int) -> Int:
    """Where line `line` of side SIDE begins among its entries."""
    return Int(p[unsafe_offset=ri(p, RI_PTR + SIDE) + line])


@always_inline
def ri_at[SIDE: Int](p: IPtr, entry: Int) -> Int:
    """The column (side 1: the row) of an entry of side SIDE."""
    return Int(p[unsafe_offset=ri(p, RI_IDX + SIDE) + entry])


@always_inline
def ri_place[SIDE: Int](p: IPtr, line: Int, other: Int) -> Int:
    """The first entry of line `line` that is `other` or after it: a bisection, its entries ascend."""
    var low = ri_from[SIDE](p, line)
    var high = ri_from[SIDE](p, line + 1)
    while low < high:
        var middle = (low + high) // 2
        if ri_at[SIDE](p, middle) < other:
            low = middle + 1
        else:
            high = middle
    return low


@always_inline
def ri_holds[SIDE: Int](p: IPtr, line: Int, other: Int) -> Bool:
    """Whether line `line` stores `other`."""
    var at = ri_place[SIDE](p, line, other)
    return at < ri_from[SIDE](p, line + 1) and ri_at[SIDE](p, at) == other


@always_inline
def ri_absent[SIDE: Int](p: IPtr, line: Int, least: Int, below: Int) -> Int:
    """The first of least, least + 1, .. below - 1 that line `line` does not store, or -1: two bisections, whatever the line's length. (Of a
    line that stores an entry twice it may answer -1 where there is one.)"""
    var first = ri_place[SIDE](p, line, least)
    var high = ri_from[SIDE](p, line + 1) - 1
    if first > high or ri_at[SIDE](p, first) != least:
        return least
    var low = first
    while low < high:  # the last entry of the run least, least + 1, ..
        var middle = (low + high + 1) // 2
        if ri_at[SIDE](p, middle) - least == middle - first:
            low = middle
        else:
            high = middle - 1
    var next = ri_at[SIDE](p, low) + 1
    return next if next < below and not ri_holds[SIDE](p, line, next) else -1


@always_inline
def ri_line_of[SIDE: Int](p: IPtr, entry: Int) -> Int:
    """The line of side SIDE that holds its entry `entry`: a bisection of the offsets."""
    var low = 0
    var high = ri_lines[SIDE](p) - 1
    while low < high:
        var middle = (low + high + 1) // 2
        if ri_from[SIDE](p, middle) <= entry:
            low = middle
        else:
            high = middle - 1
    return low
