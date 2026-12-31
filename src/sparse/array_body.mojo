# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE ITEM OF ONE STEP OF AN OPERATION ON A SPARSE MATRIX (lane w1238, 2026-12-31): `ArrayBody` has the steps of the
constructors (formats/sparse_make_body.mojo: keys, heads, the scan, the merges, the formats) and the ones below, over the same
int32 words and 64-bit words of core/step_run.mojo, a thread an item on a GPU column and over the cores on the CPU column.

VALUES. A float matrix' are float64 words (core/d64_words.mojo: IEEE's sum and product on every column), an integer matrix'
the integers. A step whose arithmetic differs has two codes, X and X + AR_WHOLE, chosen when it is launched: no item asks.

ORDER. An item writes its own words alone, and a sum runs over its terms in one stated order (a line's entries ascending, the
products of a matrix product by A's entries and then B's), so every column has the same words. No allocation, launch or state."""
from core.d64_words import D64_ONE, dabs, dadd, ddiv, deq, disnan, dlt, dmul, dneg, dpow
from core.step_run import StepBody, StepInts
from core.step_words import StepInt32s, StepUInt64s
from formats.sparse_make_body import MakeBody, line_of, sort_key
from sparse.array_elementary import ELEMENTARY_COUNT, elementary

comptime AR_FIRST = 100
#: added to a step's code: its values are integers
comptime AR_WHOLE = 400

# ---- where the numbers of a format stand (the line of an entry: formats/sparse_make_body.mojo MK_LINES_OF)
comptime AR_DIA_CELL = 101  # cell t of a table of diagonals: a0 its width, a1 rows, a2 columns, a3 the offsets at, a4 the row at,
# a5 the column at (-1: outside the matrix)
comptime AR_BSR_CELL = 102  # cell t of the blocks: a0 the blocks' lines at, a1 their columns at, a2, a3 a block's shape, a4 the row
# at, a5 the column at
# ---- products of two matrices, and the choice of lines (a product with a matrix of ones)
comptime AR_COUNT = 103  # the products of entry t of A: a0 its column at, a1 B's offsets at, a2 the count at, a3 the count's word at
comptime AR_EXPAND = 104  # product t: a0 the counts' offsets at, a1 A's entries, a2 A's column at, a3 B's offsets at, a4 the entry of A
# at (B's `a5` after it), a5 the products
comptime AR_TERM = 105  # product t: a0 the entries at (B's a1 after), a1 the products, a2 A's row at, a3 A's value word at, a4 B's
# column at, a5 B's value word at, a6 the row at (the column a1 after), a7 the value word at
comptime AR_PAIR = 106  # a0 the row at, a1 the column at, a2 the word that takes both
comptime AR_PRODUCT_PULL = 107  # entry t of A: a0 its pair word at, a1 the answer word at, a2 B's offsets at, a3 B's column at, a4 B's
# value word at, a5 G's offsets at, a6 G's column at, a7 G's value word at
comptime AR_PICK = 109  # a0 the numbers at, a1 the order at, a2 the numbers in that order at
comptime AR_STARTS = 116  # line t: a0 the key word at, a1 the order at, a2 the places across a line, a3 the offsets at, a4 the entries
comptime AR_COUNTED = 117  # a0 at: 0, 1, 2 ..
comptime AR_WRAPPED = 118  # position t of an axis: a0 at, a1 the axis' length (a negative one counts from the end), a2 the word that takes
# a3 less the first position outside it, a3 how many
comptime AR_SPREAD = 119  # a0 the one number at, a1 at
# ---- one matrix with another of its shape: the two lists of entries one after the other, sorted
comptime AR_ADD = 110  # a0 the order at, a1 the heads' offsets at, a2 the row at (the column `a6` after), a3 the value word at, a4 the
# entries of the first, a5 the row at (the column a6 after), a6 the entries, a7 the value word at
comptime AR_SUBTRACT = 111
comptime AR_MULTIPLY = 112
comptime AR_MAXIMUM = 113
comptime AR_MINIMUM = 114
comptime AR_LAST = 115  # the entry given last at a place: a0 .. a7 as AR_ADD, a4 unread
# ---- the numbers alone
comptime AR_SCALE = 120  # a0 the row at, a1 the column at, a2 the value word at, a3 the other word at, a4, a5 its words between two
# rows and two columns, a6 the answer word at
comptime AR_DIVIDE = 121
comptime AR_ABS = 122  # a0 word at, a1 the answer word at
comptime AR_NEGATE = 123
comptime AR_POWER = 124  # a2 the exponent's word
comptime AR_WHOLE_POWER = 125  # a2 the exponent, a whole number of at least 1
comptime AR_NONZERO = 126  # 1 or 0, integers
comptime AR_DIVIDED = 127  # a2 the divisor's word
# ---- folds
comptime AR_LINE_SUM = 130  # line t: a0 the offsets at, a1 the value word at, a2 the answer word at, a3 the cells of a line (0 joins the
# fold of a line that has a cell without an entry; -1: a sum)
comptime AR_LINE_MAX = 131
comptime AR_LINE_MIN = 132
comptime AR_RUN_SUM = 133  # run t of AR_RUN words: a0 word at, a1 the words, a2 the answer word at
comptime AR_RUN_MAX = 134
comptime AR_RUN_MIN = 135
# ---- places
comptime AR_DENSE = 140  # a0 the row at, a1 the column at, a2 the value word at, a3 the answer word at, a4 the columns
comptime AR_DIAGONAL = 141  # a4 the diagonal
comptime AR_FIND = 142  # question t: a0 the offsets at, a1 the column at, a2 the value word at, a3 its row at, a4 its column at, a5 the
# answer word at
comptime AR_RESHAPE = 143  # a0 the row at, a1 the column at, a2 the columns before, a3 after, a4, a5 the row and the column at
comptime AR_CROP = 144  # a0 the row at, a1 the column at, a2 rows, a3 columns, a4 the column at (-1: outside)
# ---- the product with a dense block X of a4 columns, by rows; item t is one number of the answer
comptime AR_DOT_LINES = 150  # a0 the offsets at, a1 the column at, a2 the value word at, a3 X word at, a4 its columns, a5 the answer word at
comptime AR_DOT_BANDED = 151  # a0 the offsets of the diagonals at, a1 how many, a2 the table word at, a3, a4, a5 as there, a6 the table's
# width, a7 the columns it reaches (the transpose: `AR_DOT_BANDED_TURNED`, a7 the rows)
comptime AR_DOT_BANDED_TURNED = 152
comptime AR_DOT_BLOCKED = 153  # a0 the offsets at, a1 the blocks' columns at, a2 the table word at, a3, a4, a5 as there, a6, a7 a block's shape
comptime AR_DOT_PULL = 154  # number t of the matrix: a0 its row at, a1 its column at, a2 X word at, a3 G word at, a4 their columns, a5 the
# answer word at
# ---- comparisons: 1 where one holds, else 0 (integers). AR_COMPARE + CMP_* joins two lists of entries (a0 .. a7 as AR_ADD);
# AR_COMPARE_AT + CMP_* compares word t of a0 with word t a3 of a1 (a3 0: one number), into a2
comptime AR_COMPARE = 160
comptime AR_COMPARE_AT = 170
comptime CMP_EQUAL = 0
comptime CMP_NOT_EQUAL = 1
comptime CMP_LESS = 2
comptime CMP_GREATER = 3
comptime CMP_LESS_EQUAL = 4
comptime CMP_GREATER_EQUAL = 5
# ---- where the greatest or the least is
comptime AR_LINE_ARGMAX = 180  # line t: a0 the offsets at, a1 the places across it at, a2 the value word at, a3 the cells of a line, a4
# the answer's value word at, a5 its place word at, a6 the first cell's number of a line, times t (0: its place in the line)
comptime AR_LINE_ARGMIN = 181
comptime AR_RUN_ARGMAX = 182  # run t of AR_RUN: a0 the values' word at, a1 the places' word at, a2 how many, a3, a4 the answers' word at
comptime AR_RUN_ARGMIN = 183
# ---- a function of each number (sparse/array_elementary.mojo): AR_FUNCTION + EL_*, a0 word at, a1 the answer word at
comptime AR_FUNCTION = 200
comptime AR_NARROW = 190  # the int64 word at a0 as an int32 at a1, the least int32 for one that does not fit
comptime AR_SIGN = 191  # of integers, a0 word at, a1 the answer word at
comptime AR_OVER_ONE = 192  # the float64 word at a0 becomes 1 over it

comptime AR_RUN = 512


@always_inline
def num_add[WHOLE: Bool](a: UInt64, b: UInt64) -> UInt64:
    comptime if WHOLE:
        return a + b
    else:
        return dadd(a, b)


@always_inline
def num_mul[WHOLE: Bool](a: UInt64, b: UInt64) -> UInt64:
    comptime if WHOLE:
        return a * b
    else:
        return dmul(a, b)


@always_inline
def num_negate[WHOLE: Bool](a: UInt64) -> UInt64:
    comptime if WHOLE:
        return UInt64(0) - a
    else:
        return dneg(a)


@always_inline
def num_less[WHOLE: Bool](a: UInt64, b: UInt64) -> Bool:
    comptime if WHOLE:
        return a.cast[DType.int64]() < b.cast[DType.int64]()
    else:
        return dlt(a, b)


@always_inline
def num_best[WHOLE: Bool, GREATEST: Bool](a: UInt64, b: UInt64) -> UInt64:
    """The greater (the lesser) of two, the first of two equal ones; a NaN stays, as NumPy's maximum keeps it."""
    comptime if not WHOLE:
        if disnan(a):
            return a
        if disnan(b):
            return b
    comptime if GREATEST:
        return b if num_less[WHOLE](a, b) else a
    else:
        return b if num_less[WHOLE](b, a) else a


@always_inline
def num_holds[WHOLE: Bool, CMP: Int](a: UInt64, b: UInt64) -> Bool:
    """a CMP b, IEEE's of float64s: with a NaN only `not equal` holds."""
    comptime if CMP == CMP_LESS:
        return num_less[WHOLE](a, b)
    elif CMP == CMP_GREATER:
        return num_less[WHOLE](b, a)
    else:
        var same: Bool
        comptime if WHOLE:
            same = a == b
        else:
            same = deq(a, b)
        comptime if CMP == CMP_EQUAL:
            return same
        elif CMP == CMP_NOT_EQUAL:
            return not same
        elif CMP == CMP_LESS_EQUAL:
            return same or num_less[WHOLE](a, b)
        else:
            comptime assert CMP == CMP_GREATER_EQUAL, "sparse/array_body.mojo: a comparison"
            return same or num_less[WHOLE](b, a)


@always_inline
def num_beats[WHOLE: Bool, GREATEST: Bool](a: UInt64, b: UInt64) -> Bool:
    """Whether a, met after b, takes its place as the greatest (the least): the first NaN stays, as NumPy's argmax has it."""
    comptime if not WHOLE:
        if disnan(b):
            return False
        if disnan(a):
            return True
    comptime if GREATEST:
        return num_less[WHOLE](b, a)
    else:
        return num_less[WHOLE](a, b)


@always_inline
def entry_at(i: StepInt32s, at: Int, lo_: Int, hi_: Int, col: Int) -> Int:
    """The place in lo_ .. hi_ - 1 of column `col` among the ascending columns at `at`, or -1."""
    var lo = lo_
    var hi = hi_
    while lo < hi:
        var mid = (lo + hi) // 2
        if Int(i.load(at + mid)) < col:
            lo = mid + 1
        else:
            hi = mid
    return lo if lo < hi_ and Int(i.load(at + lo)) == col else -1


struct ArrayBody(StepBody):
    @staticmethod
    @always_inline
    def item[oi: MutOrigin, ou: MutOrigin, //, STEP: Int](
        t: Int, q: StepInts, i: MutPointer[Int32, oi], u: MutPointer[UInt64, ou]
    ):
        """Item t of a step (module note)."""
        comptime if STEP < AR_FIRST:
            MakeBody.item[STEP](t, q, i, u)
        else:
            comptime WHOLE = STEP >= AR_WHOLE
            Self.step[STEP - AR_WHOLE if WHOLE else STEP, WHOLE](t, q, StepInt32s(i), StepUInt64s(u))

    @staticmethod
    @always_inline
    def step[STEP: Int, WHOLE: Bool](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
        comptime if STEP == AR_DIA_CELL:
            var j = t // q.a0
            var c = t - j * q.a0
            var row = c - Int(i.load(q.a3 + j))
            var inside = row >= 0 and row < q.a1 and c < q.a2
            i.store(q.a4 + t, Int32(row) if inside else Int32(0))
            i.store(q.a5 + t, Int32(c) if inside else Int32(-1))
        elif STEP == AR_BSR_CELL:
            var size = q.a2 * q.a3
            var block = t // size
            var cell = t - block * size
            var down = cell // q.a3
            i.store(q.a4 + t, Int32(Int(i.load(q.a0 + block)) * q.a2 + down))
            i.store(q.a5 + t, Int32(Int(i.load(q.a1 + block)) * q.a3 + cell - down * q.a3))
        elif STEP == AR_COUNT:
            var k = Int(i.load(q.a0 + t))
            var count = i.load(q.a1 + k + 1) - i.load(q.a1 + k)
            i.store(q.a2 + t, count)
            u.store(q.a3 + t, UInt64(Int(count)))
        elif STEP == AR_EXPAND:
            var e = line_of(i, q.a0, q.a1, t)
            i.store(q.a4 + t, Int32(e))
            i.store(q.a4 + q.a5 + t, i.load(q.a3 + Int(i.load(q.a2 + e))) + Int32(t) - i.load(q.a0 + e))
        elif STEP == AR_TERM:
            var a = Int(i.load(q.a0 + t))
            var b = Int(i.load(q.a0 + q.a1 + t))
            i.store(q.a6 + t, i.load(q.a2 + a))
            i.store(q.a6 + q.a1 + t, i.load(q.a4 + b))
            u.store(q.a7 + t, num_mul[WHOLE](u.load(q.a3 + a), u.load(q.a5 + b)))
        elif STEP == AR_PAIR:
            var col = Int(i.load(q.a1 + t))
            var row = Int(i.load(q.a0 + t))
            u.store(q.a2 + t, ~UInt64(0) if min(row, col) < 0 else (UInt64(row) << 32) | UInt64(col))
        elif STEP == AR_PICK:
            i.store(q.a2 + t, i.load(q.a0 + Int(i.load(q.a1 + t))))
        elif STEP == AR_COUNTED:
            i.store(q.a0 + t, Int32(t))
        elif STEP == AR_WRAPPED:
            var v = Int(i.load(q.a0 + t))
            var at = v + q.a1 if v < 0 else v
            if at < 0 or at >= q.a1:
                i.raise_to(q.a2, Int32(q.a3 - t))
            else:
                i.store(q.a0 + t, Int32(at))
        elif STEP == AR_SPREAD:
            i.store(q.a1 + t, i.load(q.a0))
        elif STEP == AR_STARTS:
            var key = sort_key(t * q.a2)
            var lo = 0
            var hi = q.a4
            while lo < hi:  # the first entry of line t or after it
                var mid = (lo + hi) // 2
                if u.load(q.a0 + Int(i.load(q.a1 + mid))) < key:
                    lo = mid + 1
                else:
                    hi = mid
            i.store(q.a3 + t, Int32(lo))
        elif STEP == AR_PRODUCT_PULL:
            var pair = u.load(q.a0 + t)
            if pair == ~UInt64(0):  # (a cell of a table of diagonals outside the matrix)
                u.store(q.a1 + t, UInt64(0))
                return
            var row = Int(pair >> 32)
            var k = Int(pair & 0xFFFFFFFF)
            var lo = Int(i.load(q.a5 + row))
            var hi = Int(i.load(q.a5 + row + 1))
            var total = UInt64(0)
            for b in range(Int(i.load(q.a2 + k)), Int(i.load(q.a2 + k + 1))):  # the entries of B's line, ascending
                var g = entry_at(i, q.a6, lo, hi, Int(i.load(q.a3 + b)))
                if g >= 0:
                    total = num_add[WHOLE](total, num_mul[WHOLE](u.load(q.a7 + g), u.load(q.a4 + b)))
            u.store(q.a1 + t, total)
        elif (STEP >= AR_ADD and STEP <= AR_MINIMUM) or (STEP >= AR_COMPARE and STEP <= AR_COMPARE + CMP_GREATER_EQUAL):
            var at = i.load(q.a1 + t)
            if i.load(q.a1 + t + 1) == at:
                return  # (the second matrix' entry of a place both have: the first one's item answers it)
            var e = Int(i.load(q.a0 + t))
            var x = u.load(q.a3 + e)
            var y = UInt64(0)
            if e >= q.a4:
                y = x
                x = UInt64(0)
            elif t + 1 < q.a6 and i.load(q.a1 + t + 2) == i.load(q.a1 + t + 1):
                y = u.load(q.a3 + Int(i.load(q.a0 + t + 1)))
            i.store(q.a5 + Int(at), i.load(q.a2 + e))
            i.store(q.a5 + q.a6 + Int(at), i.load(q.a2 + q.a6 + e))
            comptime if STEP == AR_ADD:
                u.store(q.a7 + Int(at), num_add[WHOLE](x, y))
            elif STEP == AR_SUBTRACT:
                u.store(q.a7 + Int(at), num_add[WHOLE](x, num_negate[WHOLE](y)))
            elif STEP == AR_MULTIPLY:
                u.store(q.a7 + Int(at), num_mul[WHOLE](x, y))
            elif STEP >= AR_COMPARE:
                u.store(q.a7 + Int(at), UInt64(1) if num_holds[WHOLE, STEP - AR_COMPARE](x, y) else UInt64(0))
            else:
                u.store(q.a7 + Int(at), num_best[WHOLE, STEP == AR_MAXIMUM](x, y))
        elif STEP == AR_LAST:
            var after = i.load(q.a1 + t + 1)
            if t + 1 < q.a6 and i.load(q.a1 + t + 2) == after:
                return  # (another one at this place comes after it)
            var e = Int(i.load(q.a0 + t))
            i.store(q.a5 + Int(after) - 1, i.load(q.a2 + e))
            i.store(q.a5 + q.a6 + Int(after) - 1, i.load(q.a2 + q.a6 + e))
            u.store(q.a7 + Int(after) - 1, u.load(q.a3 + e))
        elif STEP == AR_SCALE or STEP == AR_DIVIDE:
            var other = u.load(q.a3 + Int(i.load(q.a0 + t)) * q.a4 + Int(i.load(q.a1 + t)) * q.a5)
            comptime if STEP == AR_SCALE:
                u.store(q.a6 + t, num_mul[WHOLE](u.load(q.a2 + t), other))
            else:
                u.store(q.a6 + t, ddiv(u.load(q.a2 + t), other))
        elif STEP == AR_ABS:
            var v = u.load(q.a0 + t)
            comptime if WHOLE:
                u.store(q.a1 + t, UInt64(0) - v if (v >> 63) != 0 else v)
            else:
                u.store(q.a1 + t, dabs(v))
        elif STEP == AR_NEGATE:
            u.store(q.a1 + t, num_negate[WHOLE](u.load(q.a0 + t)))
        elif STEP == AR_POWER:
            u.store(q.a1 + t, dpow(u.load(q.a0 + t), UInt64(q.a2)))
        elif STEP == AR_WHOLE_POWER:
            var v = u.load(q.a0 + t)
            var left = q.a2 - 1
            var made = v
            while left > 0:  # by squares: at most 10 of them, the exponent below 1024
                if left & 1 != 0:
                    made = num_mul[WHOLE](made, v)
                left >>= 1
                if left > 0:
                    v = num_mul[WHOLE](v, v)
            u.store(q.a1 + t, made)
        elif STEP == AR_NONZERO:
            var v = u.load(q.a0 + t)
            comptime if WHOLE:
                u.store(q.a1 + t, UInt64(1) if v != 0 else UInt64(0))
            else:
                u.store(q.a1 + t, UInt64(1) if dabs(v) != 0 else UInt64(0))
        elif STEP == AR_DIVIDED:
            u.store(q.a1 + t, ddiv(u.load(q.a0 + t), UInt64(q.a2)))
        elif STEP >= AR_LINE_SUM and STEP <= AR_LINE_MIN:
            var lo = Int(i.load(q.a0 + t))
            var hi = Int(i.load(q.a0 + t + 1))
            var made = u.load(q.a1 + lo) if hi > lo else UInt64(0)
            for k in range(lo + 1, hi):  # the line's entries, ascending
                comptime if STEP == AR_LINE_SUM:
                    made = num_add[WHOLE](made, u.load(q.a1 + k))
                else:
                    made = num_best[WHOLE, STEP == AR_LINE_MAX](made, u.load(q.a1 + k))
            comptime if STEP != AR_LINE_SUM:
                if hi > lo and hi - lo < q.a3:
                    made = num_best[WHOLE, STEP == AR_LINE_MAX](made, UInt64(0))
            u.store(q.a2 + t, made)
        elif STEP >= AR_RUN_SUM and STEP <= AR_RUN_MIN:
            var made = u.load(q.a0 + t * AR_RUN)
            for k in range(t * AR_RUN + 1, min((t + 1) * AR_RUN, q.a1)):  # the run's words
                comptime if STEP == AR_RUN_SUM:
                    made = num_add[WHOLE](made, u.load(q.a0 + k))
                else:
                    made = num_best[WHOLE, STEP == AR_RUN_MAX](made, u.load(q.a0 + k))
            u.store(q.a2 + t, made)
        elif STEP >= AR_COMPARE_AT and STEP <= AR_COMPARE_AT + CMP_GREATER_EQUAL:
            var holds = num_holds[WHOLE, STEP - AR_COMPARE_AT](u.load(q.a0 + t), u.load(q.a1 + t * q.a3))
            u.store(q.a2 + t, UInt64(1) if holds else UInt64(0))
        elif STEP == AR_LINE_ARGMAX or STEP == AR_LINE_ARGMIN:
            var lo = Int(i.load(q.a0 + t))
            var hi = Int(i.load(q.a0 + t + 1))
            var free = 0  # the first cell without an entry, as far as the entries met say
            var place = 0
            var best = UInt64(0)
            for k in range(lo, hi):  # the line's entries, ascending
                var c = Int(i.load(q.a1 + k))
                if c == free:
                    free += 1
                if k == lo or num_beats[WHOLE, STEP == AR_LINE_ARGMAX](u.load(q.a2 + k), best):
                    best = u.load(q.a2 + k)
                    place = c
            if hi - lo < q.a3:  # (a zero there: it wins where it is better, or as good and before)
                var first = hi == lo or num_beats[WHOLE, STEP == AR_LINE_ARGMAX](UInt64(0), best) or (
                    free < place and num_holds[WHOLE, CMP_EQUAL](UInt64(0), best))
                if first:
                    best = UInt64(0)
                    place = free
            u.store(q.a4 + t, best)
            u.store(q.a5 + t, UInt64(t * q.a6 + place))
        elif STEP == AR_RUN_ARGMAX or STEP == AR_RUN_ARGMIN:
            var at = t * AR_RUN
            for k in range(t * AR_RUN + 1, min((t + 1) * AR_RUN, q.a2)):  # the run's values, the first of equal ones
                if num_beats[WHOLE, STEP == AR_RUN_ARGMAX](u.load(q.a0 + k), u.load(q.a0 + at)):
                    at = k
            u.store(q.a3 + t, u.load(q.a0 + at))
            u.store(q.a4 + t, u.load(q.a1 + at))
        elif STEP >= AR_FUNCTION and STEP < AR_FUNCTION + ELEMENTARY_COUNT:
            u.store(q.a1 + t, elementary[STEP - AR_FUNCTION](u.load(q.a0 + t)))
        elif STEP == AR_NARROW:
            var v = Int(u.load(q.a0 + t).cast[DType.int64]())
            i.store(q.a1 + t, Int32(v) if v >= -2147483648 and v <= 2147483647 else Int32(-2147483648))
        elif STEP == AR_OVER_ONE:
            u.store(q.a0 + t, ddiv(D64_ONE, u.load(q.a0 + t)))
        elif STEP == AR_SIGN:
            var v = u.load(q.a0 + t).cast[DType.int64]()
            u.store(q.a1 + t, UInt64(0) if v == 0 else (UInt64(1) if v > 0 else ~UInt64(0)))
        elif STEP == AR_DENSE:
            u.store(q.a3 + Int(i.load(q.a0 + t)) * q.a4 + Int(i.load(q.a1 + t)), u.load(q.a2 + t))
        elif STEP == AR_DIAGONAL:
            var row = Int(i.load(q.a0 + t))
            var col = Int(i.load(q.a1 + t))
            if col - row == q.a4:
                u.store(q.a3 + min(row, col), u.load(q.a2 + t))
        elif STEP == AR_FIND:
            var row = Int(i.load(q.a3 + t))
            var at = entry_at(i, q.a1, Int(i.load(q.a0 + row)), Int(i.load(q.a0 + row + 1)), Int(i.load(q.a4 + t)))
            u.store(q.a5 + t, u.load(q.a2 + at) if at >= 0 else UInt64(0))
        elif STEP == AR_RESHAPE:
            var cell = Int(i.load(q.a0 + t)) * q.a2 + Int(i.load(q.a1 + t))
            var row = cell // q.a3
            i.store(q.a4 + t, Int32(row))
            i.store(q.a5 + t, Int32(cell - row * q.a3))
        elif STEP == AR_CROP:
            var inside = Int(i.load(q.a0 + t)) < q.a2 and Int(i.load(q.a1 + t)) < q.a3
            i.store(q.a4 + t, i.load(q.a1 + t) if inside else Int32(-1))
        elif STEP == AR_DOT_LINES:
            var r = t // q.a4
            var v = t - r * q.a4
            var total = UInt64(0)
            for e in range(Int(i.load(q.a0 + r)), Int(i.load(q.a0 + r + 1))):  # the line's entries, ascending
                total = num_add[WHOLE](total, num_mul[WHOLE](u.load(q.a2 + e), u.load(q.a3 + Int(i.load(q.a1 + e)) * q.a4 + v)))
            u.store(q.a5 + t, total)
        elif STEP == AR_DOT_BANDED or STEP == AR_DOT_BANDED_TURNED:
            var r = t // q.a4
            var v = t - r * q.a4
            var total = UInt64(0)
            for j in range(q.a1):  # the diagonals, as they are stored
                var offset = Int(i.load(q.a0 + j))
                comptime if STEP == AR_DOT_BANDED:
                    var c = r + offset
                    if c >= 0 and c < q.a7:
                        total = num_add[WHOLE](total, num_mul[WHOLE](u.load(q.a2 + j * q.a6 + c), u.load(q.a3 + c * q.a4 + v)))
                else:
                    var row = r - offset
                    if row >= 0 and row < q.a7 and r < q.a6:
                        total = num_add[WHOLE](total, num_mul[WHOLE](u.load(q.a2 + j * q.a6 + r), u.load(q.a3 + row * q.a4 + v)))
            u.store(q.a5 + t, total)
        elif STEP == AR_DOT_BLOCKED:
            var r = t // q.a4
            var v = t - r * q.a4
            var line = r // q.a6
            var down = r - line * q.a6
            var total = UInt64(0)
            for b in range(Int(i.load(q.a0 + line)), Int(i.load(q.a0 + line + 1))):  # the line's blocks, as they are stored
                var cells = q.a2 + (b * q.a6 + down) * q.a7
                var x = q.a3 + Int(i.load(q.a1 + b)) * q.a7 * q.a4 + v
                for c in range(q.a7):  # the block's row
                    total = num_add[WHOLE](total, num_mul[WHOLE](u.load(cells + c), u.load(x + c * q.a4)))
            u.store(q.a5 + t, total)
        else:
            comptime assert STEP == AR_DOT_PULL, "sparse/array_body.mojo: a step"
            var col = Int(i.load(q.a1 + t))
            var total = UInt64(0)
            if col >= 0:
                var row = Int(i.load(q.a0 + t))
                for v in range(q.a4):  # the vectors
                    total = num_add[WHOLE](total, num_mul[WHOLE](u.load(q.a2 + col * q.a4 + v), u.load(q.a3 + row * q.a4 + v)))
            u.store(q.a5 + t, total)
