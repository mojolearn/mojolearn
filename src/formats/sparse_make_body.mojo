# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ENTRIES OF A SPARSE MATRIX THAT IS MADE (lane w1000, 2026-12-28): one item of one step of scipy.sparse's constructors
and format conversions. `MakeBody.item[STEP]` is run by core/step_run.mojo `StepRun`, a thread an item on a GPU column and
over the host's cores on the CPU column; formats/sparse_make_run.mojo issues the steps. An entry is a row, a column (int32
words) and a value (a 64-bit word): a float64's bits (core/d64_words.mojo, so a sum or a product is IEEE's on every column)
or, for an integer matrix, the integer. An item writes its own words, or takes an atomic integer maximum, so the entries
come out in one order everywhere: the order the reference's own coordinate form has them in.

THE STEPS, with what each reads of `StepInts` (a0 .. a7; "at" a place in the int32 words, "word at" in the 64-bit words):
  the makers      MK_KRON, MK_KRONSUM, MK_SHIFT, MK_DIAGONALS, MK_CELL, MK_RANDOM
  keeping some    MK_MARK (a flag an entry), the scan, MK_TAKE
  a format        MK_KEY / MK_KEY_DIAGONAL, the sort, MK_HEAD, the scan, then MK_MERGE and MK_POINTERS (csr, csc),
                  MK_TO_DIAGONALS (dia) or MK_TO_BLOCKS (bsr)
No allocation, launch or state."""
from std.atomic import Atomic
from core.d64_words import D64_SIGN, dadd, dfrom_int, dmul
from core.philox import philox4x32_10
from core.step_run import StepBody, StepInts

comptime MK_KRON = 0  # a0 B's entries, a1 A's rows at (its columns after them), a2 A's entries, a3 B's rows at, a4 B's shape packed,
# a5 A's values word at, a6 B's values word at, a7 the answer's rows at; its values stand after B's
comptime MK_KRON_WHOLE = 1  # the same over integers
comptime MK_KRONSUM = 2  # a0, a1 the entries of A and B, a2, a3 their orders, a4 A's rows at (then its columns, B's rows, B's
# columns), a5 A's values word at (then B's), a6 the answer's rows at, a7 its values word at
comptime MK_SHIFT = 3  # a0 the blocks' first entries at (blocks + 1, then each block's first row, then its first column),
# a1 the blocks, a2 the rows at, a3 the columns at
comptime MK_DIAGONALS = 4  # a0 the width of the table, a1 rows, a2 columns, a3 the offsets at, a4 the diagonals' starts at,
# a5 the diagonals word at, a6 the table word at
comptime MK_CELL = 5  # a cell of a table of diagonals: a0 the width, a1 rows, a2 columns, a3 the offsets at, a4 the table word at,
# a5 the row at, a6 the column at (-1 where no entry is), a7 1 for float64 words
comptime MK_RANDOM = 6  # a0 rows, a1 the bits of half a position, a2 the cells, a3 the seed, a4 the row at, a5 the column at,
# a6 the value word at
comptime MK_RANDOM_WHOLE = 7  # the same, an integer of all the bits
comptime MK_MARK = 8  # a0 what is kept (KEEP_*), a1 the row at, a2 the column at, a3 the value word at, a4 the flag at, a5 k,
# a6 1 for float64 words
comptime MK_TAKE = 9  # a0 the flags' offsets at, a1 the row at, a2 the column at, a3 the value word at, a4, a5, a6 the kept ones'
comptime MK_KEY = 10  # a0 the major index at, a1 the minor index at, a2 the minor lines (of blocks), a3 the key word at,
# a4 a block's major lines, a5 its minor lines
comptime MK_KEY_DIAGONAL = 11  # a0 the row at, a1 the column at, a2 the rows, a3 the key word at
comptime MK_HEAD = 12  # a0 the key word at, a1 the order at, a2 the flag at
comptime MK_MERGE = 13  # a0 the order at, a1 the flags' offsets at, a2 the row at, a3 the column at, a4 the value word at,
# a5 the merged rows at (the columns `a6` after them), a6 the entries, a7 the merged values word at
comptime MK_MERGE_WHOLE = 14
comptime MK_POINTERS = 15  # a0 the key word at, a1 the order at, a2 the flags' offsets at, a3 the minor lines, a4 the offsets at,
# a5 the entries
comptime MK_MOST = 16  # a0 the column at, a1 the word that takes the greatest
comptime MK_TO_DIAGONALS = 17  # a0 the key word at, a1 the order at, a2 the flags' offsets at, a3 the column at, a4 the value word at,
# a5 the diagonal's key word at, a6 the table word at, a7 the width
comptime MK_TO_BLOCKS = 18  # a0 the order at, a1 the flags' offsets at, a2 the row at, a3 the column at, a4 the value word at,
# a5 the block's column at, a6 the table word at, a7 the block's shape packed
comptime MK_ZERO_INTS = 19  # a0 at
comptime MK_ZERO_WORDS = 20  # a0 word at
comptime MK_SCAN_PART = 21  # the counts at a0, a1 of them: SCAN_PART counts as offsets from the part's start, its total after all
comptime MK_SCAN_TOTALS = 22  # one item: the parts' totals as offsets, the whole total at a0 + a1
comptime MK_SCAN_ADD = 23

comptime KEEP_VALID = 0  # the entries with a column
comptime KEEP_LOWER = 1  # row + k >= column
comptime KEEP_UPPER = 2  # row + k <= column
comptime KEEP_NONZERO = 3

comptime SCAN_PART = 512
#: the counter words that set this family's draws apart: the permutation's and the values'
comptime _DRAW_PLACE = UInt32(0x53504D41)
comptime _DRAW_VALUE = UInt32(0x53505641)
comptime _ROUNDS = 6
comptime _TWO_POW_M53 = UInt64(0x3CA0000000000000)


@always_inline
def pack_pair(a: Int, b: Int) -> Int:
    """Two numbers below 2^31 in one."""
    return (a << 31) | b


@always_inline
def scan_room(n: Int) -> Int:
    """The int32 words the scan of n counts needs: n + 1 offsets, then the parts' totals."""
    return n + 1 + (n + SCAN_PART - 1) // SCAN_PART


@always_inline
def _is_zero(w: UInt64, real: Bool) -> Bool:
    return ((w & ~D64_SIGN) if real else w) == 0


@always_inline
def _draw(at: Int, round: Int, seed: Int, which: UInt32) -> SIMD[DType.uint32, 4]:
    """Philox 4x32-10 at the counter (at, round, which) of the seed's stream."""
    var ctr = SIMD[DType.uint32, 4](UInt32(at & 0xFFFFFFFF), UInt32((at >> 32) & 0x7FFFFFFF), UInt32(round), which)
    var key = SIMD[DType.uint32, 2](UInt32(seed & 0xFFFFFFFF), UInt32((seed >> 32) & 0x7FFFFFFF))
    return philox4x32_10(ctr, key)


@always_inline
def random_place(t: Int, cells: Int, half: Int, seed: Int) -> Int:
    """The place of draw t among `cells`: a permutation of 0 .. cells - 1 chosen by the seed, so draws never meet and need
    no table. A Feistel network permutes 0 .. 2^(2 half) - 1, and a place at or above `cells` is sent on through it until
    it falls below: at most four times the cells are in the network's range, so few turns are needed."""
    var mask = (1 << half) - 1
    var x = t
    while True:
        var left = x >> half
        var right = x & mask
        for round in range(_ROUNDS):  # small-loop(the rounds of the network)
            var turned = left ^ (Int(_draw(right, round, seed, _DRAW_PLACE)[0]) & mask)
            left = right
            right = turned
        x = (left << half) | right
        if x < cells:
            return x


struct MakeBody(StepBody):
    @staticmethod
    @always_inline
    def item[oi: MutOrigin, ou: MutOrigin, //, STEP: Int](
        t: Int, q: StepInts, i: MutPointer[Int32, oi], u: MutPointer[UInt64, ou]
    ):
        """Item t of a step (module note)."""
        comptime if STEP == MK_KRON or STEP == MK_KRON_WHOLE:
            var a = t // q.a0
            var b = t - a * q.a0
            var rows = q.a4 >> 31
            var cols = q.a4 & 0x7FFFFFFF
            i.unsafe_store(q.a7 + t, Int32(Int(i.unsafe_load(q.a1 + a)) * rows + Int(i.unsafe_load(q.a3 + b))))
            i.unsafe_store(q.a7 + q.a0 * q.a2 + t,
                           Int32(Int(i.unsafe_load(q.a1 + q.a2 + a)) * cols + Int(i.unsafe_load(q.a3 + q.a0 + b))))
            var x = u.unsafe_load(q.a5 + a)
            var y = u.unsafe_load(q.a6 + b)
            comptime if STEP == MK_KRON:
                u.unsafe_store(q.a6 + q.a0 + t, dmul(x, y))
            else:
                u.unsafe_store(q.a6 + q.a0 + t, x * y)
        elif STEP == MK_KRONSUM:
            var first = q.a0 * q.a3  # the entries of kron(I, A); those of kron(B, I) follow
            var count = first + q.a1 * q.a2
            var row: Int
            var col: Int
            var value: UInt64
            if t < first:
                var block = t // q.a0
                var e = t - block * q.a0
                row = block * q.a2 + Int(i.unsafe_load(q.a4 + e))
                col = block * q.a2 + Int(i.unsafe_load(q.a4 + q.a0 + e))
                value = u.unsafe_load(q.a5 + e)
            else:
                var e = (t - first) // q.a2
                var j = (t - first) - e * q.a2
                row = Int(i.unsafe_load(q.a4 + 2 * q.a0 + e)) * q.a2 + j
                col = Int(i.unsafe_load(q.a4 + 2 * q.a0 + q.a1 + e)) * q.a2 + j
                value = u.unsafe_load(q.a5 + q.a0 + e)
            i.unsafe_store(q.a6 + t, Int32(row))
            i.unsafe_store(q.a6 + count + t, Int32(col))
            u.unsafe_store(q.a7 + t, value)
        elif STEP == MK_SHIFT:
            var lo = 0
            var hi = q.a1
            while hi - lo > 1:  # the block that holds entry t
                var mid = (lo + hi) // 2
                if Int(i.unsafe_load(q.a0 + mid)) <= t:
                    lo = mid
                else:
                    hi = mid
            i.unsafe_store(q.a2 + t, i.unsafe_load(q.a2 + t) + i.unsafe_load(q.a0 + q.a1 + 1 + lo))
            i.unsafe_store(q.a3 + t, i.unsafe_load(q.a3 + t) + i.unsafe_load(q.a0 + 2 * q.a1 + 1 + lo))
        elif STEP == MK_DIAGONALS:
            var j = t // q.a0
            var c = t - j * q.a0
            var offset = Int(i.unsafe_load(q.a3 + j))
            var start = Int(i.unsafe_load(q.a4 + j))
            var given = Int(i.unsafe_load(q.a4 + j + 1)) - start
            var first = max(0, offset)
            var length = min(min(q.a1 + offset, q.a2 - offset), min(q.a1, q.a2))
            var value = UInt64(0)
            if c >= first and c < first + length:
                value = u.unsafe_load(q.a5 + start + (0 if given == 1 else c - first))  # (one number is the whole diagonal)
            u.unsafe_store(q.a6 + t, value)
        elif STEP == MK_CELL:
            var j = t // q.a0
            var c = t - j * q.a0
            var row = c - Int(i.unsafe_load(q.a3 + j))
            var held = row >= 0 and row < q.a1 and c < q.a2 and not _is_zero(u.unsafe_load(q.a4 + t), q.a7 != 0)
            i.unsafe_store(q.a5 + t, Int32(row))
            i.unsafe_store(q.a6 + t, Int32(c if held else -1))
        elif STEP == MK_RANDOM or STEP == MK_RANDOM_WHOLE:
            var place = random_place(t, q.a2, q.a1, q.a3)
            var col = place // q.a0  # (column by column, as the reference reads a place)
            i.unsafe_store(q.a4 + t, Int32(place - col * q.a0))
            i.unsafe_store(q.a5 + t, Int32(col))
            var w = _draw(t, 0, q.a3, _DRAW_VALUE)
            comptime if STEP == MK_RANDOM:
                var whole = (Int(w[0] >> 5) << 26) | Int(w[1] >> 6)  # 53 bits, exact in a float64
                u.unsafe_store(q.a6 + t, dmul(dfrom_int(whole), _TWO_POW_M53))
            else:
                u.unsafe_store(q.a6 + t, (w[1].cast[DType.uint64]() << 32) | w[0].cast[DType.uint64]())
        elif STEP == MK_MARK:
            var row = Int(i.unsafe_load(q.a1 + t))
            var col = Int(i.unsafe_load(q.a2 + t))
            var kept = col >= 0
            if q.a0 == KEEP_LOWER:
                kept = row + q.a5 >= col
            elif q.a0 == KEEP_UPPER:
                kept = row + q.a5 <= col
            elif q.a0 == KEEP_NONZERO:
                kept = not _is_zero(u.unsafe_load(q.a3 + t), q.a6 != 0)
            i.unsafe_store(q.a4 + t, Int32(1) if kept else Int32(0))
        elif STEP == MK_TAKE:
            var at = i.unsafe_load(q.a0 + t)
            if i.unsafe_load(q.a0 + t + 1) != at:
                i.unsafe_store(q.a4 + Int(at), i.unsafe_load(q.a1 + t))
                i.unsafe_store(q.a5 + Int(at), i.unsafe_load(q.a2 + t))
                u.unsafe_store(q.a6 + Int(at), u.unsafe_load(q.a3 + t))
        elif STEP == MK_KEY:
            var major = Int(i.unsafe_load(q.a0 + t)) // q.a4
            var minor = Int(i.unsafe_load(q.a1 + t)) // q.a5
            u.unsafe_store(q.a3 + t, sort_key(major * q.a2 + minor))
        elif STEP == MK_KEY_DIAGONAL:
            u.unsafe_store(q.a3 + t, sort_key(Int(i.unsafe_load(q.a1 + t)) - Int(i.unsafe_load(q.a0 + t)) + q.a2))
        elif STEP == MK_HEAD:
            var first = t == 0
            if not first:
                first = u.unsafe_load(q.a0 + Int(i.unsafe_load(q.a1 + t))) != u.unsafe_load(q.a0 + Int(i.unsafe_load(q.a1 + t - 1)))
            i.unsafe_store(q.a2 + t, Int32(1) if first else Int32(0))
        elif STEP == MK_MERGE or STEP == MK_MERGE_WHOLE:
            var at = i.unsafe_load(q.a1 + t)
            if i.unsafe_load(q.a1 + t + 1) == at:
                return  # (an entry stored again: its first one adds it)
            var e = Int(i.unsafe_load(q.a0 + t))
            i.unsafe_store(q.a5 + Int(at), i.unsafe_load(q.a2 + e))
            i.unsafe_store(q.a5 + q.a6 + Int(at), i.unsafe_load(q.a3 + e))
            var total = u.unsafe_load(q.a4 + e)
            for k in range(t + 1, q.a6):  # the entries of one place, in the order they were given
                if i.unsafe_load(q.a1 + k + 1) != i.unsafe_load(q.a1 + k):
                    break
                var more = u.unsafe_load(q.a4 + Int(i.unsafe_load(q.a0 + k)))
                comptime if STEP == MK_MERGE:
                    total = dadd(total, more)
                else:
                    total += more
            u.unsafe_store(q.a7 + Int(at), total)
        elif STEP == MK_POINTERS:
            var key = sort_key(t * q.a3)
            var lo = 0
            var hi = q.a5
            while lo < hi:  # the first entry of line t or after it
                var mid = (lo + hi) // 2
                if u.unsafe_load(q.a0 + Int(i.unsafe_load(q.a1 + mid))) < key:
                    lo = mid + 1
                else:
                    hi = mid
            i.unsafe_store(q.a4 + t, i.unsafe_load(q.a2 + lo))
        elif STEP == MK_MOST:
            _ = Atomic.max(i.unsafe_offset(q.a1), i.unsafe_load(q.a0 + t))
        elif STEP == MK_TO_DIAGONALS:
            var line = Int(i.unsafe_load(q.a2 + t + 1)) - 1
            var e = Int(i.unsafe_load(q.a1 + t))
            if i.unsafe_load(q.a2 + t + 1) != i.unsafe_load(q.a2 + t):
                u.unsafe_store(q.a5 + line, u.unsafe_load(q.a0 + e))
            u.unsafe_store(q.a6 + line * q.a7 + Int(i.unsafe_load(q.a3 + e)), u.unsafe_load(q.a4 + e))
        elif STEP == MK_TO_BLOCKS:
            var block = Int(i.unsafe_load(q.a1 + t + 1)) - 1
            var e = Int(i.unsafe_load(q.a0 + t))
            var rows = q.a7 >> 31
            var cols = q.a7 & 0x7FFFFFFF
            var row = Int(i.unsafe_load(q.a2 + e))
            var col = Int(i.unsafe_load(q.a3 + e))
            if i.unsafe_load(q.a1 + t + 1) != i.unsafe_load(q.a1 + t):
                i.unsafe_store(q.a5 + block, Int32(col // cols))
            u.unsafe_store(q.a6 + (block * rows + row % rows) * cols + col % cols, u.unsafe_load(q.a4 + e))
        elif STEP == MK_ZERO_INTS:
            i.unsafe_store(q.a0 + t, Int32(0))
        elif STEP == MK_ZERO_WORDS:
            u.unsafe_store(q.a0 + t, UInt64(0))
        elif STEP == MK_SCAN_PART:
            var run = Int32(0)
            for k in range(q.a0 + t * SCAN_PART, q.a0 + min((t + 1) * SCAN_PART, q.a1)):  # the part's counts
                var here = i.unsafe_load(k)
                i.unsafe_store(k, run)
                run += here
            i.unsafe_store(q.a0 + q.a1 + 1 + t, run)
        elif STEP == MK_SCAN_TOTALS:
            var run = Int32(0)
            for p in range((q.a1 + SCAN_PART - 1) // SCAN_PART):  # the parts
                var here = i.unsafe_load(q.a0 + q.a1 + 1 + p)
                i.unsafe_store(q.a0 + q.a1 + 1 + p, run)
                run += here
            i.unsafe_store(q.a0 + q.a1, run)
        else:
            comptime assert STEP == MK_SCAN_ADD
            i.unsafe_store(q.a0 + t, i.unsafe_load(q.a0 + t) + i.unsafe_load(q.a0 + q.a1 + 1 + t // SCAN_PART))


comptime KEY_BASE = UInt64(0x0010000000000000)  # the least normal float64


@always_inline
def sort_key(k: Int) -> UInt64:
    """The key of an integer 0 <= k < 2^62: a normal float64 word, so the two float64 sorts of the core
    (core/device_sort64.mojo, core/host_sort64.mojo) order these keys as the integers."""
    return UInt64(k) + KEY_BASE
