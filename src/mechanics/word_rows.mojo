# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE ARGUMENT'S GRADIENT OF A SOLVE in the word W (lane w1465, 2027-01-02): a row a trajectory, or for an argument that a batch shares the sum of its
rows. A float32 gradient's sum is cde/run.mojo `fold_rows`; a float64 one's is the same sum, 256 rows a thread and then the sums of those, by a cell
over the word.

CARE: once an argument a call; a level of a sum is one launch. State: none."""
from std.math import ceildiv
from cde.column import CdeArgs, CdeColumn, WordCell, Words, word_singles
from cde.path_cells import FOLD_ROWS
from cde.request import Answers
from cde.run import fold_room, fold_rows
from core.fn_f5_shared import f5_count
from pkpd.bodies import IPtr
from pkpd.width_steps import WPtr, oa, oint


struct WordFold[WORD: DType](WordCell):
    """cde/path_cells.mojo `Fold` over the word: a has k >> 32 rows of k & 0xFFFFFFFF words; row r of h is the sum of rows 256 r .. 256 r + 255 of a,
    in their order."""

    comptime W = Self.WORD

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: WPtr[Self.W], b: WPtr[Self.W], c: WPtr[Self.W], d: WPtr[Self.W], e: WPtr[Self.W], f: WPtr[Self.W],
            g: WPtr[Self.W], h: WPtr[Self.W], p: IPtr, q: IPtr):
        var wide = k & 0xFFFFFFFF
        var rows = k >> 32
        var block = item // wide
        var at = item - block * wide
        var acc = oint[Self.W](0)
        for r in range(block * FOLD_ROWS, min(rows, (block + 1) * FOLD_ROWS)):
            acc = oa(acc, a[unsafe_offset=r * wide + at])
        h[unsafe_offset=item] = acc


def _summed[W: DType, E: CdeColumn](mut col: E, src: Words, rows: Int, wide: Int, dst: Words) raises:
    """dst (`wide` words W) = the sum of src's `rows` rows, in one order on every column."""
    comptime EACH = word_singles[W]()  # (a column counts 32-bit words)
    var room = col.rent(fold_room(rows, wide) * EACH)
    comptime if W == DType.float32:
        fold_rows(col, src, rows, wide, dst, room)
    else:
        if wide < 1:
            return
        var args = CdeArgs()
        args.a = src
        var left = rows
        var at = 0
        while True:  # driver-loop: over the levels
            var next = ceildiv(left, FOLD_ROWS)
            args.h = dst if next == 1 else room.part(at * EACH, next * wide * EACH)
            col.word_cells[WordFold[W]](next * wide, 0, (left << 32) | wide, args, left * wide)
            if next == 1:
                return
            at += next * wide
            args.a = args.h
            left = next


struct GradientRows[W: DType](Movable):
    """One argument's gradient: a row a trajectory where the argument has one, or the call has one trajectory; else the sum of the rows."""

    var place: Int
    var rows: Words    # a row a trajectory
    var answer: Words
    var sums: Bool
    var wide: Int      # the words W of a row

    def __init__(out self):
        self.place = 0
        self.rows = Words()
        self.answer = Words()
        self.sums = False
        self.wide = 0

    def lay[E: CdeColumn](mut self, mut col: E, mut answers: Answers, name: String, shape: List[Int], each: Bool, total: Int) raises:
        var count = f5_count(shape)
        self.place = answers.place[Self.W](name, shape)
        self.answer = col.answer(self.place, count * word_singles[Self.W](), answers.there)
        self.answer.wide = Self.W == DType.uint64
        self.rows = self.answer
        self.wide = count // total if each else count
        self.sums = total > 1 and not each
        if self.sums:
            self.rows = col.rent(total * self.wide * word_singles[Self.W]())

    def land[E: CdeColumn](mut self, mut col: E, total: Int, there: Bool) raises:
        if self.place == 0:
            return
        if self.sums:
            _summed[Self.W](col, self.rows, total, self.wide, self.answer)
        col.land(self.answer, self.place, there)
