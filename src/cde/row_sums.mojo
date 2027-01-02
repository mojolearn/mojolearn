# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SUM OF A BATCH'S ROWS over the word W of a call (float32, or a float64 as its 64 bits), and one argument's gradient that ends in it: a leaf over
the column (cde/column.mojo) and the answers (cde/request.mojo), for every family that runs on that column (audit w1465a, 2027-01-02).

256 rows a thread, then the sums of those: one order on every column, in either width.

CARE: a sum is one launch a level; an argument's gradient is laid and landed once a call. State: none."""
from std.math import ceildiv
from cde.column import CdeArgs, CdeColumn, WordCell, Words, word_singles
from cde.request import Answers
from core.fn_f5_shared import f5_count
from pkpd.bodies import IPtr
from pkpd.width_steps import WPtr, oa, onum

#: the rows one item of `Fold` adds
comptime FOLD_ROWS = 256


struct Fold[WORD: DType](WordCell):
    """Sums of rows: a has k >> 32 rows of k & 0xFFFFFFFF words; row r of h is the sum of rows 256 r .. 256 r + 255 of a, in their order."""

    comptime W = Self.WORD

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: WPtr[Self.W], b: WPtr[Self.W], c: WPtr[Self.W], d: WPtr[Self.W], e: WPtr[Self.W], f: WPtr[Self.W],
            g: WPtr[Self.W], h: WPtr[Self.W], p: IPtr, q: IPtr):
        var wide = k & 0xFFFFFFFF
        var rows = k >> 32
        var block = item // wide
        var at = item - block * wide
        var acc = onum[Self.W, 0.0]()
        for r in range(block * FOLD_ROWS, min(rows, (block + 1) * FOLD_ROWS)):
            acc = oa(acc, a[unsafe_offset=r * wide + at])
        h[unsafe_offset=item] = acc


def fold_room(rows: Int, wide: Int) -> Int:
    """The words W `fold_rows` needs beside its answer."""
    var room = 0
    var left = rows
    while left > FOLD_ROWS:  # small-loop(the levels)
        left = ceildiv(left, FOLD_ROWS)
        room += left * wide
    return room


def fold_rows[E: CdeColumn, W: DType = DType.float32](mut col: E, src: Words, rows: Int, wide: Int, dst: Words, room: Words) raises:
    """dst (`wide` words W) = the sum of src's `rows` rows, 256 rows a thread, then the sums of those: one order on every column."""
    if wide < 1:
        return
    comptime SINGLES = word_singles[W]()  # (a column counts 32-bit words)
    var args = CdeArgs()
    args.a = src
    var left = rows
    var at = 0
    while True:  # driver-loop: over the levels
        var next = ceildiv(left, FOLD_ROWS)
        args.h = dst if next == 1 else room.part(SINGLES * at, SINGLES * next * wide)
        col.word_cells[Fold[W]](next * wide, 0, (left << 32) | wide, args, left * wide)
        if next == 1:
            return
        at += next * wide
        args.a = args.h
        left = next


struct GradientRows[W: DType](Movable):
    """One argument's gradient, of words W: a row a trajectory where the argument has one, or the call has one trajectory; else the sum of the
    rows."""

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
            fold_rows[E, Self.W](col, self.rows, total, self.wide, self.answer, col.rent(fold_room(total, self.wide) * word_singles[Self.W]()))
        col.land(self.answer, self.place, there)
