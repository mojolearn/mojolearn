# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE POINTS FOUND ON THE BRANCHES OF A CALL: which interval of which branch holds what, as the host reads it from one launch's marks, and the answers
`point_*`. How many there are decides the answers' shapes, which the device can not. No state; once a call."""
from continuation.ask import Answers
from continuation.cells import ContinuationCells
from continuation.words import CE_BRANCH, CE_DOUBLE, CE_FOLD, CE_HOPF, CT_TAKE, ct_found
from core.cell_call import CellCall
from core.fn_entry_kit import FN_I64, field_text


struct Found(Movable):
    """What the intervals hold, in the order of the branches and along each of them."""
    var branch: List[Int]
    var place: List[Int]
    var code: List[Int]

    def __init__(out self):
        self.branch = List[Int]()
        self.place = List[Int]()
        self.code = List[Int]()

    def read(mut self, marks: List[Float64], branches: Int, intervals: Int):
        """One bit a kind, one number an interval."""
        var kinds: List[Int] = [CE_FOLD, CE_BRANCH, CE_HOPF, CE_DOUBLE]
        for u in range(branches * intervals):  # small-loop(the intervals of a call: what was found decides the answers' shapes)
            var mark = Int(marks[u])
            if mark == 0:
                continue
            for k in range(len(kinds)):  # small-loop(the kinds)
                if mark & kinds[k] != 0:
                    self.branch.append(u // intervals)
                    self.place.append(u % intervals)
                    self.code.append(kinds[k])

    def count(self) -> Int:
        return len(self.code)

    def words(self, code: Int) -> List[UInt64]:
        """Four words a point, the last its place among all; of one kind alone, or of all (0)."""
        var made = List[UInt64]()
        for j in range(self.count()):  # small-loop(the found points)
            if code == 0 or self.code[j] == code:
                made.append(UInt64(self.branch[j]))
                made.append(UInt64(self.place[j]))
                made.append(UInt64(self.code[j]))
                made.append(UInt64(j))
        return made^

    def has(self, code: Int) -> Bool:
        for j in range(self.count()):  # small-loop(the found points)
            if self.code[j] == code:
                return True
        return False

    def names(self) -> List[String]:
        var made = List[String]()
        for j in range(self.count()):  # small-loop(the found points: their words)
            if self.code[j] == CE_FOLD:
                made.append(String("fold"))
            elif self.code[j] == CE_HOPF:
                made.append(String("hopf"))
            elif self.code[j] == CE_BRANCH:
                made.append(String("branch"))
            else:
                made.append(String("period_doubling"))
        return made^

    def points[DEVICE: Bool](self, mut call: CellCall[ContinuationCells, DEVICE], mut made: Answers, table: Int, n: Int) raises:
        """The fields out of the points' table (continuation/words.mojo `ct_found`)."""
        var count = self.count()
        var wide = UInt64(ct_found(n))
        call.run[CT_TAKE](count * n, 1, call.says([UInt64(0), wide, UInt64(n)]), table, 0, 0, made.ask(call, String("point_y"), [count, n]))
        call.run[CT_TAKE](count, 1, call.says([UInt64(n), wide, UInt64(1)]), table, 0, 0, made.ask(call, String("point_parameter"), [count]))
        call.run[CT_TAKE](count, 1, call.says([UInt64(n + 1), wide, UInt64(1)]), table, 0, 0, made.ask(call, String("point_period"), [count]))
        call.run[CT_TAKE](count, 1, call.says([UInt64(n + 2), wide, UInt64(1)]), table, 0, 0, made.ask(call, String("point_normal_form"), [count]))
        call.run[CT_TAKE](count * (n + 1), 1, call.says([UInt64(n + 3), wide, UInt64(n + 1)]), table, 0, 0,
                          made.ask(call, String("point_direction"), [count, n + 1]))
        call.run[CT_TAKE](count, 1, call.says([wide - 1, wide, UInt64(1)]), table, 0, 0, made.ask(call, String("point_found"), [count], True))

    def fields(self, mut made: Answers) raises:
        """What the host knows of the points: their words, their branches and where on them they lie."""
        made.fields.fields.append(field_text(String("point_kind"), self.names()))
        var branch = made.fields.named(String("point_branch"), FN_I64)
        made.fields.alloc_ints(branch, [self.count()], self.branch)
        var place = made.fields.named(String("point_index"), FN_I64)
        made.fields.alloc_ints(place, [self.count()], self.place)
