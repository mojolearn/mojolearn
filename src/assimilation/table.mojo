# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DESCRIBED SUMS OF A CALL (assimilation/words.mojo): the driver says each matrix product, mean and mix once, before the first launch, and the rows go
up in one copy; a launch names its row, the local analyses it holds and the shifts of the step of time. Host; once a call. No state."""
from assimilation.words import EC_MIX, EC_SUM, ED_LEN, ED_NONE
from core.d64_words import dw
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn


def placed(place: Int, o0: Int = 0, o1: Int = 0, o2: Int = 0, o3: Int = 0, f0: Int = 0, f1: Int = 0, first: Int = 0) -> List[Int]:
    """An array of a described sum: its place, its step for each axis, and its step for the launch's first local analysis."""
    var made: List[Int] = [place, o0, o1, o2, o3, f0, f1, first]
    return made^


struct EnsembleTable(Movable):
    var at: Int                # the rows' place in the column
    var words: List[UInt64]
    var extents: List[Int]     # six a row
    var kinds: List[Int]       # 0 a sum, 1 a weighted one, 2 a mix

    def __init__(out self):
        self.at = 0
        self.words = List[UInt64]()
        self.extents = List[Int]()
        self.kinds = List[Int]()

    def _add(mut self, kind: Int, extents: List[Int], dst: List[Int], a: List[Int], b: List[Int], w: List[Int], factors: List[Float64],
             keep: Bool) -> Int:
        """One more row; an empty list is an array that is not there."""
        for k in range(6):  # small-loop(the axes)
            self.words.append(UInt64(extents[k] if k < len(extents) else 1))
            self.extents.append(extents[k] if k < len(extents) else 1)
        self._array(dst)
        self._array(a)
        self._array(b)
        self._array(w)
        for k in range(3):  # small-loop(the factors)
            self.words.append(dw(factors[k] if k < len(factors) else 0.0))
        self.words.append(UInt64(1 if keep else 0))
        self.kinds.append(kind)
        return len(self.kinds) - 1

    def _array(mut self, x: List[Int]):
        for k in range(8):  # small-loop(an array's words)
            self.words.append(UInt64(x[k]) if len(x) == 8 else ED_NONE)

    def sum(mut self, extents: List[Int], dst: List[Int], a: List[Int], b: List[Int], scale: Float64 = 1.0, keep: Bool = False) -> Int:
        """dst = scale * sum a b: `extents` o0 .. o3, f0, f1."""
        var none = List[Int]()
        return self._add(0, extents, dst, a, b, none, [scale], keep)

    def weighed(mut self, extents: List[Int], dst: List[Int], a: List[Int], b: List[Int], w: List[Int], keep: Bool = False) -> Int:
        """dst = sum a b w, or sum a b where `w` is empty."""
        return self._add(1 if len(w) > 0 else 0, extents, dst, a, b, w, [1.0], keep)

    def mix(mut self, extents: List[Int], dst: List[Int], a: List[Int], ca: Float64, b: List[Int], cb: Float64, w: List[Int], cw: Float64,
            keep: Bool = False) -> Int:
        """dst = ca a + cb b + cw w over o0 .. o3."""
        return self._add(2, extents, dst, a, b, w, [ca, cb, cw], keep)

    def run[C: WordColumn](self, mut c: C, row: Int, first: Int = 0, count: Int = 1, to: Int = 0, sa: Int = 0, sb: Int = 0, sw: Int = 0) raises:
        """The launch of a row (-1: this call has none of it): `count` local analyses from `first` on; to, sa, sb, sw the arrays' shifts."""
        if row < 0:
            return
        var units = 1
        var work = 1
        for k in range(6):  # small-loop(the axes)
            var n = self.extents[6 * row + k]
            n = n if n > 0 else count
            if k < 4:
                units *= n
            else:
                work *= n
        var a = QuadArgs(self.at + row * ED_LEN, first, count, to, sa, sb, sw)
        if self.kinds[row] == 2:
            c.run[EC_MIX](units, 0, 0, 24, a)
        elif self.kinds[row] == 1:
            c.run[EC_SUM, 1](units, 0, 0, 24 + 4 * work, a)
        else:
            c.run[EC_SUM](units, 0, 0, 24 + 2 * work, a)
