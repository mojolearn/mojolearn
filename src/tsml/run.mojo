# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE TIME SERIES CALL ON THIS LIBRARY'S COLUMN: `TsRun`, the arena of formats/list_arena.mojo over this family's body
(tsml/body.mojo), and a set of series in it. No state."""
from formats.list_arena import ListArena
from tsml.body import TsBody
from tsml.words import TK_LENGTH

#: a call of this family (formats/list_arena.mojo, module note)
comptime TsRun = ListArena[TsBody, "tsml"]


struct SeriesSet(ImplicitlyCopyable, Movable):
    """`count` series of at most `times` times and `d` coordinates at word `at`, by series and then by time; their lengths at int
    `lengths` (tsml/dp_cells.mojo A SERIES' LENGTH)."""
    var at: Int
    var count: Int
    var times: Int
    var d: Int
    var lengths: Int

    def __init__(out self, at: Int, count: Int, times: Int, d: Int, lengths: Int):
        self.at = at
        self.count = count
        self.times = times
        self.d = d
        self.lengths = lengths

    def each(self) -> Int:
        """The numbers of a series."""
        return self.times * self.d


def measured(mut r: TsRun, at: Int, count: Int, times: Int, d: Int) raises -> SeriesSet:
    """The set at word `at`, its series' lengths measured; what is not finite inside one raises the call's flag."""
    var lengths = r.m.take_ints(count)
    r.step[TK_LENGTH](count, 2 * count * times * d, at, times, d, lengths)
    return SeriesSet(at, count, times, d, lengths)
