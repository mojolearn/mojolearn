# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A CALLER'S SAVED PROGRAM AT MANY POINTS, AS ONE LAUNCH IS ASKED FOR IT (lane w1474, 2027-01-02), a leaf: numbers, and the call. composed/points.mojo
answers, in the composed unit, so a family whose launch evaluates a program and does nothing else compiles no evaluator. Its entry is asked once a
call (composed/seam_points.mojo) and is then one indirect call a launch, with the value below on the caller's frame: nothing is allocated or looked
up for a launch.

Everything is in float64 words on the library's own column (a device's memory on a GPU library), lent for the launch. A UNIT is a point; of the
slopes by rows a point and a value of the program, one reverse sweep; by columns a point and a number it takes, one forward sweep.

WHERE A POINT'S NUMBERS LIE. All d at x + step * point; or, for the values where `group` is above 0, `own` of them at x + gap * b + step * (point - b *
group), b = point // group (an ensemble's members, a filter behind another), and the `beside` others, which every point shares, at `args`. A point's values go to y + M point."""

from std.sys import is_defined
from core.entry_table import EntryRef, entry_ref_call

#: OWED A/B (lane w1442; w1357 19; out of sensitivity/evaluate.mojo with the kernel, lane w1474): -D MOJOLEARN_SENSITIVITY_FAST_FORWARD_ONCE, default off.
#: A unit of the slopes by rows is then a point, which evaluates the program once and sweeps back once a value, where the default evaluates it
#: again for every value, each in a unit of its own. The same words; nothing was run
#: (the slopes by columns run by forward sweeps, and the switch says nothing: it decides D >= M > 1 alone)
comptime POINTS_FORWARD_ONCE = is_defined["MOJOLEARN_SENSITIVITY_FAST_FORWARD_ONCE"]()

#: what a launch answers: the values; the values and the slopes, a row of the numbers taken a value; the same by columns
comptime POINTS_VALUES = 0
comptime POINTS_ROWS = 1
comptime POINTS_COLUMNS = 2
#: the one operation of the entry: addresses [a PointsAsk]; no ints
comptime POINTS_EVALUATE = 1


struct PointsAsk(ImplicitlyCopyable, Movable):
    """One launch (module note)."""
    var form: Int
    var plan: Int      # the address of the program's plan in 64-bit words (usermodel/words.mojo)
    var d: Int         # the numbers a point takes, and the values it answers
    var m: Int
    var slots: Int     # the plan's UH_SLOTS
    var work: Int      # a unit's operations, for the host's tasks
    var points: Int
    var x: Int
    var step: Int
    var own: Int
    var group: Int
    var gap: Int
    var args: Int
    var beside: Int
    var y: Int
    var slopes: Int
    #: words for the units' own, `room` of them: at least one unit's (`unit_words`); more units than it holds run as launches one after another. On
    #: the host `tasks` runs of them, or 0 and 0: each task makes its own
    var words: Int
    var room: Int
    var tasks: Int
    #: the address of the caller's DeviceContext, whose queue the launch joins; 0: the session's own
    var context: Int

    def __init__(out self, form: Int, plan: Int, d: Int, m: Int, slots: Int, work: Int, points: Int, x: Int, y: Int):
        self.form = form
        self.plan = plan
        self.d = d
        self.m = m
        self.slots = slots
        self.work = work
        self.points = points
        self.x = x
        self.step = d
        self.own = d
        self.group = 0
        self.gap = 0
        self.args = 0
        self.beside = 0
        self.y = y
        self.slopes = 0
        self.words = 0
        self.room = 0
        self.tasks = 0
        self.context = 0

    def units(self) -> Int:
        """The units of the launch."""
        if self.form == POINTS_ROWS and not POINTS_FORWARD_ONCE:
            return self.points * self.m
        return self.points * self.d if self.form == POINTS_COLUMNS else self.points

    def unit_words(self) -> Int:
        """The words of one unit's own."""
        if self.form == POINTS_ROWS:
            return 2 * self.slots
        return 2 * self.slots + self.m if self.form == POINTS_COLUMNS else self.slots


def points_launch(entry: EntryRef, ask: PointsAsk) raises:
    """One launch through the entry that composed/seam_points.mojo handed out: one indirect call, nothing allocated."""
    var held = ask
    var at: Array[Int, 1] = [Int(Pointer(to=held))]
    var words: Array[Int, 0] = []
    var none: Array[Float64, 0] = []
    _ = entry_ref_call(entry, POINTS_EVALUATE, at, words, none)
    _ = held  # (read through its address during the call)
