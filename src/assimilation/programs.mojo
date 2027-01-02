# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A CALLER'S PROGRAM AT EVERY MEMBER OF THE ENSEMBLES, one launch, in float64 (the composed unit's: composed/points.mojo), and the gradient given in its
values back through it, another (this unit's: usermodel/eval.mojo). The program takes the state, (n,), and, where it has a second input,
args, (k,), which every member shares.

A PROGRAM THAT CALLS FUNCTIONS OF THE LIBRARY is replayed in a session of its own (optimize/asked_programs.mojo): mapped over the members, one replay a
step, args shared; or, where the session refuses to map it, once a member. Its numbers are then float32.

State: none. LIFETIMES: the session and its float32 words belong to the call, which closes them after the column's last wait (`close`)."""
from autograd.program_literals import ProgramLiterals
from assimilation.words import EC_LAY, EC_PULL, EC_TAKEN
from composed.seam_points import seam_points
from core.entry_table import EntryRef, entry_ref_unresolved
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.points_ask import POINTS_VALUES, PointsAsk
from optimize.asked_programs import AskedRuns, LentWords
from optimize.points_asked_plan import points_is_asked, points_place, points_plan
from optimize.program_work import program_work
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from usermodel.lower import um_plan_header, um_widen_plan
from usermodel.replay import Lent
from usermodel.words import UH_D, UH_NIN, UH_OUTN, UH_SLOTS, uh_in_size


struct EnsembleProgram(Movable):
    """One program of a call; `given` False: there is none."""

    var given: Bool
    var at: Int          # where its plan begins among the column's
    var n: Int
    var count: Int       # args' numbers it takes (0: it takes the state alone)
    var outputs: Int
    var slots: Int
    var work: Int
    var entry: EntryRef  # of its launches (composed/seam_points.mojo), asked once a call
    var words: List[UInt64]
    # of a program that calls the library
    var asked: Bool
    var path: String
    var runs: AskedRuns
    var rows: List[LentWords]
    var together: Bool
    var members: Int
    var beside: Int      # the column's words between it and the session

    def __init__(out self):
        self.given = False
        self.at = 0
        self.n = 0
        self.count = 0
        self.outputs = 0
        self.slots = 0
        self.work = 0
        self.entry = entry_ref_unresolved()
        self.words = List[UInt64]()
        self.asked = False
        self.path = String("")
        self.runs = AskedRuns()
        self.rows = List[LentWords]()
        self.together = False
        self.members = 0
        self.beside = 0

    def read(mut self, handle: Int, name: String, n: Int, count: Int, where: String) raises:
        """The program of the UserObjective `handle`, which the caller gave as `name`: of a state of n numbers (below 0: of as many as it takes) and, if it
        has a second input, args' `count`."""
        var wide = ProgramLiterals()
        var plan = points_plan(handle, where, name + " must be a mojolearn.optimize.UserObjective", wide, 1, False)
        var inputs = um_plan_header(plan, UH_NIN)
        var own = um_plan_header(plan, uh_in_size(0)) if inputs > 0 else 0
        if inputs < 1 or inputs > 2 or (n >= 0 and own != n):
            raise Error("ValueError: " + where + ": the program of " + name + " takes the state x, (" + String(n) + ",), and, if it needs them, args as a "
                        + "second input; it has " + String(inputs) + " inputs, the first of " + String(own) + " numbers")
        if inputs == 2 and um_plan_header(plan, uh_in_size(1)) != count:
            raise Error("ValueError: " + where + ": the second input of the program of " + name + " holds " + String(um_plan_header(plan, uh_in_size(1)))
                        + " numbers and args " + String(count) + " a step")
        self.given = True
        self.n = own
        self.count = count if inputs == 2 else 0
        self.outputs = um_plan_header(plan, UH_OUTN)
        self.slots = um_plan_header(plan, UH_SLOTS)
        self.work = program_work(plan)
        self.asked = points_is_asked(plan)
        if self.asked:
            self.path = points_place(plan).path.copy()
        else:
            self.entry = EntryRef(seam_points(), 0)
            self.words = um_widen_plan(plan, wide)

    def room(self, members: Int) -> Int:
        """The column's words it needs between itself and a session."""
        return members * (self.n + self.count) if self.given and self.asked else 0

    def put(mut self, mut plans: List[UInt64]):
        """Its plan among the column's."""
        if not self.given or self.asked:
            return
        self.at = len(plans)
        plans.extend(Span(self.words))

    def open(mut self, members: Int, beside: Int, where: String) raises:
        """The session of a program that calls the library."""
        if not self.given or not self.asked:
            return
        self.members = members
        self.beside = beside
        var count = members * (self.n + self.count)
        self.rows.append(LentWords(List[Float32](), 2 * count + 2 * members * self.outputs))
        if members > 1:
            try:
                var mapped: List[Bool] = [True]
                if self.count > 0:
                    mapped.append(False)
                _ = self.runs.open_units(self.path, where, members * self.n + self.count, members, mapped)
                self.together = True
                return
            except:
                pass  # (it is opened as it was saved, below; what is wrong with the file is refused there)
        _ = self.runs.open(self.path, where, self.n + self.count)

    def _points(self) -> Int:
        """The numbers a replay, or the members' replays together, read."""
        return self.members * self.n + self.count if self.together else self.members * (self.n + self.count)

    def _lent(self, word: Int) -> Lent:
        return Lent(self.rows[0].base(), word)

    def _laid[C: WordColumn](self, mut c: C, x: Int, apart: Int, each: Int, args: Int) raises:
        """The members' states and args where the session reads them."""
        var count = self._points()
        c.run[EC_LAY](count, 0, 0, 4, QuadArgs(x, apart, each, self.n, args, self.count, 0, self.beside, 1 if self.together else 0, self.members))
        c.give(self.beside, count, self.rows[0].base(), False, not MEMBER_ROUTE_COLUMN_HOST)

    def value[C: WordColumn](self, mut c: C, members: Int, x: Int, apart: Int, each: Int, args: Int, to: Int) raises:
        """The program at the members' states: from word x on, `each` members a filter, a filter's first `apart` words behind the one before. A row of
        values a member, to `to`."""
        if not self.asked:
            # (the composed unit's launch, composed/points.mojo: a member a unit, a filter's members behind the one's before)
            var ask = PointsAsk(POINTS_VALUES, self.at, self.n + self.count, self.outputs, self.slots, self.work, members, x, to)
            ask.step = self.n
            ask.own = self.n
            ask.group = each
            ask.gap = apart
            ask.args = args
            ask.beside = self.count
            c.evaluate(self.entry, ask)
            return
        self._laid[C](c, x, apart, each, args)
        var first = 2 * self.members * (self.n + self.count)
        for i in range(1 if self.together else self.members):  # driver-loop: over the members of a program the session does not map (else one replay)
            self.runs.value(0, self._lent(i * (self.n + self.count)), Lent(0, 0), self._lent(first + i * self.outputs))
        c.load(to, self.rows[0].base() + 4 * first, self.members * self.outputs, False, not MEMBER_ROUTE_COLUMN_HOST)

    def pull[C: WordColumn](self, mut c: C, members: Int, x: Int, apart: Int, each: Int, args: Int, seeds: Int, to: Int, to_apart: Int,
                            args_rows: Int) raises:
        """Of the gradients at `seeds` in the values `value` makes: those in the states added at `to`, a filter's first `to_apart` words behind the one
        before, and a row a member of those in args at `args_rows`."""
        var rows = args_rows if self.count > 0 else -1
        if not self.asked:
            c.run[EC_PULL](members, 2 * self.slots + self.n + self.count, 0, 3 * self.work,
                           QuadArgs(self.at, x, apart, each, self.n, args, self.count, seeds, to, to_apart, rows))
            return
        self._laid[C](c, x, apart, each, args)
        var wide = self.n + self.count
        var values = 2 * self.members * wide
        var given = values + self.members * self.outputs
        var made = self.members * wide
        c.give(seeds, self.members * self.outputs, self.rows[0].base() + 4 * given, False, not MEMBER_ROUTE_COLUMN_HOST)
        for i in range(1 if self.together else self.members):  # driver-loop: over the members of a program the session does not map (else one replay)
            self.runs.pulls(0, self._lent(i * wide), Lent(0, 0), self._lent(values + i * self.outputs), self._lent(given + i * self.outputs), 0,
                            self._lent(made + i * wide), 0, 1)
        c.load(self.beside, self.rows[0].base() + 4 * made, self._points(), False, not MEMBER_ROUTE_COLUMN_HOST)
        c.run[EC_TAKEN](self.members * wide, 0, 0, 4, QuadArgs(self.beside, each, self.n, self.count, to, to_apart, self.members, rows,
                                                               1 if self.together else 0))

    def close(mut self):
        """The session ended; what the program's own functions moved is noted on the process's count first."""
        if not self.asked:
            return
        try:
            self.runs.count_crossings()
        except:
            pass  # (a count: the answers stand without it)
        self.runs.close()
