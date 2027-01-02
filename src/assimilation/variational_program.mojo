# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A CALLER'S PROGRAM, ITS TANGENT AND ITS ADJOINT at every member of a launch (assimilation/programs.mojo has its values and its pulls): what variational
assimilation asks of the model and of the observation. The state is in float64; of a program that the library evaluates itself no Jacobian is ever made.

  value    f(x)
  push     J(x) v, the tangent-linear model: one forward sweep
  pull     J(x)' l, the adjoint model: one reverse sweep, added
  curve    the pull differentiated along (dx, dl): J' dl + (sum_i l_i f_i'') dx, added

A PROGRAM THAT CALLS FUNCTIONS OF THE LIBRARY (an integration of a differential equation, whose adjoint is then the solver's own) is replayed in float32.
Its Jacobians are KEPT, for the steps of one linearization, where they hold at most _KEPT_WORDS numbers: a program's n or m pulls of one recorded replay
once a linearization, in the place of two replays for each product of the inner iteration, and a tangent and an adjoint that are each other's transpose to
the last bit, which two replays are to single precision only. Beyond that the products are replays (usermodel/replay.mojo `push_slots`, `pull_slots`). Its
second derivative is the product of its 'dot' form; where a function inside has none, the central difference of two pulls, good to about four digits.

State: none. LIFETIMES: the sessions and their float32 words belong to the call, which closes them after the column's last wait (`close`)."""
from assimilation.programs import EnsembleProgram
from assimilation.table import EnsembleTable, placed
from assimilation.variational_words import VC_APART, VC_CURVE, VC_PUSH
from assimilation.words import EC_LAY, EC_TAKEN
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.asked_programs import AskedRuns, LentWords
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from usermodel.replay import Lent, replay_no_second, replay_place

#: the kept Jacobians of a program that calls the library: 2^24 numbers, 128 MiB
comptime _KEPT_WORDS = 1 << 24


struct VariationalProgram(Movable):
    var own: EnsembleProgram
    var members: Int       # of one launch
    var steps: Int         # the linearizations that stand at once
    var kept: Bool
    var curved: Bool       # whether a call asks `curve`
    var apart: Bool        # its second derivative was refused: differences
    var jacobians: Int     # the place of the kept Jacobians
    var each: Int          # the numbers of one linearization
    var still: Int         # args' zeros: a direction's part in them
    var beside: Int        # words between the column and a session
    var nudged: Int        # the points and the cotangents of a difference
    var args_rows: Int     # a row a member of args' gradients
    var dots: AskedRuns
    var words: List[LentWords]  # the kept Jacobians' replay: its unit cotangents, then its rows; behind them what 'dot' reads
    var t_push: Int
    var t_pull: Int
    var t_args: Int
    var t_args_less: Int
    var t_still: Int

    def __init__(out self):
        self.own = EnsembleProgram()
        self.members = 0
        self.steps = 0
        self.kept = False
        self.curved = False
        self.apart = False
        self.jacobians = 0
        self.each = 0
        self.still = 0
        self.beside = 0
        self.nudged = 0
        self.args_rows = 0
        self.dots = AskedRuns()
        self.words = List[LentWords]()
        self.t_push = -1
        self.t_pull = -1
        self.t_args = -1
        self.t_args_less = -1
        self.t_still = -1

    def given(self) -> Bool:
        return self.own.given

    def lay(mut self, mut total: Int, mut table: EnsembleTable, members: Int, steps: Int, curved: Bool, where: String) raises:
        """Its words behind the `total` given out so far, its session and its rows; before the column is made. `steps`: the linearizations that the inner
        iterations go through."""
        if not self.own.given:
            return
        var n = self.own.n
        var m = self.own.outputs
        var k = self.own.count
        self.members = members
        self.steps = steps
        self.curved = curved
        self.beside = total
        total += self.own.room(members)
        self.args_rows = total
        total += members * k
        self.still = total
        total += k
        if k > 0:
            var none = List[Int]()
            self.t_still = table.mix([1, 1, 1, k], placed(self.still, 0, 0, 0, 1), none, 0.0, none, 0.0, none, 0.0)
            # (the rows of args' gradients added up, or taken off, at a shift)
            var rows = placed(self.args_rows, 0, 0, 0, 1, k)
            var ones = placed(0)  # (word 0 of the column is a 1: assimilation/variational_sweep.mojo)
            self.t_args = table.sum([1, 1, 1, k, members, 1], placed(0, 0, 0, 0, 1), rows, ones, 1.0, True)
            self.t_args_less = table.sum([1, 1, 1, k, members, 1], placed(0, 0, 0, 0, 1), rows, ones, -1.0, True)
        if not self.own.asked:
            return
        self.own.open(members, self.beside, where)
        var wide = n + k
        self.each = members * m * wide
        self.kept = steps * self.each <= _KEPT_WORDS
        if self.kept:
            self.jacobians = total
            total += steps * self.each
            # row e of member u's Jacobian: with one replay for every member, pull e of them all behind pull e - 1; else member after member
            var to_member = n if self.own.together else m * wide
            var to_row = members * n + k if self.own.together else wide
            self.t_push = table.sum([1, 1, members, m, n, 1], placed(0, 0, 0, m, 1), placed(0, 0, 0, to_member, to_row, 1), placed(0, 0, 0, n, 0, 1))
            self.t_pull = table.sum([1, 1, members, n, m, 1], placed(0, 0, 0, n, 1), placed(0, 0, 0, to_member, 1, to_row), placed(0, 0, 0, m, 0, 1), 1.0,
                                    True)
            # (the unit cotangents: pull e reads them from word m - e on, where every member's e-th is 1)
            var window = List[Float32](length=(members + 1) * m, fill=Float32(0))
            for i in range(members + 1):  # native data loop (a one a member)
                window[i * m] = Float32(1)
            self.words.append(LentWords(window^, self.each))
        else:
            self.words.append(LentWords(List[Float32](), 1))
        if curved:
            self.nudged = total
            total += 2 * members * (n + m)
            self.words.append(LentWords(List[Float32](), 3 * members * wide + members * m + 1))
            _ = self.dots.open(replay_place(String("dot"), self.own.path), where, wide)

    def put(mut self, mut plans: List[UInt64]):
        self.own.put(plans)

    def begin[C: WordColumn](self, mut c: C, table: EnsembleTable) raises:
        """Args' zeros; after the table is up."""
        table.run(c, self.t_still)

    def value[C: WordColumn](self, mut c: C, x: Int, args: Int, to: Int) raises:
        """A row of values a member, of the states that stand one behind another from x on."""
        self.own.value[C](c, self.members, x, 0, self.members, args, to)

    def linear[C: WordColumn](self, mut c: C, x: Int, args: Int, step: Int, shared: Bool = False) raises:
        """The program linearized at the states from x on (`shared`: one for every member), as linearization `step`: of one that is swept nothing, its
        sweeps start from the states."""
        if not self.kept:
            return
        var m = self.own.outputs
        var wide = self.own.n + self.own.count
        self.own._laid[C](c, x, 0, 1 if shared else self.members, args)
        var base = self.words[0].base()
        var rows = (self.members + 1) * m
        var values = 2 * self.members * wide
        var count = self.each
        if self.own.together:
            var stride = self.members * self.own.n + self.own.count
            count = m * stride
            self.own.runs.pulls(0, self.own._lent(0), Lent(0, 0), self.own._lent(values), Lent(base, m), -1, Lent(base, rows), stride, m)
        else:
            for i in range(self.members):  # driver-loop: over the members of a program the session does not map
                self.own.runs.pulls(0, self.own._lent(i * wide), Lent(0, 0), self.own._lent(values + i * m), Lent(base, m), -1,
                                    Lent(base, rows + i * m * wide), wide, m)
        c.load(self.jacobians + step * self.each, base + 4 * rows, count, False, not MEMBER_ROUTE_COLUMN_HOST)

    def push[C: WordColumn](self, mut c: C, table: EnsembleTable, x: Int, args: Int, step: Int, v: Int, to: Int, shared: Bool = False) raises:
        """J v of the directions from v on, a row a member, to `to`, at the states from x on (`shared`: one for every member), which are those of
        linearization `step`."""
        var apart = 0
        var each = 1 if shared else self.members
        if not self.own.asked:
            c.run[VC_PUSH](self.members, 2 * self.own.slots, 0, 3 * self.own.work,
                           QuadArgs(self.own.at, x, apart, each, self.own.n, args, self.own.count, v, to))
            return
        if self.kept:
            table.run(c, self.t_push, to=to, sa=self.jacobians + step * self.each, sb=v)
            return
        var wide = self.own.n + self.own.count
        var made = self.members * wide
        var values = 2 * made
        var given = values + self.members * self.own.outputs
        self.own._laid[C](c, x, apart, each, args)
        var count = self.own._points()
        c.run[EC_LAY](count, 0, 0, 4, QuadArgs(v, 0, self.members, self.own.n, self.still, self.own.count, 0, self.beside, 1 if self.own.together else 0,
                                               self.members))
        c.give(self.beside, count, self.own.rows[0].base() + 4 * made, False, not MEMBER_ROUTE_COLUMN_HOST)
        for i in range(1 if self.own.together else self.members):  # driver-loop: over the members of a program the session does not map (else one replay)
            self.own.runs.programs[0][].push_slots(self.own._lent(i * wide), Lent(0, 0), self.own._lent(values + i * self.own.outputs),
                                                   self.own._lent(made + i * wide), self.own._lent(given + i * self.own.outputs), 0, 0, 1)
        c.load(to, self.own.rows[0].base() + 4 * given, self.members * self.own.outputs, False, not MEMBER_ROUTE_COLUMN_HOST)

    def pull[C: WordColumn](self, mut c: C, table: EnsembleTable, x: Int, args: Int, step: Int, l: Int, to: Int, shared: Bool = False, to_args: Int = -1) raises:
        """J' l of the cotangents from l on, a row a member, added to the rows from `to` on. `to_args` at 0 or above: what args get, added up over the
        members, is added there. `step` below 0: at states that no linearization stands for."""
        if self.kept and to_args < 0 and step >= 0:
            table.run(c, self.t_pull, to=to, sa=self.jacobians + step * self.each, sb=l)
            return
        var wanted = to_args >= 0 and self.own.count > 0
        # (a replay answers args' part beside the state's, so it always has a place)
        var rows = self.args_rows if wanted or self.own.asked else -1
        self.own.pull[C](c, self.members, x, 0, 1 if shared else self.members, args, l, to, self.own.n if shared else 0, rows)
        if wanted:
            table.run(c, self.t_args, to=to_args)

    def curve[C: WordColumn](mut self, mut c: C, table: EnsembleTable, x: Int, args: Int, step: Int, dx: Int, l: Int, dl: Int, to: Int, to_args: Int = -1) raises:
        """J(x)' dl + (sum_i l_i f_i'') dx added to the rows from `to` on; what args get is taken OFF what stands at `to_args`."""
        var n = self.own.n
        var k = self.own.count
        var wanted = to_args >= 0 and k > 0
        if not self.own.asked:
            c.run[VC_CURVE](self.members, 4 * self.own.slots + n + k, 0, 8 * self.own.work,
                            QuadArgs(self.own.at, x, dx, n, args, k, l, dl, to, self.args_rows if wanted else -1))
            if wanted:
                table.run(c, self.t_args_less, to=to_args)
            return
        if wanted:
            self.own.pull[C](c, self.members, x, 0, self.members, args, dl, to, 0, self.args_rows)
            table.run(c, self.t_args_less, to=to_args)
        else:
            self.pull[C](c, table, x, args, step, dl, to)
        if not self.apart:
            try:
                self._second[C](c, x, args, dx, l, to, wanted)
                if wanted:
                    table.run(c, self.t_args_less, to=to_args)
                return
            except refused:
                if not replay_no_second(String(refused)):
                    raise refused^
                self.apart = True  # (once a call: from here on the two pulls)
        var m = self.own.outputs
        c.run[VC_APART](self.members, 0, 0, 8 * (n + m), QuadArgs(x, dx, n, l, m, self.nudged, self.nudged + 2 * self.members * n, self.members))
        for side in range(2):  # small-loop(the two points)
            self.own.pull[C](c, self.members, self.nudged + side * self.members * n, 0, self.members, args,
                             self.nudged + 2 * self.members * n + side * self.members * m, to, 0, self.args_rows)
            if wanted:
                table.run(c, self.t_args_less, to=to_args)

    def _second[C: WordColumn](self, mut c: C, x: Int, args: Int, dx: Int, l: Int, to: Int, wanted: Bool) raises:
        """(sum_i l_i f_i'') dx of a program that calls the library, a member a replay of its 'dot' form, added at `to`; args' rows written."""
        var n = self.own.n
        var k = self.own.count
        var wide = n + k
        var points = self.members * wide
        var base = self.words[1].base()
        var there = not MEMBER_ROUTE_COLUMN_HOST
        # (the points, the directions, the weights, the answers, the value)
        c.run[EC_LAY](points, 0, 0, 4, QuadArgs(x, 0, self.members, n, args, k, 0, self.beside, 0, self.members))
        c.give(self.beside, points, base, False, there)
        c.run[EC_LAY](points, 0, 0, 4, QuadArgs(dx, 0, self.members, n, self.still, k, 0, self.beside, 0, self.members))
        c.give(self.beside, points, base + 4 * points, False, there)
        c.give(l, self.members * self.own.outputs, base + 8 * points, False, there)
        var made = 2 * points + self.members * self.own.outputs
        for i in range(self.members):  # driver-loop: over the members, each a replay of a form that is not mapped
            self.dots.programs[0][].second_slots(Lent(base, i * wide), Lent(base, 2 * points + i * self.own.outputs), Lent(base, made + points),
                                                 Lent(base, points + i * wide), Lent(base, made + i * wide), 0, 0, 1)
        c.load(self.beside, base + 4 * made, points, False, there)
        c.run[EC_TAKEN](self.members * (n + (k if wanted else 0)), 0, 0, 4, QuadArgs(self.beside, self.members, n, k, to, 0, self.members, self.args_rows, 0))

    def close(mut self):
        """The sessions ended; what the program's own functions moved is noted on the process's count first."""
        if not self.own.asked:
            return
        self.own.close()
        try:
            self.dots.count_crossings()
        except:
            pass  # (a count: the answers stand without it)
        self.dots.close()
