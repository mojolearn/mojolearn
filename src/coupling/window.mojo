# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE WINDOW OF A COUPLED INTEGRATION ON THE COLUMN: the pass H (both participants advanced, what they write carried over to what they read), the pass turned
round, and the iteration that settles a pass' reads. docs/families/coupling.md states the mathematics.

A MOVE is one participant over its substeps, or one program of a splitting. A coupling has two, each on its own part of the state; 'lie' has two on the whole
state, one after another, and 'strang' three, the first program over half a window on both sides of the second. A move keeps its substeps' states, which the pass back
reads.

THE READS of a member stand together, the first participant's before the second's: `start` at the window's start, `given` at its end as the pass is handed them, `made`
as it makes them. In a serial scheme the second participant reads `made`, which the first has just written.

CARE: a pass is the substeps' launches and one launch a transfer, and no word comes home; a round of the iteration adds five launches and one read of a count a
thousand members, by which the host decides. Everything is rented once a call. State: none."""
from coupling.actor import Actor, Substep
from coupling.ask import CoupledAsk, Transfer
from coupling.cells import (
    BLOCK, DOT_RUN, Differences, DotPart, NextIterate, OpenCounted, PartMoved, RowProduct, Settle, StoredPulled, dot_runs,
)
from coupling.words import SCHEME_STRANG, scheme_parallel, scheme_splits
from stiff.cells import Copied, Zero
from stiff.column import StiffArgs, StiffColumn, StiffWords


struct Carried[DEVICE: Bool](Movable):
    """A transfer on the column: its rows, its transpose's, and for the gradient in its own numbers each entry's row."""

    var given: Bool
    var rows: Int
    var cols: Int
    var entries: Int
    var words: StiffWords
    var back: StiffWords
    var places: StiffWords

    def __init__(out self, mut col: StiffColumn[Self.DEVICE], t: Transfer, reads: Int, written: Int, grad: Bool, stored: Bool, where: String) raises:
        """`reads`, `written`: the sizes of its two sides; `reads` 0: nothing is carried."""
        self.given = t.given and reads > 0
        self.rows = reads
        self.cols = written
        self.entries = len(t.val)
        self.words = StiffWords()
        self.back = StiffWords()
        self.places = StiffWords()
        if not self.given:
            return
        self.words = Self._laid(col, t)
        if grad:
            self.back = Self._laid(col, t.turned(where))
        if stored:
            self.places = StiffWords(p=col.put_ints(t.entry_rows()), q=self.words.q)

    @staticmethod
    def _laid(mut col: StiffColumn[Self.DEVICE], t: Transfer) raises -> StiffWords:
        var p = col.put_ints(t.ptr)
        var q = col.put_ints(t.idx)
        var c = col.put(t.val)
        return StiffWords(c=c, p=p, q=q)

    def carry[ADD: Bool](self, mut col: StiffColumn[Self.DEVICE], members: Int, source: Int, apart: Int, to: Int, wide: Int, at: Int) raises:
        """What was written, `apart` numbers a member at `source`, as what is read: numbers `at` .. of the `wide` a member has at `to`."""
        if self.rows < 1:
            return
        if self.given:
            col.cells[RowProduct[ADD]](members * self.rows, 4 * (self.entries // self.rows + 1), StiffArgs(n=self.rows, i0=wide, i1=at, i2=apart),
                                       StiffWords(a=to, b=source, c=self.words.c, p=self.words.p, q=self.words.q))
        else:
            col.cells[PartMoved[ADD]](members * self.rows, 1, StiffArgs(n=self.rows, i0=wide, i1=at, i2=apart), StiffWords(a=to, b=source))

    def returned[ADD: Bool](self, mut col: StiffColumn[Self.DEVICE], members: Int, source: Int, wide: Int, at: Int, to: Int, apart: Int) raises:
        """`carry` turned round: the gradient in what is read, numbers `at` .. of the `wide` a member has at `source`, as that in what was written."""
        if self.rows < 1:
            comptime if not ADD:
                col.cells[Zero](members * self.cols, 1, StiffArgs(), StiffWords(a=to))
            return
        if self.given:
            col.cells[RowProduct[ADD]](members * self.cols, 4 * (self.entries // self.cols + 1), StiffArgs(n=self.cols, i0=apart, i2=wide, i3=at),
                                       StiffWords(a=to, b=source, c=self.back.c, p=self.back.p, q=self.back.q))
        else:
            col.cells[PartMoved[ADD]](members * self.cols, 1, StiffArgs(n=self.cols, i0=apart, i2=wide, i3=at), StiffWords(a=to, b=source))

    def pulled(self, mut col: StiffColumn[Self.DEVICE], members: Int, slope: Int, wide: Int, at: Int, wrote: Int, apart: Int, to: Int) raises:
        """The gradient in the transfer's stored numbers gains what one use of it gives: `slope` the gradient in what was read, `wrote` what was written."""
        if self.given:
            col.cells[StoredPulled](self.entries, 4 * members, StiffArgs(i0=wide, i1=at, i2=apart, i4=members),
                                    StiffWords(a=to, b=slope, c=wrote, p=self.places.p, q=self.places.q))


struct Move(ImplicitlyCopyable, Movable):
    """One participant over a part of the window: from `first` of its length on, `part` of it, in `count` substeps."""

    var who: Int
    var at: Int  # where its state begins in a member's
    var n: Int
    var count: Int
    var first: Float64
    var part: Float64
    var rows: Int  # its states at the substeps' ends, count + 1 of them for all members
    var wrote: Int  # what it writes at its end

    def __init__(out self, who: Int, at: Int, n: Int, count: Int, first: Float64, part: Float64, rows: Int, wrote: Int):
        self.who = who
        self.at = at
        self.n = n
        self.count = count
        self.first = first
        self.part = part
        self.rows = rows
        self.wrote = wrote


struct Pass[DEVICE: Bool, SOLVED: Bool](Movable):
    """The pass of a window, and what it is made with. SOLVED: a participant is solved with its matrices (coupling/actor.mojo WITH MATRICES)."""

    var members: Int
    var n: Int
    var reads: Int
    var split: Int  # the first participant's reads
    var splits: Bool
    var serial: Bool
    var linear: Bool
    var actors: List[Actor[Self.DEVICE, Self.SOLVED]]
    var moves: List[Move]
    var carried: List[Carried[Self.DEVICE]]  # to the first, to the second
    var slope: Int  # room of the pass back: the gradient in a move's states, in what it writes, in `made`
    var wrote_slope: Int
    var made_slope: Int

    def __init__(out self, mut col: StiffColumn[Self.DEVICE], ask: CoupledAsk, args: Int, grad: Bool) raises:
        self.members = ask.members
        self.n = ask.n
        self.reads = ask.reads
        self.split = ask.people[0].reads
        self.splits = scheme_splits(ask.scheme)
        self.serial = not scheme_parallel(ask.scheme)
        self.linear = ask.linear()
        self.actors = List[Actor[Self.DEVICE, Self.SOLVED]]()
        self.moves = List[Move]()
        self.carried = List[Carried[Self.DEVICE]]()
        for k in range(2):  # small-loop(the two participants)
            self.actors.append(Actor[Self.DEVICE, Self.SOLVED](col, ask, k, args, grad))
        var stored = grad and ask.transfer_gradients
        self.carried.append(Carried[Self.DEVICE](col, ask.to_first, self.split, ask.people[1].written(), grad, stored, ask.where))
        self.carried.append(Carried[Self.DEVICE](col, ask.to_second, self.reads - self.split, ask.people[0].written(), grad, stored, ask.where))
        var strang = ask.scheme == SCHEME_STRANG
        var whose: List[Int] = [0, 1]
        var firsts: List[Float64] = [0.0, 0.0]
        var parts: List[Float64] = [1.0, 1.0]
        if strang:
            whose = [0, 1, 0]
            firsts = [0.0, 0.0, 0.5]
            parts = [0.5, 1.0, 0.5]
        for k in range(len(whose)):  # small-loop(the moves: two or three)
            var who = whose[k]
            ref p = ask.people[who]
            var count = ask.substeps[who]
            var rows = col.rent((count + 1) * self.members * p.n)
            var wrote = rows + 4 * count * self.members * p.n
            if p.writes > 0:
                wrote = col.rent(self.members * p.writes)
            self.moves.append(Move(who, 0 if self.splits or who == 0 else ask.people[0].n, p.n, count, firsts[k], parts[k], rows, wrote))
        self.slope = 0
        self.wrote_slope = 0
        self.made_slope = 0
        if grad:
            self.slope = col.rent(self.members * max(ask.people[0].n, ask.people[1].n))
            self.wrote_slope = col.rent(self.members * max(ask.people[0].written(), ask.people[1].written()))
            self.made_slope = col.rent(self.members * self.reads)

    def open(self, mut col: StiffColumn[Self.DEVICE], y: Int) raises:
        """The window's start: each move's first states out of y. Of a splitting the first move's alone: the others begin where the one before ends."""
        for k in range(1 if self.splits else len(self.moves)):  # driver-loop: over the moves, two or three
            var m = self.moves[k]
            col.cells[PartMoved[False]](self.members * m.n, 1, StiffArgs(n=m.n, i0=m.n, i2=self.n, i3=m.at), StiffWords(a=m.rows, b=y))

    def _substep(self, m: Move, j: Int, t: Float64, width: Float64) -> Substep:
        var h = width * m.part / Float64(m.count)
        var early = Float64(j) / Float64(m.count) if self.linear else 1.0
        var late = Float64(j + 1) / Float64(m.count) if self.linear else 1.0
        return Substep(Float32(t + width * m.first + Float64(j) * h), Float32(h), Float32(early), Float32(late))

    def _ends(self, k: Int, given: Int, made: Int) -> Int:
        """Where move k finds its reads at the window's end."""
        return made if k == 1 and self.serial else given

    def forward(mut self, mut col: StiffColumn[Self.DEVICE], t: Float64, width: Float64, start: Int, given: Int, made: Int) raises:
        """The pass of the window [t, t + width] from the states `open` laid."""
        for k in range(len(self.moves)):  # driver-loop: over the moves, two or three
            var m = self.moves[k]
            if self.splits and k > 0:
                var before = self.moves[k - 1]
                col.cells[Copied](self.members * m.n, 1, StiffArgs(s0=Float32(1)),
                                  StiffWords(a=m.rows, b=before.rows + 4 * before.count * self.members * m.n))
            var ends = self._ends(k, given, made)
            for j in range(m.count):  # driver-loop: over the substeps
                var step = self._substep(m, j, t, width)
                self.actors[m.who].advance(col, step, j == m.count - 1, m.rows + 4 * j * self.members * m.n, start, ends,
                                           m.rows + 4 * (j + 1) * self.members * m.n, m.wrote)
            if not self.splits:
                self.carried[1 - k].carry[False](col, self.members, m.wrote, self.actors[m.who].written, made, self.reads, self.split if k == 0 else 0)

    def states(self, mut col: StiffColumn[Self.DEVICE], y: Int) raises:
        """The states the last pass ended with, into y."""
        for k in range(len(self.moves) - 1 if self.splits else 0, len(self.moves)):  # driver-loop: over the moves
            var m = self.moves[k]
            col.cells[PartMoved[False]](self.members * m.n, 1, StiffArgs(n=m.n, i0=self.n, i1=m.at, i2=m.n),
                                        StiffWords(a=y, b=m.rows + 4 * m.count * self.members * m.n))

    def backward(mut self, mut col: StiffColumn[Self.DEVICE], t: Float64, width: Float64, start: Int, given: Int, made: Int, states_slope: Int,
                 made_slope: Int, y_slope: Int, start_slope: Int, given_slope: Int, args_slope: Int, args: Int) raises:
        """The pass turned round, at the one `forward` made last: from the gradients in the states it ended with and in `made`, those in the states it began with
        (y_slope), in `start`, in `given` and in args' `args` numbers, a row a member each, written over."""
        var size = self.members
        col.cells[Zero](size * self.n, 1, StiffArgs(), StiffWords(a=y_slope))
        col.cells[Zero](size * self.reads, 1, StiffArgs(), StiffWords(a=start_slope))
        col.cells[Zero](size * self.reads, 1, StiffArgs(), StiffWords(a=given_slope))
        col.cells[Zero](size * args, 1, StiffArgs(), StiffWords(a=args_slope))
        col.cells[Copied](size * self.reads, 1, StiffArgs(s0=Float32(1)), StiffWords(a=self.made_slope, b=made_slope))
        comptime if Self.SOLVED:
            for k in range(2):  # small-loop(the two participants; nothing is launched where no gradient in a matrix is asked)
                if len(self.actors[k].solves) > 0:
                    self.actors[k].solves[0].cleared(col)
        var moves = len(self.moves)
        for back in range(moves):  # driver-loop: over the moves, the last first
            var k = moves - 1 - back
            var m = self.moves[k]
            if not self.splits or back == 0:
                col.cells[PartMoved[False]](size * m.n, 1, StiffArgs(n=m.n, i0=m.n, i2=self.n, i3=m.at), StiffWords(a=self.slope, b=states_slope))
            if not self.splits:
                # what it wrote was read by the other: where its state is what it writes, by the state's own gradient
                var from_ = self.split if k == 0 else 0
                if self.actors[m.who].writes > 0:
                    self.carried[1 - k].returned[False](col, size, self.made_slope, self.reads, from_, self.wrote_slope, self.actors[m.who].written)
                else:
                    self.carried[1 - k].returned[True](col, size, self.made_slope, self.reads, from_, self.slope, m.n)
            var ends = self._ends(k, given, made)
            var ends_slope = self._ends(k, given_slope, self.made_slope)
            for j_back in range(m.count):  # driver-loop: over the substeps, the last first
                var j = m.count - 1 - j_back
                var step = self._substep(m, j, t, width)
                self.actors[m.who].retreat(col, step, j == m.count - 1, m.rows + 4 * j * size * m.n, start, ends, self.slope,
                                           self.wrote_slope, start_slope, ends_slope, args_slope)
            if not self.splits or k == 0:
                col.cells[PartMoved[True]](size * m.n, 1, StiffArgs(n=m.n, i0=self.n, i1=m.at, i2=m.n), StiffWords(a=y_slope, b=self.slope))

    def matrices_gathered(self, mut col: StiffColumn[Self.DEVICE]) raises:
        """What the last pass back gives the participants' matrices' stored numbers, added to all windows'."""
        for k in range(2):  # small-loop(the two participants)
            if len(self.actors[k].solves) > 0:
                self.actors[k].solves[0].gathered(col)

    def transfers_pulled(self, mut col: StiffColumn[Self.DEVICE], to_first: Int, to_second: Int) raises:
        """What the last pass back gives the two transfers' stored numbers, added at the two places. (`made_slope` holds the whole gradient in what was
        carried once `backward` is over.)"""
        for k in range(2):  # small-loop(the two participants: each wrote for the other)
            var m = self.moves[k]
            self.carried[1 - k].pulled(col, self.members, self.made_slope, self.reads, self.split if k == 0 else 0, m.wrote, self.actors[m.who].written,
                                       to_second if k == 0 else to_first)


struct Rounds[DEVICE: Bool](Movable):
    """The iteration x = H(x) of a window, each member's its own: kept differences, products, blocks (coupling/cells.mojo)."""

    var members: Int
    var unknowns: Int
    var apart: Int  # the numbers of a member, of which the unknowns are the first
    var split: Int
    var fields: Int
    var acceleration: Int
    var history: Int
    var limit: Float32  # filter_limit
    var runs: Int
    var blocks: Int  # the word the blocks begin at, behind the products
    var wide: Int
    var residual: Int
    var answer: Int
    var residuals: Int  # the kept differences, a slot a row
    var answers: Int
    var counts: Int

    def __init__(out self, mut col: StiffColumn[Self.DEVICE], ask: CoupledAsk) raises:
        self.members = ask.members
        self.unknowns = ask.unknowns()
        self.apart = ask.reads
        self.fields = ask.fields()
        self.split = ask.people[0].reads
        self.acceleration = ask.acceleration
        self.history = ask.history
        self.limit = ask.filter_limit
        self.runs = max(dot_runs(self.split), dot_runs(self.unknowns - self.split))
        self.blocks = self.members * self.fields * (2 * self.history + 2) * self.runs
        self.wide = col.rent_wide(self.blocks + self.members * BLOCK)
        var words = self.members * self.apart
        self.residual = col.rent(words)
        self.answer = col.rent(words)
        self.residuals = col.rent(words * max(self.history, 1))
        self.answers = col.rent(words * max(self.history, 1))
        self.counts = col.rent(dot_runs(self.members))

    def _kept(self, round: Int) -> Int:
        return min(round, self.history)

    def judged(self, mut col: StiffColumn[Self.DEVICE], round: Int, given: Int, made: Int, flags: Int, rtol: Float32, atol: Float32,
               relaxation: Float32) raises -> Bool:
        """Whether every member has settled, `made` being H(given) of pass `round`; an open one's next iterate is prepared."""
        var size = self.members * self.apart
        var kept = self._kept(round)
        var slot = (round - 1) % self.history if kept > 0 else 0
        col.cells[Differences](self.members * self.unknowns, 4, StiffArgs(n=self.unknowns, i0=self.apart, i1=1 if kept > 0 else 0),
                               StiffWords(a=self.residual, b=self.answer, c=self.residuals + 4 * slot * size, d=self.answers + 4 * slot * size, e=given, f=made))
        col.cells[DotPart](self.members * self.fields * (2 * kept + 2) * self.runs, 32 * min(DOT_RUN, self.unknowns),
                           StiffArgs(n=self.runs, i0=self.apart, i1=kept, i2=slot, i3=self.split, i4=self.unknowns, i5=self.fields, i6=size),
                           StiffWords(a=self.residuals, b=self.residual, c=self.answer, w=self.wide))
        col.cells[Settle](self.members, 256 + 32 * self.fields * ((2 * kept + 2) * self.runs + kept * kept),
                          StiffArgs(n=self.runs, i0=kept, i1=slot, i2=self.fields, i3=self.blocks, i4=round, i5=self.acceleration, s0=rtol, s1=atol,
                                    s2=relaxation, s3=self.limit),
                          StiffWords(a=flags, w=self.wide))
        var parts = dot_runs(self.members)
        col.cells[OpenCounted](parts, DOT_RUN, StiffArgs(n=self.members), StiffWords(a=self.counts, b=flags))
        var found = col.home(self.counts, parts)
        for k in range(parts):  # small-loop(a count a thousand members)
            if found[k] != Float32(0):
                return False
        return True

    def moved(self, mut col: StiffColumn[Self.DEVICE], round: Int, given: Int, flags: Int) raises:
        """The open members' next iterates, over `given`."""
        col.cells[NextIterate](self.members * self.unknowns, 16,
                               StiffArgs(n=self.unknowns, i0=self.apart, i1=self._kept(round), i2=self.members * self.apart, i3=self.blocks),
                               StiffWords(a=given, b=self.answer, c=self.answers, d=self.residual, e=flags, w=self.wide))
