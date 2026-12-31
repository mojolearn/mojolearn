# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MANY SEARCHES IN ONE LAUNCH: the rounds of the library's bounded L-BFGS-B (optimize/min_body.mojo) over a column of bayesopt, for the numbers of a
process (bayesopt/fit.mojo) and for the points of an acquisition function (bayesopt/acquire.mojo).

A ROUND is one launch of every search, each of which goes on from its last saved iteration to the first point it has no answer for; one download,
the info rows (MI_LEN numbers a search); and one evaluation of all the points that are asked, by the caller's launches, which read each point in
its tape and write the answer there (usermodel/asked.mojo). Neither a point nor a gradient comes to the host.

The searches and what they hold are float32, as every search of the library is; the values and gradients they are answered are float64 numbers
rounded once. Serial is the rounds' own order; the searches are side by side. State: none."""
from core.d64_words import D64
from core.device_lent import lent_home_counted
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.min_body import opt_min_scratch
from optimize.quad_words import QuadArgs
from optimize.usermodel_objective import MIN_STATUS_ASKED, MIN_STATUS_DIVERGED, OBJ_ASKED
from optimize.words import (
    MF_FTOL, MF_GTOL, MF_LEN, MI_FUN, MI_LEN, MI_STATUS, MIN_LBFGS, MW_BATCH, MW_BOUNDED, MW_LEN, MW_M, MW_MAXCOR, MW_MAXFEV, MW_MAXITER, MW_MAXLS,
    MW_METHOD, MW_N, MW_OBJECTIVE, MW_SA, MW_SB, MW_SX0,
)
from usermodel.asked import ask_state_words, ask_tape_begin, ask_tape_words
from optimize.word_column import WordColumn
from bayesopt.words import BC_DESCEND

comptime _MAXCOR = 10
comptime _MAXLS = 20
comptime _MAXFUN = 15000
comptime _MOST_ROUNDS = 1 << 22


@always_inline
def bo_came_home() raises:
    """One array of a column's words brought to the host for the driver to decide by: a session's record says so (core/device_lent.mojo
    `lent_home_counted`: one atomic add beside a download and its wait). Nothing on the host column."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        lent_home_counted()


trait BoAnswers:
    def evaluate[C: WordColumn](mut self, mut c: C, a: QuadArgs) raises:
        """Answers every search that asks: a's words are `BoSearch.places`."""
        ...


struct BoSearch(Copyable, Movable):
    """`count` searches over n variables: where their words lie among a column's float32 ones."""

    var n: Int
    var count: Int
    var tape_words: Int
    var state_words: Int
    var starts: Int
    var tapes: Int
    var states: Int
    var x: Int
    var slopes: Int
    var info: Int
    var bounds: Int
    var settings: Int
    var words: Int

    def __init__(out self, n: Int, count: Int):
        self.n = n
        self.count = count
        self.tape_words = ask_tape_words(n, 1 + n, _MAXLS)
        self.state_words = ask_state_words(n, 2 * n + 2 * _MAXCOR * n + _MAXCOR)
        self.starts = 0
        self.tapes = count * n
        self.states = self.tapes + count * self.tape_words
        self.x = self.states + count * self.state_words
        self.slopes = self.x + count * n
        self.info = self.slopes + count * n
        self.bounds = self.info + count * MI_LEN
        self.settings = self.bounds + 2 * n
        self.words = self.settings + MF_LEN

    def places(self) -> QuadArgs:
        """The tapes, the words of one, the states, the words of one, the variables."""
        return QuadArgs(self.tapes, self.tape_words, self.states, self.state_words, self.n)

    def run[C: WordColumn, E: BoAnswers](self, mut c: C, mut e: E, var bounds: List[Float32], maxiter: Int, gtol: Float32, ftol: Float32,
                                       where: String) raises -> List[Float32]:
        """Every search to its end from the starts that stand at `starts`; the info rows. `bounds`: n lower ones, then n upper ones."""
        var first = ask_tape_begin(self.n, 1, 1 + self.n, _MAXLS)
        var tapes = List[Float32](capacity=self.count * self.tape_words)
        for _ in range(self.count):  # small-loop(the searches: their tapes' first words)
            tapes.extend(first.copy())
        c.put_singles(self.tapes, tapes^)
        c.put_singles(self.states, List[Float32](length=self.count * self.state_words, fill=Float32(0)))
        c.put_singles(self.bounds, bounds^)
        var settings = List[Float32](length=MF_LEN, fill=Float32(0))
        settings[MF_GTOL] = gtol
        settings[MF_FTOL] = ftol
        c.put_singles(self.settings, settings^)
        var integers = List[Int32](length=MW_LEN, fill=Int32(0))
        integers[MW_N] = Int32(self.n)
        integers[MW_M] = Int32(1)
        integers[MW_BATCH] = Int32(self.count)
        integers[MW_METHOD] = Int32(MIN_LBFGS)
        integers[MW_OBJECTIVE] = Int32(OBJ_ASKED)
        integers[MW_MAXITER] = Int32(maxiter)
        integers[MW_MAXFEV] = Int32(_MAXFUN)
        integers[MW_MAXCOR] = Int32(_MAXCOR)
        integers[MW_MAXLS] = Int32(_MAXLS)
        integers[MW_SX0] = Int32(self.n)
        integers[MW_SA] = Int32(self.tape_words)
        integers[MW_SB] = Int32(self.state_words)
        integers[MW_BOUNDED] = Int32(1)
        c.put_integers(integers^)
        var descend = QuadArgs(self.starts, self.tapes, self.states, self.x, self.slopes, self.info, self.bounds, self.settings)
        var scratch = opt_min_scratch(self.n, 1, _MAXCOR, 0, True)
        for _ in range(_MOST_ROUNDS):  # driver-loop: over the rounds (one an evaluation the longest search asks)
            c.run[BC_DESCEND](self.count, 0, scratch, 64 * _MAXCOR * self.n, descend)
            bo_came_home()
            var info = c.take_singles(self.info, self.count * MI_LEN)
            var pending = False
            for r in range(self.count):  # small-loop(the searches: their info rows)
                var status = Int(info[r * MI_LEN + MI_STATUS])
                if status == MIN_STATUS_DIVERGED:
                    raise Error("RuntimeError: " + where + ": search " + String(r) + " asked another point than its earlier run did")
                pending = pending or status == MIN_STATUS_ASKED
            if not pending:
                return info^
            e.evaluate(c, self.places())
        raise Error("RuntimeError: " + where + ": the searches did not end")


def bo_best(info: List[Float32], first: Int, count: Int) -> Int:
    """The search of `count` from `first` on whose value is least, the first of equal ones; -1 where none ended at a number."""
    var found = -1
    for r in range(first, first + count):  # small-loop(the searches)
        var v = info[r * MI_LEN + MI_FUN]
        if v - v != Float32(0):  # (an infinity, or no number)
            continue
        if found < 0 or v < info[found * MI_LEN + MI_FUN]:
            found = r
    return found
