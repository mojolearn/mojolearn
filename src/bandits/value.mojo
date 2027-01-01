# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE VALUE OF A POLICY FROM LOGGED ROUNDS, THE REGRET OF CHOICES, AND THEIR GRADIENTS, by the launches of bandits/value_cells.mojo on the column the
library runs on. The arrays are read where they lie and the answers stay there; the host reads the counts of what is out of range. No state."""
from core.d64_words import dw
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from optimize.word_given import WordGiven, WordIds
from bandits.check import bd_check_on, bd_check_room
from bandits.words import (
    BC_BEFORE, BC_ERROR, BC_FOLD, BC_GAP, BC_GAP_BACK, BC_GAP_PART, BC_PAIRS, BC_RESIDUAL, BC_RUNNING, BC_RUNSUM, BC_TERM, BC_TERM_BACK, BC_VALUE, F_ARM,
    F_K, F_LEN, F_N, F_P0, F_PROP, F_REW, OPE_DM, OPE_DR, OPE_IPS, OPE_SNIPS, bd_runs,
)


struct BdLogged(Movable):
    """The rounds another policy chose in, and the policy they are to value (module value_cells' letters)."""

    var n: Int
    var k: Int
    var estimator: Int
    var clip: Float64
    var rewards: WordGiven
    var arms: WordGiven
    var table: WordGiven
    var chances: WordGiven     # (address 0: none, for the direct method)
    var model: WordGiven       # (address 0: none, for the weighting alone)

    def __init__(out self, n: Int, k: Int, estimator: Int, clip: Float64):
        self.n = n
        self.k = k
        self.estimator = estimator
        self.clip = clip
        self.rewards = WordGiven()
        self.arms = WordGiven()
        self.table = WordGiven()
        self.chances = WordGiven()
        self.model = WordGiven()


struct _Spots(ImplicitlyCopyable, Movable):
    var pi: Int
    var model: Int
    var arms: Int
    var rewards: Int
    var chances: Int
    var pairs: Int
    var parts: Int       # two sums a run, then the checks' counts take their place before them
    var sums: Int        # sum y, sum c
    var value: Int
    var end: Int

    def __init__(out self, g: BdLogged):
        var cells = g.n * g.k
        self.pi = F_LEN
        self.model = self.pi + cells
        self.arms = self.model + (cells if g.model.address != 0 else 0)
        self.rewards = self.arms + g.n
        self.chances = self.rewards + g.n
        self.pairs = self.chances + g.n
        self.parts = self.pairs + 2 * g.n
        self.sums = self.parts + bd_check_room(g.n)
        self.value = self.sums + 2
        self.end = self.value + 1


def _loaded_on[C: WordColumn](mut c: C, mut ids: WordIds, g: BdLogged, s: _Spots, where: String) raises:
    """The frame and the arrays, checked, and V from them."""
    var words = List[UInt64](length=F_LEN, fill=UInt64(0))
    words[F_K] = UInt64(g.k)
    words[F_N] = UInt64(g.n)
    words[F_ARM] = UInt64(s.arms)
    words[F_REW] = UInt64(s.rewards)
    words[F_PROP] = UInt64(s.chances if g.chances.address != 0 else 0)
    words[F_P0] = dw(g.clip)
    c.put(0, words^)
    c.load(s.pi, g.table.address, g.n * g.k, False, g.table.there)
    c.load(s.model, g.model.address, g.n * g.k, False, g.model.there)
    c.load(s.rewards, g.rewards.address, g.n, False, g.rewards.there)
    c.load(s.chances, g.chances.address, g.n, False, g.chances.there)
    ids.load[C](c, s.arms, g.arms, g.n)
    bd_check_on[C](c, g.n, g.k, s.parts, False, where)
    var a = QuadArgs(s.pi, s.model, s.pairs)
    var work = 4 * g.k + 12
    if g.estimator == OPE_IPS:
        c.run[BC_TERM, OPE_IPS](g.n, 0, 0, 12, a)
    elif g.estimator == OPE_SNIPS:
        c.run[BC_TERM, OPE_SNIPS](g.n, 0, 0, 12, a)
    elif g.estimator == OPE_DM:
        c.run[BC_TERM, OPE_DM](g.n, 0, 0, work, a)
    else:
        c.run[BC_TERM, OPE_DR](g.n, 0, 0, work, a)
    var runs = bd_runs(g.n)
    c.run[BC_PAIRS](runs, 0, 0, 2 * (g.n // runs), QuadArgs(s.pairs, s.parts, runs))
    c.run[BC_FOLD](2, 0, 0, runs, QuadArgs(s.sums, s.parts, runs))
    c.run[BC_VALUE](1, 0, 0, 1, QuadArgs(s.sums, s.value))


def bd_value_on[C: WordColumn](g: BdLogged, value: WordGiven, error: WordGiven, where: String) raises:
    """V and its standard error."""
    var s = _Spots(g)
    var runs = bd_runs(g.n)
    var square = s.end
    var spread = square + 1
    var c = C(spread + 1, 1)
    var ids = WordIds()
    _loaded_on[C](c, ids, g, s, where)
    c.run[BC_RESIDUAL](runs, 0, 0, 4 * (g.n // runs), QuadArgs(s.pairs, s.parts, s.value))
    c.run[BC_FOLD](1, 0, 0, runs, QuadArgs(square, s.parts, runs))
    c.run[BC_ERROR](1, 0, 0, 4, QuadArgs(square, s.sums + 1, spread))
    c.give(s.value, 1, value.address, False, value.there)
    c.give(spread, 1, error.address, False, error.there)
    c.finish()
    _ = ids.held()  # read by the launches the waits ended


def bd_value_bar_on[C: WordColumn](g: BdLogged, bar: WordGiven, in_rewards: WordGiven, in_chances: WordGiven, in_table: WordGiven, in_model: WordGiven,
                                   where: String) raises:
    """Of the gradient `bar` in V those in the rewards, the propensities, the policy's probabilities and the model's rewards (address 0: not given)."""
    var s = _Spots(g)
    var cells = g.n * g.k
    var at = s.end
    var of_rewards = at + 1
    var of_chances = of_rewards + g.n
    var of_table = of_chances + g.n
    var of_model = of_table + cells
    var c = C(of_model + cells, 1)
    var ids = WordIds()
    _loaded_on[C](c, ids, g, s, where)
    c.load(at, bar.address, 1, False, bar.there)
    var a = QuadArgs(s.pi, s.model, 0, at, s.value, s.sums + 1, of_rewards, of_chances, of_table, of_model)
    var work = 4 * g.k + 20
    if g.estimator == OPE_IPS:
        c.run[BC_TERM_BACK, OPE_IPS](g.n, 0, 0, work, a)
    elif g.estimator == OPE_SNIPS:
        c.run[BC_TERM_BACK, OPE_SNIPS](g.n, 0, 0, work, a)
    elif g.estimator == OPE_DM:
        c.run[BC_TERM_BACK, OPE_DM](g.n, 0, 0, work, a)
    else:
        c.run[BC_TERM_BACK, OPE_DR](g.n, 0, 0, work, a)
    c.give(of_rewards, g.n, in_rewards.address, False, in_rewards.there)
    c.give(of_chances, g.n, in_chances.address, False, in_chances.there)
    c.give(of_table, cells, in_table.address, False, in_table.there)
    c.give(of_model, cells, in_model.address, False, in_model.there)
    c.finish()
    _ = ids.held()  # read by the launches the waits ended


# ---------------------------------------------------------------- regret


def _running_on[C: WordColumn](mut c: C, n: Int, src: Int, parts: Int, dst: Int, back: Bool) raises:
    """The running sums of n numbers, from the first one or (`back`) from the last; `parts`: two words a run."""
    var runs = bd_runs(n)
    var a = QuadArgs(src, parts, parts + runs, 1 if back else 0, dst)
    c.run[BC_RUNSUM](runs, 0, 0, n // runs, a)
    c.run[BC_BEFORE](runs, 0, 0, runs, a)
    c.run[BC_RUNNING](runs, 0, 0, n // runs, a)


def bd_regret_on[C: WordColumn](n: Int, k: Int, each: Bool, means: WordGiven, arms: WordGiven, bar: WordGiven, to: WordGiven, where: String) raises:
    """The cumulative regret of n rounds, or (`bar` given) of the gradient `bar` in it that in the means: k of them, or (`each`) k a round."""
    var given = n * k if each else k
    var runs = bd_runs(n)
    var taken = F_LEN + given
    var first = taken + n
    var second = first + n
    var parts = second + n
    var answer = parts + max(bd_check_room(n), k * runs)
    var c = C(answer + given, 1)
    var words = List[UInt64](length=F_LEN, fill=UInt64(0))
    words[F_K] = UInt64(k)
    words[F_N] = UInt64(n)
    words[F_ARM] = UInt64(taken)
    c.put(0, words^)
    c.load(F_LEN, means.address, given, False, means.there)
    var ids = WordIds()
    ids.load[C](c, taken, arms, n)
    bd_check_on[C](c, n, k, parts, False, where)
    if bar.address == 0:
        c.run[BC_GAP](n, 0, 0, 2 * k, QuadArgs(F_LEN, first, 1 if each else 0))
        _running_on[C](c, n, first, parts, second, False)
        c.give(second, n, to.address, False, to.there)
    else:
        c.load(first, bar.address, n, False, bar.there)
        _running_on[C](c, n, first, parts, second, True)
        if each:
            c.run[BC_GAP_BACK](given, 0, 0, 2 * k, QuadArgs(F_LEN, second, answer))
        else:
            c.run[BC_GAP_PART](runs, 0, 0, 2 * (n // runs) + 2 * k, QuadArgs(F_LEN, second, parts, runs))
            c.run[BC_FOLD](k, 0, 0, runs, QuadArgs(answer, parts, runs))
        c.give(answer, given, to.address, False, to.there)
    c.finish()
    _ = ids.held()  # read by the launches the waits ended
