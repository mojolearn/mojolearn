# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RETURNS, ADVANTAGES, TARGETS, PPO'S CLIPPED LOSS AND A SOFT UPDATE, AND THEIR GRADIENTS, by the launches of rl/value_cells.mojo: an environment or a
sample a thread. The arrays are read where they lie and the answers stay there; the host reads nothing. No state."""
from core.d64_words import dw
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from optimize.word_given import WordGiven
from rl.mdp import rl_room, rl_sum_on
from rl.words import (
    F_A, F_BATCH, F_CLIP, F_GAMMA, F_LAMBDA, F_LEN, F_N, F_T, F_TAU, RC_CLIPPED, RC_CLIPPED_BACK, RC_GAE, RC_GAE_BACK, RC_POLYAK, RC_TARGET,
    RC_TARGET_BACK,
)


struct RlSteps(Movable):
    """A trajectory of `steps` steps of n environments, (steps, n) numbers a part (address 0: not given)."""

    var steps: Int
    var n: Int
    var gamma: Float64
    var lam: Float64
    var plain: Bool          # the discounted rewards alone
    var rewards: WordGiven
    var values: WordGiven
    var ends: WordGiven
    var last: WordGiven

    def __init__(out self, steps: Int, n: Int, gamma: Float64, lam: Float64, plain: Bool):
        self.steps = steps
        self.n = n
        self.gamma = gamma
        self.lam = lam
        self.plain = plain
        self.rewards = WordGiven()
        self.values = WordGiven()
        self.ends = WordGiven()
        self.last = WordGiven()

    def count(self) -> Int:
        return self.steps * self.n

    def frame(self) -> List[UInt64]:
        var words = List[UInt64](length=F_LEN, fill=UInt64(0))
        words[F_T] = UInt64(self.steps)
        words[F_N] = UInt64(self.n)
        words[F_GAMMA] = dw(self.gamma)
        words[F_LAMBDA] = dw(self.lam)
        return words^


def rl_returns_on[C: WordColumn](g: RlSteps, advantages: WordGiven, returns: WordGiven) raises:
    var count = g.count()
    var at = F_LEN
    var c = C(at + 5 * count + g.n, 1)
    c.put(0, g.frame())
    c.load(at, g.rewards.address, count, False, g.rewards.there)
    c.load(at + count, g.values.address, count, False, g.values.there)
    c.load(at + 2 * count, g.ends.address, count, False, g.ends.there)
    var last = at + 5 * count
    c.load(last, g.last.address, g.n, False, g.last.there)
    var a = QuadArgs(at, at + count, at + 2 * count if g.ends.address != 0 else 0, last if g.last.address != 0 else 0, at + 3 * count, at + 4 * count)
    if g.plain:
        c.run[RC_GAE, 1](g.n, 0, 0, 4 * g.steps, a)
    else:
        c.run[RC_GAE, 0](g.n, 0, 0, 12 * g.steps, a)
        c.give(at + 3 * count, count, advantages.address, False, advantages.there)
    c.give(at + 4 * count, count, returns.address, False, returns.there)
    c.finish()


def rl_returns_bar_on[C: WordColumn](g: RlSteps, of_advantages: WordGiven, of_returns: WordGiven, in_rewards: WordGiven, in_values: WordGiven,
                                     in_last: WordGiven) raises:
    """Of the gradients in the advantages and in the returns (address 0: not given) those in the rewards, the values and the values behind the last step."""
    var count = g.count()
    var at = F_LEN
    var c = C(at + 5 * count + g.n, 1)
    c.put(0, g.frame())
    c.load(at, of_advantages.address, count, False, of_advantages.there)
    c.load(at + count, of_returns.address, count, False, of_returns.there)
    c.load(at + 2 * count, g.ends.address, count, False, g.ends.there)
    var a = QuadArgs(at if of_advantages.address != 0 else 0, at + count if of_returns.address != 0 else 0, at + 2 * count if g.ends.address != 0 else 0,
                     at + 3 * count, at + 4 * count, at + 5 * count)
    if g.plain:
        c.run[RC_GAE_BACK, 1](g.n, 0, 0, 4 * g.steps, a)
    else:
        c.run[RC_GAE_BACK, 0](g.n, 0, 0, 10 * g.steps, a)
        c.give(at + 4 * count, count, in_values.address, False, in_values.there)
    c.give(at + 3 * count, count, in_rewards.address, False, in_rewards.there)
    c.give(at + 5 * count, g.n, in_last.address, False, in_last.there)
    c.finish()


# ---------------------------------------------------------------- a transition's target


def rl_target_on[C: WordColumn](n: Int, na: Int, gamma: Float64, rewards: WordGiven, next_q: WordGiven, ends: WordGiven, online: WordGiven, bar: WordGiven,
                                to: WordGiven, in_q: WordGiven) raises:
    """The targets of n transitions, to `to`; or (`bar` given) of the gradient in them that in the next states' values, to `in_q`."""
    var cells = n * na
    var at = F_LEN
    var q = at + n
    var end = q + cells
    var other = end + n
    var made = other + cells
    var g = made + n
    var back = g + n
    var c = C(back + cells, 1)
    var words = List[UInt64](length=F_LEN, fill=UInt64(0))
    words[F_A] = UInt64(na)
    words[F_GAMMA] = dw(gamma)
    c.put(0, words^)
    c.load(at, rewards.address, n, False, rewards.there)
    c.load(q, next_q.address, cells, False, next_q.there)
    c.load(end, ends.address, n, False, ends.there)
    c.load(other, online.address, cells, False, online.there)
    var a = QuadArgs(at, q, end if ends.address != 0 else 0, other if online.address != 0 else 0, made, g, back)
    if bar.address == 0:
        c.run[RC_TARGET](n, 0, 0, 2 * na, a)
        c.give(made, n, to.address, False, to.there)
    else:
        c.load(g, bar.address, n, False, bar.there)
        c.run[RC_TARGET_BACK](n, 0, 0, 3 * na, a)
        c.give(back, cells, in_q.address, False, in_q.there)
    c.finish()


# ---------------------------------------------------------------- PPO's clipped loss


def _clipped_begun[C: WordColumn](mut c: C, n: Int, clip: Float64, log_prob: WordGiven, old: WordGiven, advantages: WordGiven) raises:
    var words = List[UInt64](length=F_LEN, fill=UInt64(0))
    words[F_BATCH] = UInt64(n)
    words[F_CLIP] = dw(clip)
    c.put(0, words^)
    c.load(F_LEN, log_prob.address, n, False, log_prob.there)
    c.load(F_LEN + n, old.address, n, False, old.there)
    c.load(F_LEN + 2 * n, advantages.address, n, False, advantages.there)


def rl_clipped_on[C: WordColumn](n: Int, clip: Float64, log_prob: WordGiven, old: WordGiven, advantages: WordGiven, loss: WordGiven, kl: WordGiven,
                                 share: WordGiven) raises:
    var terms = F_LEN + 3 * n
    var means = terms + 3 * n
    var room = means + 3
    var c = C(room + rl_room(n, 3), 1)
    _clipped_begun[C](c, n, clip, log_prob, old, advantages)
    c.run[RC_CLIPPED](n, 0, 0, 40, QuadArgs(F_LEN, F_LEN + n, F_LEN + 2 * n, terms))
    rl_sum_on[C](c, terms, 3, n, 3, room, means, n)
    c.give(means, 1, loss.address, False, loss.there)
    c.give(means + 1, 1, kl.address, False, kl.there)
    c.give(means + 2, 1, share.address, False, share.there)
    c.finish()


def rl_clipped_bar_on[C: WordColumn](n: Int, clip: Float64, log_prob: WordGiven, old: WordGiven, advantages: WordGiven, bar: WordGiven, in_log_prob: WordGiven,
                                     in_old: WordGiven, in_advantages: WordGiven) raises:
    var g = F_LEN + 3 * n
    var first = g + 1
    var c = C(first + 3 * n, 1)
    _clipped_begun[C](c, n, clip, log_prob, old, advantages)
    c.load(g, bar.address, 1, False, bar.there)
    c.run[RC_CLIPPED_BACK](n, 0, 0, 40, QuadArgs(F_LEN, F_LEN + n, F_LEN + 2 * n, g, first, first + n, first + 2 * n))
    c.give(first, n, in_log_prob.address, False, in_log_prob.there)
    c.give(first + n, n, in_old.address, False, in_old.there)
    c.give(first + 2 * n, n, in_advantages.address, False, in_advantages.there)
    c.finish()


def rl_polyak_on[C: WordColumn](n: Int, tau: Float64, target: WordGiven, source: WordGiven, to: WordGiven) raises:
    """(1 - tau) target + tau source, number by number."""
    var c = C(F_LEN + 3 * n, 1)
    var words = List[UInt64](length=F_LEN, fill=UInt64(0))
    words[F_TAU] = dw(tau)
    c.put(0, words^)
    c.load(F_LEN, target.address, n, False, target.there)
    c.load(F_LEN + n, source.address, n, False, source.there)
    c.run[RC_POLYAK](n, 0, 0, 3, QuadArgs(F_LEN, F_LEN + n, F_LEN + 2 * n))
    c.give(F_LEN + 2 * n, n, to.address, False, to.there)
    c.finish()
