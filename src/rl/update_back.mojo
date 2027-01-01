# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF observe FOR AN AGENT THAT LEARNS FROM ITS ROLLOUT (A2C, PPO): back through every update the rollout paid for, to the record before it and
to the rollout. The updates are made as rl/agent.mojo makes them, each with the weights and the moments before it and its gradients kept
(`AgentRun.keeps`); then, the last first, each is three to seven launches of rl/update_back_cells.mojo:
    the optimizer's step transposed, and the bound of the norm;
    the batch evaluated at the weights it had, forward, back and both along the direction that leaves, by which the gradients in the weights before it, in the
    rollout's observations, actions, advantages and returns and in the first log-probabilities and values are gathered;
    the advantages' spread transposed.
Behind the first update the advantages are taken back to the rewards and the values (rl/value_cells.mojo RC_GAE_BACK), and these through the network as it
was. Which samples a batch has, an action's number, where an episode ended, and how many updates target_kl let through do not move; neither do the settings.

WHAT IT HOLDS: 4 numbers a weight for every update, and twice the words of a batch's evaluations. The host reads what observe reads. No state."""
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from optimize.word_given import WordGiven
from rl.admit import RL_MOST
from rl.agent import AgentRun, AgentWork, RlAgent, RlRollout, RlToldPlaces, rl_kept_words, rl_rows_told
from rl.agent_ask import RlTellBar
from rl.update_back_cells import LB_PRICE
from rl.words import (
    AK_A2C, AK_PPO, EH_NA, EH_NO, F_LEN, F_SCQ, F_T, OP_ADAM, OP_RMSPROP, OP_RMSPROP_TF, OP_SGD, RC_ADDED, RC_BACK_APPRAISE, RC_BACK_DOTS,
    RC_BACK_FACTOR, RC_BACK_SAMPLE, RC_BACK_SPREAD, RC_BACK_STEP, RC_BACK_TURN, RC_BACK_UNSPREAD, RC_BACK_WEIGHTS, RC_COPY, RC_FOLD, RC_GAE_BACK,
    RC_WEIGHTS, RH_BASE, RH_LOSS, RH_MAXNORM, RH_NEPOCHS, RH_NORMAL, RH_OPT, rl_runs,
)


struct BackPlaces(ImplicitlyCopyable, Movable):
    """Where the gradients stand in the column, from word `at` on. What begins at 0 lies together, from `zeros` to `bar`."""

    var keeps: Int
    var second: Int        # the samples' tangents
    var lay: Int           # the places as the launches read them
    var zeros: Int
    var counted: Int
    var advantage: Int
    var returned: Int
    var old: Int
    var value: Int
    var seen: Int
    var action: Int
    var last: Int
    var after: Int
    var direction: Int
    var price: Int         # the gradient in the loss, and a 0
    var earned: Int
    var of_value: Int
    var of_last: Int
    var factor: Int
    var sums: Int
    var bar: Int
    var end: Int

    def __init__(out self, a: RlAgent, s: AgentWork, at: Int, count: Int, updates: Int):
        var no = a.env.whole(EH_NO)
        var weights = a.pi.weights
        self.keeps = at
        self.second = self.keeps + updates * rl_kept_words(weights)
        self.lay = self.second + s.batch * a.words()
        self.zeros = self.lay + 13
        self.counted = self.zeros
        self.advantage = self.counted + s.batch
        self.returned = self.advantage + count
        self.old = self.returned + count
        self.value = self.old + count
        self.seen = self.value + count
        self.action = self.seen + count * no
        self.last = self.action + count * a.env.whole(EH_NA)
        self.after = self.last + s.n
        self.direction = self.after + s.n * no
        self.price = self.direction + weights
        self.earned = self.price + 2
        self.of_value = self.earned + count
        self.of_last = self.of_value + count
        self.factor = self.of_last + s.n
        self.sums = self.factor + 2
        self.bar = self.sums + 2
        self.end = self.bar + s.total

    def words(self, table: Int, layers: Int) -> List[UInt64]:
        """The places in the order of rl/update_back_cells.mojo LB_*."""
        return [UInt64(self.counted), UInt64(self.advantage), UInt64(self.returned), UInt64(self.old), UInt64(self.value), UInt64(self.seen),
                UInt64(self.action), UInt64(self.last), UInt64(self.after), UInt64(self.direction), UInt64(self.price), UInt64(table), UInt64(layers)]


def _stepped_back[C: WordColumn](mut run: AgentRun[C], p: BackPlaces, k: Int) raises:
    """Update k's step: the gradients in what stood after it into those in what stood before, and the direction it leaves."""
    var weights = run.a.pi.weights
    var wide = rl_kept_words(weights)
    var place = p.keeps + k * wide
    var moments = place + wide + weights if k + 1 < len(run.history) else F_LEN + run.a.at.moments_pi
    var of_weights = p.bar + run.a.at.pi + len(run.a.pi.plan)
    var gradients = place + 3 * weights
    var q = QuadArgs(of_weights, p.bar + run.a.at.moments_pi, weights, moments, gradients, place + 4 * weights, p.direction, run.history[k].rate,
                     run.history[k].root)
    var which = run.a.whole(RH_OPT)
    if which == OP_ADAM:
        run.c.run[RC_BACK_STEP, OP_ADAM](weights, 0, 0, 40, q)
    elif which == OP_RMSPROP:
        run.c.run[RC_BACK_STEP, OP_RMSPROP](weights, 0, 0, 30, q)
    elif which == OP_RMSPROP_TF:
        run.c.run[RC_BACK_STEP, OP_RMSPROP_TF](weights, 0, 0, 30, q)
    else:
        run.c.run[RC_BACK_STEP, OP_SGD](weights, 0, 0, 3, q)
    if run.a.numbers[RH_MAXNORM] > 0.0:
        var runs = rl_runs(weights)
        run.c.run[RC_BACK_DOTS](runs, 0, 0, 2 * (weights // runs), QuadArgs(p.direction, weights, gradients, run.s.room, runs))
        run.c.run[RC_BACK_FACTOR](1, 0, 0, 2 * runs + 8, QuadArgs(run.s.room, runs, p.factor))
        run.c.run[RC_BACK_TURN](weights, 0, 0, 3, QuadArgs(p.direction, gradients, p.factor))


def _sampled_back[C: WordColumn](mut run: AgentRun[C], p: BackPlaces, k: Int) raises:
    """Update k's batch at the weights it had, along the direction, and what it gathers."""
    var weights = run.a.pi.weights
    var at = F_LEN + run.a.at.pi + len(run.a.pi.plan)
    var q = run.history[k].q
    var count = q.i1
    run.c.run[RC_COPY](weights, 0, 0, 1, QuadArgs(at, p.keeps + k * rl_kept_words(weights)))
    run.spread(q)
    q.i8 = p.lay
    q.i9 = p.sums
    var work = 9 * run.a.pi.work + 300
    if run.a.kind() == AK_PPO:
        run.c.run[RC_BACK_SAMPLE, AK_PPO](count, run.a.own(), 0, work, q)
    else:
        run.c.run[RC_BACK_SAMPLE, AK_A2C](count, run.a.own(), 0, work, q)
    run.c.run[RC_BACK_WEIGHTS](weights, 0, 0, 4 * count + 20, QuadArgs(run.s.layers_pi, run.a.pi.count(), count, run.a.pi.slots,
                                                                      p.bar + run.a.at.pi + len(run.a.pi.plan)))
    if run.a.whole(RH_NORMAL) == 1 and count > 1:
        run.c.run[RC_BACK_SPREAD](q.i5, 0, 0, 60 * count // q.i5, q)
        run.c.run[RC_FOLD](2, 0, 0, q.i5, QuadArgs(q.i4, q.i5, p.sums))
    run.c.run[RC_BACK_UNSPREAD](count, 0, 0, 80, q)
    run._ticked(10)


def _begun_back[C: WordColumn](mut run: AgentRun[C], p: BackPlaces, told: RlToldPlaces, ends: Bool) raises:
    """The advantages and the returns back to the rewards and the values, and these and the first log-probabilities through the network as it was."""
    var weights = run.a.pi.weights
    var n = run.s.n
    run.c.run[RC_GAE_BACK](n, 0, 0, 12 * (told.count // n), QuadArgs(p.advantage, p.returned, told.ends if ends else 0, p.earned, p.of_value, p.of_last))
    if run.a.whole(RH_BASE) == 1:  # (without the baseline no value is in them)
        run.c.run[RC_ADDED](told.count, 0, 0, 1, QuadArgs(p.value, p.of_value))
        run.c.run[RC_ADDED](n, 0, 0, 1, QuadArgs(p.last, p.of_last))
    var units = told.count + n
    var of_weights = p.bar + run.a.at.pi + len(run.a.pi.plan)
    for first in range(0, units, run.s.batch):  # driver-loop: over the blocks of evaluations the samples' words hold
        var count = min(run.s.batch, units - first)
        run.c.run[RC_BACK_APPRAISE](count, run.a.own(), 0, 3 * run.a.pi.work + 100, QuadArgs(first, told.count, told.after, i8=p.lay))
        run.c.run[RC_WEIGHTS](weights, 0, 0, 2 * count + 20, QuadArgs(run.s.layers_pi, run.a.pi.count(), count, run.a.pi.slots, p.direction))
        run.c.run[RC_ADDED](weights, 0, 0, 1, QuadArgs(of_weights, p.direction))
        run._ticked(3)


def rl_rollout_bar_on[C: WordColumn](var a: RlAgent, state: WordGiven, g: RlRollout, bar: WordGiven, total: Int, to: RlTellBar, where: String) raises:
    """Of the gradient `bar` in the record of `total` numbers that observe answers for the rollout g those in the record given and in the rollout."""
    var no = a.env.whole(EH_NO)
    var na = a.env.whole(EH_NA)
    var told = RlToldPlaces(a, g)
    var s = AgentWork(a, g.n, told.count, told.batch, total)
    told = told.placed(s.end)
    var updates = (told.count + told.batch - 1) // told.batch * (a.whole(RH_NEPOCHS) if a.kind() == AK_PPO else 1)
    var p = BackPlaces(a, s, told.end, told.count, updates)
    if p.end > RL_MOST:
        raise Error("ValueError: " + where + ": the gradient keeps the weights and the moments before each of " + String(updates) + " updates, and with them "
                    + "holds " + String(p.end) + " numbers, more than 2147483647: take fewer epochs or larger batches")
    s.end = p.end
    var ends = g.ends.address != 0
    var run = AgentRun[C](a^, s, 0, where, False)
    run.load(state, total)
    run.c.put(F_SCQ, [UInt64(p.second)])
    run.c.put(F_T, [UInt64(g.steps)])
    rl_rows_told[C](run, g, told)
    run.keeps = p.keeps
    run.rolled(g.steps)
    run.c.run[RC_COPY](p.bar - p.zeros, 0, 0, 1, QuadArgs(p.zeros))
    run.c.load(p.bar, bar.address, total, False, bar.there)
    run.c.put(p.lay, p.words(run.s.layers_pi, run.a.pi.count()))
    run.c.run[RC_COPY](1, 0, 0, 1, QuadArgs(p.price, p.bar + RH_LOSS))
    for behind in range(len(run.history)):  # driver-loop: over the updates, the last first, each from the gradients the one behind it left
        var k = len(run.history) - 1 - behind
        if run.history[k].applied:
            _stepped_back[C](run, p, k)
        _sampled_back[C](run, p, k)
        if behind == 0:  # (the loss the record holds is the last batch's)
            run.c.put(p.lay + LB_PRICE, [UInt64(p.price + 1)])
    _begun_back[C](run, p, told, ends)
    # (the loss before is forgotten, and a plan's words are 0 in a record)
    run.c.run[RC_COPY](1, 0, 0, 1, QuadArgs(p.bar + RH_LOSS))
    run.c.run[RC_COPY](len(run.a.pi.plan), 0, 0, 1, QuadArgs(p.bar + run.a.at.pi))
    run.c.give(p.bar, total, to.in_state.address, False, to.in_state.there)
    run.c.give(p.seen, told.count * no, to.in_seen.address, False, to.in_seen.there)
    run.c.give(p.action, told.count * na, to.in_actions.address, False, to.in_actions.there)
    run.c.give(p.earned, told.count, to.in_rewards.address, False, to.in_rewards.there)
    run.c.give(p.after, g.n * no, to.in_next.address, False, to.in_next.there)
    run.c.finish()
