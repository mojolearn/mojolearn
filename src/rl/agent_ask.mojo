# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A DEEP AGENT ANSWERS: its actions, the episodes of an evaluation, its learned numbers; and the gradients of these and of observe. The record and the
launches are rl/agent.mojo's.

THE GRADIENTS IN A RECORD have its shape: the gradient in a learned number stands where the number does, and the words of the plans, the settings and the
counts that an operation does not read have 0. An evaluation's goes back through every step of its episodes, the environment's programs and the policy
(rl/walk_cells.mojo `rl_through`), by what the surest actions make of the learned numbers. No state outside a call."""
from core.d64_words import dneg, dw
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from optimize.word_given import WordGiven
from rl.agent import AgentRun, AgentWork, RlAgent
from rl.asked import LOOK, rl_counted_home
from rl.mdp import rl_room, rl_sum_on
from rl.words import (
    AK_A2C, AK_APG, AK_DQN, AK_PPO, AK_SAC, AK_TD3, EH_NA, EH_NO, EH_NS, ES_WORDS, F_ES, F_LEN, F_LOW, OP_RMSPROP_TF, RC_ADDED, RC_ASK_JUDGE_ACT,
    RC_ASK_JUDGE_TAKE, RC_ASK_LEFT, RC_ASK_PAID, RC_COPY, RC_DEVIATION, RC_EPISODE, RC_FOLD, RC_PREDICT, RC_PREDICT_BACK, RC_PRICES, RC_ROWS_KEPT,
    RC_SQUARES, RC_TELL_BACK, RC_THROUGH_JUDGED, RC_WEIGHTS, RH_ACTOR, RH_CAP, RH_N, RH_OPT, RH_ROWS, RH_TARGET, RH_TAU, RH_TOLD, RH_TOP, RH_UPDATES,
    RS_EVAL, RS_EVAL_ENV, agent_has_critic, rl_runs,
)


# ---------------------------------------------------------------- its weights


def rl_weights_on[C: WordColumn](var a: RlAgent, state: WordGiven, given: WordGiven, answers: Int, to: WordGiven, where: String) raises:
    """The agent's trained numbers to `to`, one behind another; or (`given` not none) the record with these in their place, in the targets too, and no moment
    of the optimizer."""
    var n_pi = a.pi.weights
    var n_q = a.q.weights if a.critics else 0
    var count = a.weights()
    var s = AgentWork(a, a.whole(RH_N), 0, 1, answers)
    var packed = s.end
    s.end += count
    var sets = given.address != 0
    var run = AgentRun[C](a^, s, 0, where, False)
    var held = answers
    if not sets:
        held = run.a.at.states if run.a.kind() == AK_SAC else run.a.at.moments_pi
    run.c.load(F_LEN, state.address, held, state.wide, state.there)
    var pi = F_LEN + run.a.at.pi + len(run.a.pi.plan)
    var q = F_LEN + run.a.at.q + len(run.a.q.plan)
    var learns_alpha = run.a.kind() == AK_SAC
    var alpha = F_LEN + run.a.at.alpha
    if not sets:
        run.c.run[RC_COPY](n_pi, 0, 0, 1, QuadArgs(packed, pi))
        run.c.run[RC_COPY](n_q, 0, 0, 1, QuadArgs(packed + n_pi, q))
        if learns_alpha:
            run.c.run[RC_COPY](1, 0, 0, 1, QuadArgs(packed + n_pi + n_q, alpha))
        run.c.give(packed, count, to.address, True, to.there)
        run.c.finish()
        return
    run.c.load(packed, given.address, count, given.wide, given.there)
    run.c.run[RC_COPY](n_pi, 0, 0, 1, QuadArgs(pi, packed))
    if run.a.twice():
        run.c.run[RC_COPY](n_pi, 0, 0, 1, QuadArgs(F_LEN + run.a.at.target_pi + len(run.a.pi.plan), packed))
    if run.a.critics:
        run.c.run[RC_COPY](n_q, 0, 0, 1, QuadArgs(q, packed + n_pi))
        run.c.run[RC_COPY](n_q, 0, 0, 1, QuadArgs(F_LEN + run.a.at.target_q + len(run.a.q.plan), packed + n_pi))
    # (the running square of TensorFlow's RMSprop begins at 1: `rl_agent_begun`)
    var square = 1 if run.a.whole(RH_OPT) == OP_RMSPROP_TF else 0
    run.c.run[RC_COPY](n_pi, 0, 0, 1, QuadArgs(F_LEN + run.a.at.moments_pi))
    run.c.run[RC_COPY](n_pi, 0, 0, 1, QuadArgs(F_LEN + run.a.at.moments_pi + n_pi, 0, square))
    run.c.run[RC_COPY](n_q, 0, 0, 1, QuadArgs(F_LEN + run.a.at.moments_q))
    run.c.run[RC_COPY](n_q, 0, 0, 1, QuadArgs(F_LEN + run.a.at.moments_q + n_q, 0, square))
    if learns_alpha:
        run.c.run[RC_COPY](1, 0, 0, 1, QuadArgs(alpha, packed + n_pi + n_q))
        run.c.run[RC_COPY](1, 0, 0, 1, QuadArgs(alpha + 1))
        run.c.run[RC_COPY](1, 0, 0, 1, QuadArgs(alpha + 2, 0, square))
    run.updates = 0
    run.actor_updates = 0
    run.give(to, False)


def rl_weights_bar_on[C: WordColumn](a: RlAgent, bar: WordGiven, total: Int, to: WordGiven) raises:
    """Of the gradient `bar` in get_parameters' numbers that in the record of `total` numbers."""
    var n_pi = a.pi.weights
    var n_q = a.q.weights if a.critics else 0
    var c = C(total + a.weights(), 1)
    c.load(total, bar.address, a.weights(), False, bar.there)
    c.run[RC_COPY](total, 0, 0, 1, QuadArgs(0))
    c.run[RC_COPY](n_pi, 0, 0, 1, QuadArgs(a.at.pi + len(a.pi.plan), total))
    c.run[RC_COPY](n_q, 0, 0, 1, QuadArgs(a.at.q + len(a.q.plan), total + n_pi))
    if a.kind() == AK_SAC:
        c.run[RC_COPY](1, 0, 0, 1, QuadArgs(a.at.alpha, total + n_pi + n_q))
    c.give(0, total, to.address, False, to.there)
    c.finish()


def rl_weights_set_bar_on[C: WordColumn](a: RlAgent, bar: WordGiven, total: Int, in_state: WordGiven, in_parameters: WordGiven) raises:
    """Of the gradient `bar` in the record set_parameters answered those in the record given and in the parameters: a parameter stands in its network and in
    the network's target; what it, the moments and the counts of the updates were before is forgotten."""
    var n_pi = a.pi.weights
    var n_q = a.q.weights if a.critics else 0
    var count = a.weights()
    var c = C(total + count, 1)
    c.load(0, bar.address, total, False, bar.there)
    c.run[RC_COPY](n_pi, 0, 0, 1, QuadArgs(total, a.at.pi + len(a.pi.plan)))
    if a.twice():
        c.run[RC_ADDED](n_pi, 0, 0, 1, QuadArgs(total, a.at.target_pi + len(a.pi.plan)))
    if a.critics:
        c.run[RC_COPY](n_q, 0, 0, 1, QuadArgs(total + n_pi, a.at.q + len(a.q.plan)))
        c.run[RC_ADDED](n_q, 0, 0, 1, QuadArgs(total + n_pi, a.at.target_q + len(a.q.plan)))
    if a.kind() == AK_SAC:
        c.run[RC_COPY](1, 0, 0, 1, QuadArgs(total + n_pi + n_q, a.at.alpha))
    c.run[RC_COPY](a.at.states - a.at.pi, 0, 0, 1, QuadArgs(a.at.pi))
    c.run[RC_COPY](1, 0, 0, 1, QuadArgs(RH_UPDATES))
    c.run[RC_COPY](1, 0, 0, 1, QuadArgs(RH_ACTOR))
    c.give(0, total, in_state.address, False, in_state.there)
    c.give(total, count, in_parameters.address, False, in_parameters.there)
    c.finish()


# ---------------------------------------------------------------- transitions it is told


struct RlTellBar(ImplicitlyCopyable, Movable):
    """Where the gradients of observe in its arguments go."""

    var in_state: WordGiven
    var in_seen: WordGiven
    var in_actions: WordGiven
    var in_rewards: WordGiven
    var in_next: WordGiven

    def __init__(out self, in_state: WordGiven, in_seen: WordGiven, in_actions: WordGiven, in_rewards: WordGiven, in_next: WordGiven):
        self.in_state = in_state
        self.in_seen = in_seen
        self.in_actions = in_actions
        self.in_rewards = in_rewards
        self.in_next = in_next


def rl_told_bar_on[C: WordColumn](var a: RlAgent, count: Int, bar: WordGiven, answers: Int, g: RlTellBar, where: String) raises:
    """Of the gradient `bar` in the record observe answered an agent of a ring, for `count` transitions, those in the record before and in what it was told.
    A row that a transition took the place of counts no more, and a target network that moved with them shares its gradient with its network."""
    var no = a.env.whole(EH_NO)
    var na = a.env.whole(EH_NA)
    var before = a.whole(RH_TOLD)
    var old = a.whole(RH_ROWS)
    var target = a.whole(RH_TARGET)
    var moves = a.kind() == AK_DQN and (before + count) // target != before // target
    var s = AgentWork(a, a.whole(RH_N), 0, 1, answers)
    var bounds = s.end
    var seen = bounds + 2 * na
    var actions = seen + count * no
    var rewards = actions + count * na
    var after = rewards + count
    var tops = after + count * no
    var tau = tops + count
    var room = tau + 2
    s.end = room + rl_room(count)
    var run = AgentRun[C](a^, s, 0, where, False)
    # (the gradient stands where the record would, so the bounds stand apart)
    run.c.put(bounds, run.a.env.bounds())
    run.c.put(F_LOW, [UInt64(bounds), UInt64(bounds + na)])
    run.c.load(F_LEN, bar.address, answers, False, bar.there)
    var scaled = 1 if agent_has_critic(run.a.kind()) else 0
    run.c.run[RC_TELL_BACK](count, 0, 0, 2 * (no + na) + 8, QuadArgs(seen, actions, rewards, tops, after, before, 0, scaled))
    run.c.run[RC_ROWS_KEPT](old, 0, 0, run.a.row(), QuadArgs(before, count))
    if run.a.prior():
        # (a new transition's priority is the largest one given so far, a number of the record)
        rl_sum_on[C](run.c, tops, 1, count, 1, room, tau + 1)
        run.c.run[RC_ADDED](1, 0, 0, 1, QuadArgs(F_LEN + RH_TOP, tau + 1))
    if moves:
        var pi = F_LEN + len(run.a.pi.plan)
        run.c.put(tau, List[UInt64](length=1, fill=dw(run.a.numbers[RH_TAU])))
        run.c.run[RC_ADDED](run.a.pi.weights, 0, 0, 2, QuadArgs(pi + run.a.at.pi, pi + run.a.at.target_pi, tau))
        run.c.put(tau + 1, List[UInt64](length=1, fill=dneg(dw(run.a.numbers[RH_TAU]))))
        run.c.run[RC_ADDED](run.a.pi.weights, 0, 0, 2, QuadArgs(pi + run.a.at.target_pi, pi + run.a.at.target_pi, tau + 1))
    run.c.give(F_LEN, run.a.total(old), g.in_state.address, False, g.in_state.there)
    run.c.give(seen, count * no, g.in_seen.address, False, g.in_seen.there)
    run.c.give(actions, count * na, g.in_actions.address, False, g.in_actions.there)
    run.c.give(rewards, count, g.in_rewards.address, False, g.in_rewards.there)
    run.c.give(after, count * no, g.in_next.address, False, g.in_next.there)
    run.c.finish()


# ---------------------------------------------------------------- its actions


def rl_predict_on[C: WordColumn](var a: RlAgent, state: WordGiven, seen: WordGiven, n: Int, surest: Bool, first: Int, to: WordGiven, where: String) raises:
    """An action for each of n observations, in one launch."""
    var no = a.env.whole(EH_NO)
    var na = a.env.whole(EH_NA)
    var held = a.at.target_pi  # (the settings, the environment and the networks)
    var s = AgentWork(a, a.whole(RH_N), 0, 1, held)
    var asked = s.end
    var made = asked + n * no
    s.end = made + n * na
    var run = AgentRun[C](a^, s, 0, where, False)
    run.load(state, held)
    run.c.load(asked, seen.address, n * no, False, seen.there)
    var q = QuadArgs(asked, made, 1 if surest else 0, first)
    var own = run.a.own()
    var work = run.a.pi.work + 60
    var kind = run.a.kind()
    if kind == AK_DQN:
        run.c.run[RC_PREDICT, AK_DQN](n, own, 0, work, q)
    elif kind == AK_A2C or kind == AK_PPO:
        run.c.run[RC_PREDICT, AK_PPO](n, own, 0, work, q)
    elif kind == AK_SAC:
        run.c.run[RC_PREDICT, AK_SAC](n, own, 0, work, q)
    elif kind == AK_APG:
        run.c.run[RC_PREDICT, AK_APG](n, own, 0, work, q)
    else:
        run.c.run[RC_PREDICT, AK_TD3](n, own, 0, work, q)
    run.c.give(made, n * na, to.address, False, to.there)
    run.c.finish()


def rl_predict_bar_on[C: WordColumn](var a: RlAgent, state: WordGiven, seen: WordGiven, n: Int, bar: WordGiven, to: WordGiven, where: String) raises:
    """Of the gradient `bar` in the surest actions that in the observations."""
    var no = a.env.whole(EH_NO)
    var na = a.env.whole(EH_NA)
    var held = a.at.target_pi
    var s = AgentWork(a, a.whole(RH_N), 0, 1, held)
    var asked = s.end
    var g = asked + n * no
    var made = g + n * na
    s.end = made + n * no
    var run = AgentRun[C](a^, s, 0, where, False)
    run.load(state, held)
    run.c.load(asked, seen.address, n * no, False, seen.there)
    run.c.load(g, bar.address, n * na, False, bar.there)
    var q = QuadArgs(asked, g, made)
    var own = run.a.own()
    var work = 4 * run.a.pi.work + 60
    var kind = run.a.kind()
    if kind == AK_A2C or kind == AK_PPO:
        run.c.run[RC_PREDICT_BACK, AK_PPO](n, own, 0, work, q)
    elif kind == AK_SAC:
        run.c.run[RC_PREDICT_BACK, AK_SAC](n, own, 0, work, q)
    elif kind == AK_APG:
        run.c.run[RC_PREDICT_BACK, AK_APG](n, own, 0, work, q)
    else:
        run.c.run[RC_PREDICT_BACK, AK_TD3](n, own, 0, work, q)
    run.c.give(made, n * no, to.address, False, to.there)
    run.c.finish()


# ---------------------------------------------------------------- an evaluation


struct RlJudged(ImplicitlyCopyable, Movable):
    """Where an evaluation's numbers stand in a column, behind the call's own parts."""

    var made: Int        # the returns
    var stepped: Int     # the lengths
    var states: Int
    var sums: Int        # the returns' mean and deviation
    var left: Int        # how many episodes run
    var room: Int
    var end: Int

    def __init__(out self, a: RlAgent, at: Int, episodes: Int):
        self.made = at
        self.stepped = self.made + episodes
        self.states = self.stepped + episodes
        self.sums = self.states + episodes * (a.env.whole(EH_NS) + ES_WORDS)
        self.left = self.sums + 2
        self.room = self.left + 1
        self.end = self.room + rl_room(episodes)


def _looked[C: WordColumn](mut run: AgentRun[C], j: RlJudged, t: Int) raises -> Bool:
    """Whether every episode ended, asked once in LOOK steps: one number comes home."""
    if t % LOOK != LOOK - 1:
        return False
    run.c.run[RC_ASK_LEFT](1, 0, 0, run.s.n, QuadArgs(run.s.flags, run.s.n, j.left))
    rl_counted_home()
    return Int(run.c.take(j.left, 1)[0]) == 0


def _judge_begun[C: WordColumn](mut run: AgentRun[C], j: RlJudged) raises:
    """The episodes of replayed programs at their first states, none of them ended."""
    run.c.put(F_ES, List[UInt64](length=1, fill=UInt64(j.states)))
    run.asked[0].begin[C](run.c, True, run.s.flags, run.s.seen, RS_EVAL)
    run.c.run[RC_COPY](run.s.n, 0, 0, 1, QuadArgs(run.s.flags))


def _judged_on[C: WordColumn, KIND: Int](mut run: AgentRun[C], j: RlJudged, most: Int, surest: Bool) raises:
    """The episodes: one launch, or, of replayed programs, a round of replays a step."""
    var episodes = run.s.n
    if len(run.asked) == 0:
        run.c.run[RC_EPISODE, KIND](episodes, run.a.own(), 0, most * (run.a.pi.work + run.a.env.work()),
                                    QuadArgs(j.made, most, j.stepped, 1 if surest else 0, j.states))
        return
    _judge_begun[C](run, j)
    for t in range(most):  # driver-loop: over the steps, each from the states the one before left
        run.c.run[RC_ASK_JUDGE_ACT, KIND](episodes, run.a.own(), 0, run.a.pi.work + 200, QuadArgs(t, 1 if surest else 0))
        run.asked[0].step[C](run.c)
        run.c.run[RC_ASK_JUDGE_TAKE](episodes, 0, 0, 60, QuadArgs(run.s.flags, j.made, j.stepped, t))
        if _looked[C](run, j, t):
            break


def _judged[C: WordColumn](mut run: AgentRun[C], j: RlJudged, most: Int, surest: Bool) raises:
    """The episodes by the agent's own policy, and their returns' mean and standard deviation."""
    var kind = run.a.kind()
    if kind == AK_DQN:
        _judged_on[C, AK_DQN](run, j, most, surest)
    elif kind == AK_A2C or kind == AK_PPO:
        _judged_on[C, AK_PPO](run, j, most, surest)
    elif kind == AK_SAC:
        _judged_on[C, AK_SAC](run, j, most, surest)
    elif kind == AK_APG:
        _judged_on[C, AK_APG](run, j, most, surest)
    else:
        _judged_on[C, AK_TD3](run, j, most, surest)
    var episodes = run.s.n
    var runs = rl_runs(episodes)
    rl_sum_on[C](run.c, j.made, 1, episodes, 1, j.room, j.sums, episodes)
    run.c.run[RC_SQUARES](runs, 0, 0, episodes // runs, QuadArgs(j.made, episodes, j.room))
    run.c.run[RC_FOLD](1, 0, 0, runs, QuadArgs(j.room, runs, j.sums + 1, episodes))
    run.c.run[RC_DEVIATION](1, 0, 0, 20, QuadArgs(j.sums))


def rl_episodes_on[C: WordColumn](var a: RlAgent, state: WordGiven, episodes: Int, most: Int, surest: Bool, mean: WordGiven, deviation: WordGiven,
                                  returns: WordGiven, lengths: WordGiven, where: String) raises:
    """The return and the length of `episodes` episodes of at most `most` steps, each from a first state of its own; the returns' mean and standard
    deviation."""
    var held = a.at.target_pi
    var s = AgentWork(a, episodes, 0, 1, held)
    var j = RlJudged(a, s.end, episodes)
    s.end = j.end
    var run = AgentRun[C](a^, s, 0, where)
    try:
        run.load(state, held)
        _judged[C](run, j, most, surest)
        run.c.give(j.sums, 1, mean.address, False, mean.there)
        run.c.give(j.sums + 1, 1, deviation.address, False, deviation.there)
        run.c.give(j.made, episodes, returns.address, False, returns.there)
        run.c.give(j.stepped, episodes, lengths.address, False, lengths.there)
        run.c.finish()
    except failed:
        run.close()
        raise failed^
    run.close()


struct RlEpisodesBar(ImplicitlyCopyable, Movable):
    """The gradients given in an evaluation's answers (address 0: none), and where that in the record goes."""

    var of_mean: WordGiven
    var of_deviation: WordGiven
    var of_returns: WordGiven
    var in_state: WordGiven

    def __init__(out self, of_mean: WordGiven, of_deviation: WordGiven, of_returns: WordGiven, in_state: WordGiven):
        self.of_mean = of_mean
        self.of_deviation = of_deviation
        self.of_returns = of_returns
        self.in_state = in_state


def _through_on[C: WordColumn, KIND: Int](mut run: AgentRun[C], j: RlJudged, prices: Int, most: Int) raises:
    """The episodes again, and back: the adjoints of the policy's evaluations in the samples' words, 0 of a step that was not made."""
    var n = run.s.n
    run.c.run[RC_COPY](run.s.batch * run.a.words(), 0, 0, 1, QuadArgs(run.s.samples))
    if len(run.asked) == 0:
        run.c.run[RC_THROUGH_JUDGED, KIND](n, run.a.own(), 0, 5 * most * (run.a.pi.work + run.a.env.work()),
                                           QuadArgs(0, most, i4=j.states, i6=prices))
        return
    _judge_begun[C](run, j)
    var made = most
    for t in range(most):  # driver-loop: over the steps, each from the states the one before left
        run.forth[KIND](t, RS_EVAL_ENV, t, run.s.flags)
        run.c.run[RC_ASK_PAID](n, 0, 0, 60, QuadArgs(t, run.s.flags, prices))
        if _looked[C](run, j, t):
            made = t + 1
            break
    run.back[KIND](made, RS_EVAL_ENV, 0)


def rl_episodes_bar_on[C: WordColumn](var a: RlAgent, state: WordGiven, total: Int, episodes: Int, most: Int, g: RlEpisodesBar, where: String) raises:
    """Of the gradients in the answers of an evaluation by the surest actions that in the agent's record of `total` numbers."""
    var held = a.at.target_pi
    var s = AgentWork(a, episodes, episodes * most, episodes * most, held, True)
    var j = RlJudged(a, s.end, episodes)
    var of_mean = j.end
    var of_deviation = of_mean + 1
    var of_returns = of_deviation + 1
    var prices = of_returns + episodes
    var made = prices + episodes
    s.end = made + total
    var run = AgentRun[C](a^, s, 0, where)
    try:
        run.load(state, held)
        run.c.load(of_mean, g.of_mean.address, 1, False, g.of_mean.there)
        run.c.load(of_deviation, g.of_deviation.address, 1, False, g.of_deviation.there)
        run.c.load(of_returns, g.of_returns.address, episodes, False, g.of_returns.there)
        _judged[C](run, j, most, True)
        run.c.run[RC_PRICES](episodes, 0, 0, 12, QuadArgs(episodes, of_mean if g.of_mean.address != 0 else 0,
                                                          of_deviation if g.of_deviation.address != 0 else 0,
                                                          of_returns if g.of_returns.address != 0 else 0, j.made, j.sums, prices))
        var kind = run.a.kind()
        if kind == AK_A2C or kind == AK_PPO:
            _through_on[C, AK_PPO](run, j, prices, most)
        elif kind == AK_SAC:
            _through_on[C, AK_SAC](run, j, prices, most)
        elif kind == AK_APG:
            _through_on[C, AK_APG](run, j, prices, most)
        else:
            _through_on[C, AK_TD3](run, j, prices, most)
        var weights = run.a.pi.weights
        run.c.run[RC_WEIGHTS](weights, 0, 0, 2 * s.batch + 8, QuadArgs(s.layers_pi, run.a.pi.count(), s.batch, run.a.pi.slots, s.gradients))
        run.c.run[RC_COPY](total, 0, 0, 1, QuadArgs(made))
        run.c.run[RC_COPY](weights, 0, 0, 1, QuadArgs(made + run.a.at.pi + len(run.a.pi.plan), s.gradients))
        run.c.give(made, total, g.in_state.address, False, g.in_state.there)
        run.c.finish()
    except failed:
        run.close()
        raise failed^
    run.close()
