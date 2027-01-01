# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DEEP AGENTS: the record one is, and the drivers of what it learns and answers, by the launches of rl/agent_cells.mojo on the column the library runs
on.

THE RECORD (`AgentPlaces`): RH_LEN settings; the environment; the networks (the policy or the action values, the critics, then their targets), each the
words of its plan, which the host writes at every call and clears before the record is answered, and its weights; the optimizer's moments; SAC's entropy
coefficient, its logarithm and that one's moments; the environments' states; and the ring's transitions, as many as are stored.

ONE ROUND of learning is a walk (one launch: every environment, every step of the rollout) and the updates it pays for, each at most five launches: the
samples, the weights' gradients, their norm, the rate, the step. From the first round to the last the host reads nothing; it waits once in FLUSH launches,
so that the queue stays short. The rounds follow each other by nature, each from the weights the one before left.

Host; the work is the launches'. No state outside a call."""
from core.d64_words import dw
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from rl.admit import RL_MOST, RlGiven, rl_numbers
from rl.env import RlEnv, rl_env_of
from rl.mdp import rl_room, rl_sum_on
from rl.net import RlHead, RlNet
from rl.words import (
    AGENT_MAGIC, AK_A2C, AK_APG, AK_COUNT, AK_DDPG, AK_DQN, AK_PPO, AK_SAC, AK_TD3, EH_BOUNDED, EH_LEN, EH_NA, EH_ND, EH_NO, EH_NS, EH_NU, EH_RESET_WORK,
    EH_SLOTS, ES_WORDS, F_ADV, F_BATCH, F_CAP, F_CLIP, F_DOUBLE, F_DUEL, F_ENT, F_EPS0, F_EPS1, F_EPSN, F_ES, F_GAMMA, F_LALPHA, F_LAMBDA, F_LEN, F_LOGP,
    F_LOSS, F_LR, F_MAXNORM, F_N, F_NORMAL, F_OWN_A, F_OWN_ENV, F_OWN_O, F_OWN_U, F_PI, F_Q, F_ROW, F_ROWS, F_SCR, F_SEED, F_SIGMA, F_TAU, F_TCLIP,
    F_TENT, F_TPI, F_TQ, F_TSIGMA, F_TWIN, F_VF, OP_ADAM, OP_RMSPROP, OP_SGD, RC_ACTOR, RC_ALPHA, RC_APPRAISE, RC_COPY, RC_DEVIATION, RC_ENDED, RC_EPISODE, RC_FOLD,
    RC_MOMENTS,
    RC_POLYAK, RC_PREDICT, RC_PREDICT_BACK, RC_RATE, RC_ROLL_GAE, RC_SAMPLE, RC_SPREAD, RC_SQUARES, RC_START, RC_STEP, RC_TELL, RC_THROUGH, RC_WALK,
    RC_WEIGHTS, RH_ACT, RH_ACTOR, RH_AUTO, RH_BATCH, RH_CAP, RH_CLIP, RH_DELAY, RH_DOUBLE, RH_DUEL, RH_ENDED, RH_ENT, RH_ENV, RH_EPOCHS, RH_EPS0,
    RH_EPS1, RH_FRACTION, RH_FREQ, RH_GAMMA, RH_GRADS, RH_KIND, RH_LAMBDA, RH_LAYERS, RH_LEN, RH_LOSS, RH_LR, RH_MAGIC, RH_MAXNORM, RH_N, RH_NEPOCHS,
    RH_NORMAL, RH_NSTEPS, RH_OPT, RH_ROWS, RH_SEED_HIGH, RH_SEED_LOW, RH_SIGMA, RH_START, RH_STEPS, RH_TARGET, RH_TAU, RH_TCLIP, RH_TENT, RH_TOLD,
    RH_TSIGMA, RH_UPDATES, RH_VF, RH_WIDTHS, RL_MOST_LAYERS, agent_has_critic, agent_off_policy, rl_runs,
)

#: the launches between two waits
comptime FLUSH = 256


# ---------------------------------------------------------------- an agent on the host


struct AgentPlaces(ImplicitlyCopyable, Movable):
    """Where the record's parts begin, from its first number."""

    var env: Int
    var pi: Int            # each network's plan; its weights stand behind it
    var q: Int
    var target_pi: Int
    var target_q: Int
    var moments_pi: Int
    var moments_q: Int
    var alpha: Int
    var states: Int
    var rows: Int

    def __init__(out self, env_words: Int, pi: Int, q: Int, targets_pi: Bool, targets_q: Bool, weights_pi: Int, weights_q: Int, learns_alpha: Bool,
                 states: Int):
        self.env = RH_LEN
        self.pi = self.env + env_words
        self.q = self.pi + pi
        self.target_pi = self.q + q
        self.target_q = self.target_pi + (pi if targets_pi else 0)
        self.moments_pi = self.target_q + (q if targets_q else 0)
        self.moments_q = self.moments_pi + 2 * weights_pi
        self.alpha = self.moments_q + 2 * weights_q
        self.states = self.alpha + (3 if learns_alpha else 0)
        self.rows = self.states + states


struct RlAgent(Movable):
    """An agent's settings, its environment, and its networks as plans. `q`: of an agent without critics a network of no weights that stands nowhere."""

    var numbers: List[Float64]
    var env: RlEnv
    var pi: RlNet
    var q: RlNet
    var critics: Bool
    var at: AgentPlaces

    def __init__(out self, var numbers: List[Float64], var env: RlEnv):
        var kind = Int(numbers[RH_KIND])
        var no = env.whole(EH_NO)
        var na = env.whole(EH_NA)
        var nd = env.whole(EH_ND)
        var widths = List[Int]()
        for l in range(Int(numbers[RH_LAYERS])):  # small-loop(the hidden layers)
            widths.append(Int(numbers[RH_WIDTHS + l]))
        var act = Int(numbers[RH_ACT])
        var heads = List[RlHead]()
        var judges = List[RlHead]()
        if kind == AK_DQN:
            if Int(numbers[RH_DUEL]) == 1:
                heads.append(RlHead(widths, 1))
            heads.append(RlHead(widths, nd))
        elif kind == AK_A2C or kind == AK_PPO:
            # (a first policy close to even: its last layer a hundredth as large)
            heads.append(RlHead(widths, nd if nd > 0 else na, gain=0.01))
            heads.append(RlHead(widths, 1))
            if nd == 0:
                heads.append(RlHead(List[Int](), na, free=True))
        elif kind == AK_SAC:
            heads.append(RlHead(widths, 2 * na))
        else:
            heads.append(RlHead(widths, na, squashed=kind != AK_APG))
        var critics = agent_has_critic(kind)
        if critics:
            for _ in range(1 if kind == AK_DDPG else 2):  # small-loop(the critics)
                judges.append(RlHead(widths, 1))
        else:
            judges.append(RlHead(List[Int](), 1))
        self.pi = RlNet(no, heads, act)
        self.q = RlNet(no + na if critics else 1, judges, act)
        self.critics = critics
        var twice = kind == AK_DQN or kind == AK_DDPG or kind == AK_TD3
        self.at = AgentPlaces(len(env.numbers), len(self.pi.plan) + self.pi.weights, len(self.q.plan) + self.q.weights if critics else 0, twice, critics,
                              self.pi.weights, self.q.weights if critics else 0, kind == AK_SAC, Int(numbers[RH_N]) * (env.whole(EH_NS) + ES_WORDS))
        self.numbers = numbers^
        self.env = env^

    def whole(self, field: Int) -> Int:
        return Int(self.numbers[field])

    def kind(self) -> Int:
        return self.whole(RH_KIND)

    def row(self) -> Int:
        """A transition's numbers."""
        var no = self.env.whole(EH_NO)
        var na = self.env.whole(EH_NA)
        if self.kind() == AK_APG:
            return self.env.whole(EH_NS) + na + 2
        return no + na + 2 + (no if agent_off_policy(self.kind()) else 4)

    def total(self, rows: Int) -> Int:
        """The record's numbers with that many transitions."""
        return self.at.rows + (rows * self.row() if agent_off_policy(self.kind()) else 0)

    def seed(self) -> UInt64:
        return UInt64(self.whole(RH_SEED_LOW)) | (UInt64(self.whole(RH_SEED_HIGH)) << 16)

    def weights(self) -> Int:
        """The numbers of get_parameters: the networks' weights, the critics' behind the policy's, and the logarithm of SAC's entropy coefficient."""
        return self.pi.weights + (self.q.weights if self.critics else 0) + (1 if self.kind() == AK_SAC else 0)

    def own(self) -> Int:
        """The most words a unit holds of its own: an evaluation of a network, one of a program, the uniforms, actions and their gradients, an
        observation or a step's gradients."""
        return 2 * max(self.pi.slots, self.q.slots) + 2 * self.env.whole(EH_SLOTS) + self.env.uniforms() + self._acts() + self._seen()

    def _acts(self) -> Int:
        return 3 * max(self.env.whole(EH_NA), self.env.whole(EH_ND)) + 8

    def _seen(self) -> Int:
        return max(self.env.whole(EH_NO), 3 * self.env.whole(EH_NS) + self.env.whole(EH_NA) + self.env.whole(EH_NU))


def rl_agent_begun(var settings: List[Float64], seed: UInt64, var env: RlEnv, where: String) raises -> List[Float64]:
    """A record with nothing learned: the first weights, the targets equal to them, no moment, no episode begun and no transition. `settings`: RH_LEN
    numbers, the seed not among them yet."""
    settings[RH_MAGIC] = Float64(AGENT_MAGIC)
    settings[RH_SEED_LOW] = Float64(Int(seed & 0xFFFF))
    settings[RH_SEED_HIGH] = Float64(Int((seed >> 16) & 0xFFFF))
    settings[RH_ENV] = Float64(len(env.numbers))
    var a = RlAgent(settings^, env^)
    if a.total(0) > RL_MOST:
        raise Error("ValueError: " + where + ": the agent's record passes 2147483647 numbers")
    var made = a.numbers.copy()
    made.extend(a.env.numbers.copy())
    made.resize(a.total(0), 0.0)
    var first = a.pi.begun(seed, 0)
    for p in range(len(first)):  # admission: an agent's first weights, once an agent
        made[a.at.pi + len(a.pi.plan) + p] = first[p]
        if a.at.target_q > a.at.target_pi:
            made[a.at.target_pi + len(a.pi.plan) + p] = first[p]
        if a.whole(RH_OPT) == OP_RMSPROP:
            made[a.at.moments_pi + a.pi.weights + p] = 1.0  # (the running square begins at 1, so the first steps are not long ones)
    if a.critics:
        var judged = a.q.begun(seed, a.pi.weights)
        for p in range(len(judged)):  # admission: as above
            made[a.at.q + len(a.q.plan) + p] = judged[p]
            made[a.at.target_q + len(a.q.plan) + p] = judged[p]
            if a.whole(RH_OPT) == OP_RMSPROP:
                made[a.at.moments_q + a.q.weights + p] = 1.0
    if a.kind() == AK_SAC:
        made[a.at.alpha] = a.numbers[RH_ENT]  # (the logarithm: the entry took it)
        if a.whole(RH_OPT) == OP_RMSPROP:
            made[a.at.alpha + 2] = 1.0
    return made^


def rl_agent_of(state: RlGiven, length: Int, where: String) raises -> RlAgent:
    """The agent a record of `length` numbers is: its settings and its environment come to the host, a few hundred numbers."""
    var refusal = String("TypeError: ") + where + ": state must be an agent of mojolearn.rl (DQN, A2C, PPO, DDPG, TD3, SAC or APG), or the float64 array "
    refusal += "one holds"
    if length < RH_LEN + EH_LEN:
        raise Error(refusal)
    var numbers = rl_numbers(state, 0, RH_LEN)
    if numbers[RH_MAGIC] != Float64(AGENT_MAGIC) or not (numbers[RH_KIND] >= 0.0 and numbers[RH_KIND] < Float64(AK_COUNT)):
        raise Error(refusal)
    for k in range(RH_N, RH_LR):  # small-loop(the sizes)
        if not (numbers[k] >= 0.0):
            raise Error(refusal)
    if numbers[RH_LAYERS] > Float64(RL_MOST_LAYERS) or RH_LEN + Int(numbers[RH_ENV]) > length:
        raise Error(refusal)
    var env = rl_env_of(rl_numbers(state, RH_LEN, Int(numbers[RH_ENV])), where)
    var made = RlAgent(numbers^, env^)
    if made.total(made.whole(RH_ROWS)) != length:
        raise Error(refusal)
    return made^


# ---------------------------------------------------------------- a call


struct AgentWork(ImplicitlyCopyable, Movable):
    """What a call has beside the record: how many environments it walks or is told of, the rows and samples of its largest batch, and where its parts
    begin in the column."""

    var n: Int
    var rows: Int          # those of a rollout, which the record does not hold
    var batch: Int
    var total: Int         # the record's numbers as it is answered
    var rows_at: Int
    var layers_pi: Int
    var layers_q: Int
    var gradients: Int
    var rate: Int
    var spread: Int
    var losses: Int
    var log_probs: Int
    var last: Int
    var samples: Int
    var room: Int
    var end: Int

    def __init__(out self, a: RlAgent, n: Int, rows: Int, batch: Int, total: Int):
        var most = max(a.pi.weights, a.q.weights)
        self.n = n
        self.rows = rows
        self.batch = batch
        self.total = total
        self.rows_at = F_LEN + total
        self.layers_pi = self.rows_at + rows * a.row()
        self.layers_q = self.layers_pi + len(a.pi.layers)
        self.gradients = self.layers_q + len(a.q.layers)
        self.rate = self.gradients + most
        self.spread = self.rate + 3
        self.losses = self.spread + 2
        self.log_probs = self.losses + batch
        self.last = self.log_probs + batch
        self.samples = self.last + n
        self.room = self.samples + batch * 2 * max(a.pi.slots, a.q.slots if a.critics else 0)
        self.end = self.room + rl_room(max(most, batch), 2)


struct AgentRun[C: WordColumn](Movable):
    """A call being run: its column, its agent and its counts, which the host keeps, since it knows them without a read."""

    var c: Self.C
    var a: RlAgent
    var s: AgentWork
    var steps: Int         # the steps each environment has taken
    var told: Int          # the transitions stored
    var updates: Int
    var actor_updates: Int
    var epochs: Int
    var last_batch: Int    # the samples whose losses stand in the column
    var queued: Int

    def __init__(out self, var a: RlAgent, s: AgentWork, falls: Int) raises:
        """`falls`: the steps DQN's exploration falls over."""
        self.c = Self.C(s.end, 1)
        self.steps = a.whole(RH_STEPS)
        self.told = a.whole(RH_TOLD)
        self.updates = a.whole(RH_UPDATES)
        self.actor_updates = a.whole(RH_ACTOR)
        self.epochs = a.whole(RH_EPOCHS)
        self.last_batch = 0
        self.queued = 0
        self.s = s
        self.a = a^
        var plans = self.a.env.plans()
        var frame = self._frame(falls)
        var of_pi = self.a.pi.table()
        var of_q = self.a.q.table()
        self.c.programs(plans^, List[Float32]())
        self.c.put(0, frame^)
        self.c.put(s.layers_pi, of_pi^)
        self.c.put(s.layers_q, of_q^)

    def _frame(self, falls: Int) -> List[UInt64]:
        ref a = self.a
        var words = List[UInt64](length=F_LEN, fill=UInt64(0))
        a.env.fill(words, F_LEN + RH_LEN + EH_LEN)
        words[F_SEED] = a.seed()
        words[F_N] = UInt64(self.s.n)
        words[F_ES] = UInt64(F_LEN + a.at.states)
        words[F_ROWS] = UInt64(F_LEN + a.at.rows if agent_off_policy(a.kind()) else self.s.rows_at)
        words[F_ROW] = UInt64(a.row())
        words[F_CAP] = UInt64(max(a.whole(RH_CAP), 1))
        words[F_PI] = UInt64(F_LEN + a.at.pi)
        words[F_Q] = UInt64(F_LEN + a.at.q)
        words[F_TPI] = UInt64(F_LEN + a.at.target_pi)
        words[F_TQ] = UInt64(F_LEN + a.at.target_q)
        words[F_TWIN] = UInt64(1 if a.kind() == AK_DDPG else 2)
        words[F_DUEL] = UInt64(a.whole(RH_DUEL))
        words[F_DOUBLE] = UInt64(a.whole(RH_DOUBLE))
        words[F_BATCH] = UInt64(self.s.batch)
        words[F_SCR] = UInt64(self.s.samples)
        words[F_LOSS] = UInt64(self.s.losses)
        words[F_LOGP] = UInt64(self.s.log_probs)
        words[F_ADV] = UInt64(self.s.spread)
        words[F_NORMAL] = UInt64(a.whole(RH_NORMAL))
        words[F_LALPHA] = UInt64(F_LEN + a.at.alpha)
        var env_at = 2 * max(a.pi.slots, a.q.slots)
        words[F_OWN_ENV] = UInt64(env_at)
        words[F_OWN_U] = UInt64(env_at + 2 * a.env.whole(EH_SLOTS))
        words[F_OWN_A] = UInt64(env_at + 2 * a.env.whole(EH_SLOTS) + a.env.uniforms())
        words[F_OWN_O] = UInt64(env_at + 2 * a.env.whole(EH_SLOTS) + a.env.uniforms() + a._acts())
        words[F_EPSN] = UInt64(falls)
        words[F_GAMMA] = dw(a.numbers[RH_GAMMA])
        words[F_LAMBDA] = dw(a.numbers[RH_LAMBDA])
        words[F_CLIP] = dw(a.numbers[RH_CLIP])
        words[F_ENT] = dw(a.numbers[RH_ENT])
        words[F_VF] = dw(a.numbers[RH_VF])
        words[F_EPS0] = dw(a.numbers[RH_EPS0])
        words[F_EPS1] = dw(a.numbers[RH_EPS1])
        words[F_SIGMA] = dw(a.numbers[RH_SIGMA])
        words[F_TSIGMA] = dw(a.numbers[RH_TSIGMA])
        words[F_TCLIP] = dw(a.numbers[RH_TCLIP])
        words[F_TENT] = dw(a.numbers[RH_TENT])
        words[F_TAU] = dw(a.numbers[RH_TAU])
        words[F_LR] = dw(a.numbers[RH_LR])
        words[F_MAXNORM] = dw(a.numbers[RH_MAXNORM])
        return words^

    def load(mut self, state: RlGiven, count: Int) raises:
        """The first `count` numbers of the record, and the networks' plans in their places."""
        self.c.load(F_LEN, state.address, count, state.wide, state.there)
        self._plans(False)

    def _plans(mut self, cleared: Bool) raises:
        """The plans into their places in the record, or zeros."""
        self._plan(self.a.at.pi, False, cleared)
        if self.a.at.target_q > self.a.at.target_pi:
            self._plan(self.a.at.target_pi, False, cleared)
        if self.a.critics:
            self._plan(self.a.at.q, True, cleared)
            self._plan(self.a.at.target_q, True, cleared)

    def _plan(mut self, at: Int, critic: Bool, cleared: Bool) raises:
        var count = len(self.a.q.plan) if critic else len(self.a.pi.plan)
        if cleared:
            self.c.put(F_LEN + at, List[UInt64](length=count, fill=UInt64(0)))
        elif critic:
            self.c.put(F_LEN + at, self.a.q.plan.copy())
        else:
            self.c.put(F_LEN + at, self.a.pi.plan.copy())

    def _ticked(mut self, launches: Int) raises:
        """Waits once in FLUSH launches."""
        self.queued += launches
        if self.queued >= FLUSH:
            self.c.finish()
            self.queued = 0

    def _number(mut self, field: Int, value: Int) raises:
        self.c.put(F_LEN + field, List[UInt64](length=1, fill=dw(Float64(value))))

    def give(mut self, to: RlGiven, walked: Bool) raises:
        """The record as the call leaves it; `walked`: its environments moved."""
        if self.last_batch > 0:
            rl_sum_on[Self.C](self.c, self.s.losses, 1, self.last_batch, 1, self.s.room, F_LEN + RH_LOSS, self.last_batch)
        if walked:
            self.c.run[RC_ENDED](1, 0, 0, 2 * self.s.n, QuadArgs(F_LEN + RH_ENDED))
        self._number(RH_STEPS, self.steps)
        self._number(RH_TOLD, self.told)
        self._number(RH_UPDATES, self.updates)
        self._number(RH_ACTOR, self.actor_updates)
        self._number(RH_EPOCHS, self.epochs)
        if agent_off_policy(self.a.kind()):
            self._number(RH_ROWS, min(self.told, self.a.whole(RH_CAP)))
        self._plans(True)
        self.c.give(F_LEN, self.s.total, to.address, True, to.there)
        self.c.finish()

    # ------------------------------------------------------------ the optimizer
    def descend(mut self, critic: Bool, samples: Int) raises:
        """One step of a network by the adjoints that stand in the samples' words."""
        var weights = self.a.q.weights if critic else self.a.pi.weights
        var slots = self.a.q.slots if critic else self.a.pi.slots
        var at = F_LEN + (self.a.at.q + len(self.a.q.plan) if critic else self.a.at.pi + len(self.a.pi.plan))
        var moments = F_LEN + (self.a.at.moments_q if critic else self.a.at.moments_pi)
        var layers = self.a.q.count() if critic else self.a.pi.count()
        var table = self.s.layers_q if critic else self.s.layers_pi
        # (of an agent with critics `updates` counts theirs; else the one network's)
        var step = self.actor_updates + 1 if self.a.critics and not critic else self.updates + 1
        self.c.run[RC_WEIGHTS](weights, 0, 0, 2 * samples + 8, QuadArgs(table, layers, samples, self.s.gradients, self.s.samples, slots))
        var runs = rl_runs(weights)
        if self.a.numbers[RH_MAXNORM] > 0.0:
            self.c.run[RC_SQUARES](runs, 0, 0, weights // runs, QuadArgs(self.s.gradients, weights, self.s.room))
        var rate = QuadArgs(self.s.room, runs, self.s.rate, step)
        var moved = QuadArgs(at, self.s.gradients, moments, moments + weights, self.s.rate)
        var which = self.a.whole(RH_OPT)
        if which == OP_ADAM:
            self.c.run[RC_RATE, OP_ADAM](1, 0, 0, runs + 400, rate)
            self.c.run[RC_STEP, OP_ADAM](weights, 0, 0, 20, moved)
        elif which == OP_RMSPROP:
            self.c.run[RC_RATE, OP_RMSPROP](1, 0, 0, runs + 8, rate)
            self.c.run[RC_STEP, OP_RMSPROP](weights, 0, 0, 16, moved)
        else:
            self.c.run[RC_RATE, OP_SGD](1, 0, 0, runs + 8, rate)
            self.c.run[RC_STEP, OP_SGD](weights, 0, 0, 3, moved)
        self._ticked(5)

    def follow(mut self, critic: Bool) raises:
        """A target network's soft update."""
        var weights = self.a.q.weights if critic else self.a.pi.weights
        var plan = len(self.a.q.plan) if critic else len(self.a.pi.plan)
        var at = F_LEN + plan + (self.a.at.target_q if critic else self.a.at.target_pi)
        self.c.run[RC_POLYAK](weights, 0, 0, 3, QuadArgs(at, F_LEN + plan + (self.a.at.q if critic else self.a.at.pi), at))
        self._ticked(1)

    # ------------------------------------------------------------ from a rollout
    def batch(mut self, first: Int, count: Int, order: Int, rows: Int) raises:
        """A2C's or PPO's step by the `count` samples from number `first` of an order of the rollout's `rows` (below 0: as they stand)."""
        var work = 3 * self.a.pi.work + 200
        var q = QuadArgs(first, count, order, rows, self.s.room, rl_runs(count))
        if self.a.whole(RH_NORMAL) == 1 and count > 1:
            self.c.run[RC_MOMENTS](rl_runs(count), 0, 0, 60 * count // rl_runs(count), q)
            self.c.run[RC_SPREAD](1, 0, 0, rl_runs(count) + 40, q)
        if self.a.kind() == AK_PPO:
            self.c.run[RC_SAMPLE, AK_PPO](count, self.a.own(), 0, work, q)
        else:
            self.c.run[RC_SAMPLE, AK_A2C](count, self.a.own(), 0, work, q)
        self._ticked(3)
        self.descend(False, count)
        self.updates += 1
        self.last_batch = count

    def rolled(mut self, steps: Int) raises:
        """The updates a rollout of `steps` steps of each environment pays for: its advantages, and one batch of all (A2C), or n_epochs passes in batches
        of batch_size, each pass in an order of its own (PPO)."""
        var rows = steps * self.s.n
        self.c.run[RC_ROLL_GAE](self.s.n, 0, 0, 14 * steps, QuadArgs(steps, self.s.last))
        if self.a.kind() != AK_PPO:
            self.batch(0, rows, -1, rows)
            return
        var size = self.a.whole(RH_BATCH)
        for _ in range(self.a.whole(RH_NEPOCHS)):  # driver-loop: over the passes
            for first in range(0, rows, size):  # driver-loop: over the batches, each from the weights the one before left
                self.batch(first, min(size, rows - first), self.epochs, rows)
            self.epochs += 1

    # ------------------------------------------------------------ from the ring
    def improve(mut self) raises:
        """One gradient step by a batch of the ring."""
        var kind = self.a.kind()
        var size = self.a.whole(RH_BATCH)
        var held = min(self.told, self.a.whole(RH_CAP))
        var own = self.a.own()
        var q = QuadArgs(self.updates * size, size, 0, held)
        var work = 4 * (self.a.pi.work + self.a.q.work) + 200
        self.last_batch = size
        if kind == AK_DQN:
            self.c.run[RC_SAMPLE, AK_DQN](size, own, 0, work, q)
            self.descend(False, size)
            self.updates += 1
            return
        if kind == AK_SAC:
            self.c.run[RC_SAMPLE, AK_SAC](size, own, 0, work, q)
        else:
            self.c.run[RC_SAMPLE, AK_TD3](size, own, 0, work, q)
        self.descend(True, size)
        self.updates += 1
        if kind == AK_SAC:
            self.c.run[RC_ACTOR, AK_SAC](size, own, 0, work, q)
            self.descend(False, size)
            self.actor_updates += 1
            if self.a.whole(RH_AUTO) == 1:
                self._alpha(size)
            if self.updates % self.a.whole(RH_TARGET) == 0:
                self.follow(True)
            return
        if self.updates % self.a.whole(RH_DELAY) == 0:
            self.c.run[RC_ACTOR, AK_TD3](size, own, 0, work, q)
            self.descend(False, size)
            self.actor_updates += 1
            self.follow(True)
            self.follow(False)

    def _alpha(mut self, size: Int) raises:
        var q = QuadArgs(size, self.actor_updates)
        var which = self.a.whole(RH_OPT)
        if which == OP_ADAM:
            self.c.run[RC_ALPHA, OP_ADAM](1, 0, 0, size + 400, q)
        elif which == OP_RMSPROP:
            self.c.run[RC_ALPHA, OP_RMSPROP](1, 0, 0, size + 40, q)
        else:
            self.c.run[RC_ALPHA, OP_SGD](1, 0, 0, size + 8, q)
        self._ticked(1)

    # ------------------------------------------------------------ rounds of learning
    def walk(mut self, steps: Int, first_row: Int, before: Int, evenly: Bool) raises:
        """`steps` steps of every environment, in one launch."""
        var q = QuadArgs(self.steps, steps, first_row, before, 1 if evenly else 0, self.s.last)
        var own = self.a.own()
        var work = steps * (self.a.pi.work + self.a.env.work() + 100)
        var kind = self.a.kind()
        if kind == AK_DQN:
            self.c.run[RC_WALK, AK_DQN](self.s.n, own, 0, work, q)
        elif kind == AK_A2C or kind == AK_PPO:
            self.c.run[RC_WALK, AK_PPO](self.s.n, own, 0, work, q)
        elif kind == AK_SAC:
            self.c.run[RC_WALK, AK_SAC](self.s.n, own, 0, work, q)
        else:
            self.c.run[RC_WALK, AK_TD3](self.s.n, own, 0, work, q)
        self.steps += steps
        self._ticked(1)

    def learn(mut self, rounds: Int) raises:
        """`rounds` walks of n_steps or train_freq steps, and after each the updates it pays for."""
        var n = self.s.n
        var begun = self.a.whole(RH_STEPS) > 0
        self.c.run[RC_START](n, self.a.own(), 0, self.a.env.whole(EH_RESET_WORK) + 8, QuadArgs(0 if begun else 1))
        var kind = self.a.kind()
        var steps = self.a.whole(RH_FREQ) if agent_off_policy(kind) else self.a.whole(RH_NSTEPS)
        var start = self.a.whole(RH_START)
        for round in range(rounds):  # driver-loop: over the rounds, each from the weights the one before left
            if kind == AK_APG:
                self.c.run[RC_THROUGH](n, self.a.own(), 0, 4 * steps * (self.a.pi.work + self.a.env.work()),
                                       QuadArgs(self.steps, steps))
                self.steps += steps
                self.descend(False, steps * n)
                self.updates += 1
                self.last_batch = n
                continue
            if not agent_off_policy(kind):
                self.walk(steps, 0, 0, False)
                self.rolled(steps)
                continue
            self.walk(steps, self.told, round * steps * n, self.told < start)
            var before = self.told
            self.told += steps * n
            if self.told > start:
                for _ in range(self.a.whole(RH_GRADS)):  # driver-loop: over the gradient steps
                    self.improve()
            if kind == AK_DQN and self.told // self.a.whole(RH_TARGET) != before // self.a.whole(RH_TARGET):
                self.follow(False)


# ---------------------------------------------------------------- learn, and what it is told


def rl_learn_on[C: WordColumn](var a: RlAgent, state: RlGiven, steps: Int, answers: Int, to: RlGiven) raises:
    """`steps` steps of the environments together, in whole rounds; `answers`: `rl_learned_length`'s."""
    var n = a.whole(RH_N)
    var held = a.total(a.whole(RH_ROWS))
    var rounds = rl_rounds(a, steps)
    var kind = a.kind()
    var rows = 0
    var batch = a.whole(RH_BATCH)
    if not agent_off_policy(kind):
        rows = a.whole(RH_NSTEPS) * n
        if kind != AK_PPO:
            batch = rows
        batch = min(batch, rows)
    var falls = Int(a.numbers[RH_FRACTION] * Float64(steps))
    var s = AgentWork(a, n, rows, batch, answers)
    var run = AgentRun[C](a^, s, falls)
    run.load(state, held)
    run.learn(rounds)
    run.give(to, True)


def rl_rounds(a: RlAgent, steps: Int) -> Int:
    """The rounds that make at least `steps` steps."""
    var each = a.whole(RH_N) * (a.whole(RH_FREQ) if agent_off_policy(a.kind()) else a.whole(RH_NSTEPS))
    return (steps + each - 1) // each


def rl_learned_length(a: RlAgent, more: Int) -> Int:
    """The record's numbers once `more` transitions were stored."""
    return a.total(min(a.whole(RH_TOLD) + more, a.whole(RH_CAP)))


struct RlRollout(ImplicitlyCopyable, Movable):
    """Transitions an agent is told: `steps` of each of n environments, or (`steps` 1) n of any order. `next_seen`: of each transition, or, of a rollout,
    the n observations behind the last step."""

    var steps: Int
    var n: Int
    var seen: RlGiven
    var actions: RlGiven
    var rewards: RlGiven
    var ends: RlGiven
    var next_seen: RlGiven

    def __init__(out self, steps: Int, n: Int):
        self.steps = steps
        self.n = n
        self.seen = RlGiven()
        self.actions = RlGiven()
        self.rewards = RlGiven()
        self.ends = RlGiven()
        self.next_seen = RlGiven()


def rl_told_on[C: WordColumn](var a: RlAgent, state: RlGiven, g: RlRollout, answers: Int, to: RlGiven) raises:
    """Transitions of an environment that lives elsewhere: into the ring, or, of an agent that learns from its rollout, the updates they pay for."""
    var no = a.env.whole(EH_NO)
    var na = a.env.whole(EH_NA)
    var count = g.steps * g.n
    var kind = a.kind()
    var ring = agent_off_policy(kind)
    var held = a.total(a.whole(RH_ROWS))
    var batch = 1 if ring else (min(a.whole(RH_BATCH), count) if kind == AK_PPO else count)
    var s = AgentWork(a, g.n, 0 if ring else count, batch, answers)
    # the arrays stand behind the call's own parts
    var seen = s.end
    var actions = seen + count * no
    var rewards = actions + count * na
    var ends = rewards + count
    var after = ends + count
    var followed = count if ring else g.n
    s.end = after + followed * no
    var run = AgentRun[C](a^, s, 0)
    run.load(state, held)
    run.c.load(seen, g.seen.address, count * no, False, g.seen.there)
    run.c.load(actions, g.actions.address, count * na, False, g.actions.there)
    run.c.load(rewards, g.rewards.address, count, False, g.rewards.there)
    run.c.load(ends, g.ends.address, count, False, g.ends.there)
    run.c.load(after, g.next_seen.address, followed * no, False, g.next_seen.there)
    var scaled = 1 if agent_has_critic(kind) else 0
    run.c.run[RC_TELL](count, 0, 0, 2 * (no + na) + 8, QuadArgs(seen, actions, rewards, ends if g.ends.address != 0 else 0, after if ring else 0,
                                                                run.told if ring else 0, 1 if ring else 0, scaled))
    if ring:
        var before = run.told
        run.told += count
        if kind == AK_DQN and run.told // run.a.whole(RH_TARGET) != before // run.a.whole(RH_TARGET):
            run.follow(False)
    else:
        run.c.run[RC_APPRAISE](count + g.n, run.a.own(), 0, run.a.pi.work + 60, QuadArgs(count, after, s.last))
        run.rolled(g.steps)
    run.give(to, False)


def rl_train_on[C: WordColumn](var a: RlAgent, state: RlGiven, updates: Int, answers: Int, to: RlGiven) raises:
    """`updates` gradient steps on the transitions of the ring, without a step of an environment."""
    var s = AgentWork(a, a.whole(RH_N), 0, a.whole(RH_BATCH), answers)
    var run = AgentRun[C](a^, s, 0)
    run.load(state, answers)
    for _ in range(updates):  # driver-loop: over the gradient steps, each from the weights the one before left
        run.improve()
    run.give(to, False)


# ---------------------------------------------------------------- its weights


def rl_weights_on[C: WordColumn](var a: RlAgent, state: RlGiven, given: RlGiven, answers: Int, to: RlGiven) raises:
    """The agent's trained numbers to `to`, one behind another; or (`given` not none) the record with these in their place, in the targets too, and no moment
    of the optimizer."""
    var n_pi = a.pi.weights
    var n_q = a.q.weights if a.critics else 0
    var count = a.weights()
    var s = AgentWork(a, a.whole(RH_N), 0, 1, answers)
    var packed = s.end
    s.end += count
    var sets = given.address != 0
    var run = AgentRun[C](a^, s, 0)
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
    if run.a.at.target_q > run.a.at.target_pi:
        run.c.run[RC_COPY](n_pi, 0, 0, 1, QuadArgs(F_LEN + run.a.at.target_pi + len(run.a.pi.plan), packed))
    if run.a.critics:
        run.c.run[RC_COPY](n_q, 0, 0, 1, QuadArgs(q, packed + n_pi))
        run.c.run[RC_COPY](n_q, 0, 0, 1, QuadArgs(F_LEN + run.a.at.target_q + len(run.a.q.plan), packed + n_pi))
    # (RMSprop's running square begins at 1: `rl_agent_begun`)
    var square = 1 if run.a.whole(RH_OPT) == OP_RMSPROP else 0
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


# ---------------------------------------------------------------- what it answers


def rl_predict_on[C: WordColumn](var a: RlAgent, state: RlGiven, seen: RlGiven, n: Int, surest: Bool, first: Int, to: RlGiven) raises:
    """An action for each of n observations, in one launch."""
    var no = a.env.whole(EH_NO)
    var na = a.env.whole(EH_NA)
    var held = a.at.target_pi  # (the settings, the environment and the networks)
    var s = AgentWork(a, a.whole(RH_N), 0, 1, held)
    var asked = s.end
    var made = asked + n * no
    s.end = made + n * na
    var run = AgentRun[C](a^, s, 0)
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


def rl_predict_bar_on[C: WordColumn](var a: RlAgent, state: RlGiven, seen: RlGiven, n: Int, bar: RlGiven, to: RlGiven) raises:
    """Of the gradient `bar` in the surest actions that in the observations."""
    var no = a.env.whole(EH_NO)
    var na = a.env.whole(EH_NA)
    var held = a.at.target_pi
    var s = AgentWork(a, a.whole(RH_N), 0, 1, held)
    var asked = s.end
    var g = asked + n * no
    var made = g + n * na
    s.end = made + n * no
    var run = AgentRun[C](a^, s, 0)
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


def rl_episodes_on[C: WordColumn](var a: RlAgent, state: RlGiven, episodes: Int, most: Int, surest: Bool, mean: RlGiven, deviation: RlGiven,
                                  returns: RlGiven, lengths: RlGiven) raises:
    """The return and the length of `episodes` episodes of at most `most` steps, each from a first state of its own, all in one launch; the returns' mean and
    standard deviation."""
    var held = a.at.target_pi
    var s = AgentWork(a, a.whole(RH_N), 0, 1, held)
    var made = s.end
    var stepped = made + episodes
    var states = stepped + episodes
    var sums = states + episodes * (a.env.whole(EH_NS) + ES_WORDS)     # the mean, the mean square
    var room = sums + 2
    s.end = room + rl_room(episodes)
    var run = AgentRun[C](a^, s, 0)
    run.load(state, held)
    var q = QuadArgs(made, most, stepped, 1 if surest else 0, states)
    var own = run.a.own()
    var work = most * (run.a.pi.work + run.a.env.work())
    var kind = run.a.kind()
    if kind == AK_DQN:
        run.c.run[RC_EPISODE, AK_DQN](episodes, own, 0, work, q)
    elif kind == AK_A2C or kind == AK_PPO:
        run.c.run[RC_EPISODE, AK_PPO](episodes, own, 0, work, q)
    elif kind == AK_SAC:
        run.c.run[RC_EPISODE, AK_SAC](episodes, own, 0, work, q)
    elif kind == AK_APG:
        run.c.run[RC_EPISODE, AK_APG](episodes, own, 0, work, q)
    else:
        run.c.run[RC_EPISODE, AK_TD3](episodes, own, 0, work, q)
    var runs = rl_runs(episodes)
    rl_sum_on[C](run.c, made, 1, episodes, 1, room, sums, episodes)
    run.c.run[RC_SQUARES](runs, 0, 0, episodes // runs, QuadArgs(made, episodes, room))
    run.c.run[RC_FOLD](1, 0, 0, runs, QuadArgs(room, runs, sums + 1, episodes))
    run.c.run[RC_DEVIATION](1, 0, 0, 20, QuadArgs(sums))
    run.c.give(sums, 1, mean.address, False, mean.there)
    run.c.give(sums + 1, 1, deviation.address, False, deviation.there)
    run.c.give(made, episodes, returns.address, False, returns.there)
    run.c.give(stepped, episodes, lengths.address, False, lengths.there)
    run.c.finish()
