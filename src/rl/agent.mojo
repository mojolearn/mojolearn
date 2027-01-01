# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DEEP AGENTS: the record one is, and the drivers of what it learns, by the launches of rl/agent_cells.mojo, walk_cells.mojo and asked_cells.mojo on
the column the library runs on. What an agent answers, and the gradients: rl/agent_ask.mojo.

THE RECORD (`AgentPlaces`): RH_LEN settings; the environment; the networks (the policy or the action values, the critics, then their targets), each the
words of its plan, which the host writes at every call and clears before the record is answered, and its weights; the optimizer's moments; SAC's entropy
coefficient, its logarithm and that one's moments; the environments' states; and the ring's transitions, as many as are stored.

ONE ROUND of learning is a walk (one launch: every environment, every step of the rollout) and the updates it pays for. AN UPDATE of a network is two
launches: the samples, and every weight's gradient with its step; where the gradient's norm is bounded the step waits for the norm and there are five.
Twin critics are one network, and two targets follow in one launch. The actor's samples are judged by the critics the same round moved, as published, so
its update does not share theirs. A prioritized replay adds the sums of the priorities before the samples and the new priorities behind them. From the
first round to the last the host reads nothing; it waits once in FLUSH launches, so that the queue stays short. (PPO with a target_kl reads one number an
update, how far the policy has moved, since what it says is whether there is another.) The rounds follow each other by nature, each from the weights the
one before left.

Host; the work is the launches'. No state outside a call."""
from core.d64_words import D64, D64_ZERO, dneg, dv, dw
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from optimize.word_given import WordGiven, word_numbers
from rl.admit import RL_MOST
from rl.agent_cells import rl_rates
from rl.asked import RlAsked, rl_asked_words, rl_counted_home, rl_price_word
from rl.env import RlEnv, rl_env_of
from rl.mdp import rl_room, rl_sum_on
from rl.net import RlHead, RlNet
from rl.schedule import RlSchedule
from rl.words import (
    AGENT_MAGIC, AK_A2C, AK_APG, AK_COUNT, AK_DDPG, AK_DQN, AK_PPO, AK_SAC, AK_TD3, EH_LEN, EH_NA, EH_ND, EH_NO, EH_NS, EH_RESET_WORK, EH_SLOTS, ES_WORDS,
    F_ADV, F_BASE, F_BATCH, F_CAP, F_DOUBLE, F_DUEL, F_ENT, F_ENVS, F_ENVW, F_EPS0, F_EPS1, F_EPSN, F_ES, F_GAMMA, F_LALPHA, F_LAMBDA, F_LEN,
    F_LOGP, F_LOSS, F_M, F_MAXNORM, F_N, F_NORMAL, F_OFF, F_OWN_A, F_OWN_O, F_OWN_U, F_PALPHA, F_PEPS, F_PI, F_PICK, F_PRIOR, F_Q, F_ROW, F_ROWS, F_SCQ, F_SCR,
    F_SCW, F_SEED, F_SIGMA, F_TAU, F_TCLIP, F_TENT, F_TOP, F_TPI, F_TQ, F_TREE, F_TSIGMA, F_TWIN, F_VF, OP_ADAM, OP_RMSPROP, OP_RMSPROP_TF, OP_SGD, RC_ACTOR, RC_ALPHA,
    RC_APPRAISE, RC_ASK_ACT, RC_ASK_FORTH, RC_ASK_PAID, RC_ASK_SWEEP, RC_ASK_TAKE, RC_COPY, RC_DESCEND, RC_ENDED, RC_FOLLOW, RC_HELD, RC_MOMENTS,
    RC_PRIOR, RC_ROLL_GAE, RC_SAMPLE, RC_SPREAD, RC_SQUARES, RC_START, RC_STEP, RC_TELL, RC_THROUGH, RC_TOP, RC_TREE, RC_WALK, RC_WEIGHTS, RH_ACT,
    RH_ACTOR, RH_AUTO, RH_BASE, RH_BATCH, RH_CAP, RH_CLIP, RH_CLIPS, RH_DELAY, RH_DOUBLE, RH_DUEL, RH_ENDED, RH_ENT, RH_ENV, RH_EPOCHS, RH_EPS0, RH_EPS1,
    RH_FRACTION, RH_FREQ, RH_GAMMA, RH_GRADS, RH_KIND, RH_KL, RH_LAMBDA, RH_LAYERS, RH_LEN, RH_LOSS, RH_LR, RH_LRS, RH_MAGIC, RH_MAXNORM, RH_N, RH_NEPOCHS,
    RH_NORMAL, RH_NSTEPS, RH_OPT, RH_PALPHA, RH_PBETA, RH_PEPS, RH_PITERS, RH_PRIOR, RH_RMS_EPS, RH_ROWS, RH_SEED_HIGH, RH_SEED_LOW, RH_SIGMA, RH_START, RH_STEPS,
    RH_TARGET, RH_TAU, RH_TCLIP, RH_TENT, RH_TOLD, RH_TOP, RH_TSIGMA, RH_UPDATES, RH_VCLIP, RH_VCLIPS, RH_VF, RH_WIDTHS, RL_MOST_LAYERS, RS_ENV, RS_RESET, agent_has_critic,
    agent_off_policy, rl_runs,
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

    def twice(self) -> Bool:
        """Whether the policy, or the action values, have a target."""
        return self.at.target_q > self.at.target_pi

    def prior(self) -> Bool:
        return self.whole(RH_PRIOR) == 1

    def row(self) -> Int:
        """A transition's numbers."""
        var no = self.env.whole(EH_NO)
        var na = self.env.whole(EH_NA)
        return no + na + 2 + (no if agent_off_policy(self.kind()) else 4) + (1 if self.prior() else 0)

    def total(self, rows: Int) -> Int:
        """The record's numbers with that many transitions."""
        return self.at.rows + (rows * self.row() if agent_off_policy(self.kind()) else 0)

    def held(self) -> Int:
        """The transitions the ring holds."""
        return min(self.whole(RH_TOLD), self.whole(RH_CAP))

    def seed(self) -> UInt64:
        return UInt64(self.whole(RH_SEED_LOW)) | (UInt64(self.whole(RH_SEED_HIGH)) << 16)

    def weights(self) -> Int:
        """The numbers of get_parameters: the networks' weights, the critics' behind the policy's, and the logarithm of SAC's entropy coefficient."""
        return self.pi.weights + (self.q.weights if self.critics else 0) + (1 if self.kind() == AK_SAC else 0)

    def words(self) -> Int:
        """The words of an evaluation of its largest network, and its adjoints."""
        return 2 * max(self.pi.slots, self.q.slots)

    def own(self) -> Int:
        """The most words a unit holds of its own: an evaluation, the uniforms, actions and a network's seeds, and what is seen or a step's gradients."""
        return max(self.words(), 2 * self.env.whole(EH_SLOTS)) + self.env.uniforms() + self.acts() + self._seen()

    def acts(self) -> Int:
        return 3 * max(self.env.whole(EH_NA), self.env.whole(EH_ND)) + 8

    def _seen(self) -> Int:
        var ns = self.env.whole(EH_NS)
        var no = self.env.whole(EH_NO)
        return max(no, self.env.inputs()) + ns + max(max(no, ns + 2), 2 * self.env.whole(EH_NA) + 1)


def rl_agent_begun(var settings: List[Float64], seed: UInt64, var env: RlEnv, where: String) raises -> List[Float64]:
    """A record with nothing learned: the first weights, the targets equal to them, no moment, no episode begun and no transition. `settings`: RH_LEN
    numbers, the seed not among them yet."""
    settings[RH_MAGIC] = Float64(AGENT_MAGIC)
    settings[RH_SEED_LOW] = Float64(Int(seed & 0xFFFF))
    settings[RH_SEED_HIGH] = Float64(Int((seed >> 16) & 0xFFFF))
    settings[RH_ENV] = Float64(len(env.numbers))
    settings[RH_TOP] = 1.0
    var a = RlAgent(settings^, env^)
    if a.total(0) > RL_MOST:
        raise Error("ValueError: " + where + ": the agent's record passes 2147483647 numbers")
    var made = a.numbers.copy()
    made.extend(a.env.numbers.copy())
    made.resize(a.total(0), 0.0)
    var first = a.pi.begun(seed, 0)
    for p in range(len(first)):  # admission: an agent's first weights, once an agent
        made[a.at.pi + len(a.pi.plan) + p] = first[p]
        if a.twice():
            made[a.at.target_pi + len(a.pi.plan) + p] = first[p]
        if a.whole(RH_OPT) == OP_RMSPROP_TF:
            made[a.at.moments_pi + a.pi.weights + p] = 1.0  # (this form's running square begins at 1, so the first steps are not long ones)
    if a.critics:
        var judged = a.q.begun(seed, a.pi.weights)
        for p in range(len(judged)):  # admission: as above
            made[a.at.q + len(a.q.plan) + p] = judged[p]
            made[a.at.target_q + len(a.q.plan) + p] = judged[p]
            if a.whole(RH_OPT) == OP_RMSPROP_TF:
                made[a.at.moments_q + a.q.weights + p] = 1.0
    if a.kind() == AK_SAC:
        made[a.at.alpha] = a.numbers[RH_ENT]  # (the logarithm: the entry took it)
        if a.whole(RH_OPT) == OP_RMSPROP_TF:
            made[a.at.alpha + 2] = 1.0
    return made^


def rl_agent_of(state: WordGiven, length: Int, where: String) raises -> RlAgent:
    """The agent a record of `length` numbers is: its settings and its environment come to the host, a few hundred numbers."""
    var refusal = String("TypeError: ") + where + ": state must be an agent of mojolearn.rl (DQN, A2C, PPO, DDPG, TD3, SAC or APG), or the float64 array "
    refusal += "one holds"
    if length < RH_LEN + EH_LEN:
        raise Error(refusal)
    var numbers = word_numbers(state, 0, RH_LEN)
    if numbers[RH_MAGIC] != Float64(AGENT_MAGIC) or not (numbers[RH_KIND] >= 0.0 and numbers[RH_KIND] < Float64(AK_COUNT)):
        raise Error(refusal)
    for k in range(RH_N, RH_LR):  # small-loop(the sizes)
        if not (numbers[k] >= 0.0):
            raise Error(refusal)
    if numbers[RH_LAYERS] > Float64(RL_MOST_LAYERS) or RH_LEN + Int(numbers[RH_ENV]) > length:
        raise Error(refusal)
    var env = rl_env_of(word_numbers(state, RH_LEN, Int(numbers[RH_ENV])), where)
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
    var through: Bool
    var wide: Int          # a row's numbers
    var batch: Int
    var total: Int         # the record's numbers as it is answered
    var rows_at: Int
    var plans: Int
    var layers_pi: Int
    var layers_q: Int
    var gradients: Int
    var held: Int          # what the gradients are multiplied by
    var spread: Int
    var losses: Int
    var log_probs: Int     # of SAC, or what PPO's target_kl is compared with, a number a sample and then their mean; 0: neither
    var last: Int
    var flags: Int
    var seen: Int          # what the environments of replayed programs see
    var of_seen: Int       # and the gradients in it, in their states and in their actions
    var of_states: Int
    var of_actions: Int
    var picks: Int
    var tree: Int
    var tree_rows: Int
    var samples: Int
    var seconds: Int       # the critics' evaluations in the actor's launch
    var programs: Int
    var room: Int
    var asked: Int
    var end: Int

    def __init__(out self, a: RlAgent, n: Int, rows: Int, batch: Int, total: Int, through: Bool = False):
        """`through`: the walk is differentiated, so its rows hold a state, an action, whether the episode ended and the price of the reward."""
        var most = max(a.pi.weights, a.q.weights)
        var replayed = a.env.asked()
        var ns = a.env.whole(EH_NS)
        self.n = n
        self.rows = rows
        self.through = through
        self.wide = ns + a.env.whole(EH_NA) + 2 if through else a.row()
        self.batch = batch
        self.total = total
        self.rows_at = F_LEN + total
        self.plans = self.rows_at + rows * self.wide
        self.layers_pi = self.plans + a.env.plan_words()
        self.layers_q = self.layers_pi + len(a.pi.layers)
        self.gradients = self.layers_q + len(a.q.layers)
        self.held = self.gradients + (most if a.numbers[RH_MAXNORM] > 0.0 or through else 0)
        self.spread = self.held + 1
        self.losses = self.spread + 2
        var behind = self.losses + max(batch, n)
        var watched = batch + 1 if a.kind() == AK_SAC or a.numbers[RH_KL] > 0.0 else 0
        self.log_probs = behind if watched > 0 else 0
        self.last = behind + watched
        self.flags = self.last + n
        self.seen = self.flags + (n if replayed else 0)
        self.of_seen = self.seen + (n * a.env.whole(EH_NO) if replayed else 0)
        self.of_states = self.of_seen + (n * a.env.whole(EH_NO) if replayed and through else 0)
        self.of_actions = self.of_states + (n * ns if replayed and through else 0)
        self.picks = self.of_actions + (n * a.env.whole(EH_NA) if replayed and through else 0)
        self.tree = self.picks + (2 * batch if a.prior() else 0)
        self.tree_rows = max(total - a.at.rows, 0) // a.row() if a.prior() else 0
        self.samples = self.tree
        var level = self.tree_rows
        while level > 1:  # small-loop(the levels of the priorities' runs: at most 4)
            level = rl_runs(level)
            self.samples += 2 * level
        if self.tree_rows == 1:
            self.samples += 2
        self.seconds = self.samples + batch * a.words()
        self.programs = self.seconds + (batch * a.words() if a.critics else 0)
        self.room = self.programs + (n * 2 * a.env.whole(EH_SLOTS) if through else 0)
        self.asked = self.room + rl_room(max(most, max(batch, n)), 2)
        self.end = self.asked + rl_asked_words(a.env, n)

    def levels(self) -> List[Int]:
        """Where the levels of the priorities' runs begin, 4 of them."""
        var made = List[Int]()
        var at = self.tree
        var level = self.tree_rows
        for _ in range(4):  # small-loop(the levels)
            made.append(at)
            level = rl_runs(level)
            at += 2 * level
        return made^


struct RlUpdate(ImplicitlyCopyable, Movable):
    """A batch of a rollout as its launches read it, the words of its step (`rl_rates`), and whether the step was made."""

    var q: QuadArgs
    var rate: Int
    var root: Int
    var applied: Bool

    def __init__(out self, q: QuadArgs, rate: Int, root: Int, applied: Bool):
        self.q = q
        self.rate = rate
        self.root = root
        self.applied = applied


def rl_kept_words(weights: Int) -> Int:
    """What is kept of an update of so many weights: these, their two moments, their gradients, and what bounds the gradients' norm."""
    return 4 * weights + 1


struct AgentRun[C: WordColumn](Movable):
    """A call being run: its column, its agent and its counts, which the host keeps, since it knows them without a read."""

    var c: Self.C
    var a: RlAgent
    var s: AgentWork
    var asked: List[RlAsked]   # the environment's programs where they are replayed: one of them or none
    var lr: RlSchedule
    var clip: RlSchedule
    var value_clip: RlSchedule
    var steps: Int        # the steps each environment has taken
    var told: Int          # the transitions stored
    var updates: Int
    var actor_updates: Int
    var epochs: Int
    var last_batch: Int    # the samples whose losses stand in the column
    var falls: Int         # the steps the call's exploration falls over and the importance weights' exponent rises over
    var rises: Int
    var walked: Int        # the steps of all environments in the call so far
    var queued: Int
    var keeps: Int         # where a rollout's updates are kept for a gradient back through them (rl/update_back.mojo); 0: they are not
    var history: List[RlUpdate]

    def __init__(out self, var a: RlAgent, s: AgentWork, steps: Int, where: String, acts: Bool = True) raises:
        """`steps`: those the call makes of all environments (0: none). `acts`: it steps the environment, whose programs are then opened where they are
        replayed."""
        self.c = Self.C(s.end, 1)
        self.steps = a.whole(RH_STEPS)
        self.told = a.whole(RH_TOLD)
        self.updates = a.whole(RH_UPDATES)
        self.actor_updates = a.whole(RH_ACTOR)
        self.epochs = a.whole(RH_EPOCHS)
        self.last_batch = 0
        self.falls = Int(a.numbers[RH_FRACTION] * Float64(steps))
        self.rises = a.whole(RH_PITERS) if a.whole(RH_PITERS) > 0 else steps
        self.walked = 0
        self.queued = 0
        self.keeps = 0
        self.history = List[RlUpdate]()
        self.lr = RlSchedule(a.numbers, RH_LRS, a.numbers[RH_LR])
        self.clip = RlSchedule(a.numbers, RH_CLIPS, a.numbers[RH_CLIP])
        self.value_clip = RlSchedule(a.numbers, RH_VCLIPS, a.numbers[RH_VCLIP])
        self.s = s
        self.asked = List[RlAsked]()
        if acts and a.env.asked():
            self.asked.append(RlAsked(a.env, s.n, s.asked, where))
        self.a = a^
        var frame = self._frame()
        var plans = self.a.env.plans()
        var of_pi = self.a.pi.table()
        var of_q = self.a.q.table()
        self.c.put(0, frame^)
        self.c.put(s.plans, plans^)
        self.c.put(s.layers_pi, of_pi^)
        self.c.put(s.layers_q, of_q^)

    def _frame(self) -> List[UInt64]:
        ref a = self.a
        ref s = self.s
        var words = List[UInt64](length=F_LEN, fill=UInt64(0))
        a.env.fill(words, F_LEN + RH_LEN + EH_LEN, s.plans)
        if len(self.asked) > 0:
            self.asked[0].frame(words, s.seen)
        words[F_SEED] = a.seed()
        words[F_N] = UInt64(s.n)
        words[F_ES] = UInt64(F_LEN + a.at.states)
        words[F_ROWS] = UInt64(F_LEN + a.at.rows if agent_off_policy(a.kind()) and not s.through else s.rows_at)
        words[F_ROW] = UInt64(s.wide)
        words[F_CAP] = UInt64(max(a.whole(RH_CAP), 1))
        words[F_M] = UInt64(a.whole(RH_NSTEPS))
        words[F_PI] = UInt64(F_LEN + a.at.pi)
        words[F_Q] = UInt64(F_LEN + a.at.q)
        words[F_TPI] = UInt64(F_LEN + a.at.target_pi)
        words[F_TQ] = UInt64(F_LEN + a.at.target_q)
        words[F_TWIN] = UInt64(1 if a.kind() == AK_DDPG else 2)
        words[F_DUEL] = UInt64(a.whole(RH_DUEL))
        words[F_DOUBLE] = UInt64(a.whole(RH_DOUBLE))
        words[F_BATCH] = UInt64(s.batch)
        words[F_SCR] = UInt64(s.samples)
        words[F_SCQ] = UInt64(s.seconds)
        words[F_SCW] = UInt64(a.words())
        words[F_ENVS] = UInt64(s.programs)
        words[F_ENVW] = UInt64(2 * a.env.whole(EH_SLOTS))
        words[F_LOSS] = UInt64(s.losses)
        words[F_LOGP] = UInt64(s.log_probs)
        words[F_ADV] = UInt64(s.spread)
        words[F_NORMAL] = UInt64(a.whole(RH_NORMAL))
        words[F_BASE] = UInt64(a.whole(RH_BASE))
        words[F_LALPHA] = UInt64(F_LEN + a.at.alpha)
        words[F_TOP] = UInt64(F_LEN + RH_TOP)
        if a.prior():
            words[F_PRIOR] = UInt64(1)
            words[F_PICK] = UInt64(s.picks)
            words[F_OFF] = UInt64(s.picks + s.batch)
            var levels = s.levels()
            for l in range(4):  # small-loop(the levels)
                words[F_TREE + l] = UInt64(levels[l])
        var uniforms = max(a.words(), 2 * a.env.whole(EH_SLOTS))
        words[F_OWN_U] = UInt64(uniforms)
        words[F_OWN_A] = UInt64(uniforms + a.env.uniforms())
        words[F_OWN_O] = UInt64(uniforms + a.env.uniforms() + a.acts())
        words[F_EPSN] = UInt64(self.falls)
        words[F_GAMMA] = dw(a.numbers[RH_GAMMA])
        words[F_LAMBDA] = dw(a.numbers[RH_LAMBDA])
        words[F_ENT] = dw(a.numbers[RH_ENT])
        words[F_VF] = dw(a.numbers[RH_VF])
        words[F_EPS0] = dw(a.numbers[RH_EPS0])
        words[F_EPS1] = dw(a.numbers[RH_EPS1])
        words[F_SIGMA] = dw(a.numbers[RH_SIGMA])
        words[F_TSIGMA] = dw(a.numbers[RH_TSIGMA])
        words[F_TCLIP] = dw(a.numbers[RH_TCLIP])
        words[F_TENT] = dw(a.numbers[RH_TENT])
        words[F_TAU] = dw(a.numbers[RH_TAU])
        words[F_MAXNORM] = dw(a.numbers[RH_MAXNORM])
        words[F_PALPHA] = dw(a.numbers[RH_PALPHA])
        words[F_PEPS] = dw(a.numbers[RH_PEPS])
        return words^

    def load(mut self, state: WordGiven, count: Int) raises:
        """The first `count` numbers of the record, and the networks' plans in their places."""
        self.c.load(F_LEN, state.address, count, state.wide, state.there)
        self._plans(False)

    def _plans(mut self, cleared: Bool) raises:
        """The plans into their places in the record, or zeros."""
        self._plan(self.a.at.pi, False, cleared)
        if self.a.twice():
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

    def give(mut self, to: WordGiven, walked: Bool) raises:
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
            self._number(RH_ROWS, self._held())
        self._plans(True)
        self.c.give(F_LEN, self.s.total, to.address, True, to.there)
        self.c.finish()

    def close(mut self):
        """The sessions of replayed programs ended; on every way out of a call."""
        for k in range(len(self.asked)):  # small-loop(one of them or none)
            self.asked[k].close()

    def _held(self) -> Int:
        return min(self.told, self.a.whole(RH_CAP))

    # ------------------------------------------------------------ the optimizer
    def rate(mut self, update: Int) raises -> D64:
        """The learning rate of update number `update`."""
        return dw(self.lr.at(update, "learning_rate"))

    def rates(self, critic: Bool, rate: D64) -> Tuple[Int, Int]:
        """`rl_rates` of a network's next step: of an agent with critics `updates` counts theirs, else the one network's."""
        ref a = self.a
        return rl_rates(a.whole(RH_OPT), rate, self.actor_updates + 1 if a.critics and not critic else self.updates + 1, a.numbers[RH_RMS_EPS])

    def gathered(mut self, critic: Bool, samples: Int, gradients: Int, held: Int) raises:
        """A network's gradients by the adjoints that stand in the samples' words, to `gradients`, and what bounds their norm to max_grad_norm, to `held`
        (1 where there is no bound)."""
        ref a = self.a
        var weights = a.q.weights if critic else a.pi.weights
        var layers = a.q.count() if critic else a.pi.count()
        var slots = a.q.slots if critic else a.pi.slots
        var table = self.s.layers_q if critic else self.s.layers_pi
        self.c.run[RC_WEIGHTS](weights, 0, 0, 2 * samples + 28, QuadArgs(table, layers, samples, slots, gradients))
        if a.numbers[RH_MAXNORM] > 0.0:
            var runs = rl_runs(weights)
            self.c.run[RC_SQUARES](runs, 0, 0, weights // runs, QuadArgs(gradients, weights, self.s.room))
            self.c.run[RC_HELD](1, 0, 0, runs + 8, QuadArgs(self.s.room, runs, held))
        else:
            self.c.run[RC_COPY](1, 0, 0, 1, QuadArgs(held, 0, 1))
        self._ticked(3)

    def stepped(mut self, critic: Bool, made: Tuple[Int, Int], gradients: Int, held: Int) raises:
        """One step of a network by gradients that stand at `gradients`, times the word `held`."""
        ref a = self.a
        var weights = a.q.weights if critic else a.pi.weights
        var at = F_LEN + (a.at.q + len(a.q.plan) if critic else a.at.pi + len(a.pi.plan))
        var moments = F_LEN + (a.at.moments_q if critic else a.at.moments_pi)
        var which = a.whole(RH_OPT)
        var q = QuadArgs(0, 0, held, gradients, at, moments, weights, made[0], made[1])
        if which == OP_ADAM:
            self.c.run[RC_STEP, OP_ADAM](weights, 0, 0, 20, q)
        elif which == OP_RMSPROP:
            self.c.run[RC_STEP, OP_RMSPROP](weights, 0, 0, 16, q)
        elif which == OP_RMSPROP_TF:
            self.c.run[RC_STEP, OP_RMSPROP_TF](weights, 0, 0, 16, q)
        else:
            self.c.run[RC_STEP, OP_SGD](weights, 0, 0, 3, q)
        self._ticked(1)

    def descend(mut self, critic: Bool, samples: Int, rate: D64) raises:
        """One step of a network by the adjoints that stand in the samples' words."""
        if self.a.numbers[RH_MAXNORM] > 0.0:
            self.gathered(critic, samples, self.s.gradients, self.s.held)
            self.stepped(critic, self.rates(critic, rate), self.s.gradients, self.s.held)
            return
        var made = self.rates(critic, rate)
        ref a = self.a
        var weights = a.q.weights if critic else a.pi.weights
        var slots = a.q.slots if critic else a.pi.slots
        var at = F_LEN + (a.at.q + len(a.q.plan) if critic else a.at.pi + len(a.pi.plan))
        var moments = F_LEN + (a.at.moments_q if critic else a.at.moments_pi)
        var layers = a.q.count() if critic else a.pi.count()
        var table = self.s.layers_q if critic else self.s.layers_pi
        var which = a.whole(RH_OPT)
        var work = 2 * samples + 28
        var q = QuadArgs(table, layers, samples, slots, at, moments, weights, made[0], made[1])
        if which == OP_ADAM:
            self.c.run[RC_DESCEND, OP_ADAM](weights, 0, 0, work, q)
        elif which == OP_RMSPROP:
            self.c.run[RC_DESCEND, OP_RMSPROP](weights, 0, 0, work, q)
        elif which == OP_RMSPROP_TF:
            self.c.run[RC_DESCEND, OP_RMSPROP_TF](weights, 0, 0, work, q)
        else:
            self.c.run[RC_DESCEND, OP_SGD](weights, 0, 0, work, q)
        self._ticked(1)

    def follow(mut self, critic: Bool, policy: Bool) raises:
        """The soft update of the critics' targets, of the policy's (or the action values'), or of both, in one launch."""
        ref a = self.a
        var n_q = a.q.weights if critic else 0
        var n_pi = a.pi.weights if policy else 0
        var of_q = F_LEN + len(a.q.plan)
        var of_pi = F_LEN + len(a.pi.plan)
        self.c.run[RC_FOLLOW](n_q + n_pi, 0, 0, 4, QuadArgs(of_q + a.at.target_q, of_q + a.at.q, n_q, of_pi + a.at.target_pi, of_pi + a.at.pi))
        self._ticked(1)

    # ------------------------------------------------------------ from a rollout
    def batch(mut self, first: Int, count: Int, order: Int, rows: Int) raises -> Bool:
        """A2C's or PPO's step by the `count` samples from number `first` of an order of the rollout's `rows` (below 0: as they stand). False: the policy
        has moved past target_kl from the rollout's, and no step was made."""
        if self.keeps != 0:
            return self._kept(self.batch_words(first, count, order, rows))
        var rate = self.rate(self.updates + 1)
        if not self.sampled(self.batch_words(first, count, order, rows)):
            return False
        self.descend(False, count, rate)
        self.updates += 1
        return True

    def _kept(mut self, q: QuadArgs) raises -> Bool:
        """`batch` for a caller that goes back through it: the weights and the moments before it, its gradients and their bound are kept (`rl_kept_words`),
        and what it read, in `history`."""
        var weights = self.a.pi.weights
        var place = self.keeps + len(self.history) * rl_kept_words(weights)
        var made = self.rates(False, self.rate(self.updates + 1))
        self.c.run[RC_COPY](weights, 0, 0, 1, QuadArgs(place, F_LEN + self.a.at.pi + len(self.a.pi.plan)))
        self.c.run[RC_COPY](2 * weights, 0, 0, 1, QuadArgs(place + weights, F_LEN + self.a.at.moments_pi))
        self._ticked(2)
        var goes_on = self.sampled(q)
        self.history.append(RlUpdate(q, made[0], made[1], goes_on))
        if goes_on:
            self.gathered(False, q.i1, place + 3 * weights, place + 4 * weights)
            self.stepped(False, made, place + 3 * weights, place + 4 * weights)
            self.updates += 1
        return goes_on

    def batch_words(mut self, first: Int, count: Int, order: Int, rows: Int) raises -> QuadArgs:
        """What the launches over a batch of a rollout read: which samples, where sums are made, and the clip ranges of the next update."""
        var clip = rl_price_word(self.clip.at(self.updates + 1, "clip_range"))
        var value_clip = rl_price_word(self.value_clip.at(self.updates + 1, "clip_range_vf"))
        # (the word 0 is no range; a schedule that has come down to 0 is the range 0, by which no value moves, and the word of -0 says it)
        if self.value_clip.on and value_clip == 0:
            value_clip = Int(dneg(D64_ZERO))
        return QuadArgs(first, count, order, rows, self.s.room, rl_runs(count), clip, value_clip)

    def spread(mut self, q: QuadArgs) raises:
        """The mean and the deviation of a batch's advantages, where they are brought to 0 and 1."""
        if self.a.whole(RH_NORMAL) == 1 and q.i1 > 1:
            self.c.run[RC_MOMENTS](q.i5, 0, 0, 60 * q.i1 // q.i5, q)
            self.c.run[RC_SPREAD](1, 0, 0, q.i5 + 40, q)
            self._ticked(2)

    def sampled(mut self, q: QuadArgs) raises -> Bool:
        """The samples of a batch, their losses and adjoints. False: the policy has moved past target_kl."""
        var count = q.i1
        var work = 3 * self.a.pi.work + 200
        self.spread(q)
        if self.a.kind() == AK_PPO:
            self.c.run[RC_SAMPLE, AK_PPO](count, self.a.own(), 0, work, q)
        else:
            self.c.run[RC_SAMPLE, AK_A2C](count, self.a.own(), 0, work, q)
        self._ticked(1)
        self.last_batch = count
        if self.a.numbers[RH_KL] > 0.0 and self._passed(count):
            return False
        return True

    def _passed(mut self, count: Int) raises -> Bool:
        """Whether the batch's approximate divergence is above 3/2 target_kl: one number comes home."""
        var mean = self.s.log_probs + self.s.batch
        rl_sum_on[Self.C](self.c, self.s.log_probs, 1, count, 1, self.s.room, mean, count)
        rl_counted_home()
        self.queued = 0  # (the read waits for what was queued)
        return dv(self.c.take(mean, 1)[0]) > 1.5 * self.a.numbers[RH_KL]

    def rolled(mut self, steps: Int) raises:
        """The updates a rollout of `steps` steps of each environment pays for: its advantages, and one batch of all (A2C), or n_epochs passes in batches
        of batch_size, each pass in an order of its own (PPO), until the policy has moved past target_kl."""
        var rows = steps * self.s.n
        self.c.run[RC_ROLL_GAE](self.s.n, 0, 0, 14 * steps, QuadArgs(steps, self.s.last))
        if self.a.kind() != AK_PPO:
            _ = self.batch(0, rows, -1, rows)
            return
        var size = self.a.whole(RH_BATCH)
        for _ in range(self.a.whole(RH_NEPOCHS)):  # driver-loop: over the passes
            var goes_on = True
            for first in range(0, rows, size):  # driver-loop: over the batches, each from the weights the one before left
                goes_on = self.batch(first, min(size, rows - first), self.epochs, rows)
                if not goes_on:
                    break
            self.epochs += 1
            if not goes_on:
                break

    # ------------------------------------------------------------ from the ring
    def _prioritized(mut self, held: Int) raises -> Float64:
        """The sums of the priorities of the ring's `held` rows, level by level; the importance weights' exponent, which rises to 1 along a line."""
        var level = 0
        var count = held
        while True:  # driver-loop: over the levels of runs, each of the one below
            var runs = rl_runs(count)
            self.c.run[RC_TREE](runs, 0, 0, 2 * (count // runs), QuadArgs(level, count))
            self._ticked(1)
            level += 1
            count = runs
            if count <= 1:
                break
        var first = self.a.numbers[RH_PBETA]
        var done = self.steps * self.a.whole(RH_N) if self.a.whole(RH_PITERS) > 0 else self.walked
        if done >= self.rises:
            return 1.0
        return first + (1.0 - first) * (Float64(done) / Float64(self.rises))

    def improve(mut self) raises:
        """One gradient step by a batch of the ring."""
        var kind = self.a.kind()
        var size = self.a.whole(RH_BATCH)
        var held = self._held()
        var own = self.a.own()
        var update = self.updates + 1
        var rate = self.rate(update)
        var q = QuadArgs(self.updates, size, self.told, held)
        var work = 4 * (self.a.pi.work + self.a.q.work) + 200
        self.last_batch = size
        if kind == AK_DQN:
            if self.a.prior():
                q.i4 = rl_price_word(self._prioritized(held))
            self.c.run[RC_SAMPLE, AK_DQN](size, own, 0, work, q)
            self.descend(False, size, rate)
            self.updates += 1
            if self.a.prior():
                self.c.run[RC_PRIOR](size, 0, 0, 200 + size, QuadArgs(size))
                self.c.run[RC_TOP](1, 0, 0, size, QuadArgs(size))
                self._ticked(2)
            return
        if kind == AK_SAC:
            self.c.run[RC_SAMPLE, AK_SAC](size, own, 0, work, q)
        else:
            self.c.run[RC_SAMPLE, AK_TD3](size, own, 0, work, q)
        self.descend(True, size, rate)
        self.updates += 1
        if kind == AK_SAC:
            self.c.run[RC_ACTOR, AK_SAC](size, own, 0, work, q)
            self.descend(False, size, rate)
            self.actor_updates += 1
            if self.a.whole(RH_AUTO) == 1:
                self._alpha(size, rate)
            if self.updates % self.a.whole(RH_TARGET) == 0:
                self.follow(True, False)
            return
        if self.updates % self.a.whole(RH_DELAY) == 0:
            self.c.run[RC_ACTOR, AK_TD3](size, own, 0, work, q)
            self.descend(False, size, rate)
            self.actor_updates += 1
            self.follow(True, True)

    def _alpha(mut self, size: Int, rate: D64) raises:
        var which = self.a.whole(RH_OPT)
        var made = rl_rates(which, rate, self.actor_updates, self.a.numbers[RH_RMS_EPS])
        var q = QuadArgs(size, i7=made[0], i8=made[1])
        if which == OP_ADAM:
            self.c.run[RC_ALPHA, OP_ADAM](1, 0, 0, size + 20, q)
        elif which == OP_RMSPROP:
            self.c.run[RC_ALPHA, OP_RMSPROP](1, 0, 0, size + 20, q)
        elif which == OP_RMSPROP_TF:
            self.c.run[RC_ALPHA, OP_RMSPROP_TF](1, 0, 0, size + 20, q)
        else:
            self.c.run[RC_ALPHA, OP_SGD](1, 0, 0, size + 8, q)
        self._ticked(1)

    # ------------------------------------------------------------ the walks
    def _walk_of[KIND: Int](mut self, steps: Int, first_row: Int, evenly: Bool) raises:
        """`steps` steps of every environment: one launch, or, of replayed programs, `steps` rounds of replays."""
        var own = self.a.own()
        var n = self.s.n
        if len(self.asked) == 0:
            self.c.run[RC_WALK, KIND](n, own, 0, steps * (self.a.pi.work + self.a.env.work() + 100),
                                      QuadArgs(self.steps, steps, first_row, self.walked, 1 if evenly else 0, self.s.last))
            self._ticked(1)
            return
        for t in range(steps):  # driver-loop: over the steps of programs that are replayed, each from the states the one before left
            self.c.run[RC_ASK_ACT, KIND](n, own, 0, self.a.pi.work + 200, QuadArgs(self.steps + t, first_row + t * n, self.walked + t * n, 1 if evenly else 0))
            self.asked[0].step[Self.C](self.c)
            self.c.run[RC_ASK_TAKE, KIND](n, own, 0, self.a.pi.work + 60, QuadArgs(self.s.flags, first_row + t * n, RS_RESET))
            self.asked[0].renew[Self.C](self.c, self.s.flags, self.s.seen)
            self._ticked(8)
        # (the values behind the walk, of what is seen now; a ring's agent reads none)
        if not agent_off_policy(self.a.kind()):
            self.c.run[RC_APPRAISE](n, own, 0, self.a.pi.work + 20, QuadArgs(0, self.s.seen, self.s.last))
            self._ticked(1)

    def walk(mut self, steps: Int, first_row: Int, evenly: Bool) raises:
        var kind = self.a.kind()
        if kind == AK_DQN:
            self._walk_of[AK_DQN](steps, first_row, evenly)
        elif kind == AK_A2C or kind == AK_PPO:
            self._walk_of[AK_PPO](steps, first_row, evenly)
        elif kind == AK_SAC:
            self._walk_of[AK_SAC](steps, first_row, evenly)
        else:
            self._walk_of[AK_TD3](steps, first_row, evenly)
        self.steps += steps
        self.walked += steps * self.s.n

    def through(mut self, steps: Int) raises:
        """APG's walk, forward and back: the adjoints of the policy's evaluations in the samples' words."""
        if len(self.asked) == 0:
            self.c.run[RC_THROUGH](self.s.n, self.a.own(), 0, 5 * steps * (self.a.pi.work + self.a.env.work()), QuadArgs(self.steps, steps))
            self._ticked(1)
        else:
            var weight = Float64(1)
            for t in range(steps):  # driver-loop: over the steps, each from the states the one before left
                self.forth[AK_APG](t, RS_ENV, self.steps + t, 0)
                self.c.run[RC_ASK_PAID](self.s.n, 0, 0, 60, QuadArgs(t, self.s.flags, 0, rl_price_word(weight), RS_RESET))
                self.asked[0].renew[Self.C](self.c, self.s.flags, self.s.seen)
                weight *= self.a.numbers[RH_GAMMA]
                self._ticked(8)
            self.back[AK_APG](steps, RS_ENV, self.steps)
        self.steps += steps
        self.walked += steps * self.s.n

    def forth[KIND: Int](mut self, t: Int, kind: Int, place: Int, ended: Int) raises:
        """A step of a walk that is differentiated, of replayed programs; `ended`: the words of the episodes that ended (0: every one goes on)."""
        self.c.run[RC_ASK_FORTH, KIND](self.s.n, self.a.own(), 0, self.a.pi.work + 100, QuadArgs(t, kind, place, ended))
        self.asked[0].step[Self.C](self.c)

    def back[KIND: Int](mut self, steps: Int, kind: Int, first: Int) raises:
        """Back through `steps` steps whose rows stand: each one's pulls of the programs, the policy's sweep, and what is seen of its state."""
        var n = self.s.n
        var ns = self.a.env.whole(EH_NS)
        var na = self.a.env.whole(EH_NA)
        var wide = self.s.wide
        var rows = self.s.rows_at
        self.c.put(self.s.of_states, List[UInt64](length=n * ns, fill=UInt64(0)))
        for behind in range(steps):  # driver-loop: over the steps, the last first, each from the gradient the one behind it left
            var t = steps - 1 - behind
            var row = rows + t * n * wide
            self.asked[0].pull[Self.C](self.c, QuadArgs(row, wide, row + ns, wide, first + t, kind, row + ns + na + 1, wide),
                                       QuadArgs(self.s.of_states, ns, row + ns + na, wide, 1 if self.asked[0].takes_next() else 0),
                                       QuadArgs(self.s.of_states, ns, self.s.of_actions, na))
            self.c.run[RC_ASK_SWEEP, KIND](n, self.a.own(), 0, 3 * self.a.pi.work, QuadArgs(t, self.s.of_actions, self.s.of_seen))
            # (what is seen of the state carries the policy's part back to it)
            self.asked[0].look_back[Self.C](self.c, self.s.of_seen, self.s.of_states)
            self._ticked(16)

    # ------------------------------------------------------------ rounds of learning
    def learn(mut self, rounds: Int) raises:
        """`rounds` walks of n_steps or train_freq steps, and after each the updates it pays for."""
        var n = self.s.n
        var begun = self.a.whole(RH_STEPS) > 0
        if len(self.asked) > 0:
            self.asked[0].begin[Self.C](self.c, not begun, self.s.flags, self.s.seen, RS_RESET)
        else:
            self.c.run[RC_START](n, self.a.own(), 0, self.a.env.whole(EH_RESET_WORK) + 8, QuadArgs(0 if begun else 1))
        var kind = self.a.kind()
        var steps = self.a.whole(RH_FREQ) if agent_off_policy(kind) else self.a.whole(RH_NSTEPS)
        var start = self.a.whole(RH_START)
        for _ in range(rounds):  # driver-loop: over the rounds, each from the weights the one before left
            if kind == AK_APG:
                self.through(steps)
                self.descend(False, steps * n, self.rate(self.updates + 1))
                self.updates += 1
                self.last_batch = n
                continue
            if not agent_off_policy(kind):
                self.walk(steps, 0, False)
                self.rolled(steps)
                continue
            self.walk(steps, self.told, self.told < start)
            var before = self.told
            self.told += steps * n
            if self.told > start:
                for _ in range(self.a.whole(RH_GRADS)):  # driver-loop: over the gradient steps
                    self.improve()
            if kind == AK_DQN and self.told // self.a.whole(RH_TARGET) != before // self.a.whole(RH_TARGET):
                self.follow(False, True)


# ---------------------------------------------------------------- learn, and what it is told


def rl_learn_on[C: WordColumn](var a: RlAgent, state: WordGiven, steps: Int, answers: Int, to: WordGiven, where: String) raises:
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
    var s = AgentWork(a, n, rows, batch, answers, kind == AK_APG)
    var run = AgentRun[C](a^, s, steps, where)
    try:
        run.load(state, held)
        run.learn(rounds)
        run.give(to, True)
    except failed:
        run.close()
        raise failed^
    run.close()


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
    var seen: WordGiven
    var actions: WordGiven
    var rewards: WordGiven
    var ends: WordGiven
    var next_seen: WordGiven

    def __init__(out self, steps: Int, n: Int):
        self.steps = steps
        self.n = n
        self.seen = WordGiven()
        self.actions = WordGiven()
        self.rewards = WordGiven()
        self.ends = WordGiven()
        self.next_seen = WordGiven()


struct RlToldPlaces(ImplicitlyCopyable, Movable):
    """Where the arrays an agent is told stand in a column, from word `at` on, and what they are as a batch of work."""

    var count: Int
    var followed: Int      # the observations behind them: one a transition, or one an environment
    var batch: Int
    var seen: Int
    var actions: Int
    var rewards: Int
    var ends: Int
    var after: Int
    var end: Int

    def __init__(out self, a: RlAgent, g: RlRollout):
        var no = a.env.whole(EH_NO)
        var ring = agent_off_policy(a.kind())
        self.count = g.steps * g.n
        self.followed = self.count if ring else g.n
        self.batch = 1 if ring else (min(a.whole(RH_BATCH), self.count) if a.kind() == AK_PPO else self.count)
        self.seen = 0
        self.actions = self.seen + self.count * no
        self.rewards = self.actions + self.count * a.env.whole(EH_NA)
        self.ends = self.rewards + self.count
        self.after = self.ends + self.count
        self.end = self.after + self.followed * no

    def placed(self, at: Int) -> Self:
        var p = self
        p.seen += at
        p.actions += at
        p.rewards += at
        p.ends += at
        p.after += at
        p.end += at
        return p


def rl_rows_told[C: WordColumn](mut run: AgentRun[C], g: RlRollout, p: RlToldPlaces) raises:
    """The transitions into the ring, or into the rollout's rows, with the values and the log-probabilities of a rollout's."""
    var no = run.a.env.whole(EH_NO)
    var na = run.a.env.whole(EH_NA)
    var kind = run.a.kind()
    var ring = agent_off_policy(kind)
    run.c.load(p.seen, g.seen.address, p.count * no, False, g.seen.there)
    run.c.load(p.actions, g.actions.address, p.count * na, False, g.actions.there)
    run.c.load(p.rewards, g.rewards.address, p.count, False, g.rewards.there)
    run.c.load(p.ends, g.ends.address, p.count, False, g.ends.there)
    run.c.load(p.after, g.next_seen.address, p.followed * no, False, g.next_seen.there)
    var scaled = 1 if agent_has_critic(kind) else 0
    run.c.run[RC_TELL](p.count, 0, 0, 2 * (no + na) + 8, QuadArgs(p.seen, p.actions, p.rewards, p.ends if g.ends.address != 0 else 0,
                                                                  p.after if ring else 0, run.told if ring else 0, 1 if ring else 0, scaled))
    if not ring:
        run.c.run[RC_APPRAISE](p.count + g.n, run.a.own(), 0, run.a.pi.work + 60, QuadArgs(p.count, p.after, run.s.last))


def rl_told_on[C: WordColumn](var a: RlAgent, state: WordGiven, g: RlRollout, answers: Int, to: WordGiven, where: String) raises:
    """Transitions of an environment that lives elsewhere: into the ring, or, of an agent that learns from its rollout, the updates they pay for."""
    var kind = a.kind()
    var ring = agent_off_policy(kind)
    var held = a.total(a.whole(RH_ROWS))
    var p = RlToldPlaces(a, g)
    var s = AgentWork(a, g.n, 0 if ring else p.count, p.batch, answers)
    # the arrays stand behind the call's own parts
    p = p.placed(s.end)
    s.end = p.end
    var run = AgentRun[C](a^, s, 0, where, False)
    run.load(state, held)
    rl_rows_told[C](run, g, p)
    if ring:
        var before = run.told
        run.told += p.count
        if kind == AK_DQN and run.told // run.a.whole(RH_TARGET) != before // run.a.whole(RH_TARGET):
            run.follow(False, True)
    else:
        run.rolled(g.steps)
    run.give(to, False)


def rl_train_on[C: WordColumn](var a: RlAgent, state: WordGiven, updates: Int, answers: Int, to: WordGiven, where: String) raises:
    """`updates` gradient steps on the transitions of the ring, without a step of an environment."""
    var s = AgentWork(a, a.whole(RH_N), 0, a.whole(RH_BATCH), answers)
    var run = AgentRun[C](a^, s, 0, where, False)
    run.load(state, answers)
    for _ in range(updates):  # driver-loop: over the gradient steps, each from the weights the one before left
        run.improve()
    run.give(to, False)
