# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN ENVIRONMENT WHOSE PROGRAMS CALL FUNCTIONS OF THE LIBRARY: no launch can hold such a program, so a step of all environments is a launch that lays out
what the programs read (rl/asked_cells.mojo), one replay of each program over all environments at once, and a launch that takes what they answered. The
replays are optimize/asked_programs.mojo's, as an evolution's are (moo/evolve.mojo): each program in a session of its own, mapped over the environments by
Program.vmap, which says what of it is one launch (a function whose row declares "batched" is); where the session refuses to map one of them every program
is replayed once an environment.

THE STEPS FOLLOW EACH OTHER BY NATURE, and the host drives them: a step is four replays at most beside the reset's two, where an environment of lowered
programs is walked many steps in one launch. Who asks for no such environment pays one compare a call. The draws, the rows and the numbers that are
counted are the walks' own, so nothing but the programs' arithmetic differs: a session's tensors are float32, so a state passes through float32 here.

WHAT COMES HOME: of the steps and of learning nothing; of evaluate_policy one number in LOOK steps, how many episodes still run.

State: none. LIFETIMES: the sessions and the float32 words belong to the call, which closes them after the column's last wait (`close`, on every way
out)."""
from core.d64_words import dw
from core.device_lent import lent_home_counted
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.asked_programs import AskedRuns, LentWords
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from optimize.word_given import WordGiven
from rl.asked_cells import (
    AS_EARNED, AS_END, AS_FIRST, AS_OF_EARNED, AS_OF_SEEN, AS_OF_STEP, AS_OVER, AS_PRICES, AS_ROWS, AS_SEEDS, AS_SEEN, AS_UNIFORMS, AS_VALUE, ask_spot,
)
from rl.env import EP_COUNT, EP_DYNAMICS, EP_RESET, EP_REWARD, EP_SEE, EP_TERMINATION, RlEnv, RlRoom, RlShape, RlStepBar, RlStepped, rl_room_begun
from rl.words import (
    EH_NA, EH_NO, EH_NR, EH_NS, EH_NU, F_AT, F_BESIDE, F_SEE, F_SEEN, RC_ADDED, RC_ASK_BACK, RC_ASK_BEGIN, RC_ASK_LAY, RC_ASK_RENEW, RC_ASK_STEPPED, RC_ASK_SUM,
    RS_ENV, RS_RESET,
)
from usermodel.replay import Lent

#: the steps between two looks at how many episodes of an evaluation still run
comptime LOOK = 64


struct RlAsked(Movable):
    """The replayed programs of one call over n environments, and the room between them and the column."""

    var n: Int
    var ns: Int
    var na: Int
    var nu: Int
    var nr: Int
    var no: Int
    var at: Int                 # the room's first word in the column
    var beside: Bool            # the programs are mapped over the environments
    var files: List[RlShape]
    var runs: AskedRuns
    var which: List[Int]        # each program's place among the replays (-1: there is none)
    var rows: List[LentWords]   # the room's numbers as the session reads them, word for word at the same places

    def __init__(out self, env: RlEnv, n: Int, at: Int, where: String) raises:
        """`at`: the first of the `rl_asked_words` words the call keeps for it."""
        self.n = n
        self.ns = env.whole(EH_NS)
        self.na = env.whole(EH_NA)
        self.nu = env.whole(EH_NU)
        self.nr = env.whole(EH_NR)
        self.no = env.whole(EH_NO)
        self.at = at
        self.beside = n > 1
        self.files = env.files()
        self.runs = AskedRuns()
        self.which = List[Int]()
        self.rows = List[LentWords]()
        self.rows.append(LentWords(List[Float32](), rl_asked_words(env, n)))
        if self.beside:
            try:
                self._opened(where)
                return
            except:
                # (the session refuses to map one of them, or its file is wrong, which is refused below)
                self.runs.close()
                self.beside = False
        try:
            self._opened(where)
        except problem:
            self.runs.close()
            raise problem^

    def _opened(mut self, where: String) raises:
        """Every program in its session. Its variables, what its gradient is asked in, are its first inputs: all but a dynamics' uniforms."""
        self.which.clear()
        for k in range(EP_COUNT):  # small-loop(the programs)
            ref one = self.files[k]
            if one.outputs == 0:
                self.which.append(-1)
                continue
            var variables = 0
            for j in range(len(one.inputs)):  # small-loop(the program's inputs)
                if k != EP_DYNAMICS or j < 2:
                    variables += one.inputs[j]
            if self.beside:
                var mapped = List[Bool](length=len(one.inputs), fill=True)
                self.which.append(self.runs.open_units(one.path, where, self.n * variables, self.n, mapped))
            else:
                self.which.append(self.runs.open(one.path, where, variables))

    def has(self, program: Int) -> Bool:
        return self.which[program] >= 0

    def takes_next(self) -> Bool:
        """Whether the reward asks for the next state."""
        return len(self.files[EP_REWARD].inputs) == 3

    def spot(self, part: Int) -> Int:
        """Where a part of the room begins in it."""
        return ask_spot(part, self.n, self.ns, self.na, self.no, max(self.nu, self.nr))

    def frame(self, mut words: List[UInt64], seen: Int):
        """The frame's words of the replays; `seen`: where the column keeps what each environment sees now."""
        words[F_AT] = UInt64(self.at)
        words[F_BESIDE] = UInt64(1 if self.beside else 0)
        words[F_SEEN] = UInt64(seen)
        words[F_SEE] = UInt64(1 if self.has(EP_SEE) else 0)

    # ------------------------------------------------------------ between the column and the session
    def _out[C: WordColumn](self, mut c: C, part: Int, count: Int) raises:
        """`count` numbers of a part, rounded to float32, to where the session reads them."""
        var first = self.spot(part)
        c.give(self.at + first, count, self.rows[0].base() + 4 * first, False, not MEMBER_ROUTE_COLUMN_HOST)

    def _home[C: WordColumn](self, mut c: C, part: Int, count: Int) raises:
        """And back to the column."""
        var first = self.spot(part)
        c.load(self.at + first, self.rows[0].base() + 4 * first, count, False, not MEMBER_ROUTE_COLUMN_HOST)

    def _lent(self, word: Int) -> Lent:
        return Lent(self.rows[0].base(), word)

    def _rows(self) -> Int:
        return 2 * self.ns + self.na

    def _valued(self, program: Int, point: Int, point_wide: Int, args: Int, args_wide: Int, answer: Int, answer_wide: Int) raises:
        """A program's values: one replay, or one an environment, whose numbers then stand `*_wide` words apart."""
        for e in range(1 if self.beside else self.n):  # driver-loop: over the environments of programs the session does not map (else one replay)
            self.runs.value(self.which[program], self._lent(point + e * point_wide), self._lent(args + e * args_wide),
                            self._lent(answer + e * answer_wide))

    def _pulled(self, program: Int, point: Int, point_wide: Int, args: Int, args_wide: Int, seeds: Int, seeds_wide: Int, to: Int, to_wide: Int) raises:
        """Of the gradients in a program's values those in its variables: one recorded replay, or one an environment."""
        for e in range(1 if self.beside else self.n):  # driver-loop: over the environments of programs the session does not map (else one replay)
            self.runs.pulls(self.which[program], self._lent(point + e * point_wide), self._lent(args + e * args_wide),
                            self._lent(self.spot(AS_VALUE) + e * seeds_wide), self._lent(seeds + e * seeds_wide), 0, self._lent(to + e * to_wide), 0, 1)

    def _next(self) -> Int:
        """The first next state."""
        return (self.n if self.beside else 1) * (self.ns + self.na)

    # ------------------------------------------------------------ a step
    def _dynamics[C: WordColumn](self, mut c: C) raises:
        """The next states of the rows laid out, beside them in the session's words."""
        self._out[C](c, AS_ROWS, self.n * self._rows())
        self._out[C](c, AS_UNIFORMS, self.n * self.nu)
        self._valued(EP_DYNAMICS, 0, self._rows(), self.spot(AS_UNIFORMS), self.nu, self._next(), self._rows())

    def step[C: WordColumn](self, mut c: C) raises:
        """The next states, the rewards, the ends and what is seen after the step of the rows laid out, into the room."""
        self._dynamics[C](c)
        self._valued(EP_REWARD, 0, self._rows(), 0, 0, self.spot(AS_EARNED), 1)
        if self.has(EP_TERMINATION):
            self._valued(EP_TERMINATION, self._next(), self._rows(), 0, 0, self.spot(AS_OVER), 1)
        if self.has(EP_SEE):
            self._valued(EP_SEE, self._next(), self._rows(), 0, 0, self.spot(AS_SEEN), self.no)
            self._home[C](c, AS_SEEN, self.n * self.no)
        self._home[C](c, AS_ROWS, self.n * self._rows())
        self._home[C](c, AS_EARNED, self.n)
        if self.has(EP_TERMINATION):
            self._home[C](c, AS_OVER, self.n)

    def reset[C: WordColumn](self, mut c: C) raises:
        """The first states of the uniforms laid out, into the room."""
        self._out[C](c, AS_UNIFORMS, self.n * self.nr)
        self._valued(EP_RESET, self.spot(AS_UNIFORMS), self.nr, 0, 0, self.spot(AS_FIRST), self.ns)
        self._home[C](c, AS_FIRST, self.n * self.ns)

    def look[C: WordColumn](self, mut c: C, seen: Int) raises:
        """What is seen of the states laid out, to word `seen` on; nothing where the state is what is seen."""
        if not self.has(EP_SEE):
            return
        self._out[C](c, AS_ROWS, self.n * self._rows())
        self._valued(EP_SEE, 0, self._rows(), 0, 0, self.spot(AS_SEEN), self.no)
        c.load(seen, self.rows[0].base() + 4 * self.spot(AS_SEEN), self.n * self.no, False, not MEMBER_ROUTE_COLUMN_HOST)

    def never_over[C: WordColumn](self, mut c: C) raises:
        """The rows' next states and the ends at 0 before the first step: words that are laid out or read before a program writes them, or that none does."""
        c.put(self.at, List[UInt64](length=self.n * self._rows(), fill=UInt64(0)))
        c.put(self.at + self.spot(AS_OVER), List[UInt64](length=self.n, fill=UInt64(0)))

    def begin[C: WordColumn](self, mut c: C, first: Bool, flags: Int, seen: Int, kind: Int) raises:
        """Before a walk: the sums of the call at 0, the first episodes begun (`first`), and what every environment sees, to `seen`. `flags`: a word an
        environment; `kind`: the resets' streams."""
        self.never_over[C](c)
        c.run[RC_ASK_BEGIN](self.n, 0, 0, 40 * max(self.nr, 1), QuadArgs(1 if first else 0, flags, kind, -1))
        self.renew[C](c, flags, seen)

    def renew[C: WordColumn](self, mut c: C, flags: Int, seen: Int) raises:
        """The episodes whose flags are set begun, by the uniforms laid out, and what every environment sees."""
        self.reset[C](c)
        c.run[RC_ASK_RENEW](self.n, 0, 0, 4 * self.ns, QuadArgs(flags, 0))
        self.look[C](c, seen)

    # ------------------------------------------------------------ the pulls
    def pull_seen[C: WordColumn](self, mut c: C, at_next: Bool, seeds: Int) raises:
        """Of the gradients at word `seeds` in what is seen of the states, or (`at_next`) of the next states, of the rows that stand in the session's words
        those in the states, to AS_OF_SEEN of the room."""
        c.give(seeds, self.n * self.no, self.rows[0].base() + 4 * self.spot(AS_SEEDS), False, not MEMBER_ROUTE_COLUMN_HOST)
        self._pulled(EP_SEE, self._next() if at_next else 0, self._rows(), 0, 0, self.spot(AS_SEEDS), self.no, self.spot(AS_OF_SEEN), self.ns)
        self._home[C](c, AS_OF_SEEN, self.n * self.ns)

    def pull_reward[C: WordColumn](self, mut c: C) raises:
        """Of the prices laid out the gradients in the states, the actions and the next states, to AS_OF_EARNED."""
        self._out[C](c, AS_PRICES, self.n)
        self._pulled(EP_REWARD, 0, self._rows(), 0, 0, self.spot(AS_PRICES), 1, self.spot(AS_OF_EARNED), self._rows())
        self._home[C](c, AS_OF_EARNED, self.n * self._rows())

    def pull_step[C: WordColumn](self, mut c: C) raises:
        """Of the gradients in the next states, AS_SEEDS of the column, those in the states and the actions, to AS_OF_STEP."""
        self._out[C](c, AS_SEEDS, self.n * self.ns)
        self._pulled(EP_DYNAMICS, 0, self._rows(), self.spot(AS_UNIFORMS), self.nu, self.spot(AS_SEEDS), self.ns, self.spot(AS_OF_STEP), self._rows())
        self._home[C](c, AS_OF_STEP, self.n * self._rows())

    def pull[C: WordColumn](self, mut c: C, lay: QuadArgs, sum: QuadArgs, back: QuadArgs, seeds: Int = 0) raises:
        """A step back: the rows by RC_ASK_LAY's `lay`, the gradients in the next states by RC_ASK_SUM's `sum`, those in the states and the actions by
        RC_ASK_BACK's `back`. `seeds`: where the gradients in what is seen of the next states stand, whose program is then pulled first (0: none)."""
        c.run[RC_ASK_LAY](self.n, 0, 0, 8 * (self.ns + self.na) + 40 * self.nu, lay)
        self._dynamics[C](c)
        if seeds != 0:
            self.pull_seen[C](c, True, seeds)
        self.pull_reward[C](c)
        c.run[RC_ASK_SUM](self.n, 0, 0, 6 * self.ns, sum)
        self.pull_step[C](c)
        c.run[RC_ASK_BACK](self.n, 0, 0, 4 * (self.ns + self.na), back)

    def look_back[C: WordColumn](self, mut c: C, seeds: Int, into: Int) raises:
        """Of the gradients at word `seeds` in what is seen of the states of the rows that stand, those in the states, added to the numbers at `into`."""
        var made = seeds
        if self.has(EP_SEE):
            self.pull_seen[C](c, False, seeds)
            made = self.at + self.spot(AS_OF_SEEN)
        c.run[RC_ADDED](self.n * self.ns, 0, 0, 1, QuadArgs(into, made))

    def close(mut self):
        """The sessions ended; what the programs' own functions moved is noted on the process's count first."""
        try:
            self.runs.count_crossings()
        except:
            pass  # (a count: the answers stand without it)
        self.runs.close()


def rl_asked_words(env: RlEnv, n: Int) -> Int:
    """The words of the room of n environments; none of an environment whose programs run inside a launch."""
    if not env.asked():
        return 0
    return ask_spot(AS_END, n, env.whole(EH_NS), env.whole(EH_NA), env.whole(EH_NO), env.uniforms())


# ---------------------------------------------------------------- stepping by hand


def _begun[C: WordColumn](mut c: C, env: RlEnv, asked: RlAsked, s: RlRoom, n: Int, seed: UInt64) raises:
    """`rl_room_begun`, and the frame's words of the replays."""
    rl_room_begun[C](c, env, s, n, seed)
    var words = List[UInt64](length=F_SEEN + 1, fill=UInt64(0))
    asked.frame(words, 0)
    c.put(F_AT, [words[F_AT], words[F_BESIDE], words[F_SEEN]])
    c.put(F_SEE, List[UInt64](length=1, fill=words[F_SEE]))
    asked.never_over[C](c)


def rl_asked_reset_on[C: WordColumn](env: RlEnv, n: Int, seed: UInt64, episode: Int, states: WordGiven, seen: WordGiven, where: String) raises:
    """rl/env.mojo `rl_reset_on` of an environment whose programs are replayed."""
    var s = RlRoom(env, n)
    var asked = RlAsked(env, n, s.end, where)
    try:
        var c = C(s.end + rl_asked_words(env, n), 1)
        _begun[C](c, env, asked, s, n, seed)
        c.run[RC_ASK_BEGIN](n, 0, 0, 40 * max(asked.nr, 1), QuadArgs(0, 0, RS_RESET, episode))
        asked.reset[C](c)
        c.run[RC_ASK_RENEW](n, 0, 0, 2 * asked.ns, QuadArgs(0, 1))
        asked.look[C](c, s.end + asked.spot(AS_SEEN))
        c.run[RC_ASK_STEPPED](n, 0, 0, 4 * asked.ns, QuadArgs(s.states, s.after, s.seen, 0, 0, 0, 1))
        c.give(s.after, n * (asked.ns + 1), states.address, False, states.there)
        c.give(s.seen, n * asked.no, seen.address, False, seen.there)
        c.finish()
    except failed:
        asked.close()
        raise failed^
    asked.close()


def rl_asked_step_on[C: WordColumn](env: RlEnv, n: Int, seed: UInt64, step: Int, states: WordGiven, actions: WordGiven, to: RlStepped,
                                    where: String) raises:
    """`rl_step_on` of such an environment."""
    var s = RlRoom(env, n)
    var asked = RlAsked(env, n, s.end, where)
    try:
        var c = C(s.end + rl_asked_words(env, n), 1)
        _begun[C](c, env, asked, s, n, seed)
        c.load(s.states, states.address, n * (asked.ns + 1), False, states.there)
        c.load(s.actions, actions.address, n * asked.na, False, actions.there)
        c.run[RC_ASK_LAY](n, 0, 0, 8 * (asked.ns + asked.na) + 40 * asked.nu, QuadArgs(s.states, asked.ns + 1, s.actions, asked.na, step, RS_ENV))
        asked.step[C](c)
        c.run[RC_ASK_STEPPED](n, 0, 0, 4 * asked.ns, QuadArgs(s.states, s.after, s.seen, s.rewards, s.ended, s.late))
        to.give[C](c, env, s, n)
    except failed:
        asked.close()
        raise failed^
    asked.close()


def rl_asked_step_bar_on[C: WordColumn](env: RlEnv, n: Int, seed: UInt64, step: Int, states: WordGiven, actions: WordGiven, g: RlStepBar,
                                        where: String) raises:
    """`rl_step_bar_on` of such an environment: the pulls of its programs, each by the rules of the functions it calls."""
    var s = RlRoom(env, n)
    var back = s.end
    var turned = back + n * (env.whole(EH_NS) + 1)
    var room = turned + n * env.whole(EH_NA)
    var asked = RlAsked(env, n, room, where)
    try:
        var c = C(room + rl_asked_words(env, n), 1)
        _begun[C](c, env, asked, s, n, seed)
        c.load(s.states, states.address, n * (asked.ns + 1), False, states.there)
        c.load(s.actions, actions.address, n * asked.na, False, actions.there)
        g.load[C](c, env, s, n)
        var sees = asked.has(EP_SEE)
        asked.pull[C](c, QuadArgs(s.states, asked.ns + 1, s.actions, asked.na, step, RS_ENV, s.rewards, 1),
                      QuadArgs(s.after, asked.ns + 1, 0, 0, 1 if asked.takes_next() else 0, 1 if sees else 0, s.seen),
                      QuadArgs(back, asked.ns + 1, turned, asked.na, s.after), s.seen if sees else 0)
        c.give(back, n * (asked.ns + 1), g.in_states.address, False, g.in_states.there)
        c.give(turned, n * asked.na, g.in_actions.address, False, g.in_actions.there)
        c.finish()
    except failed:
        asked.close()
        raise failed^
    asked.close()


def rl_price_word(weight: Float64) -> Int:
    """A float64 number as the whole number a launch takes by value; `weight` at least 0."""
    return Int(dw(weight))


def rl_counted_home() raises:
    """One number that came home, on the process's count."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        lent_home_counted()
