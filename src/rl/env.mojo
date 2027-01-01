# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN ENVIRONMENT AS AN ARRAY (rl/words.mojo AN ENVIRONMENT): made from a caller's saved programs or a ready one's, read back by every call that steps it,
and the launches of reset_env, step_env and its gradient.

ITS PROGRAMS RUN INSIDE A LAUNCH, a thread an environment. Where one of them calls functions of the library none can: the record then holds the files and
the sizes of all of them, and each is replayed for every environment at once (rl/asked.mojo). The record is a few hundred numbers, which the host reads
once a call. No state."""
from autograd.program_literals import ProgramLiterals
from core.d64_words import dv, dw
from optimize.asked_programs import AskedProgram, asked_calls
from optimize.fn_shared import opt_objective_plan_wide
from optimize.program_work import program_work
from optimize.quad_words import QuadArgs
from optimize.stepper_call import stepper_wrong
from optimize.word_column import WordColumn
from optimize.word_given import WordGiven
from rl.words import (
    EH_ASKED, EH_BOUNDED, EH_LEN, EH_LIMIT, EH_MAGIC, EH_NA, EH_ND, EH_NO, EH_NR, EH_NS, EH_NU, EH_RESET_AT, EH_RESET_LEN, EH_RESET_WORK, EH_SEE_AT,
    EH_SEE_LEN, EH_SEE_WORK, EH_SLOTS, EH_STEP_AT, EH_STEP_LEN, EH_STEP_WORK, ENV_MAGIC, F_BOUNDED, F_HIGH, F_LEN, F_LIMIT, F_LOW, F_N, F_NA, F_ND, F_NO,
    F_NR, F_NS, F_NU, F_OWN_O, F_OWN_U, F_RESET, F_SEE, F_SEED, F_STEP, RC_ENV_BACK, RC_ENV_RESET, RC_ENV_STEP,
)
from usermodel.arith import int_word, int_word64, word_int
from usermodel.lower import um_plan_header, um_widen_plan
from usermodel.packing import plan_begun, plan_ended, plan_instruction
from usermodel.words import (
    UH_CONST, UH_D, UH_INST, UH_NIN, UH_OUT, UH_OUTN, UH_SLOTS, UI_A, UI_B, UI_DST, UI_F, UI_WORDS, UO_COPY, uh_in_size, uh_in_slot,
)

comptime _MOST_SIZE = 1000000

#: the programs of an environment, in the order of a request's handles and of a replayed environment's files
comptime EP_DYNAMICS = 0
comptime EP_REWARD = 1
comptime EP_RESET = 2
comptime EP_TERMINATION = 3
comptime EP_SEE = 4
comptime EP_COUNT = 5


# ---------------------------------------------------------------- a program's words as numbers


def _is_number(e: Int, first: Int, constants: Int) -> Bool:
    """Whether word e of a plan is a number and no integer: an instruction's immediate, or a constant."""
    return e >= constants or (e >= first and (e - first) % UI_WORDS == UI_F)


def _plan_into(mut numbers: List[Float64], plan: List[UInt64]):
    """A plan's words behind `numbers`, each as the number it is."""
    var first = word_int(plan[UH_INST])
    var constants = word_int(plan[UH_CONST])
    for e in range(len(plan)):  # admission: a program's words, once an environment
        numbers.append(dv(plan[e]) if _is_number(e, first, constants) else Float64(word_int(plan[e])))


def _plan_from(mut plans: List[UInt64], numbers: List[Float64], at: Int, count: Int):
    """`_plan_into` turned back, behind `plans`."""
    var first = Int(numbers[at + UH_INST])
    var constants = Int(numbers[at + UH_CONST])
    for e in range(count):  # admission: a program's words, once a call
        plans.append(dw(numbers[at + e]) if _is_number(e, first, constants) else int_word64(Int(numbers[at + e])))


struct RlProgram(Movable):
    """One program of an environment: its plan, and what of it is rounded to float32 there."""

    var plan: List[Float32]
    var wide: ProgramLiterals

    def __init__(out self):
        self.plan = List[Float32]()
        self.wide = ProgramLiterals()

    def __init__(out self, var plan: List[Float32], var wide: ProgramLiterals):
        self.plan = plan^
        self.wide = wide^

    def head(self, field: Int) -> Int:
        return um_plan_header(self.plan, field)

    def shape(self) -> RlShape:
        """What it takes and answers."""
        var made = RlShape()
        if len(self.plan) > 0:
            for k in range(self.head(UH_NIN)):  # small-loop(the program's inputs)
                made.inputs.append(self.head(uh_in_size(k)))
            made.outputs = self.head(UH_OUTN)
        return made^


struct RlShape(Copyable, Movable):
    """The numbers of each input of a program and of its answer (0: there is no such program), and, of a replayed one, its file."""

    var inputs: List[Int]
    var outputs: Int
    var path: String

    def __init__(out self):
        self.inputs = List[Int]()
        self.outputs = 0
        self.path = String("")


def rl_program_of(handle: Int, name: String, where: String) raises -> RlProgram:
    """A caller's program, by the handle of its UserObjective."""
    _given(handle, name, where)
    var wide = ProgramLiterals()
    var plan = opt_objective_plan_wide(handle, where, stepper_wrong(name), wide)
    return RlProgram(plan^, wide^)


def _given(handle: Int, name: String, where: String) raises:
    if handle == 0:
        raise Error("TypeError: " + where + ": " + name + " must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program")


def rl_asks(handles: List[Int]) raises -> Bool:
    """Whether one of an environment's programs calls functions of the library."""
    for k in range(len(handles)):  # small-loop(the programs)
        if asked_calls(handles[k]):
            return True
    return False


def rl_file_of(handle: Int, name: String, needed: Bool, where: String) raises -> RlShape:
    """The file and the sizes of a caller's program that is replayed; of one that was not given (`needed`: refused) none."""
    var made = RlShape()
    if handle == 0 and not needed:
        return made^
    _given(handle, name, where)
    var asked = AskedProgram(handle, name, where)
    made.inputs = asked.inputs.copy()
    made.outputs = asked.outputs
    made.path = asked.path.copy()
    return made^


# ---------------------------------------------------------------- what fits together


def _step_fits(dynamics: RlShape, reward: RlShape, termination: RlShape, where: String) raises:
    """Refuses a dynamics, a reward and a termination whose sizes do not fit one another."""
    var inputs = len(dynamics.inputs)
    var ns = dynamics.outputs
    if inputs < 2 or inputs > 3 or dynamics.inputs[0] != ns:
        raise Error("ValueError: " + where + ": the program of dynamics takes the state, the action and, if it draws, uniforms, and answers the next state, "
                    + "as many numbers as its first input")
    var na = dynamics.inputs[1]
    var takes = len(reward.inputs)
    var suits = takes == 2 or takes == 3
    if suits:
        suits = reward.inputs[0] == ns and reward.inputs[1] == na and (takes == 2 or reward.inputs[2] == ns)
    if not suits or reward.outputs != 1:
        raise Error("ValueError: " + where + ": the program of reward takes the state of " + String(ns) + " numbers, the action of " + String(na)
                    + " and, if it asks for it, the next state, and answers one number")
    if termination.outputs > 0:
        if len(termination.inputs) != 1 or termination.inputs[0] != ns or termination.outputs != 1:
            raise Error("ValueError: " + where + ": the program of termination takes the next state, " + String(ns)
                        + " numbers, and answers one, above 0 where the episode ends")


def _rest_fits(ns: Int, na: Int, reset: RlShape, see: RlShape, n_actions: Int, low: List[Float64], high: List[Float64], where: String) raises -> Int:
    """Refuses a reset, an observation and bounds that do not fit a step of `ns` and `na` numbers; the numbers of an observation."""
    if len(reset.inputs) != 1:
        raise Error("ValueError: " + where + ": the program of reset takes one input, the uniforms the first state is made of")
    if reset.outputs != ns:
        raise Error("ValueError: " + where + ": the program of reset answers a state of " + String(reset.outputs) + " numbers, that of dynamics takes one of "
                    + String(ns))
    if n_actions > 0 and na != 1:
        raise Error("ValueError: " + where + ": with n_actions the second input of the program of dynamics is one number, the action's, got " + String(na))
    var no = ns
    if see.outputs > 0:
        no = see.outputs
        if len(see.inputs) != 1 or see.inputs[0] != ns:
            raise Error("ValueError: " + where + ": the program of observation takes one input, the state of " + String(ns) + " numbers")
    if ns > _MOST_SIZE or no > _MOST_SIZE or na > _MOST_SIZE:
        raise Error("ValueError: " + where + ": a state, an observation or an action holds more than 1000000 numbers")
    if n_actions > 0 and len(low) + len(high) > 0:
        raise Error("ValueError: " + where + ": action_low and action_high bound an action that is numbers; the n_actions numbered ones have none")
    if (len(low) > 0) != (len(high) > 0):
        raise Error("ValueError: " + where + ": give action_low and action_high together")
    if len(low) > 0 and ((len(low) != na and len(low) != 1) or (len(high) != na and len(high) != 1)):
        raise Error("ValueError: " + where + ": action_low and action_high must hold a number, or one for each of the action's " + String(na))
    return no


# ---------------------------------------------------------------- one program of a step


struct _Joiner(Movable):
    """A program being put together out of whole ones: their instructions behind one another, each with words and constants of its own."""

    var plan: List[Float32]
    var wide: ProgramLiterals
    var constants: List[Float32]
    var at: Int                    # the next free word of an evaluation
    var wide_constants: List[Int]  # the constants that float32 rounded, and their numbers
    var wide_values: List[Float64]

    def __init__(out self, sizes: List[Int], mut slots: List[Int]):
        self.plan = plan_begun(sizes, slots)
        self.wide = ProgramLiterals()
        self.constants = List[Float32]()
        self.at = slots[len(sizes)]
        self.wide_constants = List[Int]()
        self.wide_values = List[Float64]()

    def copied(mut self, source: Int, count: Int, dst: Int, spread: Int = 1):
        """`count` numbers from reference `source` on to word `dst`; `spread` 0: the one number, `count` times."""
        plan_instruction(self.plan, UO_COPY, dst, source, 0, 1, count, 0, 0, spread, 0, 0)

    def join(mut self, p: RlProgram, sources: List[Int]) -> Int:
        """A whole program behind what stands, its input k the numbers from reference sources[k] on. Where its answer begins."""
        var base = self.at
        var behind = len(self.constants)
        for k in range(p.head(UH_NIN)):  # small-loop(the program's inputs)
            self.copied(sources[k], p.head(uh_in_size(k)), base + p.head(uh_in_slot(k)))
        var first = p.head(UH_INST)
        var consts = p.head(UH_CONST)
        var moved = len(self.plan) - first
        for e in range(first, consts):  # admission: a program's instructions, once an environment
            var field = (e - first) % UI_WORDS
            if field == UI_DST or field == UI_A or field == UI_B:
                var r = word_int(p.plan[e])
                self.plan.append(int_word(r + base if r >= 0 else r - behind))
            else:
                self.plan.append(p.plan[e])
        for e in range(consts, len(p.plan)):  # admission: its constants
            self.constants.append(p.plan[e])
        for k in range(len(p.wide.at)):  # admission: the numbers float32 rounded
            if p.wide.at[k] < consts:
                self.wide.at.append(p.wide.at[k] + moved)
                self.wide.value.append(p.wide.value[k])
            else:
                self.wide_constants.append(p.wide.at[k] - consts + behind)
                self.wide_values.append(p.wide.value[k])
        self.at += p.head(UH_SLOTS)
        var answer = p.head(UH_OUT)
        return answer + base if answer >= 0 else answer - behind

    def ended(mut self, answer: Int, count: Int) -> RlProgram:
        """The whole program, whose answer is the `count` words from `answer` on."""
        var consts = len(self.plan)
        plan_ended(self.plan, answer, self.at, 1, count, self.constants)
        for k in range(len(self.wide_constants)):  # small-loop(the constants float32 rounded)
            self.wide.at.append(consts + self.wide_constants[k])
            self.wide.value.append(self.wide_values[k])
        var plan = List[Float32]()
        var wide = ProgramLiterals()
        swap(plan, self.plan)
        swap(wide, self.wide)
        return RlProgram(plan^, wide^)


def rl_step_program(dynamics: RlProgram, reward: RlProgram, termination: RlProgram, where: String) raises -> RlProgram:
    """The program of a step, (state, action, uniforms) -> (next state, reward, end), out of the caller's: the dynamics' (state, action and, where it takes
    a third input, uniforms), the reward's (state, action and, where it takes a third, the next state) and the termination's (the next state; of no words:
    the episode never ends by itself)."""
    _step_fits(dynamics.shape(), reward.shape(), termination.shape(), where)
    var ns = dynamics.head(UH_OUTN)
    var na = dynamics.head(uh_in_size(1))
    var sizes: List[Int] = [ns, na]
    if dynamics.head(UH_NIN) == 3:
        sizes.append(dynamics.head(uh_in_size(2)))
    var slots = List[Int]()
    var joiner = _Joiner(sizes, slots)
    var answer = joiner.at
    joiner.at += ns + 2
    var after = joiner.join(dynamics, slots)
    joiner.copied(after, ns, answer)
    var sources: List[Int] = [slots[0], slots[1], answer]
    var earned = joiner.join(reward, sources)
    joiner.copied(earned, 1, answer + ns)
    if len(termination.plan) > 0:
        var next_state: List[Int] = [answer]
        var over = joiner.join(termination, next_state)
        joiner.copied(over, 1, answer + ns + 1)
    else:
        joiner.constants.append(Float32(0))
        joiner.copied(-len(joiner.constants), 1, answer + ns + 1, 0)
    return joiner.ended(answer, ns + 2)


# ---------------------------------------------------------------- the record


struct RlEnv(Movable):
    """An environment's record on the host."""

    var numbers: List[Float64]

    def __init__(out self, var numbers: List[Float64]):
        self.numbers = numbers^

    def whole(self, field: Int) -> Int:
        return Int(self.numbers[field])

    def asked(self) -> Bool:
        """Whether its programs are replayed (rl/asked.mojo)."""
        return self.whole(EH_ASKED) == 1

    def files(self) raises -> List[RlShape]:
        """The programs of a replayed environment, EP_COUNT of them."""
        var made = List[RlShape]()
        var at = self.whole(EH_STEP_AT)
        for _ in range(EP_COUNT):  # small-loop(the programs)
            var one = RlShape()
            one.outputs = self.whole(at)
            var inputs = self.whole(at + 1)
            var count = self.whole(at + 2)
            at += 3
            for k in range(inputs):  # small-loop(the program's inputs)
                one.inputs.append(self.whole(at + k))
            at += inputs
            var bytes = List[UInt8](capacity=count)
            for k in range(count):  # small-loop(a path's bytes)
                bytes.append(UInt8(self.whole(at + k)))
            at += count
            one.path = String(from_utf8=Span(bytes))
            made.append(one^)
        return made^

    def plan_words(self) -> Int:
        """The words of `plans`."""
        if self.asked():
            return 0
        return self.whole(EH_STEP_LEN) + self.whole(EH_RESET_LEN) + self.whole(EH_SEE_LEN)

    def plans(self) -> List[UInt64]:
        """The programs' plans, one behind another: none of a replayed environment."""
        var words = List[UInt64]()
        if self.asked():
            return words^
        words.reserve(self.plan_words())
        _plan_from(words, self.numbers, self.whole(EH_STEP_AT), self.whole(EH_STEP_LEN))
        _plan_from(words, self.numbers, self.whole(EH_RESET_AT), self.whole(EH_RESET_LEN))
        if self.whole(EH_SEE_AT) > 0:
            _plan_from(words, self.numbers, self.whole(EH_SEE_AT), self.whole(EH_SEE_LEN))
        return words^

    def bounds(self) -> List[UInt64]:
        """The lowest and the highest action, as words."""
        var words = List[UInt64]()
        for j in range(2 * self.whole(EH_NA)):  # small-loop(the action's numbers)
            words.append(dw(self.numbers[EH_LEN + j]))
        return words^

    def fill(self, mut words: List[UInt64], bounds_at: Int, plans_at: Int):
        """The frame's words of an environment whose bounds and plans stand at these words of the column."""
        words[F_NS] = UInt64(self.whole(EH_NS))
        words[F_NO] = UInt64(self.whole(EH_NO))
        words[F_NA] = UInt64(self.whole(EH_NA))
        words[F_ND] = UInt64(self.whole(EH_ND))
        words[F_NU] = UInt64(self.whole(EH_NU))
        words[F_NR] = UInt64(self.whole(EH_NR))
        words[F_LIMIT] = UInt64(self.whole(EH_LIMIT))
        words[F_LOW] = UInt64(bounds_at)
        words[F_HIGH] = UInt64(bounds_at + self.whole(EH_NA))
        words[F_BOUNDED] = UInt64(self.whole(EH_BOUNDED))
        if self.asked():
            return
        words[F_STEP] = UInt64(plans_at)
        words[F_RESET] = UInt64(plans_at + self.whole(EH_STEP_LEN))
        words[F_SEE] = UInt64(plans_at + self.whole(EH_STEP_LEN) + self.whole(EH_RESET_LEN) if self.whole(EH_SEE_AT) > 0 else 0)

    def uniforms(self) -> Int:
        """The most uniforms a step or a reset takes."""
        return max(self.whole(EH_NU), self.whole(EH_NR))

    def inputs(self) -> Int:
        """The numbers a step takes."""
        return self.whole(EH_NS) + self.whole(EH_NA) + self.whole(EH_NU)

    def work(self) -> Int:
        """The operations of one step and of what is seen after it."""
        return self.whole(EH_STEP_WORK) + self.whole(EH_SEE_WORK) + 8


def rl_env_of(var numbers: List[Float64], where: String) raises -> RlEnv:
    """The environment a record is; one that is none is refused."""
    var refusal = String("TypeError: ") + where + ": env must be an environment of mojolearn.rl (Env or make), or the float64 array one holds"
    if len(numbers) < EH_LEN or numbers[EH_MAGIC] != Float64(ENV_MAGIC):
        raise Error(refusal)
    for k in range(EH_LEN):  # small-loop(the settings)
        if not (numbers[k] >= 0.0 and numbers[k] <= 2147483647.0):
            raise Error(refusal)
    var made = RlEnv(numbers^)
    var total = EH_LEN + 2 * made.whole(EH_NA) + made.whole(EH_STEP_LEN) + made.whole(EH_RESET_LEN) + made.whole(EH_SEE_LEN)
    if total != len(made.numbers):
        raise Error(refusal)
    return made^


def _record_begun(ns: Int, no: Int, na: Int, n_actions: Int, low: List[Float64], high: List[Float64], limit: Int, where: String) raises -> List[Float64]:
    """The settings and the bounds of a record."""
    var numbers = List[Float64](length=EH_LEN + 2 * na, fill=0.0)
    for j in range(na):  # small-loop(the action's numbers)
        if len(low) == 0:
            break
        var least = low[j if len(low) > 1 else 0]
        var most = high[j if len(high) > 1 else 0]
        if not (least < most) or least - least != 0.0 or most - most != 0.0:
            raise Error("ValueError: " + where + ": action_low must be below action_high, both finite, got " + String(least) + " and " + String(most))
        numbers[EH_LEN + j] = least
        numbers[EH_LEN + na + j] = most
    numbers[EH_MAGIC] = Float64(ENV_MAGIC)
    numbers[EH_NS] = Float64(ns)
    numbers[EH_NO] = Float64(no)
    numbers[EH_NA] = Float64(na)
    numbers[EH_ND] = Float64(n_actions)
    numbers[EH_LIMIT] = Float64(limit)
    numbers[EH_BOUNDED] = 1.0 if len(low) > 0 else 0.0
    numbers[EH_STEP_AT] = Float64(len(numbers))
    return numbers^


def rl_env_made(step: RlProgram, reset: RlProgram, see: RlProgram, n_actions: Int, low: List[Float64], high: List[Float64], limit: Int,
                where: String) raises -> RlEnv:
    """The record of an environment of these programs (`see` of no words: the state is what is seen), once their sizes fit together."""
    var ns = step.head(uh_in_size(0))
    var na = step.head(uh_in_size(1))
    var no = _rest_fits(ns, na, reset.shape(), see.shape(), n_actions, low, high, where)
    var seen = len(see.plan) > 0
    var numbers = _record_begun(ns, no, na, n_actions, low, high, limit, where)
    numbers[EH_NU] = Float64(step.head(UH_D) - ns - na)
    numbers[EH_NR] = Float64(reset.head(UH_D))
    numbers[EH_SLOTS] = Float64(max(step.head(UH_SLOTS), max(reset.head(UH_SLOTS), see.head(UH_SLOTS) if seen else 0)))
    numbers[EH_STEP_LEN] = Float64(len(step.plan))
    numbers[EH_STEP_WORK] = Float64(program_work(step.plan))
    _plan_into(numbers, um_widen_plan(step.plan, step.wide))
    numbers[EH_RESET_AT] = Float64(len(numbers))
    numbers[EH_RESET_LEN] = Float64(len(reset.plan))
    numbers[EH_RESET_WORK] = Float64(program_work(reset.plan))
    _plan_into(numbers, um_widen_plan(reset.plan, reset.wide))
    if seen:
        numbers[EH_SEE_AT] = Float64(len(numbers))
        numbers[EH_SEE_LEN] = Float64(len(see.plan))
        numbers[EH_SEE_WORK] = Float64(program_work(see.plan))
        _plan_into(numbers, um_widen_plan(see.plan, see.wide))
    return RlEnv(numbers^)


def rl_env_asked(files: List[RlShape], n_actions: Int, low: List[Float64], high: List[Float64], limit: Int, where: String) raises -> RlEnv:
    """The record of an environment whose programs are replayed from their files (EP_*), once their sizes fit together."""
    _step_fits(files[EP_DYNAMICS], files[EP_REWARD], files[EP_TERMINATION], where)
    var ns = files[EP_DYNAMICS].outputs
    var na = files[EP_DYNAMICS].inputs[1]
    var no = _rest_fits(ns, na, files[EP_RESET], files[EP_SEE], n_actions, low, high, where)
    var numbers = _record_begun(ns, no, na, n_actions, low, high, limit, where)
    numbers[EH_ASKED] = 1.0
    numbers[EH_NU] = Float64(files[EP_DYNAMICS].inputs[2] if len(files[EP_DYNAMICS].inputs) == 3 else 0)
    numbers[EH_NR] = Float64(files[EP_RESET].inputs[0])
    numbers[EH_SLOTS] = 1.0
    var begun = len(numbers)
    for k in range(EP_COUNT):  # small-loop(the programs)
        ref one = files[k]
        var text = one.path.as_bytes()
        numbers.append(Float64(one.outputs))
        numbers.append(Float64(len(one.inputs)))
        numbers.append(Float64(len(text)))
        for j in range(len(one.inputs)):  # small-loop(the program's inputs)
            numbers.append(Float64(one.inputs[j]))
        for j in range(len(text)):  # small-loop(a path's bytes)
            numbers.append(Float64(Int(text[j])))
    numbers[EH_STEP_LEN] = Float64(len(numbers) - begun)
    return RlEnv(numbers^)


# ---------------------------------------------------------------- stepping by hand


struct RlRoom(ImplicitlyCopyable, Movable):
    """A call's column over n environments: the plans, the states, the actions, the next states, what is seen, the rewards, the two ends; and a unit's own
    words."""

    var plans: Int
    var states: Int
    var actions: Int
    var after: Int
    var seen: Int
    var rewards: Int
    var ended: Int
    var late: Int
    var end: Int
    var own: Int

    def __init__(out self, env: RlEnv, n: Int):
        var ns = env.whole(EH_NS)
        var na = env.whole(EH_NA)
        self.plans = F_LEN + 2 * na
        self.states = self.plans + env.plan_words()
        self.actions = self.states + n * (ns + 1)
        self.after = self.actions + n * na
        self.seen = self.after + n * (ns + 1)
        self.rewards = self.seen + n * env.whole(EH_NO)
        self.ended = self.rewards + n
        self.late = self.ended + n
        self.end = self.late + n
        # an evaluation and its adjoints, the uniforms, a sweep's seeds and the gradients it leaves in its inputs
        self.own = 2 * env.whole(EH_SLOTS) + env.uniforms() + max(ns + 2, env.whole(EH_NO)) + env.inputs()


def rl_room_begun[C: WordColumn](mut c: C, env: RlEnv, s: RlRoom, n: Int, seed: UInt64) raises:
    """The frame, the bounds and the plans."""
    var words = List[UInt64](length=F_LEN, fill=UInt64(0))
    env.fill(words, F_LEN, s.plans)
    words[F_N] = UInt64(n)
    words[F_SEED] = seed
    words[F_OWN_U] = UInt64(2 * env.whole(EH_SLOTS))
    words[F_OWN_O] = UInt64(2 * env.whole(EH_SLOTS) + env.uniforms())
    c.put(0, words^)
    c.put(F_LEN, env.bounds())
    c.put(s.plans, env.plans())


def rl_reset_on[C: WordColumn](env: RlEnv, n: Int, seed: UInt64, episode: Int, states: WordGiven, seen: WordGiven) raises:
    """The first states of episode number `episode` of n environments, and what is seen of them."""
    var s = RlRoom(env, n)
    var c = C(s.end, 1)
    rl_room_begun[C](c, env, s, n, seed)
    c.run[RC_ENV_RESET](n, s.own, 0, env.whole(EH_RESET_WORK) + env.whole(EH_SEE_WORK) + 8, QuadArgs(s.states, s.seen, episode))
    c.give(s.states, n * (env.whole(EH_NS) + 1), states.address, False, states.there)
    c.give(s.seen, n * env.whole(EH_NO), seen.address, False, seen.there)
    c.finish()


struct RlStepped(ImplicitlyCopyable, Movable):
    """Where step_env's answers are written."""

    var states: WordGiven
    var seen: WordGiven
    var rewards: WordGiven
    var ended: WordGiven
    var late: WordGiven

    def __init__(out self, states: WordGiven, seen: WordGiven, rewards: WordGiven, ended: WordGiven, late: WordGiven):
        self.states = states
        self.seen = seen
        self.rewards = rewards
        self.ended = ended
        self.late = late

    def give[C: WordColumn](self, mut c: C, env: RlEnv, s: RlRoom, n: Int) raises:
        """The answers out of the column; waits."""
        c.give(s.after, n * (env.whole(EH_NS) + 1), self.states.address, False, self.states.there)
        c.give(s.seen, n * env.whole(EH_NO), self.seen.address, False, self.seen.there)
        c.give(s.rewards, n, self.rewards.address, False, self.rewards.there)
        c.give(s.ended, n, self.ended.address, False, self.ended.there)
        c.give(s.late, n, self.late.address, False, self.late.there)
        c.finish()


def rl_step_on[C: WordColumn](env: RlEnv, n: Int, seed: UInt64, step: Int, states: WordGiven, actions: WordGiven, to: RlStepped) raises:
    """One step of n environments, the step's number `step`: every one in one launch."""
    var s = RlRoom(env, n)
    var c = C(s.end, 1)
    rl_room_begun[C](c, env, s, n, seed)
    c.load(s.states, states.address, n * (env.whole(EH_NS) + 1), False, states.there)
    c.load(s.actions, actions.address, n * env.whole(EH_NA), False, actions.there)
    c.run[RC_ENV_STEP](n, s.own, 0, env.work(), QuadArgs(s.states, s.actions, s.after, s.seen, s.rewards, s.ended, s.late, step))
    to.give[C](c, env, s, n)


struct RlStepBar(ImplicitlyCopyable, Movable):
    """The gradients of a step: those given in its next states, observations and rewards (address 0: none), and where those in its states and actions go."""

    var of_states: WordGiven
    var of_seen: WordGiven
    var of_rewards: WordGiven
    var in_states: WordGiven
    var in_actions: WordGiven

    def __init__(out self, of_states: WordGiven, of_seen: WordGiven, of_rewards: WordGiven, in_states: WordGiven, in_actions: WordGiven):
        self.of_states = of_states
        self.of_seen = of_seen
        self.of_rewards = of_rewards
        self.in_states = in_states
        self.in_actions = in_actions

    def load[C: WordColumn](self, mut c: C, env: RlEnv, s: RlRoom, n: Int) raises:
        """Those given in the places of the step's answers; one that is not given is 0 (a column's words are not cleared)."""
        _loaded_or_zero[C](c, s.after, self.of_states, n * (env.whole(EH_NS) + 1))
        _loaded_or_zero[C](c, s.seen, self.of_seen, n * env.whole(EH_NO))
        _loaded_or_zero[C](c, s.rewards, self.of_rewards, n)


def rl_step_bar_on[C: WordColumn](env: RlEnv, n: Int, seed: UInt64, step: Int, states: WordGiven, actions: WordGiven, g: RlStepBar) raises:
    """Of the gradients in a step's answers those in its states and actions."""
    var s = RlRoom(env, n)
    var ns = env.whole(EH_NS)
    var na = env.whole(EH_NA)
    var back = s.end
    var turned = back + n * (ns + 1)
    var c = C(turned + n * na, 1)
    rl_room_begun[C](c, env, s, n, seed)
    c.load(s.states, states.address, n * (ns + 1), False, states.there)
    c.load(s.actions, actions.address, n * na, False, actions.there)
    g.load[C](c, env, s, n)
    c.run[RC_ENV_BACK](n, s.own, 0, 5 * env.work(), QuadArgs(s.states, s.actions, s.after, s.seen, s.rewards, back, turned, step))
    c.give(back, n * (ns + 1), g.in_states.address, False, g.in_states.there)
    c.give(turned, n * na, g.in_actions.address, False, g.in_actions.there)
    c.finish()


def _loaded_or_zero[C: WordColumn](mut c: C, at: Int, x: WordGiven, count: Int) raises:
    if x.address != 0:
        c.load(at, x.address, count, False, x.there)
    else:
        c.put(at, List[UInt64](length=count, fill=UInt64(0)))
