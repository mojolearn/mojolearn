# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DRIVER of variational inference: `ViLayout` places the parts of a call in its one run of words, `ViDriver` runs the
launches over them in order. Host; the work is the launches' (vi/cells.mojo).

ONE STEP of the training: the parameters out of the optimizer's numbers; the minibatch's rows; the noise; the particles'
u and x; the model's programs, a thread a particle or a replay each; the gradients joined in x and u; the guide's log
density; the loss and the weights; the gradient, a thread a parameter; the optimizer, a thread a parameter. Every launch is
queued and none is waited for but once in FLUSH steps, so that the queue stays short: from the first step to the last no
word crosses the host. A program that is replayed makes the session wait inside its call, as every call of a session does.

THE DRAWS of a step are a function of the seed and of the step's number over the state's life, kept in the state itself
(vi/cells.mojo `_stream`): a run of n steps, n updates, and any split of them into runs make the same words. A step that
`stable_update` does not take is not counted and moves the seed on by one instead (vi/cells.mojo `_flag`). The draws of
a call that is given parameters and a seed are those of step 1.

A REPLAYED PROGRAM AT THE PARTICLES. One replay takes every particle where the session says that the program treats each element of
its arrays by itself and its inputs and its answer are one number each (usermodel/replay.mojo MANY POINTS; decided once a call,
`_opened`): the numbers of an input then lie side by side in VO_WIDE. Another program (one that sums over its data, or multiplies
matrices) has no axis for the particles of its own, and is GIVEN one by the session's Program.vmap (lane w1301c; usermodel/replay.mojo
MANY UNITS; `opened`'s `of_particles`) where its first input is a particle's own numbers and its other inputs are shared: the model's
log density of the sites and the data, and its log prior. One replay then answers every particle; the data is read once. Every other
program (the sites spread over several inputs; a density whose gradient in the data is asked too; a caller's guide, whose first input
is the parameters the particles share; one the session refuses to map, which draws) is replayed a particle at a time. What the mapped
replay's bits are against the particle-at-a-time replay is the transform's to say (autograd/program_vmap.mojo BITS: the same for
elementwise operations, sums and means; a product of matrices by the GEMM's split rule: bits may change, every column together).

THE DERIVATIVE OF A RUN (`pull_back`): the steps again with every state kept, then each step backward (vi/adjoint_cells.mojo).

State: none of the module; a call's sessions are closed on every way out."""
from bayes.common import lg
from core.step_run import StepInts
from optimize.asked_programs import AskedRuns
from optimize.program_work import program_work
from usermodel.replay import Lent
from vi.adjoint_cells import ASIDE_BACK, ASIDE_ROWS, ASIDE_SHARED
from vi.column import ViRun
from vi.packed import ViGuide, ViModel, ViProgram, ViSite, sites_free, sites_numbers
from vi.words import (
    FLAG_RUN, GK_DELTA, GK_FULL, GK_LOW_RANK, GK_NORMAL, GK_PROGRAM, LS_GRAPH, LS_MEAN_FIELD, SEED_HALF, ST_WORDS,
    VN_LEN, VN_SCALE, VS_B, VS_D, VS_ENTROPY, VS_HAS_PRIOR, VS_K, VS_KIND, VS_LEN, VS_LOSS, VS_M, VS_MARGINAL, VS_N, VS_NA, VS_NATURAL,
    VS_NE, VS_NF, VS_NI, VS_NOISE, VS_OPTIM, VS_P, VS_PLAN, VS_PLAN_DENSITY, VS_PLAN_DRAW, VS_PLAN_PREDICT, VS_PLAN_PRIOR, VS_PN,
    VS_RANK, VS_S, VS_SCORE, VS_STABLE, VS_UNIFORM, VS_X, noise_of, parameters_of,
)
from vi.words import (
    VO_ARGS, VO_AV, VO_BATCH, VO_BOUNDS, VO_BW, VO_C, VO_CHUNKS, VO_DG, VO_EPS, VO_FLAG, VO_FS, VO_FULL, VO_GA, VO_GIVEN, VO_GP, VO_GRAD,
    VO_GU, VO_GX, VO_H, VO_KL, VO_LOSS, VO_LP, VO_LQ, VO_LQG, VO_LS, VO_M, VO_OM, VO_ONE, VO_OUT, VO_PJ, VO_POINT, VO_QV, VO_R1G, VO_R1V,
    VO_R2G, VO_R2V, VO_TRIL, VO_U, VO_XS,
)
from vi.words import VO_GLOSS, VO_GSTATE, VO_HIST, VO_LAM, VO_MOST, VO_STATE, VO_TAILS, VO_TURN, VO_UP, VO_WIDE, VO_YBAR, VO_YUP
from vi.words import ST_ADD, ST_ASIDE, ST_CURVE, ST_DEAL, VO_DEALT, ST_MOST, ST_MOVED, ST_OPT_PULL, ST_REACH, ST_SHIFT, ST_TAPE, VN_RATE, VO_KEPT, VO_LOGS, VO_NUM, VO_TAPE
from vi.words import LS_RENYI, ST_PARTS, VO_PARTS, WEIGH_RUN, weigh_runs
from vi.words import (
    ST_BACK, ST_BACK_PULL, ST_CHUNK, ST_COLUMN, ST_COPY, ST_COTANGENT, ST_COUNT, ST_DATA, ST_DENSITY, ST_DEVIATION, ST_DIFFER, ST_DRAW,
    ST_FILL, ST_FLAG, ST_GRAD, ST_HESSIAN, ST_JOINT, ST_KL, ST_LAPLACE_OUT, ST_LR_FACTOR, ST_LR_GRAM, ST_LR_PROJECT, ST_LR_ROW,
    ST_LR_SOLVE, ST_LR_TURN, ST_NATURAL, ST_NATURAL_SITE, ST_NOISE, ST_NUDGE, ST_PIVOT, ST_PLACE, ST_PREDICT, ST_PREDICT_PULL, ST_PULL,
    ST_ROWS, ST_SITE, ST_STATE_PULL, ST_STEP, ST_SUM, ST_TRIANGLE, ST_VALUE, ST_WEIGH,
)

#: the steps, or the columns of a factorization, between two waits
comptime FLUSH = 256
comptime _MOST_WORDS = 2147483647


struct ViSettings(Copyable, Movable):
    """The loss and the optimizer of a call."""

    var loss: Int
    var optim: Int
    var particles: Int
    var stable: Bool
    var numbers: List[Float32]  # VN_*

    def __init__(out self):
        self.loss = 0
        self.optim = 0
        self.particles = 1
        self.stable = False
        self.numbers = List[Float32](length=VN_LEN, fill=Float32(0))
        self.numbers[VN_SCALE] = Float32(1)


# ---------------------------------------------------------------- the start


def state_begun(var numbers: List[Float32], seed: Int) -> List[Float32]:
    """The optimizer at step 0 from given numbers. Once a call."""
    for _ in range(2 * len(numbers)):  # small-loop(the moments)
        numbers.append(Float32(0))
    numbers.extend(tail_of(seed))
    return numbers^


def state_of(guide: ViGuide, seed: Int) -> List[Float32]:
    """A guide's optimizer at step 0: its numbers, moments of zero, no step, the seed. Once a call."""
    var d = sites_free(guide.sites)
    var state = List[Float32](capacity=ST_WORDS)
    state.extend(guide.init.copy())
    var spread = lg(guide.scale)
    if guide.kind == GK_NORMAL:
        for _ in range(d):  # small-loop(the start: once a call)
            state.append(spread)
    elif guide.kind == GK_FULL:
        for i in range(d):  # small-loop(as above)
            for j in range(i + 1):  # small-loop(as above)
                state.append(spread if i == j else Float32(0))
    elif guide.kind == GK_LOW_RANK:
        for _ in range(d * guide.rank):  # small-loop(as above)
            state.append(Float32(0))
        for _ in range(d):  # small-loop(as above)
            state.append(spread)
    return state_begun(state^, seed)


def tail_of(seed: Int) -> List[Float32]:
    """The state's last words at step 0 (vi/words.mojo ST_WORDS): the seed below 2^48 as two whole numbers below 2^24."""
    return [Float32(0), Float32(seed % SEED_HALF), Float32(seed // SEED_HALF)]


# ---------------------------------------------------------------- where everything stands


struct ViLayout(Movable):
    """The ints of a call and the first of its words, being placed (module note)."""

    var p: List[Int]
    var head: List[Float32]
    var size: Int
    var plan: List[Float32]
    var slots: Int            # the scratch words of the largest program that runs inside a launch
    var wide: Int             # the inputs of the largest replayed program that may take every particle at once; 0: none

    def __init__(out self, sites: List[ViSite], kind: Int, rank: Int, own_parameters: Int, own_noise: Int, samples: Int):
        self.p = List[Int](length=VS_LEN, fill=0)
        self.head = List[Float32]()
        self.size = 0
        self.plan = List[Float32]()
        self.slots = 0
        self.wide = 0
        var d = sites_free(sites)
        var x = sites_numbers(sites)
        self.p[VS_K] = len(sites)
        self.p[VS_D] = d
        self.p[VS_X] = x
        self.p[VS_KIND] = kind
        self.p[VS_RANK] = rank
        self.p[VS_P] = parameters_of(kind, d, rank, own_parameters)
        self.p[VS_PN] = x if kind == GK_DELTA else self.p[VS_P]
        self.p[VS_NE] = noise_of(kind, d, rank, own_noise)
        self.p[VS_S] = samples
        for k in range(VS_PLAN, VS_PLAN_PREDICT + 1):  # small-loop(the programs: none yet)
            self.p[k] = -1
        var at_x = 0
        var at_u = 0
        var bounds = List[Float32]()
        for k in range(len(sites)):  # small-loop(the sites)
            self.p.append(sites[k].support)
            self.p.append(at_x)
            self.p.append(sites[k].size)
            self.p.append(at_u)
            self.p.append(sites[k].free())
            self.p.append(sites[k].law)
            at_x += sites[k].size
            at_u += sites[k].free()
            bounds.append(sites[k].lower)
            bounds.append(sites[k].upper)
        self.hold(VO_BOUNDS, bounds)
        self.hold(VO_ONE, [Float32(1)])
        self.hold(VO_OM, List[Float32](length=samples, fill=Float32(-1)))  # (a pull's weights; a loss writes its own)

    def hold(mut self, place: Int, values: List[Float32]):
        """A part whose words the host has. Before the first `room`."""
        self.p[place] = len(self.head)
        self.head.extend(values.copy())
        self.size = len(self.head)

    def room(mut self, place: Int, count: Int):
        """A part that is loaded or written before it is read."""
        self.p[place] = self.size
        self.size += max(count, 0)

    def program(mut self, place: Int, program: ViProgram):
        """A program of the call: its plan, or the room of its replays."""
        if not program.given:
            return
        if program.replayed:
            if self.p[VS_S] > 1 and program.singles():
                self.wide = max(self.wide, len(program.inputs))
            elif self.p[VS_S] > 1 and program.outputs == 1 and len(program.inputs) > 0:
                # lane w1301c: a program that may be mapped over the particles (`ViDriver.opened`) reads a seed of one a
                # particle, the first words of the same room
                self.wide = max(self.wide, 1)
            return
        self.p[place] = len(self.plan)
        self.plan.extend(program.plan.copy())
        self.slots = max(self.slots, program.slots())

    def widened(mut self):
        """The room of the replays that take every particle at once (VO_WIDE). After the call's last `program`."""
        if self.wide > 0:
            self.room(VO_WIDE, self.p[VS_S] * (1 + 2 * self.wide))

    def data_rows(mut self, model: ViModel):
        """The inputs of the data whose rows are subsampled, and the numbers of the data. After the sites."""
        var inputs = model.data_inputs()
        var read_words = 0
        var whole = 0
        for k in range(len(inputs)):  # small-loop(the data's inputs)
            if model.data_size > 0:
                self.p.append(inputs[k] // model.subsample)
                self.p.append(read_words)
                self.p.append(whole)
                whole += inputs[k] // model.subsample * model.data_size
            read_words += inputs[k]
        self.p[VS_NA] = read_words
        self.p[VS_NF] = whole if model.data_size > 0 else read_words
        self.p[VS_NI] = len(inputs) if model.data_size > 0 else 0
        self.p[VS_N] = model.data_size
        self.p[VS_B] = model.subsample


struct ViDriver(Movable):
    """A call being run (module note). `close` on every way out."""

    var p: List[Int]
    var run: ViRun
    var asked: AskedRuns
    var slots: Int
    var work: Int          # the operations of the model's programs at one particle, with their gradients
    var guide_work: Int    # and of a caller's guide's
    var at_density: Int    # the places of the replayed programs in `asked`; -1: none
    var at_prior: Int
    var at_draw: Int
    var at_guide_density: Int
    var at_predict: Int
    var whole: Bool        # the gradient in the data is asked with the one in the sites
    var wide: Int          # ViLayout's
    var together: List[Bool]  # by place in `asked`: whether one replay takes every particle
    var units: List[Bool]     # by place in `asked`: the program is mapped over the particles (lane w1301c: Program.vmap)

    def __init__(out self, var lay: ViLayout, where: String) raises:
        if lay.size > _MOST_WORDS:
            raise Error("ValueError: " + where + ": the call needs more than 2147483647 words: take fewer particles or samples")
        var ints = List[Int32](capacity=len(lay.p))
        for k in range(len(lay.p)):  # small-loop(the call's ints)
            ints.append(Int32(lay.p[k]))
        self.p = lay.p.copy()
        self.slots = 2 * lay.slots
        self.run = ViRun(ints^, lay.plan.copy(), lay.head.copy(), lay.size)
        self.asked = AskedRuns()
        self.work = 64
        self.guide_work = 64
        self.at_density = -1
        self.at_prior = -1
        self.at_draw = -1
        self.at_guide_density = -1
        self.at_predict = -1
        self.whole = False
        self.wide = lay.wide
        self.together = List[Bool]()
        self.units = List[Bool]()

    # ------------------------------------------------------------ the programs
    def opened(mut self, program: ViProgram, where: String, variables: Int, of_particles: Bool = False) raises -> Int:
        """A replayed program's place in `asked`, its first `variables` numbers the ones a gradient is asked in (module note, A
        REPLAYED PROGRAM AT THE PARTICLES). Once a program and call; one the session does not know to be elementwise is loaded twice.

        `of_particles` (lane w1301c): the program's FIRST input is a particle's own numbers, all `variables` of them, and its
        other inputs are shared by the particles (the model's log density of the sites and the data, its log prior). Such a
        program that is not one number an input is opened MAPPED OVER THE PARTICLES by the session's Program.vmap
        (usermodel/replay.mojo MANY UNITS): its first input is then the particles' rows as they lie (particle k's numbers behind
        particle k - 1's: the part's own layout, so nothing is laid side by side), the shared inputs are lent once, and ONE
        replay answers every particle's value and its gradient in that particle's numbers, where the form below makes a call of
        the library a particle. A program the session refuses to map (it draws) is opened as it was saved, below."""
        var s = self.p[VS_S]
        if s > 1 and self.wide > 0 and program.singles():
            var made = -1
            try:
                made = self.asked.open(program.path, where, s * variables, s)
            except:
                pass  # (it is opened as it was saved, below; what is wrong with the file is refused there)
            if made >= 0:
                self.together.append(True)
                self.units.append(False)
                self.run.run[ST_FILL](s, 0, 1, StepInts(self.p[VO_WIDE], 1))
                return made
        elif (of_particles and s > 1 and self.wide > 0 and program.outputs == 1 and len(program.inputs) > 0
                and program.inputs[0] == variables):
            var first_alone = List[Bool](length=len(program.inputs), fill=False)
            first_alone[0] = True
            var mapped = -1
            try:
                mapped = self.asked.open_units(program.path, where, s * variables, s, first_alone)
            except:
                pass  # (it is opened as it was saved, below; what is wrong with the file is refused there)
            if mapped >= 0:
                self.together.append(False)
                self.units.append(True)
                self.run.run[ST_FILL](s, 0, 1, StepInts(self.p[VO_WIDE], 1))  # (the seed: one a particle)
                return mapped
        var alone = self.asked.open(program.path, where, variables)
        self.together.append(False)
        self.units.append(False)
        return alone

    def side(self, i: Int, slopes: Bool = False) -> Int:
        """The word where the particles' numbers of input i lie side by side, or (`slopes`) the gradients in them."""
        return self.p[VO_WIDE] + self.p[VS_S] * (1 + i + (self.wide if slopes else 0))

    def aside(mut self, part: Int, first: Int, count: Int, mode: Int) raises:
        """Inputs first .. first + count - 1 out of a part's numbers, `count` a particle or (ASIDE_SHARED) one row of all."""
        self.run.run[ST_ASIDE](self.p[VS_S] * count, 0, 4, StepInts(self.p[part], self.side(first), count, mode))

    def slopes_back(mut self, first: Int, count: Int, part: Int) raises:
        """The gradients in those inputs into a part, `count` numbers a particle."""
        self.run.run[ST_ASIDE](self.p[VS_S] * count, 0, 4, StepInts(self.side(first, True), self.p[part], count, ASIDE_BACK))

    def at_once(mut self, k: Int, own: Int, value: Int, seed: Int) raises:
        """One replay of program k over every particle: its answers into the part `value`, the gradients in its first `own` inputs, by
        the word `seed` on, beside them."""
        self.asked.value_grad(k, self.run.at(self.side(0)), self.run.at(self.side(own)), self.place(value), self.run.at(self.side(0, True)),
                              self.run.at(seed))

    def model_programs(mut self, model: ViModel, data: Bool, where: String) raises:
        """The model's programs, replayed ones opened; `data`: the gradient in the data is wanted too."""
        self.whole = data and self.p[VS_NA] > 0
        if model.density.replayed:
            # (lane w1301c: `of_particles`: the sites are the first input and the data the others; where the gradient in the
            # data is asked too, the variables are more than the first input and the program is opened as before)
            self.at_density = self.opened(model.density, where, self.p[VS_X] + (self.p[VS_NA] if self.whole else 0), True)
            if model.prior.given:
                self.at_prior = self.opened(model.prior, where, self.p[VS_X], True)
            return
        self.work = 4 * program_work(model.density.plan) + (4 * program_work(model.prior.plan) if model.prior.given else 0)

    def guide_programs(mut self, guide: ViGuide, density: Bool, where: String) raises:
        """A caller's guide's programs; `density`: its log density is read."""
        if guide.kind != GK_PROGRAM:
            return
        if guide.draw.replayed:
            self.at_draw = self.opened(guide.draw, where, self.p[VS_P])
            if density:
                self.at_guide_density = self.opened(guide.density, where, self.p[VS_P] + self.p[VS_X])
            return
        self.guide_work = 4 * program_work(guide.draw.plan) + 4 * program_work(guide.density.plan)

    def place(self, part: Int, at: Int = 0) -> Lent:
        """Word `at` of a part, for a replay."""
        return self.run.at(self.p[part] + at)

    def carry(mut self, src: Int, dst: Int, count: Int) raises:
        """`count` words from word `src` to word `dst`."""
        self.run.run[ST_COPY](count, 0, 2, StepInts(src, dst))

    def fill(mut self, part: Int, count: Int, number: Int = 0) raises:
        """`count` words of a part, each the whole number `number`."""
        self.run.run[ST_FILL](count, 0, 1, StepInts(self.p[part], number))

    # ------------------------------------------------------------ one step's parts
    def natural(mut self) raises:
        """The parameters themselves out of the state."""
        if self.p[VS_KIND] == GK_DELTA:
            self.run.run[ST_NATURAL_SITE](self.p[VS_K], 0, 32 * self.p[VS_X] // self.p[VS_K], StepInts())
            return
        self.run.run[ST_NATURAL](self.p[VS_P], 0, 40, StepInts())

    def rows(mut self, step: Int) raises:
        """The minibatch of a step, where the rows are subsampled."""
        if self.p[VS_NI] > 0:
            self.run.run[ST_DEAL](self.p[VS_B], 0, 1200, StepInts(step))  # (a draw a row, which all its numbers read)
            self.run.run[ST_ROWS](self.p[VS_NA], 0, 8, StepInts())

    def noise(mut self, step: Int) raises:
        self.run.run[ST_NOISE](self.p[VS_S] * self.p[VS_NE], 0, 150, StepInts(step, 0, self.p[VO_EPS], self.p[VS_UNIFORM]))

    def spread(mut self) raises:
        """u and x of every particle out of the parameters and the noise."""
        var s = self.p[VS_S]
        if self.p[VS_KIND] == GK_PROGRAM:
            if self.at_draw < 0:
                self.run.run[ST_DRAW](s, self.slots, self.guide_work, StepInts())
                return
            if self.together[self.at_draw]:
                self.aside(VO_C, 0, self.p[VS_P], ASIDE_SHARED)
                self.aside(VO_EPS, self.p[VS_P], self.p[VS_NE], ASIDE_ROWS)
                self.asked.value(self.at_draw, self.run.at(self.side(0)), self.run.at(self.side(self.p[VS_P])), self.place(VO_XS))
                return
            for k in range(s):  # driver-loop: over the particles' replays (a call of the library each)
                self.asked.value(self.at_draw, self.place(VO_C), self.place(VO_EPS, k * self.p[VS_NE]), self.place(VO_XS, k * self.p[VS_X]))
            return
        if self.p[VS_KIND] != GK_DELTA:
            self.run.run[ST_PLACE](s * self.p[VS_D], 0, 6 + 2 * self.p[VS_NE], StepInts())
        self.run.run[ST_SITE](s * self.p[VS_K], 0, 60 * self.p[VS_X] // self.p[VS_K], StepInts())

    def value(mut self) raises:
        """The model's programs at every particle: values and gradients."""
        if self.at_density < 0:
            self.run.run[ST_VALUE](self.p[VS_S], self.slots, self.work, StepInts(1 if self.whole else 0))
            return
        self.value_replayed()
        if self.at_prior >= 0:
            self.prior_replayed()

    def prior_replayed(mut self) raises:
        """log_prior's program at every particle."""
        var x = self.p[VS_X]
        if self.together[self.at_prior]:
            self.aside(VO_XS, 0, x, ASIDE_ROWS)
            self.at_once(self.at_prior, x, VO_R2V, self.p[VO_WIDE])
            self.slopes_back(0, x, VO_R2G)
            return
        if self.units[self.at_prior]:
            # lane w1301c: the program mapped over the particles: their rows as they lie, every value and every gradient
            # in ONE replay, the seed the room's first words (one a particle)
            self.asked.value_grad(self.at_prior, self.place(VO_XS), self.place(VO_ONE), self.place(VO_R2V),
                                  self.place(VO_R2G), self.run.at(self.p[VO_WIDE]))
            return
        for k in range(self.p[VS_S]):  # driver-loop: over the particles' replays (a call of the library each)
            self.asked.value_grad(self.at_prior, self.place(VO_XS, k * x), self.place(VO_ONE), self.place(VO_R2V, k),
                                  self.place(VO_R2G, k * x), self.place(VO_ONE))

    def value_replayed(mut self) raises:
        """log_density's."""
        var s = self.p[VS_S]
        var x = self.p[VS_X]
        var na = self.p[VS_NA]
        if self.together[self.at_density]:
            self.aside(VO_XS, 0, x, ASIDE_ROWS)
            self.aside(VO_BATCH, x, na, ASIDE_SHARED)
            self.at_once(self.at_density, x + (na if self.whole else 0), VO_R1V, self.p[VO_WIDE])
            self.slopes_back(0, x, VO_R1G)
            if self.whole:
                self.slopes_back(x, na, VO_GA)
            return
        if self.units[self.at_density]:
            # lane w1301c: the density mapped over the particles (opened so only where the gradient in the data is not
            # asked: `opened`): the particles' rows as they lie, the data lent once and shared, ONE replay
            self.asked.value_grad(self.at_density, self.place(VO_XS), self.place(VO_BATCH), self.place(VO_R1V),
                                  self.place(VO_R1G), self.run.at(self.p[VO_WIDE]))
            return
        if self.whole:  # (behind every particle's sites in turn: a replay writes past them)
            self.carry(self.p[VO_BATCH], self.p[VO_POINT] + x, na)
        for k in range(s):  # driver-loop: over the particles' replays (a call of the library each)
            if self.whole:
                # the sites and the data side by side, and their gradients
                self.carry(self.p[VO_XS] + k * x, self.p[VO_POINT], x)
                self.asked.value_grad(self.at_density, self.place(VO_POINT), self.place(VO_BATCH), self.place(VO_R1V, k),
                                      self.place(VO_POINT, x + na), self.place(VO_ONE))
                self.carry(self.p[VO_POINT] + x + na, self.p[VO_R1G] + k * x, x)
                self.carry(self.p[VO_POINT] + 2 * x + na, self.p[VO_GA] + k * na, na)
            else:
                self.asked.value_grad(self.at_density, self.place(VO_XS, k * x), self.place(VO_BATCH), self.place(VO_R1V, k),
                                      self.place(VO_R1G, k * x), self.place(VO_ONE))

    def back(mut self) raises:
        self.run.run[ST_BACK](self.p[VS_S] * self.p[VS_K], 0, 90 * self.p[VS_X] // self.p[VS_K], StepInts())

    def guide_density(mut self) raises:
        """The log density of the guide at its draws, and what its gradient reads."""
        var s = self.p[VS_S]
        var d = self.p[VS_D]
        var r = self.p[VS_RANK]
        if self.p[VS_KIND] == GK_LOW_RANK:
            self.run.run[ST_LR_GRAM](r * r, 0, 10 * d, StepInts())
            self.run.run[ST_LR_FACTOR](1, 0, r * r * r + 20 * d, StepInts())
            self.run.run[ST_LR_ROW](d, 0, 4 * r * r + 8, StepInts())
            self.run.run[ST_LR_PROJECT](s * r, 0, 8 * d, StepInts())
            self.run.run[ST_LR_SOLVE](s * d, 0, 2 * r + 8, StepInts())
            self.run.run[ST_LR_TURN](s * r, 0, 2 * d, StepInts())
        elif self.p[VS_KIND] == GK_PROGRAM:
            var np = self.p[VS_P]
            var x = self.p[VS_X]
            if self.at_guide_density < 0:
                self.run.run[ST_DENSITY](s, self.slots, self.guide_work, StepInts())
                return
            if self.together[self.at_guide_density]:
                self.aside(VO_C, 0, np, ASIDE_SHARED)
                self.aside(VO_XS, np, x, ASIDE_ROWS)
                self.at_once(self.at_guide_density, np + x, VO_LQ, self.p[VO_WIDE])
                self.slopes_back(0, np + x, VO_LQG)
                return
            self.carry(self.p[VO_C], self.p[VO_POINT], np)
            for k in range(s):  # driver-loop: over the particles' replays (a call of the library each)
                self.carry(self.p[VO_XS] + k * x, self.p[VO_POINT] + np, x)
                self.asked.value_grad(self.at_guide_density, self.place(VO_POINT), self.place(VO_ONE), self.place(VO_LQ, k),
                                      self.place(VO_LQG, k * (np + x)), self.place(VO_ONE))

    def weigh(mut self, step: Int) raises:
        """The loss of a step and the particles' weights."""
        self.run.run[ST_JOINT](self.p[VS_S], 0, 40 * (self.p[VS_D] + self.p[VS_K]), StepInts())
        if self.p[VS_LOSS] == LS_MEAN_FIELD:
            self.run.run[ST_KL](self.p[VS_K], 0, 60 * self.p[VS_D] // self.p[VS_K], StepInts())
        var runs = weigh_runs(self.p[VS_S])
        if runs > 1:
            for phase in range(3):  # small-loop(the parts of the particles' runs: cells.mojo `_parts`)
                if phase != 1 or self.p[VS_LOSS] == LS_RENYI:
                    self.run.run[ST_PARTS](runs, 0, 80 * WEIGH_RUN, StepInts(phase))
        self.run.run[ST_WEIGH](1, 0, 80 * (runs if runs > 1 else self.p[VS_S]), StepInts(step))

    def pull(mut self) raises:
        """The pull of every draw of a caller's guide, by the cotangents that stand in VO_GU."""
        var s = self.p[VS_S]
        if self.at_draw < 0:
            self.run.run[ST_PULL](s, self.slots, self.guide_work, StepInts())
            return
        if self.together[self.at_draw]:
            self.aside(VO_C, 0, self.p[VS_P], ASIDE_SHARED)
            self.aside(VO_EPS, self.p[VS_P], self.p[VS_NE], ASIDE_ROWS)
            self.at_once(self.at_draw, self.p[VS_P], VO_XS, self.p[VO_GU])  # (the draws again, the words that stand there)
            self.slopes_back(0, self.p[VS_P], VO_GP)
            return
        for k in range(s):  # driver-loop: over the particles' replays (a call of the library each)
            self.asked.pulls(self.at_draw, self.place(VO_C), self.place(VO_EPS, k * self.p[VS_NE]), self.place(VO_POINT),
                             self.place(VO_GU, k * self.p[VS_X]), 0, self.place(VO_GP, k * self.p[VS_P]), 0, 1)

    def gradient(mut self) raises:
        """The gradient of the loss: in the parameters themselves, or for AutoDelta in training in the state's numbers."""
        var kind = self.p[VS_KIND]
        var count = self.p[VS_P]
        if kind == GK_DELTA:
            if self.p[VS_NATURAL] != 0:
                count = self.p[VS_PN]
            else:
                self.run.run[ST_BACK_PULL](self.p[VS_K], 0, 60 * self.p[VS_X] // self.p[VS_K], StepInts(1))
        elif kind == GK_PROGRAM and self.p[VS_SCORE] == 0:
            self.run.run[ST_COTANGENT](self.p[VS_S] * self.p[VS_X], 0, 2, StepInts())
            self.pull()
        self.run.run[ST_GRAD](count, 0, 12 * self.p[VS_S] + 12, StepInts())

    def draws_pull(mut self, noised: Bool) raises:
        """The gradient in the guide's parameters (VO_GRAD) of a number whose gradient in its draws, or in its points at levels, stands
        in VO_GX: their u, x and parameters stand, and with `noised` their noise too; without, another program's stands in its place."""
        var s = self.p[VS_S]
        if not noised:
            self.noise(0)
        if self.p[VS_KIND] == GK_PROGRAM:
            self.carry(self.p[VO_GX], self.p[VO_GU], s * self.p[VS_X])
            self.pull()
        elif self.p[VS_KIND] != GK_DELTA:
            self.run.run[ST_BACK_PULL](s * self.p[VS_K], 0, 60 * self.p[VS_X] // self.p[VS_K], StepInts(0))
        self.run.run[ST_GRAD](self.p[VS_PN], 0, 12 * s + 12, StepInts())

    def lost(mut self, step: Int) raises:
        """The loss at the parameters in VO_C, with what its gradient reads."""
        self.rows(step)
        self.noise(step)
        self.evaluated(step)

    def evaluated(mut self, step: Int) raises:
        """`lost` on the rows and the noise that stand."""
        self.spread()
        self.value()
        self.back()
        self.guide_density()
        self.weigh(step)

    def sloped(mut self, step: Int) raises:
        """A step's loss and its gradient at the state, and with `stable_update` whether they are numbers."""
        self.natural()
        self.lost(step)
        self.gradient()
        if self.p[VS_STABLE] != 0:
            self.run.run[ST_CHUNK]((self.p[VS_P] + FLAG_RUN - 1) // FLAG_RUN, 0, FLAG_RUN, StepInts())
            self.run.run[ST_FLAG](1, 0, self.p[VS_P] // FLAG_RUN + 1, StepInts(step))

    def train(mut self, steps: Int) raises:
        """`steps` steps of the optimizer; the losses in VO_LOSS, the parameters after the last in VO_C."""
        for k in range(steps):  # driver-loop: over the optimizer's steps
            self.sloped(k)
            self.run.run[ST_STEP](self.p[VS_P], 0, 40, StepInts())
            if k % FLUSH == FLUSH - 1:
                self.run.finish()
        self.run.run[ST_COUNT](1, 0, 1, StepInts(steps))
        self.natural()

    # ------------------------------------------------------------ the derivative of a run
    def kept(self, step: Int) -> Int:
        """The word where the state before a step begins."""
        return self.p[VO_HIST] + step * 3 * self.p[VS_P]

    def pull_back(mut self, steps: Int, params: Bool, state: Bool, data: Bool) raises:
        """The gradient in the state before `steps` steps (VO_LAM) and, with `data`, in the data (VO_YBAR) of a number whose gradient in
        the parameters after them (`params`: VO_GIVEN), in the state after them (`state`: VO_GSTATE) and in their losses (VO_GLOSS) is
        given. Three evaluations of the loss's gradient a step (vi/adjoint_cells.mojo): the step's own is kept for the way back, but where
        the gradient in the data is wanted, which reads all the evaluation left: four."""
        var np = self.p[VS_P]
        for k in range(steps):  # driver-loop: over the optimizer's steps
            self.carry(self.p[VO_STATE], self.kept(k), 3 * np)
            if self.p[VS_STABLE] != 0:  # (a step that is not taken moves them)
                self.carry(self.p[VO_STATE] + 3 * np, self.p[VO_TAILS] + 2 * k, 2)
            self.sloped(k)
            if not data:
                self.slope_kept(k, False)
            self.run.run[ST_STEP](np, 0, 40, StepInts())
            if k % FLUSH == FLUSH - 1:
                self.run.finish()
        self.carry(self.p[VO_STATE], self.kept(steps), 3 * np)
        if params:
            self.natural()
            if self.p[VS_KIND] == GK_DELTA:
                self.carry(self.p[VO_C], self.p[VO_XS], self.p[VS_X])
                self.carry(self.p[VO_GIVEN], self.p[VO_GX], self.p[VS_X])
                self.run.run[ST_BACK_PULL](self.p[VS_K], 0, 60 * self.p[VS_X] // self.p[VS_K], StepInts(1))
            self.run.run[ST_STATE_PULL](3 * np + ST_WORDS, 0, 40, StepInts())
            self.carry(self.p[VO_OUT], self.p[VO_LAM], 3 * np + ST_WORDS)
        else:
            self.fill(VO_LAM, 3 * np + ST_WORDS)
        if state:
            self.run.run[ST_ADD](3 * np, 0, 2, StepInts(self.p[VO_GSTATE], self.p[VO_LAM], self.p[VO_ONE]))
        if data:
            self.fill(VO_YBAR, self.p[VS_NF])
        for behind in range(steps):  # driver-loop: over the optimizer's steps, the last first
            self.step_back(steps - 1 - behind, data)
            if behind % (FLUSH // 4) == FLUSH // 4 - 1:
                self.run.finish()

    def slope_kept(mut self, step: Int, back: Bool) raises:
        """What `sloped` left of a step, its gradient, the optimizer's two numbers and the flag, into the step's row, or `back`."""
        var np = self.p[VS_P]
        var row = self.p[VO_KEPT] + step * (np + 3)
        var rates = self.p[VO_NUM] + VN_RATE
        if back:
            self.carry(row, self.p[VO_GRAD], np)
            self.carry(row + np, rates, 2)
        else:
            self.carry(self.p[VO_GRAD], row, np)
            self.carry(rates, row + np, 2)
        if self.p[VS_STABLE] != 0:
            if back:
                self.carry(row + np + 2, self.p[VO_FLAG], 1)
            else:
                self.carry(self.p[VO_FLAG], row + np + 2, 1)

    def step_back(mut self, step: Int, data: Bool) raises:
        """One step of `pull_back`."""
        var np = self.p[VS_P]
        self.carry(self.kept(step), self.p[VO_STATE], np)
        var stable = self.p[VS_STABLE] != 0
        if stable:
            self.carry(self.p[VO_TAILS] + 2 * step, self.p[VO_STATE] + 3 * np, 2)
        if data:
            self.sloped(step)
        else:  # (the evaluation was made on the way forward; the two below read its rows and its noise)
            self.natural()
            self.rows(step)
            self.noise(step)
            self.slope_kept(step, True)
        if stable:  # (the step's own draws and rows are read again below)
            self.carry(self.p[VO_TAILS] + 2 * step, self.p[VO_STATE] + 3 * np, 2)
        self.run.run[ST_MOVED](np, 0, 2, StepInts(self.p[VO_UP]))
        if data:
            self.data_gradient(step)
            self.run.run[ST_ADD](self.p[VS_NF], 0, 2, StepInts(self.p[VO_FULL], self.p[VO_YBAR], self.p[VO_GLOSS] + step))
        self.run.run[ST_OPT_PULL](np, 0, 40, StepInts(step))
        self.run.run[ST_MOST]((np + FLAG_RUN - 1) // FLAG_RUN, 0, 4 * FLAG_RUN, StepInts(step))
        self.run.run[ST_REACH](1, 0, 4 * (np // FLAG_RUN + 1), StepInts())
        for far in range(2):  # small-loop(the two points of the difference: on the step's own noise and rows, which stand)
            self.run.run[ST_SHIFT](np, 0, 4, StepInts(step, 1 if far == 0 else -1))
            self.natural()
            self.evaluated(step)
            self.gradient()
            self.run.run[ST_MOVED](np, 0, 2, StepInts(self.p[VO_UP] if far == 0 else self.p[VO_GRAD]))
            if data:
                self.data_gradient(step)
                if far == 0:
                    self.carry(self.p[VO_FULL], self.p[VO_YUP], self.p[VS_NF])
        self.run.run[ST_CURVE](np, 0, 8, StepInts(self.p[VO_UP], self.p[VO_GRAD], self.p[VO_LAM]))
        if data:
            self.run.run[ST_CURVE](self.p[VS_NF], 0, 8, StepInts(self.p[VO_YUP], self.p[VO_FULL], self.p[VO_YBAR]))

    def data_gradient(mut self, step: Int) raises:
        """The gradient of the loss in the data the caller gave, zeros in the rows that were not read: those of the step stand dealt
        (`rows`)."""
        if self.p[VS_NI] > 0:
            self.fill(VO_FULL, self.p[VS_NF])
        self.run.run[ST_DATA](self.p[VS_NA], 0, 2 * self.p[VS_S] + 8, StepInts(step))

    # ------------------------------------------------------------ the Laplace approximation
    def curve(mut self, where: String) raises:
        """The scale of the Laplace approximation at the mode in VO_C, and its parameters in VO_OUT (vi/scale_cells.mojo): the Hessian
        by the programs' own second derivatives, or, of a replayed model, by the differences of its exact gradient at two points a
        number. A mode that is no maximum is refused."""
        var d = self.p[VS_D]
        self.rows(0)
        if self.at_density >= 0:
            self.run.run[ST_NUDGE](self.p[VS_S] * d, 0, 4, StepInts())
            self.run.run[ST_SITE](self.p[VS_S] * self.p[VS_K], 0, 60 * self.p[VS_X] // self.p[VS_K], StepInts())
            self.value()
            self.back()
            self.run.run[ST_DIFFER](d * d, 0, 12, StepInts())
        else:
            self.spread()
            self.value()
            self.back()
            var whole = self.p[VS_X] + self.p[VS_NA]
            # the programs at the mode once, then a product of their second derivatives a column
            self.run.run[ST_TAPE](1 + self.p[VS_HAS_PRIOR], 0, self.work, StepInts(self.slots))
            self.run.run[ST_HESSIAN](d, 2 * d + 2 * whole + self.p[VS_X] + self.slots, 2 * self.work, StepInts(self.slots))
        for c in range(d):  # driver-loop: over the columns of the factor
            self.run.run[ST_PIVOT](1, 0, 2 * c + 8, StepInts(c))
            self.run.run[ST_COLUMN](d - 1 - c, 0, 2 * c + 8, StepInts(c))
            if c % FLUSH == FLUSH - 1:
                self.run.finish()
        self.run.run[ST_TRIANGLE](d, 0, d * d, StepInts())
        self.run.run[ST_LAPLACE_OUT](d + d * (d + 1) // 2, 0, 1, StepInts())
        # the last pivot, one word: a pivot that was not positive has made it a NaN
        var last = self.run.take(self.p[VO_H], 1)[0]
        if last != last:
            raise Error("ValueError: " + where + ": the log density is not concave at the mode found, so it has no Laplace approximation "
                        + "there: take more steps, or another start")

    # ------------------------------------------------------------ a predictive program
    def predict_inputs(mut self) raises:
        """Every sample's inputs side by side: its sites, the data, its noise."""
        self.aside(VO_XS, 0, self.p[VS_X], ASIDE_ROWS)
        self.aside(VO_ARGS, self.p[VS_X], self.p[VS_NA], ASIDE_SHARED)
        self.aside(VO_EPS, self.p[VS_X] + self.p[VS_NA], self.p[VS_NOISE], ASIDE_ROWS)

    def predict(mut self) raises:
        """The predictive program at every sample in VO_XS."""
        var s = self.p[VS_S]
        var na = self.p[VS_NA]
        var noise = self.p[VS_NOISE]
        if noise > 0:
            self.run.run[ST_NOISE](s * noise, 0, 150, StepInts(0, 1, self.p[VO_EPS], self.p[VS_UNIFORM]))
        if self.at_predict < 0:
            self.run.run[ST_PREDICT](s, self.slots, self.work, StepInts())
            return
        if self.together[self.at_predict]:
            self.predict_inputs()
            self.asked.value(self.at_predict, self.run.at(self.side(0)), self.run.at(self.side(self.p[VS_X])), self.place(VO_OUT))
            return
        if noise > 0:
            self.carry(self.p[VO_ARGS], self.p[VO_POINT], na)
        for k in range(s):  # driver-loop: over the samples' replays (a call of the library each)
            var behind = self.place(VO_ARGS)
            if noise > 0:
                self.carry(self.p[VO_EPS] + k * noise, self.p[VO_POINT] + na, noise)
                behind = self.place(VO_POINT)
            self.asked.value(self.at_predict, self.place(VO_XS, k * self.p[VS_X]), behind, self.place(VO_OUT, k * self.p[VS_M]))

    def predict_pull(mut self) raises:
        """The pull of the gradient in VO_GIVEN: in the samples to VO_GX, in the data to VO_FULL."""
        var s = self.p[VS_S]
        var na = self.p[VS_NA]
        var x = self.p[VS_X]
        var noise = self.p[VS_NOISE]
        if noise > 0:
            self.run.run[ST_NOISE](s * noise, 0, 150, StepInts(0, 1, self.p[VO_EPS], self.p[VS_UNIFORM]))
        if self.at_predict < 0:
            self.run.run[ST_PREDICT_PULL](s, self.slots, self.work, StepInts())
        elif self.together[self.at_predict]:
            self.predict_inputs()
            self.at_once(self.at_predict, x + na, VO_OUT, self.p[VO_GIVEN])
            self.slopes_back(0, x, VO_GX)
            self.slopes_back(x, na, VO_GA)
        else:
            self.carry(self.p[VO_ARGS], self.p[VO_POINT] + x, na)  # (behind every sample's sites in turn: a replay writes past them)
            for k in range(s):  # driver-loop: over the samples' replays (a call of the library each)
                self.carry(self.p[VO_XS] + k * x, self.p[VO_POINT], x)
                self.asked.pulls(self.at_predict, self.place(VO_POINT), self.place(VO_EPS, k * noise), self.place(VO_OUT),
                                 self.place(VO_GIVEN, k * self.p[VS_M]), 0, self.place(VO_POINT, x + na), 0, 1)
                self.carry(self.p[VO_POINT] + x + na, self.p[VO_GX] + k * x, x)
                self.carry(self.p[VO_POINT] + 2 * x + na, self.p[VO_GA] + k * na, na)
        self.run.run[ST_SUM](na, 0, s, StepInts())

    def close(mut self) raises:
        """The end of a call that went well: everything waited for, what its replays moved counted, their sessions ended."""
        self.run.finish()
        self.asked.count_crossings()
        self.asked.close()


# ---------------------------------------------------------------- the parts a call needs


def lay_loss(mut lay: ViLayout, model: ViModel, guide: ViGuide, settings: ViSettings, steps: Int, data: Bool):
    """The places of what a loss and its gradient read and write. The host's words (the state or the parameters among them) are
    held before."""
    var s = lay.p[VS_S]
    var d = lay.p[VS_D]
    var x = lay.p[VS_X]
    var k = lay.p[VS_K]
    var np = lay.p[VS_P]
    var na = lay.p[VS_NA]
    lay.p[VS_LOSS] = settings.loss
    lay.p[VS_OPTIM] = settings.optim
    lay.p[VS_STABLE] = 1 if settings.stable else 0
    lay.p[VS_SCORE] = 1 if settings.loss == LS_GRAPH else 0
    lay.p[VS_UNIFORM] = 1 if guide.uniform else 0
    lay.p[VS_HAS_PRIOR] = 1 if model.prior.given else 0
    lay.p[VS_ENTROPY] = 1
    lay.program(VS_PLAN, model.density)
    lay.program(VS_PLAN_PRIOR, model.prior)
    lay.program(VS_PLAN_DRAW, guide.draw)
    lay.program(VS_PLAN_DENSITY, guide.density)
    lay.room(VO_ARGS, lay.p[VS_NF])
    if lay.p[VS_NI] > 0:
        lay.room(VO_DEALT, lay.p[VS_B])
        lay.room(VO_BATCH, na)
    else:
        lay.p[VO_BATCH] = lay.p[VO_ARGS]
    lay.room(VO_EPS, s * lay.p[VS_NE])
    lay.room(VO_U, s * d)
    lay.room(VO_XS, s * x)
    lay.room(VO_R1V, s)
    lay.room(VO_R1G, s * x)
    lay.room(VO_R2V, s if model.prior.given else 0)
    lay.room(VO_R2G, s * x if model.prior.given else 0)
    lay.room(VO_GX, s * x)
    lay.room(VO_GU, s * max(d, x))
    lay.room(VO_LS, s * k)
    lay.room(VO_LP, s)
    lay.room(VO_LQ, s)
    if s > 1 and (guide.kind == GK_NORMAL or guide.kind == GK_FULL):  # (one particle makes its own)
        lay.room(VO_LOGS, d)
    if s > WEIGH_RUN:
        lay.room(VO_PARTS, 2 * weigh_runs(s))
    lay.room(VO_FS, s)
    lay.room(VO_KL, k)
    lay.room(VO_LOSS, steps)
    lay.room(VO_GRAD, max(np, lay.p[VS_PN]))
    lay.room(VO_FLAG, 1)
    lay.room(VO_CHUNKS, np // FLAG_RUN + 1)
    if data:
        lay.room(VO_GA, s * na)
        lay.room(VO_FULL, lay.p[VS_NF])
    var replayed = model.density.replayed
    var point = 2 * (x + na) if replayed and data else 0
    if guide.kind == GK_PROGRAM:
        lay.room(VO_LQG, s * (np + x))
        lay.room(VO_GP, s * np)
        point = max(point, np + x)
    lay.room(VO_POINT, point)
    if guide.kind == GK_LOW_RANK:
        var r = lay.p[VS_RANK]
        lay.room(VO_M, r * r + 1)
        lay.room(VO_BW, d * r)
        lay.room(VO_DG, d)
        lay.room(VO_PJ, s * r)
        lay.room(VO_AV, s * d)
        lay.room(VO_QV, s * r)
    lay.widened()


def lay_steps(mut lay: ViLayout, steps: Int, data: Bool):
    """The places of a run's derivative (`pull_back`), beside `lay_loss`'s."""
    var np = lay.p[VS_P]
    lay.room(VO_HIST, (steps + 1) * 3 * np)
    lay.room(VO_KEPT, 0 if data else steps * (np + 3))
    lay.room(VO_LAM, 3 * np + ST_WORDS)
    lay.room(VO_TURN, np)
    lay.room(VO_UP, np)
    lay.room(VO_MOST, 2 * ((np + FLAG_RUN - 1) // FLAG_RUN) + 1)
    lay.room(VO_GLOSS, steps)
    lay.room(VO_GSTATE, 3 * np)
    lay.room(VO_TAILS, 2 * steps if lay.p[VS_STABLE] != 0 else 0)
    lay.room(VO_GIVEN, lay.p[VS_PN])
    lay.room(VO_OUT, 3 * np + ST_WORDS)
    if data:
        lay.room(VO_YBAR, lay.p[VS_NF])
        lay.room(VO_YUP, lay.p[VS_NF])


def lay_curve(mut lay: ViLayout):
    """The places of the Laplace approximation's matrices, beside `lay_loss`'s."""
    var d = lay.p[VS_D]
    lay.room(VO_TAPE, 2 * lay.slots * (1 + lay.p[VS_HAS_PRIOR]))
    lay.room(VO_H, d * d)
    lay.room(VO_TRIL, d * (d + 1) // 2)
    lay.room(VO_OUT, d + d * (d + 1) // 2)


def lay_draws(mut lay: ViLayout, guide: ViGuide, noise: Int):
    """The places of the draws of a guide, and of their pull. `noise`: the predictive program's numbers a sample."""
    var s = lay.p[VS_S]
    var d = lay.p[VS_D]
    var x = lay.p[VS_X]
    lay.p[VS_UNIFORM] = 1 if guide.uniform else 0
    lay.program(VS_PLAN_DRAW, guide.draw)
    if lay.p[VS_MARGINAL] == 0:
        lay.room(VO_EPS, s * max(lay.p[VS_NE], noise))
    lay.room(VO_U, s * d)
    lay.room(VO_XS, s * x)
    lay.room(VO_LS, s * lay.p[VS_K])
    lay.room(VO_GX, s * x)
    lay.room(VO_GU, s * max(d, x))
    lay.room(VO_DG, d)
    lay.room(VO_GP, s * lay.p[VS_P] if guide.kind == GK_PROGRAM else 0)
    lay.room(VO_POINT, x if guide.kind == GK_PROGRAM else 0)
    lay.room(VO_GRAD, max(lay.p[VS_P], lay.p[VS_PN]))
    lay.widened()
