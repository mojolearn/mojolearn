# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DRIVER of the orthogonal distance regression, written against a column (odr/column.mojo): the trust-region Levenberg-Marquardt method of ODRPACK
(P. Boggs, R. Byrd and R. Schnabel, SIAM J. Sci. Stat. Comput. 8, 1987, 1052-1078; P. Boggs, R. Byrd, J. Rogers and R. Schnabel, User's Reference
Guide for ODRPACK, NISTIR 92-4834, 1992) with J. More's rules for the radius and the parameter alpha (The Levenberg-Marquardt algorithm:
implementation and theory, 1978). Everything of a data's size is a launch of odr/cells.mojo; the driver reads a few numbers a step.

A STEP. The Gauss-Newton step (alpha = 0) is taken where it lies within a tenth of the radius; else alpha is found by Newton's method on the step's
length, at most ten steps of it, each one elimination. The first radius is taufac times the first Gauss-Newton step's length.
AN IMPLICIT MODEL f(x + delta, beta) = 0 is fitted by the penalty method: the sum of r |f|^2 + delta' Wd delta for r = 10, 100, .., each from the one before it,
until the penalty's part is below sstol of the corrections'. The elimination loses nothing as r grows (odr/cells.mojo).

THE DERIVATIVES are the model's exact ones, those of the programs given for them, or, where a caller gives their steps, quotients of differences.

ONE CALL A RUN, no state. A RESTART goes on from `work` (odr/words.mojo WR_*): the point and the numbers the next step begins with, in float64, the
rest being made again from them by the same operations, so a run of a iterations gone on with for b has the words of one of a + b."""
from std.math import ceildiv
from core.d64_words import D64_ZERO, dfma, dmul, dsqrt64, dv, dw
from odr.adjoint_cells import adjoint_singles, adjoint_slots, curve_words, grad_weight_words
from odr.cells import odr_kept, odr_scale
from odr.column import OdrColumn
from odr.observation import OdrObserved
from odr.packed import OdrData
from odr.words import (
    CK_BEARS, CK_POSITIVE, CK_WEIGHTS, NU_ALPHA, NU_LEN, OC_BACK, OC_CHECK, OC_CORE, OC_COSTS, OC_COVARIANCE, OC_CURVE, OC_DIFFER, OC_FLAGS, OC_JOIN,
    OC_LEAF, OC_NORMS, OC_PLUS, OC_PULL, OC_QUOTIENTS, OC_SCALE, OC_SLOPES, OC_SOLVE, OC_SPAN, OC_SUM, OC_TRIAL, OC_VALUES, OC_WEIGHT, ODR_BOTH, ODR_JOIN,
    ODR_LIMIT, ODR_NO_RANK, ODR_NOT_FULL_RANK, ODR_RUN, ODR_STEP_CONVERGED, ODR_SUM_CONVERGED, OH_ARGS, OH_F, OH_FB, OH_FD, OH_FD_STEP, OH_KEPT, OH_LD, OH_LD_STEP,
    OH_LE, OH_LE_STEP, OH_LEN, OH_M, OH_N, OH_NARGS, OH_NUM, OH_OUT, OH_P, OH_Q, OH_S, OH_S2, OH_SB, OH_SD, OH_SD_STEP, OH_SUMS, OH_T, OH_T2,
    OH_TRI, OH_V, OH_X, OH_Y, OU_CROSS, OU_DEFICIENT, OU_LEN, OU_SIZE, OU_STEP, WF_NONE, WR_LEN, odr_runs, tri_words, weight_each, weight_words,
)
from optimize.quad_words import QuadArgs

#: the penalty of an implicit model's first pass, what each pass multiplies it by, and the largest (float64 holds K' K + I beside it)
comptime ODR_PENALTY = Float64(10.0)
comptime _PENALTY_MOST = Float64(1e18)
comptime _MOST_ALPHAS = 10
#: float64's unit of rounding, ODRPACK's least relative error of a model's values
comptime ODR_UNIT = Float64(2.220446049250313e-16)


@always_inline
def _mul(a: Float64, b: Float64) -> Float64:
    """The rounded product, never joined to a sum."""
    return dv(dmul(dw(a), dw(b)))


@fieldwise_init
struct OdrProgram(ImplicitlyCopyable, Movable):
    """A program among a column's: its places among the 64-bit and the float32 plans, the words one evaluation holds, its inputs, its own
    numbers of an observation and their place, and an evaluation's operations. `slots` 0: none."""

    var at: Int
    var single_at: Int
    var slots: Int
    var inputs: Int
    var own: Int
    var own_at: Int
    var work: Int


struct OdrProblem(Movable):
    """What is asked, read and checked (odr/admit.mojo)."""

    var data: OdrData
    var p: Int
    var nargs: Int
    var args: List[Float32]    # args' numbers where the call holds them, else none and `args_at`
    var args_at: Int
    var args_there: Bool
    var beta0: List[Float64]
    var held: List[Bool]
    var scale_beta: List[Float64]  # none: ODRPACK's own
    var delta0_at: Int
    var scale_delta: Int           # 0 none, 1 one number, 2 (m,), 3 x's shape
    var scale_delta_at: Int
    var scale_delta_number: Float64
    var programs: List[OdrProgram]  # the model, its derivative in beta and in x
    var plans: List[UInt64]
    var singles: List[Float32]
    var columns: List[List[UInt64]]
    var implicit: Bool
    var ordinary: Bool             # x is exact: no corrections
    var given: Bool                # the programs' derivatives are used where there are any
    var compared: Bool             # and compared with the exact ones first
    var variance: Int              # 0 at derivatives made again at the solution, 1 at the last step's, 2 none
    var taufac: Float64
    var sstol: Float64
    var partol: Float64
    var maxit: Int
    var penalty: Float64
    # the steps of differences, a part of a number's size each: none: the exact derivative
    var step_beta: List[Float64]
    var step_delta: Int            # 0 none, 1 `step_delta_number`, 2 (m,), 3 x's shape
    var step_delta_at: Int
    var step_delta_number: Float64
    var central: Bool
    var asks: Bool                 # a program calls functions of the library: the fit runs on odr/asked.mojo's column
    var single: Bool               # and it is fcn: the model's values are float32 numbers
    var fcn_error: Float64         # the relative error of the model's values: ndigit's, else 0 until `measure` finds it
    var weighed_at: Int            # of odr_vjp, where fcn calls functions of the library: its weighed slopes among `plans`
    var weighed_slots: Int         # and the words of a unit that asks them; 0: none
    # a restart's: `work`'s corrections (0: none given), its parameters and its numbers
    var work_at: Int
    var work_there: Bool
    var start: List[Float64]       # none: beta0
    var begun: Int                 # the iterations made before
    var radius: Float64            # above 0: a restart's
    var alpha: Float64

    def __init__(out self, var data: OdrData):
        self.data = data^
        self.p = 0
        self.nargs = 0
        self.args = List[Float32]()
        self.args_at = 0
        self.args_there = False
        self.beta0 = List[Float64]()
        self.held = List[Bool]()
        self.scale_beta = List[Float64]()
        self.delta0_at = 0
        self.scale_delta = 0
        self.scale_delta_at = 0
        self.scale_delta_number = 1.0
        self.programs = List[OdrProgram]()
        self.plans = List[UInt64]()
        self.singles = List[Float32]()
        self.columns = List[List[UInt64]]()
        self.implicit = False
        self.ordinary = False
        self.given = False
        self.compared = False
        self.variance = 0
        self.taufac = 1.0
        self.sstol = 0.0
        self.partol = 0.0
        self.maxit = 50
        self.penalty = ODR_PENALTY
        self.step_beta = List[Float64]()
        self.step_delta = 0
        self.step_delta_at = 0
        self.step_delta_number = 0.0
        self.central = False
        self.asks = False
        self.single = False
        self.fcn_error = 0.0
        self.weighed_at = 0
        self.weighed_slots = 0
        self.work_at = 0
        self.work_there = False
        self.start = List[Float64]()
        self.begun = 0
        self.radius = 0.0
        self.alpha = 0.0

    def program(mut self, var made: OdrObserved):
        """The next of the three programs."""
        self.programs.append(OdrProgram(len(self.plans), len(self.singles), made.slots, made.inputs, made.own, 0, made.work))
        self.plans.extend(made.wide.copy())
        self.singles.extend(made.plan.copy())
        self.columns.append(made.columns.copy())

    def weigh(mut self, wide: List[UInt64], slots: Int):
        """fcn's slopes weighed by an input (optimize/points_asked_plan.mojo `points_weighed`), behind the plans there are."""
        self.weighed_at = len(self.plans)
        self.weighed_slots = slots
        self.plans.extend(wide.copy())

    def no_program(mut self):
        self.programs.append(OdrProgram(0, 0, 0, 0, 0, 0, 0))
        self.columns.append(List[UInt64]())


struct _Laid(Movable):
    """The head being filled, and where the next part stands."""

    var head: List[UInt64]
    var at: Int

    def __init__(out self):
        self.head = List[UInt64](length=OH_LEN, fill=UInt64(0))
        self.at = OH_LEN

    def size(mut self, field: Int, value: Int):
        self.head[field] = UInt64(value)

    def part(mut self, field: Int, words: Int):
        self.head[field] = UInt64(self.at)
        self.at += words


struct OdrRun(Movable):
    """One call on a column: the places of its parts, and what the driver holds between two launches."""

    var g: OdrProblem
    var head: List[UInt64]
    var total: Int
    var runs: Int
    # the parts the head does not name
    var we_given: Int
    var wd_given: Int
    var fix_given: Int
    var beta: Int
    var beta2: Int
    var delta: Int
    var delta2: Int
    var eps: Int
    var eps2: Int
    var compared: Int
    var covariance: Int
    var plus: Int
    var steps_beta: Int
    var steps_delta: Int
    var state: Int     # `work` behind its corrections
    var rows: Int      # the gradient's: OC_CURVE's rows and blocks, the given gradients, lam, the answers
    var blocks: Int
    var given_beta: Int
    var given_delta: Int
    var lam: Int
    var grads: Int
    # the point
    var sum: Float64
    var far: Float64
    var near: Float64
    var size: Float64
    # the step
    var length: Float64
    var moved: Float64
    var deficient: Int
    var whole: Float64         # the Gauss-Newton step's length (below 0: not known), and p' D^2 H^-1 D^2 p of it
    var whole_cross: Float64
    var whole_deficient: Int
    var at_whole: Bool         # the step held is that one
    var alpha: Float64
    var radius: Float64
    var penalty: Float64
    var iterations: Int
    var limit: Int
    var info: Int
    var observed: Int          # the observations whose weight is not 0; after `variances` those of them that a free unknown moves
    var undetermined: Int      # the free parameters the data do not determine, after `variances`
    var fresh: Bool            # the Jacobians held are those of the point
    var sloped: Bool           # some are held

    def __init__(out self, var g: OdrProblem, pulls: Bool):
        var n = g.data.n
        var m = g.data.m
        var q = g.data.q
        var p = g.p
        var runs = odr_runs(n)
        var laid = _Laid()
        var we_each = weight_each(g.data.we) and not g.implicit
        var wd_each = weight_each(g.data.wd)
        var fix_each = g.data.fix == 2 and not g.ordinary
        var scale_each = g.scale_delta == 0 or g.scale_delta == 3
        laid.size(OH_N, n)
        laid.size(OH_Q, q)
        laid.size(OH_M, m)
        laid.size(OH_P, p)
        laid.size(OH_NARGS, g.nargs)
        laid.size(OH_LE_STEP, q * q if we_each else 0)
        laid.size(OH_LD_STEP, m * m if wd_each else 0)
        laid.size(OH_FD_STEP, m if fix_each else 0)
        laid.size(OH_SD_STEP, m if scale_each else 0)
        laid.part(OH_NUM, NU_LEN)
        laid.part(OH_OUT, OU_LEN)
        laid.part(OH_SUMS, runs * max(3, 2 * m))  # (right behind OU_*'s words: read together)
        laid.part(OH_X, n * m)
        laid.part(OH_Y, 0 if g.data.implicit else n * q)
        laid.part(OH_ARGS, g.nargs)
        laid.part(OH_LE, (n if we_each else 1) * q * q)
        laid.part(OH_LD, (n if wd_each else 1) * m * m)
        laid.part(OH_FB, p)
        laid.part(OH_FD, (n if fix_each else 1) * m)
        laid.part(OH_SB, p)
        laid.part(OH_SD, (n if scale_each else 1) * m)
        laid.part(OH_F, n * q * p)
        laid.part(OH_V, n * q * m)
        laid.part(OH_S, p)
        laid.part(OH_T, n * m)
        laid.part(OH_S2, p)
        laid.part(OH_T2, n * m)
        laid.part(OH_TRI, runs * tri_words(p))
        laid.part(OH_KEPT, n * odr_kept(p, q, m))
        var at = laid.at
        self.we_given = at
        at += weight_words(g.data.we, q, n)
        self.wd_given = at
        at += weight_words(g.data.wd, m, n)
        self.fix_given = at
        at += n * m if g.data.fix == 2 else m
        self.beta = at
        at += p
        self.beta2 = at
        at += p
        self.delta = at
        at += n * m
        self.delta2 = at
        at += n * m
        self.eps = at
        at += n * q
        self.eps2 = at
        at += n * q
        self.compared = at
        at += n * q * (p + m) if g.compared else 0
        self.covariance = at
        at += p * p + 2
        self.plus = at
        at += n * (m + q)
        self.steps_beta = at
        at += p if len(g.step_beta) > 0 else 0
        self.steps_delta = at
        at += (n if g.step_delta == 3 else 1) * m if g.step_delta != 0 else 0
        self.state = at
        at += p + WR_LEN
        for k in range(len(g.programs)):  # small-loop(the three programs' own numbers)
            var own = g.programs[k]
            own.own_at = at
            g.programs[k] = own
            at += n * own.own
        self.rows = at
        self.blocks = at
        self.given_beta = at
        self.given_delta = at
        self.lam = at
        self.grads = at
        if pulls:
            self.blocks = self.rows + n * m * (p + 1)
            self.given_beta = self.blocks + n * curve_words(p)
            self.given_delta = self.given_beta + p
            self.lam = self.given_delta + n * m
            self.grads = self.lam + p + 1
            at = self.grads + n * (m + q + g.nargs + grad_weight_words(g.data.we, q) + grad_weight_words(g.data.wd, m))
        self.total = at
        self.runs = runs
        self.head = laid.head.copy()
        self.sum = 0.0
        self.far = 0.0
        self.near = 0.0
        self.size = 0.0
        self.length = 0.0
        self.moved = 0.0
        self.deficient = 0
        self.whole = -1.0
        self.whole_cross = -1.0
        self.whole_deficient = 0
        self.at_whole = False
        self.alpha = g.alpha
        self.radius = g.radius
        self.penalty = g.penalty
        self.iterations = g.begun
        self.limit = g.begun + g.maxit
        self.info = 0
        self.observed = n
        self.undetermined = 0
        self.fresh = False
        self.sloped = False
        self.g = g^

    # ---------------------------------------------------------------- the launches

    @always_inline
    def at(self, field: Int) -> Int:
        return Int(self.head[field])

    def _step_work(self) -> Int:
        """The operations of one observation's elimination."""
        var p = self.g.p
        var q = self.g.data.q
        var m = self.g.data.m
        return 16 * (q * q * (p + m) + 3 * q * m * m + m * m * m + q * q * m + q * q * (p + q) + 1)

    def _kept_work(self) -> Int:
        """The operations of what is made of one that is kept."""
        var q = self.g.data.q
        var m = self.g.data.m
        return 16 * (q * (self.g.p + m) + m * m + q * q + 1)

    def folded[C: OdrColumn](self, mut c: C, base: Int, width: Int, count: Int, largest: Bool = False) raises:
        """`count` blocks of `width` words from `base` on joined into the first."""
        var step = 1
        while step < count:  # driver-loop: over the levels (the logarithm of the runs)
            c.run[OC_SUM](ceildiv(count, step * ODR_JOIN), 0, 0, ODR_JOIN * width,
                          QuadArgs(i0=base, i1=width, i2=step, i3=count, i4=1 if largest else 0))
            step *= ODR_JOIN

    def told[C: OdrColumn](self, mut c: C) raises -> List[UInt64]:
        """The numbers of OU_*, then the runs' sums joined."""
        self.folded(c, self.at(OH_SUMS), 3, self.runs)
        return c.take(self.at(OH_OUT), OU_LEN + 3)

    def values[C: OdrColumn](self, mut c: C, which: Int, beta: Int, delta: Int, dst: Int, count: Int, less_y: Bool) raises:
        """Program `which` at every observation."""
        var own = self.g.programs[which]
        c.run[OC_VALUES](self.g.data.n, own.slots, 0, own.work,
                         QuadArgs(i0=beta, i1=delta, i2=dst, i3=1 if less_y else 0, i4=count, i7=own.own, i8=own.own_at, i9=own.at))

    def exact[C: OdrColumn](self, mut c: C, of_beta: Bool, of_x: Bool) raises:
        """The model's exact Jacobians at the point, one or both."""
        if not (of_beta or of_x):
            return
        var own = self.g.programs[0]
        c.run[OC_SLOPES](self.g.data.n, 2 * own.slots + self.g.data.q, 0, 2 * own.work * (self.g.p + self.g.data.m),
                         QuadArgs(i0=self.beta, i1=self.delta, i5=1 if of_beta else 0, i6=1 if of_x else 0, i7=own.own, i8=own.own_at, i9=own.at))

    def quotients[C: OdrColumn](self, mut c: C, of_beta: Bool, of_x: Bool) raises:
        """The model's Jacobians at the point by differences, one or both."""
        if not (of_beta or of_x):
            return
        var own = self.g.programs[0]
        c.run[OC_QUOTIENTS](self.g.data.n, own.slots + self.g.data.q, 0, own.work * (2 * (self.g.p + self.g.data.m) + 1),
                            QuadArgs(i0=self.beta, i1=self.delta, i2=self.steps_beta, i3=self.steps_delta,
                                     i4=self.g.data.m if self.g.step_delta == 3 else 0, i5=1 if of_beta else 0, i6=1 if of_x else 0, i7=own.own,
                                     i8=own.own_at, i9=own.at, i10=1 if self.g.central else 0))

    def slopes[C: OdrColumn](mut self, mut c: C) raises:
        """The Jacobians at the point: the programs given for them, else the exact ones, or differences where their steps are given."""
        if self.fresh:
            return
        var by_beta = self.g.given and self.g.programs[1].slots > 0
        var by_x = self.g.given and self.g.programs[2].slots > 0
        var step_beta = not by_beta and len(self.g.step_beta) > 0
        var step_x = not by_x and self.g.step_delta != 0
        self.exact(c, not (by_beta or step_beta), not (by_x or step_x))
        self.quotients(c, step_beta, step_x)
        if by_beta:
            self.values(c, 1, self.beta, self.delta, self.at(OH_F), self.g.data.q * self.g.p, False)
        if by_x:
            self.values(c, 2, self.beta, self.delta, self.at(OH_V), self.g.data.q * self.g.data.m, False)
        self.fresh = True
        self.sloped = True

    def eliminated[C: OdrColumn](self, mut c: C, alpha: Float64, second: Bool) raises:
        """The observations' rows as one triangle, their eliminations kept. `second`: those kept are this alpha's, at the same Jacobians."""
        c.put(self.at(OH_NUM) + NU_ALPHA, List[UInt64](length=1, fill=dw(alpha)))
        var p = self.g.p
        c.run[OC_LEAF](self.runs, max(self.g.data.m, p + 1), 0,
                       ODR_RUN * ((self._kept_work() if second else self._step_work()) + 16 * self.g.data.q * p * p),
                       QuadArgs(i1=self.delta, i2=self.eps, i3=1 if second else 0))
        var step = 1
        while step < self.runs:  # driver-loop: over the levels (the logarithm of the runs)
            c.run[OC_JOIN](ceildiv(self.runs, step * ODR_JOIN), p + 1, 0, 8 * ODR_JOIN * p * p * p, QuadArgs(i2=step, i3=self.runs))
            step *= ODR_JOIN

    def moves[C: OdrColumn](self, mut c: C, alpha: Float64, second: Bool) raises -> List[UInt64]:
        """The step for alpha, or H^-1 D^2 of the step held, and the numbers told of it."""
        self.eliminated(c, alpha, second)
        var a = QuadArgs(i1=self.delta, i2=self.eps, i3=1 if second else 0)
        c.run[OC_CORE](1, self.g.p + 1, 0, 1, a)
        c.run[OC_BACK](self.g.data.n, self.g.data.m + self.g.data.q, 0, self._kept_work(), a)
        c.run[OC_NORMS](self.runs, self.g.data.q, 0, ODR_RUN * self._step_work(), a)
        return self.told(c)

    # ---------------------------------------------------------------- the start

    def _weight[C: OdrColumn](self, mut c: C, given: Int, dst: Int, form: Int, kind: Int, k: Int, strict: Bool) raises -> List[UInt64]:
        """The factors of one weight, and how many are none and how many are not 0."""
        var units = self.g.data.n if weight_each(form) else 1
        c.run[OC_WEIGHT](units, k * k, 0, 8 * k * k * (k + 1), QuadArgs(i0=given, i1=dst, i2=form, i3=kind, i4=k, i5=self.g.data.n,
                                                                       i6=1 if strict else 0))
        return self._checked(c, dst, k * k, units, CK_WEIGHTS)

    def _checked[C: OdrColumn](self, mut c: C, at: Int, width: Int, count: Int, question: Int) raises -> List[UInt64]:
        var runs = odr_runs(count)
        c.run[OC_CHECK](runs, 0, 0, ODR_RUN * width, QuadArgs(i0=at, i1=width, i2=count, i3=question))
        self.folded(c, self.at(OH_SUMS), 2, runs)
        return c.take(self.at(OH_SUMS), 2)

    def _penalized[C: OdrColumn](self, mut c: C) raises:
        """The factor of an implicit model's weight, sqrt(r) times the identity."""
        var q = self.g.data.q
        var root = dw(dsqrt64(self.penalty))
        var l = List[UInt64](length=q * q, fill=D64_ZERO)
        for r in range(q):  # small-loop(the response)
            l[r * q + r] = root
        c.put(self.at(OH_LE), l^)

    def open[C: OdrColumn](mut self, mut c: C, where: String) raises:
        """The arrays onto the column, the weights' factors, the scales and the start."""
        var n = self.g.data.n
        var m = self.g.data.m
        var q = self.g.data.q
        var p = self.g.p
        c.put(0, self.head.copy())
        c.load(self.at(OH_X), self.g.data.x_at, m, n, self.g.data.x_there)
        if not self.g.data.implicit:
            c.load(self.at(OH_Y), self.g.data.y_at, q, n, self.g.data.y_there)
        var args_at = self.g.args_at if self.g.args_at != 0 else Int(self.g.args.unsafe_ptr())
        c.load(self.at(OH_ARGS), args_at, 1, self.g.nargs, self.g.args_there)
        for k in range(len(self.g.programs)):  # small-loop(the three programs' own numbers)
            c.put(self.g.programs[k].own_at, self.g.columns[k].copy())
        # the weights
        c.load(self.wd_given, self.g.data.wd_at, 1, weight_words(self.g.data.wd, m, n), self.g.data.wd_there)
        if dv(self._weight(c, self.wd_given, self.at(OH_LD), self.g.data.wd, self.g.data.wd_kind, m, True)[0]) != 0.0:
            raise Error("ValueError: " + where + ": wd, sx or covx: every weight of x must be positive and finite, and every matrix of them positive "
                        + "definite")
        if self.g.implicit:
            self._penalized(c)
        else:
            c.load(self.we_given, self.g.data.we_at, 1, weight_words(self.g.data.we, q, n), self.g.data.we_there)
            var found = self._weight(c, self.we_given, self.at(OH_LE), self.g.data.we, self.g.data.we_kind, q, False)
            if dv(found[0]) != 0.0:
                raise Error("ValueError: " + where + ": we, sy or covy: no weight of y may be negative or not finite, every matrix of them must be "
                            + "positive semidefinite, every standard deviation positive and every covariance positive definite")
            self.observed = Int(dv(found[1])) if weight_each(self.g.data.we) else (n if dv(found[1]) != 0.0 else 0)
        # what is held, and the scales
        var flags = List[UInt64](length=p, fill=UInt64(1))
        for k in range(p):  # small-loop(the parameters)
            if self.g.held[k]:
                flags[k] = UInt64(0)
        c.put(self.at(OH_FB), flags^)
        if self.g.ordinary or self.g.data.fix == 0:
            c.put(self.at(OH_FD), List[UInt64](length=m, fill=UInt64(0 if self.g.ordinary else 1)))
        else:
            var words = n * m if self.g.data.fix == 2 else m
            c.load(self.fix_given, self.g.data.fix_at, m, words // m, False)
            c.run[OC_FLAGS](words, 0, 0, 1, QuadArgs(i0=self.fix_given, i1=self.at(OH_FD)))
        c.put(self.at(OH_SB), self._beta_scales())
        if self.g.scale_delta == 0:
            c.run[OC_SPAN](self.runs, 0, 0, 8 * ODR_RUN * m, QuadArgs())
            self.folded(c, self.at(OH_SUMS), 2 * m, self.runs, True)
            c.run[OC_SCALE](n, 0, 0, 8 * m, QuadArgs())
        else:
            if self.g.scale_delta == 1:
                c.put(self.at(OH_SD), List[UInt64](length=m, fill=dw(self.g.scale_delta_number)))
            else:
                c.load(self.at(OH_SD), self.g.scale_delta_at, m, n if self.g.scale_delta == 3 else 1, False)
            if dv(self._checked(c, self.at(OH_SD), m, n if self.g.scale_delta == 3 else 1, CK_POSITIVE)[0]) != 0.0:
                raise Error("ValueError: " + where + ": scld must hold positive numbers")
        # the steps of differences
        if len(self.g.step_beta) > 0:
            var steps = List[UInt64](capacity=p)
            for k in range(p):  # small-loop(the parameters)
                steps.append(dw(self.g.step_beta[k]))
            c.put(self.steps_beta, steps^)
        if self.g.step_delta == 1:
            c.put(self.steps_delta, List[UInt64](length=m, fill=dw(self.g.step_delta_number)))
        elif self.g.step_delta != 0:
            var rows = n if self.g.step_delta == 3 else 1
            c.load(self.steps_delta, self.g.step_delta_at, m, rows, False)
            if dv(self._checked(c, self.steps_delta, m, rows, CK_POSITIVE)[0]) != 0.0:
                raise Error("ValueError: " + where + ": stpd must hold positive numbers")
        # the start
        var start = List[UInt64](capacity=p)
        for k in range(p):  # small-loop(the parameters)
            start.append(dw(self._from(k)))
        c.put(self.beta, start^)
        if self.g.work_at != 0 and not self.g.ordinary:
            c.load_words(self.delta, self.g.work_at, m, n, self.g.work_there)
        elif self.g.delta0_at != 0 and not self.g.ordinary:
            c.load(self.delta, self.g.delta0_at, m, n, False)
        else:
            c.run[OC_FLAGS](n * m, 0, 0, 1, QuadArgs(i0=self.delta, i1=self.delta, i2=1))  # zeros

    def _beta_scales(self) -> List[UInt64]:
        """sclb, or ODRPACK's own by beta0."""
        var scales = List[UInt64](capacity=self.g.p)
        if len(self.g.scale_beta) > 0:
            for k in range(self.g.p):  # small-loop(the parameters)
                scales.append(dw(self.g.scale_beta[k]))
            return scales^
        var most = 0.0
        var inverse = 0.0
        for k in range(self.g.p):  # small-loop(the parameters)
            var v = abs(self.g.beta0[k])
            most = max(most, v)
            if v != 0.0:
                inverse = max(inverse, 1.0 / v)
        for k in range(self.g.p):  # small-loop(the parameters)
            scales.append(odr_scale(dw(abs(self.g.beta0[k])), dw(most), dw(inverse)))
        return scales^

    # ---------------------------------------------------------------- one minimization

    def _from(self, k: Int) -> Float64:
        """Where parameter k starts: beta0, or a restart's."""
        return self.g.start[k] if len(self.g.start) > 0 else self.g.beta0[k]

    def _beta_size(self) -> Float64:
        """|S beta|^2 at the start, by OC_TRIAL's operations: a restart begins with the word its run ended with."""
        var scales = self._beta_scales()
        var size = D64_ZERO
        for k in range(self.g.p):  # small-loop(the parameters)
            var v = dmul(scales[k], dw(self._from(k)))
            size = dfma(v, v, size)
        return dv(size)

    def _measured[C: OdrColumn](self, mut c: C, delta: Int, eps: Int) raises -> List[UInt64]:
        """The sums at a point whose eps is there."""
        c.run[OC_COSTS](self.runs, 0, 0, 4 * ODR_RUN * (self.g.data.q * self.g.data.q + self.g.data.m * self.g.data.m),
                        QuadArgs(i1=delta, i2=eps))
        return self.told(c)

    def begin[C: OdrColumn](mut self, mut c: C, where: String) raises:
        """The sums at the start."""
        self.values(c, 0, self.beta, self.delta, self.eps, self.g.data.q, not self.g.data.implicit)
        self._taken(self._measured(c, self.delta, self.eps))
        self.size += self._beta_size()
        if not (self.sum - self.sum == 0.0):
            raise Error("ValueError: " + where + ": the model is not finite at beta0" + (" and delta0" if self.g.delta0_at != 0 else ""))

    def measure[C: OdrColumn](mut self, mut c: C) raises:
        """The relative error of the model's values, as ODRPACK measures it: the model of the first observation at beta (1 + j h), j = -2 .. 2 and
        h a hundred units of rounding, over parameters that are free; the line through the five taken off, the largest part of the value that is
        left; never less than the unit. Between `open` and `begin`: the places of the point tried are free then."""
        var p = self.g.p
        var q = self.g.data.q
        var own = self.g.programs[0]
        var values = List[Float64](capacity=5 * q)
        for j in range(-2, 3):  # small-loop(the five places)
            var words = List[UInt64](capacity=p)
            for k in range(p):  # small-loop(the parameters)
                var b = self._from(k)
                words.append(dw(b if self.g.held[k] else b + _mul(100.0 * Float64(j) * ODR_UNIT, b)))
            c.put(self.beta2, words^)
            c.run[OC_VALUES](1, own.slots, 0, own.work,
                             QuadArgs(i0=self.beta2, i1=self.delta, i2=self.eps2, i3=0, i4=q, i7=own.own, i8=own.own_at, i9=own.at))
            var told = c.take(self.eps2, q)
            for l in range(q):  # small-loop(the response)
                values.append(dv(told[l]))
        var most = ODR_UNIT
        for l in range(q):  # small-loop(the response)
            var level = 0.0
            var slope = 0.0
            for j in range(5):  # small-loop(the five places)
                level += values[j * q + l]
                slope += _mul(Float64(j - 2), values[j * q + l])
            level = _mul(0.2, level)
            slope = _mul(0.1, slope)
            var middle = abs(values[2 * q + l])
            var relative = middle != 0.0 and abs(values[q + l] + values[3 * q + l]) > 100.0 * ODR_UNIT
            for j in range(5):  # small-loop(the five places)
                var rest = abs(values[j * q + l] - (level + _mul(Float64(j - 2), slope)))
                if relative:
                    rest = rest / middle
                if rest > most:  # (never of a NaN: `begin` refuses a model that is not finite)
                    most = rest
        self.g.fcn_error = most

    def _taken(mut self, told: List[UInt64]):
        self.far = dv(told[OU_LEN])
        self.near = dv(told[OU_LEN + 1])
        self.sum = self.far + self.near
        self.size = dv(told[OU_LEN + 2])

    def compare[C: OdrColumn](mut self, mut c: C, where: String) raises:
        """The programs given for the derivatives against the exact ones, at the start."""
        self.exact(c, True, True)
        var sizes: List[Int] = [self.g.data.q * self.g.p, self.g.data.q * self.g.data.m]
        var exact: List[Int] = [self.at(OH_F), self.at(OH_V)]
        var names: List[String] = ["fjacb", "fjacd"]
        var wrts: List[String] = ["beta", "x"]
        for k in range(2):  # small-loop(the two derivatives)
            if self.g.programs[k + 1].slots == 0 or (k == 1 and self.g.ordinary):
                continue
            var any_held = False
            for e in range(len(self.g.held)):  # small-loop(the parameters)
                any_held = any_held or self.g.held[e]
            if (k == 0 and any_held) or (k == 1 and self.g.data.fix != 0):
                continue  # (an exact column that is not needed is not made)
            self.values(c, k + 1, self.beta, self.delta, self.compared, sizes[k], False)
            c.run[OC_DIFFER](self.runs, 0, 0, 8 * ODR_RUN * sizes[k], QuadArgs(i0=exact[k], i1=self.compared, i2=self.g.data.n, i3=sizes[k]))
            self.folded(c, self.at(OH_SUMS), 1, self.runs)
            var wrong = Int(dv(c.take(self.at(OH_SUMS), 1)[0]))
            if wrong > 0:
                raise Error("ValueError: " + where + ": " + names[k] + " is not the derivative of fcn in " + wrts[k] + ": " + String(wrong)
                            + " of its numbers differ from the exact ones at the start")

    def _found(mut self, told: List[UInt64]):
        """The step's numbers."""
        self.deficient = Int(told[OU_DEFICIENT])
        self.length = dsqrt64(dv(told[OU_STEP]) + dv(told[OU_LEN]))
        self.moved = dv(told[OU_LEN + 1])

    def _step[C: OdrColumn](mut self, mut c: C, alpha: Float64) raises:
        self._found(self.moves(c, alpha, False))
        self.at_whole = alpha == 0.0

    def _cross[C: OdrColumn](self, mut c: C, alpha: Float64) raises -> Float64:
        """p' D^2 H^-1 D^2 p of the step p held: -|D p| times the derivative of |D p| in alpha."""
        var told = self.moves(c, alpha, True)
        return dv(told[OU_CROSS]) + dv(told[OU_LEN + 2])

    def _within[C: OdrColumn](mut self, mut c: C) raises:
        """The step of length `radius`, to a tenth (More's rules)."""
        if self.whole < 0.0:
            self._step(c, 0.0)
            self.whole = self.length
            self.whole_deficient = self.deficient
            if self.radius <= 0.0:
                self.radius = _mul(self.g.taufac, self.whole) if self.whole > 0.0 else self.g.taufac
        if self.whole <= _mul(1.1, self.radius):
            if not self.at_whole:
                self._step(c, 0.0)
            self.alpha = 0.0
            return
        var low = 0.0
        if self.whole_deficient == 0:
            if self.whole_cross < 0.0:
                if not self.at_whole:
                    self._step(c, 0.0)
                self.whole_cross = self._cross(c, 0.0)
            if self.whole_cross > 0.0:
                low = _mul(_mul((self.whole - self.radius) / self.radius, self.whole), self.whole) / self.whole_cross
        var high = 0.0  # (none)
        var alpha = max(self.alpha, low)
        if alpha == 0.0:
            alpha = _mul(1e-3, self.moved / _mul(self.whole, self.whole))
            if not (alpha > 0.0):
                alpha = 1e-3
        for turn in range(_MOST_ALPHAS):  # driver-loop: over the trials of alpha
            self._step(c, alpha)
            var over = self.length - self.radius
            if abs(over) <= _mul(0.1, self.radius) or turn == _MOST_ALPHAS - 1:
                break
            var cross = self._cross(c, alpha)
            if over > 0.0:
                low = max(low, alpha)
            else:
                high = alpha
            var next = alpha + _mul(_mul(over / self.radius, self.length), self.length) / cross if cross > 0.0 else 2.0 * alpha
            next = max(low, next)
            if high > 0.0 and (next >= high or next <= low):
                next = 0.5 * (low + high)
            if next == alpha:
                break
            alpha = next
        self.alpha = alpha

    def descend[C: OdrColumn](mut self, mut c: C) raises:
        """The minimum from the point held, within the iterations left; `info`."""
        while True:  # driver-loop: over the iterations
            if self.sum == 0.0:
                self.info = ODR_SUM_CONVERGED  # (an exact fit)
                return
            if self.iterations >= self.limit:
                self.info = ODR_LIMIT
                return
            self.slopes(c)
            self.iterations += 1
            self.whole = -1.0
            self.whole_cross = -1.0
            self.at_whole = False
            while True:  # driver-loop: over the steps tried from one point
                self._within(c)
                if not (self.moved - self.moved == 0.0):
                    raise Error("ValueError: mojolearn.odr: the derivative of the model is not finite at iteration " + String(self.iterations))
                c.run[OC_TRIAL](self.g.data.n + 1, 0, 0, 4 * self.g.data.m,
                                QuadArgs(i0=self.beta, i1=self.delta, i2=self.beta2, i4=self.delta2))
                self.values(c, 0, self.beta2, self.delta2, self.eps2, self.g.data.q, not self.g.data.implicit)
                var told = self._measured(c, self.delta2, self.eps2)
                var sum = dv(told[OU_LEN]) + dv(told[OU_LEN + 1])
                # what was gained of the sum of squares, and what the linear model gains
                var gained = 1.0 - sum / self.sum if sum < _mul(100.0, self.sum) else -1.0
                var linear = self.moved / self.sum
                var damped = _mul(_mul(self.alpha, self.length), self.length) / self.sum
                var promised = linear + 2.0 * damped
                var slope = -(linear + damped)
                var ratio = gained / promised if promised != 0.0 else 0.0
                if ratio <= 0.25:
                    var less = 0.5 if gained >= 0.0 else _mul(0.5, slope) / (slope + _mul(0.5, gained))
                    if not (sum < _mul(100.0, self.sum)) or not (less >= 0.1):
                        less = 0.1
                    self.radius = _mul(less, min(self.radius, 10.0 * self.length))
                    self.alpha = self.alpha / less
                elif self.alpha == 0.0 or ratio >= 0.75:
                    self.radius = 2.0 * self.length
                    self.alpha = 0.5 * self.alpha
                var better = ratio >= 1e-4
                if better:  # the point tried is the point: the places change hands
                    swap(self.beta, self.beta2)
                    swap(self.delta, self.delta2)
                    swap(self.eps, self.eps2)
                    self._taken(told)
                    self.size += dv(told[OU_SIZE])
                    self.fresh = False
                var level = abs(gained) <= self.g.sstol and promised <= self.g.sstol and ratio <= 2.0
                var small = self.radius <= _mul(self.g.partol, dsqrt64(self.size))
                if level or small:
                    self.info = ODR_BOTH if level and small else (ODR_SUM_CONVERGED if level else ODR_STEP_CONVERGED)
                    return
                if better:
                    break

    def minimize[C: OdrColumn](mut self, mut c: C, where: String) raises:
        """The fit."""
        self.begin(c, where)
        if self.g.compared:
            self.compare(c, where)
        self._passes(c)

    def _passes[C: OdrColumn](mut self, mut c: C) raises:
        """One minimization, or an implicit model's, one a penalty, within the iterations left."""
        while True:  # driver-loop: over the penalties (one pass where the model is explicit)
            self.descend(c)
            if not self.g.implicit or self.info == ODR_LIMIT:
                return
            if self.far <= _mul(self.g.sstol, self.near) or self.penalty >= _PENALTY_MOST:
                self.info = ODR_STEP_CONVERGED  # (ODRPACK's one word for an implicit model that ended before its limit)
                return
            self.penalty = _mul(10.0, self.penalty)
            self.radius = 0.0
            self.alpha = 0.0
            self._penalized(c)
            var size = self.size
            self._taken(self._measured(c, self.delta, self.eps))
            self.size = size

    def free_parameters(self) -> Int:
        var free = 0
        for k in range(self.g.p):  # small-loop(the parameters)
            free += 0 if self.g.held[k] else 1
        return free

    def variances[C: OdrColumn](mut self, mut c: C) raises -> List[Float64]:
        """(J' W J)^-1 for the parameters, the corrections taken out, then the triangle's reciprocal condition number; what `info` and the degrees
        of freedom take from the same Jacobians."""
        if self.g.variance == 0 or not self.sloped:
            self.slopes(c)
        self.eliminated(c, 0.0, False)
        var p = self.g.p
        c.run[OC_COVARIANCE](1, p * p + p + 1, 0, 1, QuadArgs(i1=self.covariance))
        var words = c.take(self.covariance, p * p + 2)
        var values = List[Float64](capacity=p * p + 1)
        for k in range(p * p + 1):  # small-loop(the parameters' matrix)
            values.append(dv(words[k]))
        self.undetermined = Int(words[p * p + 1])
        if self.undetermined > 0:
            self.info += ODR_NO_RANK if self.undetermined == self.free_parameters() else ODR_NOT_FULL_RANK
        # the observations the degrees of freedom count, by the same Jacobians
        var q = self.g.data.q
        self.observed = Int(dv(self._checked(c, 0, q * q * (p + self.g.data.m), self.g.data.n, CK_BEARS)[1]))
        return values^

    def answered[C: OdrColumn](self, mut c: C) raises:
        """x + delta, then f, the response at it, at `plus`."""
        c.run[OC_PLUS](self.g.data.n, 0, 0, self.g.data.m + self.g.data.q,
                       QuadArgs(i1=self.delta, i2=self.eps, i3=self.plus, i4=self.plus + self.g.data.n * self.g.data.m,
                                i5=0 if self.g.data.implicit else 1))

    # ---------------------------------------------------------------- the gradient

    def pulled[C: OdrColumn](mut self, mut c: C, given_beta: List[Float64], delta_at: Int, delta_there: Bool) raises -> Bool:
        """The gradients of a number whose gradients in the solution's beta and delta (`delta_at` 0: none) are given, at `grads`: n rows each of x,
        y, args and the weights, the shared ones' sums in the first row. False: the solution is no strict minimum."""
        var n = self.g.data.n
        var m = self.g.data.m
        var q = self.g.data.q
        var p = self.g.p
        self.slopes(c)
        var words = List[UInt64](capacity=p)
        for k in range(p):  # small-loop(the parameters)
            words.append(dw(given_beta[k]))
        c.put(self.given_beta, words^)
        if delta_at != 0:
            c.load(self.given_delta, delta_at, m, n, delta_there)
        var own = self.g.programs[0]
        var slots = adjoint_slots(p, q, m, own.inputs)
        var singles = adjoint_singles(own.slots, own.inputs)
        if self.g.weighed_slots > 0:  # (lane w1265: the model calls functions of the library: odr/adjoint_cells.mojo `adjoint_asked_cell`)
            slots += self.g.weighed_slots + own.inputs
            singles = 0
            own.single_at = self.g.weighed_at
        c.run[OC_CURVE](n, slots, singles, 8 * own.work * (p + m) + self._step_work() + 16 * m * p * p,
                        QuadArgs(i0=self.beta, i1=self.delta, i2=self.eps, i3=self.rows, i4=self.blocks,
                                 i5=self.given_delta if delta_at != 0 else -1, i7=own.own, i8=own.own_at, i9=own.single_at))
        self.folded(c, self.blocks, curve_words(p), n)
        c.run[OC_SOLVE](1, p * p + 1, 0, 1, QuadArgs(i0=self.blocks, i1=self.given_beta, i2=self.lam))
        if c.take(self.lam + p, 1)[0] != UInt64(0):
            return False
        c.run[OC_PULL](n, slots, singles, 16 * own.work + self._step_work(),
                       QuadArgs(i0=self.beta, i1=self.delta, i2=self.eps, i3=self.rows, i4=self.lam, i5=self.grads,
                                i6=self.g.data.we, i7=own.own, i8=own.own_at, i9=own.single_at, i10=self.g.data.wd))
        if self.g.nargs > 0:
            self.folded(c, self.args_grad(), self.g.nargs, n)
        if self.g.data.we != WF_NONE and not weight_each(self.g.data.we):
            self.folded(c, self.we_grad(), grad_weight_words(self.g.data.we, q), n)
        if self.g.data.wd != WF_NONE and not weight_each(self.g.data.wd):
            self.folded(c, self.wd_grad(), grad_weight_words(self.g.data.wd, m), n)
        return True

    def args_grad(self) -> Int:
        return self.grads + self.g.data.n * (self.g.data.m + self.g.data.q)

    def we_grad(self) -> Int:
        return self.args_grad() + self.g.data.n * self.g.nargs

    def wd_grad(self) -> Int:
        return self.we_grad() + self.g.data.n * grad_weight_words(self.g.data.we, self.g.data.q)
