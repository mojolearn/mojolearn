# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHAT A CALL OF mojolearn.manifoldopt ADMITS: the request of manifoldopt/manifoldopt_entry.mojo read and checked, and laid out as the words both
columns' bodies read (manifoldopt/words.mojo).

THE ARRAYS OF A CALL each hold one problem's numbers, or a batch's in front: a point of a manifold of one factor has the manifold's own shape
(Stiefel(n, p): (n, p); with copies (k, n, p); UnitaryGroup(n): (n, n, 2)), or is flat; a point of a product and of FixedRankEmbedded is
flat, its parts one after another. The arrays with a batch have one batch shape; the others are every problem's.

THE COST is a UserObjective's program, lowered once (optimize/fn_shared.mojo) and widened to 64-bit words: its inputs hold the point's numbers, then
args', and it answers one value.

Host; once a call. No state."""
from core.d64_words import dw
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_f5_shared import F5IntPtr, f5_count, f5_lent, f5_rank_shape, f5_shape_text
from core.lent_operand import LENT_RECAST
from core.member_dtypes import MEMBER_F32
from autograd.program_literals import ProgramLiterals
from manifoldopt.call import MoCall
from manifoldopt.manifolds import Factor, Manifold
from manifoldopt.problem import MoProblem, factors_of, problem_of
from manifoldopt.solve_cells import mo_first_phase
from manifoldopt.solve_tapes import SolveRegs, solve_tapes
from manifoldopt.tape import Tape
from manifoldopt.words import (
    JOB_COST_PULL, JOB_HESSIAN, JOB_OPTIMUM_PULL, MH_ARGS, MH_ARGS_AT, MH_BEST, MH_DIFFERS, MH_DRAWS, MH_EACH, MH_EG, MH_EH, MH_FIRST,
    MH_GIVEN, MH_IN, MH_INPUTS, MH_INS, MH_JOB, MH_METHOD, MH_NORMALS, MH_ONE, MH_OUT, MH_PLAN, MH_POINT, MH_POPULATION, MH_SC, MH_SCRATCH, MH_SEG,
    MH_SLOTS, MH_STARTS, MH_SWARM, MH_TANGENT, MH_TWO, MH_VE, MH_WIDE, MH_WORDS, MH_X, MH_XN, MI_EXPM, MI_LYAP, MI_PROD, MI_SVD, MI_SYMF, MI_WORDS,
    MK_COUNT, MK_ELLIPTOPE, MK_EUCLIDEAN, MK_FIXED_RANK, MK_GRASSMANN, MK_OBLIQUE, MK_PSD_RANK, MK_ROTATIONS, MK_STIEFEL, MK_UNITARY, MO_INPUTS, MO_SEGS,
    MT_WORDS, NU_REACH,
)
from optimize.points_asked_plan import points_is_asked, points_place, points_plan
from optimize.program_work import program_work
from usermodel.lower import um_plan_header, um_widen_plan
from usermodel.words import UH_D, UH_OUTN, UH_SLOTS

# ---- the request
comptime A_MANIFOLD = 0
comptime A_POINT = 1
comptime A_ONE = 2
comptime A_TWO = 3
comptime A_THREE = 4
comptime A_GIVEN = 5
comptime A_ARGS = 6
comptime A_PROBLEM = 7
comptime I_EXTENTS = 8       # eight a array
comptime I_DTYPE = 64
comptime I_COST = 80
comptime I_MAXITER = 81
comptime I_MAXEVAL = 82
comptime I_BETA = 83
comptime I_SEARCH = 84
comptime I_MAXTRY = 85
comptime I_MININNER = 86
comptime I_MAXINNER = 87
comptime I_POPULATION = 88
comptime I_SEED = 89
comptime I_OF = 90
comptime I_SIZE = 91         # the points random_point draws; -1: one, without a batch
comptime I_N = 92
comptime I_P = 93
comptime I_K = 94
comptime I_COPIES = 95
comptime I_RETRACTION = 96
comptime I_PROBLEM_RANK = 97
comptime I_KEEPS = 98        # 1: the caller keeps answers on the device, though it lent no array there (the schema's "device_answers")
comptime I_PROBLEM_EXTENTS = 100

comptime _MOST_WORDS = 1 << 27


def mo_shape(q: F5IntPtr, k: Int) raises -> List[Int]:
    """Array k's shape as the caller gave it."""
    return f5_rank_shape(q, k, I_EXTENTS + 8 * k)


def factor_shape(m: Factor) -> List[Int]:
    """The shape of a point of a factor; none: flat (the fixed-rank matrices' three parts)."""
    var shape = List[Int]()
    if m.kind == MK_FIXED_RANK:
        return shape^
    if m.copies > 1:
        shape.append(m.copies)
    if m.kind == MK_EUCLIDEAN and m.k == 0:
        shape.append(m.n)
    elif m.kind == MK_OBLIQUE and m.k >= 0:  # (a sphere, of a vector or of a matrix of k columns)
        if m.k == 0:
            shape.append(m.n)
        else:
            shape.append(m.n // m.k)
            shape.append(m.k)
    else:
        shape.append(m.n)
        shape.append(m.p)
        if m.kind == MK_UNITARY:
            shape.append(2)
    return shape^


def factor_checked(m: Factor, where: String) raises:
    """The sizes of a factor, refused in words where no such manifold is."""
    var fine = m.kind >= 0 and m.kind < MK_COUNT and m.n >= 1 and m.p >= 1 and m.copies >= 1
    if not fine:
        raise Error("ValueError: " + where + ": a manifold's sizes are whole numbers above 0")
    if (m.kind == MK_STIEFEL or m.kind == MK_GRASSMANN) and m.p > m.n:
        raise Error("ValueError: " + where + ": " + m.title() + "(n, p) needs n >= p >= 1, got n = " + String(m.n) + " and p = " + String(m.p))
    if (m.kind == MK_PSD_RANK or m.kind == MK_ELLIPTOPE) and m.p > m.n:
        raise Error("ValueError: " + where + ": " + m.title() + "(n, k) needs n >= k >= 1, got n = " + String(m.n) + " and k = " + String(m.p))
    if m.kind == MK_ROTATIONS and m.n < 2:
        raise Error("ValueError: " + where + ": SpecialOrthogonalGroup(n) needs n of 2 or more: of 1 it is a point")
    if m.kind == MK_ELLIPTOPE and m.p < 2:
        raise Error("ValueError: " + where + ": Elliptope(n, k) needs k of 2 or more: of rank 1 it is a set of points")
    if m.kind == MK_FIXED_RANK and (m.k < 1 or m.k > min(m.n, m.p)):
        raise Error("ValueError: " + where + ": FixedRankEmbedded(m, n, k) needs 1 <= k <= min(m, n), got k = " + String(m.k))
    if m.point() > 1 << 20 or m.copies > 1 << 20:
        raise Error("ValueError: " + where + ": a factor of a manifold holds at most 1048576 numbers")


def mo_manifold(address: Int, count: Int, where: String) raises -> Manifold:
    """The manifold of a table (manifoldopt/words.mojo A MANIFOLD IS A TABLE), which lies on the host."""
    if address == 0 or count < 1:
        raise Error("TypeError: " + where + ": manifold is required, such as manifoldopt.Sphere(3)")
    if count % MT_WORDS != 0:
        raise Error("ValueError: " + where + ": manifold must be a manifold of mojolearn.manifoldopt, whose table has 6 whole numbers a factor; got "
                    + String(count) + " numbers")
    return manifold_checked(factors_of(f5_lent[DType.int64](address, count), 0, count // MT_WORDS), where)


def manifold_checked(var factors: List[Factor], where: String) raises -> Manifold:
    for i in range(len(factors)):  # small-loop(the factors)
        factor_checked(factors[i], where)
    return Manifold(factors^)


def _problem_given(a: F5IntPtr, q: F5IntPtr, where: String) raises -> MoProblem:
    """The problem of a call; one not `given` where the call has none, or states its cost and manifold apart."""
    if a[unsafe_offset=A_PROBLEM] == 0:
        return MoProblem()
    if a[unsafe_offset=A_MANIFOLD] != 0 or q[unsafe_offset=I_COST] != 0:
        raise Error("TypeError: " + where + ": give problem, or cost and manifold, not both: a problem holds them")
    return problem_of(a[unsafe_offset=A_PROBLEM], f5_count(f5_rank_shape(q, I_PROBLEM_RANK, I_PROBLEM_EXTENTS)), where)


def _manifold_given(a: F5IntPtr, q: F5IntPtr, problem: MoProblem, where: String) raises -> Manifold:
    if problem.given:
        return manifold_checked(problem.factors.copy(), where)
    return mo_manifold(a[unsafe_offset=A_MANIFOLD], f5_count(mo_shape(q, A_MANIFOLD)), where)


struct Placed(Copyable, Movable):
    """An array of the call against the shape one problem has: its batch, and whether it has the shape or is flat."""

    var batch: List[Int]
    var own: List[Int]

    def __init__(out self):
        self.batch = List[Int]()
        self.own = List[Int]()


struct Asking(Movable):
    """A call under admission: the manifold, the batch met so far, the arrays placed."""

    var call: MoCall
    var man: Manifold
    var tape: Tape
    var where: String
    var batch: List[Int]
    var batched: Bool
    var regs: List[Int]     # the register of each array
    var problem: MoProblem  # the call's problem, where it was given as one

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, job: Int, where: String) raises:
        self.call = MoCall(job, where)
        self.call.there = q[unsafe_offset=I_KEEPS] != 0
        self.where = where.copy()
        var problem = _problem_given(a, q, where)
        self.man = _manifold_given(a, q, problem, where)
        self.problem = problem^
        self.tape = Tape()
        self.batch = List[Int]()
        self.batched = False
        self.regs = List[Int](length=MO_INPUTS, fill=-1)

    def own_shape(self, words: Int) -> List[Int]:
        """The shape of one point, or tangent, of the manifold; flat for a product."""
        if len(self.man.factors) == 1:
            var shape = factor_shape(self.man.factors[0])
            if len(shape) > 0:
                return shape^
        var flat: List[Int] = [words]
        return flat^

    def joins(mut self, batch: List[Int], name: String) raises:
        """An array's batch against the others'."""
        if len(batch) == 0:
            return
        if not self.batched:
            self.batch = batch.copy()
            self.batched = True
            self.call.problems = f5_count(batch)
            return
        var same = len(batch) == len(self.batch)
        for k in range(min(len(batch), len(self.batch))):  # small-loop(the axes)
            same = same and batch[k] == self.batch[k]
        if not same:
            raise Error("ValueError: " + self.where + ": " + name + " has the batch " + f5_shape_text(batch) + " and an array before it "
                        + f5_shape_text(self.batch) + ": the arrays of a call have one batch, or none")

    def take(mut self, a: F5IntPtr, q: F5IntPtr, k: Int, slot: Int, words: Int, shape: List[Int], name: String) raises -> Placed:
        """Array k of the request as array `slot` of the call: `words` numbers a problem, of the shape `shape` or flat."""
        if a[unsafe_offset=k] == 0:
            raise Error("TypeError: " + self.where + ": " + name + " is required")
        var given = mo_shape(q, k)
        var made = Placed()
        var lead = len(given) - len(shape)
        var fits = lead >= 0
        for i in range(len(shape)):  # small-loop(the axes)
            fits = fits and given[lead + i] == shape[i]
        if fits:
            made.own = shape.copy()
        elif len(given) >= 1 and given[len(given) - 1] == words:
            lead = len(given) - 1
            made.own = [words]
        else:
            raise Error("ValueError: " + self.where + ": " + name + " has the shape " + f5_shape_text(given) + "; one of this manifold has "
                        + f5_shape_text(shape) + " (or is flat, " + String(words) + " numbers), with a batch's axes in front")
        for i in range(lead):  # small-loop(the axes)
            made.batch.append(given[i])
        self.joins(made.batch, name)
        self.lend(a, q, k, slot, f5_count(given))
        self.step(slot, words, len(made.batch) > 0)
        return made^

    def lend(mut self, a: F5IntPtr, q: F5IntPtr, k: Int, slot: Int, count: Int):
        """Where array k lies."""
        var dtype = q[unsafe_offset=I_DTYPE + k]
        var lent = 1 if on_device(dtype) else 0
        if lent != 0 and (dtype & ~DEVICE_ARRAY_BIT) == MEMBER_F32:
            lent |= 1 << LENT_RECAST
        self.call.there = self.call.there or lent != 0
        self.call.at[slot] = a[unsafe_offset=k]
        self.call.words[slot] = count
        self.call.lent[slot] = lent

    def step(mut self, slot: Int, words: Int, batched: Bool):
        """An array's numbers a problem, and from one problem's to the next's."""
        while len(self.call.spec) < MH_INS:  # small-loop(the header, once)
            self.call.spec.append(Int32(0))
        self.call.spec[MH_IN + 3 * slot] = Int32(words)
        self.call.spec[MH_IN + 3 * slot + 1] = Int32(words if batched else 0)

    def answer_shape(self, own: List[Int]) -> List[Int]:
        """The batch's axes, then one problem's."""
        var shape = self.batch.copy()
        for k in range(len(own)):  # small-loop(the axes)
            shape.append(own[k])
        return shape^

    def answers(mut self, which: Int, reg: Int, words: Int):
        self.call.spec[MH_OUT + 2 * which] = Int32(reg)
        self.call.spec[MH_OUT + 2 * which + 1] = Int32(words)
        self.call.out_words[which] = words * self.call.problems

    def put(mut self, word: Int, value: Int):
        self.call.spec[word] = Int32(value)

    def finish(mut self, cost: List[UInt64]) raises:
        """The tapes, the numbers and the program's plan into the call."""
        ref t = self.tape
        ref c = self.call
        while len(c.spec) < MH_INS:  # small-loop(the header, of a call without an array)
            c.spec.append(Int32(0))
        c.wide = max(t.most, 1)
        c.spec[MH_JOB] = Int32(c.job)
        c.spec[MH_WIDE] = Int32(c.wide)
        c.spec[MH_EACH] = Int32(c.each)
        c.spec[MH_SCRATCH] = Int32(c.scratch)
        c.spec[MH_POINT] = Int32(self.man.point())
        c.spec[MH_TANGENT] = Int32(self.man.tangent())
        for k in range(MO_INPUTS):  # small-loop(the arrays)
            c.spec[MH_IN + 3 * k + 2] = Int32(self.regs[k])
        for k in range(2 * MO_SEGS):  # small-loop(the tapes)
            c.spec[MH_SEG + k] = Int32(t.segs[k])
        c.spec.extend(t.ins.copy())
        c.num = t.num.copy()
        c.spec[MH_PLAN] = Int32(len(c.num))
        c.num.extend(cost.copy())
        c.spec[MH_WORDS] = Int32(c.unit_words())
        if c.unit_words() > _MOST_WORDS or c.units() < 1 or c.units() > 2147483647:
            raise Error("ValueError: " + self.where + ": a problem of this manifold takes " + String(c.unit_words()) + " words of workspace, over the "
                        + String(_MOST_WORDS) + " one may, or the batch is empty")
        c.work = max(c.work, 1) * _tape_work(t)


def _tape_work(t: Tape) -> Int:
    """The scalar operations of a call's tapes, each run once, about."""
    var total = 64
    for s in range(len(t.ins) // MI_WORDS):  # small-loop(a call's instructions)
        var at = s * MI_WORDS
        var op = Int(t.ins[at])
        var r = Int(t.ins[at + 4])
        if op == MI_PROD:
            total += 2 * r * Int(t.ins[at + 5]) * Int(t.ins[at + 6])
        elif op == MI_SYMF or op == MI_LYAP or op == MI_EXPM or op == MI_SVD:
            total += (4 if op == MI_SYMF and Int(t.ins[at + 5]) != 0 else 60) * r * r * r  # (k = 1: taken apart already)
        else:
            total += 4 * r * max(Int(t.ins[at + 6]), 1)
    return total


# ---------------------------------------------------------------- a cost


def mo_plan(handle: Int, where: String, mut wide: ProgramLiterals) raises -> List[Float32]:
    """The plan of a cost, the state `handle`, which answers one value."""
    if handle == 0:
        raise Error("TypeError: " + where + ": give cost, a mojolearn.optimize.UserObjective over a saved mojolearn.ops program of the point")
    var own = points_plan(handle, where, "cost must be a mojolearn.optimize.UserObjective", wide, 1)
    if um_plan_header(own, UH_OUTN) != 1:
        raise Error("ValueError: " + where + ": the program of cost answers " + String(um_plan_header(own, UH_OUTN)) + " values; a cost is one")
    return own^


def mo_fits(inputs: Int, point: Int, given: Int, where: String) raises:
    """A cost's inputs against the numbers of a point and of args."""
    var each = inputs - point
    if each < 0 or (each == 0) != (given == 0):
        raise Error("ValueError: " + where + ": the program of cost takes " + String(inputs) + " numbers; a point of the manifold holds "
                    + String(point) + " and args " + String(given))


def mo_problem(a: F5IntPtr, q: F5IntPtr, where: String) raises -> List[Int64]:
    """The array of a Problem(manifold, cost, args), whose args lie on the host."""
    var made = MoProblem()
    var man = mo_manifold(a[unsafe_offset=A_MANIFOLD], f5_count(mo_shape(q, A_MANIFOLD)), where)
    made.factors = man.factors.copy()
    var wide = ProgramLiterals()
    made.plan = mo_plan(q[unsafe_offset=I_COST], where, wide)
    made.literals = wide^
    if a[unsafe_offset=A_ARGS] != 0:
        made.args_shape = mo_shape(q, A_ARGS)
        made.args = f5_lent[DType.float64](a[unsafe_offset=A_ARGS], f5_count(made.args_shape))
    var inputs = um_plan_header(made.plan, UH_D)
    mo_fits(inputs, man.point(), len(made.args), where)
    return made.packed()


def mo_cost(mut s: Asking, a: F5IntPtr, q: F5IntPtr, slot: Int, mut plan: List[UInt64], mut args: Placed, mut asks: Bool) raises:
    """The cost's program and args' numbers, as array `slot` of the call. `asks`: the program calls functions of the library. Of a call that was given
    a problem both are the problem's, but where the call has args of its own."""
    var wide = ProgramLiterals()
    var own = s.problem.plan.copy()
    if s.problem.given:
        wide = s.problem.literals.copy()
    else:
        own = mo_plan(q[unsafe_offset=I_COST], s.where, wide)
    asks = points_is_asked(own)
    if asks:
        s.call.asked.append(points_place(own))
    var point = s.man.point()
    var inputs = um_plan_header(own, UH_D)
    var apart = a[unsafe_offset=A_ARGS] != 0
    var shape = mo_shape(q, A_ARGS) if apart else s.problem.args_shape.copy()
    var given = f5_count(shape) if apart else len(s.problem.args)
    var each = inputs - point
    mo_fits(inputs, point, given, s.where)
    if each > 0:
        if given == each:
            args.own = shape.copy()
        else:
            if len(shape) < 2 or shape[len(shape) - 1] != each:
                raise Error("ValueError: " + s.where + ": args has the shape " + f5_shape_text(shape) + "; the program of cost takes " + String(each)
                            + " numbers after the point: that many, or an array whose last axis holds them, a problem each in front")
            args.own = [each]
            for k in range(len(shape) - 1):  # small-loop(the axes)
                args.batch.append(shape[k])
            s.joins(args.batch, "args")
        if apart:
            s.lend(a, q, A_ARGS, slot, given)
        else:
            s.call.own_args = s.problem.args.copy()
            s.call.at[slot] = Int(s.call.own_args.unsafe_ptr())  # (the call keeps the list as long as it is run)
            s.call.words[slot] = given
    s.step(slot, each, len(args.batch) > 0)
    var slots = um_plan_header(own, UH_SLOTS)
    s.put(MH_INPUTS, inputs)
    s.put(MH_ARGS, each)
    s.put(MH_SLOTS, slots)
    s.call.scratch = slots if asks else inputs + 4 * slots
    s.call.work = 4 + program_work(own) // 64
    plan = um_widen_plan(own, wide)


def mo_solver(mut s: Asking, method: Int, asks: Bool, args: Int, population: Int, given: Bool) raises -> SolveRegs:
    """The registers and tapes of a job that evaluates a cost, and their words."""
    var job = s.call.job
    var differs = asks or s.man.holds(MK_FIXED_RANK)
    var r = solve_tapes(s.tape, s.man, job, method, differs, args, population)
    # half the digits of the gradients: the best step of a difference on one side
    s.tape.num[NU_REACH] = dw(Float64(4.8828125e-04) if asks else Float64(1.4901161193847656e-08))
    s.put(MH_METHOD, method)
    s.put(MH_DIFFERS, 1 if differs else 0)
    s.put(MH_POPULATION, population)
    s.put(MH_STARTS, 1 if given else 0)
    s.put(MH_FIRST, mo_first_phase(job, method, given))
    s.put(MH_X, r.x)
    s.put(MH_XN, r.xn)
    s.put(MH_EG, r.eg)
    s.put(MH_EH, r.eh)
    s.put(MH_VE, r.ve)
    s.put(MH_SC, r.sc)
    s.put(MH_ARGS_AT, r.args)
    s.put(MH_GIVEN, r.given)
    s.put(MH_ONE, r.speed)
    s.put(MH_TWO, r.two)
    s.put(MH_BEST, r.best)
    s.put(MH_SWARM, r.swarm)
    s.put(MH_NORMALS, r.draws)
    s.put(MH_DRAWS, s.man.draws)
    s.regs[0] = r.xn if given else -1
    s.regs[1] = r.args if args > 0 else -1
    if job == JOB_HESSIAN:
        s.regs[2] = r.given
    if job == JOB_OPTIMUM_PULL or job == JOB_COST_PULL:
        s.regs[4] = r.given
    return r^
