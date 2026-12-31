# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TWO OBJECTS of an orthogonal distance regression as arrays: a Data and a Model are one uint32 array each (odr/words.mojo DA_*, MO_*), which the
objects of every language hold and stand for, and the ready models as programs. Host, once a call; no state.

A Model holds its programs as they were lowered (usermodel/packing.mojo) with the numbers float32 rounded, so nothing is read from a file again;
a ready one holds its number (RM_*) alone, and becomes a program when the count of x's numbers is known."""
from std.memory import bitcast
from autograd.program_literals import ProgramLiterals
from core.fn_f5_shared import f5_shape_text
from odr.words import (
    DA_FIX, DA_IMPLICIT, DA_LEN, DA_M, DA_MAGIC, DA_MAGIC_WORD, DA_N, DA_Q, DA_WD, DA_WD_KIND, DA_WE, DA_WE_KIND, DA_X_RANK, DA_Y_RANK,
    MO_IMPLICIT, MO_LEN, MO_MAGIC, MO_MAGIC_WORD, MO_NARGS, MO_PLANS, MO_POWERS, MO_READY, RM_EXPONENTIAL, RM_MULTILINEAR, RM_POLYNOMIAL,
    RM_PROGRAM, RM_QUADRATIC, WF_DIAGONAL, WF_DIAGONALS, WF_MATRICES, WF_MATRIX, WF_NUMBER, WF_POINTS, weight_words,
)
from usermodel.packing import (
    LITERAL_WORDS, literals_put, literals_taken, plan_begun, plan_ended, plan_instruction, plan_put, plan_taken,
)
from usermodel.words import UO_ADD, UO_EXP, UO_MATMUL, UO_MUL, UO_POW

comptime _W32 = MutPointer[UInt32, MutUntrackedOrigin]


# ---------------------------------------------------------------- the ready models


struct _Writer(Movable):
    """A plan of (beta, x) being written (usermodel/packing.mojo): the inputs hold the first p + m words of the scratch."""

    var plan: List[Float32]
    var consts: List[Float32]
    var slots: Int

    def __init__(out self, p: Int, m: Int):
        var sizes: List[Int] = [p, m]
        var places = List[Int]()
        self.plan = plan_begun(sizes, places)
        self.consts = List[Float32]()
        self.slots = p + m

    def emit(mut self, op: Int, a: Int, b: Int, cols: Int, k: Int, sac: Int, sbr: Int, sbc: Int) -> Int:
        """One row of `cols` words from A (sac apart) and B; its place."""
        var dst = self.slots
        plan_instruction(self.plan, op, dst, a, b, 1, cols, k, 0, sac, sbr, sbc)
        self.slots += cols
        return dst


def ready_parameters(ready: Int, m: Int, powers: Int) -> Int:
    """The parameters of a ready model."""
    if ready == RM_QUADRATIC:
        return 3
    if ready == RM_MULTILINEAR:
        return m + 1
    if ready == RM_POLYNOMIAL:
        return powers + 1
    return 2


def ready_plan(ready: Int, m: Int, powers: List[Float32], where: String) raises -> List[Float32]:
    """SciPy's ready model as the program of one observation: unilinear b0 x + b1, quadratic (b0 x + b1) x + b2, exponential b0 + exp(b1 x), each
    number of x by itself; multilinear b0 + sum of b_j x_j; polynomial b0 + sum of b_k x^(power k), of a one-dimensional x."""
    var p = ready_parameters(ready, m, len(powers))
    var x = p
    var made = _Writer(p, m)
    var last: Int
    var outputs = 1
    if ready == RM_MULTILINEAR:
        last = made.emit(UO_MATMUL, x, 1, 1, m, 1, 1, 0)
        last = made.emit(UO_ADD, last, 0, 1, 0, 0, 0, 0)
    elif ready == RM_POLYNOMIAL:
        if m != 1:
            raise Error("ValueError: " + where + ": polynomial takes a one-dimensional x, got one of " + String(m) + " numbers an observation")
        made.consts = powers.copy()
        last = made.emit(UO_POW, x, -1, len(powers), 0, 0, 0, 1)
        last = made.emit(UO_MATMUL, last, 1, 1, len(powers), 1, 1, 0)
        last = made.emit(UO_ADD, last, 0, 1, 0, 0, 0, 0)
    else:
        outputs = m
        if ready == RM_EXPONENTIAL:
            last = made.emit(UO_MUL, x, 1, m, 0, 1, 0, 0)
            last = made.emit(UO_EXP, last, 0, m, 0, 1, 0, 0)
            last = made.emit(UO_ADD, last, 0, m, 0, 1, 0, 0)
        else:
            last = made.emit(UO_MUL, x, 0, m, 0, 1, 0, 0)
            last = made.emit(UO_ADD, last, 1, m, 0, 1, 0, 0)
            if ready == RM_QUADRATIC:
                last = made.emit(UO_MUL, last, x, m, 0, 1, 0, 1)
                last = made.emit(UO_ADD, last, 2, m, 0, 1, 0, 0)
    var plan = List[Float32]()
    swap(plan, made.plan)
    plan_ended(plan, last, made.slots, outputs, 1, made.consts)
    return plan^


# ---------------------------------------------------------------- the Model


struct OdrModel(Movable):
    """A model: a ready one's number, or its programs (the function, its derivatives in beta and in x; an empty plan where not given), and args."""

    var ready: Int
    var implicit: Bool
    var powers: List[Float32]
    var plans: List[List[Float32]]
    var literals: List[ProgramLiterals]
    var args: List[Float32]

    def __init__(out self, ready: Int = RM_PROGRAM):
        self.ready = ready
        self.implicit = False
        self.powers = List[Float32]()
        self.plans = List[List[Float32]]()
        self.literals = List[ProgramLiterals]()
        self.args = List[Float32]()

    def program(mut self, var plan: List[Float32], literals: ProgramLiterals):
        """The next of the three."""
        self.plans.append(plan^)
        self.literals.append(literals.copy())

    def given(self, which: Int) -> Bool:
        return which < len(self.plans) and len(self.plans[which]) > 0

    def packed(self) -> List[UInt32]:
        """The array (odr/words.mojo MO_*)."""
        var words = List[UInt32](length=MO_LEN, fill=UInt32(0))
        words[MO_MAGIC] = UInt32(MO_MAGIC_WORD)
        words[MO_READY] = UInt32(self.ready)
        words[MO_IMPLICIT] = UInt32(1 if self.implicit else 0)
        words[MO_POWERS] = UInt32(len(self.powers))
        words[MO_NARGS] = UInt32(len(self.args))
        for k in range(len(self.plans)):  # small-loop(the three programs)
            words[MO_PLANS + 2 * k] = UInt32(len(self.plans[k]))
            words[MO_PLANS + 2 * k + 1] = UInt32(len(self.literals[k].at))
        for k in range(len(self.powers)):  # small-loop(the powers)
            words.append(bitcast[DType.uint32](self.powers[k]))
        for k in range(len(self.args)):  # small-loop(args' numbers)
            words.append(bitcast[DType.uint32](self.args[k]))
        for k in range(len(self.plans)):  # small-loop(the three programs)
            plan_put[DType.uint32](words, self.plans[k])
            literals_put[DType.uint32](words, self.literals[k])
        return words^


def _no_model(where: String) -> Error:
    return Error("TypeError: " + where + ": model must be an odr.Model, or the uint32 array one holds")


def model_of(address: Int, count: Int, where: String) raises -> OdrModel:
    """The model an array of `count` words holds."""
    if address == 0 or count < MO_LEN:
        raise _no_model(where)
    var words = List[UInt32](capacity=count)
    words.extend(Span(unsafe_ptr=_W32(unsafe_from_address=address), length=count))
    if words[MO_MAGIC] != UInt32(MO_MAGIC_WORD):
        raise _no_model(where)
    var total = MO_LEN + Int(words[MO_POWERS]) + Int(words[MO_NARGS])
    for k in range(3):  # small-loop(the three programs)
        total += Int(words[MO_PLANS + 2 * k]) + LITERAL_WORDS * Int(words[MO_PLANS + 2 * k + 1])
    if total != count:
        raise _no_model(where)
    var model = OdrModel(Int(words[MO_READY]))
    model.implicit = words[MO_IMPLICIT] != UInt32(0)
    var at = MO_LEN
    for _ in range(Int(words[MO_POWERS])):  # small-loop(the powers)
        model.powers.append(bitcast[DType.float32](words[at]))
        at += 1
    for _ in range(Int(words[MO_NARGS])):  # small-loop(args' numbers)
        model.args.append(bitcast[DType.float32](words[at]))
        at += 1
    for k in range(3):  # small-loop(the three programs)
        var count_of_plan = Int(words[MO_PLANS + 2 * k])
        var rounded = Int(words[MO_PLANS + 2 * k + 1])
        var plan = plan_taken[DType.uint32](words, at, count_of_plan)
        var literals = literals_taken[DType.uint32](words, at + count_of_plan, rounded)
        at += count_of_plan + LITERAL_WORDS * rounded
        model.program(plan^, literals)
    return model^


# ---------------------------------------------------------------- the Data


def weight_form(shape: List[Int], k: Int, n: Int, name: String, axis: String, where: String) raises -> Int:
    """The form (WF_*) of a weight of `k` numbers and n observations by its shape, SciPy's rules."""
    var rank = len(shape)
    if rank == 0:
        return WF_NUMBER
    if rank == 1 and shape[0] == k:
        return WF_DIAGONAL
    if rank == 1 and k == 1 and shape[0] == n:
        return WF_POINTS
    if rank == 2 and shape[0] == k and shape[1] == k:
        return WF_MATRIX
    if rank == 2 and shape[0] == k and shape[1] == n:
        return WF_DIAGONALS
    if rank == 3 and shape[0] == k and shape[1] == k and shape[2] == n:
        return WF_MATRICES
    var one = axis + " = " + String(k)
    raise Error("ValueError: " + where + ": " + name + " must be one number, (" + axis + ",), (n,) where " + axis + " is 1, (" + axis + ", " + axis + "), ("
                + axis + ", n) or (" + axis + ", " + axis + ", n) with " + one + " and n = " + String(n) + ", got shape " + f5_shape_text(shape))


struct OdrData(Movable):
    """The head of a Data and its arrays' addresses (0: none), float32 each, on the host or, `*_there`, on the device."""

    var n: Int
    var m: Int
    var q: Int
    var x_rank: Int
    var y_rank: Int
    var implicit: Bool
    var we: Int
    var we_kind: Int
    var wd: Int
    var wd_kind: Int
    var fix: Int
    var x_at: Int
    var y_at: Int
    var we_at: Int
    var wd_at: Int
    var fix_at: Int
    var x_there: Bool
    var y_there: Bool
    var we_there: Bool
    var wd_there: Bool

    def __init__(out self):
        self.n = 0
        self.m = 1
        self.q = 1
        self.x_rank = 1
        self.y_rank = 1
        self.implicit = False
        self.we = 0
        self.we_kind = 0
        self.wd = 0
        self.wd_kind = 0
        self.fix = 0
        self.x_at = 0
        self.y_at = 0
        self.we_at = 0
        self.wd_at = 0
        self.fix_at = 0
        self.x_there = False
        self.y_there = False
        self.we_there = False
        self.wd_there = False

    def x_shape(self) -> List[Int]:
        var shape = List[Int]()
        if self.x_rank == 2:
            shape.append(self.m)
        shape.append(self.n)
        return shape^

    def y_shape(self) -> List[Int]:
        var shape = List[Int]()
        if self.y_rank == 2 or (self.implicit and self.q > 1):
            shape.append(self.q)
        shape.append(self.n)
        return shape^

    def counts(self) -> List[Int]:
        """The numbers of x, y, we, wd and fix."""
        var fixed = 0 if self.fix == 0 else (self.m if self.fix == 1 else self.m * self.n)
        return [self.m * self.n, 0 if self.implicit else self.q * self.n, weight_words(self.we, self.q, self.n),
                weight_words(self.wd, self.m, self.n), fixed]

    def packed(self) -> List[UInt32]:
        """The array (odr/words.mojo DA_*): the head, then the arrays' words as they are."""
        var words = List[UInt32](length=DA_LEN, fill=UInt32(0))
        words[DA_MAGIC] = UInt32(DA_MAGIC_WORD)
        words[DA_N] = UInt32(self.n)
        words[DA_M] = UInt32(self.m)
        words[DA_X_RANK] = UInt32(self.x_rank)
        words[DA_Q] = UInt32(self.q)
        words[DA_Y_RANK] = UInt32(self.y_rank)
        words[DA_IMPLICIT] = UInt32(1 if self.implicit else 0)
        words[DA_WE] = UInt32(self.we)
        words[DA_WE_KIND] = UInt32(self.we_kind)
        words[DA_WD] = UInt32(self.wd)
        words[DA_WD_KIND] = UInt32(self.wd_kind)
        words[DA_FIX] = UInt32(self.fix)
        var counts = self.counts()
        var places: List[Int] = [self.x_at, self.y_at, self.we_at, self.wd_at, self.fix_at]
        for k in range(5):  # small-loop(the arrays)
            if counts[k] > 0:
                words.extend(Span(unsafe_ptr=_W32(unsafe_from_address=places[k]), length=counts[k]))
        return words^


def _no_data(where: String) -> Error:
    return Error("TypeError: " + where + ": data must be an odr.Data or odr.RealData, or the uint32 array one holds")


def data_of(address: Int, count: Int, where: String) raises -> OdrData:
    """The data an array of `count` words holds; its arrays stay where they are."""
    if address == 0 or count < DA_LEN:
        raise _no_data(where)
    var head = _W32(unsafe_from_address=address)
    if head[unsafe_offset=DA_MAGIC] != UInt32(DA_MAGIC_WORD):
        raise _no_data(where)
    var data = OdrData()
    data.n = Int(head[unsafe_offset=DA_N])
    data.m = Int(head[unsafe_offset=DA_M])
    data.x_rank = Int(head[unsafe_offset=DA_X_RANK])
    data.q = Int(head[unsafe_offset=DA_Q])
    data.y_rank = Int(head[unsafe_offset=DA_Y_RANK])
    data.implicit = head[unsafe_offset=DA_IMPLICIT] != UInt32(0)
    data.we = Int(head[unsafe_offset=DA_WE])
    data.we_kind = Int(head[unsafe_offset=DA_WE_KIND])
    data.wd = Int(head[unsafe_offset=DA_WD])
    data.wd_kind = Int(head[unsafe_offset=DA_WD_KIND])
    data.fix = Int(head[unsafe_offset=DA_FIX])
    var counts = data.counts()
    var at = address + 4 * DA_LEN
    var places = List[Int]()
    for k in range(5):  # small-loop(the arrays)
        places.append(at if counts[k] > 0 else 0)
        at += 4 * counts[k]
    if at != address + 4 * count:
        raise _no_data(where)
    data.x_at = places[0]
    data.y_at = places[1]
    data.we_at = places[2]
    data.wd_at = places[3]
    data.fix_at = places[4]
    return data^
