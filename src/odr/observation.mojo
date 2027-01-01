# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A MODEL AS THE PROGRAM OF ONE OBSERVATION, which is what a unit evaluates (odr/cells.mojo). Host, once a program and call.

A saved program of (beta, x, args) is given in one of two forms, told apart by the count of x's numbers:
  one observation    x holds m numbers, the answer q. It is taken as it is.
  all of them        SciPy's form: x is (n,) or (m, n), the answer (n,) or (q, n). `odr_observed` rewrites it.

THE REWRITING. Every value of the program is one of two kinds:
  whole      it is made of the parameters, args and constants alone; every unit computes all of it
  observed   it has an axis of n, whose entry e belongs to observation e: `lanes` numbers each, stored a row a number (LANES_FIRST, SciPy's
             (q, n)) or a row an observation. A unit computes its own `lanes` numbers.
An instruction that reads an observed value along that axis writes an observed one; its extents and strides shrink to one observation. A
constant that has the axis (data the program holds: a second set of abscissas, a design matrix) becomes a further input, the program's OWN
NUMBERS of the observation, gathered into `columns`. A sum or a product across the axis, a transpose that crosses it and a value of another
observation are refused in words: the fit's observations would not be independent.

The arithmetic is usermodel/eval.mojo's over the shorter plan: the same instructions on the same operands in the same order, so an
observation's answer is the whole program's, bit for bit, but for a sum's order where the axis was summed, which is refused."""
from autograd.program_literals import ProgramLiterals
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from optimize.program_work import program_work
from usermodel.arith import int_word, word_int
from usermodel.lower import um_plan_header, um_widen_plan
from usermodel.reach import um_operand_reach
from usermodel.words import (
    UH_CONST, UH_D, UH_INST, UH_NIN, UH_NINST, UH_OUT, UH_OUTN, UH_OUT_COLS, UH_OUT_ROWS, UH_SLOTS, UH_WORDS, UI_A, UI_B, UI_C,
    UI_DST, UI_K, UI_OP, UI_R, UI_SAC, UI_SAR, UI_SBC, UI_SBR, UI_WORDS, UO_MATMUL, UO_REDUCE, uh_in_size, uh_in_slot, um_is_binary,
)

comptime _WHOLE = 0
comptime _LANES_FIRST = 1   # number l of observation e at word l n + e
comptime _LANES_LAST = 2    # at word e lanes + l


struct OdrObserved(Movable):
    """The program of one observation: its plan, its numbers in float64, and the own numbers of every observation, `own` each."""

    var plan: List[Float32]
    var wide: List[UInt64]
    var columns: List[UInt64]
    var own: Int
    var slots: Int
    var inputs: Int
    var outputs: Int
    var work: Int

    def __init__(out self, var plan: List[Float32], var wide: List[UInt64], var columns: List[UInt64], own: Int):
        self.own = own
        self.slots = um_plan_header(plan, UH_SLOTS)
        self.inputs = um_plan_header(plan, UH_D)
        self.outputs = um_plan_header(plan, UH_OUTN)
        self.work = program_work(plan)
        self.plan = plan^
        self.wide = wide^
        self.columns = columns^


@fieldwise_init
struct _Value(ImplicitlyCopyable, Movable):
    """A value of the program: its first scratch word, its kind, its lanes (a whole value: its words), its first word in the new scratch."""

    var at: Int
    var kind: Int
    var lanes: Int
    var place: Int


@fieldwise_init
struct _Read(ImplicitlyCopyable, Movable):
    """How an instruction reads one operand: along the axis the observations may lie on (extent, stride) and along the other."""

    var ref_word: Int
    var extent: Int
    var stride: Int
    var other: Int
    var other_stride: Int


struct _Gather(ImplicitlyCopyable, Movable):
    """One run of own numbers: `count` constants from `at`, `step` apart, moving `stride` an observation."""

    var at: Int
    var stride: Int
    var count: Int
    var step: Int

    def __init__(out self, at: Int, stride: Int, count: Int, step: Int):
        self.at = at
        self.stride = stride
        self.count = count
        self.step = step


def _along(v: _Value, r: _Read, n: Int) -> Bool:
    """Whether reading `r` of the observed value `v` meets one observation at each step of the axis."""
    var own = 1 if v.kind == _LANES_FIRST else v.lanes
    var cross = n if v.kind == _LANES_FIRST else 1
    return r.extent == n and r.stride == own and (r.other == 1 or (r.other_stride == 0 and v.lanes == 1)
                                                  or (r.other_stride == cross and v.lanes == r.other))


def _crossed(where: String, name: String) -> Error:
    return Error("ValueError: " + where + ": the program of " + name + " joins numbers of different observations (a sum, a product or a "
                 + "transpose across x's axis of observations): the model of an observation may be made of its own x alone, as ODRPACK states the "
                 + "problem. Sum over the other axis, or write the program for one observation; where x is exact, optimize.curve_fit takes this "
                 + "program with x first")


def _find(values: List[_Value], at: Int, where: String, name: String) raises -> Int:
    """The value that holds scratch word `at`: a whole one at any of its words (a slice of the parameters), an observed one at its first."""
    for k in range(len(values)):  # small-loop(the program's values, once a call)
        var v = values[k]
        if v.at == at or (v.kind == _WHOLE and at > v.at and at < v.at + v.lanes):
            return k
    raise Error("ValueError: " + where + ": the program of " + name + " reads inside a value")


def _reached(values: List[_Value], at: Int, reach: Int, where: String, name: String) raises:
    """Refuses a reading of `reach` words from scratch word `at` on that begins in a whole value and ends in an observed one: the two were
    concatenated, and an observation has one number of the second."""
    if at < 0:
        return
    var k = _find(values, at, where, name)
    while values[k].kind == _WHOLE and at + reach > values[k].at + values[k].lanes:  # small-loop(the values behind it)
        k += 1
        if k >= len(values) or values[k].kind != _WHOLE:
            raise _crossed(where, name)


struct _Rewrite(Movable):
    """The plan being rewritten."""

    var words: List[Float32]
    var values: List[_Value]
    var gathers: List[_Gather]
    var marks: List[Int]   # the plan's words that name an own number, by its place among them
    var own: Int
    var total: Int
    var n: Int

    def __init__(out self, plan: List[Float32], n: Int):
        self.words = plan.copy()
        self.values = List[_Value]()
        self.gathers = List[_Gather]()
        self.marks = List[Int]()
        self.own = 0
        self.total = 0
        self.n = n

    def value(mut self, at: Int, kind: Int, lanes: Int):
        self.values.append(_Value(at, kind if lanes > 1 or kind == _WHOLE else _LANES_FIRST, lanes, self.total))
        self.total += lanes

    def operand(mut self, r: _Read, along: Bool, word: Int, axis_word: Int, other_word: Int, where: String,
                name: String) raises:
        """The operand of plan word `word` for one observation. `along`: the instruction writes an observed value."""
        if r.ref_word < 0:
            if not along or r.stride == 0:
                return  # (a constant every observation reads the same)
            var count = r.other if r.other_stride != 0 else 1
            self.gathers.append(_Gather(-r.ref_word - 1, r.stride, count, r.other_stride))
            self.words[word] = int_word(self.own)
            self.marks.append(word)
            self.own += count
            self.words[axis_word] = int_word(0)
            self.words[other_word] = int_word(1 if count > 1 else 0)
            return
        var v = self.values[_find(self.values, r.ref_word, where, name)]
        self.words[word] = int_word(v.place + r.ref_word - v.at)
        if not along:
            return
        if v.kind == _WHOLE:
            if r.stride != 0:
                raise Error("ValueError: " + where + ": the program of " + name + " reads another number of the parameters or args for every "
                            + "observation")
            return
        if not _along(v, r, self.n):
            raise _crossed(where, name)
        self.words[axis_word] = int_word(0)
        self.words[other_word] = int_word(1 if r.other > 1 and r.other_stride != 0 else 0)


def _axis_of(rw: _Rewrite, first: _Read, second: _Read, two: Bool, small: Int, where: String, name: String) raises -> Bool:
    """Whether the axis of `first` and `second` is the observations': an observed operand is read along it; or, with no observed operand, a
    constant of n numbers, n above `small`, is, and nothing whole is."""
    var constant = False
    for k in range(2 if two else 1):  # small-loop(the operands)
        var r = first if k == 0 else second
        if r.ref_word < 0:
            constant = constant or (r.stride != 0 and r.extent == rw.n)
            continue
        var v = rw.values[_find(rw.values, r.ref_word, where, name)]
        if v.kind != _WHOLE:
            return _along(v, r, rw.n)
        if r.stride != 0:
            return False
    return constant and rw.n > small


def _observed_operand(rw: _Rewrite, at: Int, where: String, name: String) raises -> Bool:
    return at >= 0 and rw.values[_find(rw.values, at, where, name)].kind != _WHOLE


def _rewritten(plan: List[Float32], sizes: List[Int], x_at: Int, m: Int, n: Int, small: Int, where: String, name: String) raises -> _Rewrite:
    """The instructions for one observation. `sizes`: the inputs' word counts, x's the input `x_at`. `small`: `_axis_of`'s."""
    var rw = _Rewrite(plan, n)
    var at = um_plan_header(plan, UH_INST)
    for k in range(len(sizes)):  # small-loop(the program's inputs)
        rw.value(um_plan_header(plan, uh_in_slot(k)), _LANES_FIRST if k == x_at else _WHOLE, m if k == x_at else sizes[k])
        rw.words[uh_in_slot(k)] = int_word(rw.values[k].place)
        rw.words[uh_in_size(k)] = int_word(rw.values[k].lanes)
    for s in range(um_plan_header(plan, UH_NINST)):  # small-loop(the program's instructions, once a call)
        var w = at + s * UI_WORDS
        var op = word_int(plan[w + UI_OP])
        var rows = word_int(plan[w + UI_R])
        var cols = word_int(plan[w + UI_C])
        var kk = word_int(plan[w + UI_K])
        var ra = word_int(plan[w + UI_A])
        var product = op == UO_MATMUL
        var fold = op == UO_REDUCE
        var two = um_is_binary(op) or product
        var rb = word_int(plan[w + UI_B]) if two else -1
        var sar = word_int(plan[w + UI_SAR])
        var sac = word_int(plan[w + UI_SAC])
        var sbr = word_int(plan[w + UI_SBR])
        var sbc = word_int(plan[w + UI_SBC])
        _reached(rw.values, ra, um_operand_reach(plan, w, False), where, name)
        if two:
            _reached(rw.values, rb, um_operand_reach(plan, w, True), where, name)
        # down the result's rows, and along its columns: each operand's reading of that axis and of the other
        var a_down = _Read(ra, rows, sar, kk if product or fold else cols, sac)
        var a_along = _Read(ra, cols, sac, rows, sar)
        var b_down = _Read(rb, rows, sbr, cols, sbc)
        var b_along = _Read(rb, cols, sbc, kk if product else rows, sbr)
        var a_observed = _observed_operand(rw, ra, where, name)
        var b_observed = _observed_operand(rw, rb, where, name)
        var observed = a_observed or b_observed
        var down: Bool
        var along: Bool
        if product:  # (A's rows are the result's, B's columns are; a constant's axis is asked only beside no observed operand)
            down = (a_observed or not b_observed) and _axis_of(rw, a_down, a_down, False, small, where, name)
            along = not a_observed and not down and _axis_of(rw, b_along, b_along, False, small, where, name)
        elif fold:
            down = _axis_of(rw, a_down, a_down, False, small, where, name)
            along = False
        else:
            along = _axis_of(rw, a_along, b_along, two, small, where, name)
            down = not along and _axis_of(rw, a_down, b_down, two, small, where, name)
        if observed and not (down or along):
            raise _crossed(where, name)
        var axis = down or along
        if product:
            if a_observed and b_observed:
                raise _crossed(where, name)
            rw.operand(a_down, down, w + UI_A, w + UI_SAR, w + UI_SAC, where, name)
            rw.operand(b_along, along, w + UI_B, w + UI_SBC, w + UI_SBR, where, name)
        elif down:
            rw.operand(a_down, True, w + UI_A, w + UI_SAR, w + UI_SAC, where, name)
            if two:
                rw.operand(b_down, True, w + UI_B, w + UI_SBR, w + UI_SBC, where, name)
        else:
            rw.operand(a_along, along, w + UI_A, w + UI_SAC, w + UI_SAR, where, name)
            if two:
                rw.operand(b_along, along, w + UI_B, w + UI_SBC, w + UI_SBR, where, name)
        var lanes = rows if fold else rows * cols
        if down:
            rw.words[w + UI_R] = int_word(1)
            lanes = 1 if fold else cols
        elif along:
            rw.words[w + UI_C] = int_word(1)
            lanes = rows
        rw.words[w + UI_DST] = int_word(rw.total)
        rw.value(word_int(plan[w + UI_DST]), (_LANES_LAST if down else _LANES_FIRST) if axis else _WHOLE, lanes)
    var last = rw.values[_find(rw.values, um_plan_header(plan, UH_OUT), where, name)]
    if last.kind == _WHOLE:
        raise Error("ValueError: " + where + ": the answer of the program of " + name + " has no axis of observations")
    if last.kind == _LANES_LAST:
        raise Error("ValueError: " + where + ": the program of " + name + " answers a row for every observation; it answers a column for every "
                    + "observation, (q, n)")
    return rw^


def _by_observation(plan: List[Float32], sizes: List[Int], x_at: Int, m: Int, n: Int, where: String, name: String) raises -> _Rewrite:
    """`_rewritten`. A constant of n numbers is data of the observations where n is above the parameters', args' and one x's counts; below them
    it may be either (a matrix of the parameters, a column of the data), and the one the program can be written with is it."""
    var small = m
    for k in range(len(sizes)):  # small-loop(the program's inputs)
        if k != x_at:
            small = max(small, sizes[k])
    if n > small:
        return _rewritten(plan, sizes, x_at, m, n, small, where, name)
    var refused = String("")
    try:
        return _rewritten(plan, sizes, x_at, m, n, small, where, name)
    except problem:
        refused = String(problem)
    try:
        return _rewritten(plan, sizes, x_at, m, n, 0, where, name)
    except:
        raise Error(refused)


def odr_observed(var plan: List[Float32], literals: ProgramLiterals, p: Int, m: Int, n: Int, nargs: Int, where: String,
                 name: String) raises -> OdrObserved:
    """The program of one observation of x's m numbers, for p parameters and nargs numbers of args. The parameters are its first inputs, as many
    as hold p numbers; x the next; args the rest."""
    var n_in = um_plan_header(plan, UH_NIN)
    var sizes = List[Int]()
    for k in range(n_in):  # small-loop(the program's inputs)
        sizes.append(um_plan_header(plan, uh_in_size(k)))
    var x_at = 0
    var held = 0
    while x_at < n_in and held < p:  # small-loop(the parameters' inputs)
        held += sizes[x_at]
        x_at += 1
    var rest = 0
    for k in range(x_at + 1, n_in):  # small-loop(args' inputs)
        rest += sizes[k]
    if held != p or x_at >= n_in:
        raise Error("ValueError: " + where + ": the program of " + name + " takes beta first, " + String(p) + " numbers in one input or in "
                    + "several, then x, then the numbers of extra_args; its first inputs hold " + String(held))
    if rest != nargs:
        raise Error("ValueError: " + where + ": extra_args holds " + String(nargs) + " numbers; the program of " + name + " takes "
                    + String(rest) + " after beta and x")
    if um_plan_header(plan, UH_OUT) < 0:
        raise Error("ValueError: " + where + ": the program of " + name + " answers a constant")
    if sizes[x_at] == m:
        var whole = um_widen_plan(plan, literals)
        return OdrObserved(plan^, whole^, List[UInt64](), 0)
    if sizes[x_at] != m * n:
        raise Error("ValueError: " + where + ": the x of the program of " + name + " holds " + String(sizes[x_at]) + " numbers; it holds those of "
                    + "all observations, " + String(m * n) + ", or of one, " + String(m))
    var rw = _by_observation(plan, sizes, x_at, m, n, where, name)
    var last = rw.values[_find(rw.values, um_plan_header(plan, UH_OUT), where, name)]
    # the own numbers stand after the inputs: what the instructions make moves up by them
    var inputs = p + m + nargs
    var head = um_plan_header(plan, UH_INST)
    var consts = um_plan_header(plan, UH_CONST)
    var own = rw.own
    var marked = List[Bool](length=consts, fill=False)
    for k in range(len(rw.marks)):  # small-loop(the own numbers' readings)
        marked[rw.marks[k]] = True
    for s in range(um_plan_header(plan, UH_NINST)):  # small-loop(the program's instructions)
        for part in range(3):  # small-loop(the two operands and the answer)
            var w = head + s * UI_WORDS + (UI_A if part == 0 else (UI_B if part == 1 else UI_DST))
            var r = word_int(rw.words[w])
            if marked[w]:
                rw.words[w] = int_word(inputs + r)
            elif r >= inputs:
                rw.words[w] = int_word(r + own)
    var more = 2 if own > 0 else 0
    var made = List[Float32](capacity=len(plan) + more)
    for e in range(UH_WORDS + 2 * n_in):  # small-loop(the head and the inputs' table)
        made.append(rw.words[e])
    if own > 0:
        made.append(int_word(own))
        made.append(int_word(inputs))
    for e in range(head, len(plan)):  # admission: the instructions and the constants, once a call
        made.append(rw.words[e])
    made[UH_NIN] = int_word(n_in + (1 if own > 0 else 0))
    made[UH_D] = int_word(inputs + own)
    made[UH_INST] = int_word(UH_WORDS + 2 * n_in + more)
    made[UH_CONST] = int_word(UH_WORDS + 2 * n_in + more + consts - head)
    made[UH_SLOTS] = int_word(rw.total + own)
    made[UH_OUT] = int_word(last.place + (own if last.place >= inputs else 0))
    made[UH_OUTN] = int_word(last.lanes)
    made[UH_OUT_ROWS] = int_word(last.lanes)
    made[UH_OUT_COLS] = int_word(1)
    var moved = literals.copy()
    for k in range(len(moved.at)):  # small-loop(the numbers float32 rounded)
        moved.at[k] += UH_WORDS + 2 * n_in + more - head
    var whole = um_widen_plan(plan, literals)
    var columns = _gathered(whole, consts, rw.gathers, own, n)
    var wide = um_widen_plan(made, moved)
    return OdrObserved(made^, wide^, columns^, own)


def _gathered(whole: List[UInt64], consts: Int, gathers: List[_Gather], own: Int, n: Int) -> List[UInt64]:
    """Every observation's own numbers together, across the host's workers."""
    var columns = List[UInt64](length=own * n, fill=UInt64(0))
    if own == 0:
        return columns^
    var src = Int(whole.unsafe_ptr())
    var dst = Int(columns.unsafe_ptr())
    var tasks = max(host_predict_task_count_work(n, n * own), 1)
    var chunk = host_predict_chunk(n, tasks)

    def task(t: Int) {imm gathers, imm src, imm dst, imm consts, imm own, imm n, imm chunk}:
        var numbers = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=src).unsafe_offset(consts)
        var made = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=dst)
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's observations)
            var at = i * own
            for g in range(len(gathers)):  # small-loop(the program's readings of its data)
                var r = gathers[g]
                for l in range(r.count):  # the numbers of one
                    made[unsafe_offset=at + l] = numbers[unsafe_offset=r.at + i * r.stride + l * r.step]
                at += r.count

    host_parallelize(task, tasks)
    _ = len(whole)
    return columns^
