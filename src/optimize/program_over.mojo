# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A SAVED PROGRAM OVER AN ARRAY, THE DRIVER (lane w864, 2026-12-25): one call of a request (optimize/program_request.mojo), over a
column (optimize/quad_column.mojo): the array and the window's table are put once, the launches are optimize/program_cells.mojo's,
the answers come back once. The program is a mojolearn.optimize.UserObjective's, lowered as the quadrature functions' is and
evaluated in 64-bit words, so every device answers the same bits.

  WINDOWS, PLACES   one thread a window or place
  LINES, ARRAYS     a thread an element of what a stage of the program writes. A stage (`_stages`) is a run of instructions that write
                    as many elements each and read one another's own elements only, so one launch runs them all; a sum of more
                    than PG_RUN terms is a stage of its own, a thread a run of it
  GROUPS            one thread a group whose evaluation holds at most PG_RUN words, side by side in launches of like sizes, so that
                    a large group's words are not held for each small one; a larger group runs as a line does, those of one size
                    side by side. The program is lowered once for each number of elements there is (usermodel/lower.mojo
                    `um_lower_record_sized`), from the record its UserObjective holds: no file is read

CARE: once per call but for the launches; no host loop over the array's elements. State: none."""
from std.builtin.sort import sort

from autograd.program_literals import ProgramLiterals
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.device_quad import QuadDevice
from optimize.fn_shared import opt_objective_plan_wide, opt_objective_record
from optimize.host.host_quad import QuadHost
from optimize.program_cells import (
    PG_FOLD, PG_GROUP, PG_GROUP_ANSWER, PG_GROUP_LOAD, PG_GROUP_WORDS, PG_LINE, PG_LOAD, PG_MEET, PG_PLACE, PG_RUN, PG_STEP,
    PG_TERMS, PG_WINDOW, pg_runs,
)
from optimize.program_request import (
    PROGRAM_ARRAYS, PROGRAM_GROUPS, PROGRAM_LINES, PROGRAM_PLACES, PROGRAM_WINDOWS, PT_KEPT, ProgramRequest,
)
from optimize.quad_adaptive import QuadProgram
from optimize.quad_column import QUAD_MOST_VALUES, QuadColumn
from optimize.quad_fn_entry import _program, _words, quad_program_kept
from optimize.quad_words import QuadArgs
from usermodel.arith import int_word64, word_int
from usermodel.lower import um_plan_header
from usermodel.words import (
    UH_D, UH_INST, UH_NINST, UH_OUTN, UI_A, UI_B, UI_C, UI_DST, UI_K, UI_OP, UI_R, UI_SAC, UI_SAR, UI_SBC, UI_SBR, UI_WORDS,
    UO_MATMUL, UO_REDUCE, um_is_binary,
)


def _integers(values: List[Int]) -> List[UInt64]:
    var words = List[UInt64](capacity=len(values))
    for k in range(len(values)):  # small-loop(a window's table: a parameter, not data)
        words.append(int_word64(values[k]))
    return words^


def _wrong_inputs(r: ProgramRequest, d: Int, given: String, wanted: String) -> Error:
    return Error("ValueError: " + r.where + ": the program of " + r.name + " takes " + String(d) + " numbers; " + given
                 + " are " + wanted)


# ---------------------------------------------------------------- an evaluation a thread an element


@fieldwise_init
struct _Stage(ImplicitlyCopyable, Movable):
    """`count` instructions of a program from `first` on, each writing `elements` words from `into` on (the first one's), and an
    element's operations. `terms` above 0: one long sum, of that many terms an element."""
    var first: Int
    var count: Int
    var elements: Int
    var into: Int
    var work: Int
    var terms: Int


def _own_element(plans: List[UInt64], w: Int, rows_step: Int, cols_step: Int) -> Bool:
    """Whether element e of what the instruction at word w writes reads element e of the operand of those two steps."""
    return ((word_int(plans[w + UI_R]) == 1 or word_int(plans[w + rows_step]) == word_int(plans[w + UI_C]))
            and (word_int(plans[w + UI_C]) == 1 or word_int(plans[w + cols_step]) == 1))


def _follows(plans: List[UInt64], w: Int, into: Int) -> Bool:
    """Whether the instruction at word w can run in the threads of the stage that writes the words from `into` on (the lowering
    gives each instruction the words after the last one's): of those it reads its own element, and sums none."""
    var op = word_int(plans[w + UI_OP])
    var sums = op == UO_REDUCE or op == UO_MATMUL
    if word_int(plans[w + UI_A]) >= into and (sums or not _own_element(plans, w, UI_SAR, UI_SAC)):
        return False
    if (um_is_binary(op) or op == UO_MATMUL) and word_int(plans[w + UI_B]) >= into:
        return not sums and _own_element(plans, w, UI_SBR, UI_SBC)
    return True


def _stages(plans: List[UInt64], program: QuadProgram) -> List[_Stage]:
    var found = List[_Stage]()
    var at = program.at + word_int(plans[program.at + UH_INST])
    for s in range(word_int(plans[program.at + UH_NINST])):  # small-loop(the program's instructions)
        var w = at + s * UI_WORDS
        var elements = word_int(plans[w + UI_R]) * word_int(plans[w + UI_C])
        var terms = word_int(plans[w + UI_K])  # (0 but for a sum)
        var last = len(found) - 1
        if terms > PG_RUN:
            found.append(_Stage(s, 1, elements, word_int(plans[w + UI_DST]), 0, terms))
        elif (last >= 0 and found[last].terms == 0 and found[last].elements == elements
              and _follows(plans, w, found[last].into)):
            found[last].count += 1
            found[last].work += 8 + 2 * terms
        else:
            found.append(_Stage(s, 1, elements, word_int(plans[w + UI_DST]), 8 + 2 * terms, 0))
    return found^


def _spare(stages: List[_Stage]) -> Int:
    """The words an evaluation needs beside its own: the runs' sums of its longest sum."""
    var most = 0
    for s in range(len(stages)):  # small-loop(the program's stages)
        var own = 0
        var terms = stages[s].terms
        while terms > PG_RUN:  # small-loop(the levels of a sum: at most three)
            terms = pg_runs(terms)
            own += stages[s].elements * terms
        most = max(most, own)
    return most


def _evaluate[C: QuadColumn](mut c: C, stages: List[_Stage], program: QuadProgram, held: Int, count: Int) raises:
    """`count` evaluations whose inputs stand in their words at `held`; the words `_spare` counts stand behind them."""
    for s in range(len(stages)):  # driver-loop: over the program's stages
        var g = stages[s]
        if g.terms == 0:
            c.run[PG_STEP](count * g.elements, 0, g.work,
                           QuadArgs(i1=held, i4=g.elements, i5=program.slots, i6=g.first, i7=g.count, i9=program.at))
            continue
        var runs = pg_runs(g.terms)
        var at = held + count * program.slots
        c.run[PG_TERMS](count * g.elements * runs, 0, 2 * PG_RUN,
                        QuadArgs(i0=at, i1=held, i2=runs, i3=g.terms, i4=g.elements, i5=program.slots, i6=g.first,
                                 i9=program.at))
        while runs > 1:  # driver-loop: over the levels of a long sum, the last one's answer the instruction's
            var terms = runs
            runs = pg_runs(terms)
            var to = at + count * g.elements * terms
            c.run[PG_MEET](count * g.elements * runs, 0, 8 + 2 * min(terms, PG_RUN),
                           QuadArgs(i0=at, i1=held + g.into if runs == 1 else to, i2=runs, i3=terms, i4=g.elements,
                                    i5=program.slots if runs == 1 else g.elements * runs))
            at = to


# ---------------------------------------------------------------- the requests


def _elements[C: QuadColumn](mut c: C, r: ProgramRequest, count: Int) raises:
    """The array's elements into the first work words: the asker's device words, or host ones."""
    if len(r.device) > 0:
        c.put_device(0, r.device[0], count)
    else:
        c.put_array(0, r.words(), count)


def _answers[C: QuadColumn](mut c: C, mut r: ProgramRequest, at: Int, count: Int) raises:
    """The `count` answers from work word `at`: into `values`, or (`keeps`) into device words of their own. Waits."""
    if r.keeps:
        var made = r.device[0].context().enqueue_create_buffer[DType.uint64](count)
        c.take_device(at, count, made)
        r.device.append(made^)
        return
    r.values = List[Float64](unsafe_uninit_length=count)
    c.take_array(at, count, Int(r.values.unsafe_ptr()))


def _windows[C: QuadColumn](mut r: ProgramRequest) raises:
    var plans = List[UInt64]()
    var kept = r.table[PT_KEPT]
    var program = _program(r.handle, r.name, r.where, 0, kept + len(r.args), r.one,
                           "a window's " + String(kept) + " elements and the extra arguments' numbers", plans)
    var m = program.outputs
    r.outputs = m
    var c = C(plans^, r.device)
    var table_at = r.count
    var args_at = table_at + len(r.table)
    var out_at = args_at + len(r.args)
    c.room(0, out_at + r.units * m)
    _elements(c, r, r.count)
    c.put(table_at, _integers(r.table))
    c.put(args_at, _words(r.args))
    var together = r.units if r.most == 0 else min(r.most, r.units)
    var first = 0
    while first < r.units:  # driver-loop: over the caller's batches (one unless batch_memory asks for more)
        var count = min(together, r.units - first)
        c.run[PG_WINDOW](count, program.slots, 8 * program.slots,
                         QuadArgs(i0=0, i1=out_at, i2=table_at, i3=len(r.args), i4=first, i5=m, i6=args_at, i9=program.at))
        first += count
    _answers(c, r, out_at, r.units * m)


def _places[C: QuadColumn](mut r: ProgramRequest) raises:
    var plans = List[UInt64]()
    var rank = len(r.table)
    var program = _program(r.handle, r.name, r.where, 0, rank + len(r.args), False,
                           "an output place's " + String(rank) + " coordinates and the extra arguments' numbers", plans)
    var m = program.outputs
    if m != r.wanted:
        raise Error("RuntimeError: " + r.where + ": the program of " + r.name + " answers " + String(m)
                    + " values; it must answer one for each axis of input, " + String(r.wanted))
    r.outputs = m
    var c = C(plans^, r.device)
    var args_at = rank
    var out_at = args_at + len(r.args)
    c.room(0, out_at + r.units * m)
    c.put(0, _integers(r.table))
    c.put(args_at, _words(r.args))
    c.run[PG_PLACE](r.units, program.slots, 8 * program.slots,
                    QuadArgs(i1=out_at, i2=0, i3=len(r.args), i4=rank, i5=m, i6=args_at, i7=r.units, i9=program.at))
    if len(r.device) > 0:
        c.take_device(out_at, r.units * m, r.device[0])
        return
    r.values = List[Float64](unsafe_uninit_length=r.units * m)
    c.take_array(out_at, r.units * m, Int(r.values.unsafe_ptr()))


def _lines[C: QuadColumn](mut r: ProgramRequest) raises:
    var plans = List[UInt64]()
    var taken = r.table[PT_KEPT]
    var n = r.count // r.units
    var program = _program(r.handle, r.name, r.where, 0, taken + len(r.args), False,
                           "a line's " + String(taken) + " elements (its " + String(n)
                           + " and those that continue it) and the extra arguments' numbers", plans)
    if program.outputs != n:
        raise Error("ValueError: " + r.where + ": the program of " + r.name + " answers " + String(program.outputs)
                    + " values; it must answer one for each element of a line, " + String(n))
    r.outputs = 1
    var stages = _stages(plans, program)
    var c = C(plans^, r.device)
    var table_at = r.count
    var args_at = table_at + len(r.table)
    var out_at = args_at + len(r.args)
    var held = out_at + r.count
    var each = program.slots + _spare(stages)
    var together = max(min(QUAD_MOST_VALUES // each, r.units), 1)
    c.room(0, held + together * each)
    _elements(c, r, r.count)
    c.put(table_at, _integers(r.table))
    c.put(args_at, _words(r.args))
    var first = 0
    while first < r.units:  # driver-loop: over the parts of the lines (one unless they are huge)
        var count = min(together, r.units - first)
        c.run[PG_LOAD](count * program.inputs, 0, 16,
                       QuadArgs(i0=0, i1=held, i2=table_at, i3=len(r.args), i4=taken, i5=program.slots, i6=args_at,
                                i7=r.axes[0], i8=first))
        _evaluate(c, stages, program, held, count)
        c.run[PG_LINE](count * n, 0, 8,
                       QuadArgs(i0=out_at, i1=held, i2=r.step, i4=n, i5=program.slots, i8=first, i9=program.at))
        first += count
    _answers(c, r, out_at, r.count)


def _arrays[C: QuadColumn](mut r: ProgramRequest) raises:
    """The program takes the array, the axis, then, when it has inputs for them, the axis's boundary mode's number and the
    constant, then the extra arguments."""
    var n = r.count
    var wide = ProgramLiterals()
    var plan = opt_objective_plan_wide(r.handle, r.where, r.name + " must be a mojolearn.optimize.UserObjective", wide)
    var d = um_plan_header(plan, UH_D)
    var short = n + 1 + len(r.args)
    var reads = d == short + 2
    if d != short and not reads:
        raise _wrong_inputs(r, d, "input's " + String(n) + " elements, the axis and the extra arguments' numbers",
                            String(short) + ", and with the mode's number and cval after the axis " + String(short + 2))
    if r.stated and not reads:
        raise Error("ValueError: " + r.where + ": the program of " + r.name + " takes no mode and no cval, so none may be "
                    + "given; a program that reads them takes the mode's number and cval as two inputs after the axis")
    if um_plan_header(plan, UH_OUTN) != n:
        raise Error("ValueError: " + r.where + ": the program of " + r.name + " answers "
                    + String(um_plan_header(plan, UH_OUTN)) + " values; it must answer one for each element of input, "
                    + String(n))
    var plans = List[UInt64]()
    var program = quad_program_kept(plan, wide, plans)
    r.outputs = 1
    var stages = _stages(plans, program)
    var c = C(plans^, r.device)
    var args_at = n
    var tail = program.inputs - n
    var out_at = args_at + len(r.axes) * tail
    var held = out_at + n
    var rows = List[Float64](capacity=len(r.axes) * tail)
    for k in range(len(r.axes)):  # small-loop(the axes)
        rows.append(Float64(r.axes[k]))
        if reads:
            rows.append(Float64(r.modes[k]))
            rows.append(r.constant)
        rows.extend(Span(r.args))
    c.room(0, held + program.slots + _spare(stages))
    _elements(c, r, n)
    c.put(args_at, _words(rows))
    for k in range(len(r.axes)):  # driver-loop: over the axes
        c.run[PG_LOAD](program.inputs, 0, 8,
                       QuadArgs(i0=0, i1=held, i2=-1, i3=tail, i4=n, i5=program.slots, i6=args_at + k * tail))
        _evaluate(c, stages, program, held, 1)
        c.run[PG_FOLD](n, 0, 4, QuadArgs(i0=out_at, i1=held, i4=k, i5=program.slots, i9=program.at))
    _answers(c, r, out_at, n)


@fieldwise_init
struct _Launch(ImplicitlyCopyable, Movable):
    """The groups `first` .. `last` - 1 of the ordered ones: a thread each (`alone`), an evaluation at most `slots` words; or
    those of one number of elements, whose program is `program`."""
    var first: Int
    var last: Int
    var slots: Int
    var alone: Bool
    var program: QuadProgram


def _groups[C: QuadColumn](mut r: ProgramRequest) raises:
    var record = opt_objective_record(r.handle, r.where, r.name + " must be a mojolearn.optimize.UserObjective")
    var inputs = 2 if r.passed else 1
    # the groups by their number of elements, then in their own order
    var order = List[UInt64]()
    for g in range(len(r.counts)):  # driver-loop: over the groups (labels asked for: a parameter, not data)
        if r.counts[g] > 0 or r.whole:
            order.append((UInt64(r.counts[g]) << 32) | UInt64(g))
    r.outputs = 1
    r.values = List[Float64](length=len(r.counts), fill=0.0)
    var total = len(order)
    if total == 0:
        return

    def ascending(a: UInt64, b: UInt64) {imm total} -> Bool:
        _ = total
        return a < b

    sort(Span(order), ascending)
    var plans = List[UInt64]()
    var rows = List[Int](capacity=PG_GROUP_WORDS * total)
    var launches = List[_Launch]()
    var stages = List[List[_Stage]]()  # a launch's; none for one whose groups are a thread each
    var room = 0  # the words of the evaluations of the largest launch of large groups
    var least = 0
    var last = -1
    var program = QuadProgram(0, 0, 0, 0)
    for k in range(total):  # driver-loop: over the groups
        var g = Int(order[k] & UInt64(0xFFFFFFFF))
        var count = r.counts[g]
        if count != last:
            var wide = ProgramLiterals()
            var plan = record.lowered(List[Int](length=inputs, fill=count), wide)
            var d = um_plan_header(plan, UH_D)
            if d != inputs * count:
                raise _wrong_inputs(r, d, "a label's " + String(count) + " elements"
                                    + (" and their positions" if inputs == 2 else ""), String(inputs * count))
            if um_plan_header(plan, UH_OUTN) != 1:
                raise Error("ValueError: " + r.where + ": the program of " + r.name + " answers "
                            + String(um_plan_header(plan, UH_OUTN)) + " values; it must answer one")
            program = quad_program_kept(plan, wide, plans)
            var alone = program.slots <= PG_RUN
            var before = len(launches) - 1
            if before < 0 or not alone or not launches[before].alone or program.slots > 2 * least:
                launches.append(_Launch(k, k, program.slots, alone, program))
                if alone:
                    stages.append(List[_Stage]())
                else:
                    stages.append(_stages(plans, program))
                least = program.slots
            last = count
        var own = len(launches) - 1
        launches[own].last = k + 1
        launches[own].slots = max(launches[own].slots, program.slots)
        rows.append(r.first[g])
        rows.append(count)
        rows.append(program.at)
        rows.append(g)
    for k in range(len(launches)):  # driver-loop: over the launches
        var g = launches[k]
        if not g.alone:
            var each = g.slots + _spare(stages[k])
            room = max(room, max(min(QUAD_MOST_VALUES // each, g.last - g.first), 1) * each)
    var c = C(plans^, r.device)
    var places_at = r.count
    var rows_at = places_at + (r.count if r.passed else 0)
    var out_at = rows_at + len(rows)
    var held = out_at + len(r.counts)
    c.room(0, held + room)
    if len(r.device) > 0:
        c.put_device(0, r.device[0], r.count)
        if r.passed:
            c.put_device(places_at, r.device[1], r.count)
    else:
        c.put_array(0, r.words(), r.count)
        if r.passed:
            c.put_array(places_at, Int(r.positions.unsafe_ptr()), r.count)
    c.put(rows_at, _integers(rows))
    c.put(out_at, List[UInt64](length=len(r.counts), fill=UInt64(0)))
    var passed_at = places_at if r.passed else -1
    for k in range(len(launches)):  # driver-loop: over the launches (small groups of up to twice its least words, or one size)
        var g = launches[k]
        if g.alone:
            c.run[PG_GROUP](g.last - g.first, g.slots, 8 * g.slots,
                            QuadArgs(i0=0, i1=out_at, i2=rows_at, i3=passed_at, i4=g.first, i5=1))
            continue
        var together = max(min(QUAD_MOST_VALUES // (g.slots + _spare(stages[k])), g.last - g.first), 1)
        var first = g.first
        while first < g.last:  # driver-loop: over the parts of the groups of one size (one unless they are huge)
            var count = min(together, g.last - first)
            c.run[PG_GROUP_LOAD](count * g.program.inputs, 0, 8,
                                 QuadArgs(i0=0, i1=held, i2=rows_at, i3=passed_at, i4=g.program.inputs // inputs, i5=g.slots,
                                          i6=g.program.inputs, i8=first))
            _evaluate(c, stages[k], g.program, held, count)
            c.run[PG_GROUP_ANSWER](count, 0, 8,
                                   QuadArgs(i0=out_at, i1=held, i2=rows_at, i5=g.slots, i8=first, i9=g.program.at))
            first += count
    c.take_array(out_at, len(r.counts), Int(r.values.unsafe_ptr()))


def _over[C: QuadColumn](mut r: ProgramRequest) raises:
    if r.what == PROGRAM_WINDOWS:
        _windows[C](r)
    elif r.what == PROGRAM_PLACES:
        _places[C](r)
    elif r.what == PROGRAM_LINES:
        _lines[C](r)
    elif r.what == PROGRAM_ARRAYS:
        _arrays[C](r)
    elif r.what == PROGRAM_GROUPS:
        _groups[C](r)
    else:
        raise Error("RuntimeError: " + r.where + ": an unknown request")


def program_over(mut r: ProgramRequest) raises:
    """Run the request on this library's column; its `values` (or its `device` buffer) and `outputs` are the answer."""
    if r.handle == 0:
        raise Error("TypeError: " + r.where + ": no function: give " + r.name + ", a mojolearn.optimize.UserObjective over a "
                    + "saved mojolearn.ops program")
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _over[QuadHost](r)
    else:
        _over[QuadDevice](r)
