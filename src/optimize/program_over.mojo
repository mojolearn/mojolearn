# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A SAVED PROGRAM OVER AN ARRAY, THE DRIVER (lane w864, 2026-12-25): one call of a request (optimize/program_request.mojo), over a
column (optimize/quad_column.mojo): the array and the window's table are put once, the launches are optimize/program_cells.mojo's,
the answers come back once. The program is a mojolearn.optimize.UserObjective's, lowered as the quadrature functions' is and
evaluated in 64-bit words, so every device answers the same bits.

  WINDOWS, PLACES   one thread a window or place
  LINES, ARRAYS     the program's instructions one after another, a thread an element of what each writes
  GROUPS            one thread a group. A group has as many elements as it has: the program is lowered once for each number of
                    elements there is (usermodel/lower.mojo `um_lower_record_sized`), and the groups run in launches of like sizes,
                    so that a large group's words are not held for each small one

CARE: once per call but for the launches; no host loop over the array's elements. State: none."""
from std.builtin.sort import sort

from autograd.program_literals import ProgramLiterals
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.device_quad import QuadDevice
from optimize.fn_shared import opt_objective_plan_wide, opt_objective_record
from optimize.host.host_quad import QuadHost
from optimize.program_cells import PG_FOLD, PG_GROUP, PG_GROUP_WORDS, PG_LINE, PG_LOAD, PG_PLACE, PG_STEP, PG_WINDOW
from optimize.program_request import (
    PROGRAM_ARRAYS, PROGRAM_GROUPS, PROGRAM_LINES, PROGRAM_PLACES, PROGRAM_WINDOWS, PT_KEPT, ProgramRequest,
)
from optimize.quad_adaptive import QuadProgram
from optimize.quad_column import QUAD_MOST_VALUES, QuadColumn
from optimize.quad_fn_entry import _program, _words, quad_program_kept
from optimize.quad_words import QuadArgs
from usermodel.arith import int_word64, word_int
from usermodel.lower import um_plan_header
from usermodel.words import UH_D, UH_INST, UH_NINST, UH_OUTN, UI_C, UI_K, UI_R, UI_WORDS


def _integers(values: List[Int]) -> List[UInt64]:
    var words = List[UInt64](capacity=len(values))
    for k in range(len(values)):  # small-loop(a window's table: a parameter, not data)
        words.append(int_word64(values[k]))
    return words^


def _wrong_inputs(r: ProgramRequest, d: Int, given: String, wanted: String) -> Error:
    return Error("ValueError: " + r.where + ": the program of " + r.name + " takes " + String(d) + " numbers; " + given
                 + " are " + wanted)


@fieldwise_init
struct _Step(ImplicitlyCopyable, Movable):
    """An instruction of a program: the elements it writes, the operations of one."""
    var elements: Int
    var work: Int


def _steps(plans: List[UInt64], program: QuadProgram) -> List[_Step]:
    var found = List[_Step]()
    var at = program.at + word_int(plans[program.at + UH_INST])
    for s in range(word_int(plans[program.at + UH_NINST])):  # small-loop(the program's instructions)
        var w = at + s * UI_WORDS
        found.append(_Step(word_int(plans[w + UI_R]) * word_int(plans[w + UI_C]), 8 + 2 * word_int(plans[w + UI_K])))
    return found^


def _evaluate[C: QuadColumn](mut c: C, steps: List[_Step], program: QuadProgram, held: Int, count: Int) raises:
    """`count` evaluations whose inputs stand in their words at `held`."""
    for s in range(len(steps)):  # driver-loop: over the program's instructions
        c.run[PG_STEP](count * steps[s].elements, 0, steps[s].work,
                       QuadArgs(i1=held, i4=steps[s].elements, i5=program.slots, i6=s, i9=program.at))


def _windows[C: QuadColumn](mut r: ProgramRequest) raises:
    var plans = List[UInt64]()
    var kept = r.table[PT_KEPT]
    var program = _program(r.handle, r.name, r.where, 0, kept + len(r.args), r.one,
                           "a window's " + String(kept) + " elements and the extra arguments' numbers", plans)
    var m = program.outputs
    r.outputs = m
    r.values = List[Float64](unsafe_uninit_length=r.units * m)
    var c = C(plans^)
    var table_at = r.count
    var args_at = table_at + len(r.table)
    var out_at = args_at + len(r.args)
    c.room(0, out_at + r.units * m)
    c.put_array(0, r.x, r.count)
    c.put(table_at, _integers(r.table))
    c.put(args_at, _words(r.args))
    var together = r.units if r.most == 0 else min(r.most, r.units)
    var first = 0
    while first < r.units:  # driver-loop: over the caller's batches (one unless batch_memory asks for more)
        var count = min(together, r.units - first)
        c.run[PG_WINDOW](count, program.slots, 8 * program.slots,
                         QuadArgs(i0=0, i1=out_at, i2=table_at, i3=len(r.args), i4=first, i5=m, i6=args_at, i9=program.at))
        first += count
    c.take_array(out_at, r.units * m, Int(r.values.unsafe_ptr()))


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
    r.values = List[Float64](unsafe_uninit_length=r.units * m)
    var c = C(plans^)
    var args_at = rank
    var out_at = args_at + len(r.args)
    c.room(0, out_at + r.units * m)
    c.put(0, _integers(r.table))
    c.put(args_at, _words(r.args))
    c.run[PG_PLACE](r.units, program.slots, 8 * program.slots,
                    QuadArgs(i1=out_at, i2=0, i3=len(r.args), i4=rank, i5=m, i6=args_at, i7=r.units, i9=program.at))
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
    r.values = List[Float64](unsafe_uninit_length=r.count)
    var steps = _steps(plans, program)
    var c = C(plans^)
    var table_at = r.count
    var args_at = table_at + len(r.table)
    var out_at = args_at + len(r.args)
    var held = out_at + r.count
    var together = max(min(QUAD_MOST_VALUES // program.slots, r.units), 1)
    c.room(0, held + together * program.slots)
    c.put_array(0, r.x, r.count)
    c.put(table_at, _integers(r.table))
    c.put(args_at, _words(r.args))
    var first = 0
    while first < r.units:  # driver-loop: over the parts of the lines (one unless they are huge)
        var count = min(together, r.units - first)
        c.run[PG_LOAD](count * program.inputs, 0, 16,
                       QuadArgs(i0=0, i1=held, i2=table_at, i3=len(r.args), i4=taken, i5=program.slots, i6=args_at, i8=first))
        _evaluate(c, steps, program, held, count)
        c.run[PG_LINE](count * n, 0, 8,
                       QuadArgs(i0=out_at, i1=held, i2=r.step, i4=n, i5=program.slots, i8=first, i9=program.at))
        first += count
    c.take_array(out_at, r.count, Int(r.values.unsafe_ptr()))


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
    r.values = List[Float64](unsafe_uninit_length=n)
    var steps = _steps(plans, program)
    var c = C(plans^)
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
    c.room(0, held + program.slots)
    c.put_array(0, r.x, n)
    c.put(args_at, _words(rows))
    for k in range(len(r.axes)):  # driver-loop: over the axes
        c.run[PG_LOAD](program.inputs, 0, 8,
                       QuadArgs(i0=0, i1=held, i2=-1, i3=tail, i4=n, i5=program.slots, i6=args_at + k * tail))
        _evaluate(c, steps, program, held, 1)
        c.run[PG_FOLD](n, 0, 4, QuadArgs(i0=out_at, i1=held, i4=k, i5=program.slots, i9=program.at))
    c.take_array(out_at, n, Int(r.values.unsafe_ptr()))


def _groups[C: QuadColumn](mut r: ProgramRequest) raises:
    var record = opt_objective_record(r.handle, r.where, r.name + " must be a mojolearn.optimize.UserObjective")
    var inputs = 2 if r.places != 0 else 1
    # the groups by their number of elements, then in their own order
    var order = List[UInt64]()
    for g in range(len(r.counts)):  # driver-loop: over the groups (labels asked for: a parameter, not data)
        if r.counts[g] > 0:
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
    var starts: List[Int] = [0]  # the launches' first groups, and the words an evaluation of each holds
    var slots: List[Int] = [0]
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
            if last < 0:
                least = program.slots
            elif program.slots > 2 * least:
                starts.append(k)
                slots.append(0)
                least = program.slots
            last = count
        slots[len(slots) - 1] = max(slots[len(slots) - 1], program.slots)
        rows.append(r.first[g])
        rows.append(count)
        rows.append(program.at)
        rows.append(g)
    starts.append(total)
    var c = C(plans^)
    var places_at = r.count
    var rows_at = places_at + (r.count if inputs == 2 else 0)
    var out_at = rows_at + len(rows)
    c.room(0, out_at + len(r.counts))
    c.put_array(0, r.x, r.count)
    if inputs == 2:
        c.put_array(places_at, r.places, r.count)
    c.put(rows_at, _integers(rows))
    c.put(out_at, List[UInt64](length=len(r.counts), fill=UInt64(0)))
    for s in range(len(slots)):  # driver-loop: over the launches (each holds groups of up to twice its least words)
        c.run[PG_GROUP](starts[s + 1] - starts[s], slots[s], 8 * slots[s],
                        QuadArgs(i0=0, i1=out_at, i2=rows_at, i3=places_at if inputs == 2 else -1, i4=starts[s], i5=1))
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
    """Run the request on this library's column; its `values` and `outputs` are the answer."""
    if r.handle == 0:
        raise Error("TypeError: " + r.where + ": no function: give " + r.name + ", a mojolearn.optimize.UserObjective over a "
                    + "saved mojolearn.ops program")
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _over[QuadHost](r)
    else:
        _over[QuadDevice](r)
