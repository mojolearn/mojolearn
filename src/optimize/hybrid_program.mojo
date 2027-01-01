# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RESET OF A SOLUTION AND ITS SENSITIVITIES, AS A PROGRAM (lane S5: integrate.forward_sensitivity's `reset`). At an event g(t, y, q) = 0 the state goes
from y to R(t, y, q), and S, its derivative in K numbers p at a fixed time, goes to

    S+ = R_y S + [0 | R_q] + (f+ - R_y f - R_t) (g_y S + [0 | g_q]) / (g_t + g_y f),        f = f(t, y, q), f+ = f(t, R(t, y, q), q):

the event's own time moves with p by -(g_y S + [0 | g_q]) / (g_t + g_y f) (the implicit function theorem; optimize/sensitivity_program.mojo
`event_slopes_record`), and before it the solution runs on f, behind it on f+. With q held, S+ = Sigma S: Sigma = R_y + (f+ - R_y f - R_t) g_y / (g_t + g_y f) is the SALTATION
MATRIX (M. di Bernardo, C. J. Budd, A. R. Champneys, P. Kowalczyk, Piecewise-smooth Dynamical Systems, 2008, section 2.5). A scheduled time moves with
no number: S+ = R_y S + [0 | R_q].

`reset_record` writes the program of (t, z, q), z = [y | S by rows], that answers z after each event: one more reset program of the language, which the
integration of z applies as solve_ivp's applies the caller's (optimize/hybrid_body.mojo). `event_speed_record` answers what makes an event's time
differentiable, for the refusal of one that does not cross.

NO DIVISION BY 0: the divisor is max(|g_t + g_y f|, the least normal float32), its sign taken apart, so that the row of an event that is not the one that
happened never spoils the others' (the rows are gathered by products). An event that happened with a divisor of 0 is refused afterwards, in words.

CARE: host code over small programs' words, once a call. State: none. Unsafe memory operations: none."""
from autograd.program_literals import ProgramLiterals
from optimize.record_slopes import ProgramRecord, RecordSlopes
from optimize.sensitivity_program import (
    ProductNodes, SENSITIVITY_MOST, _Joined, _apart, _numbers_given, _placed, _shape_ints, _size,
)
from usermodel.lower import UmRecord, um_record_asked

# the record's operation codes (usermodel/lower.mojo _OPS_*)
comptime _SUB = 3
comptime _MUL = 4
comptime _DIV = 5
comptime _RESHAPE_N = 33
comptime _ABS = 57
comptime _MAXIMUM = 67

comptime _LEAST = Float32(1.1754943508222875e-38)


def reset_rows_of(reset: UmRecord, n: Int, numbers: Int, gates: Int, timed: Int, where: String) raises -> Int:
    """How many rows of n values the reset program answers: one for each of the `gates` events, and for `timed` scheduled times one, or one each. Refused
    in words where it is another program."""
    if um_record_asked(reset.ints, where).asks:
        raise Error("ValueError: " + where + ": the program of reset calls functions of the library, and its derivative is no program then")
    var r = ProgramRecord(reset.ints)
    var rest = 0
    for k in range(2, len(r.inputs)):  # small-loop(the program's inputs)
        rest += _size(r.inputs[k])
    if len(r.inputs) < 2 or _size(r.inputs[0]) != 1 or _size(r.inputs[1]) != n or rest != numbers:
        raise Error("ValueError: " + where + ": the program of reset takes what fun's takes: t (one value), y (the " + String(n)
                    + " values of y0) and then the " + String(numbers) + " numbers of args; it takes other counts")
    var values = _size(r.answer_dims)
    var least = gates + (1 if timed > 0 else 0)
    if values != least * n and values != (gates + timed) * n:
        raise Error("ValueError: " + where + ": the program of reset answers " + String(values) + " values; it answers the " + String(n)
                    + " of y after each of the " + String(gates) + " events" + (", then after event_times" if timed > 0 else ""))
    return values // n


def _inputs_of_z(mut made: _Joined, wide: Int, numbers: Int):
    """A record that takes (t, z, q), q one line."""
    made.r.inputs = List[List[Int]]()
    made.r.inputs.append([1])
    made.r.inputs.append([wide])
    if numbers > 0:
        made.r.inputs.append([numbers])
    if made.r.version != 1:
        made.r.kinds = List[Int](length=len(made.r.inputs), fill=0)


def _whole(mut made: _Joined, source: ProgramRecord, base: UmRecord, first: Int, given: List[Int]) -> Int:
    """`source`'s answer with its inputs the values `given`, every node written anew."""
    var at = List[Int](length=len(source.nodes), fill=0)
    made.write(source, base.floats, first, given, List[Bool](length=len(source.nodes), fill=True), at)
    return _placed(source.answer, first, given, at)


def reset_record(record: UmRecord, events: UmRecord, reset: UmRecord, n: Int, numbers: Int, of_y0: Bool, of_args: Bool, gates: Int, rows: Int,
                 where: String, of_t0: Bool) raises -> UmRecord:
    """The reset program of z (module note): `rows` rows of z's N values, the first `gates` the events'. `record` is f's program, `events` g's (not read
    where gates is 0), `reset` R's."""
    var columns = (n if of_y0 else 0) + (numbers if of_args else 0) + (1 if of_t0 else 0)
    var wide = n * (1 + columns)
    var total = rows * wide
    if total > SENSITIVITY_MOST:
        raise Error("ValueError: " + where + ": the state and its derivatives in " + String(columns) + " numbers after each of " + String(rows)
                    + " events are " + String(total) + " values; the limit is " + String(SENSITIVITY_MOST) + ". For a loss of few values take the "
                    + "gradient of integrate.solve_ivp, which integrates one adjoint")
    var f = ProgramRecord(record.ints)
    var r = ProgramRecord(reset.ints)
    var product = ProductNodes(reset)
    var made = _Joined(record)
    _inputs_of_z(made, wide, numbers)
    var of_f = _numbers_given(made, f, numbers)
    var state = 0
    var slopes = 0
    _apart(made, f.inputs[1], n, columns, state, slopes)
    of_f[1] = state
    var all = 1 + n + numbers
    # R itself, (rows, n), and what no direction moves of its derivative
    var of_r = _numbers_given(made, r, numbers)
    of_r[1] = made.node(_RESHAPE_N, [state], _shape_ints(r.inputs[1]))
    var own = made.parameters(r, reset.params)
    var after_line = _whole(made, r, reset, own, of_r)
    var after = made.shaped(after_line, rows, n)
    product.lay(made, of_r)
    var state_ones = List[Int]()
    for i in range(n):  # small-loop(the states)
        state_ones.append(i * all + 1 + i)
    var lay = made.constant(n, all, state_ones)
    # R_y S + [0 | R_q], a column of S after another: (rows n, K)
    var gathered = -1
    for k in range(columns):  # driver-loop: over the numbers the solution is differentiated in (program building)
        var column: List[Int] = [k]
        var along = made.times(made.shaped(made.times(slopes, made.constant(columns, 1, column)), 1, n), lay)
        var of_number = k - (n if of_y0 else 0)
        if of_number >= 0 and of_args and of_number < numbers:  # (the column of t0, the last, has no part of R_q)
            var number: List[Int] = [1 + n + of_number]
            along = made.plus(along, made.constant(1, all, number))
        var moved = product.along(made, along)
        gathered = made.plus(gathered, made.times(made.shaped(moved, rows * n, 1), made.constant(1, columns, column)))
    # the rows of z: each event's state, then its S by rows
    var state_places = List[Int]()
    var slope_places = List[Int]()
    for e in range(rows):  # small-loop(the events)
        for i in range(n):  # small-loop(the states)
            state_places.append((e * n + i) * total + e * wide + i)
            for k in range(columns):  # small-loop(as above)
                slope_places.append(((e * n + i) * columns + k) * total + e * wide + n + i * columns + k)
    var answer = made.times(made.shaped(after, 1, rows * n), made.constant(rows * n, total, state_places))
    answer = made.plus(answer, made.times(made.shaped(gathered, 1, rows * n * columns), made.constant(rows * n * columns, total, slope_places)))
    if gates > 0:
        # the jump's other part: (f+ - R_y f - R_t) times the motion of the event's time, turned
        var before_line = _whole(made, f, record, 0, of_f)
        var before = made.shaped(before_line, 1, n)
        var first: List[Int] = [0]
        var along_f = made.plus(made.times(before, lay), made.constant(1, all, first))  # (1, f, 0)
        var drift_line = product.along(made, along_f)
        var drift = made.shaped(drift_line, rows, n)
        var g = ProgramRecord(events.ints)
        var of_g = _numbers_given(made, g, numbers)
        of_g[1] = made.node(_RESHAPE_N, [state], _shape_ints(g.inputs[1]))
        var in_t = made.constant(all, 1, first)
        var y_ones = List[Int]()
        for i in range(n):  # small-loop(the states)
            y_ones.append((1 + i) * n + i)
        var in_y = made.constant(all, n, y_ones)
        var number_ones = List[Int]()
        if of_args:
            for j in range(numbers):  # small-loop(the numbers of args)
                number_ones.append((1 + n + j) * columns + (n if of_y0 else 0) + j)
        var in_p = made.constant(all, columns, number_ones)
        var tiny: List[Float32] = [_LEAST]
        var least = made.numbers([1, 1], tiny)
        var derived = RecordSlopes(events)
        for e in range(gates):  # driver-loop: over the events (program building)
            var row = derived.derived(e, 0, all, False, False)
            var d = ProgramRecord(row.ints)
            var direction = made.parameters(d, row.params)
            var slope_line = _whole(made, d, row, direction, of_g)
            var slope = made.shaped(slope_line, 1, all)
            var by_y = made.times(slope, in_y)
            var moved = made.plus(made.times(by_y, slopes), made.times(slope, in_p))  # (1, K)
            var speed = made.plus(made.times(slope, in_t), made.times(by_y, made.shaped(before, n, 1)))
            var size = made.node(_MAXIMUM, [made.node(_ABS, [speed], List[Int]()), least], List[Int]())
            var side = made.node(_DIV, [speed, size], List[Int]())  # (1 or -1; 0 at 0)
            var time = made.node(_DIV, [made.node(_MUL, [moved, side], List[Int]()), size], List[Int]())
            var which: List[Int] = [e]
            var mine = made.constant(1, rows, which)
            var of_after = of_f.copy()
            of_after[1] = made.node(_RESHAPE_N, [made.times(mine, after)], _shape_ints(f.inputs[1]))
            var behind_line = _whole(made, f, record, 0, of_after)
            var behind = made.shaped(behind_line, 1, n)
            var jump = made.node(_SUB, [behind, made.times(mine, drift)], List[Int]())
            var whole = made.times(made.shaped(jump, n, 1), time)  # (n, K)
            var places = List[Int]()
            for k in range(n * columns):  # small-loop(the states by those numbers)
                places.append(k * total + e * wide + n + k)
            answer = made.plus(answer, made.times(made.shaped(whole, 1, n * columns), made.constant(n * columns, total, places)))
    made.r.answer = made.node(_RESHAPE_N, [answer], [0, total])
    made.r.answer_dims = [total]
    return UmRecord(made.r.words(), made.floats.copy(), made.params.copy(), ProgramLiterals(), record.what.copy())


def event_speed_record(record: UmRecord, events: UmRecord, n: Int, numbers: Int, columns: Int) raises -> UmRecord:
    """The program of (t, z, q) that answers, event by event, |g_t + g_y f| and |g_t| + |g_y| |f|: how fast the event's value crosses 0 along the solution, and
    the size of what that is the sum of."""
    var f = ProgramRecord(record.ints)
    var g = ProgramRecord(events.ints)
    var gates = _size(g.answer_dims)
    var made = _Joined(record)
    _inputs_of_z(made, n * (1 + columns), numbers)
    var of_f = _numbers_given(made, f, numbers)
    var state = 0
    var slopes = 0
    _apart(made, f.inputs[1], n, columns, state, slopes)
    of_f[1] = state
    var rate_line = _whole(made, f, record, 0, of_f)
    var rate = made.shaped(rate_line, n, 1)
    var of_g = _numbers_given(made, g, numbers)
    of_g[1] = made.node(_RESHAPE_N, [state], _shape_ints(g.inputs[1]))
    # (1, f) as a column of the numbers that g takes
    var all = 1 + n + numbers
    var first: List[Int] = [0]
    var y_ones = List[Int]()
    for i in range(n):  # small-loop(the states)
        y_ones.append((1 + i) * n + i)
    var along = made.plus(made.constant(all, 1, first), made.times(made.constant(all, n, y_ones), rate))
    var along_size = made.node(_ABS, [along], List[Int]())
    var derived = RecordSlopes(events)
    var gathered = -1
    for e in range(gates):  # driver-loop: over the events (program building)
        var row = derived.derived(e, 0, all, False, False)
        var d = ProgramRecord(row.ints)
        var direction = made.parameters(d, row.params)
        var slope_line = _whole(made, d, row, direction, of_g)
        var slope = made.shaped(slope_line, 1, all)
        var speed = made.node(_ABS, [made.times(slope, along)], List[Int]())
        var size = made.times(made.node(_ABS, [slope], List[Int]()), along_size)
        var speed_at: List[Int] = [2 * e]
        var size_at: List[Int] = [2 * e + 1]
        gathered = made.plus(gathered, made.times(speed, made.constant(1, 2 * gates, speed_at)))
        gathered = made.plus(gathered, made.times(size, made.constant(1, 2 * gates, size_at)))
    made.r.answer = made.node(_RESHAPE_N, [gathered], [0, 2 * gates])
    made.r.answer_dims = [2 * gates]
    return UmRecord(made.r.words(), made.floats.copy(), made.params.copy(), ProgramLiterals(), record.what.copy())
