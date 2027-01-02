# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT integrate.forward_sensitivity SAYS OF ITS EVENTS: the time each happened, the state there, and the derivatives of both in the K numbers. The
integration finds the events itself (their program reads the first n values of z: optimize/sensitivity_program.mojo `event_record`), so z at an event is the
state and its derivative at that fixed time; that the time moves too is `event_slopes_record`'s program, evaluated once a row, a thread a row.

THE WORD W is the integration's (optimize/ivp_fn_entry.mojo THE WORD OF A CALL): z, args, the programs' plans and every answer are float32, or float64 in 64 bits.

The rows, one an event that happened, are on the host already: the integration counts them there. CARE: once a call. State: none. Unsafe memory
operations: none but the family's typed views."""
from std.math import ceildiv
from autograd.program_literals import ProgramLiterals
from core.fn_f5_shared import f5_addr, f5_field, f5_floats
from core.host_parallel import host_parallelize
from core.launch_words import launch_tid
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_array import RESULT_NESTING, RESULT_NESTING_COUNTS, RESULT_NESTING_FORMS, ResultArray, ResultNesting
from core.width_words import ugt, uisnan
from optimize.device import _down_words, _opt_ctx, _up_words
from optimize.hybrid_words import HYBRID_TOUCH, HYBRID_TOUCH_WIDE
from optimize.stepper_call import stepper_dtype, stepper_plan, stepper_words
from pkpd.width_steps import WPtr, oint, ofma, om, onum, onumber, oword
from usermodel.eval import um_forward, um_header, um_load_three, um_ref
from usermodel.lower import um_plan_header
from usermodel.words import UH_OUT, UH_OUTN, UH_SLOTS

comptime _TPB = 64


@always_inline
def event_row[W: DType](r: Int, plan: WPtr[W], rows: WPtr[W], wide: Int, args: WPtr[W], slots: Int, ws: WPtr[W], dst: WPtr[W]):
    """Row r, (t, z) of `wide` numbers: the program's answer there."""
    var own = ws.unsafe_offset(r * slots)
    var many = um_header[W](plan, UH_OUTN)
    um_load_three[W](plan, own, rows.unsafe_offset(r * wide), wide, args, 0, args)
    um_forward[W](plan, own)
    var src = um_ref[W](plan, own, um_header[W](plan, UH_OUT))
    for k in range(many):  # the program's values
        dst[unsafe_offset=r * many + k] = src[unsafe_offset=k]


def event_row_kernel[W: DType](plan: WPtr[W], rows: WPtr[W], wide: Int64, args: WPtr[W], slots: Int64, ws: WPtr[W], dst: WPtr[W], count: Int64):
    var r = launch_tid()
    if r >= Int(count):
        return
    event_row[W](r, plan, rows, Int(wide), args, Int(slots), ws, dst)


def plan_at_rows[W: DType](narrow: List[Float32], literals: ProgramLiterals, rows: List[Scalar[W]], wide: Int, args_at: Int, numbers: Int,
                           args_there: Bool) raises -> List[Scalar[W]]:
    """The program's answers at the rows, one behind another. `narrow`: its plan, and `literals` that plan's numbers as they were written
    (usermodel/lower.mojo `um_widen_plan`), which a float64 evaluation reads; args' numbers lie in the word W at `args_at`."""
    var count = len(rows) // wide
    var slots = um_plan_header(narrow, UH_SLOTS)
    var many = um_plan_header(narrow, UH_OUTN)
    # the plan as it is read: the caller's own words in float32 (no copy), in float64 widened once here
    var words = len(narrow)
    var plan = List[Scalar[W]]()
    var plan_from = Int(narrow.unsafe_ptr())
    comptime if W == DType.uint64:
        stepper_plan(plan, narrow, literals)
        plan_from = Int(plan.unsafe_ptr())
    var made = List[Scalar[W]](length=count * many, fill=Scalar[W](0))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var ws = List[Scalar[W]](length=count * slots, fill=Scalar[W](0))
        var plan_at = WPtr[W](unsafe_from_address=plan_from)
        var rows_at = WPtr[W](unsafe_from_address=Int(rows.unsafe_ptr()))
        var own = WPtr[W](unsafe_from_address=args_at if numbers > 0 else Int(rows.unsafe_ptr()))
        var ws_at = WPtr[W](unsafe_from_address=Int(ws.unsafe_ptr()))
        var dst = WPtr[W](unsafe_from_address=Int(made.unsafe_ptr()))

        def row(r: Int) {imm plan_at, imm rows_at, imm own, imm ws_at, imm dst, imm wide, imm slots}:
            event_row[W](r, plan_at, rows_at, wide, own, slots, ws_at, dst)

        host_parallelize(row, count, count * words)
        _ = len(ws)
    else:
        var ctx = _opt_ctx()
        var plan_up = _up_words[W](ctx, plan_from, words)
        var rows_up = _up_words[W](ctx, Int(rows.unsafe_ptr()), len(rows))
        var args_up = _up_words[W](ctx, args_at, numbers, args_there)
        var ws = ctx.enqueue_create_buffer[W](count * slots)
        var dst = ctx.enqueue_create_buffer[W](count * many)
        ctx.enqueue_function[event_row_kernel[W]](
            plan_up.unsafe_ptr(), rows_up.unsafe_ptr(), Int64(wide), args_up.unsafe_ptr(), Int64(slots), ws.unsafe_ptr(), dst.unsafe_ptr(),
            Int64(count), grid_dim=(ceildiv(count, _TPB), 1, 1), block_dim=(_TPB, 1, 1))
        _down_words[W](ctx, dst, count * many, Int(made.unsafe_ptr()))
        _ = plan_up^
        _ = rows_up^
        _ = args_up^
        _ = ws^
        _ = dst^
    _ = len(plan)  # (read through their addresses to here)
    _ = len(narrow)
    _ = len(rows)
    return made^


struct ResetPlans(Movable):
    """What a call whose events reset the state needs beside (lane S5; optimize/hybrid_program.mojo): the program of each event's speed across 0 (empty: no state
    is reset), and f as a program of z, evaluated behind the resets. `timed`: the last event is the scheduled times', which no program finds and no number moves."""
    var on: Bool
    var timed: Bool
    var speeds: List[Float32]
    var speeds_wide: ProgramLiterals  # their numbers as they were written (`plan_at_rows`)
    var rate: List[Float32]
    var rate_wide: ProgramLiterals

    def __init__(out self):
        self.on = False
        self.timed = False
        self.speeds = List[Float32]()
        self.speeds_wide = ProgramLiterals()
        self.rate = List[Float32]()
        self.rate_wide = ProgramLiterals()


@always_inline
def _moves[W: DType, //](speed: Scalar[W], size: Scalar[W]) -> Bool:
    """Whether the event's value has a slope along the solution: more than a part of the sum of its terms, `size`, in the word's own precision
    (optimize/hybrid_words.mojo HYBRID_TOUCH). False for a NaN. In float32 the plain product, which flushes nothing."""
    comptime if W == DType.uint64:
        return ugt(speed, om(onum[W, HYBRID_TOUCH_WIDE](), size))
    else:
        return rebind[Float32](speed) > HYBRID_TOUCH * rebind[Float32](size)


def _crosses[W: DType, //](plans: ResetPlans, rows: List[Scalar[W]], counts: List[Int], gates: Int, stride: Int, args_at: Int, numbers: Int,
                           args_there: Bool, where: String) raises:
    """Refuses an event that reset the state and only touched 0 there: its time has no derivative, and so has nothing behind it. One evaluation a call."""
    var speeds = plan_at_rows[W](plans.speeds, plans.speeds_wide, rows, stride, args_at, numbers, args_there)
    var r = 0
    for e in range(gates):  # small-loop(the events)
        for _ in range(counts[e]):  # driver-loop: over the events that happened
            var time = rows[r * stride]
            var speed = speeds[r * 2 * gates + 2 * e]
            if not uisnan(time) and not _moves(speed, speeds[r * 2 * gates + 2 * e + 1]):
                raise Error("ValueError: " + where + ": event " + String(e) + " has no slope along the solution at the time " + _said(time)
                            + " (its value touches 0 there and does not cross it, to " + ("float64" if W == DType.uint64 else "float32")
                            + "'s precision): the time of such an event has no derivative, and neither has the solution behind its reset")
            r += 1


def _said[W: DType, //](x: Scalar[W]) -> String:
    """A word's number in a message."""
    comptime if W == DType.uint64:
        return String(onumber(x))
    else:
        return String(x)


def event_answers[W: DType](mut fields: List[ResultArray], plan: List[Float32], literals: ProgramLiterals, ne: Int, count: Int, is_batch: Bool, n: Int,
                            columns: Int, args_at: Int, numbers: Int, args_there: Bool, plans: ResetPlans, where: String) raises:
    """solve_ivp's `t_events` and `y_events` of z among `fields`, the second cut to the n states, and behind them `dt_events` and `dy_events`: each a list
    with one array an event. `plan`, `literals`: the program of the derivatives, as `plan_at_rows` takes it. Of a batch of `count` states solve_ivp's arrays are (B, k), as long as the most any
    state has, NaN past a state's own: these derivatives are NaN there too. With resets (`plans`) `y_resets` is cut too, and `dy_resets`, the derivative
    of the state behind an event at the event's moving time, stands behind it: S+ + f+ dt/dp."""
    var gates = ne - 1 if plans.timed else ne  # the events that `plan` answers for
    var at = 0
    while fields[at].name != "t_events.0":  # small-loop(the answer's fields)
        at += 1
    var wide = n * (1 + columns)
    var each = columns * (1 + n)
    # every event's rows, the events one behind another
    var counts = List[Int]()
    var rows = List[Scalar[W]]()
    for e in range(ne):  # small-loop(the events)
        var many = count * max(fields[at + e].cols, 0) if is_batch else fields[at + e].rows
        counts.append(many)
        var times = f5_floats(f5_addr(fields[at + e]))
        var states = stepper_words[W](f5_addr(fields[at + ne + e]))
        for r in range(many):  # driver-loop: over the events that happened
            rows.append(oword[W](times[unsafe_offset=r]))
            rows.extend(Span(unsafe_ptr=states.unsafe_offset(r * wide), length=wide))
    var found = List[Scalar[W]]()
    if len(rows) > 0 and gates > 0:
        if len(plans.speeds) > 0:
            _crosses(plans, rows, counts, gates, 1 + wide, args_at, numbers, args_there, where)
        found = plan_at_rows[W](plan, literals, rows, 1 + wide, args_at, numbers, args_there)
    if is_batch and gates > 0:
        for r in range(len(rows) // (1 + wide)):  # driver-loop: over the events that happened
            var time = rows[r * (1 + wide)]
            if uisnan(time):  # (a place past a state's own)
                for k in range(gates * each):  # PACK: no number
                    found[r * gates * each + k] = time
    # (with resets) z behind each event, and f there
    var behind_rows = List[Scalar[W]]()
    var rates = List[Scalar[W]]()
    if plans.on:
        var r = 0
        for e in range(ne):  # small-loop(the events)
            var states = stepper_words[W](f5_addr(fields[at + 2 * ne + e]))
            for j in range(counts[e]):  # driver-loop: over the events that happened
                behind_rows.append(rows[r * (1 + wide)])
                behind_rows.extend(Span(unsafe_ptr=states.unsafe_offset(j * wide), length=wide))
                r += 1
        if len(behind_rows) > 0:
            rates = plan_at_rows[W](plans.rate, plans.rate_wide, behind_rows, 1 + wide, args_at, numbers, args_there)
    var first = 0
    var times_made = List[ResultArray]()
    var states_made = List[ResultArray]()
    var resets_made = List[ResultArray]()
    for e in range(ne):  # small-loop(the events)
        var many = counts[e]
        var lead = List[Int]()
        if is_batch:
            lead.append(count)
        lead.append(many // count if is_batch else many)
        var y_shape = lead.copy()
        y_shape.append(n)
        var dt_shape = lead.copy()
        dt_shape.append(columns)
        var dy_shape = y_shape.copy()
        dy_shape.append(columns)
        var y = f5_field("y_events." + String(e), stepper_dtype[W](), y_shape, False)
        var dt = f5_field("dt_events." + String(e), stepper_dtype[W](), dt_shape, False)
        var dy = f5_field("dy_events." + String(e), stepper_dtype[W](), dy_shape, False)
        var y_to = stepper_words[W](f5_addr(y))
        var dt_to = stepper_words[W](f5_addr(dt))
        var dy_to = stepper_words[W](f5_addr(dy))
        for r in range(many):  # PACK: the events that happened
            for i in range(n):  # PACK: one's state
                y_to[unsafe_offset=r * n + i] = rows[(first + r) * (1 + wide) + 1 + i]
            if e == gates:  # (a scheduled time: no number moves it, and S there is the derivative)
                for k in range(columns):  # PACK: its time's derivatives
                    dt_to[unsafe_offset=r * columns + k] = oint[W](0)
                for k in range(n * columns):  # PACK: its state's
                    dy_to[unsafe_offset=r * n * columns + k] = rows[(first + r) * (1 + wide) + 1 + n + k]
                continue
            var part = (first + r) * gates * each + e * each
            for k in range(columns):  # PACK: its time's derivatives
                dt_to[unsafe_offset=r * columns + k] = found[part + k]
            for k in range(n * columns):  # PACK: its state's
                dy_to[unsafe_offset=r * n * columns + k] = found[part + columns + k]
        if plans.on:
            var z = f5_field("y_resets." + String(e), stepper_dtype[W](), y_shape, False)
            var dz = f5_field("dy_resets." + String(e), stepper_dtype[W](), dy_shape, False)
            var z_to = stepper_words[W](f5_addr(z))
            var dz_to = stepper_words[W](f5_addr(dz))
            for r in range(many):  # PACK: the events that happened
                var row = (first + r) * (1 + wide) + 1
                var there = not uisnan(behind_rows[row - 1])
                for i in range(n):  # PACK: one's state, and its derivatives
                    z_to[unsafe_offset=r * n + i] = behind_rows[row + i]
                    for k in range(columns):  # PACK: as above
                        var still = behind_rows[row + n + i * columns + k]
                        dz_to[unsafe_offset=(r * n + i) * columns + k] = ofma(
                            rates[(first + r) * n + i], dt_to[unsafe_offset=r * columns + k], still) if there else still
            fields[at + 2 * ne + e] = z^
            resets_made.append(dz^)
        first += many
        fields[at + ne + e] = y^
        times_made.append(dt^)
        states_made.append(dy^)
    var behind = at + 2 * ne
    for e in range(len(resets_made)):  # small-loop(the events)
        fields.insert(behind + ne + e, resets_made[e].copy())
    for e in range(ne):  # small-loop(the events)
        fields.insert(behind + e, times_made[e].copy())
        fields.insert(behind + ne + e, states_made[e].copy())
    # the lists' forms, written again with the two new ones
    var k = 0
    while k < len(fields):  # small-loop(the answer's fields)
        if fields[k].name == RESULT_NESTING or fields[k].name == RESULT_NESTING_FORMS or fields[k].name == RESULT_NESTING_COUNTS:
            _ = fields.pop(k)
        else:
            k += 1
    var nesting = ResultNesting()
    nesting.as_list("t_events", ne)
    nesting.as_list("y_events", ne)
    nesting.as_list("dt_events", ne)
    nesting.as_list("dy_events", ne)
    if plans.on:
        nesting.as_list("y_resets", ne)
        nesting.as_list("dy_resets", ne)
    var nested = nesting.fields()
    for j in range(len(nested)):  # small-loop(the three nesting fields)
        fields.append(nested[j].copy())
