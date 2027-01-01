# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT integrate.forward_sensitivity SAYS OF ITS EVENTS: the time each happened, the state there, and the derivatives of both in the K numbers. The
integration finds the events itself (their program reads the first n values of z: optimize/sensitivity_program.mojo `event_record`), so z at an event is the
state and its derivative at that fixed time; that the time moves too is `event_slopes_record`'s program, evaluated once a row, a thread a row.

The rows, one an event that happened, are on the host already: the integration counts them there. CARE: once a call. State: none. Unsafe memory
operations: none but the family's typed views."""
from std.math import ceildiv
from core.fn_f5_shared import f5_addr, f5_field, f5_floats, f5_singles
from core.host_parallel import host_parallelize
from core.launch_words import launch_tid
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_array import RESULT_NESTING, RESULT_NESTING_COUNTS, RESULT_NESTING_FORMS, ResultArray, ResultNesting
from optimize.device import _download, _opt_ctx, _up
from optimize.linalg_body import PF
from usermodel.eval import um_forward, um_header, um_load_three, um_ref
from usermodel.lower import um_plan_header
from usermodel.words import UH_OUT, UH_OUTN, UH_SLOTS

comptime _TPB = 64


@always_inline
def event_row(r: Int, plan: PF, rows: PF, wide: Int, args: PF, slots: Int, ws: PF, dst: PF):
    """Row r, (t, z) of `wide` numbers: the program's answer there."""
    var own = ws.unsafe_offset(r * slots)
    var many = um_header(plan, UH_OUTN)
    um_load_three(plan, own, rows.unsafe_offset(r * wide), wide, args, 0, args)
    um_forward(plan, own)
    var src = um_ref(plan, own, um_header(plan, UH_OUT))
    for k in range(many):  # the program's values
        dst[unsafe_offset=r * many + k] = src[unsafe_offset=k]


def event_row_kernel(plan: PF, rows: PF, wide: Int64, args: PF, slots: Int64, ws: PF, dst: PF, count: Int64):
    var r = launch_tid()
    if r >= Int(count):
        return
    event_row(r, plan, rows, Int(wide), args, Int(slots), ws, dst)


def plan_at_rows(plan: List[Float32], rows: List[Float32], wide: Int, args_at: Int, numbers: Int, args_there: Bool) raises -> List[Float32]:
    """The program's answers at the rows, one behind another."""
    var count = len(rows) // wide
    var slots = um_plan_header(plan, UH_SLOTS)
    var many = um_plan_header(plan, UH_OUTN)
    var made = List[Float32](length=count * many, fill=Float32(0))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var ws = List[Float32](length=count * slots, fill=Float32(0))
        var plan_at = PF(unsafe_from_address=Int(plan.unsafe_ptr()))
        var rows_at = PF(unsafe_from_address=Int(rows.unsafe_ptr()))
        var own = PF(unsafe_from_address=args_at if numbers > 0 else Int(rows.unsafe_ptr()))
        var ws_at = PF(unsafe_from_address=Int(ws.unsafe_ptr()))
        var dst = PF(unsafe_from_address=Int(made.unsafe_ptr()))

        def row(r: Int) {imm plan_at, imm rows_at, imm own, imm ws_at, imm dst, imm wide, imm slots}:
            event_row(r, plan_at, rows_at, wide, own, slots, ws_at, dst)

        host_parallelize(row, count, count * len(plan))
        _ = len(ws)
    else:
        var ctx = _opt_ctx()
        var plan_up = _up(ctx, Int(plan.unsafe_ptr()), len(plan))
        var rows_up = _up(ctx, Int(rows.unsafe_ptr()), len(rows))
        var args_up = _up(ctx, args_at, numbers, args_there)
        var ws = ctx.enqueue_create_buffer[DType.float32](count * slots)
        var dst = ctx.enqueue_create_buffer[DType.float32](count * many)
        ctx.enqueue_function[event_row_kernel](
            plan_up.unsafe_ptr(), rows_up.unsafe_ptr(), Int64(wide), args_up.unsafe_ptr(), Int64(slots), ws.unsafe_ptr(), dst.unsafe_ptr(),
            Int64(count), grid_dim=(ceildiv(count, _TPB), 1, 1), block_dim=(_TPB, 1, 1))
        _download(ctx, dst, count * many, Int(made.unsafe_ptr()))
        _ = plan_up^
        _ = rows_up^
        _ = args_up^
        _ = ws^
        _ = dst^
    _ = len(plan)
    _ = len(rows)
    return made^


def event_answers(mut fields: List[ResultArray], plan: List[Float32], ne: Int, count: Int, is_batch: Bool, n: Int, columns: Int, args_at: Int,
                  numbers: Int, args_there: Bool) raises:
    """solve_ivp's `t_events` and `y_events` of z among `fields`, the second cut to the n states, and behind them `dt_events` and `dy_events`: each a list
    with one array an event. `plan`: the program of the derivatives. Of a batch of `count` states solve_ivp's arrays are (B, k), as long as the most any
    state has, NaN past a state's own: these derivatives are NaN there too."""
    var at = 0
    while fields[at].name != "t_events.0":  # small-loop(the answer's fields)
        at += 1
    var wide = n * (1 + columns)
    var each = columns * (1 + n)
    # every event's rows, the events one behind another
    var counts = List[Int]()
    var rows = List[Float32]()
    for e in range(ne):  # small-loop(the events)
        var many = count * max(fields[at + e].cols, 0) if is_batch else fields[at + e].rows
        counts.append(many)
        var times = f5_floats(f5_addr(fields[at + e]))
        var states = f5_singles(f5_addr(fields[at + ne + e]))
        for r in range(many):  # driver-loop: over the events that happened
            rows.append(Float32(times[unsafe_offset=r]))
            rows.extend(Span(unsafe_ptr=states.unsafe_offset(r * wide), length=wide))
    var found = List[Float32]()
    if len(rows) > 0:
        found = plan_at_rows(plan, rows, 1 + wide, args_at, numbers, args_there)
    if is_batch:
        for r in range(len(rows) // (1 + wide)):  # driver-loop: over the events that happened
            var time = rows[r * (1 + wide)]
            if time != time:  # (a place past a state's own)
                for k in range(ne * each):  # PACK: no number
                    found[r * ne * each + k] = time
    var first = 0
    var times_made = List[ResultArray]()
    var states_made = List[ResultArray]()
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
        var y = f5_field("y_events." + String(e), MEMBER_F32, y_shape, False)
        var dt = f5_field("dt_events." + String(e), MEMBER_F32, dt_shape, False)
        var dy = f5_field("dy_events." + String(e), MEMBER_F32, dy_shape, False)
        var y_to = f5_singles(f5_addr(y))
        var dt_to = f5_singles(f5_addr(dt))
        var dy_to = f5_singles(f5_addr(dy))
        for r in range(many):  # PACK: the events that happened
            for i in range(n):  # PACK: one's state
                y_to[unsafe_offset=r * n + i] = rows[(first + r) * (1 + wide) + 1 + i]
            var part = (first + r) * ne * each + e * each
            for k in range(columns):  # PACK: its time's derivatives
                dt_to[unsafe_offset=r * columns + k] = found[part + k]
            for k in range(n * columns):  # PACK: its state's
                dy_to[unsafe_offset=r * n * columns + k] = found[part + columns + k]
        first += many
        fields[at + ne + e] = y^
        times_made.append(dt^)
        states_made.append(dy^)
    var behind = at + 2 * ne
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
    var nested = nesting.fields()
    for j in range(len(nested)):  # small-loop(the three nesting fields)
        fields.append(nested[j].copy())
