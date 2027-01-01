# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A CALL OF precision_plan AND OF hold_formats ADMITS, in the request of differentiate/differentiate_entry.mojo (its operations 9 and 10), AND THE CHOICE:

  addresses  0 values, 1 slopes (float32, where a session has them), 2 shapes (int32, (T, 2)), 3 the formats (int32, (T,); hold_formats)
  ints       those arrays' ranks, extents and dtypes as there; 56 f's handle, 0 for none
  floats     0 the budget

WITH f, a saved program, `values` is the point its inputs hold, and slopes and shapes are not given: the tensors are the program's own
(differentiate/program_nodes.mojo), and the plan answers their shapes and their kinds; hold_formats answers the program's answer with each held so.

THE BOUND of a number x in a format, which the table sums (derived in docs/families/differentiate.md "The bound of a plan"): at the scale 2^s and with p
fraction bits, half the spacing there, 2^(max(floor(log2 |x|) - s, least) - p - 1 + s), or x's distance to the format's largest number where that is more.

THE ORDER OF THE ARGUMENTS, (values, budget, slopes, shapes) and (values, formats, shapes): what every call gives stands before what a call with f leaves out.
No language with positional arguments can have a required one behind an optional one (tools/ops/gen_function_schema.py refuses it).

THE CHOICE, over the table differentiate/precision_body.mojo makes: every tensor begins as FP32, error 0. Then, as long as one fits the budget, the change of
one tensor's format that saves the most bytes for the error it adds is made (one that adds none before every other, the greater saving first); of equals the
first tensor's, then the first format's. A greedy answer to a knapsack problem, not always the smallest; the same one everywhere, for the table's words are.

Host code, once a call; no state."""
from std.memory import bitcast
from core.device_lent import LentAnswers
from core.device_write import on_device
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_floats, f5_lent, f5_mint, f5_shape_text, f5_words32
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_store import ResultArray
from differentiate.admit import I_DTYPE, I_F, dq_shape
from differentiate.call import DqArray
from differentiate.precision_body import PC_FORMATS, PF_BF16, PF_FP16, PF_FP32, PF_FP4, PF_FP8, PF_INT4, PF_INT8, PF_MXFP4, PF_MXFP8
from differentiate.precision_run import PcCall, pc_run_device, pc_run_host
from differentiate.program_nodes import NodesThere, ProgramNodes, nodes_host, nodes_of
from optimize.fn_shared import opt_objective_record

comptime _A_VALUES = 0
comptime _A_SLOPES = 1
comptime _A_SHAPES = 2
comptime _A_KEPT = 3
#: a pass of the choice reads every tensor, and there are at most 8 a tensor
comptime _MOST_TENSORS = 1024
comptime _MOST_NUMBERS = 100000000
#: the words of a program's sweeps, one a value of its answer
comptime _MOST_SWEPT = 1 << 30


def _bytes(f: Int, rows: Int, cols: Int) -> Int:
    """A matrix packed in the format, each row from a byte on, and its scales (tools/ops/format_record.py `packed_bytes`)."""
    if f == PF_FP32:
        return 4 * rows * cols
    if f == PF_BF16:
        return 2 * rows * cols
    if f == PF_FP16:
        return 2 * rows * cols + 1
    if f == PF_FP8:
        return rows * cols + 1
    if f == PF_MXFP8:
        return rows * cols + rows * ((cols + 31) // 32)
    if f == PF_INT8:
        return rows * cols + 4 * rows
    var codes = rows * ((cols + 1) // 2)
    if f == PF_FP4:
        return codes + 1
    return codes + (rows * ((cols + 31) // 32) if f == PF_MXFP4 else 4 * rows)


def _array(a: F5IntPtr, q: F5IntPtr, k: Int, name: String, where: String) raises -> DqArray:
    if a[unsafe_offset=k] == 0:
        raise Error("TypeError: " + where + ": " + name + " is required")
    return DqArray(a[unsafe_offset=k], f5_count(dq_shape(q, k)), 1 if on_device(q[unsafe_offset=I_DTYPE + k]) else 0)


def _shapes(a: F5IntPtr, q: F5IntPtr, count: Int, where: String, mut rows: List[Int], mut cols: List[Int]) raises:
    """The tensors' extents, whose numbers are all of `count`."""
    if a[unsafe_offset=_A_SHAPES] == 0:
        raise Error("TypeError: " + where + ": shapes is required")
    var shape = dq_shape(q, _A_SHAPES)
    if len(shape) != 2 or shape[1] != 2 or shape[0] < 1 or shape[0] > _MOST_TENSORS:
        raise Error("ValueError: " + where + ": shapes has a row a tensor, its rows and its columns, for 1 to " + String(_MOST_TENSORS)
                    + " tensors; got the shape " + f5_shape_text(shape))
    var given = f5_lent[DType.int32](a[unsafe_offset=_A_SHAPES], 2 * shape[0])
    var total = 0
    for t in range(shape[0]):  # driver-loop: over the tensors, once a call
        var r = Int(given[2 * t])
        var c = Int(given[2 * t + 1])
        if r < 1 or c < 1 or r > _MOST_NUMBERS or c > _MOST_NUMBERS // r:
            raise Error("ValueError: " + where + ": tensor " + String(t) + " has the shape (" + String(r) + ", " + String(c)
                        + "); each has at least one row and one column, and at most " + String(_MOST_NUMBERS) + " numbers")
        rows.append(r)
        cols.append(c)
        total += r * c
    if total != count or total > _MOST_NUMBERS:
        raise Error("ValueError: " + where + ": values holds " + String(count) + " numbers, and the tensors of shapes " + String(total) + ", at most "
                    + String(_MOST_NUMBERS))


def _run(call: PcCall) raises -> List[UInt64]:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return pc_run_host(call)
    else:
        return pc_run_device(call)


def _chosen(table: List[Float64], rows: List[Int], cols: List[Int], budget: Float64, mut total: Float64) -> List[Int]:
    """Each tensor's format (module note THE CHOICE)."""
    var tensors = len(rows)
    var kept = List[Int](length=tensors, fill=PF_FP32)
    var bytes = List[Int](capacity=tensors * PC_FORMATS)
    for t in range(tensors):  # driver-loop: over the tensors
        for f in range(PC_FORMATS):  # small-loop(the formats)
            bytes.append(_bytes(f, rows[t], cols[t]))
    var behind = List[Float64](length=tensors + 1, fill=0.0)  # (its last word stays 0; the others are written again at every change)
    while True:  # driver-loop: over the changes of a format: each makes a tensor smaller
        var best_t = -1
        var best_f = -1
        var best_saved = 0
        var best_added = 0.0
        var best_total = 0.0
        # (each total is made of the tensors' own errors again, those before t, t's and those behind it: no rounding gathers over the changes)
        for back in range(tensors):  # driver-loop: over the tensors
            var t = tensors - 1 - back
            behind[t] = behind[t + 1] + table[t * PC_FORMATS + kept[t]]
        var before = 0.0
        for t in range(tensors):  # driver-loop: over the tensors
            var now = t * PC_FORMATS + kept[t]
            for f in range(PC_FORMATS):  # small-loop(the formats)
                var saved = bytes[now] - bytes[t * PC_FORMATS + f]
                if saved <= 0:
                    continue
                var added = max(table[t * PC_FORMATS + f] - table[now], 0.0)
                var whole = before + table[t * PC_FORMATS + f] + behind[t + 1]
                if not (whole <= budget):
                    continue
                var left = Float64(saved) * best_added
                var right = Float64(best_saved) * added
                if best_t < 0 or left > right or (left == right and added == best_added and saved > best_saved):
                    best_t = t
                    best_f = f
                    best_saved = saved
                    best_added = added
                    best_total = whole
            before += table[now]
        if best_t < 0:
            return kept^
        kept[best_t] = best_f
        total = best_total


def _program(a: F5IntPtr, q: F5IntPtr, x: DqArray, where: String) raises -> ProgramNodes:
    """The tensors of f at the point x."""
    if a[unsafe_offset=_A_SHAPES] != 0 or a[unsafe_offset=_A_SLOPES] != 0:
        raise Error("ValueError: " + where + ": with f the tensors are the program's own: give values, the numbers of its inputs, and not slopes or shapes")
    var nodes = nodes_of(opt_objective_record(q[unsafe_offset=I_F], where, String("f must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program")))
    if x.words != nodes.point:
        raise Error("ValueError: " + where + ": the program of f takes " + String(nodes.point) + " numbers; values holds " + String(x.words))
    if len(nodes.rows) > _MOST_TENSORS or nodes.slots > _MOST_SWEPT // (2 * max(nodes.values, 1)):
        raise Error("ValueError: " + where + ": the program of f has " + String(len(nodes.rows)) + " tensors of " + String(nodes.numbers)
                    + " numbers and " + String(nodes.values) + " values; at most " + String(_MOST_TENSORS)
                    + " tensors are served, and their numbers times the values at most " + String(_MOST_SWEPT // 2))
    return nodes^


def _swept(nodes: ProgramNodes, x: DqArray) raises -> List[UInt64]:
    """The plan's table of a program's tensors."""
    var kept = List[Int]()
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var values = List[Float32]()
        var slopes = List[Float32]()
        nodes_host(nodes, kept, x, values, slopes, 0)
        var table = pc_run_host(PcCall(nodes.rows, nodes.cols, kept, DqArray(Int(values.unsafe_ptr()), nodes.numbers, 0),
                                       DqArray(Int(slopes.unsafe_ptr()), nodes.numbers, 0)))
        _ = len(values)  # read through their addresses above
        _ = len(slopes)
        return table^
    else:
        var there = NodesThere(nodes, kept, x, 0, False)
        var table = pc_run_device(PcCall(nodes.rows, nodes.cols, kept, DqArray(Int(there.values.unsafe_ptr()), nodes.numbers, 1),
                                         DqArray(Int(there.slopes.unsafe_ptr()), nodes.numbers, 1)))
        _ = there^
        return table^


def precision_plan_answer(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """precision_plan(values, budget, slopes, shapes, f)."""
    var where = String("mojolearn.differentiate.precision_plan")
    var values = _array(a, q, _A_VALUES, String("values"), where)
    var budget = f[unsafe_offset=0]
    if not (budget >= 0.0):
        raise Error("ValueError: " + where + ": budget must be a number of at least 0")
    var rows = List[Int]()
    var cols = List[Int]()
    var kinds = List[Int]()
    var words: List[UInt64]
    if q[unsafe_offset=I_F] != 0:
        var nodes = _program(a, q, values, where)
        words = _swept(nodes, values)
        rows = nodes.rows.copy()
        cols = nodes.cols.copy()
        kinds = nodes.kinds.copy()
    else:
        var slopes = _array(a, q, _A_SLOPES, String("slopes"), where)
        if slopes.words != values.words:
            raise Error("ValueError: " + where + ": slopes holds a number for each of values, " + String(values.words) + ", got "
                        + String(slopes.words))
        _shapes(a, q, values.words, where, rows, cols)
        words = _run(PcCall(rows, cols, List[Int](), values, slopes))
    var table = List[Float64](capacity=len(words))
    for k in range(len(words)):  # driver-loop: over the plan's table
        var error = bitcast[DType.float64](words[k])
        if error != error:
            raise Error("ValueError: " + where + ": values and slopes must not contain infs or NaNs")
        table.append(error)
    var total = 0.0
    var kept = _chosen(table, rows, cols, budget, total)
    var tensors = len(rows)
    var formats = f5_field(String("formats"), MEMBER_I32, [tensors], False)
    var errors = f5_field(String("errors"), MEMBER_F64, [tensors, PC_FORMATS], False)
    var sizes = f5_field(String("sizes"), MEMBER_I64, [tensors, PC_FORMATS], False)
    var one = List[Int]()
    var error = f5_field(String("error"), MEMBER_F64, one, False)
    var formats_to = f5_words32(f5_addr(formats))
    var errors_to = f5_floats(f5_addr(errors))
    var sizes_to = F5IntPtr(unsafe_from_address=f5_addr(sizes))  # (Int is 64 bits wide on every host)
    for t in range(tensors):  # PACK: the tensors
        formats_to[unsafe_offset=t] = Int32(kept[t])
        for k in range(PC_FORMATS):  # PACK: the formats
            errors_to[unsafe_offset=t * PC_FORMATS + k] = table[t * PC_FORMATS + k]
            sizes_to[unsafe_offset=t * PC_FORMATS + k] = _bytes(k, rows[t], cols[t])
    f5_floats(f5_addr(error))[unsafe_offset=0] = total
    var fields = List[ResultArray]()
    fields.append(formats^)
    fields.append(error^)
    fields.append(errors^)
    fields.append(sizes^)
    if len(kinds) > 0:
        var shapes = f5_field(String("shapes"), MEMBER_I32, [tensors, 2], False)
        var said = f5_field(String("kinds"), MEMBER_I32, [tensors], False)
        var shapes_to = f5_words32(f5_addr(shapes))
        var said_to = f5_words32(f5_addr(said))
        for t in range(tensors):  # PACK: the tensors
            shapes_to[unsafe_offset=2 * t] = Int32(rows[t])
            shapes_to[unsafe_offset=2 * t + 1] = Int32(cols[t])
            said_to[unsafe_offset=t] = Int32(kinds[t])
        fields.append(shapes^)
        fields.append(said^)
    f5_mint(fields^, result)


def _formats(a: F5IntPtr, q: F5IntPtr, tensors: Int, where: String) raises -> List[Int]:
    if a[unsafe_offset=_A_KEPT] == 0 or f5_count(dq_shape(q, _A_KEPT)) != tensors:
        raise Error("ValueError: " + where + ": formats holds a number a tensor, " + String(tensors))
    var given = f5_lent[DType.int32](a[unsafe_offset=_A_KEPT], tensors)
    var kept = List[Int]()
    for t in range(tensors):  # driver-loop: over the tensors
        if given[t] < 0 or given[t] >= Int32(PC_FORMATS):
            raise Error("ValueError: " + where + ": formats holds the codes 0 to " + String(PC_FORMATS - 1) + " of precision_plan, got " + String(given[t]))
        kept.append(Int(given[t]))
    return kept^


def _hold_program(a: F5IntPtr, q: F5IntPtr, x: DqArray, where: String, result: Int) raises:
    """hold_formats of a program: its answer with every tensor in its format."""
    var nodes = _program(a, q, x, where)
    var kept = _formats(a, q, len(nodes.rows), where)
    var fields = List[ResultArray]()
    var there = LentAnswers(x.lent != 0)
    var held = 0
    if there.there:
        held = there.make(String("held"), MEMBER_F32, [nodes.values], 4 * nodes.values, 0)
    else:
        fields.append(f5_field(String("held"), MEMBER_F32, [nodes.values], False))
        held = f5_addr(fields[0])
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var values = List[Float32]()
        var slopes = List[Float32]()
        nodes_host(nodes, kept, x, values, slopes, held)
    else:
        var ran = NodesThere(nodes, kept, x, held, there.there)
        _ = ran^
    there.give_into(fields)
    f5_mint(fields^, result)


def hold_formats_answer(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """hold_formats(values, formats, shapes, f)."""
    var where = String("mojolearn.differentiate.hold_formats")
    var values = _array(a, q, _A_VALUES, String("values"), where)
    if q[unsafe_offset=I_F] != 0:
        _hold_program(a, q, values, where, result)
        return
    var rows = List[Int]()
    var cols = List[Int]()
    _shapes(a, q, values.words, where, rows, cols)
    var kept = _formats(a, q, len(rows), where)
    var call = PcCall(rows, cols, kept, values, DqArray(0, 0, 0))
    var fields = List[ResultArray]()
    var there = LentAnswers(call.there)
    var shape = dq_shape(q, _A_VALUES)
    if there.there:
        call.held = there.make(String("held"), MEMBER_F32, shape, 4 * call.numbers, 0)
    else:
        fields.append(f5_field(String("held"), MEMBER_F32, shape, False))
        call.held = f5_addr(fields[0])
    _ = _run(call)
    there.give_into(fields)
    f5_mint(fields^, result)
