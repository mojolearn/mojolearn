# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN IDENTIFIED MODEL IN TIME. A continuous one is a saved program (sindy/program.mojo) given to integrate.solve_ivp, called by its name through
the C interface as a caller calls it (core/verify_c.mojo), so the solvers stay in their own library and an edit of one rebuilds nothing here; its
start and its coefficients are lent where they lie. A discrete-time one is one launch of sindy/cells.mojo SC_MAP.

CONTROLS. One row held through the whole time is a number of the program. A row a time is taken as linear between two times, so the integration
goes from one time to the next: a call of the solver an interval, whose program has the value, the slope and the time it begins.

Once a public call. The objective made and every answer are freed on every way out. State: none."""
from core.device_array_rule import device_lend_record, device_lend_word
from core.device_lent import lent_home
from core.fn_f5_shared import f5_lent
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT
from core.result_store import result_at, result_field
from core.verify_c import (
    VERIFY_C_VALUE_TREE, verify_c_free, verify_c_function_call, verify_c_function_find, verify_c_new, verify_c_result_free,
)
from sindy.library import SindyLibrary, SindyTable
from sindy.program import CONTROL_HELD, CONTROL_LINEAR, CONTROL_NONE, model_record
from sindy.words import SC_MAP, SC_TURN
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from usermodel.lower import UmRecord

#: core/member_param_tree.mojo's node kinds
comptime _TREE_LIST = 20
comptime _TREE_TUPLE = 21


def _record_value(record: UmRecord) -> SchemaValue:
    """A program's record as the value of a UserObjective: the tuple (ints, floats, parameters), its nodes in order."""
    var v = SchemaValue(VERIFY_C_VALUE_TREE, 0.0, String(""))
    v.exact.append(Int64(_TREE_TUPLE | (3 << 8)))
    v.exact.append(Int64(0))
    v.numbers.append(0.0)
    v.exact.append(Int64(_TREE_LIST | (len(record.ints) << 8)))
    v.exact.append(Int64(0))
    v.numbers.append(0.0)
    for k in range(len(record.ints)):  # driver-loop: over a small program's words
        v.exact.append(Int64(SCHEMA_VALUE_INT))
        v.exact.append(record.ints[k])
        v.numbers.append(Float64(Int(record.ints[k])))
    for part in range(2):  # small-loop(the floats, the parameters)
        var values = record.floats.copy() if part == 0 else record.params.copy()
        v.exact.append(Int64(_TREE_LIST | (len(values) << 8)))
        v.exact.append(Int64(0))
        v.numbers.append(0.0)
        for k in range(len(values)):  # driver-loop: over a small program's numbers
            v.exact.append(Int64(SCHEMA_VALUE_FLOAT))
            v.exact.append(Int64(0))
            v.numbers.append(Float64(values[k]))
    v.texts = List[String](length=len(v.numbers), fill=String(""))
    return v^


struct _Solver(Movable):
    """integrate.solve_ivp over one program: the function, the objective's state, and the settings that stay."""

    var function: Int
    var family: Int
    var state: Int
    #: the settings of every call, by name
    var names: List[String]
    var settings: List[SchemaValue]

    def __init__(out self, record: UmRecord, var method: String, rtol: Float64, atol: Float64) raises:
        self.function = verify_c_function_find(String("integrate.solve_ivp"))
        var keys: List[String] = [String("program")]
        var values = List[SchemaValue]()
        values.append(_record_value(record))
        var family = 0
        self.state = verify_c_new(String("UserObjective"), keys, values, family)
        self.family = family
        self.names = [String("fun"), String("method"), String("rtol"), String("atol")]
        self.settings = List[SchemaValue]()
        self.settings.append(SchemaValue(SCHEMA_VALUE_ESTIMATOR, 0.0, Int64(self.state), String("")))
        self.settings.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, method^))
        self.settings.append(SchemaValue(SCHEMA_VALUE_FLOAT, rtol, String("")))
        self.settings.append(SchemaValue(SCHEMA_VALUE_FLOAT, atol, String("")))

    def free(self) raises:
        verify_c_free(self.family, self.state)

    def solve(self, span: List[Float64], times: List[Float64], y0: Int, y0_there: Bool, states: Int, args: Int, args_there: Bool,
              count: Int) raises -> Int:
        """The RESULT over `span` at `times`: y0 of `states` numbers, args of `count`, float32, each on the host or on the device."""
        var names: List[String] = [String("t_span"), String("y0"), String("t_eval")]
        var y0_record = device_lend_record(y0, MEMBER_F32, [states])
        var args_record = device_lend_record(args, MEMBER_F32, [count])
        var datas: List[Int] = [Int(span.unsafe_ptr()), Int(y0_record.unsafe_ptr()) if y0_there else y0, Int(times.unsafe_ptr())]
        var ranks: List[Int64] = [Int64(1), Int64(1), Int64(1)]
        var extents: List[Int64] = [Int64(2), Int64(states), Int64(len(times)), Int64(count)]
        var at = Int(extents.unsafe_ptr())
        var shapes: List[Int] = [at, at + 8, at + 16]
        var there = Int64(device_lend_word(MEMBER_F32))
        var dtypes: List[Int64] = [Int64(MEMBER_F64), there if y0_there else Int64(MEMBER_F32), Int64(MEMBER_F64)]
        if count > 0:
            names.append(String("args"))
            datas.append(Int(args_record.unsafe_ptr()) if args_there else args)
            ranks.append(Int64(1))
            shapes.append(at + 24)
            dtypes.append(there if args_there else Int64(MEMBER_F32))
        var handle = verify_c_function_call(self.function, self.names, self.settings, names, datas, ranks, shapes, dtypes, 0, 0)
        _ = len(extents)  # read through their addresses during the call
        _ = len(y0_record)
        _ = len(args_record)
        _ = len(span)
        _ = len(times)
        return handle


def _reached(handle: Int, states: Int, times: Int) raises -> Bool:
    """Whether the solution came to every time."""
    var kept = result_at(handle)
    ref y = kept[].arrays[result_field(kept, String("y"))]
    return y.count() == states * times


def _stopped(where: String) -> Error:
    return Error("ValueError: " + where + ": the integration stopped before the last time of t: the identified model grows without bound or is "
                 + "stiff there; fit it again with another threshold, or simulate a shorter time")


def simulated[C: WordColumn](lib: SindyLibrary, table: SindyTable, coef: Int, coef_there: Bool, x0: Int, x0_there: Bool, times: List[Float64],
                              u: Int, controls: Int, u_rows: Int, method: String, rtol: Float64, atol: Float64, dst: Int, there: Bool,
                              where: String) raises:
    """The states at `times`, (times, states) float32 at `dst`, of a continuous model. `u`: the controls on the host, one row or a row a
    time."""
    var d = lib.states
    var m = len(times)
    var p = table.features
    if u_rows <= 1:
        var record = model_record(lib, List[Float32](), d, CONTROL_HELD if controls > 0 else CONTROL_NONE)
        var solver = _Solver(record, method.copy(), rtol, atol)
        var handle = 0
        var args = List[Float32]()
        try:
            var span: List[Float64] = [times[0], times[m - 1]]
            if controls > 0:  # (the controls stand before the coefficients in the program's inputs, so the two are one line)
                args = f5_lent[DType.float32](u, controls)
                args.extend(lent_home(coef, d * p) if coef_there else f5_lent[DType.float32](coef, d * p))
                handle = solver.solve(span, times, x0, x0_there, d, Int(args.unsafe_ptr()), False, len(args))
            else:
                handle = solver.solve(span, times, x0, x0_there, d, coef, coef_there, d * p)
            if not _reached(handle, d, m):
                raise _stopped(where)
            var kept = result_at(handle)
            ref y = kept[].arrays[result_field(kept, String("y"))]
            var on = y.on_device()
            var c = C(1 + 2 * d * m, 0)
            c.load(1, y.device_word(0) if on else Int(y.data.unsafe_ptr()), d * m, False, on)
            c.run[SC_TURN](d * m, 0, 0, 4, QuadArgs(1, 1 + d * m, d, m))
            c.give(1 + d * m, d * m, dst, False, there)
            c.finish()
        except problem:
            verify_c_result_free(handle)
            solver.free()
            raise problem^
        _ = len(args)
        verify_c_result_free(handle)
        solver.free()
        return
    var record = model_record(lib, List[Float32](), d, CONTROL_LINEAR)
    var given = f5_lent[DType.float32](u, controls * m)
    var numbers = lent_home(coef, d * p) if coef_there else f5_lent[DType.float32](coef, d * p)
    var y = lent_home(x0, d) if x0_there else f5_lent[DType.float32](x0, d)
    var states = y.copy()  # every row
    var solver = _Solver(record, method.copy(), rtol, atol)
    var handle = 0
    # the program's args: an interval's controls, their slopes and its time, and behind them the coefficients, which stay
    var args = List[Float32](length=2 * controls + 1, fill=Float32(0))
    args.extend(Span(numbers))
    try:
        for s in range(m - 1):  # driver-loop: over the intervals between two controls (each begins where the last one ended)
            for j in range(controls):  # small-loop(the controls)
                args[j] = given[s * controls + j]
            for j in range(controls):  # small-loop(their slopes)
                args[controls + j] = Float32((Float64(given[(s + 1) * controls + j]) - Float64(given[s * controls + j])) / (times[s + 1] - times[s]))
            args[2 * controls] = Float32(times[s])
            var span: List[Float64] = [times[s], times[s + 1]]
            var asked: List[Float64] = [times[s + 1]]
            handle = solver.solve(span, asked, Int(y.unsafe_ptr()), False, d, Int(args.unsafe_ptr()), False, len(args))
            _ = len(args)
            if not _reached(handle, d, 1):
                raise _stopped(where)
            var kept = result_at(handle)
            y = f5_lent[DType.float32](Int(kept[].arrays[result_field(kept, String("y"))].data.unsafe_ptr()), d)
            verify_c_result_free(handle)
            handle = 0
            states.extend(Span(y))
    except problem:
        verify_c_result_free(handle)
        solver.free()
        raise problem^
    solver.free()
    var c = C(1 + d * m, 0)
    c.load(1, Int(states.unsafe_ptr()), d * m, False, False)
    c.give(1, d * m, dst, False, there)
    c.finish()
    _ = len(states)


def mapped[C: WordColumn](lib: SindyLibrary, mut table: SindyTable, coef: Int, coef_there: Bool, x0: Int, x0_there: Bool, steps: Int, u: Int,
                           u_there: Bool, dst: Int, there: Bool) raises:
    """The first `steps` states, x0 the first, of a discrete-time model, (steps, states) at `dst`; the controls a row a step, steps - 1 of them."""
    var d = lib.states
    var p = table.features
    var table_at = 1
    var coef_at = table_at + len(table.words)
    var u_at = coef_at + d * p
    var out_at = u_at + max(steps * lib.controls, 1)
    var plans = List[UInt64]()
    swap(plans, table.plans)
    var c = C(out_at + steps * d, 0)
    c.programs(plans^, List[Float32]())
    c.put(table_at, table.words.copy())
    c.load(coef_at, coef, d * p, False, coef_there)
    c.load(out_at, x0, d, False, x0_there)
    if lib.controls > 0:
        c.load(u_at, u, (steps - 1) * lib.controls, False, u_there)
    c.run[SC_MAP](1, lib.inputs() + p + table.outputs + table.slots, 0, steps * (table.work + 2 * d * p),
                  QuadArgs(table_at, coef_at, out_at, steps, d, u_at, lib.controls))
    c.give(out_at, steps * d, dst, False, there)
    c.finish()
