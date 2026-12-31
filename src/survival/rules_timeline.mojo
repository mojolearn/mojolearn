# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""survival.add_covariate_to_timeline AS ITS OWN FORMULA (survival/cox_tv_long.mojo THE SPLIT, THE SUM, THE REPLACEMENT), over
autograd/function_rule_state.mojo; answered by survival/rule_rows_survival.mojo.

Which base row and which change are in force on an interval is decided by the ids and the times; it is asked of the function itself,
with the rows' numbers in the values' place (one call more, of two columns). With b that base row and k that change:

  a column of long_form     its value in row b; with overwrite=False only where b starts at the interval's start, else 0
  start, stop               row b's start, or the change's time and the delay; the next interval's start, or row b's stop
  covariates                the values of change k; with cumulative_sum the sum of the subject's changes up to the interval's start
  a name both share         the change's value where it is the later of the two, else row b's (overwrite=True); the sum of the two that
                            start there (overwrite=False)

WHICH ARGUMENTS MOVE THEM: the split table its long_form, cv_time (its starts and stops) and cv_values. The covariates cv_values, and
long_form where a column of it has their name: the times, and a table beside them, only decide which change is in force, a step
function, and a gradient of the covariates in those is refused, as is one of the intervals' numbers.

REFUSED, in words: a change equal to the subject's change before it, which opens no interval, and any other table whose split the
rows' numbers do not give again: there the smallest move of a value adds or drops an interval. A covariate without a change yet is no
number, and moves with nothing.

CARE: once per node, output and set of shapes; gathers of rows, and, with cumulative_sum alone, a pair table of intervals and changes.
State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_NE
from autograd.function_rule_rows import _column, _row, wants_only
from autograd.function_rule_state import RuleStatement, stated_beside
from autograd.function_rule_steps import _counting, _index

comptime _MOST_VALUES = 67108864


def timeline_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The split table beside the covariates: its ids and starts tell the intervals."""
    if call.output == 1 and call.out_shape.ndim == 2 and call.array("long_form") >= 0:
        var table = call.in_shapes[call.array("long_form")]
        outputs = [0]
        dims = [[call.out_shape.d[0], table.d[table.ndim - 1]]]


def _place(call: RuleCall, name: String, columns: Int) -> Int:
    var at = call.whole(name, -1)
    return at + columns if at < 0 else at


def _cell_column(mut s: RuleStatement, table: Int, at: Int) raises -> Int:
    return s.p.narrow(table, 1, at, 1)


def timeline_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The formula of the output asked for, -1 where these arguments have none here."""
    var table = s.arg(String("long_form"))
    var who = s.arg(String("cv_id"))
    var when = s.arg(String("cv_time"))
    var given = s.arg(String("cv_values"))
    if table < 0 or who < 0 or when < 0 or given < 0 or s.p.rank(table) != 2 or s.p.rank(given) != 2:
        return -1
    if call.output > 1 or call.out_shape.ndim != 2:
        return -1  # (output 2: the intervals' numbers)
    if not wants_only(s, [String("long_form"), String("cv_time"), String("cv_values")]):
        return -1
    var n = s.p.dim(table, 0)
    var c = s.p.dim(table, 1)
    var m = s.p.dim(given, 0)
    var q = s.p.dim(given, 1)
    var r = call.out_shape.d[0]
    var at_id = _place(call, String("id_col"), c)
    var at_start = _place(call, String("start_col"), c)
    var at_stop = _place(call, String("stop_col"), c)
    var at_event = _place(call, String("event_col"), c)
    if min(min(at_id, at_start), min(at_stop, at_event)) < 0 or max(max(at_id, at_start), max(at_stop, at_event)) >= c:
        return -1
    if m < 1 or q < 1 or n >= 16777216 or m >= 16777216:
        return -1
    var delay = call.real("delay", 0.0)
    var running = call.truth("cumulative_sum", False)
    var adds = not call.truth("overwrite", True)
    var split = s.p.reshape(s.answer if call.output == 0 else s.others[0], [r, c])
    # THE ROWS IN FORCE: the function's own answer for the rows' numbers. A change that holds a missing value keeps it (it is
    # dropped there too)
    var number = s.p.reshape(_counting(s.p, n), [n, 1])
    var parts: List[Int] = [_cell_column(s, table, at_id), _cell_column(s, table, at_start), _cell_column(s, table, at_stop),
                            _cell_column(s, table, at_event), number]
    var numbered = s.p.join(parts, 1)
    var nothing = s.p.scale(s.p.sum(given, [1]), Float32(0))
    var changed = s.p.add(s.p.reshape(_counting(s.p, m), [m, 1]), nothing)
    var words = String("\"long_form\": {\"@input\": 0}, \"cv_id\": {\"@input\": 1}, \"cv_time\": {\"@input\": 2}, ") + (
        "\"cv_values\": {\"@input\": 3}, \"id_col\": 0, \"start_col\": 1, \"stop_col\": 2, \"event_col\": 3, \"delay\": ") + String(delay)
    var asked = s.p.call(call.name, [s.hold(numbered), s.hold(who), s.hold(when), s.hold(changed)], words, [r, 5])
    var base_row = s.hold(s.p.line(_cell_column(s, asked, 4)))
    var in_force = s.hold(s.p.line(s.p.output(asked, 1, [r, 1])))
    var none = s.p.full([1], Float32(0))
    var has = s.hold(s.p.compare(RULE_EQ, in_force, in_force))  # (no change yet: no number, which equals nothing)
    var change_row = s.hold(s.p.pick(has, in_force, none))
    var there = _column(s, has)  # (r, 1)
    # what they hold
    var of_base = _index(s.p, table, [base_row], [r])  # (r, c)
    var of_change = s.p.mul(_index(s.p, given, [change_row], [r]), there)  # (r, q)
    var change_time = s.p.add(_index(s.p, _column(s, when), [change_row], [r]), s.p.full([1, 1], Float32(delay)))
    var base_start = _cell_column(s, of_base, at_start)
    var start = s.hold(_cell_column(s, split, at_start))
    var opens = s.hold(s.p.compare(RULE_EQ, base_start, start))  # row b starts here
    var falls = s.hold(s.p.mul(there, s.p.compare(RULE_EQ, change_time, start)))  # change k falls here
    var later = s.hold(s.formula(String("h*ge(t,b)"), [String("h"), String("t"), String("b")], [there, change_time, base_start]))
    # which column of long_form has the name of each change column: (q, c), 1 at the place
    var columns = _row(s, _counting(s.p, c))
    var names = -1
    var free = List[Int]()
    for k in range(c):  # small-loop(the table's columns, once per binding)
        if k != at_id and k != at_start and k != at_stop and k != at_event:
            free.append(k)
    var cols = s.arg(String("cv_cols"))
    if not running:
        if cols >= 0:
            if s.p.shapes[cols].count() != q:
                return -1
            names = s.hold(s.p.compare(RULE_EQ, _column(s, cols), columns))
        elif adds:
            if len(free) < q:
                return -1
            var marks = List[Int]()
            for j in range(q):  # small-loop(the change columns, once per binding)
                marks.append(s.p.compare(RULE_EQ, columns, s.p.full([1, 1], Float32(free[j]))))
            names = s.hold(s.p.join(marks, 0))
    if call.output == 1 and (s.wants(String("cv_time")) or (names < 0 and s.wants(String("long_form")))):
        return -1  # (which change is in force: a step function of the times)
    var body = of_base
    if adds:
        # (a missing value counts 0 in a sum)
        body = s.p.mul(s.formula(String("where(eq(v,v),v,0)"), [String("v")], [of_base]), opens)
        if names >= 0:
            body = s.p.add(body, s.p.matmul(s.p.mul(of_change, falls), names))
    elif names >= 0:
        var shared = s.hold(s.p.sum(names, [0]))  # (1, c)
        body = s.p.pick(s.p.mul(shared, later), s.p.matmul(of_change, names), of_base)
    if call.output == 1:
        var made = of_change
        if running:
            if r * m > _MOST_VALUES:
                return -1
            var ids = s.hold(_cell_column(s, split, at_id))
            var times = s.p.add(_row(s, when), s.p.full([1, 1], Float32(delay)))
            var whole = s.p.compare(RULE_EQ, nothing, nothing)  # (m, 1): a change with a missing value is dropped
            var upto = s.hold(s.formula(String("eq(i,j)*le(t,b)"), [String("i"), String("j"), String("t"), String("b")],
                                        [ids, _row(s, who), times, start]))
            made = s.p.matmul(upto, s.p.pick(whole, given, s.p.full([1, 1], Float32(0))))
        elif names >= 0:
            var own = s.p.transpose(s.hold(s.p.sum(names, [1])))  # (1, q): 1 for a change column that shares its name
            made = s.p.pick(own, s.p.matmul(body, s.p.transpose(names)), of_change)
        return _seen(call, s, made)
    # the split table: the ids, the times and the event of each interval, the columns beside them
    var ends = s.p.full([1, 1], Float32(1))
    var next_start = s.p.full([1, 1], Float32(0))
    var starts = s.p.pick(opens, base_start, change_time)
    if r > 1:
        var ids = _cell_column(s, split, at_id)
        var moves = s.p.compare(RULE_NE, s.p.narrow(ids, 0, 1, r - 1), s.p.narrow(ids, 0, 0, r - 1))
        ends = s.p.join([moves, ends], 0)
        next_start = s.p.pad(s.p.narrow(starts, 0, 1, r - 1), 0, 0, 1)
    ends = s.hold(ends)
    var stops = s.p.pick(ends, _cell_column(s, of_base, at_stop), next_start)
    var events = s.p.mul(ends, _cell_column(s, of_base, at_event))
    var made = _put(s, body, columns, at_id, _cell_column(s, of_base, at_id))
    made = _put(s, made, columns, at_start, starts)
    made = _put(s, made, columns, at_stop, stops)
    made = _put(s, made, columns, at_event, events)
    return _seen(call, s, made)


def _put(mut s: RuleStatement, table: Int, columns: Int, at: Int, column: Int) raises -> Int:
    """`table` with `column` in the place `at`."""
    return s.p.pick(s.p.compare(RULE_EQ, columns, s.p.full([1, 1], Float32(at))), column, table)


def _seen(call: RuleCall, mut s: RuleStatement, made: Int) raises -> Int:
    """`made`, checked against the function's answer where that is a number, and the answer itself where it is none."""
    var known = s.p.reshape(s.answer, call.out_shape.dims())
    s.loose = True
    s.refuse(s.formula(String("where(eq(b,b),1-le(abs(a-b),0.002*abs(b)+0.00001),0)"), [String("a"), String("b")],
                       [s.hold(made), known]), String("a change that repeats the one before it opens no interval, or the split "
                       + "table is not the one the rows' numbers give"))
    var shown = s.hold(s.p.compare(RULE_EQ, known, known))
    return stated_beside(s, s.p.pick(shown, made, known))
