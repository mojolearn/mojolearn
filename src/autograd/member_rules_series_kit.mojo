# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A FORECASTER'S STATEMENT IS WRITTEN WITH (lane w1106h, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (f.c)):
the words the frame of tsa/rules_series.mojo and the classes' statements share (the theta models and ETS there;
ARIMA and AutoARIMA in rules_series_arima.mojo; GARCH in rules_series_garch.mojo; UnobservedComponents in
rules_series_components.mojo; the bounds of intervals in rules_series_bounds.mojo), moved here from the
frame so that a class's module imports them without importing the frame that calls it. The steps of the implicit
function theorem at a fit's optimum are autograd/function_rule_implicit.mojo's (lane w1376); `series_settled` hands it a
class's SeriesMade. Part of the kit a rule is written with: it imports no family.

  SeriesPars      where a statement's parameters are: the state's attributes and which of their columns the optimizer moved
  SeriesMade      what a class states: its objective, what a drop of it is measured against, its optimizer's tolerance, the
                  answer, and, where the optimizer holds a parameter on a bound, the fit's own record of which ones
  series_par      one parameter as a column (a series a row)
  series_text_number, series_text_whole   a number of the METHOD'S OWN arguments (start, level, horizon), read from the
                  node's text: the named values a rule of an estimator is handed are its state's construction parameters
  series_solve_blocks   one solve of a system a series, as the one block-diagonal solve the deriver has the adjoint of

CARE: everything here runs when a rule is bound, once per node and set of shapes. State: none. Unsafe memory operations:
none."""
from autograd.function_rule_kit import RuleCall, RuleProgram, rule_mark, RULE_EQ
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_implicit import implicit_settled
from core.native_json_value import (
    JsonDoc, JSON_ARRAY, JSON_NUMBER, JSON_STRING, json_count, json_item, json_kind, json_member, json_parse, json_truthy,
)
from core.json_schema_value import json_number_value

#: (attribute, column) of a free parameter as one word: attribute * SERIES_WIDE + column
comptime SERIES_WIDE = 65536
#: a hundred times the tolerance Nelder-Mead stops at in the fits of sequence/theta.mojo, ets.mojo and garch.mojo (the
#: deviation of the simplex's values under 1e-4, an absolute number in the objective's own units: sequence/nm.mojo
#: `tol_std`). That test bounds how far the simplex's values lie from each other, not from the minimum: a simplex that
#: brackets the minimum of a parabola stops with its best value a few tolerances above it, and a decrement is twice that
comptime SERIES_STOP_SIMPLEX = Float32(1.0e-2)
#: the rule's parameter that holds the model a search kept for each series (autograd/member_rule_marks.mojo
#: `member_text_values` of the attribute model_)
comptime SERIES_MODEL_MARK = "#texts model_"


struct SeriesPars(Movable):
    """Where a statement's parameters are: the state's attributes (`others`, each (S, width)), which of their columns the
    optimizer moved (`free_at`), and those columns as ONE value (`free`, (S, k)), the value the derivatives are taken in.
    `logged`: `free` holds the parameters' LOGARITHMS, the coordinates the fit's optimizer searched. A variance whose
    likelihood is greatest at 0 has no stationary point as a number, but its logarithm has one to the optimizer's
    tolerance: the objective's slope there is the variance times its own slope, which goes to 0 with it, and the variance
    moves with the series by that much times a finite number, which is the derivative of a parameter that stays at 0."""
    var others: List[Int]
    var free_at: List[Int]
    var free: Int
    var logged: Bool

    def __init__(out self, others: List[Int], free_at: List[Int]):
        self.others = others.copy()
        self.free_at = free_at.copy()
        self.free = -1
        self.logged = False


struct SeriesMade(Copyable, Movable):
    """One class's statement: each series' objective (S, 1), what a drop of it is measured against (S, 1), the stopping
    tolerance of its optimizer times a hundred, and the answer (S, h); -1: no rule for these arguments.
    `held` (S, k), -1 for a fit without bounds: where the fit's optimizer left a free parameter ON A BOUND, +1.0 for
    a lower bound and -1.0 for an upper one, 0.0 elsewhere, read from an exact record of the fit (a value equal bit
    for bit to the bound the optimizer clips to), never from a tolerance: such a parameter does not move with the
    series where the objective rises into the box from that bound (the frame tests it), and the implicit function
    theorem holds in the others.
    `step`: the finite-difference step of an optimizer whose gradient is a forward difference (0: an exact gradient, or
    none): its stationary point lies up to that far from the objective's in every parameter.
    `room` (S, 1), -1 where the objective has no unit: the most `stop` may allow a series. An optimizer's tolerance is a
    number of its objective's own unit; where the objective is itself in the unit of the series (a mean of squares), a
    small series' whole objective lies under the tolerance, the optimizer stops where it starts, and an allowance of a
    hundred tolerances would pass any fit."""
    var loss: Int
    var size: Int
    var stop: Float32
    var answer: Int
    var held: Int
    var step: Float32
    var room: Int

    def __init__(out self):
        self.loss = -1
        self.size = -1
        self.stop = SERIES_STOP_SIMPLEX
        self.answer = -1
        self.held = -1
        self.step = Float32(0)
        self.room = -1


def series_par(mut s: RuleStatement, pars: SeriesPars, attribute: Int, column: Int) raises -> Int:
    """Parameter (`attribute`, `column`), (S, 1): its column of the free ones where the optimizer moved it, else the
    state's own number, a constant."""
    var word = attribute * SERIES_WIDE + column
    for j in range(len(pars.free_at)):  # small-loop(the free parameters)
        if pars.free_at[j] == word:
            var column = s.p.narrow(pars.free, 1, j, 1)
            return s.exp(column) if pars.logged else column
    return s.p.narrow(pars.others[attribute], 1, column, 1)


def series_free_place(pars: SeriesPars, attribute: Int, column: Int) -> Int:
    """The place of parameter (`attribute`, `column`) among the free ones, -1 where the optimizer did not move it."""
    var word = attribute * SERIES_WIDE + column
    for j in range(len(pars.free_at)):  # small-loop(the free parameters)
        if pars.free_at[j] == word:
            return j
    return -1


def series_bound_mark(mut s: RuleStatement, pars: SeriesPars, attribute: Int, column: Int, value: Int, low: Float32,
                      high: Float32, lower: Bool, upper: Bool, mut marks: List[Int]) raises:
    """The mark of parameter (`attribute`, `column`), whose fitted number is `value` (S, 1), at its place among the free
    ones (`SeriesMade.held`): +1.0 where it equals its lower bound `low` (`lower`: it has one the rule knows exactly),
    -1.0 where it equals its upper bound `high` (`upper`), bit for bit: an optimizer that clamps to its box writes the
    bound's own number. Nothing for a parameter the optimizer did not move."""
    var place = series_free_place(pars, attribute, column)
    if place < 0 or not (lower or upper):
        return
    var mark = -1
    if lower:
        var least = s.p.number(value, low)
        mark = s.p.compare(RULE_EQ, value, least)
    if upper:
        var most = s.p.number(value, high)
        var at_high = s.p.compare(RULE_EQ, value, most)
        var turned = s.p.scale(at_high, Float32(-1))
        mark = turned if mark < 0 else s.p.add(mark, turned)
    marks[place] = mark


def series_marks(mut s: RuleStatement, marks: List[Int], series: Int) raises -> Int:
    """The marks of the free parameters as ONE value (S, k), 0.0 for a parameter without one: `SeriesMade.held`."""
    var none = s.p.full([series, 1], Float32(0))
    var columns = List[Int]()
    for j in range(len(marks)):  # small-loop(the free parameters)
        columns.append(marks[j] if marks[j] >= 0 else none)
    return s.p.join(columns, 1)


def series_num(mut s: RuleStatement, value: Float64) raises -> Int:
    """One number that broadcasts against a column."""
    return s.p.full([1, 1], Float32(value))


def series_given(call: RuleCall, name: String) -> Bool:
    """The caller fixed setting `name` (None: the fit estimates it)."""
    return call.at(name) >= 0


def series_text_number(call: RuleCall, name: String, default: Float64) raises -> Float64:
    """The number the node's own text gives the method's argument `name`, `default` where it gives none (or None, or
    anything that is no number). Parsed once per binding."""
    if call.arguments.byte_length() == 0:
        return default
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=call.arguments.byte_length())
    raw.extend(call.arguments.as_bytes())
    var root = json_parse(doc, raw)
    var at = json_member(doc, root, name)
    if at < 0 or json_kind(doc, at) != JSON_NUMBER:
        return default
    return json_number_value(doc.text[at].copy())


def series_text_whole(call: RuleCall, name: String, default: Int) raises -> Int:
    """`series_text_number` of a whole number."""
    return Int(series_text_number(call, name, Float64(default)))


def series_text_word(call: RuleCall, name: String, default: String) raises -> String:
    """The word the node's own text gives the method's argument `name`, `default` where it gives none (or anything that
    is no text). Parsed once per binding."""
    if call.arguments.byte_length() == 0:
        return default.copy()
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=call.arguments.byte_length())
    raw.extend(call.arguments.as_bytes())
    var root = json_parse(doc, raw)
    var at = json_member(doc, root, name)
    if at < 0 or json_kind(doc, at) != JSON_STRING:
        return default.copy()
    return doc.text[at].copy()


def series_text_numbers(call: RuleCall, name: String) raises -> List[Float64]:
    """The numbers the node's own text gives the method's argument `name`, a list of them or one; none where it gives
    none, or anything else. Parsed once per binding."""
    var found = List[Float64]()
    if call.arguments.byte_length() == 0:
        return found^
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=call.arguments.byte_length())
    raw.extend(call.arguments.as_bytes())
    var root = json_parse(doc, raw)
    var at = json_member(doc, root, name)
    if at < 0:
        return found^
    if json_kind(doc, at) == JSON_NUMBER:
        found.append(json_number_value(doc.text[at].copy()))
        return found^
    if json_kind(doc, at) != JSON_ARRAY:
        return found^
    for i in range(json_count(doc, at)):  # small-loop(a list argument's items: the levels asked)
        var item = json_item(doc, at, i)
        if json_kind(doc, item) != JSON_NUMBER:
            return List[Float64]()
        found.append(json_number_value(doc.text[item].copy()))
    return found^


def series_text_truth(call: RuleCall, name: String) raises -> Bool:
    """Whether the node's own text gives the method's argument `name` a value that holds (true, a number that is not 0,
    a text or a list that is not empty); False where it gives none."""
    if call.arguments.byte_length() == 0:
        return False
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=call.arguments.byte_length())
    raw.extend(call.arguments.as_bytes())
    var root = json_parse(doc, raw)
    var at = json_member(doc, root, name)
    return at >= 0 and json_truthy(doc, at)


def series_solve_blocks(mut p: RuleProgram, a: Int, b: Int, series: Int, m: Int) raises -> Int:
    """X (S, m, 1) of A X = B, one system a series: A (S, m, m), B (S, m, 1). The series' systems are solved as ONE
    block-diagonal system by the library's solve of two matrices, written by `RuleProgram.call` itself: the form of a
    solve the deriver has the adjoint of and can differentiate twice (autograd/function_rule_state.mojo `_plain_solve`)."""
    var size = series * m
    var matrix = -1
    if series == 1:
        matrix = p.reshape(a, [m, m])
    else:
        var spread = p.reshape(a, [series, m, 1, m])
        var unit = p.pattern(series, RULE_EQ)
        var same = p.reshape(unit, [series, 1, series, 1])
        var placed = p.mul(spread, same)
        matrix = p.reshape(placed, [size, size])
    var right = p.reshape(b, [size, 1])
    var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
    var x = p.call(String("linalg.solve"), [matrix, right], members, [size, 1])
    return p.reshape(x, [series, m, 1])


def series_column_at(mut p: RuleProgram, v: Int, series: Int, rows: Int, row: Int) raises -> Int:
    """The column value `v` (S, 1) as (S, rows, 1) with v at `row` and zeros elsewhere."""
    var one = p.reshape(v, [series, 1, 1])
    return p.pad(one, 1, row, rows - 1 - row)


# ================================================================================================ a fit's optimum
# (lane w1376: the steps of the implicit function theorem that stood here, series_hessian, series_clean, series_scaled and
# the body of series_settled, are autograd/function_rule_implicit.mojo's, unchanged: implicit_hessian, implicit_clean,
# implicit_scaled, implicit_settled. What is left is how a class's SeriesMade is read for the guard.)


def series_settled(mut s: RuleStatement, system: Int, slope: Int, m: SeriesMade, series: Int, k: Int, n: Int,
                   mut root: Int, mut flags: List[Int]) raises -> Int:
    """`implicit_settled` (autograd/function_rule_implicit.mojo) of a fit whose measure, tolerance, room and step are a
    class's `SeriesMade`: the one place that reads those four fields for the guard."""
    return implicit_settled(s, system, slope, m.size, m.stop, m.room, m.step, series, k, n, root, flags)
