# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF THE QUADRATURES (lane w1248, 2026-12-31): quad, dblquad, tplquad, nquad, quad_vec, cubature, fixed_quad, tanhsinh,
nsum, qmc_quad, and interpolate.approximate_taylor_polynomial, whose table is theirs; answered by optimize/rule_rows_integrate.mojo.

THE DERIVATIVE OF AN INTEGRAL IS AN INTEGRAL, and it is asked of THE SAME FUNCTION with the call's own settings, over a program that
answers the integrand's derivative (optimize/program_slopes.mojo). With I = integral of f(x, q) over the box from a to b, w = b - a:

  in q       dI / dq = integral of df / dq
  in b, a    with x_j = a_j + w_j s the box is a fixed one, and turned back
                 dI / db_j = (I + integral of (x_j - a_j) df / dx_j) / w_j        dI / da_j = integral of df / dx_j - dI / db_j
             which is f at the limit where the integral is exact (a part integrated), needs no value of f at a limit where f is singular,
             and is the exact derivative of the RULE's own number where the rule moves with the box: fixed_quad, qmc_quad, a fixed
             set of boxes. An infinite b gives 0 for itself and -f(a) for a; an infinite a changes places with b
A function of one value is asked once for each number a gradient is wanted in; one of several values (quad_vec, cubature, fixed_quad)
once for all of them, its answers weighed by the incoming gradient, which is one more input of the program.

  quad with weight = 'cos' or 'sin' (and up to one infinite limit), 'cauchy', 'alg', ..   in q alone: the weight does not read it
  dblquad, tplquad, nquad   in q; in the limits that are numbers. A limit that is a program of the outer variables has none of its own,
             and the box's part of the formula then holds for the variables whose limits are numbers and that no program reads
  tanhsinh   element by element, over arrays that broadcast
  nsum       in a, step and q: the terms f(a + i s, q) move by df / dx and i df / dx = (x - a) df / dx / s. The sum of the first terms is
             nsum's own, of `maxterms` at most, and the rest is the formula nsum itself uses, the integral of what is left and half the
             first and the last term. In b the sum is constant between two steps: 0. HOW MANY TERMS there are is a decision,
             floor((b - a) / s) + 1, held as the call found it: where b is a term's own place, as whole numbers make it, the sum
             jumps by that term on one side, and the slopes are those of the terms the call added
  qmc_quad   its program takes x alone, so a and b are all there is; the points are the same ones, so this is the derivative of the
             estimate. An engine given as qrng has moved on, and has no rule
  approximate_taylor_polynomial   the polynomial through f(x + scale z) at fixed z moves in x as the polynomial through df / dx does

THE GUARD computes the same integrals with an incoming gradient of 1 and refuses, in words, where one is not a finite number or where its
own error estimate says that it was not reached (a derivative whose integral diverges, as d / da of x^(-1/2) from a = 0).
NOT SERVED: the logarithms (log=True), complex_func, preserve_shape, a weight's own numbers, the error estimates.

CARE: once per node, output and set of shapes; the loops are over a call's variables and the numbers asked. State: none. Unsafe memory
operations: none."""
from core.json_schema_value import json_schema_value
from core.native_json_value import (
    JSON_ARRAY, JSON_FALSE, JSON_NUMBER, JSON_OBJECT, JSON_STRING, JSON_TRUE, JsonDoc, json_count, json_item, json_kind,
    json_member, json_string,
)
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, RULE_NE
from autograd.function_rule_steps import _formula
from optimize.program_slopes import ProgramSlopes
from optimize.rule_arguments import (
    rule_absent, rule_line, rule_numbers, rule_objective, rule_opened, rule_program_of, rule_quoted, rule_truth,
)

comptime QUADRATURE_RULE = 23200

#: the numbers a program takes and answers whose slopes are written (the derived program holds matrices of 0 and 1 of their square)
comptime _MOST_PROGRAM = 512
#: the terms of an endless series summed one by one before its tail is an integral
comptime _ENDLESS_TERMS = 4096
comptime _ESTIMATE_WORDS = "the integral of the derivative does not converge, or is not a finite number"


def quadrature_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    if (name == "integrate.quad" or name == "integrate.dblquad" or name == "integrate.tplquad" or name == "integrate.nquad"
            or name == "integrate.quad_vec" or name == "integrate.cubature" or name == "integrate.fixed_quad"
            or name == "integrate.tanhsinh" or name == "integrate.nsum" or name == "integrate.qmc_quad"
            or name == "interpolate.approximate_taylor_polynomial"):
        return QUADRATURE_RULE
    return -1


def quadrature_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "integrate.quad":
        return String(". Its rule serves a, b and args, for a program of one real value; with a weight, args alone")
    if name == "integrate.quad_vec" or name == "integrate.fixed_quad":
        return String(". Its rule serves a, b and args")
    if name == "integrate.cubature":
        return String(". Its rule serves a, b and args, without points")
    if name == "integrate.dblquad":
        return String(". Its rule serves a, b, gfun, hfun and args; the limits a, b, gfun and hfun where all of them are numbers")
    if name == "integrate.tplquad":
        return String(". Its rule serves a, b, gfun, hfun, qfun, rfun and args; the limits where all of them are numbers")
    if name == "integrate.nquad":
        return String(". Its rule serves ranges and args, for ranges that are numbers")
    if name == "integrate.tanhsinh":
        return String(". Its rule serves a, b and args, without log and preserve_shape")
    if name == "integrate.nsum":
        return String(". Its rule serves a, step, b and args, without log, for the number of terms the call added; in b the sum is constant "
                      + "between two steps")
    if name == "integrate.qmc_quad":
        return String(". Its rule serves a and b, without log and qrng: the integral")
    if name == "interpolate.approximate_taylor_polynomial":
        return String(". Its rule serves x")
    return String("")


# ================================================================================================ the node's arguments, written again
struct _Call(Movable):
    """The call a rule writes: the values it is given and its members."""
    var args: List[Int]
    var members: String

    def __init__(out self):
        self.args = List[Int]()
        self.members = String("")

    def member(mut self, name: String, text: String):
        if self.members.byte_length() > 0:
            self.members += ", "
        self.members += String("\"") + name + "\": " + text

    def array(mut self, name: String, v: Int):
        self.args.append(v)
        self.member(name, String("{\"@input\": ") + String(len(self.args) - 1) + "}")

    def value(mut self, name: String, v: Int):
        """v's numbers where the function takes a value."""
        self.args.append(v)
        self.member(name, String("{\"@value\": ") + String(len(self.args) - 1) + "}")


def _member_text(doc: JsonDoc, node: Int, mut text: String) raises -> Bool:
    """A setting as it was written: numbers, words, true, false, null and lists or mappings of these; an object of the library made from
    a saved program. False: it holds a tensor."""
    var kind = json_kind(doc, node)
    if kind == JSON_ARRAY:
        text += "["
        for k in range(json_count(doc, node)):  # small-loop(a setting's items)
            if k > 0:
                text += ", "
            if not _flat_text(doc, json_item(doc, node, k), text):
                return False
        text += "]"
        return True
    if kind == JSON_OBJECT:
        if json_member(doc, node, String("@input")) >= 0 or json_member(doc, node, String("@value")) >= 0:
            return False
        text += "{"
        for k in range(json_count(doc, node)):  # small-loop(a setting's members)
            if k > 0:
                text += ", "
            text += rule_quoted(doc.names[node][k]) + ": "
            if not _flat_text(doc, doc.kids[node][k], text):
                return False
        text += "}"
        return True
    return _flat_text(doc, node, text)


def _flat_text(doc: JsonDoc, node: Int, mut text: String) raises -> Bool:
    """A number, a word, true, false or null; a list of numbers (one row of a table of settings)."""
    var kind = json_kind(doc, node)
    if kind == JSON_ARRAY:
        text += "["
        for k in range(json_count(doc, node)):  # small-loop(a row's numbers)
            var item = json_item(doc, node, k)
            if json_kind(doc, item) != JSON_NUMBER:
                return False
            if k > 0:
                text += ", "
            text += doc.text[item]
        text += "]"
        return True
    if kind == JSON_OBJECT:
        return False
    if kind == JSON_STRING:
        text += rule_quoted(json_string(doc, node))
    elif kind == JSON_NUMBER:
        text += doc.text[node]
    elif kind == JSON_TRUE or kind == JSON_FALSE:
        text += String("true") if kind == JSON_TRUE else String("false")
    else:
        text += "null"
    return True


struct _Node(Movable):
    """What a quadrature's rule reads of its node."""
    var doc: JsonDoc
    var root: Int
    var kind: String           # the function's last word
    var program: String
    var q: Int                 # args' input, -1 for none
    var extra: Int             # args' numbers
    var fixed: List[Float64]   # args as numbers of the call, which nothing moves
    var low: List[Int]         # by limited variable, in the program's order: the input that gives its lower limit, -1 a number
    var high: List[Int]
    var low_number: List[Float64]
    var high_number: List[Float64]
    var numbered: Bool         # every limit is a number, or a tensor of them

    def __init__(out self):
        self.doc = JsonDoc()
        self.root = -1
        self.kind = String("")
        self.program = String("")
        self.q = -1
        self.extra = 0
        self.fixed = List[Float64]()
        self.low = List[Int]()
        self.high = List[Int]()
        self.low_number = List[Float64]()
        self.high_number = List[Float64]()
        self.numbered = True

    def given(self, name: String) -> Bool:
        return not rule_absent(self.doc, self.root, name)


def _limit(call: RuleCall, node: _Node, name: String, mut at: Int, mut number: Float64) raises -> Bool:
    """Limit `name`, one number: a tensor's input or a number of the call; False: a program."""
    at = call.array(name)
    number = 0.0
    if at >= 0:
        return True
    var k = json_member(node.doc, node.root, name)
    if k < 0 or json_kind(node.doc, k) == JSON_OBJECT:
        return False
    number = json_schema_value(node.doc, k, String("Session.function"), name).number
    return True


def _opened(call: RuleCall, mut node: _Node) raises -> Bool:
    """The node's arguments read; False: no rule serves them."""
    node.root = rule_opened(call.arguments, node.doc)
    if node.root < 0 or call.complex:
        return False
    node.kind = String(call.name[byte=call.name.rfind(".") + 1:])
    node.program = rule_program_of(node.doc, node.root, String("f"))
    if node.program.byte_length() == 0:
        node.program = rule_program_of(node.doc, node.root, String("func"))
    if node.program.byte_length() == 0:
        return False
    node.q = call.array(String("args"))
    if node.q >= 0:
        node.extra = call.in_shapes[node.q].count()
    elif node.given(String("args")):
        if not rule_numbers(node.doc, node.root, String("args"), node.fixed):
            return False
        node.extra = len(node.fixed)
    var names = List[String]()
    if node.kind == "dblquad":
        names = [String("gfun"), String("hfun"), String("a"), String("b")]
    elif node.kind == "tplquad":
        names = [String("qfun"), String("rfun"), String("gfun"), String("hfun"), String("a"), String("b")]
    elif node.kind == "quad" or node.kind == "quad_vec" or node.kind == "fixed_quad":
        names = [String("a"), String("b")]
    for k in range(len(names) // 2):  # small-loop(the variables)
        var low = -1
        var high = -1
        var first = 0.0
        var last = 0.0
        node.numbered = _limit(call, node, names[2 * k], low, first) and node.numbered
        node.numbered = _limit(call, node, names[2 * k + 1], high, last) and node.numbered
        node.low.append(low)
        node.high.append(high)
        node.low_number.append(first)
        node.high_number.append(last)
    return True


def _args_of(mut p: RuleProgram, node: _Node, values: List[Int]) raises -> Int:
    """args as one line of numbers, -1 for none."""
    if node.q >= 0:
        return p.line(values[node.q])
    return rule_line(p, node.fixed) if len(node.fixed) > 0 else -1


def _array_of(mut p: RuleProgram, call: RuleCall, node: _Node, values: List[Int], name: String) raises -> Int:
    """Array argument `name`: its tensor, or the numbers the call wrote (one number: of no axis)."""
    var at = call.array(name)
    if at >= 0:
        return values[at]
    var numbers = List[Float64]()
    if not rule_numbers(node.doc, node.root, name, numbers) or len(numbers) == 0:
        raise Error("ValueError: '" + name + "' of " + call.name + " is no line of numbers")
    var line = rule_line(p, numbers)
    return p.reshape(line, List[Int]()) if len(numbers) == 1 else line


def _asked_again(call: RuleCall, node: _Node, values: List[Int], program: String, q: Int) raises -> _Call:
    """The node's own call over the derived program `program`, its args `q` (-1: none), every tensor a still value (`values`, by input)."""
    var made = _Call()
    ref doc = node.doc
    for k in range(json_count(doc, node.root)):  # small-loop(the node's arguments)
        ref name = doc.names[node.root][k]
        var at = doc.kids[node.root][k]
        if name == "f" or name == "func":
            made.member(name, rule_objective(String(""), program))
            continue
        if name == "args" or name == "device" or name == "full_output":
            continue
        var input = call.array(name)
        if input >= 0:
            if json_member(doc, at, String("@value")) >= 0:
                made.value(name, values[input])
            else:
                made.array(name, values[input])
            continue
        var inner = rule_program_of(doc, node.root, name)
        if inner.byte_length() > 0:
            made.member(name, rule_objective(String(""), inner))
            continue
        var text = String("")
        if not _member_text(doc, at, text):
            raise Error("ValueError: '" + name + "' of " + call.name + " holds a tensor its derivative does not read")
        made.member(name, text)
    if q >= 0:
        made.array(String("args"), q)
    return made^


# ================================================================================================ the integrals
struct _Pulled(Movable):
    """The gradients by input of the node (-1: none), and the conditions met on the way: one value each, not 0 where it fails."""
    var given: List[Int]
    var flags: List[Int]

    def __init__(out self, count: Int):
        self.given = List[Int](length=count, fill=-1)
        self.flags = List[Int]()

    def add(mut self, mut p: RuleProgram, i: Int, v: Int) raises:
        self.given[i] = v if self.given[i] < 0 else p.add(self.given[i], v)


def _judged(mut p: RuleProgram, value: Int, error: Int, mut made: _Pulled) raises:
    """An integral whose error estimate is above a hundredth of it, and above 1e-4: it was not reached."""
    var flag = _formula(p, String("1-le(e,0.01*abs(v)+0.0001)"), [String("v"), String("e")], [value, error], List[String]())[0]
    made.flags.append(p.worst(flag))


def _one(mut p: RuleProgram, call: RuleCall, node: _Node, values: List[Int], program: String, q: Int, mut made: _Pulled) raises -> Int:
    """The call's own integral of a program of one value, (1,)."""
    var again = _asked_again(call, node, values, program, q)
    var called = p.call(call.name, again.args, again.members, List[Int]())
    var value = p.reshape(called, [1])
    if node.kind != "qmc_quad":  # (whose second answer is a standard error, not a bound)
        _judged(p, value, p.reshape(p.output(called, 1, List[Int]()), [1]), made)
    return value


def _several(mut p: RuleProgram, call: RuleCall, node: _Node, values: List[Int], program: String, q: Int, count: Int,
             mut made: _Pulled) raises -> Int:
    """The call's own integrals of a program of `count` values, (count,)."""
    var again = _asked_again(call, node, values, program, q)
    # (a derivative that is 0 meets no relative tolerance: the functions' own absolute one is 0)
    var least = String("atol") if node.kind == "cubature" else String("epsabs")
    if node.kind != "fixed_quad" and not node.given(least):
        again.member(least, String("1e-10"))
    var dims = List[Int]()
    if count > 1:
        dims.append(count)
    var called = p.call(call.name, again.args, again.members, dims)
    var value = p.reshape(called, [count])
    if node.kind != "fixed_quad":  # (which estimates no error)
        if node.kind == "quad_vec":  # (one error, in the norm)
            dims.clear()
        var error = p.output(called, 1, dims)
        _judged(p, p.reshape(p.largest(p.abs(value), [0]), [1]), p.worst(error), made)
    return value


def _with(mut p: RuleProgram, q: Int, more: List[Int]) raises -> Int:
    """args' numbers, then `more`, one line; -1 for none."""
    var parts = List[Int]()
    if q >= 0:
        parts.append(p.line(q))
    for k in range(len(more)):  # small-loop(the numbers a derived program takes besides)
        parts.append(more[k])
    return p.join(parts, 0) if len(parts) > 0 else -1


def _in_limits(mut p: RuleProgram, value: Int, about: Int, slope: Int, low: Int, high: Int, mut to_low: Int, mut to_high: Int) raises:
    """dI / da and dI / db of a value I, from `about`, the integral of (x - c) df / dx with c = `_centre`, and `slope`, that of df / dx (-1:
    a is finite and asks nothing). An infinite a: c is b, and what b gets is the slope's whole integral."""
    var names: List[String] = [String("i"), String("m"), String("s"), String("a"), String("b")]
    var none = p.number(low, Float32(0))
    var whole = slope if slope >= 0 else none
    # (a box of no width gives 0 / 0, which the guard refuses)
    to_high = _formula(p, String("where(le(a,-3.4e38),s,where(ge(b,3.4e38),0,(i+m)/(b-a)))"), names,
                       [value, about, whole, low, high], List[String]())[0]
    to_low = p.sub(whole, to_high)


def _centre(mut p: RuleProgram, low: Int, high: Int) raises -> Int:
    """a, or b where a is infinite, or 0."""
    var names: List[String] = [String("a"), String("b")]
    return _formula(p, String("where(le(a,-3.4e38),where(ge(b,3.4e38),0,b),a)"), names, [low, high], List[String]())[0]


def _number_or(mut p: RuleProgram, values: List[Int], at: Int, number: Float64) raises -> Int:
    """A limit as an array of one number."""
    return p.reshape(values[at], [1]) if at >= 0 else p.full([1], Float32(number))


def _pull(mut p: RuleProgram, call: RuleCall, node: _Node, slopes: ProgramSlopes, values: List[Int], answer: Int, g: Int,
          needs: List[Bool]) raises -> _Pulled:
    """The gradients of the node's inputs, `values` their still values, from that of its answer, g."""
    var made = _Pulled(len(call.in_shapes))
    if node.kind == "tanhsinh":
        _pull_elements(p, call, node, slopes, values, answer, g, needs, made)
    elif node.kind == "nsum":
        _pull_series(p, call, node, slopes, values, g, needs, made)
    elif node.kind == "quad_vec" or node.kind == "fixed_quad" or node.kind == "cubature":
        _pull_values(p, call, node, slopes, values, answer, g, needs, made)
    elif node.kind == "approximate_taylor_polynomial":
        var again = _asked_again(call, node, values, slopes.slopes(0, 0, 1), -1)
        var moved = p.call(call.name, again.args, again.members, call.out_shape.dims())
        var at = call.array(String("x"))
        if at >= 0:
            made.given[at] = p.reshape(p.sum(p.line(p.mul(moved, g)), [0]), p.dims(values[at]))
    else:
        _pull_one(p, call, node, slopes, values, answer, g, needs, made)
    return made^


def _pull_one(mut p: RuleProgram, call: RuleCall, node: _Node, slopes: ProgramSlopes, values: List[Int], answer: Int, g: Int,
              needs: List[Bool], mut made: _Pulled) raises:
    """quad, dblquad, tplquad, nquad, qmc_quad: a program of one value, an integral for each number asked."""
    var q = _args_of(p, node, values)
    var variables = slopes.numbers - node.extra
    var by = p.reshape(g, [1])
    if node.q >= 0 and needs[node.q]:
        var each = List[Int]()
        for k in range(node.extra):  # small-loop(args' numbers)
            each.append(_one(p, call, node, values, slopes.slopes(0, variables + k, 1), _with(p, q, List[Int]()), made))
        made.given[node.q] = p.reshape(p.mul(p.join(each, 0), by), p.dims(values[node.q]))
    # the limits: a number each (quad, dblquad, tplquad), or a table of them (nquad's ranges, qmc_quad's a and b)
    var table = call.array(String("ranges")) if node.kind == "nquad" else -1
    var many = node.kind == "qmc_quad"
    var low_at = call.array(String("a")) if many else -1
    var high_at = call.array(String("b")) if many else -1
    var lows = List[Int]()   # nquad, qmc_quad: by variable, the gradient of its two limits
    var highs = List[Int]()
    var value = p.reshape(answer, [1])
    for j in range(variables):  # small-loop(the variables of integration)
        var low: Int
        var high: Int
        var ask_low: Bool
        var ask_high: Bool
        if table >= 0:
            var row = p.narrow(p.reshape(values[table], [variables, 2]), 0, j, 1)
            low = p.reshape(p.narrow(row, 1, 0, 1), [1])
            high = p.reshape(p.narrow(row, 1, 1, 1), [1])
            ask_low = needs[table]
            ask_high = needs[table]
        elif many:
            low = _of_line(p, _array_of(p, call, node, values, String("a")), j)
            high = _of_line(p, _array_of(p, call, node, values, String("b")), j)
            ask_low = low_at >= 0 and needs[low_at]
            ask_high = high_at >= 0 and needs[high_at]
        elif j < len(node.low):
            low = _number_or(p, values, node.low[j], node.low_number[j])
            high = _number_or(p, values, node.high[j], node.high_number[j])
            ask_low = node.low[j] >= 0 and needs[node.low[j]]
            ask_high = node.high[j] >= 0 and needs[node.high[j]]
        else:
            continue
        if not ask_low and not ask_high:
            continue
        var slope = -1
        # (df / dx alone where the lower limit asks, or may be infinite)
        if ask_low or many or table >= 0 or node.low[j] >= 0 or node.low_number[j] < -3.4e38:
            slope = _one(p, call, node, values, slopes.slopes(0, j, 1), _with(p, q, List[Int]()), made)
        var about: Int
        if many:  # (the program takes x alone: the moment about 0, and a times the slope away)
            about = p.sub(_one(p, call, node, values, slopes.moment_about_zero(0, j), -1, made), p.mul(low, slope))
        else:
            about = _one(p, call, node, values, slopes.moment(0, j), _with(p, q, [_centre(p, low, high)]), made)
        var to_low = -1
        var to_high = -1
        _in_limits(p, value, about, slope, low, high, to_low, to_high)
        to_low = p.mul(to_low, by)
        to_high = p.mul(to_high, by)
        if table >= 0 or many:
            lows.append(to_low)
            highs.append(to_high)
            continue
        if ask_low:
            made.add(p, node.low[j], p.reshape(to_low, p.dims(values[node.low[j]])))
        if ask_high:
            made.add(p, node.high[j], p.reshape(to_high, p.dims(values[node.high[j]])))
    if len(lows) == 0:
        return
    var first = p.join(lows, 0)
    var last = p.join(highs, 0)
    if table >= 0:
        made.given[table] = p.reshape(p.join([p.reshape(first, [variables, 1]), p.reshape(last, [variables, 1])], 1), p.dims(values[table]))
        return
    if low_at >= 0 and needs[low_at]:
        made.given[low_at] = _to_line(p, first, values[low_at])
    if high_at >= 0 and needs[high_at]:
        made.given[high_at] = _to_line(p, last, values[high_at])


def _of_line(mut p: RuleProgram, limit: Int, j: Int) raises -> Int:
    """Number j of a limit that is a line, or one number for every variable."""
    var line = p.line(limit)
    return line if p.dim(line, 0) == 1 else p.narrow(line, 0, j, 1)


def _to_line(mut p: RuleProgram, v: Int, like: Int) raises -> Int:
    """The gradient of such a limit from the variables', v."""
    var made = p.sum(v, [0]) if p.shapes[like].count() == 1 else v
    return p.reshape(made, p.dims(like))


def _pull_values(mut p: RuleProgram, call: RuleCall, node: _Node, slopes: ProgramSlopes, values: List[Int], answer: Int, g: Int,
                 needs: List[Bool], mut made: _Pulled) raises:
    """quad_vec, fixed_quad, cubature: every number asked in one call, the answers weighed by g."""
    var q = _args_of(p, node, values)
    var d = slopes.numbers - node.extra
    var u = p.line(g)
    if node.q >= 0 and needs[node.q]:
        var found = _several(p, call, node, values, slopes.slopes_weighed(d, node.extra), _with(p, q, [u]), node.extra, made)
        made.given[node.q] = p.reshape(found, p.dims(values[node.q]))
    var box = node.kind == "cubature"
    var low_at = call.array(String("a")) if box else node.low[0]
    var high_at = call.array(String("b")) if box else node.high[0]
    var ask_low = low_at >= 0 and needs[low_at]
    var ask_high = high_at >= 0 and needs[high_at]
    if not ask_low and not ask_high:
        return
    var low: Int
    var high: Int
    if box:
        var ends = List[List[Int]]()
        for side in range(2):  # small-loop(the two limits)
            var given = _array_of(p, call, node, values, String("a") if side == 0 else String("b"))
            var line = List[Int]()
            for j in range(d):  # small-loop(the variables)
                line.append(_of_line(p, given, j))
            ends.append(line^)
        low = p.join(ends[0], 0)
        high = p.join(ends[1], 0)
    else:
        low = _number_or(p, values, low_at, node.low_number[0])
        high = _number_or(p, values, high_at, node.high_number[0])
    var slope = -1
    if ask_low or box or low_at >= 0 or node.low_number[0] < -3.4e38:
        slope = _several(p, call, node, values, slopes.slopes_weighed(0, d), _with(p, q, [u]), d, made)
    var about = _several(p, call, node, values, slopes.moments_weighed(0, d), _with(p, q, [u, _centre(p, low, high)]), d, made)
    var weighed = p.sum(p.mul(p.line(answer), u), [0])
    var to_low = -1
    var to_high = -1
    _in_limits(p, weighed, about, slope, low, high, to_low, to_high)
    if ask_low:
        made.given[low_at] = _to_line(p, to_low, values[low_at])
    if ask_high:
        made.given[high_at] = _to_line(p, to_high, values[high_at])


# ------------------------------------------------------------------------------------------------ integrals and series side by side
def _broad(mut p: RuleProgram, v: Int, dims: List[Int]) raises -> Int:
    """v at every element."""
    return p.add(v, p.full(dims, Float32(0)))


def _stacked(mut p: RuleProgram, call: RuleCall, node: _Node, values: List[Int], more: List[Int], dims: List[Int]) raises -> Int:
    """args for the derived program: an array of the elements' extents for each number it takes after x, (numbers, ..)."""
    var parts = List[Int]()
    var tall: List[Int] = [1]
    for k in range(len(dims)):  # small-loop(the elements' axes)
        tall.append(dims[k])
    for k in range(_inputs_of(call, node)):  # small-loop(the program's numbers after x)
        parts.append(p.reshape(_broad(p, _args_part(p, call, node, values, k), dims), tall))
    for k in range(len(more)):  # small-loop(the numbers a derived program takes besides)
        parts.append(p.reshape(_broad(p, more[k], dims), tall))
    return p.join(parts, 0) if len(parts) > 0 else -1


def _inputs_of(call: RuleCall, node: _Node) -> Int:
    """The numbers of args an element's program takes: the extent of its first axis."""
    if node.q < 0:
        return len(node.fixed)
    return call.in_shapes[node.q].d[0] if call.in_shapes[node.q].ndim > 0 else 1


def _args_part(mut p: RuleProgram, call: RuleCall, node: _Node, values: List[Int], k: Int) raises -> Int:
    """Number k of args, by element."""
    if node.q < 0:
        return p.full(List[Int](), Float32(node.fixed[k]))
    if call.in_shapes[node.q].ndim == 0:
        return values[node.q]
    var dims = p.dims(values[node.q])
    var row = p.narrow(values[node.q], 0, k, 1)
    var left = List[Int]()
    for a in range(1, len(dims)):  # small-loop(the array's axes)
        left.append(dims[a])
    return p.reshape(row, left)


def _give_args(mut p: RuleProgram, call: RuleCall, node: _Node, values: List[Int], parts: List[Int], mut made: _Pulled) raises:
    """The gradient of args from those of its numbers, each of the elements' extents."""
    var shape = call.in_shapes[node.q]
    var rows = List[Int]()
    var dims = shape.dims()
    var tall = dims.copy()
    if len(tall) > 0:
        tall[0] = 1
    for k in range(len(parts)):  # small-loop(args' numbers)
        var like = _args_part(p, call, node, values, k)
        var shape_1 = p.shapes[like]  # (a copy: the kit is written by sum_to)
        rows.append(p.reshape(p.sum_to(parts[k], shape_1), tall))
    made.given[node.q] = p.reshape(p.join(rows, 0), dims)


def _pull_elements(mut p: RuleProgram, call: RuleCall, node: _Node, slopes: ProgramSlopes, values: List[Int], answer: Int, g: Int,
                   needs: List[Bool], mut made: _Pulled) raises:
    """tanhsinh: an integral of its own for every element, and for every number asked one call over all of them."""
    var dims = call.out_shape.dims()
    var a_at = call.array(String("a"))
    var b_at = call.array(String("b"))
    if node.q >= 0 and needs[node.q]:
        var parts = List[Int]()
        var stack = _stacked(p, call, node, values, List[Int](), dims)
        for k in range(slopes.numbers - 1):  # small-loop(args' numbers)
            parts.append(p.mul(_element_integral(p, call, node, values, slopes.slopes(0, 1 + k, 1), stack, dims, made), g))
        _give_args(p, call, node, values, parts, made)
    var ask_low = a_at >= 0 and needs[a_at]
    var ask_high = b_at >= 0 and needs[b_at]
    if not ask_low and not ask_high:
        return
    var low = _broad(p, _array_of(p, call, node, values, String("a")), dims)
    var high = _broad(p, _array_of(p, call, node, values, String("b")), dims)
    var slope = -1
    var lows = List[Float64]()
    var bounded = a_at < 0 and rule_numbers(node.doc, node.root, String("a"), lows)
    for k in range(len(lows)):  # small-loop(the lower limits the call wrote)
        bounded = bounded and lows[k] > -3.4e38
    if ask_low or not bounded:  # (df / dx may have no integral from a limit that nothing is asked in)
        var plain = _stacked(p, call, node, values, List[Int](), dims)
        slope = _element_integral(p, call, node, values, slopes.slopes(0, 0, 1), plain, dims, made)
    var centred = _stacked(p, call, node, values, [_centre(p, low, high)], dims)
    var about = _element_integral(p, call, node, values, slopes.moment(0, 0), centred, dims, made)
    var to_low = -1
    var to_high = -1
    _in_limits(p, answer, about, slope, low, high, to_low, to_high)
    if ask_low:
        var shape_2 = p.shapes[values[a_at]]  # (a copy: the kit is written by sum_to)
        made.given[a_at] = p.sum_to(p.mul(to_low, g), shape_2)
    if ask_high:
        var shape_3 = p.shapes[values[b_at]]  # (a copy: the kit is written by sum_to)
        made.given[b_at] = p.sum_to(p.mul(to_high, g), shape_3)


def _element_integral(mut p: RuleProgram, call: RuleCall, node: _Node, values: List[Int], program: String, stack: Int, dims: List[Int],
                      mut made: _Pulled) raises -> Int:
    var again = _asked_again(call, node, values, program, stack)
    var called = p.call(call.name, again.args, again.members, dims)
    var value = p.output(called, 2, dims)
    _judged(p, value, p.output(called, 3, dims), made)
    return value


def _pull_series(mut p: RuleProgram, call: RuleCall, node: _Node, slopes: ProgramSlopes, values: List[Int], g: Int, needs: List[Bool],
                 mut made: _Pulled) raises:
    """nsum: the first terms by itself, the rest by its own formula."""
    var dims = call.out_shape.dims()
    var a_at = call.array(String("a"))
    var b_at = call.array(String("b"))
    var step_at = call.array(String("step"))
    var low = _broad(p, _array_of(p, call, node, values, String("a")), dims)
    var high = _broad(p, _array_of(p, call, node, values, String("b")), dims)
    var step = p.full(dims, Float32(1))
    if node.given(String("step")):
        step = _broad(p, _array_of(p, call, node, values, String("step")), dims)
    var most = 1048576
    if node.given(String("maxterms")):
        most = Int(json_schema_value(node.doc, json_member(node.doc, node.root, String("maxterms")), String("Session.function"),
                                     String("maxterms")).number)
    most = max(min(most, 1048576), 1)
    # (a series of more than `most` terms: fewer of them are summed one by one, and its tail begins where they end)
    var names: List[String] = [String("a"), String("b"), String("s"), String("m")]
    var count = p.full([1], Float32(min(most, _ENDLESS_TERMS)))
    var whole = p.full([1], Float32(most))
    # the last term summed one by one: the series' own, or term count - 1 (a quarter of a step beyond, so that rounding loses none)
    var ends = _formula(p, String("where(le(floor((b-a)/s)+1,m),b,a+(n-0.75)*s)"),
                        [String("a"), String("b"), String("s"), String("m"), String("n")], [low, high, step, whole, count], List[String]())[0]
    var rest = _formula(p, String("1-le(floor((b-a)/s)+1,m)"), names, [low, high, step, whole], List[String]())[0]  # 1: there is a tail
    var begins = _formula(p, String("where(r,a+n*s,a)"), [String("r"), String("a"), String("n"), String("s")], [rest, low, count, step],
                          List[String]())[0]
    var last = _formula(p, String("where(r,where(ge(b,3.4e38),b,a+s*floor((b-a)/s)),a)"),
                        [String("r"), String("a"), String("b"), String("s")], [rest, low, high, step], List[String]())[0]
    var finite = _formula(p, String("where(ge(b,3.4e38),0,1)"), [String("b")], [last], List[String]())[0]
    var held = p.pick(finite, last, begins)
    var pieces = _Series(low, step, ends, begins, last, held, rest, finite)
    if node.q >= 0 and needs[node.q]:
        var stack = _stacked(p, call, node, values, List[Int](), dims)
        var parts = List[Int]()
        for k in range(slopes.numbers - 1):  # small-loop(args' numbers)
            parts.append(p.mul(_series_sum(p, slopes.slopes(0, 1 + k, 1), stack, pieces, dims, most, made), g))
        _give_args(p, call, node, values, parts, made)
    if a_at >= 0 and needs[a_at]:
        var stack = _stacked(p, call, node, values, List[Int](), dims)
        var moved = _series_sum(p, slopes.slopes(0, 0, 1), stack, pieces, dims, most, made)
        var shape_4 = p.shapes[values[a_at]]  # (a copy: the kit is written by sum_to)
        made.given[a_at] = p.sum_to(p.mul(moved, g), shape_4)
    if step_at >= 0 and needs[step_at]:
        var stack = _stacked(p, call, node, values, [low], dims)
        var moved = p.div(_series_sum(p, slopes.moment(0, 0), stack, pieces, dims, most, made), step)
        var shape_5 = p.shapes[values[step_at]]  # (a copy: the kit is written by sum_to)
        made.given[step_at] = p.sum_to(p.mul(moved, g), shape_5)
    if b_at >= 0 and needs[b_at]:
        made.given[b_at] = p.full(p.dims(values[b_at]), Float32(0))


struct _Series(Copyable, Movable):
    """Where a series' parts begin and end, by element: a, the step, the end of the terms summed one by one, the first term of the tail
    and its last (infinite, or `held`, a number in its place), whether there is a tail and whether it ends."""
    var low: Int
    var step: Int
    var ends: Int
    var begins: Int
    var last: Int
    var held: Int
    var rest: Int
    var finite: Int

    def __init__(out self, low: Int, step: Int, ends: Int, begins: Int, last: Int, held: Int, rest: Int, finite: Int):
        self.low = low
        self.step = step
        self.ends = ends
        self.begins = begins
        self.last = last
        self.held = held
        self.rest = rest
        self.finite = finite


def _terms(mut p: RuleProgram, program: String, stack: Int, low: Int, high: Int, step: Int, dims: List[Int], most: Int) raises -> Int:
    """nsum of the terms from low to high, `most` at most: each added, whatever its sign."""
    var c = _Call()
    c.member(String("f"), rule_objective(String(""), program))
    c.array(String("a"), low)
    c.array(String("b"), high)
    c.array(String("step"), step)
    if stack >= 0:
        c.array(String("args"), stack)
    c.member(String("maxterms"), String(most))
    return p.call(String("integrate.nsum"), c.args, c.members, dims)


def _series_sum(mut p: RuleProgram, program: String, stack: Int, at: _Series, dims: List[Int], most: Int, mut made: _Pulled) raises -> Int:
    var first = _terms(p, program, stack, at.low, at.ends, at.step, dims, most + 1)
    # the tail: its integral over the step, and half of its first and of its last term
    var c = _Call()
    c.member(String("f"), rule_objective(String(""), program))
    c.array(String("a"), at.begins)
    c.array(String("b"), at.last)
    if stack >= 0:
        c.array(String("args"), stack)
    var called = p.call(String("integrate.tanhsinh"), c.args, c.members, dims)
    var under = p.output(called, 2, dims)
    _judged(p, p.mul(under, at.rest), p.mul(p.output(called, 3, dims), at.rest), made)
    var opening = _terms(p, program, stack, at.begins, at.begins, at.step, dims, 1)
    var closing = p.mul(_terms(p, program, stack, at.held, at.held, at.step, dims, 1), at.finite)
    var tail = p.add(p.div(under, at.step), p.scale(p.add(opening, closing), Float32(0.5)))
    return p.add(first, p.mul(tail, at.rest))


# ================================================================================================ the rule
def quadrature_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of a quadrature's rule for this node into `r`; False: no rule for these arguments."""
    var node = _Node()
    if not _opened(call, node):
        return False
    var elements = node.kind == "tanhsinh" or node.kind == "nsum"
    var asked = 0
    if node.kind == "tanhsinh":
        asked = 2  # (success, status, integral)
    if call.output != asked:
        return False
    if (rule_truth(node.doc, node.root, String("log")) or rule_truth(node.doc, node.root, String("complex_func"))
            or rule_truth(node.doc, node.root, String("preserve_shape")) or node.given(String("qrng"))):
        return False
    var slopes = ProgramSlopes(node.program)
    if slopes.numbers + slopes.values > _MOST_PROGRAM:
        return False
    var one = not (node.kind == "quad_vec" or node.kind == "fixed_quad" or node.kind == "cubature")
    if one and slopes.values != 1:
        return False
    if elements and slopes.numbers != 1 + _inputs_of(call, node):
        return False
    if not elements and slopes.numbers <= node.extra:
        return False
    # every array the call gave is one the rule hands on, and what it is asked in is what the module note names
    var limits = False
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        ref key = call.array_keys[k]
        if key == "args" or not r.wants(call.array_inputs[k]):
            continue
        if key == "points" or key == "wvar" or key == "wopts_chebmo" or key == "epsabs" or key == "epsrel" or key == "limit":
            return False
        limits = True
    if limits and not elements and node.kind != "approximate_taylor_polynomial":
        if not node.numbered or node.given(String("weight")) or (node.kind == "cubature" and node.given(String("points"))):
            return False
        if node.kind == "nquad" and call.array(String("ranges")) < 0:
            return False
    if node.kind == "cubature" or node.kind == "qmc_quad" or elements:
        var arrays: List[String] = [String("a"), String("b"), String("step")]
        for k in range(3):  # small-loop(the limits, and a series' step)
            var numbers = List[Float64]()
            if (call.array(arrays[k]) < 0 and node.given(arrays[k])
                    and not rule_numbers(node.doc, node.root, arrays[k], numbers)):
                return False
    var values = List[Int]()
    for i in range(len(call.in_shapes)):  # small-loop(the node's inputs)
        values.append(r.keep_input(i))
    var answer = r.keep_answer()
    var g = r.gradient()
    var needs = r.needs.copy()
    var pulled = _pull(r.backward, call, node, slopes, _floats(r.backward, call, values), answer, g, needs)
    for i in range(len(values)):  # small-loop(the node's inputs)
        if pulled.given[i] >= 0:
            r.give(i, pulled.given[i])
    # the guard: the same integrals from a gradient of 1
    var there = List[Int]()
    for i in range(len(values)):  # small-loop(the node's inputs)
        there.append(i)
    var ones = r.guard.full(call.out_shape.dims(), Float32(1))
    var seen = _pull(r.guard, call, node, slopes, _floats(r.guard, call, there), r.n, ones, needs)
    var flags = seen.flags.copy()
    for i in range(len(values)):  # small-loop(as above)
        if seen.given[i] >= 0:
            var line = r.guard.line(seen.given[i])
            var itself = r.guard.sub(line, line)
            var none = r.guard.number(itself, Float32(0))
            flags.append(r.guard.worst(r.guard.compare(RULE_NE, itself, none)))
    var bad = r.bad_answer(False)
    flags.append(r.guard.worst(bad))
    var each = List[Int]()
    for k in range(len(flags)):  # small-loop(the conditions)
        each.append(r.guard.reshape(flags[k], [1]))
    var all = r.guard.join(each, 0)
    r.refuse_if(all, String(_ESTIMATE_WORDS))
    return True


def _floats(mut p: RuleProgram, call: RuleCall, inputs: List[Int]) raises -> List[Int]:
    """The node's inputs as floating-point numbers."""
    var made = List[Int]()
    for i in range(len(inputs)):  # small-loop(the node's inputs)
        made.append(p.values(inputs[i], call.in_ids[i]))
    return made^
