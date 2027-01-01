# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EXPRESSIONS OF A SYSTEM OF EQUATIONS: nodes of a graph, each an operation of a saved program's language (the record's own codes,
usermodel/lower.mojo), a number, a symbol, the derivative of a symbol in time, or the time. A node stands behind what it is made of, and may be
part of many. Host, once a call over a model's equations, never over data; no state.

WHAT IS FOLDED WHERE A NODE IS MADE (`Pool.made`): an operation or a function of numbers, in float64, where its value is finite; x + 0, x - 0, 1 x,
x / 1, x ** 1, x ** 0, 0 x, 0 / x; a sign taken twice. So a program holds no operation whose operands are all numbers. The rest of its
simplification, a repeated value computed once, is the library's own pass (equations/compiled.mojo).

THE LINEAR RULE (`Pool.linear`, `Pool.never_zero`). An equation 0 = r is solved for an unknown u where r = a u + b with a and b free of u, and a is
not 0. That is read from a's number, where it holds numbers alone and symbols whose number is given (beyond 1e-9 of the terms it is the difference
of, so that what cancels but for rounding is 0), else from its sign, that of each symbol being given (an exponential, 1 + x ** 2, or m (1 + x ** 2)
with m above 0). Which numbers and signs the parameters have is the caller's to say (equations/compiled.mojo THE PIVOTS). Then u = -b / a.

FOR A DERIVATIVE OF AN EQUATION IN TIME (an index reduction): `order` gives the nodes of an expression behind what they are made of, `made` makes the
new ones folded, `symbol` and `rate` are x and D(x), and there is no node for a second derivative: that is a new symbol's rate."""
from std.memory import bitcast
from core.d64_math import dcospi, dsinpi
from core.d64_words import dexp, dlog, dpow, dsqrt64, dv, dw
from core.float_text import schema_float_repr
from core.special_d64 import sd_erf
from usermodel.lower import (
    _OPS_ABS, _OPS_ADD, _OPS_COS, _OPS_DIV, _OPS_ERF, _OPS_EXP, _OPS_LOG, _OPS_MAXIMUM, _OPS_MINIMUM, _OPS_MUL, _OPS_POW, _OPS_RELU, _OPS_SIGMOID,
    _OPS_SIN, _OPS_SOFTPLUS, _OPS_SQRT, _OPS_SUB, _OPS_TANH,
)

#: what is no operation: a number; symbol `a`; the derivative of symbol `a` in time; the time
comptime EX_LEAF = 1000
comptime EX_NUMBER = 1000
comptime EX_SYMBOL = 1001
comptime EX_RATE = 1002
comptime EX_TIME = 1003

#: a coefficient below this part of the terms it is made of is a difference that rounding left
comptime _CANCELS = 1e-9
#: a sum of two numbers below this part of them is what their own roundings left (0.1 * 3 - 0.3): 0
comptime _ROUNDED = 1e-14
comptime _LARGEST = 1.7976931348623157e308
#: the longest text of an expression
comptime _MOST_TEXT = 4000
comptime _PI = 3.141592653589793


def function_names() -> List[String]:
    """The functions of one value, in the order of `function_codes`; `minimum` and `maximum`, of two, behind them."""
    var names: List[String] = ["exp", "log", "sqrt", "sin", "cos", "tanh", "sigmoid", "softplus", "abs", "relu", "erf", "minimum", "maximum"]
    return names^


def function_codes() -> List[Int]:
    var codes: List[Int] = [_OPS_EXP, _OPS_LOG, _OPS_SQRT, _OPS_SIN, _OPS_COS, _OPS_TANH, _OPS_SIGMOID, _OPS_SOFTPLUS, _OPS_ABS, _OPS_RELU, _OPS_ERF,
                            _OPS_MINIMUM, _OPS_MAXIMUM]
    return codes^


def function_name(code: Int) -> String:
    """The name of a function's operation; "" for the arithmetic."""
    var codes = function_codes()
    var names = function_names()
    for k in range(len(codes)):  # small-loop(the few functions)
        if codes[k] == code:
            return names[k].copy()
    return String("")


def is_of_two(op: Int) -> Bool:
    """Whether an operation takes two values."""
    return (op == _OPS_ADD or op == _OPS_SUB or op == _OPS_MUL or op == _OPS_DIV or op == _OPS_POW or op == _OPS_MINIMUM or op == _OPS_MAXIMUM)


def unknown_code(symbol: Int, rate: Bool) -> Int:
    """A symbol, or its derivative, as one number: what an equation is solved for."""
    return 2 * symbol + (1 if rate else 0)


@fieldwise_init
struct Node(ImplicitlyCopyable, Movable):
    """One node: its operation or leaf, its operands (-1: none; of a leaf the symbol), a number's value."""

    var op: Int
    var a: Int
    var b: Int
    var value: Float64

    def is_leaf(self) -> Bool:
        return self.op >= EX_LEAF

    def unknown(self) -> Int:
        """`unknown_code` of a symbol or of a derivative; -1 for every other node."""
        if self.op == EX_SYMBOL or self.op == EX_RATE:
            return unknown_code(self.a, self.op == EX_RATE)
        return -1


struct Pool(Movable):
    """The nodes, and for each the scratch words of one walk."""

    var nodes: List[Node]
    var _seen: List[Int]
    var _turn: Int
    var _first: List[Int]
    var _second: List[Int]
    var _value: List[Float64]
    var _size: List[Float64]

    def __init__(out self):
        self.nodes = List[Node]()
        self._seen = List[Int]()
        self._turn = 0
        self._first = List[Int]()
        self._second = List[Int]()
        self._value = List[Float64]()
        self._size = List[Float64]()

    # ---------------------------------------------------------------- nodes made

    def put(mut self, op: Int, a: Int, b: Int, value: Float64) -> Int:
        """One more node, as it is said; its place."""
        self.nodes.append(Node(op, a, b, value))
        self._seen.append(0)
        self._first.append(-1)
        self._second.append(-1)
        self._value.append(0.0)
        self._size.append(0.0)
        return len(self.nodes) - 1

    def number(mut self, value: Float64) -> Int:
        return self.put(EX_NUMBER, -1, -1, value)

    def symbol(mut self, which: Int) -> Int:
        return self.put(EX_SYMBOL, which, -1, 0.0)

    def rate(mut self, which: Int) -> Int:
        return self.put(EX_RATE, which, -1, 0.0)

    def is_number(self, k: Int, value: Float64) -> Bool:
        return self.nodes[k].op == EX_NUMBER and self.nodes[k].value == value

    def minus(mut self, a: Int) -> Int:
        var less = self.number(-1.0)
        return self.made(_OPS_MUL, less, a)

    def made(mut self, op: Int, a: Int, b: Int) -> Int:
        """An operation, folded where the module note says; its place. `b` is -1 for a function of one value."""
        var x = self.nodes[a]
        if b < 0:
            if x.op == EX_NUMBER:
                var value = _of_one(op, x.value)
                if abs(value) <= _LARGEST:
                    return self.number(value)
            return self.put(op, a, -1, 0.0)
        var y = self.nodes[b]
        if x.op == EX_NUMBER and y.op == EX_NUMBER:
            var value = _of_two(op, x.value, y.value)
            if (op == _OPS_ADD or op == _OPS_SUB) and abs(value) <= _ROUNDED * (abs(x.value) + abs(y.value)):
                value = 0.0
            if abs(value) <= _LARGEST:
                return self.number(value)
            return self.put(op, a, b, 0.0)
        if op == _OPS_ADD:
            if self.is_number(a, 0.0):
                return b
            if self.is_number(b, 0.0):
                return a
        elif op == _OPS_SUB:
            if self.is_number(b, 0.0):
                return a
            if self.is_number(a, 0.0):
                return self.minus(b)
        elif op == _OPS_MUL:
            if self.is_number(a, 0.0) or self.is_number(b, 0.0):
                return self.number(0.0)
            if self.is_number(a, 1.0):
                return b
            if self.is_number(b, 1.0):
                return a
            if y.op == EX_NUMBER:  # (a number stands first)
                return self.made(_OPS_MUL, b, a)
            if x.op == EX_NUMBER and y.op == _OPS_MUL and self.nodes[y.a].op == EX_NUMBER:
                var both = self.number(x.value * self.nodes[y.a].value)
                return self.made(_OPS_MUL, both, y.b)
            if self.is_number(a, -1.0) and y.op == _OPS_SUB:
                return self.put(_OPS_SUB, y.b, y.a, 0.0)
        elif op == _OPS_DIV:
            if self.is_number(b, 1.0) or (self.is_number(a, 0.0) and not self.is_number(b, 0.0)):
                return a
        elif op == _OPS_POW:
            if self.is_number(b, 1.0):
                return a
            if self.is_number(b, 0.0):
                return self.number(1.0)
        return self.put(op, a, b, 0.0)

    # ---------------------------------------------------------------- walks

    def order(mut self, root: Int) -> List[Int]:
        """The nodes `root` is made of, each once and behind what it is made of; `root` the last."""
        self._turn += 1
        var found = List[Int]()
        var waits: List[Int] = [root]
        while len(waits) > 0:  # driver-loop: over an expression's nodes
            var k = waits[len(waits) - 1]
            var ready = True
            if self._seen[k] != self._turn:
                var n = self.nodes[k]
                if not n.is_leaf():
                    if n.b >= 0 and self._seen[n.b] != self._turn:
                        waits.append(n.b)
                        ready = False
                    if self._seen[n.a] != self._turn:
                        waits.append(n.a)
                        ready = False
                if ready:
                    self._seen[k] = self._turn
                    found.append(k)
            if ready:
                _ = waits.pop()
        return found^

    def replaced(mut self, root: Int, given: List[Int]) -> Int:
        """`root` with each unknown u (`unknown_code`) that has an expression given[u] >= 0 in its place."""
        var order = self.order(root)
        for e in range(len(order)):  # driver-loop: over an expression's nodes
            var k = order[e]
            var n = self.nodes[k]
            var made = k
            if n.is_leaf():
                var u = n.unknown()
                if u >= 0 and given[u] >= 0:
                    made = given[u]
            else:
                var a = self._first[n.a]
                var b = self._first[n.b] if n.b >= 0 else -1
                if a != n.a or b != n.b:
                    made = self.made(n.op, a, b)
            self._first[k] = made
        return self._first[root]

    def linear(mut self, root: Int, unknown: Int, mut slope: Int, mut rest: Int) -> Bool:
        """`root` as slope u + rest, both free of the unknown u; slope -1: `root` does not hold it. False: `root` is not of that form."""
        var order = self.order(root)
        for e in range(len(order)):  # driver-loop: over an expression's nodes
            var k = order[e]
            var n = self.nodes[k]
            var along = -1
            var left = k
            if n.is_leaf():
                if n.unknown() == unknown:
                    along = self.number(1.0)
                    left = self.number(0.0)
            else:
                var sa = self._first[n.a]
                var sb = self._first[n.b] if n.b >= 0 else -1
                var ra = self._second[n.a]
                var rb = self._second[n.b] if n.b >= 0 else -1
                if sa < 0 and sb < 0:
                    if ra != n.a or rb != n.b:  # (the unknown cancelled in a part of it)
                        left = self.made(n.op, ra, rb)
                else:
                    if n.op == _OPS_ADD or n.op == _OPS_SUB:
                        left = self.made(n.op, ra, rb)
                        if sb < 0:
                            along = sa
                        elif sa < 0:
                            along = sb if n.op == _OPS_ADD else self.minus(sb)
                        else:
                            along = self.made(n.op, sa, sb)
                    elif n.op == _OPS_MUL and (sa < 0 or sb < 0):
                        left = self.made(_OPS_MUL, ra, rb)
                        along = self.made(_OPS_MUL, sa, rb) if sa >= 0 else self.made(_OPS_MUL, ra, sb)
                    elif n.op == _OPS_DIV and sb < 0:
                        left = self.made(_OPS_DIV, ra, rb)
                        along = self.made(_OPS_DIV, sa, rb)
                    else:
                        return False
                    if self.is_number(along, 0.0):
                        along = -1
            self._first[k] = along
            self._second[k] = left
        slope = self._first[root]
        rest = self._second[root]
        return True

    def never_zero(mut self, root: Int, numbers: List[Float64], signs: List[Int]) -> Bool:
        """THE LINEAR RULE's word on a coefficient (module note). `numbers`: of each symbol its number, NaN where it has none; `signs`: its sign, as
        `_sign_of` says one, 0 where it is not known."""
        var order = self.order(root)
        for e in range(len(order)):  # driver-loop: over an expression's nodes
            var k = order[e]
            var n = self.nodes[k]
            if n.is_leaf():
                var value = n.value
                if n.op == EX_SYMBOL:
                    value = numbers[n.a]
                elif n.op != EX_NUMBER:
                    value = no_number()
                self._value[k] = value
                self._size[k] = abs(value)
                self._first[k] = signs[n.a] if n.op == EX_SYMBOL else (0 if value != value or value == 0.0 else (2 if value > 0.0 else -2))
                continue
            var x = self._value[n.a]
            var y = self._value[n.b] if n.b >= 0 else 0.0
            self._value[k] = _of_two(n.op, x, y) if n.b >= 0 else _of_one(n.op, x)
            self._size[k] = abs(self._value[k])
            if n.op == _OPS_ADD or n.op == _OPS_SUB:
                self._size[k] = self._size[n.a] + self._size[n.b]
            elif n.op == _OPS_MUL:
                self._size[k] = self._size[n.a] * self._size[n.b]
            elif n.op == _OPS_DIV and y != 0.0:
                self._size[k] = self._size[n.a] / abs(y)
            self._first[k] = _sign_of(n.op, self._first[n.a], self._first[n.b] if n.b >= 0 else 0, n.a == n.b,
                                      self.nodes[n.b].value if n.b >= 0 and self.nodes[n.b].op == EX_NUMBER else 0.5)
        var found = self._value[root]
        if found == found:
            return abs(found) > _CANCELS * self._size[root] and abs(found) <= _LARGEST
        return abs(self._first[root]) == 2

    def unknowns(mut self, root: Int) -> List[Int]:
        """The symbols and the derivatives `root` holds (`unknown_code`), each once, in the order they stand."""
        var order = self.order(root)
        var found = List[Int]()
        for e in range(len(order)):  # driver-loop: over an expression's nodes
            var u = self.nodes[order[e]].unknown()
            if u < 0:
                continue
            var known = False
            for k in range(len(found)):  # small-loop(an equation's symbols)
                known = known or found[k] == u
            if not known:
                found.append(u)
        return found^

    def text(mut self, root: Int, names: List[String], time: String) -> String:
        """`root` as the text that says it (equations/parse.mojo reads it back); "..." for a part that is too long to say."""
        var order = self.order(root)
        var said = Dict[Int, String]()
        for e in range(len(order)):  # driver-loop: over an expression's nodes
            var k = order[e]
            var n = self.nodes[k]
            var one: String
            var binds = 9  # how tightly it holds together: a sum 1, a product 2, a sign 3, a power 4
            try:
                if n.op == EX_NUMBER:
                    one = number_text(n.value)
                    binds = 3 if n.value < 0.0 else 9
                elif n.op == EX_SYMBOL:
                    one = names[n.a].copy()
                elif n.op == EX_RATE:
                    one = "D(" + names[n.a] + ")"
                elif n.op == EX_TIME:
                    one = time.copy()
                else:
                    var name = function_name(n.op)
                    if name.byte_length() > 0:
                        one = name + "(" + said[n.a] + ((", " + said[n.b]) if n.b >= 0 else String("")) + ")"
                    elif n.op == _OPS_ADD or n.op == _OPS_SUB:
                        binds = 1
                        one = said[n.a] + (" + " if n.op == _OPS_ADD else " - ") + _held(said[n.b], self._first[n.b], 2)
                    elif n.op == _OPS_POW:
                        binds = 4
                        one = _held(said[n.a], self._first[n.a], 5) + " ** " + _held(said[n.b], self._first[n.b], 4)
                    elif n.op == _OPS_MUL and self.is_number(n.a, -1.0):
                        binds = 3
                        one = "-" + _held(said[n.b], self._first[n.b], 3)
                    else:
                        binds = 2
                        one = (_held(said[n.a], self._first[n.a], 2) + (" * " if n.op == _OPS_MUL else " / ")
                               + _held(said[n.b], self._first[n.b], 3))
            except:  # (every operand was said before)
                one = String("...")
            if one.byte_length() > _MOST_TEXT:
                one = String("...")
                binds = 9
            self._first[k] = binds
            said[k] = one^
        return said.get(root, String("..."))


def _held(text: String, binds: Int, least: Int) -> String:
    return text.copy() if binds >= least else "(" + text + ")"


def number_text(value: Float64) -> String:
    """A number as Python writes it, a whole one without its point."""
    if value == value and abs(value) < 1e15 and Float64(Int(value)) == value:
        return String(Int(value))
    return schema_float_repr(value)


def no_number() -> Float64:
    """What stands where a symbol has no number: a NaN."""
    return bitcast[DType.float64](UInt64(0x7FF8000000000000))


def _of_two(op: Int, x: Float64, y: Float64) -> Float64:
    """An operation of two numbers in float64; of no number, none (minimum and maximum too)."""
    if x != x or y != y:
        return no_number()
    if op == _OPS_ADD:
        return x + y
    if op == _OPS_SUB:
        return x - y
    if op == _OPS_MUL:
        return x * y
    if op == _OPS_DIV:
        return x / y
    if op == _OPS_MINIMUM:
        return x if x <= y else y
    if op == _OPS_MAXIMUM:
        return x if x >= y else y
    if abs(y) <= 64.0 and y == Float64(Int(y)):  # (a whole power is its products, of a negative base too)
        var made = 1.0
        for _ in range(abs(Int(y))):  # small-loop(at most 64 factors)
            made *= x
        return made if y >= 0.0 else 1.0 / made
    return dv(dpow(dw(x), dw(y))) if x > 0.0 else no_number()


def _of_one(op: Int, x: Float64) -> Float64:
    """A function of one number, by the library's own float64 bodies, so the word is the same on every host: what stands in a program for a function
    of a number, right far beyond the float32 the program computes in. None where the function has none."""
    if x != x:
        return x
    if op == _OPS_EXP:
        return dv(dexp(dw(x)))
    if op == _OPS_LOG:
        return dv(dlog(dw(x))) if x > 0.0 else no_number()
    if op == _OPS_SQRT:
        return dsqrt64(x) if x >= 0.0 else no_number()
    if op == _OPS_SIN:
        return dv(dsinpi(dw(x / _PI)))
    if op == _OPS_COS:
        return dv(dcospi(dw(x / _PI)))
    if op == _OPS_SIGMOID:
        return 1.0 / (1.0 + dv(dexp(dw(-x))))
    if op == _OPS_SOFTPLUS:
        if x > 0.0:
            return x + dv(dlog(dw(1.0 + dv(dexp(dw(-x))))))
        var small = dv(dexp(dw(x)))
        if small < 1e-3:  # (1 + small would round it away)
            return small * (1.0 - small * (0.5 - small * (1.0 / 3.0 - small * 0.25)))
        return dv(dlog(dw(1.0 + small)))
    if op == _OPS_ABS:
        return abs(x)
    if op == _OPS_RELU:
        return x if x > 0.0 else 0.0
    if op == _OPS_ERF:
        return dv(sd_erf(dw(x)))
    if op != _OPS_TANH:
        return no_number()
    if abs(x) > 20.0:
        return 1.0 if x > 0.0 else -1.0
    if abs(x) < 1e-3:  # (what follows would be a difference of near numbers)
        return x * (1.0 - x * x * (1.0 / 3.0 - x * x * (2.0 / 15.0)))
    var twice = dv(dexp(dw(2.0 * x)))
    return (twice - 1.0) / (twice + 1.0)


def _sign_of(op: Int, a: Int, b: Int, same: Bool, power: Float64) -> Int:
    """A value's sign from its operands': 2 above 0, 1 not below, 0 not known, -1 not above, -2 below. `power`: the number b is, 1/2 for none."""
    if op == _OPS_SUB:
        return _sign_of(_OPS_ADD, a, -b, False, power)
    if op == _OPS_ADD:
        if a >= 1 and b >= 1:
            return max(a, b)
        return min(a, b) if a <= -1 and b <= -1 else 0
    if op == _OPS_MUL or op == _OPS_DIV:
        if same:
            return 2 if abs(a) == 2 else 1
        if a == 0 or b == 0:
            return 0
        var strict = 2 if abs(a) == 2 and abs(b) == 2 else 1
        return strict if (a > 0) == (b > 0) else -strict
    if op == _OPS_EXP or op == _OPS_SIGMOID or op == _OPS_SOFTPLUS:
        return 2
    if op == _OPS_ABS:
        return 2 if abs(a) == 2 else 1
    if op == _OPS_SQRT or op == _OPS_RELU:
        return 2 if a == 2 else 1
    if op == _OPS_TANH or op == _OPS_ERF:
        return a
    if op == _OPS_POW:
        if a == 2 or power == 0.0:
            return 2
        var even = abs(power) < 1e9 and Float64(2 * (Int(power) // 2)) == power
        return (2 if abs(a) == 2 else 1) if even else 0
    if op == _OPS_MINIMUM or op == _OPS_MAXIMUM:
        return a if a == b else 0
    return 0
