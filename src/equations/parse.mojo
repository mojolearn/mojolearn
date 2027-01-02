# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN EQUATION READ FROM ITS TEXT, "mass * D(velocity) == -stiffness * position": how every language states one. Numbers, names (with dots: a part of
a component), + - * / and ** (or ^), a sign, parentheses, the functions of equations/expr.mojo, D(x) for the derivative of a state in time.
The binding is Python's: a power before a sign before a product before a sum, powers from the right, the others from the left.

Read by precedence with two stacks (E. W. Dijkstra's shunting yard), so no function calls itself. Host, once an equation; no state."""
from core.float_text import decimal_read
from equations.expr import EX_TIME, Pool, function_codes, function_name, function_names
from usermodel.lower import _OPS_ADD, _OPS_DIV, _OPS_MAXIMUM, _OPS_MINIMUM, _OPS_MUL, _OPS_POW, _OPS_SUB

#: what waits on the stack beside the operations: a sign, a parenthesis, one of a function (behind the function's code)
comptime _SIGN = -1
comptime _OPEN = -2


def is_name_start(b: UInt8) -> Bool:
    return (b >= 65 and b <= 90) or (b >= 97 and b <= 122) or b == 95


def is_digit(b: UInt8) -> Bool:
    return b >= 48 and b <= 57


def name_end(bytes: Span[UInt8, _], first: Int) -> Int:
    """Where the name that begins at `first` ends: letters, digits and "_", its parts joined by dots."""
    var at = first
    while at < len(bytes):  # small-loop(a name)
        if is_name_start(bytes[at]) or is_digit(bytes[at]):
            at += 1
        elif bytes[at] == 46 and at + 1 < len(bytes) and is_name_start(bytes[at + 1]):
            at += 1
        else:
            break
    return at


def _binds(op: Int) -> Int:
    if op == _SIGN:
        return 3
    if op == _OPS_POW:
        return 4
    return 2 if op == _OPS_MUL or op == _OPS_DIV else 1


struct _Yard(Movable):
    """The two stacks of one expression."""

    var values: List[Int]
    var waits: List[Int]
    var counts: List[Int]  # of each parenthesis that waits, the commas in it

    def __init__(out self):
        self.values = List[Int]()
        self.waits = List[Int]()
        self.counts = List[Int]()

    def apply(mut self, mut pool: Pool):
        """The last operation that waits, made of the last values."""
        var op = self.waits.pop()
        var b = self.values.pop()
        if op == _SIGN:
            self.values.append(pool.minus(b))
            return
        var a = self.values.pop()
        self.values.append(pool.made(op, a, b))

    def close(mut self, mut pool: Pool):
        """Every operation that waits since the last parenthesis."""
        while len(self.waits) > 0 and self.waits[len(self.waits) - 1] != _OPEN:  # small-loop(the operations that wait)
            self.apply(pool)


def side_read(mut pool: Pool, text: String, names: Dict[String, Int], rated: List[Bool], time: String, what: String) raises -> Int:
    """The expression a text says over the symbols `names`; its place. `rated`: whether the derivative of each may be asked; `what` opens a refusal."""
    var bytes = text.as_bytes()
    var n = len(bytes)
    var codes = function_codes()
    var called = function_names()
    var yard = _Yard()
    var functions = List[Int]()  # the function of each parenthesis that waits, 0 for none
    var wants = True  # a value, not an operation, comes next
    var at = 0
    while at < n:  # driver-loop: over an equation's characters
        var b = bytes[at]
        if b == 32 or (b >= 9 and b <= 13):
            at += 1
            continue
        if is_digit(b) or (b == 46 and at + 1 < n and is_digit(bytes[at + 1])):
            var last = at
            while last < n and (is_digit(bytes[last]) or bytes[last] == 46):  # small-loop(a number)
                last += 1
            if last < n and (bytes[last] == 101 or bytes[last] == 69):
                var more = last + 1
                if more < n and (bytes[more] == 43 or bytes[more] == 45):
                    more += 1
                if more < n and is_digit(bytes[more]):
                    last = more
                    while last < n and is_digit(bytes[last]):  # small-loop(its exponent)
                        last += 1
            var value = 0.0
            var whole = decimal_read(bytes[at:last], value)
            if not wants or not whole or abs(value) > 1.7976931348623157e308:
                raise _unread(what, text, at)
            yard.values.append(pool.number(value))
            wants = False
            at = last
            continue
        if is_name_start(b):
            var last = name_end(bytes, at)
            var name = String(from_utf8=bytes[at:last])
            if not wants:
                raise _unread(what, text, at)
            var next = last
            while next < n and bytes[next] == 32:  # small-loop(spaces)
                next += 1
            if next < n and bytes[next] == 40:  # "("
                if name == "D":
                    at = _rate_read(pool, yard, bytes, next + 1, names, rated, what)
                    wants = False
                    continue
                var code = 0
                for k in range(len(called)):  # small-loop(the few functions)
                    if called[k] == name:
                        code = codes[k]
                if code == 0:
                    raise Error("ValueError: " + what + ": '" + name + "' is no function of an equation: the functions are D, " + ", ".join(called)
                                + "; write a product with *")
                yard.waits.append(_OPEN)
                yard.counts.append(0)
                functions.append(code)
                at = next + 1
                continue
            if name == time:
                yard.values.append(pool.put(EX_TIME, -1, -1, 0.0))
            else:
                var which = names.get(name, -1)
                if which < 0:
                    raise Error("ValueError: " + what + ": nothing is called '" + name + "': declare it with state, parameter or variable")
                yard.values.append(pool.symbol(which))
            wants = False
            at = last
            continue
        if b == 40:
            if not wants:
                raise _unread(what, text, at)
            yard.waits.append(_OPEN)
            yard.counts.append(0)
            functions.append(0)
            at += 1
            continue
        if b == 41 or b == 44:  # ")" or ","
            if wants or len(functions) == 0:
                raise _unread(what, text, at)
            yard.close(pool)
            var code = functions[len(functions) - 1]
            at += 1
            if b == 44:
                if code == 0:
                    raise _unread(what, text, at - 1)
                yard.counts[len(yard.counts) - 1] += 1
                wants = True
                continue
            _ = yard.waits.pop()
            _ = functions.pop()
            var commas = yard.counts.pop()
            if code == 0:
                continue
            var two = code == _OPS_MINIMUM or code == _OPS_MAXIMUM
            if commas != (1 if two else 0):
                raise Error("ValueError: " + what + ": " + function_name(code) + " takes " + ("two values" if two else "one value"))
            var second = yard.values.pop() if two else -1
            var first = yard.values.pop()
            yard.values.append(pool.made(code, first, second))
            continue
        if wants and (b == 45 or b == 43):  # a sign
            if b == 45:
                yard.waits.append(_SIGN)
            at += 1
            continue
        var op = 0
        var long = 1
        if b == 43:
            op = _OPS_ADD
        elif b == 45:
            op = _OPS_SUB
        elif b == 47:
            op = _OPS_DIV
        elif b == 94:
            op = _OPS_POW
        elif b == 42:
            op = _OPS_MUL
            if at + 1 < n and bytes[at + 1] == 42:
                op = _OPS_POW
                long = 2
        if op == 0 or wants:
            raise _unread(what, text, at)
        while len(yard.waits) > 0:  # small-loop(the operations that bind as tightly)
            var top = yard.waits[len(yard.waits) - 1]
            if top == _OPEN or _binds(top) < _binds(op) or (op == _OPS_POW and top == _OPS_POW):
                break
            yard.apply(pool)
        yard.waits.append(op)
        wants = True
        at += long
    if wants or len(functions) > 0:
        raise Error("ValueError: " + what + ": '" + text + "' ends before its expression does")
    yard.close(pool)
    return yard.values[0]


def _rate_read(mut pool: Pool, mut yard: _Yard, bytes: Span[UInt8, _], first: Int, names: Dict[String, Int], rated: List[Bool], what: String) raises -> Int:
    """The name and the ")" of a D(..) whose "(" stands before `first`; where it ends."""
    var n = len(bytes)
    var at = first
    while at < n and bytes[at] == 32:  # small-loop(spaces)
        at += 1
    var last = name_end(bytes, at) if at < n and is_name_start(bytes[at]) else at
    var end = last
    while end < n and bytes[end] == 32:  # small-loop(spaces)
        end += 1
    if last == at or end >= n or bytes[end] != 41:
        raise Error("ValueError: " + what + ": D takes the name of a state alone: for a second derivative declare the first one as a state")
    var name = String(from_utf8=bytes[at:last])
    var which = names.get(name, -1)
    if which < 0:
        raise Error("ValueError: " + what + ": nothing is called '" + name + "': declare it with state")
    if not rated[which]:
        raise Error("ValueError: " + what + ": '" + name + "' is no state, so it has no derivative here: declare it with state")
    yard.values.append(pool.rate(which))
    return end + 1


def _unread(what: String, text: String, at: Int) -> Error:
    """The refusal of a text at its character `at`."""
    return Error("ValueError: " + what + ": '" + text + "' cannot be read from its character " + String(at + 1) + " on: an equation is written as "
                 + "'m * D(v) == -k * x'")


def sides_of(text: String, what: String) raises -> List[String]:
    """The two sides of an equation."""
    var parts = text.split("==")
    if len(parts) != 2:
        raise Error("ValueError: " + what + ": '" + text + "' is no equation: write its two sides with one == between them")
    var sides: List[String] = [String(parts[0]), String(parts[1])]
    return sides^
