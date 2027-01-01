# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SHAPE SAID AS AN EXPRESSION (lane w1428): the `rule` of an answer where no word of catalog/answer_shapes.mojo says it, and the `must` of
an argument, a truth of the call without which the operation refuses it. Written as Python writes it, so that whoever reads the entry can work
it out too (src/core/schema/call_facts.tsv; tools/ops/gen_catalog.py `read_expression` takes the same language):

  x                an array argument's shape: a tuple of whole numbers; None where the call leaves it out. Of an argument that takes a list of
                   arrays, each one's, for broadcast and joined
  n                any other name: the length that the symbol n has in the call's shapes
  call.axis        what the call gives its argument axis, or has by default: a number, a word, a list, None
  x[0]  x[-1]  x[1:]  x[:-2]    cut as Python cuts a tuple
  [n, k // 2]  a + b  [3] * 2   a tuple of lengths; two of them one behind the other; one repeated
  + - * // %   == != < <= > >=   is None   is not None   and or not   a if c else b
  len(x) count(x) min max       how many axes; how many numbers; the least and the largest
  broadcast(x, y)               the shape that they broadcast to, one that is None left out
  broadcasts(x, y)              whether they do
  stretches(x, y)               whether x broadcasts to y's own shape
  without(x, axis, keep)        x without the axis, or the axes of a list, every one where axis is None; where keep is true an axis of 1 there
  along(x, axis, n)             x with that axis n long; [n] where axis is None
  placed(x, axis, y)            x with the axes y in the place of that axis
  squeezed(x)                   x without its axes of 1
  joined(x, axis)               the arrays of a list one behind another along axis, which agree on every other

WHAT IS NOT KNOWN stays unknown: the shape of an array that no step could say, a number that is not whole, a symbol without a length. A value
that the operation would refuse (two shapes that do not broadcast, an axis that is none) is kept as its words, and raised only where the
answer depends on it: of "a if c else b" the other side is not.

Serial by nature: one short text. Host work. No state."""
from catalog.answer_shapes import broadcast_shapes, shape_text
from catalog.call_numbers import CallNumbers

#: what a value is
comptime SHAPE_NONE = 0
comptime SHAPE_NUMBER = 1
comptime SHAPE_TUPLE = 2
comptime SHAPE_WORD = 3
comptime SHAPE_UNKNOWN = 4
#: the shapes of an argument that takes a list of arrays
comptime SHAPE_SEVERAL = 5
#: words that the operation refuses in
comptime SHAPE_REFUSED = 6

#: how tightly each operator binds, as Python has it
comptime _IF = 1
comptime _OR = 2
comptime _AND = 3
comptime _NOT = 4
comptime _COMPARED = 5
comptime _ADDED = 6
comptime _TIMES = 7
comptime _MINUS = 8


struct ShapeValue(Copyable, Movable):
    """A value of an expression: `kind` one of the seven above."""
    var kind: Int
    var number: Int
    var dims: List[Int]
    var word: String
    var several: List[List[Int]]

    def __init__(out self, kind: Int, number: Int = 0):
        self.kind = kind
        self.number = number
        self.dims = List[Int]()
        self.word = String("")
        self.several = List[List[Int]]()


def _shape_of(var dims: List[Int]) -> ShapeValue:
    var value = ShapeValue(SHAPE_TUPLE)
    value.dims = dims^
    return value^


def _told(kind: Int, word: String) -> ShapeValue:
    var value = ShapeValue(kind)
    value.word = word.copy()
    return value^


def _truth(holds: Bool) -> ShapeValue:
    return ShapeValue(SHAPE_NUMBER, 1 if holds else 0)


struct ShapeScope(Movable):
    """What the names of one call's expressions stand for: its array arguments, and the symbols of its shapes."""
    var arrays: List[String]
    var shapes: List[ShapeValue]
    var symbols: List[String]
    var lengths: List[Int]

    def __init__(out self):
        self.arrays = List[String]()
        self.shapes = List[ShapeValue]()
        self.symbols = List[String]()
        self.lengths = List[Int]()

    def put(mut self, name: String, value: ShapeValue):
        self.arrays.append(name.copy())
        self.shapes.append(value.copy())

    def named(self, name: String) -> ShapeValue:
        for k in range(len(self.arrays)):  # small-loop(one call's arrays)
            if self.arrays[k] == name:
                return self.shapes[k].copy()
        for k in range(len(self.symbols)):  # small-loop(one call's symbols)
            if self.symbols[k] == name and self.lengths[k] >= 0:
                return ShapeValue(SHAPE_NUMBER, self.lengths[k])
        return ShapeValue(SHAPE_UNKNOWN)


def is_shape_expression(rule: String) -> Bool:
    """Whether a rule is an expression and no word of catalog/answer_shapes.mojo, which is letters and "_" alone."""
    return rule.find("[") >= 0 or rule.find("(") >= 0 or rule.find(" ") >= 0 or rule.find(".") >= 0


def _in_name(b: UInt8) -> Bool:
    """A byte of a name, a number or "call.axis"."""
    return (b >= 48 and b <= 57) or (b >= 65 and b <= 90) or (b >= 97 and b <= 122) or b == 95 or b == 46


def _tokens(text: String) raises -> List[String]:
    """The words and signs of an expression; a word in quotes keeps the first of them."""
    var view = text.as_bytes()
    var cut = List[String]()
    var k = 0
    while k < len(view):  # small-loop(one expression's bytes)
        var last = k + 1
        if view[k] == 32:
            k = last
            continue
        if view[k] == 39:  # (a quote)
            while last < len(view) and view[last] != 39:  # small-loop(one word's bytes)
                last += 1
            if last >= len(view):
                raise Error("a quote is open in " + text)
            cut.append(String(text[byte=k:last]))
            k = last + 1
            continue
        if _in_name(view[k]):
            while last < len(view) and _in_name(view[last]):  # small-loop(one word's bytes)
                last += 1
        elif last < len(view) and (view[last] == 61 or (view[k] == 47 and view[last] == 47)):  # (== != <= >= and //)
            last += 1
        cut.append(String(text[byte=k:last]))
        k = last
    return cut^


def _binds(tokens: List[String], at: Int) -> Int:
    """How tightly the operator at `at` binds its two sides; 0 for none."""
    if at >= len(tokens):
        return 0
    ref sign = tokens[at]
    if sign == "if":
        return _IF
    if sign == "or":
        return _OR
    if sign == "and":
        return _AND
    if sign == "==" or sign == "!=" or sign == "<" or sign == "<=" or sign == ">" or sign == ">=" or sign == "is":
        return _COMPARED
    if sign == "+" or sign == "-":
        return _ADDED
    if sign == "*" or sign == "//" or sign == "%":
        return _TIMES
    return 0


def _holds(value: ShapeValue) -> Bool:
    """Python's truth of a value that is known."""
    if value.kind == SHAPE_NUMBER:
        return value.number != 0
    if value.kind == SHAPE_TUPLE:
        return len(value.dims) > 0
    if value.kind == SHAPE_WORD:
        return value.word.byte_length() > 0
    return value.kind == SHAPE_SEVERAL


def _open(value: ShapeValue) -> Bool:
    """A value that decides nothing: not known, or words of a refusal."""
    return value.kind == SHAPE_UNKNOWN or value.kind == SHAPE_REFUSED


def _same_value(a: ShapeValue, b: ShapeValue) -> Bool:
    if a.kind != b.kind:
        return False
    if a.kind == SHAPE_TUPLE:
        if len(a.dims) != len(b.dims):
            return False
        for k in range(len(a.dims)):  # small-loop(a shape's axes)
            if a.dims[k] != b.dims[k]:
                return False
        return True
    return a.number == b.number and a.word == b.word


def _combined(sign: String, a: ShapeValue, b: ShapeValue) -> ShapeValue:
    """`a sign b`, but for "if"."""
    if sign == "and" or sign == "or":
        var ends = sign == "or"  # (the truth that decides alone)
        if not _open(a):
            return a.copy() if _holds(a) == ends else b.copy()
        return b.copy() if not _open(b) and _holds(b) == ends else a.copy()
    if _open(a):
        return a.copy()
    if _open(b):
        return b.copy()
    if sign == "==" or sign == "!=":
        return _truth(_same_value(a, b) == (sign == "=="))
    if a.kind == SHAPE_TUPLE and b.kind == SHAPE_TUPLE and sign == "+":
        var dims = a.dims.copy()
        for k in range(len(b.dims)):  # small-loop(a shape's axes)
            dims.append(b.dims[k])
        return _shape_of(dims^)
    if sign == "*" and (a.kind == SHAPE_TUPLE) != (b.kind == SHAPE_TUPLE) and (a.kind == SHAPE_NUMBER or b.kind == SHAPE_NUMBER):
        var dims = List[Int]()
        var times = b.number if a.kind == SHAPE_TUPLE else a.number
        if times > 64:
            return ShapeValue(SHAPE_UNKNOWN)
        for _ in range(times):  # small-loop(a shape's axes)
            for k in range(max(len(a.dims), len(b.dims))):  # small-loop(a shape's axes)
                dims.append(a.dims[k] if a.kind == SHAPE_TUPLE else b.dims[k])
        return _shape_of(dims^)
    if a.kind != SHAPE_NUMBER or b.kind != SHAPE_NUMBER:
        return ShapeValue(SHAPE_UNKNOWN)
    if sign == "<":
        return _truth(a.number < b.number)
    if sign == "<=":
        return _truth(a.number <= b.number)
    if sign == ">":
        return _truth(a.number > b.number)
    if sign == ">=":
        return _truth(a.number >= b.number)
    if sign == "+":
        return ShapeValue(SHAPE_NUMBER, a.number + b.number)
    if sign == "-":
        return ShapeValue(SHAPE_NUMBER, a.number - b.number)
    if sign == "*":
        return ShapeValue(SHAPE_NUMBER, a.number * b.number)
    if b.number < 1:
        return _told(SHAPE_REFUSED, String(a.number) + " is to be divided by " + String(b.number))
    return ShapeValue(SHAPE_NUMBER, a.number // b.number if sign == "//" else a.number % b.number)


def _cut(value: ShapeValue, first: ShapeValue, last: ShapeValue, sliced: Bool) -> ShapeValue:
    """value[first], or, `sliced`, value[first:last]."""
    if _open(value):
        return value.copy()
    if _open(first) or _open(last) or value.kind != SHAPE_TUPLE:
        return ShapeValue(SHAPE_UNKNOWN)
    var rank = len(value.dims)
    if not sliced:
        var at = first.number + rank if first.number < 0 else first.number
        if at < 0 or at >= rank:
            return _told(SHAPE_REFUSED, "axis " + String(first.number) + " is asked of an array of the shape " + shape_text(value.dims))
        return ShapeValue(SHAPE_NUMBER, value.dims[at])
    var begin = first.number if first.kind == SHAPE_NUMBER else 0
    var end = last.number if last.kind == SHAPE_NUMBER else rank
    begin = max(begin + rank, 0) if begin < 0 else min(begin, rank)
    end = max(end + rank, 0) if end < 0 else min(end, rank)
    var dims = List[Int]()
    for k in range(begin, end):  # small-loop(a shape's axes)
        dims.append(value.dims[k])
    return _shape_of(dims^)


def _axes_named(axis: ShapeValue, rank: Int) raises -> List[Bool]:
    """Which of `rank` axes `axis` names: a number, a list, or None, every one."""
    var named = List[Bool](length=rank, fill=axis.kind == SHAPE_NONE)
    var listed = axis.dims.copy()
    if axis.kind == SHAPE_NUMBER:
        listed.append(axis.number)
    for k in range(len(listed)):  # small-loop(the axes named)
        var at = listed[k] + rank if listed[k] < 0 else listed[k]
        if at < 0 or at >= rank:
            raise Error("axis " + String(listed[k]) + " is out of range for an array of " + String(rank) + " axes")
        named[at] = True
    return named^


def _all_broadcast(given: List[ShapeValue]) raises -> List[Int]:
    """The broadcast of shapes, those of a list among them, and None left out."""
    var dims = List[Int]()
    for g in range(len(given)):  # small-loop(a call's arrays)
        if given[g].kind == SHAPE_TUPLE:
            dims = broadcast_shapes(dims, given[g].dims)
        for k in range(len(given[g].several)):  # small-loop(one list's arrays)
            dims = broadcast_shapes(dims, given[g].several[k])
    return dims^


def _joined_along(several: List[List[Int]], axis: Int) raises -> List[Int]:
    """joined: every array has the first's lengths but along axis, where they add up."""
    var dims = several[0].copy()
    var named = _axes_named(ShapeValue(SHAPE_NUMBER, axis), len(dims))
    for t in range(1, len(several)):  # small-loop(one list's arrays)
        var alike = len(several[t]) == len(dims)
        for k in range(len(dims) if alike else 0):  # small-loop(a shape's axes)
            if named[k]:
                dims[k] += several[t][k]
            else:
                alike = alike and several[t][k] == dims[k]
        if not alike:
            raise Error("the arrays joined must agree on every other axis, got " + shape_text(several[0]) + " and " + shape_text(several[t]))
    return dims^


def _applied(name: String, given: List[ShapeValue]) raises -> ShapeValue:
    """The function `name` of the values; what it raises are the words of a refusal."""
    var count = len(given)
    if name == "broadcasts":
        for g in range(count):  # small-loop(a function's values)
            if _open(given[g]):
                return given[g].copy()
        try:
            _ = _all_broadcast(given)
            return _truth(True)
        except:
            return _truth(False)
    for g in range(count):  # small-loop(a function's values)
        if _open(given[g]):
            return given[g].copy()
    if name == "broadcast":
        return _shape_of(_all_broadcast(given))
    if count == 0:
        return ShapeValue(SHAPE_UNKNOWN)
    ref x = given[0]
    if name == "joined" and count == 2 and given[1].kind == SHAPE_NUMBER:
        if x.kind == SHAPE_TUPLE:
            return x.copy()  # (a list of one array)
        if x.kind == SHAPE_SEVERAL:
            return _shape_of(_joined_along(x.several, given[1].number))
        return ShapeValue(SHAPE_UNKNOWN)
    if name == "min" or name == "max":
        var numbers = x.dims.copy()
        for g in range(count):  # small-loop(a function's values)
            if given[g].kind == SHAPE_NUMBER:
                numbers.append(given[g].number)
        if len(numbers) == 0:
            return ShapeValue(SHAPE_UNKNOWN)
        var found = numbers[0]
        for k in range(1, len(numbers)):  # small-loop(a function's values)
            found = min(found, numbers[k]) if name == "min" else max(found, numbers[k])
        return ShapeValue(SHAPE_NUMBER, found)
    if x.kind == SHAPE_SEVERAL and name == "len":
        return ShapeValue(SHAPE_NUMBER, len(x.several))
    if x.kind != SHAPE_TUPLE:
        return ShapeValue(SHAPE_UNKNOWN)
    var rank = len(x.dims)
    if name == "len":
        return ShapeValue(SHAPE_NUMBER, rank)
    if name == "count":
        var many = 1
        for k in range(rank):  # small-loop(a shape's axes)
            many *= x.dims[k]
        return ShapeValue(SHAPE_NUMBER, many)
    var dims = List[Int]()
    if name == "squeezed":
        for k in range(rank):  # small-loop(a shape's axes)
            if x.dims[k] != 1:
                dims.append(x.dims[k])
        return _shape_of(dims^)
    if count < 2:
        return ShapeValue(SHAPE_UNKNOWN)
    if name == "stretches":
        try:
            return _truth(given[1].kind == SHAPE_TUPLE and _same_value(_shape_of(broadcast_shapes(x.dims, given[1].dims)), given[1]))
        except:
            return _truth(False)
    if name == "without":
        var gone = _axes_named(given[1], rank)
        var keeps = count > 2 and _holds(given[2])
        for k in range(rank):  # small-loop(a shape's axes)
            if not gone[k]:
                dims.append(x.dims[k])
            elif keeps:
                dims.append(1)
        return _shape_of(dims^)
    if count == 3 and name == "along" and given[2].kind == SHAPE_NUMBER:
        if given[1].kind == SHAPE_NONE:
            dims.append(given[2].number)
            return _shape_of(dims^)
        var named = _axes_named(given[1], rank)
        for k in range(rank):  # small-loop(a shape's axes)
            dims.append(given[2].number if named[k] else x.dims[k])
        return _shape_of(dims^)
    if count == 3 and name == "placed" and given[1].kind == SHAPE_NUMBER and given[2].kind == SHAPE_TUPLE:
        var named = _axes_named(given[1], rank)
        for k in range(rank):  # small-loop(a shape's axes)
            if not named[k]:
                dims.append(x.dims[k])
                continue
            for u in range(len(given[2].dims)):  # small-loop(a shape's axes)
                dims.append(given[2].dims[u])
        return _shape_of(dims^)
    return ShapeValue(SHAPE_UNKNOWN)


def _called(name: String, call: CallNumbers) -> ShapeValue:
    """What the call gives its argument `name`, or has by default."""
    try:
        if call.at(name) >= 0:
            var word = call.word(name)
            if word.byte_length() > 0:
                return _told(SHAPE_WORD, word)
            return ShapeValue(SHAPE_NUMBER, call.whole(name, 0, 0))
        if call.count(name) >= 0:
            return _shape_of(call.wholes(name))
        return ShapeValue(SHAPE_NONE)
    except:
        return ShapeValue(SHAPE_UNKNOWN)  # (no whole number)


def _expect(tokens: List[String], mut at: Int, sign: StaticString) raises:
    if at >= len(tokens) or tokens[at] != String(sign):
        raise Error("the catalog's expression lacks a '" + String(sign) + "'")
    at += 1


def _read(tokens: List[String], mut at: Int, least: Int, scope: ShapeScope, call: CallNumbers) raises -> ShapeValue:
    """The value of the expression that begins at `at`, as far as its operators bind at least as tightly as `least`. The one function that
    calls itself, and no other calls it back."""
    if at >= len(tokens):
        raise Error("the catalog's expression ends where a value is expected")
    var word = tokens[at].copy()
    at += 1
    var left = ShapeValue(SHAPE_UNKNOWN)
    if word == "(":
        left = _read(tokens, at, _IF, scope, call)
        _expect(tokens, at, ")")
    elif word == "[":
        var dims = List[Int]()
        var stopped = ShapeValue(SHAPE_NONE)
        while at < len(tokens) and tokens[at] != "]":  # small-loop(a shape's axes)
            var item = _read(tokens, at, _IF, scope, call)
            if item.kind == SHAPE_NUMBER:
                dims.append(item.number)
            elif stopped.kind == SHAPE_NONE:
                stopped = item.copy() if _open(item) else ShapeValue(SHAPE_UNKNOWN)
            if at < len(tokens) and tokens[at] == ",":
                at += 1
        _expect(tokens, at, "]")
        left = _shape_of(dims^) if stopped.kind == SHAPE_NONE else stopped.copy()
    elif word == "-":
        left = _combined(String("-"), ShapeValue(SHAPE_NUMBER, 0), _read(tokens, at, _MINUS, scope, call))
    elif word == "not":
        left = _read(tokens, at, _NOT, scope, call)
        if not _open(left):
            left = _truth(not _holds(left))
    elif word.startswith("'"):
        left = _told(SHAPE_WORD, String(word[byte=1:word.byte_length()]))
    elif word == "None":
        left = ShapeValue(SHAPE_NONE)
    elif word == "True" or word == "False":
        left = _truth(word == "True")
    elif word.startswith("call."):
        left = _called(String(word[byte=5:word.byte_length()]), call)
    elif at < len(tokens) and tokens[at] == "(":
        at += 1
        var given = List[ShapeValue]()
        while at < len(tokens) and tokens[at] != ")":  # small-loop(a function's values)
            given.append(_read(tokens, at, _IF, scope, call))
            if at < len(tokens) and tokens[at] == ",":
                at += 1
        _expect(tokens, at, ")")
        try:
            left = _applied(word, given)
        except refused:
            left = _told(SHAPE_REFUSED, String(refused))
    elif word.as_bytes()[0] >= 48 and word.as_bytes()[0] <= 57:
        left = ShapeValue(SHAPE_NUMBER, Int(word))
    else:
        left = scope.named(word)
    while at < len(tokens):  # small-loop(one expression's operators)
        if tokens[at] == "[":
            at += 1
            var first = ShapeValue(SHAPE_NONE)
            var last = ShapeValue(SHAPE_NONE)
            if at < len(tokens) and tokens[at] != ":":
                first = _read(tokens, at, _IF, scope, call)
            var sliced = at < len(tokens) and tokens[at] == ":"
            if sliced:
                at += 1
                if at < len(tokens) and tokens[at] != "]":
                    last = _read(tokens, at, _IF, scope, call)
            _expect(tokens, at, "]")
            left = _cut(left, first, last, sliced)
            continue
        var binds = _binds(tokens, at)
        if binds == 0 or binds < least:
            break
        var sign = tokens[at].copy()
        at += 1
        if sign == "if":
            var said = _read(tokens, at, _OR, scope, call)
            _expect(tokens, at, "else")
            var other = _read(tokens, at, _IF, scope, call)
            if _open(said):
                left = said.copy()
            elif not _holds(said):
                left = other.copy()
            continue
        if sign == "is":
            var wants = at < len(tokens) and tokens[at] != "not"
            at += 1 if wants else 2  # (None, the one thing it is asked of)
            if not _open(left):
                left = _truth((left.kind == SHAPE_NONE) == wants)
            continue
        left = _combined(sign, left, _read(tokens, at, binds + 1, scope, call))
    return left^


def shape_expression(text: String, scope: ShapeScope, call: CallNumbers) raises -> ShapeValue:
    """The value of an expression (module note), SHAPE_UNKNOWN where the call does not say enough; raises what the operation would refuse."""
    var tokens = _tokens(text)
    var at = 0
    var value = _read(tokens, at, _IF, scope, call)
    if at != len(tokens):
        raise Error("the catalog's expression has '" + tokens[at] + "' where it should end: " + text)
    if value.kind == SHAPE_REFUSED:
        raise Error(value.word)
    for k in range(len(value.dims)):  # small-loop(a shape's axes)
        if value.dims[k] < 0:
            raise Error("axis " + String(k) + " would be " + String(value.dims[k]) + " long, by " + text)
    return value^


def shape_holds(text: String, scope: ShapeScope, call: CallNumbers, mut known: Bool) raises -> Bool:
    """Whether the truth `text` holds of the call; `known` False where the call does not say enough."""
    var value = shape_expression(text, scope, call)
    known = not _open(value)
    return known and _holds(value)
