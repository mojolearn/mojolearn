# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SHAPE SAID AS AN EXPRESSION (lane w1428): the `rule` of an answer where no word of catalog/answer_shapes.mojo says it, and the `must` of
an argument, a truth of the call without which the operation refuses it. Written as Python writes it, so that whoever reads the entry can work
it out too (src/core/schema/call_facts.tsv; tools/ops/gen_catalog.py `read_expression` takes the same language):

  x                an array argument's shape: a tuple of whole numbers; None where the call leaves it out. Of an argument that is given a
                   list of arrays, if of one alone, each one's: len is then how many they are, and the functions of a list read them
  n                any other name: the length that the symbol n has in the call's shapes
  call.axis        what the call gives its argument axis, or has by default: a number, a word, a list, None
  x[0]  x[-1]  x[1:]  x[:-2]    cut as Python cuts a tuple; of None, None; of a list of arrays x[0] is the first one's shape
  [n, k // 2]  a + b  [3] * 2   a tuple of lengths; two of them one behind the other; one repeated
  [x, y]                        a list of arrays, their shapes; one that is None left out
  + - * // % 2 ** n   == != < <= > >=   is None   is not None   and or not   a if c else b
  unknown          what the program of the call, or a value that it gives, decides
  len(x) count(x) min max sum   how many axes, items or letters, 1 of one number; how many numbers; the least, the largest and the sum of a tuple
  root(k)                       the whole part of the square root of a whole number
  single(x)                     whether x is one number, and no list of them
  listed(x)                     a number or a list of them as a tuple, as a size is given; empty of None
  broadcast(x, y)               the shape that they broadcast to, one that is None left out
  items(x, y)                   each holds one number or as many as the largest: the shape of the first that holds as many, one that is None left out
  each(x, a, b)                 every axis of x times a and b added; a and b are numbers, or tuples with one for each axis
  axes(x, k)                    axis k of each array of a list, as a tuple
  chained(x)                    the shapes of a list's arrays, one behind the other
  broadcasts(x, y)              whether they do
  stretches(x, y)               whether x broadcasts to y's own shape
  without(x, axis, keep)        x without the axis, or the axes of a list, every one where axis is None; where keep is true an axis of 1 there; of a list
                                of arrays each one's, those with fewer axes than the most having axes of 1 in front
  along(x, axis, n)             x with that axis n long, or the axes of a list, each as long as n or as its own number of it; [n] where axis is None
  placed(x, axis, y)            x with the axes y in the place of that axis
  inserted(x, k, y)             x with the axes y put in before its axis k; -1 is behind the last, as numpy.expand_dims counts
  squeezed(x)                   x without its axes of 1
  entries(x)                    how many arrays the list x has; of one array its rows, and 1 of one without rows
  points(x, d)                  the shape of the points of d coordinates that x holds: what the d arrays of a list broadcast to, (..., d) without
                                its last axis, or, with d 1, an array as it is unless that axis is 1 long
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
comptime _POWER = 9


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
        elif last < len(view) and (view[last] == 61 or ((view[k] == 47 or view[k] == 42) and view[last] == view[k])):  # (== != <= >= // **)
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
    if sign == "**":
        return _POWER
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
    if sign == "**":
        if a.number != 2 or b.number < 0 or b.number > 60:  # (the one power a length is made of)
            return ShapeValue(SHAPE_UNKNOWN)
        return ShapeValue(SHAPE_NUMBER, 1 << b.number)
    if b.number < 1:
        return _told(SHAPE_REFUSED, String(a.number) + " is to be divided by " + String(b.number))
    return ShapeValue(SHAPE_NUMBER, a.number // b.number if sign == "//" else a.number % b.number)


def _cut(value: ShapeValue, first: ShapeValue, last: ShapeValue, sliced: Bool) -> ShapeValue:
    """value[first], or, `sliced`, value[first:last]."""
    if _open(value) or value.kind == SHAPE_NONE:
        return value.copy()
    if value.kind == SHAPE_SEVERAL and not sliced and first.kind == SHAPE_NUMBER:  # (one array of a list)
        var which = first.number + len(value.several) if first.number < 0 else first.number
        if which < 0 or which >= len(value.several):
            return _told(SHAPE_REFUSED, "array " + String(first.number) + " is asked of a list of " + String(len(value.several)))
        return _shape_of(value.several[which].copy())
    if _open(first) or _open(last) or value.kind != SHAPE_TUPLE or (not sliced and first.kind != SHAPE_NUMBER):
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


def _first_full(given: List[ShapeValue]) raises -> List[Int]:
    """items, as src/astro/astro_run.mojo `astro_plan` has it: of numbers alone the first array with an axis, else none."""
    var counts = List[Int]()
    var most = 1
    for g in range(len(given)):  # small-loop(a call's arrays)
        var many = 1
        for k in range(len(given[g].dims)):  # small-loop(a shape's axes)
            many *= given[g].dims[k]
        counts.append(many)
        most = max(most, many)
    var first = -1
    for g in range(len(given)):  # small-loop(a call's arrays)
        if counts[g] != most and counts[g] != 1:
            raise Error("one array holds " + String(counts[g]) + " items where another holds " + String(most) + ": each holds one, or as many as the others")
        if counts[g] == most and first < 0 and (most > 1 or len(given[g].dims) > 0):
            first = g
    return given[first].dims.copy() if first >= 0 else List[Int]()


def _of_list(name: String, x: ShapeValue, axis: Int) raises -> ShapeValue:
    """axes and chained, of a list of arrays; a list of one array is that array."""
    var several = x.several.copy()
    if x.kind == SHAPE_TUPLE:
        several.append(x.dims.copy())
    var dims = List[Int]()
    for t in range(len(several)):  # small-loop(one list's arrays)
        var rank = len(several[t])
        if name == "chained":
            for k in range(rank):  # small-loop(a shape's axes)
                dims.append(several[t][k])
            continue
        var at = axis + rank if axis < 0 else axis
        if at < 0 or at >= rank:
            raise Error("an array of the list has the shape " + shape_text(several[t]) + ", and axis " + String(axis) + " of each is asked")
        dims.append(several[t][at])
    return _shape_of(dims^)


def _points_of(x: ShapeValue, d: Int) raises -> List[Int]:
    """points, as src/interpolate/admit.mojo `Asked.settle` has it."""
    if x.kind == SHAPE_SEVERAL:
        if len(x.several) != d:
            raise Error("a list of " + String(len(x.several)) + " arrays is given for points of " + String(d) + " coordinates")
        var given = List[ShapeValue]()
        given.append(x.copy())
        return _all_broadcast(given)
    var rank = len(x.dims)
    if d == 1 and (rank <= 1 or x.dims[rank - 1] != 1):
        return x.dims.copy()
    if rank == 0 or x.dims[rank - 1] != d:
        raise Error("points of " + String(d) + " coordinates are given as an array of the shape " + shape_text(x.dims))
    var dims = x.dims.copy()
    _ = dims.pop()
    return dims^


def _per_axis(x: ShapeValue, times: ShapeValue, plus: ShapeValue) raises -> ShapeValue:
    """each."""
    var rank = len(x.dims)
    if times.kind != SHAPE_NUMBER and times.kind != SHAPE_TUPLE or plus.kind != SHAPE_NUMBER and plus.kind != SHAPE_TUPLE:
        return ShapeValue(SHAPE_UNKNOWN)
    if (times.kind == SHAPE_TUPLE and len(times.dims) != rank) or (plus.kind == SHAPE_TUPLE and len(plus.dims) != rank):
        raise Error("an array of the shape " + shape_text(x.dims) + " is met with another count of axes")
    var dims = List[Int]()
    for k in range(rank):  # small-loop(a shape's axes)
        var factor = times.dims[k] if times.kind == SHAPE_TUPLE else times.number
        dims.append(x.dims[k] * factor + (plus.dims[k] if plus.kind == SHAPE_TUPLE else plus.number))
    return _shape_of(dims^)


def _without(x: List[Int], axis: ShapeValue, keeps: Bool) raises -> List[Int]:
    var gone = _axes_named(axis, len(x))
    var dims = List[Int]()
    for k in range(len(x)):  # small-loop(a shape's axes)
        if not gone[k]:
            dims.append(x[k])
        elif keeps:
            dims.append(1)
    return dims^


def _each_without(x: ShapeValue, axis: ShapeValue, keeps: Bool) raises -> ShapeValue:
    """`_without` of every array of a list, as numpy broadcasts them: the axis is one of the most axes that one of them has, one at least."""
    var rank = 1
    for t in range(len(x.several)):  # small-loop(one list's arrays)
        rank = max(rank, len(x.several[t]))
    var value = ShapeValue(SHAPE_SEVERAL)
    for t in range(len(x.several)):  # small-loop(one list's arrays)
        var wide = List[Int](length=rank - len(x.several[t]), fill=1)
        wide.extend(x.several[t].copy())
        value.several.append(_without(wide, axis, keeps))
    return value^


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
    if name == "items":
        return _shape_of(_first_full(given))
    if count == 0:
        return ShapeValue(SHAPE_UNKNOWN)
    ref x = given[0]
    if name == "single":
        return _truth(x.kind == SHAPE_NUMBER or x.kind == SHAPE_WORD and x.number > 0)
    if name == "listed" and (x.kind == SHAPE_NUMBER or x.kind == SHAPE_NONE or x.kind == SHAPE_TUPLE):
        var items = x.dims.copy()
        if x.kind == SHAPE_NUMBER:
            items.append(x.number)
        return _shape_of(items^)
    if (name == "axes" and count == 2 and given[1].kind == SHAPE_NUMBER or name == "chained") and (x.kind == SHAPE_TUPLE or x.kind == SHAPE_SEVERAL):
        return _of_list(name, x, given[1].number if count == 2 else 0)
    if name == "points" and count == 2 and given[1].kind == SHAPE_NUMBER and (x.kind == SHAPE_TUPLE or x.kind == SHAPE_SEVERAL):
        return _shape_of(_points_of(x, given[1].number))
    if name == "entries" and (x.kind == SHAPE_TUPLE or x.kind == SHAPE_SEVERAL):
        var rows = x.dims[0] if len(x.dims) > 1 else 1
        return ShapeValue(SHAPE_NUMBER, len(x.several) if x.kind == SHAPE_SEVERAL else rows)
    if name == "each" and count == 3 and x.kind == SHAPE_TUPLE:
        return _per_axis(x, given[1], given[2])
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
            elif given[g].kind != SHAPE_TUPLE or g > 0:
                return ShapeValue(SHAPE_UNKNOWN)  # (a number that is not whole, among others)
        if len(numbers) == 0:
            return ShapeValue(SHAPE_UNKNOWN)
        var found = numbers[0]
        for k in range(1, len(numbers)):  # small-loop(a function's values)
            found = min(found, numbers[k]) if name == "min" else max(found, numbers[k])
        return ShapeValue(SHAPE_NUMBER, found)
    if name == "root" and x.kind == SHAPE_NUMBER and x.number >= 0:
        var whole = x.number  # (Newton's steps in whole numbers, from above: the first that does not go down is the root)
        var lower = (whole + 1) // 2
        while lower < whole:  # small-loop(at most as many steps as the number has bits)
            whole = lower
            lower = (whole + x.number // whole) // 2
        return ShapeValue(SHAPE_NUMBER, whole)
    if name == "without" and count > 1 and x.kind == SHAPE_SEVERAL:
        return _each_without(x, given[1], count > 2 and _holds(given[2]))
    if x.kind == SHAPE_SEVERAL and name == "len":
        return ShapeValue(SHAPE_NUMBER, len(x.several))
    if x.kind == SHAPE_WORD and name == "len":
        return ShapeValue(SHAPE_NUMBER, x.number if x.number > 0 else x.word.byte_length())
    if x.kind == SHAPE_NUMBER and (name == "sum" or name == "len"):  # (an argument that takes a number or a list of them)
        return x.copy() if name == "sum" else ShapeValue(SHAPE_NUMBER, 1)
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
    if name == "sum":
        var total = 0
        for k in range(rank):  # small-loop(a tuple's numbers)
            total += x.dims[k]
        return ShapeValue(SHAPE_NUMBER, total)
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
        return _shape_of(_without(x.dims, given[1], count > 2 and _holds(given[2])))
    if count == 3 and name == "along" and given[1].kind == SHAPE_TUPLE and given[2].kind == SHAPE_TUPLE:
        if len(given[1].dims) != len(given[2].dims):
            raise Error(String(len(given[2].dims)) + " lengths are given for " + String(len(given[1].dims)) + " axes")
        _ = _axes_named(given[1], rank)
        dims = x.dims.copy()
        for k in range(len(given[1].dims)):  # small-loop(the axes named)
            dims[given[1].dims[k] + rank if given[1].dims[k] < 0 else given[1].dims[k]] = given[2].dims[k]
        return _shape_of(dims^)
    if count == 3 and name == "along" and given[2].kind == SHAPE_NUMBER:
        if given[1].kind == SHAPE_NONE:
            dims.append(given[2].number)
            return _shape_of(dims^)
        var named = _axes_named(given[1], rank)
        for k in range(rank):  # small-loop(a shape's axes)
            dims.append(given[2].number if named[k] else x.dims[k])
        return _shape_of(dims^)
    if count == 3 and name == "inserted" and given[1].kind == SHAPE_NUMBER and given[2].kind == SHAPE_TUPLE:
        var at = given[1].number + rank + 1 if given[1].number < 0 else given[1].number
        if at < 0 or at > rank:
            raise Error("axis " + String(given[1].number) + " must be from 0 to " + String(rank))
        dims = x.dims.copy()
        for u in range(len(given[2].dims)):  # small-loop(a shape's axes)
            dims.insert(at + u, given[2].dims[u])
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
    """What the call gives its argument `name`, or has by default. A number that is not whole is given, and no length: it is kept as a word.
    Of a list with such numbers, or with texts or lists, its length alone is kept: a list of as many arrays without axes."""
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
        var count = call.count(name)
        if count < 0:
            var real = _told(SHAPE_WORD, String("a real number"))
            real.number = 1  # (how many it is: `len`)
            return real^
        var value = ShapeValue(SHAPE_SEVERAL)
        for _ in range(count):  # small-loop(one argument's list)
            value.several.append(List[Int]())
        return value^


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
        var listed = ShapeValue(SHAPE_SEVERAL)
        var left_out = False
        var stopped = ShapeValue(SHAPE_NONE)
        while at < len(tokens) and tokens[at] != "]":  # small-loop(a shape's axes)
            var item = _read(tokens, at, _IF, scope, call)
            if item.kind == SHAPE_NUMBER:
                dims.append(item.number)
            elif item.kind == SHAPE_TUPLE:
                listed.several.append(item.dims.copy())
            elif item.kind == SHAPE_SEVERAL:
                for t in range(len(item.several)):  # small-loop(one list's arrays)
                    listed.several.append(item.several[t].copy())
            elif item.kind == SHAPE_NONE:
                left_out = True
            elif stopped.kind == SHAPE_NONE:
                stopped = item.copy() if _open(item) else ShapeValue(SHAPE_UNKNOWN)
            if at < len(tokens) and tokens[at] == ",":
                at += 1
        _expect(tokens, at, "]")
        if stopped.kind != SHAPE_NONE:
            left = stopped.copy()
        elif len(listed.several) > 0:
            left = listed.copy() if len(dims) == 0 else ShapeValue(SHAPE_UNKNOWN)
        elif not left_out:
            left = _shape_of(dims^)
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
