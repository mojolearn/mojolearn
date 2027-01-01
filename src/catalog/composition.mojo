# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A COMPOSITION DESCRIBED, JUDGED BEFORE ANYTHING IS RECORDED (lanes w1353, w1378): steps of the library's operations by their paths, the
inputs by their shapes and types, and which step does not fit the ones before it. A program that is already recorded, or saved, is
Program.validate's (autograd/program_validate.mojo); this one reads the catalog's entries and nothing else, so it needs no data, no session
and no device.

THE COMPOSITION, a JSON object:
  inputs     {name: {"shape": [64, 8], "dtype": "F32", "sparse": true}}; without a dtype, F32; without "sparse", a dense array
  steps      [{"name", "operation", "arrays": {argument: a tensor's name, or a list of them}, "values": {argument: value}, "settings":
             {parameter: value} the method's class is made with, "object": the step whose object the method is called of}], in order. A
             tensor is an input or an earlier step: "qr" is its first answer, "qr.R" its answer R. A step without a name is "step0", ...
  gradient   [the inputs a gradient is asked of]

AN OPERATION is named as a user names it (`_operation`): its path; "Class.method"; a session's own, "matmul"; or the path by which a Session
makes an object or calls a method of one ("bayesopt.posterior"), which takes what the object holds as an array like any other.

WHAT IS JUDGED OF A STEP, each from the entry's own members (tools/ops/gen_catalog.py `entry_of`): its members are ones a step has; the
operation exists; it can be a step; it runs on the device asked; its arguments are its own, the required ones are there, a value is of a
kind it takes, a word is one it takes, a number lies in its range; each array has a type it takes and a count of axes it takes; THE AXES THAT
SHARE A SYMBOL HAVE ONE LENGTH (`_Axes`); an argument that has another's shape (`shape_of`) has it; the truth that an argument's `must`
states of the call holds (catalog/shape_expression.mojo); a sparse matrix is
given only where one is taken; a method that reads what a fit found has a step before it that fits; and a method's X has as many columns as
its object was fitted on. Its answers' shapes follow from the same symbols, or by a rule (a word of
catalog/answer_shapes.mojo, or an expression), and feed the next steps. A gradient goes on through the arguments the entry's
`gradients` says have a derivative, and ends, as a problem, at the first that has none, or has none under a word of the call (`unless`).

AN AXIS of an entry's shape is a symbol ("n"), a number ("2"), a formula ("n + 3"; "c / 4" where 4 has to divide c), an operator
("conv:l:k:0:1", catalog/call_numbers.mojo), or "=horizon", the number that the call gives the argument horizon ("=size.0": an item of a
list). Any other number of a call is not taken for the length its name has among the symbols: the n of a Fourier transform is not the n of
its input's "[n]". "..." stands for any more axes, first or last; those before a stack's own axes broadcast. "*m" stands for any number of
axes that hold m numbers in all: "[*c]" is c numbers in any shape, "[*m,d]" m rows of d. A formula with a symbol that no array has given a
length yet is held against it once the others have (`_settle`).

THE REPORT, a JSON object: valid; steps [{step, operation, devices, vmap, outputs: [{name, shape, dtype}]}]; problems [{error, step,
operation, argument, message, alternatives}], `error` an identifier of core/error_identifiers.mojo; unknown [{step, why}]: what the entry
does not say, never guessed: a shape that is null, a gradient behind it.

Serial by nature: each step's shapes come from the steps before it. Host work over a few entries a call. No state."""
from core.float_text import decimal_float64
from core.native_json_value import (
    JSON_ARRAY, JSON_NULL, JSON_NUMBER, JSON_OBJECT, JSON_STRING, JSON_TRUE, JsonDoc, json_add_array, json_add_bool, json_add_int,
    json_add_null, json_add_object, json_add_string, json_count, json_item, json_kind, json_member, json_number_int, json_push, json_put,
    json_string,
)
from core.near_word import near_word
from catalog.answer_shapes import answer_shape, broadcast_shapes, reads_names, shape_by_names, shape_text
from catalog.call_numbers import CallNumbers, operated
from catalog.describe import _entry, _nearest, _row_of, catalog_json, catalog_json_text, row_known_as
from catalog.kept import CatalogIndex
from catalog.shape_expression import (
    SHAPE_NONE, SHAPE_SEVERAL, SHAPE_TUPLE, SHAPE_UNKNOWN, ShapeScope, ShapeValue, is_shape_expression, shape_expression, shape_holds,
)

comptime _ARGUMENT: StaticString = "INVALID_ARGUMENT"
comptime _OPERATION: StaticString = "UNSUPPORTED_OPERATION"
comptime _DEVICE: StaticString = "NO_DEVICE_FORM"
comptime _GRADIENT: StaticString = "UNSUPPORTED_GRADIENT"
#: the class whose methods are a session's own operations
comptime _SESSION = "ops.Session"
#: the axis of an estimator's y that holds its outputs ("[n,t]"), and its length where a y of one axis has none: an answer then has none too
comptime _TARGETS = "t"
comptime _NO_AXIS = -2


struct _Tensor(Copyable, Movable):
    """What is known of one tensor: its type ("": not stated), its axes where `shaped`, and whether a gradient asked for goes through it.
    Of the first answer of a class's method also the class it was made by, the columns of the X it was given (-1: not known), and those of
    the y (`_NO_AXIS`: a y of one axis; -1: not known)."""
    var name: String
    var dtype: String
    var shaped: Bool
    var dims: List[Int]
    var live: Bool
    #: a sparse matrix, which an argument takes only where its row says so
    var sparse: Bool
    var made: String
    #: whether the method that made it fits its object
    var fitted: Bool
    var columns: Int
    var targets: Int

    def __init__(out self, var name: String, var dtype: String):
        self.name = name^
        self.dtype = dtype^
        self.shaped = False
        self.dims = List[Int]()
        self.live = False
        self.sparse = False
        self.fitted = False
        self.made = String("")
        self.columns = -1
        self.targets = -1


struct _Unsettled(Copyable, Movable):
    """A length of an array that its formula could not be held against yet: the argument, the formula, the length, the place that a symbol
    found from it is named by, and the words a problem begins with."""
    var argument: String
    var formula: String
    var length: Int
    var place: String
    var what: String

    def __init__(out self, argument: String, formula: String, length: Int, place: String, what: String):
        self.argument = argument.copy()
        self.formula = formula.copy()
        self.length = length
        self.place = place.copy()
        self.what = what.copy()


struct _Axes(Movable):
    """The symbols of one call's shapes: the length each has, and the axis that said so; the numbers of the call ("=horizon"), and all it
    gives beside its arrays (`call`); the axes that stand before a stack's own; and the lengths whose formulas wait for a symbol."""
    var names: List[String]
    var lengths: List[Int]
    var places: List[String]
    var stacked: Bool
    var lead: List[Int]
    #: the place, among the operation's arguments, of the one whose rows' axes `lead` are ("[*m,d]"); -1 for a stack's
    var lead_of: Int
    var call: CallNumbers
    var waiting: List[_Unsettled]

    def __init__(out self):
        self.names = List[String]()
        self.lengths = List[Int]()
        self.places = List[String]()
        self.stacked = False
        self.lead = List[Int]()
        self.lead_of = -1
        self.call = CallNumbers()
        self.waiting = List[_Unsettled]()

    def at(self, symbol: String) -> Int:
        for k in range(len(self.names)):  # small-loop(one call's symbols)
            if self.names[k] == symbol:
                return k
        return -1

    def put(mut self, symbol: String, length: Int, var place: String):
        self.names.append(symbol.copy())
        self.lengths.append(length)
        self.places.append(place^)


struct _Report(Movable):
    """The report being written."""
    var doc: JsonDoc
    var root: Int
    var steps: Int
    var problems: Int
    var unknown: Int
    #: the step the rows are about, and its operation
    var step: String
    var operation: String

    def __init__(out self):
        self.doc = JsonDoc()
        self.root = json_add_object(self.doc)
        self.steps = json_add_array(self.doc)
        self.problems = json_add_array(self.doc)
        self.unknown = json_add_array(self.doc)
        self.step = String("")
        self.operation = String("")

    def problem(mut self, error: StaticString, argument: String, message: String, alternatives: List[String]):
        var row = json_add_object(self.doc)
        json_put(self.doc, row, "error", json_add_string(self.doc, String(error)))
        json_put(self.doc, row, "step", json_add_string(self.doc, self.step))
        json_put(self.doc, row, "operation", json_add_string(self.doc, self.operation))
        json_put(self.doc, row, "argument",
                 json_add_string(self.doc, argument) if argument.byte_length() > 0 else json_add_null(self.doc))
        json_put(self.doc, row, "message", json_add_string(self.doc, message))
        var listed = json_add_array(self.doc)
        for k in range(len(alternatives)):  # small-loop(one problem's alternatives)
            json_push(self.doc, listed, json_add_string(self.doc, alternatives[k]))
        json_put(self.doc, row, "alternatives", listed)
        json_push(self.doc, self.problems, row)

    def untold(mut self, why: String):
        var row = json_add_object(self.doc)
        json_put(self.doc, row, "step", json_add_string(self.doc, self.step))
        json_put(self.doc, row, "why", json_add_string(self.doc, why))
        json_push(self.doc, self.unknown, row)


# ---- texts


def _parts(text: String, separator: String) -> List[String]:
    """The parts of a text, as texts of their own; none of an empty one."""
    var parts = List[String]()
    if text.byte_length() == 0:
        return parts^
    var cut = text.split(separator)
    for k in range(len(cut)):  # small-loop(one cell's parts)
        parts.append(String(cut[k]))
    _ = text.byte_length()
    return parts^


def _dtype_named(word: String) -> String:
    """A type by the catalog's name, whichever of the two a caller writes: "float32" is F32."""
    var names: List[String] = ["float32", "float64", "int32", "int64", "uint8", "complex64", "complex128", "float16", "bool"]
    var codes: List[String] = ["F32", "F64", "I32", "I64", "U8", "C64", "C128", "F16", "BOOL"]
    for k in range(len(names)):  # small-loop(nine types)
        if word == names[k]:
            return codes[k].copy()
    return word.copy()


def _joined(words: List[String]) -> String:
    var text = String("")
    for k in range(len(words)):  # small-loop(one list's words)
        text += (", " if k > 0 else "") + words[k]
    return text^


def _one(word: String) -> List[String]:
    """A list of one word: what one problem would take."""
    var words = List[String]()
    words.append(word.copy())
    return words^


def _all_of(words: List[String], known: List[String]) -> Bool:
    """Whether each of `words` is one of `known`; False of none."""
    for k in range(len(words)):  # small-loop(a value's kinds)
        if words[k] not in known:
            return False
    return len(words) > 0


def _forms(shape: String) -> List[List[String]]:
    """The forms of an entry's shape, each its axes' symbols: "[n] or [n,k]" is two (gen_catalog.py `shape_forms`)."""
    var forms = List[List[String]]()
    var first = shape.find("[")
    while first >= 0:  # small-loop(a shape's forms: one to three)
        var last = shape.find("]", first)
        if last < 0:
            break
        forms.append(_parts(String(shape[byte=first + 1:last]), String(",")))
        first = shape.find("[", last)
    return forms^


def _any_rank(form: List[String]) -> Bool:
    """Whether a form of a shape leaves its axes open behind the stated ones ("[...]", "[n,...]")."""
    return len(form) > 0 and form[len(form) - 1] == "..."


def _stacks(form: List[String]) -> Bool:
    """Whether a form leaves the axes before the stated ones open ("[...,n,n]")."""
    return len(form) > 1 and form[0] == "..."


def _counts(form: List[String]) -> Bool:
    """Whether a form begins with any number of axes that hold so many numbers in all ("[*c]", "[*m,d]")."""
    return len(form) > 0 and form[0].startswith("*")


def _term(word: String, axes: _Axes, mut known: Bool) raises -> Int:
    """One term of a formula: a symbol's length, a number, the number that the call gives ("=horizon") or an item of its list ("=size.0");
    `known` False where it has none."""
    var at = axes.at(word)
    if at >= 0:
        return axes.lengths[at] if axes.lengths[at] != _NO_AXIS else 1  # (a y of one axis has one output)
    if word.startswith("="):
        var dot = word.rfind(".")
        var name = String(word[byte=1:max(dot, 1)])
        if dot > 1 and axes.call.given(name):
            return axes.call.whole(name, Int(String(word[byte=dot + 1:word.byte_length()])), 0)
        known = False
        return 0
    try:
        return Int(word)
    except:
        known = False
        return 0


def _extent(formula: String, axes: _Axes, mut known: Bool) raises -> Int:
    """An extent the entry states as a formula of its symbols, read from left to right ("n", "m // 2 + 1", "n * k", "3", "conv:l:k:0:1");
    `known` False where a symbol of it has no length. Raises what the operation refuses: a length that "/" does not divide, a window that
    does not fit."""
    var words = _parts(formula, String(" "))
    var value = 0
    var does = String("+")
    for k in range(len(words)):  # small-loop(a formula's words: at most five)
        if k % 2 == 1:
            does = words[k].copy()
            continue
        var term = 0
        if words[k].find(":") > 0:
            var parts = _parts(words[k], String(":"))
            var lengths = List[Int]()
            for p in range(1, len(parts)):  # small-loop(an operator's parts: at most four)
                lengths.append(_term(parts[p], axes, known))
            if known:
                term = operated(parts, lengths, axes.call, known)
        else:
            term = _term(words[k], axes, known)
        if not known:
            return 0
        if does == "/":
            if term < 1 or value % term != 0:
                raise Error(String(value) + " must be a multiple of " + String(term) + ", by " + formula.replace("=", ""))
            value = value // term
        elif does == "+":
            value += term
        elif does == "-":
            value -= term
        elif does == "*":
            value *= term
        elif does == "//" and term > 0:
            value = value // term
        else:
            known = False
            return 0
    known = len(words) > 0
    return value


def _solved(formula: String, length: Int, place: String, mut axes: _Axes) raises -> Bool:
    """Keeps the length of the one symbol that a sum, or a product of two, has no length of, and says whether it did: a model of n + 3 rows
    that has 8 says that n is 5, and a weight of 4 * h rows that has 8 that h is 2; c / 2 channels that are 3 say that c is 6, and
    multiple:c:=groups is c itself. Another formula, or one with two such symbols, says nothing."""
    var words = _parts(formula, String(" "))
    var rest = length
    var open_at = -1
    if len(words) == 1 and formula.startswith("multiple:"):
        var parts = _parts(formula, String(":"))
        var known = len(parts) == 3
        var lengths: List[Int] = [length, _term(parts[2], axes, known) if known else 0]
        if known:
            _ = operated(parts, lengths, axes.call, known)
            axes.put(parts[1], length, parts[1] + " of " + place)
        return known
    if len(words) == 3 and (words[1] == "*" or words[1] == "/"):
        var one = True
        var two = True
        var first = _term(words[0], axes, one)
        var second = _term(words[2], axes, two)
        var times = first if one else second
        if one == two or times < 1 or formula.find(":") >= 0:
            return False
        if words[1] == "*" and length % times == 0:
            open_at = 2 if one else 0
            rest = length // times
        elif words[1] == "/" and two:
            open_at = 0
            rest = length * times
    else:
        for k in range(0, len(words), 2):  # small-loop(a formula's terms: at most three)
            var adds = k == 0 or words[k - 1] == "+"
            if (not adds and words[k - 1] != "-") or words[k].find(":") > 0:
                return False
            var known = True
            var term = _term(words[k], axes, known)
            if known:
                rest -= term if adds else -term
            elif open_at < 0 and adds:
                open_at = k
            else:
                return False
    if open_at < 0 or rest < 0 or words[open_at].startswith("="):
        return False
    axes.put(words[open_at], rest, place.copy() if len(words) == 1 else words[open_at] + " of " + place)
    return True


# ---- the entry


def _named_row(doc: JsonDoc, listed: Int, name: String, key: String) -> Int:
    """The row of a list whose member `key` is `name`, -1 for none."""
    for k in range(json_count(doc, listed)):  # small-loop(one operation's arguments, answers or methods)
        var row = json_item(doc, listed, k)
        if json_string(doc, json_member(doc, row, key)) == name:
            return row
    return -1


def _names_in(doc: JsonDoc, listed: Int) -> List[String]:
    """The names of a list's rows."""
    var names = List[String]()
    for k in range(json_count(doc, listed)):  # small-loop(one operation's arguments)
        names.append(json_string(doc, json_member(doc, json_item(doc, listed, k), "name")))
    return names^


def _texts_in(doc: JsonDoc, listed: Int) -> List[String]:
    """The texts of a list."""
    var texts = List[String]()
    for k in range(json_count(doc, listed)):  # small-loop(one list's texts)
        texts.append(json_string(doc, json_item(doc, listed, k)))
    return texts^


struct _Operation(Movable):
    """The entry of a step's operation: the whole entry, and the rows of the call (a class's method's): its parameters, the arrays its
    object holds, and its answers."""
    var doc: JsonDoc
    var entry: Int
    var call: Int
    var returns: Int
    #: what stands before an argument's name in `gradients`: "transform." for a class's method
    var prefix: String
    #: the class whose method it is, by its path; "" of a function
    var made: String
    #: named by the path a Session calls it by: what the object holds is then an argument like any other
    var session: Bool

    def __init__(out self):
        self.doc = JsonDoc()
        self.entry = -1
        self.call = -1
        self.returns = -1
        self.prefix = String("")
        self.made = String("")
        self.session = False

    def is_session(self) -> Bool:
        return self.made == _SESSION

    def of_estimator(self) -> Bool:
        """Whether it is a method of an estimator, which converts its arrays itself."""
        return (self.made.byte_length() > 0 and self.made != _SESSION
                and json_string(self.doc, json_member(self.doc, self.entry, "kind")) == "estimator")

    def fits(self) -> Bool:
        """Whether it is a method that fits its object: fit, fit_transform, partial_fit."""
        return self.of_estimator() and (self.prefix.startswith("fit") or self.prefix.startswith("partial_fit"))

    def needs_fit(self) -> Bool:
        """Whether it is a method that reads what a fit of its object found: any other that takes an X, of a class that says it needs one."""
        return (self.of_estimator() and not self.fits() and json_kind(self.doc, json_member(self.doc, self.entry, "needs_fit")) == JSON_TRUE
                and _named_row(self.doc, json_member(self.doc, self.call, "parameters"), String("X"), String("name")) >= 0)

    def called(mut self, call: Int, var prefix: String):
        """The call is row `call` of the entry: itself, or one of its methods."""
        self.call = call
        self.returns = json_member(self.doc, call, "returns")
        self.prefix = prefix^
        if self.prefix.byte_length() > 0:
            self.made = json_string(self.doc, json_member(self.doc, self.entry, "path"))
            return
        # (an object, which a Session makes by its function: the answers are that function's)
        var maker = json_member(self.doc, self.entry, "session")
        if maker >= 0:
            self.returns = json_member(self.doc, maker, "returns")

    def argument(self, listed: Int, name: String) -> Int:
        """The row of an argument, by its own name or by the one a Session's call has for it; else of an array the object holds."""
        var row = _named_row(self.doc, listed, name, String("name"))
        if row < 0:
            row = _named_row(self.doc, listed, name, String("argument"))
        if row < 0:
            row = _named_row(self.doc, json_member(self.doc, self.call, "holds"), name, String("name"))
        return row

    def place(self, row: Int) -> Int:
        """Where the argument of that row stands among the call's; behind them all for an array that the object holds."""
        var listed = json_member(self.doc, self.call, "parameters")
        for k in range(json_count(self.doc, listed)):  # small-loop(one operation's arguments)
            if json_item(self.doc, listed, k) == row:
                return k
        return json_count(self.doc, listed)


def _operation(held: CatalogIndex, path: String, mut alternatives: List[String]) raises -> _Operation:
    """The operation of that name (module note); `call` -1 where there is none, and `alternatives`: the nearest operations, or the class's
    methods."""
    var found = _Operation()
    var path_at = held.index.column("path")
    var row = _row_of(held.index, path_at, path)
    if row >= 0:
        var whole = catalog_json(found.doc, _entry(held, row), "the entry of " + path)
        found.entry = whole
        found.called(whole, String(""))
        return found^
    row = row_known_as(held.index, path)
    if row >= 0:
        var whole = catalog_json(found.doc, _entry(held, row), "the entry of " + path)
        found.entry = whole
        found.session = True
        var method = _named_row(found.doc, json_member(found.doc, found.entry, "methods"), path, String("session"))
        var maker = json_member(found.doc, json_member(found.doc, found.entry, "session"), "operation")
        if method >= 0 and json_string(found.doc, maker) != path:
            var named = json_string(found.doc, json_member(found.doc, method, "name")) + "."
            found.called(method, named^)
        else:
            found.called(whole, String(""))
        return found^
    # a class's method, or a session's own operation by its bare name
    var dot = path.rfind(".")
    var head = String(path[byte=0:max(dot, 0)])
    if head == "Session" or dot <= 0:
        head = String(_SESSION)
    row = _row_of(held.index, path_at, head)
    if row < 0:
        alternatives = _parts(_nearest(held.index, path), String(", "))
        return found^
    var name = String(path[byte=dot + 1:path.byte_length()])
    found.entry = catalog_json(found.doc, _entry(held, row), "the entry of " + head)
    var methods = json_member(found.doc, found.entry, "methods")
    var method = _named_row(found.doc, methods, name, String("name"))
    if method >= 0:
        found.called(method, name + ".")
        return found^
    alternatives = _names_in(found.doc, methods)
    if head == _SESSION:
        # (a session has some two hundred: the one that is near, then the operations that are)
        var near = near_word(name, alternatives)
        alternatives = _parts(_nearest(held.index, path), String(", "))
        if near.byte_length() > 0:
            alternatives.insert(0, near.copy())
    return found^


# ---- one step


def _tensor_named(tensors: List[_Tensor], name: String) -> Int:
    """The last tensor of that name (a later step of one name hides an earlier one), -1 for none."""
    for k in range(len(tensors) - 1, -1, -1):  # small-loop(the composition's tensors)
        if tensors[k].name == name:
            return k
    return -1


def _tensor_names(tensors: List[_Tensor]) -> List[String]:
    var names = List[String]()
    for t in range(len(tensors)):  # small-loop(the composition's tensors)
        names.append(tensors[t].name.copy())
    return names^


def _check_type(mut report: _Report, op: _Operation, row: Int, argument: String, t: _Tensor):
    """The array's type is one the argument takes, as it is or converted. An estimator converts its own, and labels may be anything. A
    sparse matrix goes where the argument's row says that it takes one."""
    var taken = _parts(json_string(op.doc, json_member(op.doc, row, "dtype")), String("|"))
    var cast = _parts(json_string(op.doc, json_member(op.doc, row, "cast_from")), String("|"))
    if t.sparse:
        if json_kind(op.doc, json_member(op.doc, row, "sparse")) != JSON_TRUE and String("SPARSE") not in taken:
            report.problem(_ARGUMENT, argument, argument + " takes a dense array, and " + t.name + " is a sparse matrix", _one(String("a dense array")))
        return
    if len(taken) == 0 or t.dtype.byte_length() == 0 or op.of_estimator() or String("labels") in taken:
        return
    if t.dtype in taken or t.dtype in cast:
        return
    for k in range(len(cast)):  # small-loop(the types one argument is converted from)
        if cast[k] not in taken:
            taken.append(cast[k].copy())
    report.problem(_ARGUMENT, argument, argument + " takes " + _joined(taken) + ", and " + t.name + " is " + t.dtype, taken)


def _form_of(forms: List[List[String]], rank: Int, mut ahead: Int) -> Int:
    """Which form an array of `rank` axes has: the one of as many axes before one that leaves some open; -1 for none. `ahead`: how many
    axes stand before the form's own."""
    ahead = 0
    for k in range(len(forms)):  # small-loop(a shape's forms)
        if not _any_rank(forms[k]) and not _stacks(forms[k]) and not _counts(forms[k]) and len(forms[k]) == rank:
            return k
    for k in range(len(forms)):  # small-loop(a shape's forms)
        if (_any_rank(forms[k]) or _stacks(forms[k]) or _counts(forms[k])) and rank >= len(forms[k]) - 1:
            if _stacks(forms[k]) or _counts(forms[k]):
                ahead = rank - (len(forms[k]) - 1)
            return k
    return -1


def _has_numbers(form: List[String], dims: List[Int]) -> Bool:
    """Whether an array of `dims` has each length that the form states as a number. False of a form that leaves axes open."""
    if len(form) != len(dims) or _any_rank(form) or _stacks(form) or _counts(form):
        return False
    for a in range(len(form)):  # small-loop(a shape's axes)
        try:
            if Int(form[a]) != dims[a]:
                return False
        except:
            continue  # (a symbol or a formula)
    return True


def _hold(mut report: _Report, argument: String, symbol: String, length: Int, place: String, what: String, mut axes: _Axes) raises:
    """The length that an array has where its shape says `symbol` is the one of the call; else a problem, whose words `what` begins ("axis 0
    of b is 3 long"). A symbol without a length gets this one, and a formula that says nothing yet waits (`_settle`)."""
    var at = axes.at(symbol)
    if at >= 0 and axes.lengths[at] == _NO_AXIS:
        return
    try:
        var known = True
        var wanted = axes.lengths[at] if at >= 0 else _extent(symbol, axes, known)
        if at < 0 and not known:
            if not _solved(symbol, length, place, axes):
                axes.waiting.append(_Unsettled(argument, symbol, length, place, what))
        elif wanted != length:
            var why = "it must be " + String(wanted)
            if at >= 0:
                why = axes.places[at] + " is " + String(wanted) + ": both are " + symbol.replace("=", "") + " of the operation"
            elif symbol != String(wanted):
                why += ", which is " + symbol.replace("=", "")
            report.problem(_ARGUMENT, argument, what + ", and " + why, _one(String(wanted)))
    except refused:
        report.problem(_ARGUMENT, argument, what + ": " + String(refused), List[String]())


def _settle(mut report: _Report, mut axes: _Axes) raises:
    """Holds the lengths whose formulas waited for a symbol that an array given later has."""
    for k in range(len(axes.waiting)):  # small-loop(one call's formulas)
        var one = axes.waiting[k].copy()
        _hold(report, one.argument, one.formula, one.length, one.place, one.what, axes)


def _bind(mut report: _Report, op: _Operation, row: Int, argument: String, t: _Tensor, mut axes: _Axes) raises:
    """The array's axes are as many as the argument takes, and each symbol they bind has one length in the call."""
    var shape = json_string(op.doc, json_member(op.doc, row, "shape"))
    if shape.byte_length() == 0 or not t.shaped:
        return
    var forms = _forms(shape)
    var ahead = 0
    var which = _form_of(forms, len(t.dims), ahead)
    if op.of_estimator() and argument != "X" and len(t.dims) == 1:
        which = max(which, 0)  # (an estimator takes a y of one output, "[n,t]", without its second axis)
        for f in range(len(forms)):  # small-loop(a shape's forms)
            if String(_TARGETS) in forms[f] and axes.at(String(_TARGETS)) < 0:
                axes.put(String(_TARGETS), _NO_AXIS, argument.copy())
    if which < 0:
        report.problem(_ARGUMENT, argument, argument + " has the shape " + shape + ", and " + t.name + " is " + shape_text(t.dims), _one(shape))
        return
    # (of two forms of one count of axes, "[1,d] or [d,1]", the one whose stated numbers the array has)
    for f in range(which + 1, len(forms)):  # small-loop(a shape's forms)
        if _has_numbers(forms[f], t.dims) and not _has_numbers(forms[which], t.dims):
            which = f
    var stacks = _stacks(forms[which])
    if stacks:
        var lead = List[Int]()
        for a in range(ahead):  # small-loop(a stack's axes)
            lead.append(t.dims[a])
        try:
            axes.lead = broadcast_shapes(axes.lead, lead)
            axes.lead_of = -1
            axes.stacked = True
        except:
            report.problem(_ARGUMENT, argument, "the stack of " + argument + ", " + shape_text(lead) + ", does not broadcast with "
                           + shape_text(axes.lead) + " of the arrays before it", _one(shape_text(axes.lead)))
    var counts = _counts(forms[which])
    if counts:
        var many = 1
        var lead = List[Int]()
        for a in range(ahead):  # small-loop(the axes before the stated ones)
            many *= t.dims[a]
            lead.append(t.dims[a])
        var counted = String(forms[which][0][byte=1:forms[which][0].byte_length()])
        var of = argument.copy() if len(forms[which]) == 1 else "the rows of " + argument
        _hold(report, argument, counted, many, "the count of " + of, "the count of " + of + " is " + String(many), axes)
        # (the axes of the operation's first such argument, in whatever order the step gives them: the answer has them)
        var place = op.place(row)
        if len(forms[which]) > 1 and (not axes.stacked or place < axes.lead_of):
            axes.lead = lead^
            axes.lead_of = place
            axes.stacked = True
    var first = 1 if stacks or counts else 0
    for s in range(first, len(forms[which])):  # small-loop(a shape's axes)
        ref symbol = forms[which][s]
        var a = ahead + s - first
        if symbol == "..." or a >= len(t.dims):
            break
        # (an axis behind a stack is counted from the end, as the entry's `dimensions` counts it)
        var shown = s - len(forms[which]) if first == 1 else a
        _hold(report, argument, symbol, t.dims[a], argument + "." + String(shown),
              "axis " + String(shown) + " of " + argument + " is " + String(t.dims[a]) + " long", axes)


def _past(doc: JsonDoc, row: Int, name: String, value: Float64, mut bound: String) -> Int:
    """Where `value` lies against the row's bound `name`: -1 below, 0 at, 1 above it; 2 where there is none, or it is no number."""
    var node = json_member(doc, row, name)
    if json_kind(doc, node) != JSON_NUMBER:
        return 2
    try:
        var limit = decimal_float64(doc.text[node])
        bound = doc.text[node].copy()
        return -1 if value < limit else (1 if value > limit else 0)
    except:
        return 2


def _wrong_kind(plan: JsonDoc, node: Int, kinds: List[String]) -> String:
    """What a value is, where none of the kinds its argument takes ("float|None") is such; "" where one may be."""
    var numbers: List[String] = ["int", "float", "bool", "None", "array", "arrays", "tensor", "tensors"]
    var words: List[String] = ["str", "None"]
    var counts: List[String] = ["int", "None"]
    if len(kinds) == 1 and kinds[0] == "None":  # (an argument of the reference's that is refused but for its default)
        return String("") if json_kind(plan, node) == JSON_NULL else String("a value")
    if json_kind(plan, node) == JSON_STRING:
        var word = json_string(plan, node)
        var unbounded = word == "inf" or word == "-inf" or word == "nan"
        if _all_of(kinds, numbers) and not (unbounded and String("float") in kinds):
            return "the text '" + word + "'"
        return String("")
    if json_kind(plan, node) != JSON_NUMBER:
        return String("")
    if _all_of(kinds, words):
        return "the number " + plan.text[node]
    if _all_of(kinds, counts):
        try:
            var value = decimal_float64(plan.text[node])
            if value - value == 0.0 and abs(value) < 1e15 and Float64(Int(value)) != value:
                return plan.text[node] + ", no whole number"
        except:
            return String("")
    return String("")


def _check_value(mut report: _Report, plan: JsonDoc, node: Int, op: _Operation, row: Int, argument: String):
    """A value is of a kind the argument takes, a word is one it takes, a number lies in its range."""
    var kinds = _parts(json_string(op.doc, json_member(op.doc, row, "kind")), String("|"))
    var wrong = _wrong_kind(plan, node, kinds)
    if wrong.byte_length() > 0:
        report.problem(_ARGUMENT, argument, argument + " takes " + _joined(kinds) + ", and got " + wrong, kinds)
        return
    if json_kind(plan, node) == JSON_STRING:
        var choices = _texts_in(op.doc, json_member(op.doc, row, "choices"))
        var word = json_string(plan, node)
        if len(choices) > 0 and word not in choices:
            var near = near_word(word, choices)
            report.problem(_ARGUMENT, argument, argument + " '" + word + "' is not one of " + _joined(choices)
                           + (": the nearest is " + near if near.byte_length() > 0 else String("")), choices)
        return
    if json_kind(plan, node) != JSON_NUMBER:
        return
    try:
        var value = decimal_float64(plan.text[node])
        var limit = String("")
        var said = String("")
        if _past(op.doc, row, String("minimum"), value, limit) == -1:
            said = "at least " + limit
        elif _past(op.doc, row, String("exclusive_minimum"), value, limit) <= 0:
            said = "above " + limit
        elif _past(op.doc, row, String("maximum"), value, limit) == 1:
            said = "at most " + limit
        else:
            var past = _past(op.doc, row, String("exclusive_maximum"), value, limit)
            if past == 0 or past == 1:
                said = "below " + limit
        if said.byte_length() > 0:
            report.problem(_ARGUMENT, argument, argument + " must be " + said + ", got " + plan.text[node], _one(said))
    except:
        return  # (a number this reader has no value of: nothing is said of it)


def _reaches(mut report: _Report, op: _Operation, argument: String, call: CallNumbers, mut unsure: Bool) -> Bool:
    """Whether a gradient goes on through `argument` (its own name), by the entry's `gradients`; a refusal is a problem, and what the entry
    does not say is `unsure`. A row's `unless`, {"reduce": ["multiply"]}, names the words of the `call` under which it has no derivative."""
    var rows = json_member(op.doc, op.entry, "gradients")
    var row = _named_row(op.doc, rows, op.prefix + argument, String("argument"))
    if row < 0 and op.prefix.byte_length() > 0 and not op.is_session():
        row = _named_row(op.doc, rows, argument, String("argument"))  # (an array the object was made with)
    if row < 0:
        unsure = True
        return False
    if json_kind(op.doc, json_member(op.doc, row, "derivative")) == JSON_TRUE:
        var barred = json_member(op.doc, row, "unless")
        for k in range(json_count(op.doc, barred)):  # small-loop(one argument's words)
            var said = op.doc.names[barred][k].copy()
            var word = call.word(said)
            if word.byte_length() > 0 and word in _texts_in(op.doc, json_item(op.doc, barred, k)):
                report.problem(_GRADIENT, argument, "no gradient passes " + argument + " of " + report.operation + " with " + said + " '" + word
                               + "'", List[String]())
                return False
        return True
    var reason = json_string(op.doc, json_member(op.doc, row, "reason"))
    if reason == "stops":
        report.untold("the gradient ends at " + argument + " of " + report.operation + ": nothing goes back through it, and no backward is refused")
        return False
    var own = List[String]()
    var served = List[String]()
    for k in range(json_count(op.doc, rows)):  # small-loop(one operation's arguments)
        var other = json_item(op.doc, rows, k)
        if json_kind(op.doc, json_member(op.doc, other, "derivative")) == JSON_TRUE:
            var name = json_string(op.doc, json_member(op.doc, other, "argument"))
            if name.startswith(op.prefix):
                own.append(name.copy())
            served.append(name^)
    if len(own) > 0 or op.is_session():
        served = own^
    report.problem(_GRADIENT, argument, "no gradient passes " + argument + " of " + report.operation + " (" + reason + ")"
                   + (": its rule serves " + _joined(served) if len(served) > 0 else String("")), served)
    return False


struct _Given(Movable):
    """What one step gives its operation: its tensors and the arguments they are; the names of every argument it gives, and of those that a
    list of tensors is given for; and whether an array of it is written as numbers, whose shape is not read."""
    var tensors: List[_Tensor]
    var names: List[String]
    var said: List[String]
    var lists: List[String]
    var literal: Bool
    var live: Bool
    var unsure: Bool

    def __init__(out self):
        self.tensors = List[_Tensor]()
        self.names = List[String]()
        self.said = List[String]()
        self.lists = List[String]()
        self.literal = False
        self.live = False
        self.unsure = False


def _take(mut report: _Report, op: _Operation, row: Int, argument: String, t: _Tensor, mut axes: _Axes, mut given: _Given) raises:
    """Tensor `t` is given as `argument`, whose row is `row`: judged, and kept for the answers."""
    _check_type(report, op, row, argument, t)
    _bind(report, op, row, argument, t, axes)
    if t.live:
        var reached = _reaches(report, op, json_string(op.doc, json_member(op.doc, row, "name")), axes.call, given.unsure)
        given.live = reached or given.live
    given.tensors.append(t.copy())
    given.names.append(argument.copy())


def _leading(shape: String, dims: List[Int]) -> List[Int]:
    """The axes of an array that "..." stands for in front of its stated ones: of "[...,m,n]" those before the last two, of "[...]" every
    one, of a shape without it none."""
    var forms = _forms(shape)
    var ahead = 0
    var which = _form_of(forms, len(dims), ahead)
    var lead = List[Int]()
    if which < 0 or len(forms[which]) == 0 or forms[which][0] != "...":
        return lead^
    for a in range(ahead if _stacks(forms[which]) else len(dims)):  # small-loop(a shape's axes)
        lead.append(dims[a])
    return lead^


def _array_value(name: String, other: String, axes: _Axes, given: _Given) -> ShapeValue:
    """The shape of the array argument `name` (`other`: the name a Session's call has for it), as an expression reads it: its tensor's, its
    tensors', that of the numbers it is written as, None where the call leaves it out."""
    var value = ShapeValue(SHAPE_NONE)
    for g in range(len(given.names)):  # small-loop(the call's arrays)
        if given.names[g] != name and given.names[g] != other:
            continue
        if not given.tensors[g].shaped:
            return ShapeValue(SHAPE_UNKNOWN)
        value.several.append(given.tensors[g].dims.copy())
    if len(value.several) > 1 or (len(value.several) == 1 and (name in given.lists or other in given.lists)):
        value.kind = SHAPE_SEVERAL
        return value^
    if len(value.several) == 1:
        value.kind = SHAPE_TUPLE
        value.dims = value.several.pop()
        return value^
    var said = name.copy() if name in given.said or axes.call.given(name) else other.copy()
    if axes.call.at(said) >= 0 and axes.call.word(said).byte_length() == 0:
        value.kind = SHAPE_TUPLE  # (one number)
        return value^
    var count = axes.call.count(said)
    if count >= 0:
        for k in range(count):  # small-loop(a list of numbers)
            if axes.call.at(said + "." + String(k)) < 0:
                return ShapeValue(SHAPE_UNKNOWN)  # (a list of lists)
        value.kind = SHAPE_TUPLE
        value.dims.append(count)
        return value^
    return ShapeValue(SHAPE_UNKNOWN) if said in given.said else value^


def _scope(op: _Operation, axes: _Axes, given: _Given) -> ShapeScope:
    """What the names of the entry's expressions stand for in this call (catalog/shape_expression.mojo)."""
    var scope = ShapeScope()
    var lists: List[String] = ["parameters", "holds"]
    for l in range(len(lists)):  # small-loop(two lists)
        var listed = json_member(op.doc, op.call, lists[l])
        for k in range(json_count(op.doc, listed)):  # small-loop(one operation's arguments)
            var row = json_item(op.doc, listed, k)
            var kinds = json_string(op.doc, json_member(op.doc, row, "kind"))
            if kinds.find("array") < 0 and kinds.find("tensor") < 0:
                continue
            var name = json_string(op.doc, json_member(op.doc, row, "name"))
            var other = json_string(op.doc, json_member(op.doc, row, "argument"))
            if other.byte_length() == 0:
                other = name.copy()
            var value = _array_value(name, other, axes, given)
            if l == 1 and value.kind == SHAPE_NONE:  # (the object holds it: it is there, and its shape is not said)
                value = ShapeValue(SHAPE_UNKNOWN)
            scope.put(name, value)
            scope.put(other, value)
    for k in range(len(axes.names)):  # small-loop(one call's symbols)
        scope.symbols.append(axes.names[k].copy())
        scope.lengths.append(axes.lengths[k])
    return scope^


def _hold_truths(mut report: _Report, op: _Operation, parameters: Int, axes: _Axes, given: _Given):
    """An argument's `must`, a truth of the call, holds, or the operation refuses the argument; asked where the argument is given."""
    var scope = ShapeScope()
    for k in range(json_count(op.doc, parameters)):  # small-loop(one operation's arguments)
        var row = json_item(op.doc, parameters, k)
        var must = json_string(op.doc, json_member(op.doc, row, "must"))
        var name = json_string(op.doc, json_member(op.doc, row, "name"))
        if must.byte_length() == 0 or (name not in given.said and json_string(op.doc, json_member(op.doc, row, "argument")) not in given.said):
            continue
        if len(scope.arrays) == 0:
            scope = _scope(op, axes, given)
        var got = String("")
        for g in range(len(given.names)):  # small-loop(the call's arrays)
            if given.tensors[g].shaped:
                got += (", " if got.byte_length() > 0 else "") + given.names[g] + " " + shape_text(given.tensors[g].dims)
        try:
            var known = False
            if not shape_holds(must, scope, axes.call, known) and known:
                report.problem(_ARGUMENT, name, name + " must satisfy " + must + ": the shapes are " + got, _one(must))
        except why:
            report.problem(_ARGUMENT, name, name + " must satisfy " + must + ": " + String(why), _one(must))


def _expressed(mut report: _Report, op: _Operation, rule: String, axes: _Axes, given: _Given, mut t: _Tensor):
    """The answer's shape by the expression `rule`."""
    try:
        var value = shape_expression(rule, _scope(op, axes, given), axes.call)
        if value.kind == SHAPE_TUPLE:
            t.shaped = True
            t.dims = value.dims.copy()
    except why:
        report.problem(_ARGUMENT, String(""), String(why), List[String]())


def _ruled(mut report: _Report, op: _Operation, rule: String, plan: JsonDoc, step: Int, axes: _Axes, given: _Given, mut t: _Tensor):
    """The answer's shape by a rule over the shapes of the step's tensors, in the order of the operation's arguments."""
    if is_shape_expression(rule):
        _expressed(report, op, rule, axes, given, t)
        return
    var shapes = List[List[Int]]()
    var names = List[String]()
    var parameters = json_member(op.doc, op.call, "parameters")
    for k in range(json_count(op.doc, parameters)):  # small-loop(one operation's arguments)
        var name = json_string(op.doc, json_member(op.doc, json_item(op.doc, parameters, k), "name"))
        for g in range(len(given.names)):  # small-loop(the call's arrays)
            if given.names[g] == name:
                if not given.tensors[g].shaped:
                    return
                if rule == "lead":
                    shapes.append(_leading(json_string(op.doc, json_member(op.doc, json_item(op.doc, parameters, k), "shape")),
                                           given.tensors[g].dims))
                else:
                    shapes.append(given.tensors[g].dims.copy())
                names.append(name.copy())
    if given.literal:
        return
    try:
        var known = True
        var dims: List[Int]
        if reads_names(rule):
            dims = shape_by_names(rule, names, shapes, axes.call, known)
        else:
            dims = answer_shape(rule, plan, json_member(plan, step, "values"), shapes, axes.call, known)
        if known:
            t.shaped = True
            t.dims = dims^
    except why:
        report.problem(_ARGUMENT, String(""), String(why), List[String]())


def _hold_alike(mut report: _Report, op: _Operation, parameters: Int, given: _Given):
    """An argument whose row names another in `shape_of` (a mask, its image) has that one's shape."""
    for g in range(len(given.names)):  # small-loop(the call's arrays)
        var row = op.argument(parameters, given.names[g])
        var other = json_string(op.doc, json_member(op.doc, row, "shape_of")) if row >= 0 else String("")
        if other.byte_length() == 0 or not given.tensors[g].shaped:
            continue
        for k in range(len(given.names)):  # small-loop(the call's arrays)
            if given.names[k] != other or not given.tensors[k].shaped:
                continue
            var wanted = shape_text(given.tensors[k].dims)
            var got = shape_text(given.tensors[g].dims)
            if got != wanted:
                report.problem(_ARGUMENT, given.names[g], given.names[g] + " must have the shape of " + other + ", " + wanted + ", and is "
                               + got, _one(wanted))


def _all_read(given: _Given) -> Bool:
    """Whether the shape of every array of the step is known: none is written as numbers, none is an answer of a shape that no one could say."""
    for g in range(len(given.tensors)):  # small-loop(the call's arrays)
        if not given.tensors[g].shaped:
            return False
    return not given.literal


def _formed(mut report: _Report, op: _Operation, row: Int, axes: _Axes, given: _Given, mut t: _Tensor) raises:
    """The answer's shape by the symbols the arrays bound: of several forms the one of most axes whose every length is known. The arrays'
    shapes decide which of them it is ("[] or [B]": one state, or a batch), so none is said where one of those is not known. A length the
    operation would refuse is a problem."""
    var forms = _forms(json_string(op.doc, json_member(op.doc, row, "shape")))
    if len(forms) > 1 and not _all_read(given):
        return
    var rows = json_string(op.doc, json_member(op.doc, row, "rows"))
    for f in range(len(forms)):  # small-loop(a shape's forms)
        if _any_rank(forms[f]) or (_stacks(forms[f]) and not axes.stacked):
            continue
        var dims = List[Int]()
        var first = 0
        if _stacks(forms[f]):
            dims = axes.lead.copy()
            first = 1
        var whole = True
        for a in range(first, len(forms[f])):  # small-loop(a shape's axes)
            var said = forms[f][a].copy()
            var at = axes.at(said)
            if at >= 0 and axes.lengths[at] == _NO_AXIS:
                continue
            if a == 0 and rows.byte_length() > 0:
                said = rows.copy()
            var known = True
            try:
                dims.append(_extent(said, axes, known))
            except refused:
                report.problem(_ARGUMENT, String(""), String(refused), List[String]())
                return
            whole = whole and known
        if whole and (not t.shaped or len(dims) > len(t.dims)):
            t.shaped = True
            t.dims = dims^


def _answers(mut report: _Report, op: _Operation, plan: JsonDoc, step: Int, axes: _Axes, given: _Given, mut tensors: List[_Tensor],
             device_rows: Int) raises:
    """The step's answers, as tensors the later steps name, and its row of the report."""
    var doc_row = json_add_object(report.doc)
    json_put(report.doc, doc_row, "step", json_add_string(report.doc, report.step))
    json_put(report.doc, doc_row, "operation", json_add_string(report.doc, report.operation))
    var devices = json_add_array(report.doc)
    for k in range(json_count(op.doc, device_rows)):  # small-loop(two devices)
        json_push(report.doc, devices, json_add_string(report.doc, json_string(op.doc, json_item(op.doc, device_rows, k))))
    json_put(report.doc, doc_row, "devices", devices)
    var mapped = json_string(op.doc, json_member(op.doc, op.entry, "vmap"))
    json_put(report.doc, doc_row, "vmap", json_add_string(report.doc, mapped) if mapped.byte_length() > 0 else json_add_null(report.doc))
    var outputs = json_add_array(report.doc)
    # (each element of an elementwise function's answer is of the same element of its arrays, which broadcast)
    var facets = _texts_in(op.doc, json_member(op.doc, op.entry, "facets"))
    var elementwise = op.prefix.byte_length() == 0 and String("elementwise") in facets
    for k in range(json_count(op.doc, op.returns)):  # small-loop(one operation's answers)
        var row = json_item(op.doc, op.returns, k)
        var name = json_string(op.doc, json_member(op.doc, row, "name"))
        var t = _Tensor(report.step + "." + name, json_string(op.doc, json_member(op.doc, row, "dtype")))
        var followed = json_string(op.doc, json_member(op.doc, row, "dtype_of"))
        var shaped_as = json_string(op.doc, json_member(op.doc, row, "shape_of"))
        var sparse_as = json_string(op.doc, json_member(op.doc, row, "sparse_of"))
        t.sparse = json_kind(op.doc, json_member(op.doc, row, "sparse")) == JSON_TRUE
        for g in range(len(given.names)):  # small-loop(the call's arrays)
            if given.names[g] == followed:
                t.dtype = given.tensors[g].dtype.copy()
            if given.names[g] == shaped_as and given.tensors[g].shaped:
                t.shaped = True
                t.dims = given.tensors[g].dims.copy()
            if given.names[g] == sparse_as and given.tensors[g].sparse:
                t.sparse = True
        var kind = json_string(op.doc, json_member(op.doc, row, "kind"))
        var rule = json_string(op.doc, json_member(op.doc, row, "rule"))
        if kind == "scalar":
            t.shaped = True
        elif rule.byte_length() > 0:
            _ruled(report, op, rule, plan, step, axes, given, t)
        elif not t.shaped:
            _formed(report, op, row, axes, given, t)
            if not t.shaped and elementwise:
                _ruled(report, op, String("broadcast"), plan, step, axes, given, t)
        # (whole numbers carry no gradient)
        t.live = given.live and not (t.dtype.startswith("I") or t.dtype.startswith("U") or t.dtype == "BOOL" or t.dtype == "TEXT")
        var out_row = json_add_object(report.doc)
        json_put(report.doc, out_row, "name", json_add_string(report.doc, t.name))
        if t.shaped:
            var dims = json_add_array(report.doc)
            for a in range(len(t.dims)):  # small-loop(a shape's axes)
                json_push(report.doc, dims, json_add_int(report.doc, t.dims[a]))
            json_put(report.doc, out_row, "shape", dims)
        else:
            json_put(report.doc, out_row, "shape", json_add_null(report.doc))
            if kind != "estimator" and kind != "object" and kind != "none":  # (an object, or nothing, has no shape to be known)
                var why = json_string(op.doc, json_member(op.doc, row, "undecided"))
                report.untold("the shape of " + t.name + " is decided by the call" + (": " + why if why.byte_length() > 0 else String("")))
        json_put(report.doc, out_row, "dtype", json_add_string(report.doc, t.dtype) if t.dtype.byte_length() > 0
                 else json_add_null(report.doc))
        json_push(report.doc, outputs, out_row)
        if k == 0:
            var first = t.copy()
            first.name = report.step.copy()
            first.made = op.made.copy()
            first.fitted = op.fits()
            var targets = axes.at(String(_TARGETS))
            if op.of_estimator() and targets >= 0:
                first.targets = axes.lengths[targets]
            for g in range(len(given.names)):  # small-loop(the call's arrays)
                if given.names[g] == "X" and given.tensors[g].shaped and len(given.tensors[g].dims) == 2:
                    first.columns = given.tensors[g].dims[1]
            tensors.append(first^)
        tensors.append(t^)
    json_put(report.doc, doc_row, "outputs", outputs)
    json_push(report.doc, report.steps, doc_row)


def _fitted_before(tensors: List[_Tensor], made: String) -> Bool:
    """Whether an earlier step fits an object of the class `made`."""
    for k in range(len(tensors)):  # small-loop(the composition's tensors)
        if tensors[k].fitted and tensors[k].made == made:
            return True
    return False


def _of_object(plan: JsonDoc, step: Int, op: _Operation, tensors: List[_Tensor], mut report: _Report, mut axes: _Axes, mut given: _Given) raises:
    """The object a class's method is called of: the step that made it gives the arrays it holds, and the columns it was fitted on. Where
    the step does not name it, and the method needs one, the report says that it was not judged."""
    var holds = json_member(op.doc, op.call, "holds")
    var held = _names_in(op.doc, holds)
    var fits = (op.of_estimator() and _named_row(op.doc, json_member(op.doc, op.entry, "methods"), String("fit"), String("name")) >= 0)
    var name = json_string(plan, json_member(plan, step, "object"))
    if name.byte_length() == 0:
        if op.session:
            for k in range(len(held)):  # small-loop(the arrays one object holds)
                if held[k] not in given.said:
                    report.problem(_ARGUMENT, held[k], report.operation + " needs its argument " + held[k] + ", which the object holds: give it, "
                                   + "or name the step that made the object as the step's object", List[String]())
        elif op.needs_fit() and not _fitted_before(tensors, op.made):
            report.problem(_ARGUMENT, String("object"), report.operation + " reads what a fit found, and no step before it fits " + op.made
                           + ": fit one, and name that step as the step's object", _one(op.made + ".fit"))
        elif len(held) > 0 or (fits and not op.fits()):
            report.untold("which object it is called of is not said, so its shapes are not judged against it: name the step that made it as "
                          + "the step's object")
        return
    var which = _tensor_named(tensors, name)
    if which < 0:
        report.problem(_ARGUMENT, String("object"), "no step before this one is named '" + name + "'", _tensor_names(tensors))
        return
    ref maker = tensors[which]
    if fits and maker.made != op.made:
        var is_of = maker.made.copy()
        if is_of.byte_length() == 0:
            is_of = String("no object of a class")
        report.problem(_ARGUMENT, String("object"), report.operation + " is a method of " + op.made + ", and " + name + " is " + is_of,
                       _one(op.made))
        return
    if op.needs_fit() and not maker.fitted:
        report.problem(_ARGUMENT, String("object"), name + " is an answer of " + op.made + ", and not the step that fits it", _one(op.made + ".fit"))
        return
    if fits and maker.targets != -1 and axes.at(String(_TARGETS)) < 0:
        axes.put(String(_TARGETS), maker.targets, name + "'s y")
    for k in range(len(held)):  # small-loop(the arrays one object holds)
        var at = _tensor_named(tensors, name + "." + held[k])
        if at >= 0 and held[k] not in given.said:
            var t = tensors[at].copy()
            _take(report, op, _named_row(op.doc, holds, held[k], String("name")), held[k], t, axes, given)
            given.said.append(held[k].copy())
    for g in range(len(given.names)):  # small-loop(the call's arrays)
        ref x = given.tensors[g]
        if fits and given.names[g] == "X" and maker.columns >= 0 and x.shaped and len(x.dims) == 2 and x.dims[1] != maker.columns:
            report.problem(_ARGUMENT, String("X"), "X has " + String(x.dims[1]) + " columns, and " + name + " was fitted on "
                           + String(maker.columns), _one(String(maker.columns)))


def _numbers(plan: JsonDoc, step: Int, op: _Operation, parameters: Int, mut axes: _Axes):
    """What the call gives beside its arrays, or has by default (`_Axes.call`), and its whole numbers as the symbols "=name"."""
    var values = json_member(plan, step, "values")
    for k in range(json_count(op.doc, parameters)):  # small-loop(one operation's arguments)
        var row = json_item(op.doc, parameters, k)
        var name = json_string(op.doc, json_member(op.doc, row, "name"))
        var node = json_member(plan, values, name)
        try:
            if node >= 0:
                axes.call.take(plan, node, name)
            else:
                axes.call.take(op.doc, json_member(op.doc, row, "default"), name)
            if node >= 0:
                if json_kind(plan, node) == JSON_NUMBER:
                    axes.put("=" + name, json_number_int(plan, node), name.copy())
            elif json_kind(op.doc, json_member(op.doc, row, "default")) == JSON_NUMBER:
                axes.put("=" + name, json_number_int(op.doc, json_member(op.doc, row, "default")), name.copy())
        except:
            continue  # (no whole number: no axis has it for its length)


def _members_known(plan: JsonDoc, node: Int, known: List[String], what: String, mut report: _Report):
    """Refuses a member that the composition's form does not have: passed over, it would be judged as if it were not there."""
    for k in range(json_count(plan, node)):  # small-loop(a step's members)
        ref name = plan.names[node][k]
        if name not in known:
            var near = near_word(name, known)
            report.problem(_ARGUMENT, name, what + " has no member '" + name + "'"
                           + (": the nearest is " + near if near.byte_length() > 0 else String("")), known)


def _step(held: CatalogIndex, plan: JsonDoc, step: Int, device: String, asks_gradient: Bool, mut tensors: List[_Tensor],
          mut report: _Report) raises:
    var none = List[String]()
    var members: List[String] = ["name", "operation", "arrays", "values", "settings", "object"]
    _members_known(plan, step, members, String("a step"), report)
    if report.operation.byte_length() == 0:
        report.problem(_ARGUMENT, String("operation"), "the step names no operation", none)
        return
    var alternatives = List[String]()
    var op = _operation(held, report.operation, alternatives)
    if op.call < 0:
        report.problem(_OPERATION, String(""), "no operation is named '" + report.operation + "'", alternatives)
        return
    if op.prefix.byte_length() == 0 and json_string(op.doc, json_member(op.doc, op.entry, "composable")) != "node":
        # (a class is made, then one of its methods is a step)
        var methods = _names_in(op.doc, json_member(op.doc, op.entry, "methods"))
        for k in range(len(methods)):  # small-loop(a class's methods)
            methods[k] = report.operation + "." + methods[k]
        report.problem(_OPERATION, String(""), report.operation + " is no step of a composed program"
                       + (": name one of its methods" if len(methods) > 0 else ""), methods)
        return
    var device_rows = json_member(op.doc, op.entry, "devices")
    var devices = _texts_in(op.doc, device_rows)
    if device.byte_length() > 0 and device not in devices:
        report.problem(_DEVICE, String("device"), report.operation + " does not run on the " + device, devices)
    var parameters = json_member(op.doc, op.call, "parameters")
    var axes = _Axes()
    _numbers(plan, step, op, parameters, axes)
    var given = _Given()
    var blocks: List[String] = ["settings", "values", "arrays"]
    for block in range(len(blocks)):  # small-loop(the three members that give arguments)
        var member = json_member(plan, step, blocks[block])
        if member >= 0 and json_kind(plan, member) != JSON_OBJECT:
            report.problem(_ARGUMENT, blocks[block], blocks[block] + " is a JSON object, {argument: value}", none)
            continue
        # (the settings are the parameters the method's class is made with; a function has none)
        var listed = parameters
        if block == 0:
            listed = json_member(op.doc, op.entry, "parameters") if op.prefix.byte_length() > 0 and not op.session else -1
        for k in range(json_count(plan, member)):  # small-loop(a step's arguments)
            var argument = plan.names[member][k].copy()
            var node = json_item(plan, member, k)
            var row = op.argument(listed, argument) if block > 0 else _named_row(op.doc, listed, argument, String("name"))
            if row < 0:
                var known = _names_in(op.doc, listed)
                var near = near_word(argument, known)
                report.problem(_ARGUMENT, argument, report.operation + " has no argument '" + argument + "'"
                               + (": the nearest is " + near if near.byte_length() > 0 else String("")), known)
                continue
            if block > 0:
                given.said.append(argument.copy())
            if block < 2:
                # (a value that is a list of numbers, "list|tuple|array", is no array of a rule, though its row says its shape)
                var kinds = json_string(op.doc, json_member(op.doc, row, "kind"))
                given.literal = given.literal or (block == 1 and json_kind(plan, node) == JSON_ARRAY and kinds.find("list") < 0
                                                  and kinds.find("tuple") < 0 and json_member(op.doc, row, "shape") >= 0)
                _check_value(report, plan, node, op, row, argument)
                continue
            var several = json_kind(plan, node) == JSON_ARRAY
            if several:
                given.lists.append(argument.copy())
            for i in range(json_count(plan, node) if several else 1):  # small-loop(one argument's tensors)
                var name = json_string(plan, json_item(plan, node, i) if several else node)
                var which = _tensor_named(tensors, name)
                if which < 0:
                    report.problem(_ARGUMENT, argument, "no input and no step before this one is named '" + name + "'", _tensor_names(tensors))
                    given.literal = True  # (a tensor is missing: no rule is asked of the others)
                    continue
                var t = tensors[which].copy()
                if several:
                    var alone = _Axes()  # (the items of a list may differ in length)
                    _take(report, op, row, argument, t, alone, given)
                else:
                    _take(report, op, row, argument, t, axes, given)
    _of_object(plan, step, op, tensors, report, axes, given)
    _settle(report, axes)
    _hold_alike(report, op, parameters, given)
    _hold_truths(report, op, parameters, axes, given)
    for k in range(json_count(op.doc, parameters)):  # small-loop(one operation's arguments)
        var row = json_item(op.doc, parameters, k)
        var name = json_string(op.doc, json_member(op.doc, row, "name"))
        var other = json_string(op.doc, json_member(op.doc, row, "argument"))
        if (json_kind(op.doc, json_member(op.doc, row, "required")) == JSON_TRUE and name not in given.said
                and (other.byte_length() == 0 or other not in given.said)):
            report.problem(_ARGUMENT, name, report.operation + " needs its argument " + name, none)
    if given.unsure and asks_gradient:
        report.untold("the catalog does not say whether a gradient passes " + report.operation)
    _answers(report, op, plan, step, axes, given, tensors, device_rows)


# ---- the composition


def _inputs(plan: JsonDoc, root: Int, mut tensors: List[_Tensor], mut report: _Report) raises:
    """The composition's inputs, each with its shape and type."""
    var inputs = json_member(plan, root, "inputs")
    if inputs >= 0 and json_kind(plan, inputs) != JSON_OBJECT:
        raise Error("ValueError: mojolearn.catalog.validate: inputs must be a JSON object, {\"x\": {\"shape\": [64, 8], \"dtype\": \"F32\"}}")
    var members: List[String] = ["shape", "dtype", "sparse"]
    for k in range(json_count(plan, inputs)):  # small-loop(the composition's inputs)
        var node = json_item(plan, inputs, k)
        var dtype = _dtype_named(json_string(plan, json_member(plan, node, "dtype")))
        if dtype.byte_length() == 0:
            dtype = String("F32")
        var t = _Tensor(plan.names[inputs][k].copy(), dtype^)
        t.sparse = json_kind(plan, json_member(plan, node, "sparse")) == JSON_TRUE
        _members_known(plan, node, members, "the input " + t.name, report)
        var shape = json_member(plan, node, "shape")
        t.shaped = json_kind(plan, shape) == JSON_ARRAY
        for a in range(json_count(plan, shape)):  # small-loop(a shape's axes)
            var item = json_item(plan, shape, a)
            var length = json_number_int(plan, item) if json_kind(plan, item) == JSON_NUMBER else -1
            if length < 0:
                raise Error("ValueError: mojolearn.catalog.validate: the shape of the input " + t.name + " must be a list of whole numbers, "
                            + "the lengths of its axes, got '" + plan.text[item] + "' for axis " + String(a))
            t.dims.append(length)
        if not t.shaped:
            report.untold("no shape is given of the input " + t.name)
        tensors.append(t^)


def catalog_validate(held: CatalogIndex, composition: String, device: String) raises -> String:
    """The report (module note) on a composition's JSON text, as indented JSON; `device` "gpu", "cpu" or "" for either."""
    var plan = JsonDoc()
    var root = catalog_json(plan, composition, "the composition")
    var steps = json_member(plan, root, "steps")
    if json_kind(plan, root) != JSON_OBJECT or json_kind(plan, steps) != JSON_ARRAY or json_count(plan, steps) == 0:
        raise Error("ValueError: mojolearn.catalog.validate: composition must be a JSON object with a list of steps, each {\"name\", "
                    + "\"operation\", \"arrays\", \"values\"}, and the inputs' shapes, {\"inputs\": {\"x\": {\"shape\": [64, 8]}}}")
    var report = _Report()
    var members: List[String] = ["inputs", "steps", "gradient"]
    _members_known(plan, root, members, String("the composition"), report)
    var tensors = List[_Tensor]()
    _inputs(plan, root, tensors, report)
    var asked = _texts_in(plan, json_member(plan, root, "gradient"))
    for k in range(len(asked)):  # small-loop(the inputs a gradient is asked of)
        var at = _tensor_named(tensors, asked[k])
        if at >= 0:
            tensors[at].live = True
            continue
        report.problem(_ARGUMENT, String("gradient"), "no input is named '" + asked[k] + "'", _tensor_names(tensors))
    for k in range(json_count(plan, steps)):  # small-loop(the composition's steps)
        var step = json_item(plan, steps, k)
        report.step = json_string(plan, json_member(plan, step, "name"))
        if report.step.byte_length() == 0:
            report.step = "step" + String(k)
        report.operation = json_string(plan, json_member(plan, step, "operation"))
        _step(held, plan, step, device, len(asked) > 0, tensors, report)
    json_put(report.doc, report.root, "valid", json_add_bool(report.doc, json_count(report.doc, report.problems) == 0))
    json_put(report.doc, report.root, "steps", report.steps)
    json_put(report.doc, report.root, "problems", report.problems)
    json_put(report.doc, report.root, "unknown", report.unknown)
    return catalog_json_text(report.doc, report.root)
