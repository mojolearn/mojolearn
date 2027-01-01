# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A COMPOSITION DESCRIBED, JUDGED BEFORE ANYTHING IS RECORDED (lane w1353): steps of the library's operations by their paths, the
inputs by their shapes and types, and which step does not fit the ones before it. A program that is already recorded, or saved, is
Program.validate's (autograd/program_validate.mojo), which knows the session's own operations too; this one reads the catalog's
entries and nothing else, so it needs no data, no session and no device.

THE COMPOSITION, a JSON object:
  inputs     {name: {"shape": [64, 8], "dtype": "F32"}}; without a dtype, F32
  steps      [{"name", "operation": a path of the catalog, or "Class.method", "arrays": {argument: a tensor's name, or a list of them},
             "values": {argument: value}, "settings": {parameter: value} the method's class is made with}], in order. A tensor is an input or an earlier step: "qr" is its first answer, "qr.R" its
             answer R. A step without a name is "step0", "step1", ...
  gradient   [the inputs a gradient is asked of]

WHAT IS JUDGED OF A STEP, each from the entry's own members (tools/ops/gen_catalog.py `entry_of`): the operation exists; it can be a
step; it runs on the device asked; its arguments are its own, the required ones are there, a word is one it takes, a number lies in its
range; each array has a type it takes and a count of axes it takes; and THE AXES THAT SHARE A SYMBOL HAVE ONE LENGTH (`_Axes`). Its
answers' shapes follow from the same symbols, and feed the next steps. A gradient goes on through the arguments the entry's
`gradients` says have a derivative, and ends, as a problem, at the first that has none.

THE REPORT, a JSON object: valid; steps [{step, operation, devices, vmap, outputs: [{name, shape, dtype}]}]; problems [{error, step,
operation, argument, message, alternatives}], `error` an identifier of core/error_identifiers.mojo; unknown [{step, why}]: what the entry
does not say, never guessed: a shape that is null, a gradient behind it.

Serial by nature: each step's shapes come from the steps before it. Host work over a few entries a call. No state."""
from core.float_text import decimal_float64
from core.native_json_value import (
    JSON_ARRAY, JSON_NUMBER, JSON_OBJECT, JSON_STRING, JSON_TRUE, JsonDoc, json_add_array, json_add_bool, json_add_int,
    json_add_null, json_add_object, json_add_string, json_count, json_item, json_kind, json_member, json_number_int, json_push, json_put,
    json_string,
)
from core.near_word import near_word
from catalog.describe import _entry, _nearest, _row_of, catalog_json, catalog_json_text
from catalog.kept import CatalogIndex

comptime _ARGUMENT: StaticString = "INVALID_ARGUMENT"
comptime _OPERATION: StaticString = "UNSUPPORTED_OPERATION"
comptime _DEVICE: StaticString = "NO_DEVICE_FORM"
comptime _GRADIENT: StaticString = "UNSUPPORTED_GRADIENT"


struct _Tensor(Copyable, Movable):
    """What is known of one tensor: its type ("": not stated), its axes where `shaped`, and whether a gradient asked for goes through it."""
    var name: String
    var dtype: String
    var shaped: Bool
    var dims: List[Int]
    var live: Bool

    def __init__(out self, var name: String, var dtype: String):
        self.name = name^
        self.dtype = dtype^
        self.shaped = False
        self.dims = List[Int]()
        self.live = False


struct _Axes(Movable):
    """The symbols of one call's shapes: the length each has, and the axis that said so."""
    var names: List[String]
    var lengths: List[Int]
    var places: List[String]

    def __init__(out self):
        self.names = List[String]()
        self.lengths = List[Int]()
        self.places = List[String]()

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


def _shape_text(dims: List[Int]) -> String:
    var text = String("(")
    for k in range(len(dims)):  # small-loop(a shape's axes)
        text += (", " if k > 0 else "") + String(dims[k])
    return text + ("," if len(dims) == 1 else "") + ")"


def _joined(words: List[String]) -> String:
    var text = String("")
    for k in range(len(words)):  # small-loop(one list's words)
        text += (", " if k > 0 else "") + words[k]
    return text^


def _forms(shape: String) -> List[List[String]]:
    """The forms of an entry's shape, each its axes' symbols: "[n] or [n,k]" is two (gen_catalog.py `shape_forms`)."""
    var forms = List[List[String]]()
    var first = shape.find("[")
    while first >= 0:  # small-loop(a shape's forms: one or two)
        var last = shape.find("]", first)
        if last < 0:
            break
        forms.append(_parts(String(shape[byte=first + 1:last]), String(",")))
        first = shape.find("[", last)
    return forms^


def _any_rank(form: List[String]) -> Bool:
    """Whether a form of a shape leaves its axes open ("[...]", "[n,...]")."""
    return len(form) > 0 and form[len(form) - 1] == "..."


def _extent(formula: String, axes: _Axes, mut known: Bool) raises -> Int:
    """An extent the entry states as a formula of its symbols, read from left to right ("n", "m // 2 + 1", "n * k", "3"); `known` False
    where a symbol of it has no length."""
    var words = _parts(formula, String(" "))
    var value = 0
    var does = String("+")
    for k in range(len(words)):  # small-loop(a formula's words: at most five)
        if k % 2 == 1:
            does = words[k].copy()
            continue
        var at = axes.at(words[k])
        var term = 0
        if at >= 0:
            term = axes.lengths[at]
        else:
            try:
                term = Int(words[k])
            except:
                known = False
                return 0
        if does == "+":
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
    """The entry of a step's operation: the whole entry, and the row whose parameters and returns the call has (a class's method's)."""
    var doc: JsonDoc
    var entry: Int
    var call: Int
    #: what stands before an argument's name in `gradients`: "transform." for a class's method
    var prefix: String

    def __init__(out self):
        self.doc = JsonDoc()
        self.entry = -1
        self.call = -1
        self.prefix = String("")


def _operation(held: CatalogIndex, path: String, mut alternatives: List[String]) raises -> _Operation:
    """The operation of that path, or a method of the class its head names; `call` -1 where there is none, and `alternatives`: the nearest
    operations, or the class's methods."""
    var found = _Operation()
    var path_at = held.index.column("path")
    var row = _row_of(held.index, path_at, path)
    if row >= 0:
        found.entry = catalog_json(found.doc, _entry(held, row), "the entry of " + path)
        found.call = found.entry
        return found^
    var dot = path.rfind(".")
    if dot > 0:
        row = _row_of(held.index, path_at, String(path[byte=0:dot]))
    if row < 0:
        alternatives = _parts(_nearest(held.index, path), String(", "))
        return found^
    var method = String(path[byte=dot + 1:path.byte_length()])
    found.entry = catalog_json(found.doc, _entry(held, row), "the entry of " + path)
    var methods = json_member(found.doc, found.entry, "methods")
    found.call = _named_row(found.doc, methods, method, String("name"))
    found.prefix = method + "."
    if found.call < 0:
        alternatives = _names_in(found.doc, methods)
    return found^


# ---- one step


def _tensor_named(tensors: List[_Tensor], name: String) -> Int:
    """The last tensor of that name (a later step of one name hides an earlier one), -1 for none."""
    for k in range(len(tensors) - 1, -1, -1):  # small-loop(the composition's tensors)
        if tensors[k].name == name:
            return k
    return -1


def _check_type(mut report: _Report, op: _Operation, row: Int, argument: String, t: _Tensor):
    """The array's type is one the argument takes, as it is or converted. An estimator converts its own, and labels may be anything."""
    var taken = _parts(json_string(op.doc, json_member(op.doc, row, "dtype")), String("|"))
    var cast = _parts(json_string(op.doc, json_member(op.doc, row, "cast_from")), String("|"))
    if len(taken) == 0 or t.dtype.byte_length() == 0 or op.prefix.byte_length() > 0 or String("labels") in taken:
        return
    if t.dtype in taken or t.dtype in cast:
        return
    for k in range(len(cast)):  # small-loop(the types one argument is converted from)
        if cast[k] not in taken:
            taken.append(cast[k].copy())
    report.problem(_ARGUMENT, argument, argument + " takes " + _joined(taken) + ", and " + t.name + " is " + t.dtype, taken)


def _bind(mut report: _Report, op: _Operation, row: Int, argument: String, t: _Tensor, mut axes: _Axes):
    """The array's axes are as many as the argument takes, and each symbol they bind has one length in the call."""
    var shape = json_string(op.doc, json_member(op.doc, row, "shape"))
    if shape.byte_length() == 0 or not t.shaped:
        return
    var forms = _forms(shape)
    var which = -1
    for k in range(len(forms)):  # small-loop(a shape's forms)
        if _any_rank(forms[k]):
            if len(t.dims) >= len(forms[k]) - 1:
                which = k
        elif len(forms[k]) == len(t.dims):
            which = k
    if which < 0 and op.prefix.byte_length() > 0 and argument != "X" and len(t.dims) == 1:
        which = 0  # (an estimator takes a y of one output, "[n,t]", without its second axis)
    if which < 0:
        var wanted = List[String]()
        wanted.append(shape.copy())
        report.problem(_ARGUMENT, argument, argument + " has the shape " + shape + ", and " + t.name + " is " + _shape_text(t.dims), wanted)
        return
    for a in range(min(len(forms[which]), len(t.dims))):  # small-loop(a shape's axes)
        ref symbol = forms[which][a]
        if symbol == "...":
            break
        var place = argument + "." + String(a)
        var at = axes.at(symbol)
        if at < 0:
            axes.put(symbol, t.dims[a], place^)
        elif axes.lengths[at] != t.dims[a]:
            var wanted = List[String]()
            wanted.append(String(axes.lengths[at]))
            report.problem(_ARGUMENT, argument, "axis " + String(a) + " of " + argument + " is " + String(t.dims[a]) + " long, and "
                           + axes.places[at] + " is " + String(axes.lengths[at]) + ": both are " + symbol + " of the operation", wanted)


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


def _check_value(mut report: _Report, plan: JsonDoc, node: Int, op: _Operation, row: Int, argument: String, mut axes: _Axes):
    """A word is one the argument takes, a number lies in its range. A whole number named as a symbol of the shapes is its length."""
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
            var wanted = List[String]()
            wanted.append(said.copy())
            report.problem(_ARGUMENT, argument, argument + " must be " + said + ", got " + plan.text[node], wanted)
        elif axes.at(argument) < 0:
            axes.put(argument, json_number_int(plan, node), argument.copy())
    except:
        return  # (a number this reader has no value of, or no whole one: nothing is said of it)


def _reaches(mut report: _Report, op: _Operation, argument: String, mut unsure: Bool) -> Bool:
    """Whether a gradient goes on through `argument`, by the entry's `gradients`; a refusal is a problem, and what the entry does not
    say is `unsure`."""
    var rows = json_member(op.doc, op.entry, "gradients")
    var row = _named_row(op.doc, rows, op.prefix + argument, String("argument"))
    if row < 0:
        unsure = True
        return False
    if json_kind(op.doc, json_member(op.doc, row, "derivative")) == JSON_TRUE:
        return True
    var served = List[String]()
    for k in range(json_count(op.doc, rows)):  # small-loop(one operation's arguments)
        var other = json_item(op.doc, rows, k)
        if json_kind(op.doc, json_member(op.doc, other, "derivative")) == JSON_TRUE:
            served.append(json_string(op.doc, json_member(op.doc, other, "argument")))
    report.problem(_GRADIENT, argument, "no gradient passes " + argument + " of " + report.operation + " ("
                   + json_string(op.doc, json_member(op.doc, row, "reason")) + ")"
                   + (": its rule serves " + _joined(served) if len(served) > 0 else String("")), served)
    return False


def _answers(mut report: _Report, op: _Operation, axes: _Axes, given: List[_Tensor], given_as: List[String], live: Bool, mut tensors: List[_Tensor],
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
    var returns = json_member(op.doc, op.call, "returns")
    for k in range(json_count(op.doc, returns)):  # small-loop(one operation's answers)
        var row = json_item(op.doc, returns, k)
        var name = json_string(op.doc, json_member(op.doc, row, "name"))
        var t = _Tensor(report.step + "." + name, json_string(op.doc, json_member(op.doc, row, "dtype")))
        var followed = json_string(op.doc, json_member(op.doc, row, "dtype_of"))
        var shaped_as = json_string(op.doc, json_member(op.doc, row, "shape_of"))
        for g in range(len(given)):  # small-loop(the call's arrays)
            if given_as[g] == followed:
                t.dtype = given[g].dtype.copy()
            if given_as[g] == shaped_as and given[g].shaped:
                t.shaped = True
                t.dims = given[g].dims.copy()
        var shape = json_string(op.doc, json_member(op.doc, row, "shape"))
        var kind = json_string(op.doc, json_member(op.doc, row, "kind"))
        if kind == "scalar":
            t.shaped = True
        elif not t.shaped and shape.byte_length() > 0:
            var forms = _forms(shape)
            if len(forms) == 1 and not _any_rank(forms[0]):
                t.shaped = True
                for a in range(len(forms[0])):  # small-loop(a shape's axes)
                    var said = forms[0][a].copy()
                    if a == 0:
                        var rows = json_string(op.doc, json_member(op.doc, row, "rows"))
                        if rows.byte_length() > 0:
                            said = rows^
                    var known = True
                    t.dims.append(_extent(said, axes, known))
                    t.shaped = t.shaped and known
                if not t.shaped:
                    t.dims.clear()
        # (whole numbers carry no gradient)
        t.live = live and not (t.dtype.startswith("I") or t.dtype.startswith("U") or t.dtype == "BOOL" or t.dtype == "TEXT")
        var out_row = json_add_object(report.doc)
        json_put(report.doc, out_row, "name", json_add_string(report.doc, t.name))
        if t.shaped:
            var dims = json_add_array(report.doc)
            for a in range(len(t.dims)):  # small-loop(a shape's axes)
                json_push(report.doc, dims, json_add_int(report.doc, t.dims[a]))
            json_put(report.doc, out_row, "shape", dims)
        else:
            json_put(report.doc, out_row, "shape", json_add_null(report.doc))
            report.untold("the shape of " + t.name + " is decided by the call")
        json_put(report.doc, out_row, "dtype", json_add_string(report.doc, t.dtype) if t.dtype.byte_length() > 0
                 else json_add_null(report.doc))
        json_push(report.doc, outputs, out_row)
        if k == 0:
            var first = t.copy()
            first.name = report.step.copy()
            tensors.append(first^)
        tensors.append(t^)
    json_put(report.doc, doc_row, "outputs", outputs)
    json_push(report.doc, report.steps, doc_row)


def _step(held: CatalogIndex, plan: JsonDoc, step: Int, device: String, asks_gradient: Bool, mut tensors: List[_Tensor],
          mut report: _Report) raises:
    var none = List[String]()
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
    var names = _names_in(op.doc, parameters)
    var axes = _Axes()
    var given = List[_Tensor]()
    var given_as = List[String]()
    var said = List[String]()  # the arguments the step gives
    var live = False
    var unsure = False
    # the numbers before the arrays: a whole number that is a length of the shapes is known when the arrays are read
    var blocks: List[String] = ["settings", "values", "arrays"]
    for block in range(len(blocks)):  # small-loop(the three members that give arguments)
        var member = json_member(plan, step, blocks[block])
        if member >= 0 and json_kind(plan, member) != JSON_OBJECT:
            report.problem(_ARGUMENT, blocks[block], blocks[block] + " is a JSON object, {argument: value}", none)
            continue
        # (the settings are the parameters the method's class is made with; a function has none)
        var listed = parameters
        if block == 0:
            listed = json_member(op.doc, op.entry, "parameters") if op.prefix.byte_length() > 0 else -1
        for k in range(json_count(plan, member)):  # small-loop(a step's arguments)
            var argument = plan.names[member][k].copy()
            var node = json_item(plan, member, k)
            var row = _named_row(op.doc, listed, argument, String("name"))
            if row < 0:
                var known = _names_in(op.doc, listed)
                var near = near_word(argument, known)
                report.problem(_ARGUMENT, argument, report.operation + " has no argument '" + argument + "'"
                               + (": the nearest is " + near if near.byte_length() > 0 else String("")), known)
                continue
            if block > 0:
                said.append(argument.copy())
            if block < 2:
                _check_value(report, plan, node, op, row, argument, axes)
                continue
            var several = json_kind(plan, node) == JSON_ARRAY
            for i in range(json_count(plan, node) if several else 1):  # small-loop(one argument's tensors)
                var name = json_string(plan, json_item(plan, node, i) if several else node)
                var which = _tensor_named(tensors, name)
                if which < 0:
                    var all = List[String]()
                    for t in range(len(tensors)):  # small-loop(the composition's tensors)
                        all.append(tensors[t].name.copy())
                    report.problem(_ARGUMENT, argument, "no input and no step before this one is named '" + name + "'", all)
                    continue
                var t = tensors[which].copy()
                _check_type(report, op, row, argument, t)
                if several:
                    var alone = _Axes()  # (the items of a list may differ in length)
                    _bind(report, op, row, argument, t, alone)
                else:
                    _bind(report, op, row, argument, t, axes)
                if t.live:
                    live = _reaches(report, op, argument, unsure) or live
                given.append(t^)
                given_as.append(argument.copy())
    for k in range(json_count(op.doc, parameters)):  # small-loop(one operation's arguments)
        var row = json_item(op.doc, parameters, k)
        if json_kind(op.doc, json_member(op.doc, row, "required")) == JSON_TRUE and names[k] not in said:
            report.problem(_ARGUMENT, names[k], report.operation + " needs its argument " + names[k], none)
    if unsure and asks_gradient:
        report.untold("the catalog does not say whether a gradient passes " + report.operation)
    _answers(report, op, axes, given, given_as, live, tensors, device_rows)


# ---- the composition


def _inputs(plan: JsonDoc, root: Int, mut tensors: List[_Tensor], mut report: _Report) raises:
    """The composition's inputs, each with its shape and type."""
    var inputs = json_member(plan, root, "inputs")
    if inputs >= 0 and json_kind(plan, inputs) != JSON_OBJECT:
        raise Error("ValueError: mojolearn.catalog.validate: inputs must be a JSON object, {\"x\": {\"shape\": [64, 8], \"dtype\": \"F32\"}}")
    for k in range(json_count(plan, inputs)):  # small-loop(the composition's inputs)
        var node = json_item(plan, inputs, k)
        var dtype = _dtype_named(json_string(plan, json_member(plan, node, "dtype")))
        if dtype.byte_length() == 0:
            dtype = String("F32")
        var t = _Tensor(plan.names[inputs][k].copy(), dtype^)
        var shape = json_member(plan, node, "shape")
        t.shaped = json_kind(plan, shape) == JSON_ARRAY
        for a in range(json_count(plan, shape)):  # small-loop(a shape's axes)
            t.dims.append(json_number_int(plan, json_item(plan, shape, a)))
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
    var tensors = List[_Tensor]()
    _inputs(plan, root, tensors, report)
    var asked = _texts_in(plan, json_member(plan, root, "gradient"))
    for k in range(len(asked)):  # small-loop(the inputs a gradient is asked of)
        var at = _tensor_named(tensors, asked[k])
        if at >= 0:
            tensors[at].live = True
            continue
        var inputs = List[String]()
        for t in range(len(tensors)):  # small-loop(the composition's inputs)
            inputs.append(tensors[t].name.copy())
        report.problem(_ARGUMENT, String("gradient"), "no input is named '" + asked[k] + "'", inputs)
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
