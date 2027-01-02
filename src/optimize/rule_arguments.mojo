# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HOW THE DERIVATIVE RULE OF A FUNCTION THAT TAKES A PROGRAM READS ITS NODE'S ARGUMENTS and hands them on, once: the saved program
a UserObjective is made from, an option as it was written, whether an argument was given, and (`rule_handed`) all of them as the
members of the backward's call. Out of optimize/rules_solvers.mojo
(bodies unchanged) when the stochastic solvers' rule (sde/rules_sde.mojo) became the second family's to read them.

CARE: once per binding of a rule. A leaf. State: none. Unsafe memory operations: none."""
from core.json_schema_value import json_schema_value
from core.native_json_value import (
    JSON_ARRAY, JSON_NULL, JSON_NUMBER, JSON_OBJECT, JSON_STRING, JsonDoc, json_count, json_escape_into, json_item, json_kind,
    json_member, json_parse, json_string, json_write,
)
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, rule_mark


def rule_quoted(text: String) raises -> String:
    """`text` as one JSON string literal."""
    var bytes = List[UInt8]()
    json_escape_into(bytes, text)
    return String(from_utf8=Span(bytes))


def rule_opened(arguments: String, mut doc: JsonDoc) raises -> Int:
    """The node's arguments parsed into `doc`: their root, or -1 where they are no object."""
    var root = json_parse(doc, List[UInt8](arguments.as_bytes()))
    return root if json_kind(doc, root) == JSON_OBJECT else -1


def rule_objective(form: String, program: String) raises -> String:
    """The JSON of a UserObjective over `program` (as `rule_program_of` answers it), or (`form` "rot", "dot", "rot+dot") over
    that derived form of it: the list [form, program], a value of another type than a path and than a program's words."""
    if form.byte_length() == 0:
        return String("{\"@make\": \"UserObjective\", \"program\": ") + program + "}"
    return String("{\"@make\": \"UserObjective\", \"program\": [\"") + form + "\", " + program + "]}"


def rule_absent(doc: JsonDoc, root: Int, name: String) -> Bool:
    """Whether argument `name` is not given, or given as None."""
    var at = json_member(doc, root, name)
    return at < 0 or json_kind(doc, at) == JSON_NULL


def rule_text_is(doc: JsonDoc, root: Int, name: String, wanted: String) -> Bool:
    """Whether argument `name` is the string `wanted`."""
    var at = json_member(doc, root, name)
    if at < 0 or json_kind(doc, at) != JSON_STRING:
        return False
    return json_string(doc, at) == wanted


def rule_truth(doc: JsonDoc, root: Int, name: String) raises -> Bool:
    """Whether argument `name` is given as true (a JSON true, or a number that is not 0)."""
    var at = json_member(doc, root, name)
    if at < 0 or json_kind(doc, at) == JSON_NULL:
        return False
    var value = json_schema_value(doc, at, String("Session.function"), name)
    return value.number != 0.0


def _program_words(doc: JsonDoc, program: Int) -> Bool:
    """Whether a program is given by its words, [[ints], [floats], [parameters]]: what a program loaded from a file holds
    in the place of a path (lane w1098, autograd/program_states.mojo)."""
    if json_kind(doc, program) != JSON_ARRAY or json_count(doc, program) != 3:
        return False
    for k in range(3):  # small-loop(the three lists)
        if json_kind(doc, json_item(doc, program, k)) != JSON_ARRAY:
            return False
    return True


def rule_program_of(doc: JsonDoc, root: Int, name: String) raises -> String:
    """The saved program argument `name` makes its UserObjective from, as the JSON its node holds it in: its path
    ({"@make": "UserObjective", "program": "<path>"}) or its words (`_program_words`); "" when the argument is anything
    else. Once per binding."""
    var at = json_member(doc, root, name)
    if at < 0 or json_kind(doc, at) != JSON_OBJECT or json_count(doc, at) != 2:
        return String("")
    var made = json_member(doc, at, "@make")
    var program = json_member(doc, at, "program")
    if made < 0 or program < 0:
        return String("")
    if json_kind(doc, made) != JSON_STRING or json_string(doc, made) != "UserObjective":
        return String("")
    if json_kind(doc, program) == JSON_STRING:
        return rule_quoted(json_string(doc, program))
    if not _program_words(doc, program):
        return String("")
    var text = String("[")
    for k in range(3):  # small-loop(the program's three lists)
        text += ", [" if k > 0 else "["
        var words = json_item(doc, program, k)
        for j in range(json_count(doc, words)):  # driver-loop: over a small program's words, once per binding
            text += (", " if j > 0 else "") + doc.text[json_item(doc, words, j)]
        text += "]"
    return text + "]"


def rule_option(doc: JsonDoc, root: Int, name: String, mut members: String) -> Bool:
    """Argument `name` of the forward call, a number, handed on as it was written (its own token); nothing when it was not
    given. False: it is given as something else (an array of tolerances)."""
    var at = json_member(doc, root, name)
    if at < 0 or json_kind(doc, at) == JSON_NULL:
        return True
    if json_kind(doc, at) != JSON_NUMBER:
        return False
    members += ", \"" + name + "\": " + doc.text[at]
    return True


def rule_numbers(doc: JsonDoc, root: Int, name: String, mut numbers: List[Float64]) raises -> Bool:
    """The numbers argument `name` holds as the call wrote them, put behind `numbers`: one number or a line of them, "@array" before
    them or not. False: it holds anything else, or was not given."""
    var at = json_member(doc, root, name)
    if at >= 0 and json_kind(doc, at) == JSON_OBJECT:
        at = json_member(doc, at, "@array")
    if at < 0:
        return False
    var who = String("Session.function")
    if json_kind(doc, at) == JSON_NUMBER:
        numbers.append(json_schema_value(doc, at, who, name).number)
        return True
    if json_kind(doc, at) != JSON_ARRAY:
        return False
    for k in range(json_count(doc, at)):  # small-loop(a setting's numbers)
        if json_kind(doc, json_item(doc, at, k)) != JSON_NUMBER:
            return False
        numbers.append(json_schema_value(doc, json_item(doc, at, k), who, name).number)
    return True


def rule_line(mut p: RuleProgram, numbers: List[Float64]) raises -> Int:
    """Such numbers as a line of the program's values. (Lane w1478: in a float64 program the numbers themselves, where
    their float32 nearest stood, which a float32 program still holds: `full_exact`.)"""
    var parts = List[Int]()
    for k in range(len(numbers)):  # small-loop(a setting's numbers)
        parts.append(p.full_exact([1], Float32(numbers[k]), numbers[k]))
    return p.join(parts, 0)


def _object_handed(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, at: Int, stored: Bool, mut kept: List[Int], mut members: String) raises -> Bool:
    """A sparse matrix' object, each tensor among its arrays kept. False: its stored numbers themselves ask for a gradient, and the rule does not
    say (`stored`) that it gives them one."""
    members += "{"
    for k in range(json_count(doc, at)):  # small-loop(a sparse matrix' members)
        if k > 0:
            members += ", "
        var key = doc.names[at][k].copy()
        var item = json_item(doc, at, k)
        if json_kind(doc, item) == JSON_OBJECT and json_member(doc, item, "@input") >= 0:
            var which = Int(json_schema_value(doc, json_member(doc, item, "@input"), String("Session.function"), key).number)
            if which < 0 or which >= len(call.in_shapes) or (r.wants(which) and not stored):
                return False
            members += rule_mark(key, len(kept))
            kept.append(r.keep_input(which))
            continue
        var bytes = List[UInt8]()
        json_write(doc, item, bytes)
        members += String("\"") + key + "\": " + String(from_utf8=Span(bytes))
    members += "}"
    return True


def rule_handed(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, left: List[String], renamed: List[String], ids: Bool,
                mut kept: List[Int], mut members: String, stored: Bool = False) raises -> Bool:
    """The node's arguments handed on as members of a call of its backward (its transpose, its product): each tensor kept, its place among
    `kept` named, and everything else as the call wrote it, a comma behind every one. Not those of `left`, and not the device and the mode, which
    are the program's own words (autograd/function_rule_kit.mojo `RuleProgram.tail`). `renamed`: pairs of a name and the backward's own for it.
    False, and then no rule: a setting was given as a tensor, a tensor holds whole numbers and not `ids`, or a sparse matrix' stored
    numbers ask for a gradient, which a rule with `stored` gives them itself."""
    for k in range(json_count(doc, root)):  # small-loop(the node's arguments)
        var name = doc.names[root][k].copy()
        if name == "device" or name == "numeric_mode" or name in left:
            continue
        var own = name.copy()
        for t in range(0, len(renamed), 2):  # small-loop(a pair or two)
            if renamed[t] == name:
                own = renamed[t + 1].copy()
        var at = json_item(doc, root, k)
        if json_kind(doc, at) == JSON_OBJECT:
            if json_member(doc, at, "@value") >= 0:
                return False
            if json_member(doc, at, "@input") >= 0:
                var which = call.array(name)
                if which < 0 or (call.in_ids[which] and not ids):
                    return False
                members += rule_mark(own, len(kept)) + ", "
                kept.append(r.keep_input(which))
                continue
            if json_member(doc, at, "@sparse") >= 0:
                members += String("\"") + own + "\": "
                if not _object_handed(call, r, doc, at, stored, kept, members):
                    return False
                members += ", "
                continue
        var bytes = List[UInt8]()
        json_write(doc, at, bytes)
        members += String("\"") + own + "\": " + String(from_utf8=Span(bytes)) + ", "
    return True


def rule_named_only(call: RuleCall, allowed: List[String]) -> Bool:
    """Whether every array argument of the node is one of `allowed`, each given once."""
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        var found = False
        for j in range(len(allowed)):  # small-loop(a rule's arguments: a handful)
            if call.array_keys[k] == allowed[j]:
                found = True
        if not found:
            return False
        for j in range(k):  # small-loop(as above)
            if call.array_keys[j] == call.array_keys[k]:
                return False
    return True
