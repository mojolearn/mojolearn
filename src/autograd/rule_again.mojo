# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A RULE THAT CALLS ITS OWN FUNCTION ONCE MORE (audit w1100b, 2026-12-29; its own leaf since lane w1110b): what the call was
given, handed on as it was written, with other fields in the place of its own. The linear time-steppers of pde
(pde/rules_linear_steps.mojo) and the linear systems of signal (signal/rules_system_input.mojo) are the maps whose
transpose is the function itself, and both are written with it. Moved here unchanged from the module that held the two
families, so that each family's unit compiles its own rules alone.

CARE: once per binding of a rule; the loops are over the call's arguments. State: none. Unsafe memory operations: none."""
from core.native_json_value import JsonDoc, json_count, json_member, json_number_int, json_write
from autograd.function_rule_kit import RuleProgram, RuleBuild, rule_mark


struct RuleAgain(Movable):
    """What the function is called with once more: the members of its JSON arguments as they were written, each behind a
    comma, and the values (of the backward program) of the arrays that are tensors, with the names they go by."""
    var fine: Bool
    var members: String
    var names: List[String]
    var values: List[Int]
    #: by value, whether the call gave it for a SETTING ({"@value": i}: a diffusivity; lane w1187), and it is handed on as one
    var settings: List[Bool]

    def __init__(out self):
        self.fine = True
        self.members = String("")
        self.names = List[String]()
        self.values = List[Int]()
        self.settings = List[Bool]()

    def value(self, name: String) -> Int:
        """The value that goes by `name`, -1 where the call gave no tensor for it."""
        for k in range(len(self.names)):  # small-loop(the call's tensors)
            if self.names[k] == name:
                return self.values[k]
        return -1


def rule_again(mut r: RuleBuild, doc: JsonDoc, root: Int, without: List[String]) raises -> RuleAgain:
    """The call's arguments but the device (the kit's `tail` has it) and those of `without`; a tensor among them is kept
    for the backward, so this comes before `RuleBuild.gradient`. `fine` False: a tensor marked as something else than an
    array of numbers."""
    var g = RuleAgain()
    for k in range(json_count(doc, root)):  # small-loop(the call's arguments, once per binding)
        var name = doc.names[root][k].copy()
        var node = doc.kids[root][k]
        if name == "device" or name in without:
            continue
        var setting = json_member(doc, node, "@value") >= 0
        if setting or json_member(doc, node, "@input") >= 0:
            if json_count(doc, node) != 1:
                g.fine = False
                return g^
            g.names.append(name^)
            g.values.append(r.keep_input(json_number_int(doc, json_member(doc, node, "@value" if setting else "@input"))))
            g.settings.append(setting)
            continue
        var bytes = List[UInt8]()
        json_write(doc, node, bytes)
        g.members += String(", \"") + name + "\": " + String(from_utf8=Span(bytes))
    return g^


def rule_run_again(mut p: RuleProgram, name: String, again: RuleAgain, fields: List[Int], field_names: List[String],
                   extra: String, dims: List[Int]) raises -> Int:
    """Function `name` on `fields`, the arrays `field_names` names, with what `again` hands on and the members `extra`."""
    var args = List[Int]()
    var members = String("")
    for k in range(len(fields)):  # small-loop(one or two fields)
        members += (String(", ") if k > 0 else String("")) + rule_mark(field_names[k], len(args))
        args.append(fields[k])
    for k in range(len(again.values)):  # small-loop(a system's arrays: at most five)
        if again.settings[k]:
            members += String(", \"") + again.names[k] + "\": {\"@value\": " + String(len(args)) + "}"
        else:
            members += String(", ") + rule_mark(again.names[k], len(args))
        args.append(again.values[k])
    return p.call(name, args, members + again.members + extra, dims)
