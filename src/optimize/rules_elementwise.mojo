# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GRADIENTS OF find_root AND find_minimum in args inside a recorded program: ONE call of find_root_vjp or
find_minimum_vjp with the node's own function and arrays, the x it answered and the gradient that reached it. The derivative is
the implicit-function rule at the answer (optimize/elementwise_body.mojo; docs/families/optimize.md), so the rule keeps nothing
of the search. The product answers a gradient an array of args and an element; an array that was repeated over elements gets
their sum, by the session's own reduction, whose order is the same on every device.

  find_root      x      the rule;  f_x      0, whatever args are
  find_minimum   x      the rule;  f_x      the slope of f in args at x (the minimum itself moves it by nothing)

The bracket of a root or of a minimum has no part in it: init is a constant of the answer. A backward through an element that did
not converge is refused by the guard, which reads the call's own status.

find_root_vjp and find_minimum_vjp have a rule of their own in the gradients they are given (`_product_rule`): their answer is linear
in them.

CARE: once per node, output and set of shapes. A call that asks no gradient pays nothing. State: none. Unsafe memory operations: none."""
from core.native_json_value import JSON_ARRAY, JSON_OBJECT, JsonDoc, json_count, json_item, json_kind, json_member, json_write
from autograd.function_rule_kit import RULE_NE, RuleBuild, RuleCall, rule_mark
from optimize.rule_arguments import rule_opened

comptime EW_ROOT_RULE = 21880
comptime EW_MINIMUM_RULE = 21881
comptime EW_ROOT_PRODUCT_RULE = 21882
comptime EW_MINIMUM_PRODUCT_RULE = 21883
comptime _ROOT = "optimize.elementwise.find_root"
comptime _MINIMUM = "optimize.elementwise.find_minimum"
comptime _ROOT_PRODUCT = "optimize.elementwise.find_root_vjp"
comptime _MINIMUM_PRODUCT = "optimize.elementwise.find_minimum_vjp"
#: the places of an answer's outputs (core/schema/functions/optimize_elementwise.json)
comptime _STATUS = 1
comptime _X = 2
comptime _VALUE = 3
comptime _NOT_FOUND = "an element of the search did not converge (its status is not 0), and has no derivative"
comptime _NOT_THERE = "an element of x is not a number: the search found nothing there, and the product has no derivative"


def elementwise_rule_find(name: String) -> Int:
    if name == _ROOT:
        return EW_ROOT_RULE
    if name == _MINIMUM:
        return EW_MINIMUM_RULE
    if name == _ROOT_PRODUCT:
        return EW_ROOT_PRODUCT_RULE
    return EW_MINIMUM_PRODUCT_RULE if name == _MINIMUM_PRODUCT else -1


def elementwise_rule_holds(rule: Int) -> Bool:
    return rule >= EW_ROOT_RULE and rule <= EW_MINIMUM_PRODUCT_RULE


def elementwise_rule_words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if name == _ROOT or name == _MINIMUM:
        return String(". Its rule serves x and f_x in args; a bracket and the counts are where a search stopped, which "
                      + "jumps with the points it tried")
    if name == "optimize.elementwise.bracket_root" or name == "optimize.elementwise.bracket_minimum":
        return String(". It answers where a search stopped, which jumps with the points it tried: the root or the minimum found in "
                      + "that bracket, by find_root or find_minimum, has a rule")
    if name == _ROOT_PRODUCT:
        return String(". Its rule serves grad_x; its gradient in x or args would be a second derivative of the search")
    if name == _MINIMUM_PRODUCT:
        return String(". Its rule serves grad_x and grad_f_x; its gradient in x or args would be a second derivative of the search")
    return String("")


def _text(doc: JsonDoc, at: Int) raises -> String:
    var bytes = List[UInt8]()
    json_write(doc, at, bytes)
    return String(from_utf8=Span(bytes))


struct _Args(Movable):
    """The arrays of args as the product takes them: their marks, and the node's input each is (-1: numbers of the call)."""

    var marks: String
    var inputs: List[Int]

    def __init__(out self):
        self.marks = String("")
        self.inputs = List[Int]()

    def _add(mut self, var mark: String, which: Int):
        if len(self.inputs) > 0:
            self.marks += ", "
        self.marks += mark
        self.inputs.append(which)

    def one(mut self, call: RuleCall, entries: List[Int], mut r: RuleBuild, doc: JsonDoc, node: Int,
            mut kept: List[Int]) raises -> Bool:
        """One item of the argument: a tensor, a list of tensors, or numbers. `entries`: the node's inputs of its arrays, in
        their order. False: a form no text says."""
        if len(self.inputs) >= len(entries):
            return False
        var mark = json_member(doc, node, "@input") if json_kind(doc, node) == JSON_OBJECT else -1
        if mark < 0:
            self._add(_text(doc, node), -1)
            return True
        var several = json_count(doc, mark) if json_kind(doc, mark) == JSON_ARRAY else 1
        for _ in range(several):  # small-loop(the item's tensors)
            if len(self.inputs) >= len(entries):
                return False
            var which = entries[len(self.inputs)]
            if which < 0 or call.in_ids[which]:
                return False
            self._add(String("{\"@input\": ") + String(len(kept)) + "}", which)
            kept.append(r.keep_input(which))
        return True

    def whole(mut self, call: RuleCall, entries: List[Int], mut r: RuleBuild, doc: JsonDoc, given: Int,
              mut kept: List[Int]) raises -> Bool:
        """The whole argument, `given`. False: a form no text says."""
        if json_kind(doc, given) == JSON_ARRAY:
            for k in range(json_count(doc, given)):  # small-loop(the arrays of args)
                if not self.one(call, entries, r, doc, json_item(doc, given, k), kept):
                    return False
        elif not self.one(call, entries, r, doc, given, kept):
            return False
        return len(self.inputs) == len(entries)


def _product_rule(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """A product in the gradients it is given. For an element, grad_args[k] = grad_x dx/da_k + grad_f_x df_x/da_k, so with w the gradient
    in grad_args, the one in grad_x is sum_k w_k dx/da_k, and the one in grad_f_x sum_k w_k df_x/da_k. The slopes of every element at
    once are the product itself, given ones for the one gradient and zeros for the other."""
    var x_at = call.array("x")
    var grad_at = call.array("grad_x")
    var value_at = call.array("grad_f_x")
    if x_at < 0 or grad_at < 0 or call.output != 0:
        return False
    if not (r.wants(grad_at) or r.wants(value_at)):
        return True  # (x or args alone asks for a gradient: refused by its name)
    var entries = List[Int]()
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        var which = call.array_inputs[k]
        if call.array_keys[k] == "args":
            entries.append(which)
        elif call.array_keys[k] != "x":
            continue
        if r.wants(which) and (which == grad_at or which == value_at):
            return False  # (one tensor given as a gradient and as x or in args: the rule has a part of its derivative)
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var program = json_member(doc, root, "f")
    var given = json_member(doc, root, "args")
    if program < 0 or given < 0:
        return False
    var kept: List[Int] = [r.keep_input(x_at)]  # what the backward reads, in the order of the product's inputs
    var args = _Args()
    if not args.whole(call, entries, r, doc, given, kept):
        return False
    var weights = r.gradient()
    var elements = call.in_shapes[x_at].dims()
    var name = String(_ROOT_PRODUCT if rule == EW_ROOT_PRODUCT_RULE else _MINIMUM_PRODUCT)
    var members = String("\"f\": ") + _text(doc, program) + ", \"args\": [" + args.marks + "], "
    members += rule_mark(String("x"), 0) + ", " + rule_mark(String("grad_x"), len(kept))
    if r.wants(grad_at):
        var operands = kept.copy()
        operands.append(r.backward.full(elements, Float32(1)))
        var slopes = r.backward.call(name, operands, members, call.out_shape.dims())
        r.give(grad_at, r.backward.mul(slopes, weights))  # (the arrays of args are summed by `give`)
    if r.wants(value_at):
        var operands = kept.copy()
        operands.append(r.backward.full(elements, Float32(0)))
        operands.append(r.backward.full(elements, Float32(1)))
        var slopes = r.backward.call(name, operands, members + ", " + rule_mark(String("grad_f_x"), len(kept) + 1),
                                     call.out_shape.dims())
        r.give(value_at, r.backward.mul(slopes, weights))
    r.refuse_if(r.guard.compare(RULE_NE, x_at, x_at), String(_NOT_THERE))  # (true of a NaN alone)
    return True


def elementwise_rule(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The rule's programs (module note). False: none for these arguments."""
    if rule == EW_ROOT_PRODUCT_RULE or rule == EW_MINIMUM_PRODUCT_RULE:
        return _product_rule(rule, call, r, arguments)
    if call.output != _X and call.output != _VALUE:
        return False
    var entries = List[Int]()
    var asked = False
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        if call.array_keys[k] == "args":
            entries.append(call.array_inputs[k])
            asked = asked or r.wants(call.array_inputs[k])
        elif call.array_keys[k] != "init":
            return False
    if not asked:
        return True  # (init alone asks for a gradient, and is a constant of the answer)
    if rule == EW_ROOT_RULE and call.output == _VALUE:
        r.zero_rest()
        return True
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var program = json_member(doc, root, "f")
    var given = json_member(doc, root, "args")
    if program < 0 or given < 0:
        return False
    var elements = call.out_shape.dims()
    var kept = List[Int]()  # what the backward reads, in the order of the product's inputs
    var args = _Args()
    if not args.whole(call, entries, r, doc, given, kept):
        return False
    var members = String("\"f\": ") + _text(doc, program) + ", \"args\": [" + args.marks + "], "
    members += rule_mark(String("x"), len(kept)) + ", "
    kept.append(r.keep_answer() if call.output == _X else r.keep_output(_X, elements))
    var gradient = r.gradient()
    ref p = r.backward
    if call.output == _X:
        members += rule_mark(String("grad_x"), len(kept))
        kept.append(gradient)
    else:
        members += rule_mark(String("grad_x"), len(kept)) + ", " + rule_mark(String("grad_f_x"), len(kept) + 1)
        kept.append(p.full(elements, Float32(0)))
        kept.append(gradient)
    var made: List[Int] = [len(args.inputs)]
    made.extend(elements.copy())
    var pulled = p.call(String(_ROOT if rule == EW_ROOT_RULE else _MINIMUM) + "_vjp", kept, members, made)
    var status = r.guard.values(r.guard.output(r.n, _STATUS, elements), True)
    r.refuse_if(r.guard.compare(RULE_NE, status, r.guard.number(status, Float32(0))), String(_NOT_FOUND))
    for k in range(len(args.inputs)):  # small-loop(the arrays of args)
        var which = args.inputs[k]
        if not r.wants(which):
            continue
        var own = call.in_shapes[which].dims()
        var ahead = len(elements) - len(own)
        var repeated = List[Int]()  # the axes the array was repeated along
        for axis in range(len(elements)):  # small-loop(the axes)
            if elements[axis] != 1 and (axis < ahead or own[axis - ahead] == 1):
                repeated.append(1 + axis)
        var part = r.backward.sum(r.backward.narrow(pulled, 0, k, 1), repeated)
        r.give(which, r.backward.reshape(part, own))
    return True
