# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF mojolearn.moo inside a recorded program (autograd/rule_door.mojo THE RULE INTERFACE), each one call of the function's own
vector-Jacobian product, given the node's own arguments (a constant as it was written) and g, the gradient that reached the answer:

  hypervolume                          moo.hypervolume_vjp, in F and in ref_point (the faces of moo/volume_cells.mojo)
  gd, gd_plus, igd, igd_plus, spread   moo.indicator_vjp, in F and, but for the spread, in pf
  scalarize                            moo.scalarize_vjp, in F, in weights and in the ideal point or the bounds epsilon
  crowding_distance                    moo.crowding_distance_vjp, in F; the ends of a front are infinite, move with nothing and give nothing

CARE: once per node, output and set of shapes. A call that asks no gradient pays nothing. State: none. Unsafe memory operations: none."""
from core.native_json_value import JSON_OBJECT, JsonDoc, json_count, json_item, json_kind, json_member, json_write
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from optimize.rule_arguments import rule_opened

comptime MOO_VOLUME_RULE = 22900  # this family's: 22900 .. 22903
comptime MOO_INDICATOR_RULE = 22901
comptime MOO_SCALAR_RULE = 22902
comptime MOO_CROWD_RULE = 22903


def _pulled(call: RuleCall, mut r: RuleBuild, arguments: String, pull: String, seed: String, seed_dims: List[Int], more: String,
            given: List[String]) raises -> Bool:
    """The call of `pull` with the node's arguments, `seed` and `more`; its answers in order are the gradients in the arrays `given`, the first of
    which is a tensor. False: an argument is given in a form the pull does not take."""
    var first = call.array(given[0])
    if first < 0:
        return False
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var members = String("")
    var kept = List[Int]()
    for k in range(json_count(doc, root)):  # small-loop(the node's arguments)
        var name = doc.names[root][k].copy()
        if name == "device":
            continue  # (the program's own word)
        var at = json_item(doc, root, k)
        if json_kind(doc, at) == JSON_OBJECT:
            if json_member(doc, at, "@value") >= 0:
                return False  # (a setting given as a tensor)
            if json_member(doc, at, "@input") >= 0:
                var which = call.array(name)
                if which < 0 or (call.in_ids[which] and name != "rank"):
                    return False
                members += rule_mark(name, len(kept)) + ", "
                kept.append(r.keep_input(which))
                continue
        var bytes = List[UInt8]()
        json_write(doc, at, bytes)
        members += String("\"") + name + "\": " + String(from_utf8=Span(bytes)) + ", "
    members += rule_mark(seed, len(kept)) + more
    var g = r.gradient()
    kept.append(r.backward.reshape(g, seed_dims))
    var called = r.backward.call(pull, kept, members, call.in_shapes[first].dims())
    r.give(first, called)
    for k in range(1, len(given)):  # small-loop(a function's arrays)
        var at = call.array(given[k])
        if r.wants(at):
            r.give(at, r.backward.output(called, k, call.in_shapes[at].dims()))
    if pull != "moo.crowding_distance_vjp":  # (the ends of every front are infinite: the pull gives them nothing, and the others have theirs)
        r.refuse_answer(False, String("an answer is not finite, and has no derivative there"))
    return True


def _indicator_of(name: String) -> String:
    """The word of indicator_vjp for a function of its family, "" for another."""
    var names: List[String] = [String("gd"), String("gd_plus"), String("igd"), String("igd_plus"), String("spread")]
    for k in range(len(names)):  # small-loop(the indicators)
        if name == String("moo.") + names[k]:
            return names[k].copy()
    return String("")


struct MooRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name == "moo.hypervolume":
            return MOO_VOLUME_RULE
        if name == "moo.scalarize":
            return MOO_SCALAR_RULE
        if name == "moo.crowding_distance":
            return MOO_CROWD_RULE
        return MOO_INDICATOR_RULE if name.startswith("moo.") and _indicator_of(name).byte_length() > 0 else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= MOO_VOLUME_RULE and rule <= MOO_CROWD_RULE

    @staticmethod
    def words(name: String) raises -> String:
        """What a refusal adds. Error path only."""
        if name == "moo.hypervolume":
            return String(". Its rule serves gradients with respect to F and ref_point, F a tensor")
        if name == "moo.scalarize":
            return String(". Its rule serves gradients with respect to F, weights, ideal_point and epsilon, F a tensor")
        if name == "moo.crowding_distance":
            return String(". Its rule serves gradients with respect to F; rank is a list of whole numbers")
        if name == "moo.spread":
            return String(". Its rule serves gradients with respect to F; the front pf is a constant")
        if name.startswith("moo.") and _indicator_of(name).byte_length() > 0:
            return String(". Its rule serves gradients with respect to F and pf, F a tensor")
        if name == "moo.minimize":
            return String(". Which members a population goes on with is a decision; take the gradient of the problem itself at the points it answers")
        if name.startswith("moo.") and name.endswith("_vjp"):
            return String(". It is itself a gradient, and a second derivative is not offered")
        return String("")

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if call.output != 0:
            return False
        if rule == MOO_VOLUME_RULE:
            return _pulled(call, r, arguments, String("moo.hypervolume_vjp"), String("grad_value"), [1], String(""),
                           [String("F"), String("ref_point")])
        if rule == MOO_INDICATOR_RULE:
            var which = _indicator_of(call.name)
            var given: List[String] = [String("F")]
            if which != "spread":
                given.append(String("pf"))
            return _pulled(call, r, arguments, String("moo.indicator_vjp"), String("grad_value"), [1],
                           String(", \"indicator\": \"") + which + "\"", given)
        if rule == MOO_CROWD_RULE:
            return _pulled(call, r, arguments, String("moo.crowding_distance_vjp"), String("grad_distance"), call.out_shape.dims(), String(""),
                           [String("F")])
        var bounded = call.text("method", String("weighted_sum")) == "epsilon_constraint"
        return _pulled(call, r, arguments, String("moo.scalarize_vjp"), String("grad_outputs"), [call.out_shape.count()], String(""),
                       [String("F"), String("weights"), String("epsilon") if bounded else String("ideal_point")])


def rule_rows_moo(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the family's rules to one question of the rule door (module note)."""
    return rule_rows_of[MooRules](operation, ask, made)
