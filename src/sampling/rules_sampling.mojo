# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF stats.sampling INSIDE A RECORDED PROGRAM. The mathematics is in sampling/draws.mojo `quantile_gradient` and
docs/families/sampling.md: x(u; args) solves F(x; args) = u, so dx / du = 1 / f and dx / da = -(dF / da) / f, whichever uniform u is: draws
made by an inverse are differentiable in the distribution's parameters.

  numerical_inverse_ppf   in u, args, loc and scale: ONE call of numerical_inverse_ppf_vjp with the node's own arguments
  inverse_ppf, hat_ppf    in u (loc, scale): ONE call of sampler_ppf_vjp with the node's own table
  inverse_cdf             in x: the gradient over dx / du at the answer, which sampler_ppf_vjp gives for a gradient of ones

THE ARGUMENTS ARE HANDED ON AS THEY WERE WRITTEN, as sde/rules_sde.mojo's are: the tensors by their places, everything else (the programs,
the law, the table, the settings) as its text. A table, domain and a law's own words have no gradient: a backward that needs one is
refused by name, with `sampling_rule_words`.

A REJECTION HAS NO DERIVATIVE: its draw is the first candidate accepted, which jumps as a parameter moves, so sampler_rvs is refused in words.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from core.native_json_value import JSON_OBJECT, JsonDoc, json_count, json_item, json_kind, json_member, json_write
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from optimize.rule_arguments import rule_named_only, rule_opened

comptime SAMPLING_RULE_ONE = 21880
comptime SAMPLING_RULE_PPF = 21881
comptime SAMPLING_RULE_CDF = 21882
comptime _PATH = "stats.sampling."
comptime _NOT_FINITE = "a quantile is not finite, and has no derivative: keep the probabilities strictly between 0 and 1"


def sampling_rule_find(name: String) -> Int:
    if name == "stats.sampling.numerical_inverse_ppf":
        return SAMPLING_RULE_ONE
    if name == "stats.sampling.inverse_ppf" or name == "stats.sampling.hat_ppf":
        return SAMPLING_RULE_PPF
    return SAMPLING_RULE_CDF if name == "stats.sampling.inverse_cdf" else -1


def sampling_rule_words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if name == "stats.sampling.numerical_inverse_ppf":
        return String(". Its rule serves u, args, loc and scale; give a distribution's shape parameters as args, and not as a tensor inside dist")
    if name == "stats.sampling.sampler_rvs" or name == "stats.sampling.discrete_rvs":
        return String(". A draw by rejection, or of a whole number, jumps as a parameter moves and has no derivative; "
                      + "stats.sampling.numerical_inverse_ppf(u, ...) at uniform draws u is the same distribution with a gradient")
    if name == "stats.sampling.inverse_cdf":
        return String(". Its rule serves x alone")
    if name.startswith(_PATH + "inverse_") or name.startswith(_PATH + "numerical_inverse_") or name.startswith(_PATH + "fast_"):
        return String(". A table made beforehand holds no parameter; stats.sampling.numerical_inverse_ppf(u, ...) makes it and inverts "
                      + "in one call, with gradients in u, args, loc and scale")
    return String("")


def _handed(call: RuleCall, mut r: RuleBuild, arguments: String, left: String, other: String, mut members: String,
            mut kept: List[Int]) raises -> Bool:
    """The node's arguments but `left` and `other`, as members of a call's text, its tensors kept for the backward. False: one of
    them is given as no rule here can hand it on."""
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    for k in range(json_count(doc, root)):  # small-loop(the node's arguments)
        var name = doc.names[root][k].copy()
        if name == "device" or name == left or name == other:
            continue  # (the device is the program's own word: autograd/function_rule_kit.mojo `RuleProgram.tail`)
        var at = json_item(doc, root, k)
        if json_kind(doc, at) == JSON_OBJECT:
            if json_member(doc, at, "@value") >= 0:
                return False  # (a setting given as a tensor)
            if json_member(doc, at, "@input") >= 0:
                var which = call.array(name)
                if which < 0 or call.in_ids[which]:
                    return False
                members += rule_mark(name, len(kept)) + ", "
                kept.append(r.keep_input(which))
                continue
        var bytes = List[UInt8]()
        json_write(doc, at, bytes)
        members += String("\"") + name + "\": " + String(from_utf8=Span(bytes)) + ", "
    return True


def _cdf_rule(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """inverse_cdf's rule: dF / dx = 1 / (dx / du) at u = F(x), 0 beyond the ends, where dx / du is infinite."""
    var x_at = call.array("x")
    if not r.wants(x_at):
        return True  # (another argument alone asks for a gradient: refused by its name)
    var members = String("")
    var kept = List[Int]()
    if not _handed(call, r, arguments, String("x"), String("loc"), members, kept):
        return False
    members += rule_mark(String("u"), len(kept)) + ", "
    kept.append(r.keep_answer())
    var given = r.gradient()
    ref p = r.backward
    var dims = call.out_shape.dims()
    members += rule_mark(String("grad"), len(kept))
    kept.append(p.full(dims, Float32(1)))
    var slope = p.call(String("stats.sampling.sampler_ppf_vjp"), kept, members, dims)
    r.give(x_at, p.div(given, slope))
    return True


def sampling_rule(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The rule's programs (module note). False: none for these arguments."""
    var allowed: List[String] = [String("u"), String("x"), String("args"), String("loc"), String("scale"), String("dist"),
                                 String("domain"), String("table")]
    if call.output != 0 or not rule_named_only(call, allowed):
        return False
    if rule == SAMPLING_RULE_CDF:
        return _cdf_rule(call, r, arguments)
    var one = rule == SAMPLING_RULE_ONE
    var u_at = call.array("u")
    var args_at = call.array("args") if one else -1
    var loc_at = call.array("loc")
    var scale_at = call.array("scale")
    if not (r.wants(u_at) or r.wants(args_at) or r.wants(loc_at) or r.wants(scale_at)):
        return True  # (another argument alone asks for a gradient: refused by its name)
    var members = String("")
    var kept = List[Int]()  # the tensors handed on, in the order of the call's inputs
    if not _handed(call, r, arguments, String(""), String(""), members, kept):
        return False
    var given = r.gradient()
    members += rule_mark(String("grad"), len(kept))
    kept.append(given)
    ref p = r.backward
    var by_u = p.call(String("stats.sampling.numerical_inverse_ppf_vjp") if one else String("stats.sampling.sampler_ppf_vjp"), kept, members,
                      call.out_shape.dims())
    var single: List[Int] = [1]
    var by_loc = -1
    var by_scale = -1
    var by_args = -1
    if r.wants(loc_at):
        by_loc = p.reshape(p.output(by_u, 1, single), call.in_shapes[loc_at].dims())
    if r.wants(scale_at):
        by_scale = p.reshape(p.output(by_u, 2, single), call.in_shapes[scale_at].dims())
    if r.wants(args_at):
        var count: List[Int] = [call.in_shapes[args_at].count()]
        by_args = p.reshape(p.output(by_u, 3, count), call.in_shapes[args_at].dims())
    if u_at >= 0:
        r.give(u_at, by_u)
    if by_loc >= 0:
        r.give(loc_at, by_loc)
    if by_scale >= 0:
        r.give(scale_at, by_scale)
    if by_args >= 0:
        r.give(args_at, by_args)
    r.refuse_answer(False, String(_NOT_FINITE))
    return True
