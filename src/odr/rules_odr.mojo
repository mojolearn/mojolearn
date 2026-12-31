# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF odr.odr's beta AND delta inside a recorded program, in x, y, we, wd and extra_args: ONE call of odr.odr_vjp with the node's own
arguments and the gradient that reached the answer, the implicit function rule at the fit (odr/adjoint_cells.mojo; docs/families/odr.md derives
it).

WHAT THE BACKWARD COSTS. It keeps the tensors the call was given and beta. The fit is made again from that beta, so a few iterations (the errors of
x are found again from it, each observation's by itself) and not the first fit's; then one launch of p + m derivative sweeps an observation, one
Cholesky factor of p x p, and one launch more. The fit's own triangle is of J' W J and the solve needs the whole Hessian, J' W J and the curvature of
the model times the errors left: another matrix, whose factor no part of the fit has. It is the elimination's own form, an observation's corrections
taken out by themselves, so its cost grows with n alone.

The start, the scales, the steps of differences, what is held and delta0 shape the way to the answer and not the answer, so they have no gradient:
refused by name. The product takes the exact derivatives, whatever steps the fit took its own with.

A MODEL'S VALUES (odr.model_values, what Model.fcn answers), in beta and x: one call of odr.model_beta_jacobian and one of
odr.model_x_jacobian, each only where its gradient is asked, and the sum of their columns weighed by the gradient that reached the values.
The model's array is of whole-number words above 2^24, which no float32 tensor holds: it is read from the node's arguments, and a model
that an earlier call of the program made is refused.

A FIT OF PACKED DATA (odr.run_odr, what ODR.run answers; lane w1268): the data are one array of whole-number words, which no gradient passes,
so a recording session differentiates the fit as odr.odr of the arrays the data were packed from (autograd/member_compose.mojo `_packed_fit`),
a ready model as the program odr/rules_ready.mojo writes.

CARE: once per node, output and set of shapes. A call that asks no gradient pays nothing. State: none. Unsafe memory operations: none."""
from core.native_json_value import JSON_OBJECT, JsonDoc, json_count, json_item, json_kind, json_member, json_write
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from optimize.rule_arguments import rule_named_only, rule_opened

comptime ODR_RULE = 21939
comptime ODR_MODEL_RULE = 21940
comptime ODR_DATA_RULE = 22321  # lane w1268: the packed data and the fit of them
comptime _BETA = 0  # the places among odr's answers
comptime _DELTA = 3
comptime _NOT_FINITE = "the fit's answer is not finite, and has no derivative there"


def odr_rule_find(name: String) -> Int:
    if name == "odr.model_values":
        return ODR_MODEL_RULE
    if name == "odr.make_data" or name == "odr.make_real_data" or name == "odr.run_odr":
        return ODR_DATA_RULE
    return ODR_RULE if name == "odr.odr" else -1


def odr_rule_words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if name == "odr.odr":
        return String(". Its rule serves the answers beta and delta, in x, y, we, wd and extra_args; the start, the scales and the arguments that "
                      + "hold a parameter or a number of x fixed have no gradient")
    if name == "odr.make_data":
        return String(". Its rule serves x, y, we and wd: through the answers x and y, and through odr.run_odr of the data in the graph that made "
                      + "them; the array itself holds whole-number words")
    if name == "odr.make_real_data":
        return String(". Its rule serves x, y, sx, sy, covx and covy: through the answers x and y, and through odr.run_odr of the data in the "
                      + "graph that made them; the array itself holds whole-number words")
    if name == "odr.run_odr":
        return String(". Its rule serves data: the answers beta and delta, in what odr.make_data or odr.make_real_data made the data of in the "
                      + "same graph, for a model that a function of odr made there; the start and the scales have no gradient")
    if name == "odr.model_values":
        return String(". Its rule is the model's own derivatives, for a model given as its array: gradients with respect to beta and x")
    if name == "odr.odr_vjp":
        return String(". It is itself a gradient, and a second derivative of the fit is not offered")
    return String("")


def _passed_over(name: String) -> Bool:
    """The arguments of odr that odr_vjp does not take: they print and are None, or are of differences; and the program's own word, the
    device (autograd/function_rule_kit.mojo `RuleProgram.tail`)."""
    var left: List[String] = ["device", "full_output", "iprint", "errfile", "rptfile", "ndigit", "stpb", "stpd", "iwork"]
    for k in range(len(left)):  # small-loop(the few names)
        if name == left[k]:
            return True
    return False


def odr_model_rule(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The rule of a model's values (module note). False: none for these arguments."""
    var b_at = call.array("beta")
    var x_at = call.array("x")
    if call.output != 0 or b_at < 0 or x_at < 0 or call.in_ids[b_at] or call.in_ids[x_at]:
        return False
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var model = json_member(doc, root, "model")
    if model < 0 or (json_kind(doc, model) == JSON_OBJECT and json_member(doc, model, "@input") >= 0):
        return False
    var bytes = List[UInt8]()
    json_write(doc, model, bytes)
    var kept: List[Int] = [r.keep_input(b_at), r.keep_input(x_at)]
    var members = (rule_mark(String("beta"), 0) + ", " + rule_mark(String("x"), 1) + ", \"model\": "
                   + String(from_utf8=Span(bytes)))
    var g = r.gradient()
    ref p = r.backward
    var across = p.dims(kept[1])  # x's extents: (n,) or (m, n)
    var n = across[len(across) - 1]
    var count = p.shapes[kept[0]].count()
    var lead = List[Int]()  # the responses, where there is more than one
    if p.rank(g) == 2:
        lead.append(p.dim(g, 0))
    var weight_dims = lead.copy()
    weight_dims.append(1)
    weight_dims.append(n)
    var weight = p.reshape(g, weight_dims)  # ([q,] 1, n)
    for k in range(2):  # small-loop(beta, x)
        var at = b_at if k == 0 else x_at
        if not r.wants(at):
            continue
        var rows = count if k == 0 else (across[0] if len(across) == 2 else 1)
        var dims = lead.copy()
        if k == 0 or len(across) == 2:
            dims.append(rows)
        dims.append(n)
        var slope = r.backward.call(String("odr.model_beta_jacobian") if k == 0 else String("odr.model_x_jacobian"), kept, members, dims)
        var whole = lead.copy()
        whole.append(rows)
        whole.append(n)
        var part = r.backward.mul(r.backward.reshape(slope, whole), weight)
        var axes = List[Int]()
        if len(lead) == 1:
            axes.append(0)
        if k == 0:
            axes.append(len(lead) + 1)
        if len(axes) > 0:
            part = r.backward.sum(part, axes)
        r.give(at, r.backward.reshape(part, call.in_shapes[at].dims()))
    r.refuse_answer(False, String("a value of the model is not finite, and has no derivative there"))
    return True


def odr_data_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The answers x and y of odr.make_data and odr.make_real_data are the arrays they were given. False: the packed array (what a fit of
    it passes back, the session takes from the arrays it was packed from: autograd/member_compose.mojo `_packed_fit`) and odr.run_odr."""
    if call.name == "odr.run_odr" or call.output < 1 or call.output > 2:
        return False
    var at = call.array(String("x") if call.output == 1 else String("y"))
    if at < 0 or call.in_ids[at] or call.in_shapes[at].count() != call.out_shape.count():
        return False
    if r.wants(at):
        var g = r.gradient()
        var laid = r.backward.reshape(g, call.in_shapes[at].dims())
        r.give(at, laid)
    return True


def odr_rule(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The rule's programs (module note). False: none for these arguments."""
    if call.output != _BETA and call.output != _DELTA:
        return False
    var allowed: List[String] = ["beta0", "y", "x", "we", "wd", "extra_args", "ifixx", "ifixb", "sclb", "scld", "work", "delta0",
                                 "stpb", "stpd"]
    var start = call.array("beta0")
    var x_at = call.array("x")
    if start < 0 or x_at < 0 or not rule_named_only(call, allowed):
        return False
    # the places of odr_vjp's answers
    var served: List[String] = ["x", "y", "extra_args", "we", "wd"]
    var places = List[Int]()
    var some = False
    for k in range(5):  # small-loop(the arguments with a gradient)
        places.append(call.array(served[k]))
        some = some or r.wants(places[k])
    if not some:
        return True  # (a start or a scale alone asks for a gradient: refused by its name)
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var members = String("")
    var kept = List[Int]()  # the tensors handed on, in the order of the call's inputs
    for k in range(json_count(doc, root)):  # small-loop(the node's arguments)
        var name = doc.names[root][k].copy()
        if name == "beta0" or _passed_over(name):  # (beta0: below)
            continue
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
    members += rule_mark(String("beta0"), len(kept)) + ", "
    kept.append(r.keep_answer() if call.output == _BETA else r.keep_output(_BETA, call.in_shapes[start].dims()))
    var given = r.gradient()
    ref p = r.backward
    members += rule_mark(String("grad_beta"), len(kept))
    if call.output == _BETA:
        kept.append(given)
    else:
        kept.append(p.full(call.in_shapes[start].dims(), Float32(0)))
        members += ", " + rule_mark(String("grad_delta"), len(kept))
        kept.append(given)
    var called = p.call(String("odr.odr_vjp"), kept, members, call.in_shapes[x_at].dims())
    var bars = List[Int]()
    for k in range(5):  # small-loop(the arguments with a gradient)
        if not r.wants(places[k]):
            bars.append(-1)
        elif k == 0:
            bars.append(called)
        else:
            bars.append(p.output(called, k, call.in_shapes[places[k]].dims()))
    for k in range(5):  # small-loop(as above)
        if bars[k] >= 0:
            r.give(places[k], bars[k])
    r.refuse_answer(False, String(_NOT_FINITE))
    return True
