# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF mojolearn.recsys INSIDE A RECORDED PROGRAM: each but als_fit's is ONE call of the function's own transpose with the node's own
arguments and the gradient that reached its answer.

  fm_predict, fm_predict_proba            in w0_, w_, V_ and a dense X (fm_predict_vjp); a probability p hands on g p (1 - p)
  als_recalculate_user, _item             in the other side's factors and a dense matrix' stored numbers (als_recalculate_vjp): the row x solves
                                          A x = b, so with A l = g the gradient is that of l.b - l.A x with x and l held
  bpr_loss                                in both tables (bpr_loss_vjp)
  svd_predict                             in the factors, the biases, global_mean and user_implicit (svd_predict_vjp)
  als_fit, with use_cg=False              in a dense matrix and the items' first rows, through every pass (`_passes_rule`)

NO RULE, and why: core/schema/gradient_reasons.tsv.

THE ARGUMENTS ARE HANDED ON AS THEY WERE WRITTEN, whole numbers and the arrays of a sparse matrix among them. CARE: once per node and set of
shapes. State: none. Unsafe memory operations: none."""
from core.json_schema_value import json_schema_value
from core.native_json_value import JSON_OBJECT, JsonDoc, json_count, json_item, json_kind, json_member, json_write
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, rule_mark
from optimize.rule_arguments import rule_named_only, rule_opened

comptime RECSYS_RULE_SCORES = 23240
comptime RECSYS_RULE_HALF = 23241
comptime RECSYS_RULE_TRIPLES = 23242
comptime RECSYS_RULE_RATINGS = 23243
comptime RECSYS_RULE_PASSES = 23244
comptime _LAST = RECSYS_RULE_PASSES
#: the passes of an als_fit whose gradient is taken: its backward holds two calls a half-step
comptime MOST_PASSES = 64


def recsys_rule_find(name: String) -> Int:
    if not name.startswith("recsys."):
        return -1
    if name == "recsys.fm_predict" or name == "recsys.fm_predict_proba":
        return RECSYS_RULE_SCORES
    if name == "recsys.als_recalculate_user" or name == "recsys.als_recalculate_item":
        return RECSYS_RULE_HALF
    if name == "recsys.bpr_loss":
        return RECSYS_RULE_TRIPLES
    if name == "recsys.svd_predict":
        return RECSYS_RULE_RATINGS
    if name == "recsys.als_fit":
        return RECSYS_RULE_PASSES
    return -1


def recsys_rule_holds(rule: Int) -> Bool:
    return rule >= RECSYS_RULE_SCORES and rule <= _LAST


def recsys_rule_words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if not name.startswith("recsys."):
        return String("")
    if name.endswith("_vjp"):
        return String(". It is itself a gradient, and a second derivative is not offered")
    if name == "recsys.fm_predict" or name == "recsys.fm_predict_proba":
        return String(". Its rule serves w0_, w_, V_ and a dense X; the numbers of a sparse X have none")
    if name.startswith("recsys.als_recalculate"):
        return String(". Its rule serves the factors and a dense matrix; the numbers of a sparse one have none")
    if name == "recsys.als_fit":
        return String(". Its rule serves a dense user_items and item_factors through 1 to ") + String(MOST_PASSES) + " passes with use_cg=False"
    return String("")


def _object_handed(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, at: Int, name: String, mut kept: List[Int], mut members: String) raises -> Bool:
    """A sparse matrix' object, each tensor among its arrays kept."""
    members += String("\"") + name + "\": {"
    for k in range(json_count(doc, at)):  # small-loop(a sparse matrix' members)
        if k > 0:
            members += ", "
        var key = doc.names[at][k].copy()
        var item = json_item(doc, at, k)
        if json_kind(doc, item) == JSON_OBJECT and json_member(doc, item, "@input") >= 0:
            var which = Int(json_schema_value(doc, json_member(doc, item, "@input"), String("Session.function"), key).number)
            if which < 0 or which >= len(call.in_shapes) or r.wants(which):
                return False  # (the stored numbers themselves ask for a gradient)
            members += rule_mark(key, len(kept))
            kept.append(r.keep_input(which))
            continue
        var bytes = List[UInt8]()
        json_write(doc, item, bytes)
        members += String("\"") + key + "\": " + String(from_utf8=Span(bytes))
    members += "}"
    return True


def _handed(call: RuleCall, mut r: RuleBuild, arguments: String, renamed: List[String], mut kept: List[Int], mut members: String) raises -> Bool:
    """The node's arguments as the members of a call of its transpose, `kept` the tensors among them; `renamed`: pairs of a name and the
    transpose's own. False: a setting is a tensor."""
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    for k in range(json_count(doc, root)):  # small-loop(the node's arguments)
        var name = doc.names[root][k].copy()
        if name == "device":
            continue  # (the program's own word: autograd/function_rule_kit.mojo `RuleProgram.tail`)
        var own = name.copy()
        for t in range(0, len(renamed), 2):  # small-loop(two pairs at most)
            if renamed[t] == name:
                own = renamed[t + 1].copy()
        var at = json_item(doc, root, k)
        if json_kind(doc, at) == JSON_OBJECT:
            if json_member(doc, at, "@value") >= 0:
                return False
            if json_member(doc, at, "@input") >= 0:
                var which = call.array(name)
                if which < 0:
                    return False
                members += rule_mark(own, len(kept)) + ", "
                kept.append(r.keep_input(which))
                continue
            if json_member(doc, at, "@sparse") >= 0:
                if not _object_handed(call, r, doc, at, own, kept, members):
                    return False
                members += ", "
                continue
        var bytes = List[UInt8]()
        json_write(doc, at, bytes)
        members += String("\"") + own + "\": " + String(from_utf8=Span(bytes)) + ", "
    return True


def _step(mut p: RuleProgram, function: String, matrix: String, factors: String, x: Int, other: Int, settings: String, dims: List[Int]) raises -> Int:
    """One half-step of a fit, as the function that makes it."""
    return p.call(function, [x, other], rule_mark(matrix, 0) + ", " + rule_mark(factors, 1) + settings, dims)


def _step_back(mut p: RuleProgram, x: Int, other: Int, g: Int, settings: String, mut in_x: Int) raises -> Int:
    """Its transpose at g: the gradient in the other side's rows, and that in the matrix added to `in_x` (-1: none yet; -2: not asked)."""
    var members = rule_mark(String("interactions"), 0) + ", " + rule_mark(String("other_factors"), 1) + ", " + rule_mark(String("grad_factors"), 2)
    members += settings
    if in_x == -2:
        members += ", \"with_grad_interactions\": false"
    var made = p.call(String("recsys.als_recalculate_vjp"), [x, other, g], members, p.dims(other))
    if in_x != -2:
        var part = p.output(made, 1, p.dims(x))
        in_x = part if in_x == -1 else p.add(in_x, part)
    return made


def _passes_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """als_fit's rows through every pass of exact half-steps: the passes are made again, each side from the other, and taken backward. The users'
    first rows are never read, and the items' are the ones given or the drawn ones, which als_fit of no pass answers."""
    var x_at = call.array("user_items")
    var start_at = call.array("item_factors")
    var allowed: List[String] = [String("user_items"), String("user_factors"), String("item_factors")]
    if call.output > 1 or x_at < 0 or not rule_named_only(call, allowed) or call.truth("use_cg", True):
        return False
    var passes = call.whole("iterations", 15)
    var k = call.whole("factors", 100)
    if passes < 1 or passes > MOST_PASSES:
        return False
    var explicit = call.text("feedback", String("implicit")) == "explicit"
    var settings = String(", \"regularization\": ") + String(call.real("regularization", 0.01)) + ", \"alpha\": " + String(call.real("alpha", 1.0))
    settings += String(", \"feedback\": \"") + (String("explicit") if explicit else String("implicit")) + "\""
    var shape = call.in_shapes[x_at].dims()
    var users: List[Int] = [shape[0], k]
    var items: List[Int] = [shape[1], k]
    var x = r.keep_input(x_at)
    var start = -1
    if start_at >= 0:
        start = r.keep_input(start_at)
    var g = r.gradient()
    ref p = r.backward
    if start < 0:
        var drawn = rule_mark(String("user_items"), 0) + ", \"iterations\": 0, \"factors\": " + String(k)
        if call.at("random_state") >= 0:
            drawn += String(", \"random_state\": ") + String(call.whole("random_state", 0))
        var begun = p.call(String("recsys.als_fit"), [x], drawn, users)
        start = p.output(begun, 1, items)
    var across = p.transpose(x)
    var of_users = List[Int]()
    var of_items: List[Int] = [start]
    for t in range(passes):  # small-loop(the passes of the fit: at most MOST_PASSES)
        of_users.append(_step(p, String("recsys.als_recalculate_user"), String("user_items"), String("item_factors"), x, of_items[t], settings, users))
        if t + 1 < passes or call.output == 1:
            of_items.append(_step(p, String("recsys.als_recalculate_item"), String("item_users"), String("user_factors"), across, of_users[t], settings,
                                  items))
    var in_x = -1 if r.wants(x_at) else -2
    var in_across = in_x
    for back in range(passes):  # small-loop(the passes, the last first)
        var t = passes - 1 - back
        if back > 0 or call.output == 1:
            g = _step_back(p, across, of_users[t], g, settings, in_across)
        g = _step_back(p, x, of_items[t], g, settings, in_x)
    if in_x >= 0:
        if in_across >= 0:
            var turned = p.transpose(in_across)
            in_x = p.add(in_x, turned)
        r.give(x_at, in_x)
    if r.wants(start_at):
        r.give(start_at, g)
    r.give_zero(call.array("user_factors"))
    return True


def recsys_rule(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The rule's programs (module note). False: none for these arguments."""
    if rule == RECSYS_RULE_PASSES:
        return _passes_rule(call, r)
    if call.output != 0:
        return False
    var smooth: List[String]  # in the order of the transpose's answers
    var others: List[String]
    var renamed = List[String]()
    var function: String
    var given: String
    var costly = String("")   # the setting that leaves the last answer out
    if rule == RECSYS_RULE_SCORES:
        smooth = [String("w0_"), String("w_"), String("V_"), String("X")]
        others = [String("fields")]
        function = String("recsys.fm_predict_vjp")
        given = String("grad_scores")
        costly = String("with_grad_X")
    elif rule == RECSYS_RULE_HALF:
        var items = call.name.endswith("_item")
        var factors = String("user_factors") if items else String("item_factors")
        var matrix = String("item_users") if items else String("user_items")
        smooth = [factors.copy(), matrix.copy()]
        others = List[String]()
        renamed = [factors^, String("other_factors"), matrix^, String("interactions")]
        function = String("recsys.als_recalculate_vjp")
        given = String("grad_factors")
        costly = String("with_grad_interactions")
    elif rule == RECSYS_RULE_TRIPLES:
        smooth = [String("user_factors"), String("item_factors")]
        others = [String("users"), String("positives"), String("negatives")]
        function = String("recsys.bpr_loss_vjp")
        given = String("grad_loss")
    else:
        smooth = [String("user_factors"), String("item_factors"), String("user_biases"), String("item_biases"), String("global_mean"),
                  String("user_implicit")]
        others = [String("user_ids"), String("item_ids")]
        function = String("recsys.svd_predict_vjp")
        given = String("grad_ratings")
    var allowed = smooth.copy()
    allowed.extend(others.copy())
    if not rule_named_only(call, allowed):
        return False
    var places = List[Int]()
    var wanted = False
    for k in range(len(smooth)):  # small-loop(the arguments with a gradient)
        places.append(call.array(smooth[k]))
        wanted = wanted or r.wants(places[k])
    if not wanted:
        return True  # (another argument alone asks for one: refused by its name)
    var kept = List[Int]()
    var members = String("")
    if not _handed(call, r, arguments, renamed, kept, members):
        return False
    var last = len(smooth) - 1
    if costly.byte_length() > 0 and not r.wants(places[last]):
        members += String("\"") + costly + "\": false, "
    var made = -1
    if call.name == "recsys.fm_predict_proba":
        made = r.keep_answer()
    var g = r.gradient()
    ref p = r.backward
    if made >= 0:
        var square = p.mul(made, made)
        var slope = p.sub(made, square)
        g = p.mul(g, slope)
    members += rule_mark(given, len(kept))
    kept.append(g)
    # (the first answer has the shape of the first argument, or is one number where w0_ was not given)
    var first = List[Int]()
    if places[0] >= 0:
        first = call.in_shapes[places[0]].dims()
    elif rule == RECSYS_RULE_HALF or rule == RECSYS_RULE_TRIPLES or rule == RECSYS_RULE_RATINGS:
        return False  # (numbers written in the call itself: give the first factors as a tensor)
    var called = p.call(function, kept, members, first)
    var bars = List[Int]()
    for k in range(len(smooth)):  # small-loop(as above)
        if not r.wants(places[k]):
            bars.append(-1)
        elif k == 0:
            bars.append(called)
        else:
            bars.append(p.output(called, k, call.in_shapes[places[k]].dims()))
    for k in range(len(smooth)):  # small-loop(as above)
        if bars[k] >= 0:
            r.give(places[k], bars[k])
    return True
