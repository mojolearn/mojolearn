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
  recommend, similar_items, similar_users in the tables, the items listed held (recommend_vjp, similar_vjp)
  neighbor_recommend                      in the similarities and a dense matrix, the items listed held (neighbor_recommend_vjp)
  item_item_fit, bm25_item_item_fit       in a dense matrix, the neighbors and the counts held (item_item_fit_vjp)
  tfidf_weight, bm25_weight               in a dense matrix, the counts held (weight_vjp)
  als_explain                             in the items' factors and a dense row, the items listed held (als_explain_vjp)
  svd_fit, svdpp_fit                      in dense ratings, through every step (svd_fit_vjp, svdpp_fit_vjp)
  fm_regression_fit, fm_classification_fit   in a dense X and the targets, through every step of Adam (fm_fit_vjp)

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
comptime RECSYS_RULE_LISTS = 23245
comptime RECSYS_RULE_NEIGHBORS = 23246
comptime RECSYS_RULE_SIMILARITIES = 23247
comptime RECSYS_RULE_WEIGHTS = 23248
comptime RECSYS_RULE_EXPLAINED = 23249
comptime RECSYS_RULE_RATED_FIT = 23250
comptime RECSYS_RULE_MACHINE_FIT = 23251
comptime _LAST = RECSYS_RULE_MACHINE_FIT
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
    if name == "recsys.recommend" or name == "recsys.similar_items" or name == "recsys.similar_users":
        return RECSYS_RULE_LISTS
    if name == "recsys.neighbor_recommend":
        return RECSYS_RULE_NEIGHBORS
    if name == "recsys.item_item_fit" or name == "recsys.bm25_item_item_fit":
        return RECSYS_RULE_SIMILARITIES
    if name == "recsys.tfidf_weight" or name == "recsys.bm25_weight":
        return RECSYS_RULE_WEIGHTS
    if name == "recsys.als_explain":
        return RECSYS_RULE_EXPLAINED
    if name == "recsys.svd_fit" or name == "recsys.svdpp_fit":
        return RECSYS_RULE_RATED_FIT
    if name == "recsys.fm_regression_fit" or name == "recsys.fm_classification_fit":
        return RECSYS_RULE_MACHINE_FIT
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
    if name == "recsys.fm_regression_fit" or name == "recsys.fm_classification_fit":
        return String(". Its rule serves w0_, w_ and V_ in a dense X and fm_regression_fit's y; the losses, the numbers of a sparse X and the classes "
                      "have none")
    if recsys_rule_find(name) >= RECSYS_RULE_LISTS:
        return String(". Its rule serves the numbers answered, the items or neighbors chosen held, in the factors or similarities and in a dense "
                      "matrix, each given as a tensor; the numbers of a sparse matrix have none")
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


def _handed(call: RuleCall, mut r: RuleBuild, arguments: String, renamed: List[String], dropped: List[String], mut kept: List[Int],
            mut members: String) raises -> Bool:
    """The node's arguments as the members of a call of its transpose, `kept` the tensors among them; `renamed`: pairs of a name and the
    transpose's own; `dropped`: those it does not take, which chose what the answer holds. False: a setting is a tensor."""
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    for k in range(json_count(doc, root)):  # small-loop(the node's arguments)
        var name = doc.names[root][k].copy()
        if name == "device" or name in dropped:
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


def _keep_chosen(mut r: RuleBuild, k: Int, dims: List[Int]) raises -> Int:
    """Visible output k of the call, the items or neighbors it chose (int32), for the backward."""
    var v = r.forward.output(r.n, k, dims)
    r.forward.answer(v)
    r.saved.append(len(r.forward.p.outs) - 1)
    return r.backward.input(r.forward.shapes[v], True)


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
    # the output that carries the gradient, and the one (-1: none) that holds what was chosen, under the transpose's name for it
    var carries = 1 if rule == RECSYS_RULE_LISTS or rule == RECSYS_RULE_NEIGHBORS or rule == RECSYS_RULE_SIMILARITIES else 0
    if call.output != carries and not (rule == RECSYS_RULE_EXPLAINED and call.output == 2) and not (
            rule == RECSYS_RULE_RATED_FIT) and not (rule == RECSYS_RULE_MACHINE_FIT and call.output <= 2):
        return False
    var chosen = -1
    var chosen_name = String("ids")
    var chosen_dims = call.out_shape.dims()
    var smooth: List[String]  # in the order of the transpose's answers
    var others: List[String]
    var renamed = List[String]()
    var dropped = List[String]()
    var extra = String("")    # members of the transpose's own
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
    elif rule == RECSYS_RULE_LISTS:
        chosen = 0
        given = String("grad_scores")
        dropped = [String("N"), String("filter_already_liked_items"), String("user_items"), String("filter_items"), String("items"),
                   String("filter_users"), String("users"), String("recalculate_user"), String("recalculate_item")]
        others = [String("userid"), String("itemid"), String("user_items"), String("filter_items"), String("items"), String("filter_users"),
                  String("users")]
        if call.name == "recsys.recommend":
            smooth = [String("user_factors"), String("item_factors")]
            function = String("recsys.recommend_vjp")
        else:
            var table = String("user_factors") if call.name.endswith("_users") else String("item_factors")
            smooth = [table.copy()]
            renamed = [table^, String("factors"), String("userid"), String("itemid")]
            function = String("recsys.similar_vjp")
    elif rule == RECSYS_RULE_NEIGHBORS:
        chosen = 0
        given = String("grad_scores")
        smooth = [String("similarities"), String("user_items")]
        others = [String("neighbors"), String("userid"), String("filter_items"), String("items")]
        dropped = [String("N"), String("filter_already_liked_items"), String("filter_items"), String("items"), String("recalculate_user")]
        function = String("recsys.neighbor_recommend_vjp")
        costly = String("with_grad_user_items")
    elif rule == RECSYS_RULE_SIMILARITIES:
        chosen = 0
        chosen_name = String("neighbors")
        given = String("grad_similarities")
        smooth = [String("user_items")]
        others = List[String]()
        dropped = [String("K"), String("num_threads"), String("show_progress")]
        function = String("recsys.item_item_fit_vjp")
        if call.name.startswith("recsys.bm25"):
            extra = String("\"weighting\": \"bm25\", ")
    elif rule == RECSYS_RULE_WEIGHTS:
        given = String("grad_weighted")
        smooth = [String("X")]
        others = List[String]()
        function = String("recsys.weight_vjp")
        extra = String("\"weighting\": \"bm25\", ") if call.name.startswith("recsys.bm25") else String("\"weighting\": \"tfidf\", ")
    elif rule == RECSYS_RULE_EXPLAINED:
        chosen = 1
        given = String("grad_total_score") if call.output == 0 else String("grad_contributions")
        smooth = [String("item_factors"), String("user_items")]
        others = List[String]()
        dropped = [String("N")]
        function = String("recsys.als_explain_vjp")
        costly = String("with_grad_user_items")
        var table = call.array("item_factors")
        if table < 0:
            return False
        chosen_dims = [min(call.whole("N", 10), call.in_shapes[table].d[0])]
    elif rule == RECSYS_RULE_RATED_FIT:
        var names: List[String] = [String("global_mean"), String("user_factors"), String("item_factors"), String("user_biases"),
                                   String("item_biases"), String("implicit_factors"), String("user_implicit")]
        given = String("grad_") + names[call.output]
        smooth = [String("ratings")]
        others = List[String]()
        dropped = [String("verbose")]
        function = String("recsys.svdpp_fit_vjp") if call.name == "recsys.svdpp_fit" else String("recsys.svd_fit_vjp")
    elif rule == RECSYS_RULE_MACHINE_FIT:
        given = String("grad_w0") if call.output == 0 else (String("grad_w") if call.output == 1 else String("grad_V"))
        smooth = [String("X")]
        others = [String("y"), String("fields")]
        dropped = [String("calculate_training_loss")]
        function = String("recsys.fm_fit_vjp")
        if call.name == "recsys.fm_regression_fit":
            smooth.append(String("y"))
            others = [String("fields")]
        else:
            extra = String("\"loss\": \"logistic\", ")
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
        if rule == RECSYS_RULE_LISTS:
            r.give_zero(call.array("user_items"))  # (it chooses among the items, and enters no score)
        return True  # (another argument alone asks for one: refused by its name)
    var kept = List[Int]()
    var members = extra.copy()
    if not _handed(call, r, arguments, renamed, dropped, kept, members):
        return False
    if chosen >= 0:
        members += rule_mark(chosen_name, len(kept)) + ", "
        kept.append(_keep_chosen(r, chosen, chosen_dims))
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
    if rule == RECSYS_RULE_EXPLAINED:  # (the other of its two outputs has none)
        var other: List[Int] = [1]
        if call.output == 0:
            other = chosen_dims.copy()
        members += ", " + rule_mark(String("grad_contributions") if call.output == 0 else String("grad_total_score"), len(kept))
        kept.append(p.full(other, Float32(0)))
    # (the first answer has the shape of the first argument, or is one number where w0_ was not given)
    var first = List[Int]()
    if places[0] >= 0:
        first = call.in_shapes[places[0]].dims()
    elif rule != RECSYS_RULE_SCORES:
        return False  # (numbers written in the call itself: give the first array as a tensor)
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
    if rule == RECSYS_RULE_LISTS:  # (what a user has chooses among the items, and enters no score)
        r.give_zero(call.array("user_items"))
    return True
