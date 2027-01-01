# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF mojolearn.bayesopt inside a recorded program (autograd/rule_door.mojo THE RULE INTERFACE). With g the gradient that reached
the answer:

  posterior           bayesopt.posterior_vjp, in the points X and in the model (wrt=)
  acqf_value          bayesopt.acqf_vjp, in X and in the acquisition function
  the makers          in the model and in the points a function was given: of one that was given none the model's part of g, which stands in the
                      array as it is, else bayesopt.acqf_model_vjp
  single_task_gp      bayesopt.single_task_gp_vjp with the node's own arguments and the model it answered: in train_X, train_Y, train_Yvar and a
                      lengthscale that is held
  gp_hyperparameters  g at the numbers' places in the model
  optimize_acqf       bayesopt.optimize_acqf_vjp: the one point, in the function; acq_value there is the function's value at a point that is held,
                      its slope in the point being 0 (within bounds)
  optimize_acqf_discrete   the value of the one choice taken, in the function, as that acq_value
  suggest             bayesopt.suggest_vjp: one point with none pending, in the record
  observe             g at the places of the record's numbers and of the new ones

A model and an acquisition function are float64 arrays that a session's backward holds in float32 where it does not hold the call's own field:
their whole numbers survive that, and the others lose what lies beyond seven digits.

CARE: once per node, output and set of shapes. A call that asks no gradient pays nothing. State: none. Unsafe memory operations: none."""
from core.native_json_value import JSON_OBJECT, JsonDoc, json_count, json_item, json_kind, json_member, json_write
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from optimize.rule_arguments import rule_named_only, rule_opened
from bayesopt.words import AH_LEN, MODEL_COLS, MODEL_ROWS, MR_MEAN, MR_NOISE, MR_SCALE, MR_VALUE

comptime BAYESOPT_POSTERIOR_RULE = 22540  # this family's: 22540 .. 22548
comptime BAYESOPT_VALUE_RULE = 22541
comptime BAYESOPT_MAKE_RULE = 22542
comptime BAYESOPT_FIT_RULE = 22543
comptime BAYESOPT_NUMBERS_RULE = 22544
comptime BAYESOPT_OPTIMUM_RULE = 22545
comptime BAYESOPT_SUGGEST_RULE = 22546
comptime BAYESOPT_OBSERVE_RULE = 22547
comptime BAYESOPT_CHOICE_RULE = 22548

comptime _RECORD_HEAD = 16  # bayesopt/loop.mojo RS_LEN (not imported: this file compiles nothing of the loop)
comptime _NOT_FINITE = "an answer is not finite, and has no derivative there"


def _maker(name: String) -> Bool:
    var makers: List[String] = ["posterior_mean", "probability_of_improvement", "expected_improvement", "log_expected_improvement",
                                "upper_confidence_bound", "constrained_expected_improvement", "log_constrained_expected_improvement",
                                "knowledge_gradient", "q_expected_improvement", "q_log_expected_improvement", "q_upper_confidence_bound",
                                "q_noisy_expected_improvement", "expected_hypervolume_improvement", "q_expected_hypervolume_improvement",
                                "q_noisy_expected_hypervolume_improvement", "q_nparego"]
    for k in range(len(makers)):  # small-loop(the acquisition functions)
        if name == String("bayesopt.") + makers[k]:
            return True
    return False


def _pulled(call: RuleCall, mut r: RuleBuild, held_name: String, pull: String, seed: String, extra: String) raises -> Bool:
    """X and the array `held_name`, each by one call of `pull`, which takes g as `seed`."""
    var x_at = call.array("X")
    var held = call.array(held_name)
    if x_at < 0 or held < 0 or call.in_ids[x_at] or call.in_ids[held]:
        return False
    var kept: List[Int] = [r.keep_input(held), r.keep_input(x_at)]
    kept.append(r.gradient())
    var members = rule_mark(held_name, 0) + ", " + rule_mark(String("X"), 1) + ", " + rule_mark(seed, 2) + extra
    if r.wants(x_at):
        var part = r.backward.call(pull, kept, members, call.in_shapes[x_at].dims())
        r.give(x_at, part)
    if r.wants(held):
        var part = r.backward.call(pull, kept, members + ", \"wrt\": \"" + held_name + "\"", call.in_shapes[held].dims())
        r.give(held, part)
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def _made(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """An acquisition function's array, in the model and in its baseline and pending points."""
    var held = call.array("model")
    if held < 0 or call.output != 0 or call.in_ids[held]:
        return False
    var first = call.array("X_discrete") if call.name == "bayesopt.knowledge_gradient" else call.array("X_baseline")
    var pending = call.array("X_pending")
    var shape = call.in_shapes[held].dims()
    if len(shape) != 3:
        return False
    var answer = r.keep_answer() if first >= 0 or pending >= 0 else -1
    var g = r.gradient()
    if answer < 0:
        var part = r.backward.narrow(g, 0, AH_LEN + 2 * shape[0], shape[0] * shape[1] * shape[2])
        r.give(held, r.backward.reshape(part, shape))
        return True
    var called = r.backward.call(String("bayesopt.acqf_model_vjp"), [answer, g], rule_mark(String("acq_function"), 0) + ", "
                                 + rule_mark(String("grad_acq_function"), 1), shape)
    r.give(held, called)
    if r.wants(first) or r.wants(pending):
        var d = shape[2] - (shape[1] - MODEL_ROWS) - MODEL_COLS
        var of_first = call.in_shapes[first].dims()[0] if first >= 0 else 0
        var of_pending = call.in_shapes[pending].dims()[0] if pending >= 0 else 0
        var points = r.backward.output(called, 1, [of_first + of_pending, d])
        if r.wants(first):
            r.give(first, r.backward.narrow(points, 0, 0, of_first))
        if r.wants(pending):
            r.give(pending, r.backward.narrow(points, 0, of_first, of_pending))
    r.refuse_answer(False, String("the acquisition function's array is not finite, and has no derivative"))
    return True


def _fitted(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """A process' array, in the data and in the lengthscales that are held."""
    var allowed: List[String] = ["train_X", "train_Y", "train_Yvar", "bounds", "lengthscale"]
    if call.output != 0 or not rule_named_only(call, allowed):
        return False
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var members = String("")
    var kept = List[Int]()
    for k in range(json_count(doc, root)):  # small-loop(the node's arguments)
        var name = doc.names[root][k].copy()
        # (the program's own word; how long the searches ran; two that are None alone)
        if name == "device" or name == "maxiter" or name == "likelihood" or name == "mean_module":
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
    members += rule_mark(String("model"), len(kept)) + ", "
    kept.append(r.keep_answer())
    members += rule_mark(String("grad_model"), len(kept))
    kept.append(r.gradient())
    var model = call.out_shape.dims()  # (m, n + 3, d + n + 3)
    var n = model[1] - MODEL_ROWS
    var called = r.backward.call(String("bayesopt.single_task_gp_vjp"), kept, members, [n, model[2] - n - MODEL_COLS])
    var served: List[String] = ["train_X", "train_Y", "train_Yvar", "lengthscale"]
    for k in range(4):  # small-loop(the arguments with a gradient)
        var at = call.array(served[k])
        if not r.wants(at):
            continue
        var dims = call.in_shapes[at].dims()
        if k == 3:
            var count: List[Int] = [call.in_shapes[at].count()]
            var line = r.backward.output(called, k, count)
            r.give(at, r.backward.reshape(line, dims))
        else:
            r.give(at, called if k == 0 else r.backward.output(called, k, dims))
    r.refuse_answer(False, String("a number of the fitted process is not finite, and has no derivative"))
    return True


def _numbers(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The fitted numbers, each a place of the model."""
    var held = call.array("model")
    if held < 0 or call.in_ids[held] or call.output < 0 or call.output > 4:
        return False
    var shape = call.in_shapes[held].dims()
    var n = shape[1] - MODEL_ROWS
    var d = shape[2] - n - MODEL_COLS
    var rows: List[Int] = [n + 2, n, n, n, n + 1]  # the lengthscales, the scale, the noise, the mean, the objective
    var columns: List[Int] = [0, d + MR_SCALE, d + MR_NOISE, d + MR_MEAN, d + MR_VALUE]
    var wide = d if call.output == 0 else 1
    var g = r.gradient()
    var part = r.backward.reshape(g, [shape[0], 1, wide])
    part = r.backward.pad(part, 2, columns[call.output], shape[2] - columns[call.output] - wide)
    part = r.backward.pad(part, 1, rows[call.output], shape[1] - rows[call.output] - 1)
    r.give(held, part)
    return True


def _optimum(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The one point where a function of one point is largest, and its value there."""
    var held = call.array("acq_function")
    if held < 0 or call.in_ids[held] or call.output > 1 or call.whole("q", 0) != 1 or not call.truth("return_best_only", True):
        return False
    var allowed: List[String] = ["acq_function", "bounds", "batch_initial_conditions"]
    if not rule_named_only(call, allowed):
        return False
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    var box = json_member(doc, root, "bounds") if root >= 0 else -1
    if box < 0:
        return False
    var given = call.array("bounds")
    var point = call.out_shape.dims()
    if call.output == 1:
        var width = call.in_shapes[given].dims()[1] if given >= 0 else -1
        if width < 1:
            return False  # (the point's own extent is not in this answer's shape)
        point = [1, width]
    var array = call.in_shapes[held].dims()
    var kept: List[Int] = [r.keep_input(held), r.keep_answer() if call.output == 0 else r.keep_output(0, point)]
    var members = rule_mark(String("acq_function"), 0) + ", "
    if call.output == 1:
        var g = r.gradient()
        kept.append(r.backward.reshape(g, [1]))
        r.give(held, r.backward.call(String("bayesopt.acqf_vjp"), kept, members + rule_mark(String("X"), 1) + ", "
                                     + rule_mark(String("grad_outputs"), 2) + ", \"wrt\": \"acq_function\"", array))
        r.refuse_answer(False, String(_NOT_FINITE))
        return True
    members += rule_mark(String("candidates"), 1) + ", "
    if given >= 0:
        members += rule_mark(String("bounds"), 2) + ", "
        kept.append(r.keep_input(given))
    else:
        var bytes = List[UInt8]()
        json_write(doc, box, bytes)
        members += String("\"bounds\": ") + String(from_utf8=Span(bytes)) + ", "
    members += rule_mark(String("grad_candidates"), len(kept))
    kept.append(r.gradient())
    r.give(held, r.backward.call(String("bayesopt.optimize_acqf_vjp"), kept, members, array))
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def _best_choice(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The value at the one of the choices that is taken, in the function: which one that is stays as it is between two jumps."""
    var held = call.array("acq_function")
    if held < 0 or call.in_ids[held] or call.output != 1 or call.whole("q", 0) != 1:
        return False
    var given = call.array("choices")
    var width = call.in_shapes[given].dims()[1] if given >= 0 else 0
    if given < 0:  # (written into the call: its first row's numbers)
        var doc = JsonDoc()
        var root = rule_opened(arguments, doc)
        var rows = json_member(doc, root, "choices") if root >= 0 else -1
        if rows >= 0 and json_kind(doc, rows) == JSON_OBJECT:
            rows = json_member(doc, rows, "@array")
        if rows < 0 or json_count(doc, rows) < 1:
            return False
        width = json_count(doc, json_item(doc, rows, 0))
    if width < 1:
        return False
    var kept: List[Int] = [r.keep_input(held), r.keep_output(0, [1, width])]
    kept.append(r.gradient())
    r.give(held, r.backward.call(String("bayesopt.acqf_vjp"), kept, rule_mark(String("acq_function"), 0) + ", " + rule_mark(String("X"), 1) + ", "
                                 + rule_mark(String("grad_outputs"), 2) + ", \"wrt\": \"acq_function\"", call.in_shapes[held].dims()))
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def _suggested(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var held = call.array("state")
    if held < 0 or call.in_ids[held] or call.whole("q", 1) != 1 or call.array("X_pending") >= 0 or call.at("X_pending") >= 0:
        return False
    var kept: List[Int] = [r.keep_input(held), r.keep_answer()]
    kept.append(r.gradient())
    r.give(held, r.backward.call(String("bayesopt.suggest_vjp"), kept, rule_mark(String("state"), 0) + ", " + rule_mark(String("X"), 1) + ", "
                                 + rule_mark(String("grad_X"), 2), call.in_shapes[held].dims()))
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def _observed(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The record with more points: the settings, the points, the new ones, the outcomes, the new ones."""
    var held = call.array("state")
    var x_at = call.array("X")
    var y_at = call.array("Y")
    if held < 0 or x_at < 0 or y_at < 0 or call.in_ids[held] or call.output != 0:
        return False
    var points = call.in_shapes[x_at].dims()
    var outcomes = call.in_shapes[y_at].dims()
    var more = points[0]
    var d = points[1]
    var m = outcomes[1] if len(outcomes) == 2 else 1
    var length = call.in_shapes[held].count()
    var head = _RECORD_HEAD + 2 * d + 2 * m
    var n = (length - head) // (d + m)
    if head + n * (d + m) != length:
        return False
    var g = r.gradient()
    if r.wants(held):
        var before = r.backward.narrow(g, 0, 0, head + n * d)
        if n > 0:
            var after = r.backward.narrow(g, 0, head + (n + more) * d, n * m)
            before = r.backward.join([before, after], 0)
        r.give(held, r.backward.reshape(before, call.in_shapes[held].dims()))
    if r.wants(x_at):
        r.give(x_at, r.backward.reshape(r.backward.narrow(g, 0, head + n * d, more * d), points))
    if r.wants(y_at):
        r.give(y_at, r.backward.reshape(r.backward.narrow(g, 0, head + (n + more) * d + n * m, more * m), outcomes))
    return True


struct BayesoptRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name == "bayesopt.posterior":
            return BAYESOPT_POSTERIOR_RULE
        if name == "bayesopt.acqf_value":
            return BAYESOPT_VALUE_RULE
        if name == "bayesopt.single_task_gp":
            return BAYESOPT_FIT_RULE
        if name == "bayesopt.gp_hyperparameters":
            return BAYESOPT_NUMBERS_RULE
        if name == "bayesopt.optimize_acqf":
            return BAYESOPT_OPTIMUM_RULE
        if name == "bayesopt.suggest":
            return BAYESOPT_SUGGEST_RULE
        if name == "bayesopt.observe":
            return BAYESOPT_OBSERVE_RULE
        if name == "bayesopt.optimize_acqf_discrete":
            return BAYESOPT_CHOICE_RULE
        return BAYESOPT_MAKE_RULE if name.startswith("bayesopt.") and _maker(name) else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= BAYESOPT_POSTERIOR_RULE and rule <= BAYESOPT_CHOICE_RULE

    @staticmethod
    def words(name: String) raises -> String:
        """What a refusal adds. Error path only."""
        if not name.startswith("bayesopt."):
            return String("")
        if name == "bayesopt.posterior":
            return String(". Its rule serves gradients with respect to X and model")
        if name == "bayesopt.acqf_value":
            return String(". Its rule serves gradients with respect to X and acq_function; of the functions of several objectives by samples in X alone")
        if name == "bayesopt.single_task_gp":
            return String(". Its rule serves gradients with respect to train_X, train_Y, train_Yvar and lengthscale; the box the variables are "
                          + "scaled by is a constant")
        if name == "bayesopt.gp_hyperparameters":
            return String(". Its rule serves gradients with respect to model")
        if name == "bayesopt.optimize_acqf":
            return String(". Its rule serves gradients with respect to acq_function, for one point (q=1, return_best_only=True) of a function of "
                          + "one point in closed form; the bounds and the starts are constants")
        if name == "bayesopt.optimize_acqf_discrete":
            return String(". Its rule serves gradients with respect to acq_function, for the answer acq_value of one point (q=1); which of the "
                          + "choices is taken is a decision")
        if name == "bayesopt.suggest":
            return String(". Its rule serves gradients with respect to state, for one point (q=1) with none pending")
        if name == "bayesopt.observe":
            return String(". Its rule serves gradients with respect to state, X and Y")
        if _maker(name):
            return String(". Its rule serves gradients with respect to whichever of model, X_baseline, X_discrete and X_pending it takes; the "
                          + "bounds of the outcomes, ref_point, partitioning and scalarization_weights are constants")
        if name.endswith("_vjp"):
            return String(". It is itself a gradient, and a second derivative is not offered")
        return String("")

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule == BAYESOPT_POSTERIOR_RULE:
            if call.output < 0 or call.output > 2:
                return False
            var seeds: List[String] = ["grad_mean", "grad_variance", "grad_covariance"]
            var noisy = String(", \"observation_noise\": true") if call.truth("observation_noise", False) else String("")
            return _pulled(call, r, String("model"), String("bayesopt.posterior_vjp"), seeds[call.output], noisy)
        if rule == BAYESOPT_VALUE_RULE:
            return _pulled(call, r, String("acq_function"), String("bayesopt.acqf_vjp"), String("grad_outputs"), String(""))
        if rule == BAYESOPT_MAKE_RULE:
            return _made(call, r)
        if rule == BAYESOPT_FIT_RULE:
            return _fitted(call, r, arguments)
        if rule == BAYESOPT_NUMBERS_RULE:
            return _numbers(call, r)
        if rule == BAYESOPT_OPTIMUM_RULE:
            return _optimum(call, r, arguments)
        if rule == BAYESOPT_CHOICE_RULE:
            return _best_choice(call, r, arguments)
        if rule == BAYESOPT_SUGGEST_RULE:
            return _suggested(call, r)
        return _observed(call, r)


def rule_rows_bayesopt(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the family's rules to one question of the rule door (module note)."""
    return rule_rows_of[BayesoptRules](operation, ask, made)
