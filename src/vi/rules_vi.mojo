# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF VARIATIONAL INFERENCE inside a recorded program, with the rows of the family for the rule door
(autograd/rule_door.mojo). Each is one call of the family's own backward with the node's own arguments, on the same draws,
which both calls ask of the same seed:

  22700  infer.elbo_loss, and the loss of infer.elbo_value_and_grad, in params and args    by infer.elbo_value_and_grad
  22701  infer.guide_sample_posterior in params      by infer.guide_vjp, of 'sample'
  22702  infer.guide_median in params                of 'median'
  22703  infer.guide_quantiles in params             of 'quantiles'
  22704  infer.svi_get_params in svi_state           of 'params'
  22705  infer.svi_evaluate, and the loss of infer.svi_evaluate_and_grad, in svi_state and args    by infer.svi_evaluate_and_grad
  22706  infer.predictive in posterior_samples and args, or in the guide's params    by infer.predictive_vjp
  22707  infer.log_density, and the density of infer.log_density_and_grad, in sites and args    by infer.log_density_and_grad
  22708  infer.svi_run, each of its three answers, in svi_state and args     by infer.svi_run_vjp
  22709  infer.svi_update, both, in svi_state and args                       by the same, of one step

The model, the guide and the levels of the quantiles have none: two are packed programs, the levels are a setting. A step of
the optimizer moves by the loss's gradient, so its own derivative takes products with the loss's second derivatives, which
infer.svi_run_vjp forms from its exact gradients at two points (vi/adjoint_cells.mojo).

THE ARGUMENTS ARE HANDED ON AS THEY WERE WRITTEN (sde/rules_sde.mojo says why). CARE: once per node, output and set of shapes; a
call that asks no gradient pays nothing. State: none. Unsafe memory operations: none."""
from core.native_json_value import JSON_OBJECT, JsonDoc, json_count, json_item, json_kind, json_member, json_write
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from optimize.rule_arguments import rule_named_only, rule_opened

comptime VI_LOSS_RULE = 22700
comptime VI_SAMPLE_RULE = 22701
comptime VI_MEDIAN_RULE = 22702
comptime VI_QUANTILES_RULE = 22703
comptime VI_PARAMS_RULE = 22704
comptime VI_EVALUATE_RULE = 22705
comptime VI_PREDICT_RULE = 22706
comptime VI_DENSITY_RULE = 22707
comptime VI_RUN_RULE = 22708
comptime VI_UPDATE_RULE = 22709
comptime _NOT_FINITE = "a value of the answer is not finite, and has no derivative: a draw has left the model's domain"


def vi_rule_find(name: String) -> Int:
    if name == "infer.elbo_loss" or name == "infer.elbo_value_and_grad":
        return VI_LOSS_RULE
    if name == "infer.guide_sample_posterior":
        return VI_SAMPLE_RULE
    if name == "infer.guide_median":
        return VI_MEDIAN_RULE
    if name == "infer.guide_quantiles":
        return VI_QUANTILES_RULE
    if name == "infer.svi_get_params":
        return VI_PARAMS_RULE
    if name == "infer.svi_evaluate" or name == "infer.svi_evaluate_and_grad":
        return VI_EVALUATE_RULE
    if name == "infer.log_density" or name == "infer.log_density_and_grad":
        return VI_DENSITY_RULE
    if name == "infer.svi_run":
        return VI_RUN_RULE
    if name == "infer.svi_update":
        return VI_UPDATE_RULE
    return VI_PREDICT_RULE if name == "infer.predictive" else -1


def vi_rule_holds(rule: Int) -> Bool:
    return rule >= VI_LOSS_RULE and rule <= VI_UPDATE_RULE


def vi_rule_words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if name == "infer.svi_run" or name == "infer.svi_update":
        return String(". Its rule serves svi_state and args; init_params is where a run begins and is held; the parameters that a run answers for "
                      + "an AutoLaplaceApproximation, and the steps of 'TraceGraph_ELBO', have none")
    if name == "infer.elbo_loss" or name == "infer.elbo_value_and_grad":
        return String(". Its rule serves the loss, in params and args; a second derivative of the loss is not offered")
    if name == "infer.svi_evaluate" or name == "infer.svi_evaluate_and_grad":
        return String(". Its rule serves the loss, in svi_state and args; a second derivative of the loss is not offered")
    if name == "infer.log_density" or name == "infer.log_density_and_grad":
        return String(". Its rule serves the density, in sites and args; a second derivative of it is not offered")
    if name == "infer.predictive":
        return String(". Its rule serves posterior_samples and args, or the params of a guide it draws from together with args")
    if name == "infer.guide_vjp" or name == "infer.predictive_vjp" or name == "infer.svi_run_vjp":
        return String(". It is itself a gradient")
    if name == "infer.svi_get_params":
        return String(". Its rule serves svi_state; the scale of an AutoLaplaceApproximation, the model's curvature, has none")
    if vi_rule_find(name) >= 0:
        return String(". Its rule serves params")
    return String("")


def _handed(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, left: List[String], mut members: String,
            mut kept: List[Int]) raises -> Bool:
    """The node's arguments as members of the backward's, but for the ones named in `left`: a tensor by its place among `kept`, the
    others as they were written. False: a setting was given as a tensor."""
    for k in range(json_count(doc, root)):  # small-loop(the node's arguments)
        var name = doc.names[root][k].copy()
        if name == "device" or name == "numeric_mode" or name in left:
            continue  # (the device is the program's own word: autograd/function_rule_kit.mojo `RuleProgram.tail`)
        var at = json_item(doc, root, k)
        if json_kind(doc, at) == JSON_OBJECT:
            if json_member(doc, at, "@value") >= 0:
                return False
            if json_member(doc, at, "@input") >= 0:
                var which = call.array(name)
                if which < 0:
                    return False
                members += rule_mark(name, len(kept)) + ", "
                kept.append(r.keep_input(which))
                continue
        var bytes = List[UInt8]()
        json_write(doc, at, bytes)
        members += String("\"") + name + "\": " + String(from_utf8=Span(bytes)) + ", "
    return True


def _loss_rule(rule: Int, call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int) raises -> Bool:
    """The loss of a guide at its parameters, or of a state, or a model's log density: its gradient times the one that reached it."""
    var own = String("params")
    var other = String("infer.elbo_value_and_grad")
    if rule == VI_EVALUATE_RULE:
        own = String("svi_state")
        other = String("infer.svi_evaluate_and_grad")
    elif rule == VI_DENSITY_RULE:
        own = String("sites")
        other = String("infer.log_density_and_grad")
    var allowed: List[String] = [own.copy(), String("args"), String("model"), String("guide")]
    if call.output != 0 or not rule_named_only(call, allowed):
        return False
    var own_at = call.array(own)
    var args_at = call.array("args")
    if own_at < 0 or own_at == args_at:
        return False
    if not (r.wants(own_at) or r.wants(args_at)):
        return True  # (a packed object alone asks for a gradient: refused by its name)
    var members = String("")
    var kept = List[Int]()
    if not _handed(call, r, doc, root, List[String](), members, kept):
        return False
    var given = r.gradient()
    ref p = r.backward
    # (the last member's comma: the program's tail is empty or begins with one)
    var text = String(members[byte=0:members.byte_length() - 2])
    var called = p.call(other, kept, text, call.out_shape.dims())
    var parts = List[Int]()
    var places: List[Int] = [own_at, args_at]
    for k in range(2):  # small-loop(the two arguments)
        if not r.wants(places[k]):
            parts.append(-1)
            continue
        var dims = call.in_shapes[places[k]].dims()
        var slope = p.output(called, 1 + k, dims)
        var one = p.reshape(given, List[Int](length=len(dims), fill=1))
        parts.append(p.mul(slope, one))
    for k in range(2):  # small-loop(as above)
        if parts[k] >= 0:
            r.give(places[k], parts[k])
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def _guide_rule(rule: Int, call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int) raises -> Bool:
    """The points of a guide in its parameters, or the parameters in the state they came from."""
    var own = String("svi_state") if rule == VI_PARAMS_RULE else String("params")
    var allowed: List[String] = [own.copy(), String("guide"), String("model"), String("args"), String("quantiles")]
    var own_at = call.array(own)
    if call.output != 0 or own_at < 0 or not rule_named_only(call, allowed):
        return False
    if not r.wants(own_at):
        return True  # (another argument alone asks for a gradient: refused by its name)
    var names: List[String] = ["sample", "median", "quantiles", "params"]
    var members = String("\"of\": \"") + names[rule - VI_SAMPLE_RULE] + "\", "
    var kept = List[Int]()
    var left: List[String] = [String("model"), String("args")]
    if not _handed(call, r, doc, root, left, members, kept):
        return False
    var given = r.gradient()
    members += rule_mark(String("grad"), len(kept))
    kept.append(given)
    var pulled = r.backward.call(String("infer.guide_vjp"), kept, members, call.in_shapes[own_at].dims())
    r.give(own_at, pulled)
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def _predict_rule(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int) raises -> Bool:
    """A predictive program's answers in the samples and the data; of a call that draws its samples from a guide, in the guide's
    parameters (infer.predictive_vjp draws them again)."""
    var allowed: List[String] = [String("posterior_samples"), String("args"), String("guide"), String("params")]
    if call.output != 0 or not rule_named_only(call, allowed):
        return False
    var samples_at = call.array("posterior_samples")
    var args_at = call.array("args")
    var params_at = call.array("params")
    if not (r.wants(samples_at) or r.wants(args_at) or r.wants(params_at)):
        return True  # (a packed object alone asks for a gradient: refused by its name)
    var members = String("")
    var kept = List[Int]()
    # what predictive_vjp's first answer is the gradient in: the samples given, or the parameters they were drawn from
    var first_at = params_at if params_at >= 0 else samples_at
    if first_at < 0 or first_at == args_at:
        return False
    if not _handed(call, r, doc, root, List[String](), members, kept):
        return False
    var given = r.gradient()
    members += rule_mark(String("grad"), len(kept))
    kept.append(given)
    var called = r.backward.call(String("infer.predictive_vjp"), kept, members, call.in_shapes[first_at].dims())
    var args_bar = -1
    if r.wants(args_at):
        args_bar = r.backward.output(called, 1, call.in_shapes[args_at].dims())
    r.give(first_at, called)
    if args_bar >= 0:
        r.give(args_at, args_bar)
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def _steps_rule(rule: Int, call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int) raises -> Bool:
    """One answer of a run of the optimizer, or of one step, in the state it began from and in the data."""
    var allowed: List[String] = [String("svi_state"), String("args"), String("model"), String("guide"), String("init_params")]
    var words: List[String] = [String("grad_params"), String("grad_state"), String("grad_losses")]
    var which = call.output + (1 if rule == VI_UPDATE_RULE else 0)  # (a step answers no parameters)
    if which >= len(words) or not rule_named_only(call, allowed):
        return False
    var state_at = call.array("svi_state")
    var args_at = call.array("args")
    if not (r.wants(state_at) or r.wants(args_at)):
        return True  # (a packed object alone asks for a gradient: refused by its name)
    if state_at == args_at:
        return False
    var members = String("")
    if rule == VI_UPDATE_RULE:
        members = String("\"num_steps\": 1, ")
    var kept = List[Int]()
    if not _handed(call, r, doc, root, List[String](), members, kept):
        return False
    var given = r.gradient()
    members += rule_mark(words[which], len(kept))
    kept.append(given)
    # (svi_run_vjp's first answer is the gradient in the state, where one was given, else the one in the data)
    var first_at = state_at if state_at >= 0 else args_at
    var called = r.backward.call(String("infer.svi_run_vjp"), kept, members, call.in_shapes[first_at].dims())
    var args_bar = -1
    if first_at != args_at and r.wants(args_at):
        args_bar = r.backward.output(called, 1, call.in_shapes[args_at].dims())
    r.give(first_at, called)
    if args_bar >= 0:
        r.give(args_at, args_bar)
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def vi_rule(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The rule's programs (module note). False: none for these arguments."""
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    if rule == VI_LOSS_RULE or rule == VI_EVALUATE_RULE or rule == VI_DENSITY_RULE:
        return _loss_rule(rule, call, r, doc, root)
    if rule == VI_PREDICT_RULE:
        return _predict_rule(call, r, doc, root)
    if rule == VI_RUN_RULE or rule == VI_UPDATE_RULE:
        return _steps_rule(rule, call, r, doc, root)
    return _guide_rule(rule, call, r, doc, root)


struct ViRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return vi_rule_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return vi_rule_holds(rule)

    @staticmethod
    def words(name: String) raises -> String:
        return vi_rule_words(name)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return vi_rule(rule, call, r, arguments)


def rule_rows_vi(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of variational inference's rules to one question of the rule door."""
    return rule_rows_of[ViRules](operation, ask, made)
