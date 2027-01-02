# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF VARIATIONAL ASSIMILATION inside a recorded program (autograd/rule_door.mojo THE RULE INTERFACE):

  three_d_var, four_d_var   one call of four_d_var_vjp with the node's own arguments, of the analysis x and of four_d_var's states: implicit differentiation
        where the cost is least, in the observations, the background and its ensemble, the covariances and args. 3D-Var is a window of one step
  four_d_var_cost   of the cost, in the control: the function's own gradient, one call more with jac=True

What the caller's programs hold inside is a constant to these rules; what they take as args moves.
CARE: once per node, output and set of shapes. A call that asks no gradient pays nothing. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from autograd.rule_family import RuleFamily
from core.native_json_value import JsonDoc
from optimize.rule_arguments import rule_handed, rule_opened

comptime VARIATIONAL_ONE_RULE = 23644  # this family's: 23644 .. 23646
comptime VARIATIONAL_WINDOW_RULE = 23645
comptime VARIATIONAL_COST_RULE = 23646


def _pulled(call: RuleCall, mut r: RuleBuild, arguments: String, single: Bool) raises -> Bool:
    """The call of the gradient's function. False: an argument is given in a form it does not take."""
    var seen_name = String("y") if single else String("X")
    var seen = call.array(seen_name)
    var mean = call.array("initial_state_mean")
    if seen < 0 or mean < 0:
        return False
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var members = String("")
    var kept = List[Int]()
    var left: List[String] = [String("covariance_directions")]  # (neither x nor the states read them)
    if single:
        left.append(seen_name)
    var none = List[String]()
    if not rule_handed(call, r, doc, root, left, none, False, kept, members):
        return False
    # the observations by window and step, and the states' extents
    var observed = call.in_shapes[seen].dims()
    var start = call.in_shapes[mean].dims()
    var n = start[len(start) - 1]
    var windows = 1
    var batched: Bool
    var steps = 1
    var y = r.keep_input(seen) if single else -1
    var g = r.gradient()  # (the backward's last input: its nodes stand behind it)
    if single:
        batched = len(observed) == 2
        windows = observed[0] if batched else 1
        var by_step = List[Int]()
        if batched:
            by_step.append(windows)
        by_step.append(1)
        by_step.append(observed[len(observed) - 1])
        members += rule_mark(String("X"), len(kept)) + ", "
        kept.append(r.backward.reshape(y, by_step))
        observed = by_step^
    else:
        batched = len(observed) == 3
        windows = observed[0] if batched else 1
        steps = observed[len(observed) - 2] if len(observed) > 1 else observed[0]
    var dims = List[Int]()
    if batched:
        dims.append(windows)
    dims.append(steps)
    dims.append(n)
    ref p = r.backward
    var given: Int
    if call.output == 0:
        # (the first state of each window: the other states are given nothing)
        var window = call.whole("window", 0)
        window = window if window > 0 else steps
        var cycles = steps // window
        var first = p.reshape(g, [windows * cycles, 1, n])
        if window > 1:
            first = p.join([first, p.full([windows * cycles, window - 1, n], Float32(0))], 1)
        given = p.reshape(first, dims)
    else:
        given = p.reshape(g, dims)
    members += rule_mark(String("grad_states"), len(kept))
    kept.append(given)
    var called = p.call(String("statespace.four_d_var_vjp"), kept, members, observed)
    # (the function's outputs 1 on, in their order)
    var names: List[String] = [String("initial_state_mean"), String("observation_covariance"), String("initial_state_covariance"),
                               String("transition_covariance"), String("initial_ensemble"), String("args")]
    var wanted = List[Int]()
    var bars = List[Int]()
    for k in range(len(names)):  # small-loop(what may ask for a gradient)
        var at = call.array(names[k])
        if at >= 0 and r.wants(at):
            wanted.append(at)
            bars.append(r.backward.output(called, 1 + k, call.in_shapes[at].dims()))
    if r.wants(seen):
        r.give(seen, r.backward.reshape(called, call.in_shapes[seen].dims()) if single else called)
    for k in range(len(wanted)):  # small-loop(as above)
        r.give(wanted[k], bars[k])
    r.refuse_if(r.bad_answer(False), String("the analysis is not finite, and has no derivative there"))
    return True


def _costed(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The cost's gradient in the control, which its own function answers."""
    var control = call.array("control")
    if control < 0:
        return False
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var members = String("")
    var kept = List[Int]()
    var left: List[String] = [String("jac")]
    var none = List[String]()
    if not rule_handed(call, r, doc, root, left, none, False, kept, members):
        return False
    members += "\"jac\": true"
    var shape = call.in_shapes[control].dims()
    var costs = call.out_shape.dims()
    var line: List[Int] = [1]
    if len(shape) == 2:
        line = [shape[0], 1]
    var g = r.backward.reshape(r.gradient(), line)
    var called = r.backward.call(String("statespace.four_d_var_cost"), kept, members, costs)
    var slope = r.backward.output(called, 1, shape)
    r.give(control, r.backward.mul(slope, g))
    r.refuse_if(r.bad_answer(False), String("the cost is not finite, and has no derivative there"))
    return True


struct VariationalRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name == "statespace.three_d_var":
            return VARIATIONAL_ONE_RULE
        if name == "statespace.four_d_var":
            return VARIATIONAL_WINDOW_RULE
        return VARIATIONAL_COST_RULE if name == "statespace.four_d_var_cost" else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= VARIATIONAL_ONE_RULE and rule <= VARIATIONAL_COST_RULE

    @staticmethod
    def words(name: String) raises -> String:
        """What a refusal adds. Error path only."""
        if name == "statespace.three_d_var" or name == "statespace.four_d_var":
            return String(". Its rule serves x and states, in the observations, initial_state_mean, initial_ensemble, the covariances and args, the observations "
                          + "and initial_state_mean tensors. covariance_products have none: they are the inverse of the cost's second derivative, whose own derivative "
                          + "is a third one of the model; nor have the distances of a localization, model_errors, the costs and the record of the steps")
        if name == "statespace.four_d_var_vjp":  # (behind the ensemble family's words on a gradient's gradient)
            return String(": it would take third derivatives of the model and of the observation")
        if name == "statespace.four_d_var_cost":
            return String(". Its rule serves the cost in control, once: a call with jac=True answers that gradient itself, and four_d_var with method='newton' "
                          + "uses the cost's second derivative")
        return String("")

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule == VARIATIONAL_COST_RULE:
            return call.output == 0 and _costed(call, r, arguments)
        if call.output > (0 if rule == VARIATIONAL_ONE_RULE else 1):  # (the costs, the model's errors and the record of the steps)
            return False
        return _pulled(call, r, arguments, rule == VARIATIONAL_ONE_RULE)
