# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF mojolearn.bayesopt inside a recorded program (autograd/rule_door.mojo THE RULE INTERFACE), in the points X alone:

  posterior    the mean, the variance and the covariance: one call of bayesopt.posterior_vjp with the gradient that reached the answer
  acqf_value   one call of bayesopt.acqf_vjp

each the pull that bayesopt/acq_cells.mojo derives, so the backward makes the posterior at X again and one launch more: its covariances are not kept,
an n-long row a point.

THE MODEL AND THE ACQUISITION FUNCTION are float64 arrays that a session's backward holds in float32 where it does not hold the call's own field: their
whole numbers survive that, and the others lose what lies beyond seven digits. They are constants of the answer: a gradient in the training data
passes through the fit of the process, and is refused by the argument's name.

CARE: once per node, output and set of shapes. A call that asks no gradient pays nothing. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of

comptime BAYESOPT_POSTERIOR_RULE = 22540
comptime BAYESOPT_VALUE_RULE = 22541


struct BayesoptRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name == "bayesopt.posterior":
            return BAYESOPT_POSTERIOR_RULE
        return BAYESOPT_VALUE_RULE if name == "bayesopt.acqf_value" else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == BAYESOPT_POSTERIOR_RULE or rule == BAYESOPT_VALUE_RULE

    @staticmethod
    def words(name: String) raises -> String:
        """What a refusal adds. Error path only."""
        if name == "bayesopt.posterior":
            return String(". Its rule serves the mean, the variance and the covariance in the points X; the model is a constant, its fit to the data "
                          + "has no rule")
        if name == "bayesopt.acqf_value":
            return String(". Its rule serves the value in the points X; the acquisition function, with its model and settings, is a constant")
        if name == "bayesopt.posterior_vjp" or name == "bayesopt.acqf_vjp":
            return String(". It is itself a gradient, and a second derivative is not offered")
        return String("")

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        var x_at = call.array("X")
        var held = call.array(String("model") if rule == BAYESOPT_POSTERIOR_RULE else String("acq_function"))
        if x_at < 0 or held < 0 or call.in_ids[x_at] or call.output < 0 or call.output > (2 if rule == BAYESOPT_POSTERIOR_RULE else 0):
            return False
        if not r.wants(x_at):
            return True  # (the model alone asks for a gradient: refused by its name)
        var kept: List[Int] = [r.keep_input(held), r.keep_input(x_at)]
        kept.append(r.gradient())
        var seeds: List[String] = ["grad_mean", "grad_variance", "grad_covariance"]
        var members = rule_mark(String("X"), 1) + ", "
        var pull: String
        if rule == BAYESOPT_POSTERIOR_RULE:
            members = rule_mark(String("model"), 0) + ", " + members + rule_mark(seeds[call.output], 2)
            pull = String("bayesopt.posterior_vjp")
        else:
            members = rule_mark(String("acq_function"), 0) + ", " + members + rule_mark(String("grad_outputs"), 2)
            pull = String("bayesopt.acqf_vjp")
        var back = r.backward.call(pull, kept, members, call.in_shapes[x_at].dims())
        r.give(x_at, back)
        r.refuse_answer(False, String("an answer is not finite, and has no derivative there"))
        return True


def rule_rows_bayesopt(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the family's rules to one question of the rule door (module note)."""
    return rule_rows_of[BayesoptRules](operation, ask, made)
