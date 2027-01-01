# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF mojolearn.bandits inside a recorded program (autograd/rule_door.mojo THE RULE INTERFACE). With g the gradient that reached the
answer:

  estimate_policy_value  its value: bandits.estimate_policy_value_vjp, in the rewards, the policy's probabilities (so a policy that is a program of the
                         session is trained by it), the logged propensities and the model's rewards
  cumulative_regret      bandits.cumulative_regret_vjp, in the mean rewards
  arm_scores             bandits.arm_scores_vjp, in the contexts and the arms' features of a linear or logistic policy
  arm_probabilities      bandits.arm_probabilities_vjp, in the record of a policy that draws by weights
  choose_arms            its propensities, with policy='softmax': bandits.choose_arms_vjp, in the expected rewards; the arms are a draw

CARE: once per node, output and set of shapes. A call that asks no gradient pays nothing. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of

comptime BANDITS_VALUE_RULE = 22980  # this family's: 22980 .. 22984
comptime BANDITS_REGRET_RULE = 22981
comptime BANDITS_SCORES_RULE = 22982
comptime BANDITS_PROBABILITIES_RULE = 22983
comptime BANDITS_CHOICE_RULE = 22984

comptime _NOT_FINITE = "an answer is not finite, and has no derivative there"


def _number_text(x: Float64) -> String:
    return String(x)


def _kept_arrays(call: RuleCall, mut r: RuleBuild, names: List[String], mut kept: List[Int], mut members: String) raises:
    """Those of the arguments `names` that were given, kept for the backward and named in its call."""
    for k in range(len(names)):  # small-loop(the function's arrays)
        var at = call.array(names[k])
        if at >= 0:
            members += rule_mark(names[k], len(kept)) + ", "
            kept.append(r.keep_input(at))


def _valued(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    if call.output != 0 or call.array("reward") < 0 or call.array("action") < 0 or call.array("action_dist") < 0:
        return False
    var names: List[String] = ["reward", "action", "action_dist", "pscore", "estimated_rewards_by_reg_model"]
    for k in range(3, 5):  # small-loop(the two that may be left out)
        if call.array(names[k]) < 0 and call.at(names[k]) >= 0:
            return False  # (written into the call, where no backward finds it)
    var kept = List[Int]()
    var members = String("")
    _kept_arrays(call, r, names, kept, members)
    members += rule_mark(String("grad_value"), len(kept)) + ", \"estimator\": \"" + call.text("estimator", "ips") + "\""
    kept.append(r.gradient())
    if call.at("lambda_") >= 0:
        members += ", \"lambda_\": " + _number_text(call.real("lambda_", 0.0))
    var rewards = call.array("reward")
    var called = r.backward.call(String("bandits.estimate_policy_value_vjp"), kept, members, call.in_shapes[rewards].dims())
    r.give(rewards, called)
    var outputs: List[String] = ["reward", "action_dist", "pscore", "estimated_rewards_by_reg_model"]
    for k in range(1, 4):  # small-loop(the other arguments with a gradient)
        var at = call.array(outputs[k])
        if r.wants(at):
            r.give(at, r.backward.output(called, k, call.in_shapes[at].dims()))
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def _regretted(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var means = call.array("mean_rewards")
    if means < 0 or call.array("arms") < 0:
        return False
    var kept = List[Int]()
    var members = String("")
    _kept_arrays(call, r, ["mean_rewards", "arms"], kept, members)
    members += rule_mark(String("grad_regret"), len(kept))
    kept.append(r.gradient())
    r.give(means, r.backward.call(String("bandits.cumulative_regret_vjp"), kept, members, call.in_shapes[means].dims()))
    return True


def _scored(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var held = call.array("state")
    if held < 0 or r.wants(held):
        return False
    var contexts = call.array("contexts")
    var features = call.array("arm_features")
    if (contexts < 0 and call.at("contexts") >= 0) or (features < 0 and call.at("arm_features") >= 0):
        return False  # (written into the call, where no backward finds it)
    var kept = List[Int]()
    var members = String("")
    _kept_arrays(call, r, ["state", "contexts", "arm_features"], kept, members)
    members += rule_mark(String("grad_scores"), len(kept)) + ", \"pending\": " + String(call.whole("pending", 0))
    kept.append(r.gradient())
    if r.wants(contexts):
        r.give(contexts, r.backward.call(String("bandits.arm_scores_vjp"), kept, members + ", \"wrt\": \"contexts\"", call.in_shapes[contexts].dims()))
    if r.wants(features):
        r.give(features, r.backward.call(String("bandits.arm_scores_vjp"), kept, members + ", \"wrt\": \"arm_features\"",
                                         call.in_shapes[features].dims()))
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def _weighed(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """In the record; an advice is a constant of it, and a linear policy's contexts are only what its best arm is told by."""
    var held = call.array("state")
    if held < 0 or call.array("contexts") >= 0 or call.array("arm_features") >= 0 or (call.array("advice") < 0 and call.at("advice") >= 0):
        return False
    var kept = List[Int]()
    var members = String("")
    _kept_arrays(call, r, ["state", "advice"], kept, members)
    members += rule_mark(String("grad_probabilities"), len(kept))
    kept.append(r.gradient())
    r.give(held, r.backward.call(String("bandits.arm_probabilities_vjp"), kept, members, call.in_shapes[held].dims()))
    return True


def _chosen(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var table = call.array("expected_rewards")
    if table < 0 or call.output != 1 or call.text("policy", "epsilon_greedy") != "softmax":
        return False
    var kept: List[Int] = [r.keep_input(table)]
    kept.append(r.gradient())
    # (the same seed and rounds: the gradient's own call draws the same arms)
    var members = (rule_mark(String("expected_rewards"), 0) + ", " + rule_mark(String("grad_propensities"), 1) + ", \"tau\": "
                   + _number_text(call.real("tau", 1.0)) + ", \"first_round\": " + String(call.whole("first_round", 0)))
    if call.at("seed") >= 0:
        members += ", \"seed\": " + String(call.whole("seed", 0))
    r.give(table, r.backward.call(String("bandits.choose_arms_vjp"), kept, members, call.in_shapes[table].dims()))
    return True


struct BanditsRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name == "bandits.estimate_policy_value":
            return BANDITS_VALUE_RULE
        if name == "bandits.cumulative_regret":
            return BANDITS_REGRET_RULE
        if name == "bandits.arm_scores":
            return BANDITS_SCORES_RULE
        if name == "bandits.arm_probabilities":
            return BANDITS_PROBABILITIES_RULE
        if name == "bandits.choose_arms":
            return BANDITS_CHOICE_RULE
        return -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= BANDITS_VALUE_RULE and rule <= BANDITS_CHOICE_RULE

    @staticmethod
    def words(name: String) raises -> String:
        """What a refusal adds. Error path only."""
        if not name.startswith("bandits."):
            return String("")
        if name == "bandits.estimate_policy_value":
            return String(". Its rule serves gradients of value with respect to reward, action_dist, pscore and estimated_rewards_by_reg_model")
        if name == "bandits.cumulative_regret":
            return String(". Its rule serves gradients with respect to mean_rewards")
        if name == "bandits.arm_scores":
            return String(". Its rule serves gradients with respect to contexts and arm_features, of a linear or logistic policy; the record is a constant")
        if name == "bandits.arm_probabilities":
            return String(". Its rule serves gradients with respect to state, of SoftmaxExplorer, EXP3, EXP4 and GradientBandit; the advice is a constant")
        if name == "bandits.choose_arms":
            return String(". Its rule serves gradients of propensities with respect to expected_rewards, with policy='softmax'; the arms are a draw")
        if name.endswith("_vjp"):
            return String(". It is itself a gradient, and a second derivative is not offered")
        return String("")

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule == BANDITS_VALUE_RULE:
            return _valued(call, r)
        if rule == BANDITS_REGRET_RULE:
            return _regretted(call, r)
        if rule == BANDITS_SCORES_RULE:
            return _scored(call, r)
        if rule == BANDITS_PROBABILITIES_RULE:
            return _weighed(call, r)
        return _chosen(call, r)


def rule_rows_bandits(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the family's rules to one question of the rule door (module note)."""
    return rule_rows_of[BanditsRules](operation, ask, made)
