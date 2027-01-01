# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF mojolearn.bandits inside a recorded program (autograd/rule_door.mojo THE RULE INTERFACE). With g the gradient that reached the
answer:

  estimate_policy_value  its value: bandits.estimate_policy_value_vjp, in the rewards, the policy's probabilities (so a policy that is a program of the
                         session is trained by it), the logged propensities and the model's rewards
  cumulative_regret      bandits.cumulative_regret_vjp, in the mean rewards
  arm_scores             bandits.arm_scores_vjp, in the record, and in the contexts and the arms' features of a linear or logistic policy
  arm_probabilities      bandits.arm_probabilities_vjp, in the record of a policy that draws by weights, and in EXP4's advice
  choose_arms            its propensities, with policy='softmax': bandits.choose_arms_vjp, in the expected rewards; the arms are a draw
  suggest                its propensities: bandits.suggest_vjp, in the record of a policy that draws by weights, and in EXP4's advice
  observe                bandits.observe_vjp, in the rewards, the record before, the contexts, the arms' features, the advice and the propensities
  arm_statistics         g at the numbers' places in the record, a mean's over its count

CARE: once per node, output and set of shapes. A call that asks no gradient pays nothing. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RULE_EQ, RULE_NE, RuleBuild, RuleCall, rule_mark
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of

comptime BANDITS_VALUE_RULE = 22980  # this family's: 22980 .. 22987
comptime BANDITS_REGRET_RULE = 22981
comptime BANDITS_SCORES_RULE = 22982
comptime BANDITS_PROBABILITIES_RULE = 22983
comptime BANDITS_CHOICE_RULE = 22984
comptime BANDITS_OBSERVE_RULE = 22985
comptime BANDITS_STATISTICS_RULE = 22986
comptime BANDITS_SUGGEST_RULE = 22987

comptime _RECORD_HEAD = 24  # bandits/words.mojo BH_LEN (not imported: this file compiles nothing of the columns)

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
    var names: List[String] = ["mean_rewards", "arms"]
    _kept_arrays(call, r, names, kept, members)
    members += rule_mark(String("grad_regret"), len(kept))
    kept.append(r.gradient())
    r.give(means, r.backward.call(String("bandits.cumulative_regret_vjp"), kept, members, call.in_shapes[means].dims()))
    return True


def _scored(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var held = call.array("state")
    if held < 0:
        return False
    var contexts = call.array("contexts")
    var features = call.array("arm_features")
    if (contexts < 0 and call.at("contexts") >= 0) or (features < 0 and call.at("arm_features") >= 0):
        return False  # (written into the call, where no backward finds it)
    var kept = List[Int]()
    var members = String("")
    var names: List[String] = ["state", "contexts", "arm_features"]
    _kept_arrays(call, r, names, kept, members)
    members += rule_mark(String("grad_scores"), len(kept)) + ", \"pending\": " + String(call.whole("pending", 0))
    kept.append(r.gradient())
    if r.wants(contexts):
        r.give(contexts, r.backward.call(String("bandits.arm_scores_vjp"), kept, members + ", \"wrt\": \"contexts\"", call.in_shapes[contexts].dims()))
    if r.wants(features):
        r.give(features, r.backward.call(String("bandits.arm_scores_vjp"), kept, members + ", \"wrt\": \"arm_features\"",
                                         call.in_shapes[features].dims()))
    if r.wants(held):
        r.give(held, r.backward.call(String("bandits.arm_scores_vjp"), kept, members + ", \"wrt\": \"state\"", call.in_shapes[held].dims()))
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def _give_weighed(call: RuleCall, mut r: RuleBuild, name: String, kept: List[Int], members: String) raises:
    """The gradients of a weighed policy's probabilities by the function `name`: in the record, and in EXP4's advice."""
    var held = call.array("state")
    var advice = call.array("advice")
    if r.wants(held):
        r.give(held, r.backward.call(name, kept, members, call.in_shapes[held].dims()))
    if r.wants(advice):
        r.give(advice, r.backward.call(name, kept, members + ", \"wrt\": \"advice\"", call.in_shapes[advice].dims()))


def _weighed(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """In the record and the advice; a linear policy's contexts are only what its best arm is told by."""
    var held = call.array("state")
    if held < 0 or call.array("contexts") >= 0 or call.array("arm_features") >= 0 or (call.array("advice") < 0 and call.at("advice") >= 0):
        return False
    var kept = List[Int]()
    var members = String("")
    var names: List[String] = ["state", "advice"]
    _kept_arrays(call, r, names, kept, members)
    members += rule_mark(String("grad_probabilities"), len(kept))
    kept.append(r.gradient())
    _give_weighed(call, r, String("bandits.arm_probabilities_vjp"), kept, members)
    return True


def _suggested(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The propensities, in the record and the advice: the gradient's own call draws the same arms."""
    var held = call.array("state")
    if held < 0 or call.output != 1 or call.array("contexts") >= 0 or call.array("arm_features") >= 0 or (call.array("advice") < 0 and call.at("advice") >= 0):
        return False
    var kept = List[Int]()
    var members = String("")
    var names: List[String] = ["state", "advice"]
    _kept_arrays(call, r, names, kept, members)
    members += rule_mark(String("grad_propensities"), len(kept)) + ", \"pending\": " + String(call.whole("pending", 0))
    kept.append(r.gradient())
    _give_weighed(call, r, String("bandits.suggest_vjp"), kept, members)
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


def _told(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """In the rewards, the record before, the contexts, the arms' features, the advice and the propensities, a call each that is wanted. The record
    before the rounds weighed them; with contexts the record after, whose factors made the coefficients, is handed on as well."""
    var held = call.array("state")
    var rewards = call.array("rewards")
    if held < 0 or rewards < 0 or call.array("arms") < 0:
        return False
    var others: List[String] = ["contexts", "arm_features", "advice", "propensities"]
    for k in range(len(others)):  # small-loop(the arrays that may be left out)
        if call.array(others[k]) < 0 and call.at(others[k]) >= 0:
            return False  # (written into the call, where no backward finds it)
    var kept: List[Int] = [r.keep_input(held)]
    var members = rule_mark(String("state"), 0) + ", "
    if call.array("contexts") >= 0 or call.array("arm_features") >= 0:
        members += rule_mark(String("new_state"), 1) + ", "
        kept.append(r.keep_answer())
    var names: List[String] = ["arms", "rewards", "contexts", "arm_features", "advice", "propensities"]
    _kept_arrays(call, r, names, kept, members)
    members += rule_mark(String("grad_state"), len(kept))
    kept.append(r.gradient())
    var wanted: List[String] = ["rewards", "state", "contexts", "arm_features", "advice", "propensities"]
    for k in range(len(wanted)):  # small-loop(the arguments with a gradient)
        var at = call.array(wanted[k])
        if r.wants(at):
            r.give(at, r.backward.call(String("bandits.observe_vjp"), kept, members + ", \"wrt\": \"" + wanted[k] + "\"", call.in_shapes[at].dims()))
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def _looked(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The record's own numbers, each a place of it: a mean is the sum of its rewards over its rounds, the others stand there."""
    var held = call.array("state")
    if held < 0 or call.output < 1 or call.output > 4:
        return False
    var length = call.in_shapes[held].count()
    var dims = call.out_shape.dims()
    var count = call.out_shape.count()
    var at: Int
    if call.output == 1:
        at = _RECORD_HEAD + count  # (behind the counts, as many)
    elif call.output == 2:
        at = length - count  # (a policy with weights has nothing behind them)
    elif call.output == 4:
        at = length - count  # (beta is the last of the record)
    else:
        # the thetas, (K, d), stand before the s (s + 1) numbers of the shared part; s by the record's length
        var k = dims[0]
        var d = dims[1]
        var s = 0
        while _linear_length(k, d, s) < length:  # small-loop(the arms' own features)
            s += 1
        if _linear_length(k, d, s) != length:
            return False
        at = length - s * (s + 1) - count
    var counts = -1
    if call.output == 1:
        counts = r.keep_output(0, dims)
    var g = r.gradient()
    if call.output == 1:
        # (an arm never taken has the mean 0 whatever its sum is: 1 stands for its count, and its gradient is 0)
        var none = r.backward.number(counts, Float32(0))
        var never = r.backward.compare(RULE_EQ, counts, none)
        var some = r.backward.compare(RULE_NE, counts, none)
        var over = r.backward.add(counts, never)
        var moved = r.backward.mul(g, some)
        g = r.backward.div(moved, over)
    var line = r.backward.reshape(g, List[Int](length=1, fill=count))
    r.give(held, r.backward.pad(line, 0, at, length - at - count))
    return True


def _linear_length(k: Int, d: Int, s: Int) -> Int:
    """The numbers of a linear policy's record (bandits/words.mojo `BdPlaces.total`, not imported: this file compiles nothing of the columns)."""
    var wide = d + s
    return _RECORD_HEAD + k * (3 + wide * wide + wide + d * d + d * s + d) + s * s + s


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
        if name == "bandits.observe":
            return BANDITS_OBSERVE_RULE
        if name == "bandits.arm_statistics":
            return BANDITS_STATISTICS_RULE
        if name == "bandits.suggest":
            return BANDITS_SUGGEST_RULE
        return -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= BANDITS_VALUE_RULE and rule <= BANDITS_SUGGEST_RULE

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
            return String(". Its rule serves gradients with respect to state, contexts and arm_features; BernoulliTS' scores, Beta draws made by "
                          + "acceptance and rejection, have the slope of the attempt that was accepted and step where another one is")
        if name == "bandits.arm_probabilities":
            return String(". Its rule serves gradients with respect to state and advice, of SoftmaxExplorer, EXP3, EXP4 and GradientBandit")
        if name == "bandits.choose_arms":
            return String(". Its rule serves gradients of propensities with respect to expected_rewards, with policy='softmax'; the arms are a draw")
        if name == "bandits.observe":
            return String(". Its rule serves gradients with respect to rewards, state, contexts, arm_features, advice and propensities; the arms are whole "
                          + "numbers")
        if name == "bandits.suggest":
            return String(". Its rule serves gradients of propensities with respect to state and advice, of SoftmaxExplorer, EXP3, EXP4 and "
                          + "GradientBandit; the arms are a draw")
        if name == "bandits.arm_statistics":
            return String(". Its rule serves gradients of mean_rewards, log_weights, coef and shared_coef with respect to state")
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
        if rule == BANDITS_OBSERVE_RULE:
            return _told(call, r)
        if rule == BANDITS_STATISTICS_RULE:
            return _looked(call, r)
        if rule == BANDITS_SUGGEST_RULE:
            return _suggested(call, r)
        return _chosen(call, r)


def rule_rows_bandits(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the family's rules to one question of the rule door (module note)."""
    return rule_rows_of[BanditsRules](operation, ask, made)
