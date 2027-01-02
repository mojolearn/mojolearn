# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF mojolearn.bandits inside a recorded program (autograd/rule_door.mojo THE RULE INTERFACE). With g the gradient that reached the
answer:

  estimate_policy_value  its value: bandits.estimate_policy_value_vjp, in the rewards, the policy's probabilities (so a policy that is a program of the
                         session is trained by it), the logged propensities and the model's rewards
  cumulative_regret      bandits.cumulative_regret_vjp, in the mean rewards
  arm_scores             bandits.arm_scores_vjp, in the record, and in the contexts and the arms' features of a linear or logistic policy
  arm_probabilities      bandits.arm_probabilities_vjp, in the record of a policy that draws by weights or of a Thompson sampler, in EXP4's
                         advice, and in the contexts and the arms' features of LinTS and LogisticTS
  choose_arms           its propensities, with policy='softmax': bandits.choose_arms_vjp, in the expected rewards; the arms are a draw
  suggest                its propensities: bandits.suggest_vjp, in the record of a policy that draws by weights, and in EXP4's advice
  observe                bandits.observe_vjp, in the rewards, the record before, the contexts, the arms' features, the advice and the propensities
  arm_statistics         g at the numbers' places in the record, a mean's over its count

AND AGAIN. The gradients above have a rule themselves, so what they are gradients of is differentiated twice in a session. Three are their own formulas
(autograd/function_rule_state.mojo): estimate_policy_value_vjp and choose_arms_vjp state their function and take the deriver's pull of it,
cumulative_regret_vjp its sums. Those of arm_scores, arm_probabilities, suggest and observe read a record that each policy lays out its own way
(bandits/words.mojo), and which policy it is no shape says: `_pulled_again` asks the same functions along a direction (bandits/along.mojo), which read the
record when they are called.

CARE: once per node, output and set of shapes. A call that asks no gradient pays nothing. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RULE_EQ, RULE_LE, RULE_LT, RULE_NE, RuleBuild, RuleCall, rule_mark
from autograd.function_rule_state import RuleStatement, rule_pull, stated_beside, stated_checked_by_size
from autograd.function_rule_steps import _counting
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of

comptime BANDITS_VALUE_RULE = 22980  # this family's: 22980 .. 22991
comptime BANDITS_REGRET_RULE = 22981
comptime BANDITS_SCORES_RULE = 22982
comptime BANDITS_PROBABILITIES_RULE = 22983
comptime BANDITS_CHOICE_RULE = 22984
comptime BANDITS_OBSERVE_RULE = 22985
comptime BANDITS_STATISTICS_RULE = 22986
comptime BANDITS_SUGGEST_RULE = 22987
comptime BANDITS_VALUE_AGAIN = 22988  # the gradients' own rules (module note AND AGAIN)
comptime BANDITS_REGRET_AGAIN = 22989
comptime BANDITS_CHOICE_AGAIN = 22990
comptime BANDITS_PULLED_AGAIN = 22991

comptime _CUMSUM = 75  # autograd/ops_api.mojo OPS_CUMSUM: [axis, exclusive, reverse]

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


def _pulled_again(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The gradient of a gradient of arm_scores, arm_probabilities, suggest or observe (module note AND AGAIN): with C the one that reached it and `of` the
    argument it is in, in every argument the same function along C, and in the gradient it was given the answer itself along C."""
    var base = call.name.replace("_vjp", "")
    var learns = base == "bandits.observe"
    var bar_name = String("grad_state") if learns else String("grad_scores")
    if base == "bandits.arm_probabilities":
        bar_name = String("grad_probabilities")
    elif base == "bandits.suggest":
        bar_name = String("grad_propensities")
    var of = call.text("wrt", "rewards" if learns else ("contexts" if base == "bandits.arm_scores" else "state"))
    var bar = call.array(bar_name)
    var held = call.array("state")
    if held < 0 or bar < 0 or call.output != 0 or call.at("along") >= 0 or call.array("along") >= 0:
        return False  # (a third derivative)
    var names: List[String] = ["state", "contexts", "arm_features", "advice", "arms", "rewards", "propensities"]
    for k in range(1, len(names)):  # small-loop(the arrays that may be left out)
        if call.array(names[k]) < 0 and call.at(names[k]) >= 0:
            return False  # (written into the call, where no backward finds it)
    var kept = List[Int]()
    var members = String("")
    _kept_arrays(call, r, names, kept, members)
    var line = List[Int]()  # the gradient's own call, with what it was given
    for k in range(len(kept)):  # small-loop(the function's arrays)
        line.append(kept[k])
    var told = members + rule_mark(bar_name, len(line)) + ", "
    line.append(r.keep_input(bar))
    var g = r.gradient()
    var pending = String("")
    if not learns and call.at("pending") >= 0:
        pending = ", \"pending\": " + String(call.whole("pending", 0))
    var direction = String(", \"along_of\": \"") + of + "\""
    told += rule_mark(String("along"), len(line)) + direction + (pending if base != "bandits.arm_probabilities" else String(""))
    line.append(g)
    for k in range(len(names)):  # small-loop(the arguments with a gradient)
        var at = call.array(names[k])
        if names[k] != "arms" and r.wants(at):
            r.give(at, r.backward.call(call.name, line, told + ", \"wrt\": \"" + names[k] + "\"", call.in_shapes[at].dims()))
    var after = call.array("new_state")
    if after >= 0:
        r.give_zero(after)  # (the record the rounds leave is made again, of the others: what moves it is in their gradients)
    if r.wants(bar):
        var dims = call.in_shapes[bar].dims()
        var asked = members + rule_mark(String("along"), len(kept)) + direction + pending
        if not learns:
            asked += ", \"n_rounds\": " + String(dims[0])
        kept.append(g)
        var made = r.backward.call(base, kept, asked, dims)
        r.give(bar, r.backward.output(made, 1, dims) if base == "bandits.suggest" else made)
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
    """In the record, the advice, and a linear Thompson sampler's contexts and arms' features."""
    var held = call.array("state")
    var contexts = call.array("contexts")
    var features = call.array("arm_features")
    if held < 0 or (features < 0 and call.at("arm_features") >= 0):
        return False
    if (contexts < 0 and call.at("contexts") >= 0) or (call.array("advice") < 0 and call.at("advice") >= 0):
        return False  # (written into the call, where no backward finds it)
    var kept = List[Int]()
    var members = String("")
    var names: List[String] = ["state", "contexts", "arm_features", "advice"]
    _kept_arrays(call, r, names, kept, members)
    members += rule_mark(String("grad_probabilities"), len(kept))
    kept.append(r.gradient())
    _give_weighed(call, r, String("bandits.arm_probabilities_vjp"), kept, members)
    if r.wants(features):
        r.give(features, r.backward.call(String("bandits.arm_probabilities_vjp"), kept, members + ", \"wrt\": \"arm_features\"",
                                         call.in_shapes[features].dims()))
    if r.wants(contexts):
        r.give(contexts, r.backward.call(String("bandits.arm_probabilities_vjp"), kept, members + ", \"wrt\": \"contexts\"",
                                         call.in_shapes[contexts].dims()))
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


# ---------------------------------------------------------------- the gradients, differentiated again


def _taken(mut s: RuleStatement, arms: Int, k: Int) raises -> Int:
    """(n, K): 1 where the arm is the round's own, else 0."""
    var n = s.p.dim(s.p.line(arms), 0)
    return s.p.compare(RULE_EQ, s.p.reshape(arms, [n, 1]), s.p.reshape(_counting(s.p, k), [1, k]))


def _value_again(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """estimate_policy_value_vjp's gradients: the value written out (bandits/value_cells.mojo's four estimators), and the deriver's pull of it. A ratio
    at lambda_ or above is the bound, which moves with nothing."""
    var names: List[String] = ["reward", "action_dist", "pscore", "estimated_rewards_by_reg_model"]
    var of = s.arg(names[call.output]) if call.output < 4 else -1
    var reward = s.arg(names[0])
    var table = s.arg(names[1])
    var chance = s.arg(names[2])
    var model = s.arg(names[3])
    var arms = s.arg(String("action"))
    var g = s.arg(String("grad_value"))
    var estimator = call.text("estimator", "ips")
    var direct = estimator == "dm" or estimator == "dr"
    if of < 0 or reward < 0 or table < 0 or arms < 0 or g < 0 or (direct and model < 0) or (estimator != "dm" and chance < 0):
        return -1
    var n = s.p.dim(table, 0)
    var k = s.p.dim(table, 1)
    var own = _taken(s, arms, k)
    var sum = s.p.sum(s.p.mul(table, model), [1]) if direct else -1
    var over = s.p.full([1], Float32(n))
    if estimator != "dm":
        var share = s.p.div(s.p.sum(s.p.mul(table, own), [1]), s.p.reshape(chance, [n, 1]))
        if call.at("lambda_") >= 0:
            var bound = s.p.full([1, 1], Float32(call.real("lambda_", 0.0)))
            share = s.p.pick(s.p.compare(RULE_LT, share, bound), share, bound)
        var left = s.p.reshape(reward, [n, 1])
        if estimator == "dr":
            left = s.p.sub(left, s.p.sum(s.p.mul(model, own), [1]))
        var term = s.p.mul(share, left)
        sum = term if sum < 0 else s.p.add(sum, term)
        if estimator == "snips":
            over = s.total(share)
    var value = s.p.div(s.total(sum), over)
    var made = rule_pull(s, value, s.p.reshape(g, [1]), [of])[0]
    if made < 0:
        made = s.p.scale(of, Float32(0))  # (this estimator does not read it)
    made = stated_beside(s, s.p.reshape(made, call.out_shape.dims()))
    var answer = s.answer
    stated_checked_by_size(s, made, answer)
    return made


def _regret_again(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """cumulative_regret_vjp's: of round i the sum of the gradients from it on, to the best arm, and less to the one taken. The means decide which arm is
    best, the first of equal ones, and nothing else."""
    var means = s.arg(String("mean_rewards"))
    var arms = s.arg(String("arms"))
    var g = s.arg(String("grad_regret"))
    if means < 0 or arms < 0 or g < 0:
        return -1
    var alone = s.p.rank(means) == 1
    var k = s.p.dim(means, s.p.rank(means) - 1)
    var n = s.p.dim(s.p.line(arms), 0)
    var table = s.p.reshape(means, [1, k]) if alone else means
    var at = s.p.compare(RULE_EQ, table, s.p.largest(table, [1]))
    var shape_at = s.p.shapes[at].copy()  # (a shape of `s.p` is copied before `s.p.node` takes `s.p` to change: the compile check)
    var so_far = s.p.node(_CUMSUM, [at], [1, 0, 0], List[Float32](), shape_at)
    var best = s.p.mul(at, s.p.compare(RULE_LE, so_far, s.p.number(so_far, Float32(1))))
    var line = s.p.reshape(g, [n])
    var shape_line = s.p.shapes[line].copy()
    var behind = s.p.node(_CUMSUM, [line], [0, 0, 1], List[Float32](), shape_line)
    var each = s.p.mul(s.p.reshape(behind, [n, 1]), s.p.sub(best, _taken(s, arms, k)))
    if alone:
        each = s.p.sum(each, [0])
    var made = stated_beside(s, s.p.reshape(each, call.out_shape.dims()))
    var answer = s.answer
    stated_checked_by_size(s, made, answer)
    return made


def _choice_again(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """choose_arms_vjp's: the probability of the arm each round drew, by the softmax of its row, and the deriver's pull of it. The arms are asked of
    choose_arms, which draws the same ones."""
    var table = s.arg(String("expected_rewards"))
    var g = s.arg(String("grad_propensities"))
    if table < 0 or g < 0:
        return -1
    var n = s.p.dim(table, 0)
    var k = s.p.dim(table, 1)
    var tau = call.real("tau", 1.0)
    var members = (rule_mark(String("expected_rewards"), 0) + ", \"policy\": \"softmax\", \"tau\": " + _number_text(tau) + ", \"first_round\": "
                   + String(call.whole("first_round", 0)))
    if call.at("seed") >= 0:
        members += ", \"seed\": " + String(call.whole("seed", 0))
    var drawn = s.p.call(String("bandits.choose_arms"), [s.hold(table)], members, [n])
    var own = _taken(s, s.p.values(s.p.output(drawn, 0, [n]), True), k)
    var z = s.p.scale(table, Float32(1.0 / tau))
    var weights = s.exp(s.p.sub(z, s.hold(s.p.largest(z, [1]))))
    var chance = s.p.sum(s.p.mul(s.p.div(weights, s.p.sum(weights, [1])), own), [1])
    var made = rule_pull(s, chance, s.p.reshape(g, [n, 1]), [table])[0]
    if made < 0:
        return -1
    made = s.p.reshape(made, call.out_shape.dims())
    var answer = s.answer
    stated_checked_by_size(s, made, answer)
    return made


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
        if name == "bandits.estimate_policy_value_vjp":
            return BANDITS_VALUE_AGAIN
        if name == "bandits.cumulative_regret_vjp":
            return BANDITS_REGRET_AGAIN
        if name == "bandits.choose_arms_vjp":
            return BANDITS_CHOICE_AGAIN
        if (name == "bandits.arm_scores_vjp" or name == "bandits.arm_probabilities_vjp" or name == "bandits.suggest_vjp"
                or name == "bandits.observe_vjp"):
            return BANDITS_PULLED_AGAIN
        return -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= BANDITS_VALUE_RULE and rule <= BANDITS_PULLED_AGAIN

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule >= BANDITS_VALUE_AGAIN and rule <= BANDITS_CHOICE_AGAIN

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if rule == BANDITS_VALUE_AGAIN:
            return _value_again(call, s)
        if rule == BANDITS_REGRET_AGAIN:
            return _regret_again(call, s)
        return _choice_again(call, s)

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
            return String(". Its rule serves gradients with respect to state, contexts and arm_features; of BernoulliTS' scores, Beta draws, it is "
                          + "the slope of the quantile at each draw's level")
        if name == "bandits.arm_probabilities":
            return String(". Its rule serves gradients with respect to state, advice, contexts and arm_features, of SoftmaxExplorer, EXP3, EXP4, GradientBandit and "
                          + "the Thompson samplers")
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
        if name == "bandits.estimate_policy_value_vjp":
            return String(". Its rule serves gradients with respect to reward, action_dist, grad_value, pscore and estimated_rewards_by_reg_model")
        if name == "bandits.cumulative_regret_vjp":
            return String(". Its rule serves gradients with respect to mean_rewards and grad_regret")
        if name == "bandits.choose_arms_vjp":
            return String(". Its rule serves gradients with respect to expected_rewards and grad_propensities, the arms held")
        if name.endswith("_vjp"):
            return String(". Its rule serves gradients with respect to whichever of state, contexts, arm_features, advice, rewards, propensities, grad_scores, "
                          + "grad_probabilities, grad_propensities and grad_state it takes, the arms held; with along, which makes it a second derivative, "
                          + "it has none")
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
        if rule == BANDITS_PULLED_AGAIN:
            return _pulled_again(call, r)
        return _chosen(call, r)


def rule_rows_bandits(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the family's rules to one question of the rule door (module note)."""
    return rule_rows_of[BanditsRules](operation, ask, made)
