# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF mojolearn.rl inside a recorded program (autograd/rule_door.mojo THE RULE INTERFACE). With g the gradient that reached the answer:

  discounted_returns   rl.discounted_returns_vjp, in the rewards and the values behind the last step
  gae                  rl.gae_vjp, of the advantages and of the returns, in the rewards, the values and the values behind the last step
  td_target            g in the rewards; rl.td_target_vjp in the next states' values
  ppo_loss             its loss: rl.ppo_loss_vjp, in the log-probabilities, the old ones and the advantages (so a policy that is a network of the session
                       is trained by it)
  polyak_update        tau g in the parameters, (1 - tau) g in the target's
  policy_evaluation    its values: rl.policy_evaluation_vjp, in the transitions, the rewards and the policy
  value_iteration, policy_iteration   their values: rl.value_iteration_vjp, in the transitions and the rewards
  step_env             its states, observations and rewards: rl.step_env_vjp, in the states and the actions, through the environment's own programs
  predict              the surest actions of an agent whose actions are numbers: rl.predict_vjp, in the observations
  observe_transitions  rl.observe_transitions_vjp, in the rewards
  table_values         its table, values and mean return: rl.table_values_vjp, in the record
  get_parameters       rl.get_parameters_vjp, in the record; set_parameters: rl.set_parameters_vjp, in the record and the parameters
  observe              rl.observe_vjp, in the record, the observations, the actions, the rewards and the next observations: of every agent but APG
  evaluate_policy      by the surest actions, which are numbers: rl.evaluate_policy_vjp, in the record, back through the episodes

WHAT HAS NO RULE, in the refusal's words: learn, train and learn_table draw the steps they learn by: an action that is a number of a list, a transition of a
batch and a next state have no pathwise derivative, and where the draws are held the gradient goes through every step of the optimizer. The gradient through
an environment that can be differentiated is what an APG agent learns by, and a loop of step_env, predict and ppo_loss in a session is one of the caller's
own.

CARE: once per node, output and set of shapes. A call that asks no gradient pays nothing. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of

comptime RL_RETURNS_RULE = 23302  # this family's: 23302 .. 23319
comptime RL_GAE_RULE = 23303
comptime RL_TARGET_RULE = 23304
comptime RL_CLIPPED_RULE = 23305
comptime RL_POLYAK_RULE = 23306
comptime RL_EVALUATION_RULE = 23307
comptime RL_OPTIMUM_RULE = 23308
comptime RL_STEP_RULE = 23309
comptime RL_PREDICT_RULE = 23310
comptime RL_TELL_RULE = 23311
comptime RL_TABLE_RULE = 23312
comptime RL_WEIGHTS_RULE = 23313
comptime RL_WEIGHTS_SET_RULE = 23314
comptime RL_OBSERVE_RULE = 23315
comptime RL_EPISODES_RULE = 23316


def _written(call: RuleCall, names: List[String]) -> Bool:
    """Whether one of the arguments that may be left out was written into the call, where no backward finds it."""
    for k in range(len(names)):  # small-loop(the arrays that may be left out)
        if call.array(names[k]) < 0 and call.at(names[k]) >= 0:
            return True
    return False


def _kept(call: RuleCall, mut r: RuleBuild, names: List[String], mut kept: List[Int], mut members: String) raises:
    """Those of the arguments `names` that were given, kept for the backward and named in its call."""
    for k in range(len(names)):  # small-loop(the function's arrays)
        var at = call.array(names[k])
        if at >= 0:
            members += rule_mark(names[k], len(kept)) + ", "
            kept.append(r.keep_input(at))


def _real(call: RuleCall, name: String, default: Float64) -> String:
    """`, "name": value` of a number the call gives."""
    return ", \"" + name + "\": " + String(call.real(name, default))


def _last_dims(shape: List[Int]) -> List[Int]:
    """The shape the gradients answer the values behind the last step in."""
    var dims = List[Int]()
    if len(shape) == 2:
        dims.append(shape[1])
    return dims^


def _returned(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var rewards = call.array("rewards")
    if rewards < 0 or _written(call, [String("dones"), String("last_values")]):
        return False
    var shape = call.in_shapes[rewards].dims()
    var kept = List[Int]()
    var members = String("")
    _kept(call, r, [String("dones")], kept, members)
    members += rule_mark(String("grad_returns"), len(kept)) + _real(call, String("gamma"), 0.99)
    kept.append(r.gradient())
    var called = r.backward.call(String("rl.discounted_returns_vjp"), kept, members, shape)
    r.give(rewards, called)
    var last = call.array("last_values")
    if r.wants(last):
        r.give(last, r.backward.reshape(r.backward.output(called, 1, _last_dims(shape)), call.in_shapes[last].dims()))
    return True


def _advantaged(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var rewards = call.array("rewards")
    var values = call.array("values")
    if rewards < 0 or values < 0 or call.output > 1 or _written(call, [String("dones"), String("last_values")]):
        return False
    var shape = call.in_shapes[rewards].dims()
    var kept = List[Int]()
    var members = String("")
    _kept(call, r, [String("dones")], kept, members)
    var g = r.gradient()
    var first = g
    if call.output == 1:
        first = r.backward.mul(g, r.backward.number(g, Float32(0)))  # (nothing reached the advantages)
    members += rule_mark(String("grad_advantages"), len(kept))
    kept.append(first)
    if call.output == 1:
        members += ", " + rule_mark(String("grad_returns"), len(kept))
        kept.append(g)
    members += _real(call, String("gamma"), 0.99) + _real(call, String("gae_lambda"), 0.95)
    var called = r.backward.call(String("rl.gae_vjp"), kept, members, shape)
    r.give(rewards, called)
    if r.wants(values):
        r.give(values, r.backward.output(called, 1, shape))
    var last = call.array("last_values")
    if r.wants(last):
        r.give(last, r.backward.reshape(r.backward.output(called, 2, _last_dims(shape)), call.in_shapes[last].dims()))
    return True


def _targeted(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var rewards = call.array("rewards")
    var next_q = call.array("next_q_values")
    if next_q < 0 or _written(call, [String("terminated"), String("next_q_online")]):
        return False
    var g = r.gradient()
    if r.wants(rewards):
        r.give(rewards, g)
    if r.wants(next_q):
        var kept = List[Int]()
        var members = String("")
        _kept(call, r, [String("next_q_values"), String("terminated"), String("next_q_online")], kept, members)
        members += rule_mark(String("grad_target"), len(kept)) + _real(call, String("gamma"), 0.99)
        kept.append(g)
        r.give(next_q, r.backward.call(String("rl.td_target_vjp"), kept, members, call.in_shapes[next_q].dims()))
    return True


def _clipped(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var names: List[String] = ["log_prob", "old_log_prob", "advantages"]
    if call.output != 0 or call.array(names[0]) < 0 or call.array(names[1]) < 0 or call.array(names[2]) < 0:
        return False
    var kept = List[Int]()
    var members = String("")
    _kept(call, r, names, kept, members)
    members += rule_mark(String("grad_loss"), len(kept)) + _real(call, String("clip_range"), 0.2)
    kept.append(r.gradient())
    var called = r.backward.call(String("rl.ppo_loss_vjp"), kept, members, call.in_shapes[call.array(names[0])].dims())
    for k in range(3):  # small-loop(the arguments with a gradient)
        var at = call.array(names[k])
        if r.wants(at):
            r.give(at, called if k == 0 else r.backward.output(called, k, call.in_shapes[at].dims()))
    return True


def _followed(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var source = call.array("params")
    var target = call.array("target_params")
    if source < 0 or target < 0:
        return False
    var tau = call.real("tau", 0.005)
    var g = r.gradient()
    if r.wants(source):
        r.give(source, r.backward.scale(g, Float32(tau)))
    if r.wants(target):
        r.give(target, r.backward.scale(g, Float32(1.0 - tau)))
    return True


def _sweeps(call: RuleCall) -> String:
    """How long the gradient's own sweeps go on: as the call's."""
    return _real(call, String("gamma"), 0.99) + _real(call, String("tol"), 1e-8) + ", \"max_iter\": " + String(call.whole("max_iter", 10000))


def _evaluated(call: RuleCall, mut r: RuleBuild, best: Bool) raises -> Bool:
    """The values of a policy, or (`best`) the best ones, whose best policy is found again."""
    var names: List[String] = ["transitions", "rewards"]
    if not best:
        names.append("policy")
    if call.output != 0:
        return False
    for k in range(len(names)):  # small-loop(the arguments)
        if call.array(names[k]) < 0:
            return False
    var kept = List[Int]()
    var members = String("")
    _kept(call, r, names, kept, members)
    members += rule_mark(String("grad_values"), len(kept))
    # (policy_iteration's max_iter counts its turns: the gradient's sweeps have the default)
    if call.array("policy") >= 0 or call.at("max_eval_iter") < 0:
        members += _sweeps(call)
    else:
        members += _real(call, String("gamma"), 0.99) + _real(call, String("tol"), 1e-8)
    kept.append(r.gradient())
    var name = String("rl.value_iteration_vjp") if best else String("rl.policy_evaluation_vjp")
    var called = r.backward.call(name, kept, members, call.in_shapes[call.array(names[0])].dims())
    for k in range(len(names)):  # small-loop(the arguments with a gradient)
        var at = call.array(names[k])
        if r.wants(at):
            r.give(at, called if k == 0 else r.backward.output(called, k, call.in_shapes[at].dims()))
    return True


def _stepped(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var states = call.array("states")
    var actions = call.array("actions")
    if call.array("env") < 0 or states < 0 or actions < 0 or call.output > 2:
        return False
    var given: List[String] = ["grad_states", "grad_observations", "grad_rewards"]
    var kept = List[Int]()
    var members = String("")
    _kept(call, r, [String("env"), String("states"), String("actions")], kept, members)
    members += rule_mark(given[call.output], len(kept)) + ", \"step\": " + String(call.whole("step", 0))
    if call.at("seed") >= 0:
        members += ", \"seed\": " + String(call.whole("seed", 0))
    kept.append(r.gradient())
    var called = r.backward.call(String("rl.step_env_vjp"), kept, members, call.in_shapes[states].dims())
    r.give(states, called)
    if r.wants(actions):
        r.give(actions, r.backward.output(called, 1, call.in_shapes[actions].dims()))
    return True


def _predicted(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var seen = call.array("observation")
    if call.array("state") < 0 or seen < 0 or not call.truth("deterministic", True):
        return False
    var kept = List[Int]()
    var members = String("")
    _kept(call, r, [String("state"), String("observation")], kept, members)
    members += rule_mark(String("grad_actions"), len(kept))
    kept.append(r.gradient())
    r.give(seen, r.backward.call(String("rl.predict_vjp"), kept, members, call.in_shapes[seen].dims()))
    return True


def _told(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var rewards = call.array("rewards")
    if rewards < 0 or call.array("state") < 0 or _written(call, [String("states"), String("actions"), String("next_states"), String("terminated"),
                                                                 String("next_actions")]):
        return False
    var kept = List[Int]()
    var members = String("")
    _kept(call, r, [String("state"), String("states"), String("actions"), String("rewards"), String("next_states"), String("terminated"),
                    String("next_actions")], kept, members)
    members += rule_mark(String("grad_state"), len(kept))
    kept.append(r.gradient())
    r.give(rewards, r.backward.call(String("rl.observe_transitions_vjp"), kept, members, call.in_shapes[rewards].dims()))
    return True


def _in_state(call: RuleCall, mut r: RuleBuild, vjp: String, name: String, more: String = "") raises -> Bool:
    """A function whose answer moves with the record alone: `vjp` of the gradient `name`, `more` the members beside."""
    var state = call.array("state")
    if state < 0:
        return False
    var kept = List[Int]()
    var members = String("")
    _kept(call, r, [String("state")], kept, members)
    members += rule_mark(name, len(kept)) + more
    kept.append(r.gradient())
    r.give(state, r.backward.call(vjp, kept, members, call.in_shapes[state].dims()))
    return True


def _tabled(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """Of the table, the states' values or the mean return; the policy and the count of the episodes are whole numbers."""
    var vjp = String("rl.table_values_vjp")
    if call.output == 0:
        return _in_state(call, r, vjp, String("grad_q_values"))
    if call.output == 1:
        return _in_state(call, r, vjp, String("grad_values"))
    if call.output == 4:
        return _in_state(call, r, vjp, String("grad_mean_return"))
    return False


def _placed(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var state = call.array("state")
    var parameters = call.array("parameters")
    if state < 0 or parameters < 0:
        return False
    var kept = List[Int]()
    var members = String("")
    _kept(call, r, [String("state")], kept, members)
    members += rule_mark(String("grad_state"), len(kept))
    kept.append(r.gradient())
    var called = r.backward.call(String("rl.set_parameters_vjp"), kept, members, call.in_shapes[state].dims())
    r.give(state, called)
    if r.wants(parameters):
        r.give(parameters, r.backward.output(called, 1, call.in_shapes[parameters].dims()))
    return True


def _observed(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var names: List[String] = ["state", "observations", "actions", "rewards", "next_observations"]
    if _written(call, [String("terminated")]):
        return False
    for k in range(len(names)):  # small-loop(the arguments with a gradient)
        if call.array(names[k]) < 0:
            return False
    var kept = List[Int]()
    var members = String("")
    _kept(call, r, names, kept, members)
    _kept(call, r, [String("terminated")], kept, members)
    members += rule_mark(String("grad_state"), len(kept))
    kept.append(r.gradient())
    var called = r.backward.call(String("rl.observe_vjp"), kept, members, call.in_shapes[call.array(names[0])].dims())
    for k in range(len(names)):  # small-loop(the arguments with a gradient)
        var at = call.array(names[k])
        if r.wants(at):
            r.give(at, called if k == 0 else r.backward.output(called, k, call.in_shapes[at].dims()))
    return True


def _judged(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """Of an evaluation's mean, deviation or returns; an episode's length is a count."""
    if call.output > 2 or not call.truth("deterministic", True):
        return False
    var names: List[String] = ["grad_mean_reward", "grad_std_reward", "grad_episode_rewards"]
    var more = String(", \"n_eval_episodes\": ") + String(call.whole("n_eval_episodes", 10))
    if call.at("max_episode_steps") >= 0:
        more += ", \"max_episode_steps\": " + String(call.whole("max_episode_steps", 0))
    return _in_state(call, r, String("rl.evaluate_policy_vjp"), names[call.output], more)


struct RlRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name == "rl.discounted_returns":
            return RL_RETURNS_RULE
        if name == "rl.gae":
            return RL_GAE_RULE
        if name == "rl.td_target":
            return RL_TARGET_RULE
        if name == "rl.ppo_loss":
            return RL_CLIPPED_RULE
        if name == "rl.polyak_update":
            return RL_POLYAK_RULE
        if name == "rl.policy_evaluation":
            return RL_EVALUATION_RULE
        if name == "rl.value_iteration" or name == "rl.policy_iteration":
            return RL_OPTIMUM_RULE
        if name == "rl.step_env":
            return RL_STEP_RULE
        if name == "rl.predict":
            return RL_PREDICT_RULE
        if name == "rl.observe_transitions":
            return RL_TELL_RULE
        if name == "rl.table_values":
            return RL_TABLE_RULE
        if name == "rl.get_parameters":
            return RL_WEIGHTS_RULE
        if name == "rl.set_parameters":
            return RL_WEIGHTS_SET_RULE
        if name == "rl.observe":
            return RL_OBSERVE_RULE
        if name == "rl.evaluate_policy":
            return RL_EPISODES_RULE
        return -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= RL_RETURNS_RULE and rule <= RL_EPISODES_RULE

    @staticmethod
    def words(name: String) raises -> String:
        """What a refusal adds. Error path only."""
        if not name.startswith("rl."):
            return String("")
        if name == "rl.discounted_returns":
            return String(". Its rule serves gradients with respect to rewards and last_values")
        if name == "rl.gae":
            return String(". Its rule serves gradients with respect to rewards, values and last_values")
        if name == "rl.td_target":
            return String(". Its rule serves gradients with respect to rewards and next_q_values; next_q_online only chooses the action")
        if name == "rl.ppo_loss":
            return String(". Its rule serves gradients of loss with respect to log_prob, old_log_prob and advantages")
        if name == "rl.policy_evaluation":
            return String(". Its rule serves gradients of values with respect to transitions, rewards and policy")
        if name == "rl.value_iteration" or name == "rl.policy_iteration":
            return String(". Its rule serves gradients of values with respect to transitions and rewards; the policy is a choice")
        if name == "rl.step_env":
            return String(". Its rule serves gradients of states, observations and rewards with respect to states and actions; the ends are decisions")
        if name == "rl.predict":
            return String(". Its rule serves gradients with respect to observation, with deterministic=True, of an agent whose actions are numbers")
        if name == "rl.observe_transitions":
            return String(". Its rule serves gradients with respect to rewards, of an agent without planning_steps")
        if name == "rl.table_values":
            return String(". Its rule serves gradients of q_values, values and mean_return with respect to state; the policy and the episodes are whole "
                          + "numbers")
        if name == "rl.observe":
            return String(". Its rule serves gradients with respect to state, observations, actions, rewards and next_observations, of every "
                          + "agent but APG, which learns from its own environment")
        if name == "rl.evaluate_policy":
            return String(". Its rule serves gradients of mean_reward, std_reward and episode_rewards with respect to state, with deterministic=True, of an "
                          + "agent whose actions are numbers")
        if name == "rl.learn" or name == "rl.train" or name == "rl.learn_table":
            return String(". The steps it learns by are drawn, and a sampled discrete action, transition or state has no pathwise derivative. APG learns by "
                          + "the gradient through an environment that can be differentiated; rl.step_env, rl.predict, rl.gae and rl.ppo_loss carry "
                          + "gradients, so a loop of your own does")
        if name.endswith("_vjp"):
            return String(". It is itself a gradient, and a second derivative is not offered")
        return String("")

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule == RL_RETURNS_RULE:
            return _returned(call, r)
        if rule == RL_GAE_RULE:
            return _advantaged(call, r)
        if rule == RL_TARGET_RULE:
            return _targeted(call, r)
        if rule == RL_CLIPPED_RULE:
            return _clipped(call, r)
        if rule == RL_POLYAK_RULE:
            return _followed(call, r)
        if rule == RL_EVALUATION_RULE:
            return _evaluated(call, r, False)
        if rule == RL_OPTIMUM_RULE:
            return _evaluated(call, r, True)
        if rule == RL_STEP_RULE:
            return _stepped(call, r)
        if rule == RL_PREDICT_RULE:
            return _predicted(call, r)
        if rule == RL_TELL_RULE:
            return _told(call, r)
        if rule == RL_TABLE_RULE:
            return _tabled(call, r)
        if rule == RL_WEIGHTS_RULE:
            return _in_state(call, r, String("rl.get_parameters_vjp"), String("grad_parameters"))
        if rule == RL_WEIGHTS_SET_RULE:
            return _placed(call, r)
        if rule == RL_OBSERVE_RULE:
            return _observed(call, r)
        return _judged(call, r)


def rule_rows_rl(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the family's rules to one question of the rule door (module note)."""
    return rule_rows_of[RlRules](operation, ask, made)
