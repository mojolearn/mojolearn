# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""mojolearn.rl behind the C interface: the table "mojolearn.rl.functions.v1" (core/schema/functions/rl.json).

  1 make_env   2 make   3 reset_env   4 step_env   5 its gradient
  6 policy_evaluation   7 its gradient   8 value_iteration   9 policy_iteration   10 the gradient of either
 11 discounted_returns   12 its gradient   13 gae   14 its gradient   15 td_target   16 its gradient   17 ppo_loss   18 its gradient   19 polyak_update
 20 the tables' records (I_KIND)   21 observe_transitions   22 its gradient   23 learn_table   24 table_actions   25 table_values
 26 the agents' records (I_KIND)   27 learn   28 observe   29 train   30 predict   31 its gradient   32 evaluate_policy   33 get_parameters
 34 set_parameters   35 training_statistics   36 the gradient of get_parameters   37 of set_parameters   38 of table_values   39 of observe
 40 of evaluate_policy

THE REQUEST: rl/admit.mojo names every word. The work is float64 on every column; the answers are float32, whole numbers int32 and a record float64. Of a
call that was lent an array on the device they stay there. Python-free; no state; each function of this file once per call."""
from core.d64_words import dlog, dv, dw
from core.device_lent import lent_home
from core.fn_entry_kit import field_i64
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_field, f5_fill, f5_floats, f5_ints, f5_lent, f5_mint, f5_shape_text
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from optimize.word_column import WordColumn
from optimize.word_given import WordAnswers, WordGiven, word_numbers
from rl.admit import (
    A_ENV, A_GRAD, A_GRAD2, A_I0, A_I1, A_I2, A_I3, A_STATE, A_WIDTHS, A_X0, A_X1, A_X2, A_X3, A_X4, I_ACT, I_BASE, I_BATCH, I_CAP, I_CLIP_SCHEDULE,
    I_DELAY, I_DOUBLE, I_DUEL, I_ENT_AUTO, I_FIRST, I_FLAG, I_FREQ, I_GRADS, I_HANDLES, I_KIND, I_KL_GIVEN, I_LIMIT, I_LR_SCHEDULE, I_MAXITER, I_N, I_NA, I_NEPOCHS,
    I_NOISE_GIVEN, I_NORMAL, I_NS, I_NSTEPS, I_OPT, I_PITERS, I_PLAN, I_PRIOR, I_RMS, I_START, I_STEPS, I_TARGET, I_TENT_GIVEN, I_VCLIP_SCHEDULE, N_CLIP, N_ENT, N_EPS0, N_EPS1, N_FRACTION,
    N_GAMMA, N_KL, N_LAMBDA, N_LR, N_MAXNORM, N_PALPHA, N_PBETA, N_PEPS, N_RMS_EPS, N_SIGMA, N_TAU, N_TCLIP, N_TENT, N_TOL, N_TSIGMA, N_VCLIP, N_VF, RL_FN_ADDRESSES, RL_FN_FLOATS,
    RL_FN_INTS, RL_MOST, rl_any_there, rl_count, rl_floats, rl_given, rl_maybe, rl_number, rl_one, rl_required, rl_same, rl_seed, rl_shape, rl_whole,
)
from rl.agent import RlAgent, RlRollout, rl_agent_begun, rl_agent_of, rl_learn_on, rl_learned_length, rl_rounds, rl_told_on, rl_train_on
from rl.agent_ask import (
    RlEpisodesBar, RlTellBar, rl_episodes_bar_on, rl_episodes_on, rl_predict_bar_on, rl_predict_on, rl_told_bar_on, rl_weights_bar_on, rl_weights_on,
    rl_weights_set_bar_on,
)
from rl.asked import rl_asked_reset_on, rl_asked_step_bar_on, rl_asked_step_on
from rl.cells import RlDevice, RlHost
from rl.env import (
    EP_COUNT, RlEnv, RlProgram, RlShape, RlStepBar, RlStepped, rl_asks, rl_env_asked, rl_env_made, rl_env_of, rl_file_of, rl_program_of, rl_reset_on,
    rl_step_bar_on, rl_step_on, rl_step_program,
)
from rl.env_ready import rl_env_ready
from rl.mdp import (
    RlMdp, rl_evaluate_bar_on, rl_evaluate_on, rl_optimum_bar_on, rl_policy_iteration_on, rl_value_iteration_on,
)
from rl.schedule import rl_schedule_numbers
from rl.table import (
    RlTable, RlTold, rl_table_begun, rl_table_best_on, rl_table_learn_on, rl_table_of, rl_table_tell_bar_on, rl_table_tell_on, rl_table_values_bar_on,
    rl_table_values_on,
)
from rl.value import (
    RlSteps, rl_clipped_bar_on, rl_clipped_on, rl_polyak_on, rl_returns_bar_on, rl_returns_on, rl_target_on,
)
from rl.words import (
    AK_A2C, AK_APG, AK_DDPG, AK_DQN, AK_PPO, AK_SAC, AK_TD3, EH_BOUNDED, EH_LIMIT, EH_NA, EH_ND, EH_NO, EH_NS, OP_ADAM, OP_RMSPROP, OP_UNSAID, RH_ACT, RH_AUTO, RH_BASE, RH_BATCH, RH_CAP,
    RH_CLIP, RH_CLIPS, RH_DELAY, RH_DOUBLE, RH_DUEL, RH_ENDED, RH_ENT, RH_EPS0, RH_EPS1, RH_FRACTION, RH_FREQ, RH_GAMMA, RH_GRADS, RH_KIND, RH_KL, RH_LAMBDA,
    RH_LAYERS, RH_LEN, RH_LOSS, RH_LR, RH_LRS, RH_MAXNORM, RH_N, RH_NEPOCHS, RH_NORMAL, RH_NSTEPS, RH_OPT, RH_PALPHA, RH_PBETA, RH_PEPS, RH_PITERS,
    RH_PRIOR, RH_RETURNS, RH_RMS_EPS, RH_ROWS, RH_SIGMA, RH_START, RH_STEPS, RH_TARGET, RH_TAU, RH_TCLIP, RH_TENT, RH_TOLD, RH_TSIGMA, RH_UPDATES, RH_VCLIP, RH_VCLIPS, RH_VF, RH_WIDTHS,
    RL_MOST_LAYERS, RL_SCHEDULE, TH_A, TH_ALPHA, TH_EPS0, TH_EPS1, TH_FRACTION, TH_GAMMA, TH_KIND, TH_LEN, TH_M, TH_N, TH_PLAN, TH_S, TK_Q, TK_SARSA,
    agent_has_critic, agent_off_policy,
)

comptime RL_FN_ABI = "mojolearn.rl.functions.v1"
comptime RL_FN_MAKE_ENV = 1
comptime RL_FN_READY = 2
comptime RL_FN_RESET = 3
comptime RL_FN_STEP = 4
comptime RL_FN_STEP_VJP = 5
comptime RL_FN_EVALUATION = 6
comptime RL_FN_EVALUATION_VJP = 7
comptime RL_FN_VALUE_ITERATION = 8
comptime RL_FN_POLICY_ITERATION = 9
comptime RL_FN_OPTIMUM_VJP = 10
comptime RL_FN_RETURNS = 11
comptime RL_FN_RETURNS_VJP = 12
comptime RL_FN_GAE = 13
comptime RL_FN_GAE_VJP = 14
comptime RL_FN_TARGET = 15
comptime RL_FN_TARGET_VJP = 16
comptime RL_FN_CLIPPED = 17
comptime RL_FN_CLIPPED_VJP = 18
comptime RL_FN_POLYAK = 19
comptime RL_FN_TABLE = 20
comptime RL_FN_TELL = 21
comptime RL_FN_TELL_VJP = 22
comptime RL_FN_TABLE_LEARN = 23
comptime RL_FN_TABLE_ACTIONS = 24
comptime RL_FN_TABLE_VALUES = 25
comptime RL_FN_AGENT = 26
comptime RL_FN_LEARN = 27
comptime RL_FN_OBSERVE = 28
comptime RL_FN_TRAIN = 29
comptime RL_FN_PREDICT = 30
comptime RL_FN_PREDICT_VJP = 31
comptime RL_FN_EPISODES = 32
comptime RL_FN_WEIGHTS = 33
comptime RL_FN_WEIGHTS_SET = 34
comptime RL_FN_STATISTICS = 35
comptime RL_FN_WEIGHTS_VJP = 36
comptime RL_FN_WEIGHTS_SET_VJP = 37
comptime RL_FN_TABLE_VALUES_VJP = 38
comptime RL_FN_OBSERVE_VJP = 39
comptime RL_FN_EPISODES_VJP = 40
comptime RL_FN_OPERATION_COUNT = 41  # one past the highest code
comptime RL_FN_OPERATIONS = "1 make_env -;2 make -;3 reset_env -;4 step_env -;5 step_env_vjp -;6 policy_evaluation -;7 policy_evaluation_vjp -;8 value_iteration -;9 policy_iteration -;10 value_iteration_vjp -;11 discounted_returns -;12 discounted_returns_vjp -;13 gae -;14 gae_vjp -;15 td_target -;16 td_target_vjp -;17 ppo_loss -;18 ppo_loss_vjp -;19 polyak_update -;20 make_table -;21 observe_transitions -;22 observe_transitions_vjp -;23 learn_table -;24 table_actions -;25 table_values -;26 make_agent -;27 learn -;28 observe -;29 train -;30 predict -;31 predict_vjp -;32 evaluate_policy -;33 get_parameters -;34 set_parameters -;35 training_statistics -;36 get_parameters_vjp -;37 set_parameters_vjp -;38 table_values_vjp -;39 observe_vjp -;40 evaluate_policy_vjp -"

comptime _root = "mojolearn.rl."
comptime _MOST_STEPS = 1000000000


def _endless() -> Float64:
    return Float64(1.0) / Float64(0.0)


def _minted(var field: ResultArray, result: Int) raises:
    var fields = List[ResultArray]()
    fields.append(field^)
    f5_mint(fields^, result)


def _record(name: String, numbers: List[Float64], result: Int) raises:
    """A record the host made, as the call's one answer."""
    var field = f5_field(name.copy(), MEMBER_F64, rl_one(len(numbers)), False)
    f5_fill(field, numbers)
    _minted(field^, result)


def _fits(numbers: Int, name: String, where: String) raises:
    if numbers > RL_MOST:
        raise Error("ValueError: " + where + ": " + name + " passes 2147483647 numbers")


# ---------------------------------------------------------------- environments


def _home_numbers(a: F5IntPtr, q: F5IntPtr, k: Int, name: String, where: String) raises -> List[Float64]:
    """The numbers of a small float32 array on the host; none where it was not given."""
    if a[unsafe_offset=k] == 0:
        return List[Float64]()
    var shape = rl_shape(q, k)
    if len(shape) > 1:
        raise Error("ValueError: " + where + ": " + name + " must be a number, or one for each number of an action, got shape " + f5_shape_text(shape))
    return word_numbers(rl_given(a, q, k), 0, f5_count(shape))


def _make_env(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """An environment of the caller's programs: lowered, where every one of them can be, else their files, to be replayed."""
    var where = String(_root) + "Env"
    var n_actions = rl_count(q, I_NA, "n_actions", 0, 1000000, where)
    var limit = rl_count(q, I_LIMIT, "max_episode_steps", 0, _MOST_STEPS, where)
    var low = _home_numbers(a, q, A_X0, "action_low", where)
    var high = _home_numbers(a, q, A_X1, "action_high", where)
    var handles = List[Int]()
    for k in range(EP_COUNT):  # small-loop(the programs)
        handles.append(q[unsafe_offset=I_HANDLES + k])
    if rl_asks(handles):
        var names: List[String] = ["dynamics", "reward", "reset", "termination", "observation"]
        var files = List[RlShape]()
        for k in range(EP_COUNT):  # small-loop(the programs: the first three are needed)
            files.append(rl_file_of(handles[k], names[k], k < 3, where))
        _record(String("env"), rl_env_asked(files, n_actions, low, high, limit, where).numbers, result)
        return
    var dynamics = rl_program_of(q[unsafe_offset=I_HANDLES], String("dynamics"), where)
    var reward = rl_program_of(q[unsafe_offset=I_HANDLES + 1], String("reward"), where)
    var reset = rl_program_of(q[unsafe_offset=I_HANDLES + 2], String("reset"), where)
    var termination = RlProgram()
    if q[unsafe_offset=I_HANDLES + 3] != 0:
        termination = rl_program_of(q[unsafe_offset=I_HANDLES + 3], String("termination"), where)
    var see = RlProgram()
    if q[unsafe_offset=I_HANDLES + 4] != 0:
        see = rl_program_of(q[unsafe_offset=I_HANDLES + 4], String("observation"), where)
    var step = rl_step_program(dynamics, reward, termination, where)
    var env = rl_env_made(step, reset, see, n_actions, low, high, limit, where)
    _record(String("env"), env.numbers, result)


def _env(a: F5IntPtr, q: F5IntPtr, where: String) raises -> RlEnv:
    rl_required(a, A_ENV, "env", where)
    var shape = rl_shape(q, A_ENV)
    return rl_env_of(word_numbers(rl_given(a, q, A_ENV), 0, f5_count(shape)), where)


def _reset[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_root) + "reset_env"
    var env = _env(a, q, where)
    var n = rl_count(q, I_N, "n_envs", 1, 100000000, where)
    _fits(n * (env.whole(EH_NS) + 1 + env.whole(EH_NO)), "the answer", where)
    var answers = WordAnswers(rl_any_there(a, q))
    var states = answers.add("states", [n, env.whole(EH_NS) + 1])
    var seen = answers.add("observations", [n, env.whole(EH_NO)])
    var seed = rl_seed(q, where)
    var episode = rl_count(q, I_FIRST, "episode", 0, _MOST_STEPS, where)
    if env.asked():
        rl_asked_reset_on[C](env, n, seed, episode, states, seen, where)
    else:
        rl_reset_on[C](env, n, seed, episode, states, seen)
    answers.mint(result)


def _rows(a: F5IntPtr, q: F5IntPtr, k: Int, name: String, form: String, where: String) raises -> Int:
    """The first extent of an array that brings a row an environment, a state or a sample."""
    rl_required(a, k, name, where)
    var shape = rl_shape(q, k)
    if len(shape) < 1 or shape[0] < 1:
        raise Error("ValueError: " + where + ": " + name + " must have the shape " + form + ", got " + f5_shape_text(shape))
    return shape[0]


def _action_shape(n: Int, na: Int, nd: Int) -> List[Int]:
    """n actions: numbered ones a number each, others a row each."""
    if nd > 0:
        return rl_one(n)
    return [n, na]


def _step[C: WordColumn](a: F5IntPtr, q: F5IntPtr, pulls: Bool, result: Int) raises:
    var where = String(_root) + ("step_env_vjp" if pulls else "step_env")
    var env = _env(a, q, where)
    var ns = env.whole(EH_NS)
    var no = env.whole(EH_NO)
    var n = _rows(a, q, A_X0, "states", "(n_envs, " + String(ns + 1) + ")", where)
    var states = rl_floats(a, q, A_X0, "states", [n, ns + 1], where)
    var of_actions = _action_shape(n, env.whole(EH_NA), env.whole(EH_ND))
    var actions = rl_floats(a, q, A_X1, "actions", of_actions, where)
    var seed = rl_seed(q, where)
    var step = rl_count(q, I_FIRST, "step", 0, _MOST_STEPS, where)
    var answers = WordAnswers(rl_any_there(a, q))
    if pulls:
        var in_states = rl_maybe(a, q, A_X2, "grad_states", [n, ns + 1], where)
        var in_seen = rl_maybe(a, q, A_X3, "grad_observations", [n, no], where)
        var in_rewards = rl_maybe(a, q, A_X4, "grad_rewards", rl_one(n), where)
        var back = answers.add("grad_states", [n, ns + 1])
        var turned = answers.add("grad_actions", of_actions)
        var g = RlStepBar(in_states, in_seen, in_rewards, back, turned)
        if env.asked():
            rl_asked_step_bar_on[C](env, n, seed, step, states, actions, g, where)
        else:
            rl_step_bar_on[C](env, n, seed, step, states, actions, g)
    else:
        var after = answers.add("states", [n, ns + 1])
        var seen = answers.add("observations", [n, no])
        var rewards = answers.add("rewards", rl_one(n))
        var ended = answers.add("terminated", rl_one(n))
        var late = answers.add("truncated", rl_one(n))
        var to = RlStepped(after, seen, rewards, ended, late)
        if env.asked():
            rl_asked_step_on[C](env, n, seed, step, states, actions, to, where)
        else:
            rl_step_on[C](env, n, seed, step, states, actions, to)
    answers.mint(result)


# ---------------------------------------------------------------- dynamic programming


def _gamma(f: F5FloatPtr, where: String) raises -> Float64:
    return rl_number(f, N_GAMMA, "gamma", 0.0, 1.0, False, where)


def _process(a: F5IntPtr, q: F5IntPtr, gamma: Float64, tol: Float64, most: Int, where: String) raises -> RlMdp:
    """The transitions and the rewards of a decision process."""
    rl_required(a, A_X0, "transitions", where)
    var shape = rl_shape(q, A_X0)
    if len(shape) != 3 or shape[0] < 1 or shape[1] < 1 or shape[2] != shape[0]:
        raise Error("ValueError: " + where + ": transitions must hold the probability of each next state, (n_states, n_actions, n_states), got shape "
                    + f5_shape_text(shape))
    rl_required(a, A_X1, "rewards", where)
    var prices = rl_shape(q, A_X1)
    var each = len(prices) == 3
    var wanted: List[Int] = [shape[0], shape[1]]
    if each:
        wanted.append(shape[2])
    if not rl_same(prices, wanted):
        raise Error("ValueError: " + where + ": rewards must have the shape (n_states, n_actions) or that of transitions, got " + f5_shape_text(prices))
    _fits(4 * (f5_count(shape) + f5_count(prices)), "the process", where)
    var m = RlMdp(shape[0], shape[1], each, gamma, tol, most)
    m.transitions = rl_floats(a, q, A_X0, "transitions", shape, where)
    m.rewards = rl_floats(a, q, A_X1, "rewards", wanted, where)
    return m^


def _swept(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, sweeps: Int, where: String) raises -> RlMdp:
    return _process(a, q, _gamma(f, where), rl_number(f, N_TOL, "tol", 0.0, _endless(), False, where), sweeps, where)


def _evaluation[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, pulls: Bool, result: Int) raises:
    var where = String(_root) + ("policy_evaluation_vjp" if pulls else "policy_evaluation")
    var m = _swept(a, q, f, rl_count(q, I_MAXITER, "max_iter", 1, _MOST_STEPS, where), where)
    var policy = rl_floats(a, q, A_X2, "policy", [m.n, m.na], where)
    var answers = WordAnswers(rl_any_there(a, q))
    if pulls:
        var bar = rl_floats(a, q, A_GRAD, "grad_values", rl_one(m.n), where)
        var in_p = answers.add("grad_transitions", [m.n, m.na, m.n])
        var in_r = answers.add("grad_rewards", rl_shape(q, A_X1))
        rl_evaluate_bar_on[C](m, policy, bar, in_p, in_r, answers.add("grad_policy", [m.n, m.na]), where)
    else:
        var values = answers.add("values", rl_one(m.n))
        var made = rl_evaluate_on[C](m, policy, values, answers.add("q_values", [m.n, m.na]), where)
        answers.put(field_i64("n_iter", made))
    answers.mint(result)


def _optimum[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, turns: Bool, result: Int) raises:
    """value_iteration, or (`turns`) policy_iteration."""
    var where = String(_root) + ("policy_iteration" if turns else "value_iteration")
    var most = rl_count(q, I_MAXITER, "max_iter", 1, _MOST_STEPS, where)
    var m = _swept(a, q, f, rl_count(q, I_NSTEPS, "max_eval_iter", 1, _MOST_STEPS, where) if turns else most, where)
    var answers = WordAnswers(rl_any_there(a, q))
    var values = answers.add("values", rl_one(m.n))
    var q_values = answers.add("q_values", [m.n, m.na])
    var policy = answers.add("policy", rl_one(m.n), MEMBER_I32)
    var made: Int
    if turns:
        made = rl_policy_iteration_on[C](m, most, values, q_values, policy, where)
    else:
        made = rl_value_iteration_on[C](m, values, q_values, policy, where)
    answers.put(field_i64("n_iter", made))
    answers.mint(result)


def _optimum_vjp[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var where = String(_root) + "value_iteration_vjp"
    var m = _swept(a, q, f, rl_count(q, I_MAXITER, "max_iter", 1, _MOST_STEPS, where), where)
    var bar = rl_floats(a, q, A_GRAD, "grad_values", rl_one(m.n), where)
    var answers = WordAnswers(rl_any_there(a, q))
    var in_p = answers.add("grad_transitions", [m.n, m.na, m.n])
    rl_optimum_bar_on[C](m, bar, in_p, answers.add("grad_rewards", rl_shape(q, A_X1)), where)
    answers.mint(result)


# ---------------------------------------------------------------- returns, advantages, targets, losses


def _trajectory(a: F5IntPtr, q: F5IntPtr, k: Int, name: String, where: String) raises -> Tuple[Int, Int]:
    """The steps and the environments of (n_steps,) or (n_steps, n_envs) numbers."""
    rl_required(a, k, name, where)
    var shape = rl_shape(q, k)
    if (len(shape) != 1 and len(shape) != 2) or f5_count(shape) < 1:
        raise Error("ValueError: " + where + ": " + name + " must have the shape (n_steps,) or (n_steps, n_envs), got " + f5_shape_text(shape))
    _fits(8 * f5_count(shape), name, where)
    return (shape[0], shape[1] if len(shape) == 2 else 1)


def _last_shape(shape: List[Int]) -> List[Int]:
    """A number an environment: (n_envs,), or a number alone for (n_steps,)."""
    if len(shape) == 2:
        return rl_one(shape[1])
    return List[Int]()


def _given_last(a: F5IntPtr, q: F5IntPtr, n: Int, where: String) raises -> WordGiven:
    """The values behind the last step: n numbers of any shape (none: 0)."""
    if a[unsafe_offset=A_X3] == 0:
        return WordGiven()
    var shape = rl_shape(q, A_X3)
    if f5_count(shape) != n:
        raise Error("ValueError: " + where + ": last_values must hold a number for each of the " + String(n) + " environments, got shape "
                    + f5_shape_text(shape))
    return rl_floats(a, q, A_X3, "last_values", shape, where)


def _returns[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, plain: Bool, pulls: Bool, result: Int) raises:
    """discounted_returns (`plain`) and gae, and their gradients (`pulls`)."""
    var where = String(_root) + ("discounted_returns" if plain else "gae") + ("_vjp" if pulls else "")
    var told = (A_GRAD2 if plain else A_GRAD) if pulls else A_X0
    var name = String("rewards")
    if pulls:
        name = String("grad_returns") if plain else String("grad_advantages")
    var size = _trajectory(a, q, told, name, where)
    var shape = rl_shape(q, told)
    var g = RlSteps(size[0], size[1], _gamma(f, where), 1.0 if plain else rl_number(f, N_LAMBDA, "gae_lambda", 0.0, 1.0, False, where), plain)
    g.ends = rl_maybe(a, q, A_X2, "dones", shape, where)
    var answers = WordAnswers(rl_any_there(a, q))
    if not pulls:
        g.rewards = rl_floats(a, q, A_X0, "rewards", shape, where)
        g.last = _given_last(a, q, g.n, where)
        if not plain:
            g.values = rl_floats(a, q, A_X1, "values", shape, where)
        var advantages = WordGiven() if plain else answers.add("advantages", shape)
        rl_returns_on[C](g, advantages, answers.add("returns", shape))
    else:
        var of_advantages = WordGiven() if plain else rl_floats(a, q, A_GRAD, "grad_advantages", shape, where)
        var of_returns = rl_maybe(a, q, A_GRAD2, "grad_returns", shape, where)
        var in_rewards = answers.add("grad_rewards", shape)
        var in_values = WordGiven() if plain else answers.add("grad_values", shape)
        rl_returns_bar_on[C](g, of_advantages, of_returns, in_rewards, in_values, answers.add("grad_last_values", _last_shape(shape)))
    answers.mint(result)


def _target[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, pulls: Bool, result: Int) raises:
    var where = String(_root) + ("td_target_vjp" if pulls else "td_target")
    rl_required(a, A_X1, "next_q_values", where)
    var shape = rl_shape(q, A_X1)
    if len(shape) != 2 or shape[0] < 1 or shape[1] < 1:
        raise Error("ValueError: " + where + ": next_q_values must hold a number for each action in each next state, (n, n_actions), got shape "
                    + f5_shape_text(shape))
    var n = shape[0]
    _fits(4 * n * (shape[1] + 2), "next_q_values", where)
    var next_q = rl_floats(a, q, A_X1, "next_q_values", shape, where)
    var ends = rl_maybe(a, q, A_X2, "terminated", rl_one(n), where)
    var online = rl_maybe(a, q, A_X3, "next_q_online", shape, where)
    var gamma = _gamma(f, where)
    var answers = WordAnswers(rl_any_there(a, q))
    if pulls:
        var bar = rl_floats(a, q, A_GRAD, "grad_target", rl_one(n), where)
        rl_target_on[C](n, shape[1], gamma, WordGiven(), next_q, ends, online, bar, WordGiven(), answers.add("gradient", shape))
    else:
        var rewards = rl_floats(a, q, A_X0, "rewards", rl_one(n), where)
        rl_target_on[C](n, shape[1], gamma, rewards, next_q, ends, online, WordGiven(), answers.add("target", rl_one(n)), WordGiven())
    answers.mint(result)


def _clipped[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, pulls: Bool, result: Int) raises:
    var where = String(_root) + ("ppo_loss_vjp" if pulls else "ppo_loss")
    var n = _rows(a, q, A_X0, "log_prob", "(n,)", where)
    _fits(8 * n, "log_prob", where)
    var log_prob = rl_floats(a, q, A_X0, "log_prob", rl_one(n), where)
    var old = rl_floats(a, q, A_X1, "old_log_prob", rl_one(n), where)
    var advantages = rl_floats(a, q, A_X2, "advantages", rl_one(n), where)
    var clip = rl_number(f, N_CLIP, "clip_range", 0.0, _endless(), True, where)
    var answers = WordAnswers(rl_any_there(a, q))
    if pulls:
        rl_required(a, A_GRAD, "grad_loss", where)
        if f5_count(rl_shape(q, A_GRAD)) != 1:
            raise Error("ValueError: " + where + ": grad_loss must be one number, got shape " + f5_shape_text(rl_shape(q, A_GRAD)))
        var bar = rl_floats(a, q, A_GRAD, "grad_loss", rl_shape(q, A_GRAD), where)
        var in_log_prob = answers.add("grad_log_prob", rl_one(n))
        var in_old = answers.add("grad_old_log_prob", rl_one(n))
        rl_clipped_bar_on[C](n, clip, log_prob, old, advantages, bar, in_log_prob, in_old, answers.add("grad_advantages", rl_one(n)))
    else:
        var loss = answers.add("loss", List[Int]())
        var kl = answers.add("approx_kl", List[Int]())
        rl_clipped_on[C](n, clip, log_prob, old, advantages, loss, kl, answers.add("clip_fraction", List[Int]()))
    answers.mint(result)


def _polyak[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var where = String(_root) + "polyak_update"
    rl_required(a, A_X0, "params", where)
    var shape = rl_shape(q, A_X0)
    var n = f5_count(shape)
    _fits(4 * n, "params", where)
    var source = rl_floats(a, q, A_X0, "params", shape, where)
    var target = rl_floats(a, q, A_X1, "target_params", shape, where)
    var answers = WordAnswers(rl_any_there(a, q))
    rl_polyak_on[C](n, rl_number(f, N_TAU, "tau", 0.0, 1.0, False, where), target, source, answers.add("target_params", shape))
    answers.mint(result)


# ---------------------------------------------------------------- tables


def _table_name(kind: Int) -> String:
    var names: List[String] = ["QLearning", "SARSA", "ExpectedSARSA"]
    return names[kind].copy()


def _make_table(q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var kind = q[unsafe_offset=I_KIND]
    var where = String(_root) + _table_name(kind)
    var settings = List[Float64](length=TH_LEN, fill=0.0)
    settings[TH_KIND] = Float64(kind)
    settings[TH_S] = Float64(rl_count(q, I_NS, "n_states", 1, 100000000, where))
    settings[TH_A] = Float64(rl_count(q, I_NA, "n_actions", 1, 1000000, where))
    settings[TH_N] = Float64(rl_count(q, I_N, "n_envs", 1, 1000000, where))
    settings[TH_ALPHA] = rl_number(f, N_LR, "learning_rate", 0.0, 1.0, True, where)
    settings[TH_GAMMA] = _gamma(f, where)
    settings[TH_EPS0] = rl_number(f, N_EPS0, "exploration_initial_eps", 0.0, 1.0, False, where)
    settings[TH_EPS1] = rl_number(f, N_EPS1, "exploration_final_eps", 0.0, 1.0, False, where)
    settings[TH_FRACTION] = rl_number(f, N_FRACTION, "exploration_fraction", 0.0, 1.0, False, where)
    settings[TH_M] = Float64(rl_count(q, I_NSTEPS, "n_steps", 1, 1024, where))
    if kind == TK_Q:
        settings[TH_PLAN] = Float64(rl_count(q, I_PLAN, "planning_steps", 0, 1000000, where))
    _record(String("state"), rl_table_begun(settings^, rl_seed(q, where), where), result)


def _table(a: F5IntPtr, q: F5IntPtr, where: String) raises -> RlTable:
    rl_required(a, A_STATE, "state", where)
    var length = f5_count(rl_shape(q, A_STATE))
    return rl_table_of(word_numbers(rl_given(a, q, A_STATE), 0, min(TH_LEN, length)), length, where)


def _told_rows(a: F5IntPtr, q: F5IntPtr, table: RlTable, where: String) raises -> RlTold:
    var n = _rows(a, q, A_I0, "states", "(n,)", where)
    _fits(16 * n + table.total(), "states", where)
    var g = RlTold(n)
    g.states = rl_whole(a, q, A_I0, "states", rl_one(n), where)
    g.actions = rl_whole(a, q, A_I1, "actions", rl_one(n), where)
    g.rewards = rl_floats(a, q, A_X1, "rewards", rl_one(n), where)
    g.next_states = rl_whole(a, q, A_I2, "next_states", rl_one(n), where)
    g.ends = rl_maybe(a, q, A_X2, "terminated", rl_one(n), where)
    var sarsa = table.whole(TH_KIND) == TK_SARSA
    if sarsa:
        g.next_actions = rl_whole(a, q, A_I3, "next_actions, the actions taken next, which SARSA learns by,", rl_one(n), where)
    elif a[unsafe_offset=A_I3] != 0:
        raise Error("ValueError: " + where + ": next_actions was given, which this agent, " + _table_name(table.whole(TH_KIND)) + ", does not take")
    return g^


def _tell[C: WordColumn](a: F5IntPtr, q: F5IntPtr, pulls: Bool, result: Int) raises:
    var where = String(_root) + ("observe_transitions_vjp" if pulls else "observe_transitions")
    var table = _table(a, q, where)
    var g = _told_rows(a, q, table, where)
    var answers = WordAnswers(rl_any_there(a, q))
    if pulls:
        if table.plans():
            raise Error("NotImplementedError: " + where + ": an agent with planning_steps goes on to teach pairs it draws from its model, which pass the "
                        + "rewards on again: the gradient is offered with planning_steps=0")
        var bar = rl_floats(a, q, A_GRAD, "grad_state", rl_one(table.total()), where)
        rl_table_tell_bar_on[C](table, g, rl_given(a, q, A_STATE), bar, answers.add("gradient", rl_one(g.n)), where)
    else:
        rl_table_tell_on[C](table, g, rl_given(a, q, A_STATE), answers.add("state", rl_one(table.total()), MEMBER_F64), where)
    answers.mint(result)


def _learn_table[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_root) + "learn_table"
    var table = _table(a, q, where)
    var m = _process(a, q, table.numbers[TH_GAMMA], 0.0, 1, where)
    if m.n != table.whole(TH_S) or m.na != table.whole(TH_A):
        raise Error("ValueError: " + where + ": the agent has " + String(table.whole(TH_S)) + " states and " + String(table.whole(TH_A))
                    + " actions, the process " + String(m.n) + " and " + String(m.na))
    var n = table.whole(TH_N)
    var steps = (rl_count(q, I_STEPS, "total_timesteps", 1, _MOST_STEPS, where) + n - 1) // n
    var ends = rl_maybe(a, q, A_X2, "terminal_states", rl_one(m.n), where)
    var firsts = WordGiven()
    var count = 0
    if a[unsafe_offset=A_I0] != 0:
        count = _rows(a, q, A_I0, "initial_states", "(k,)", where)
        firsts = rl_whole(a, q, A_I0, "initial_states", rl_one(count), where)
    var answers = WordAnswers(rl_any_there(a, q))
    rl_table_learn_on[C](table, m, steps, ends, firsts, count, rl_given(a, q, A_STATE), answers.add("state", rl_one(table.total()), MEMBER_F64), where)
    answers.mint(result)


def _table_actions[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_root) + "table_actions"
    var table = _table(a, q, where)
    var n = _rows(a, q, A_I0, "states", "(n,)", where)
    var states = rl_whole(a, q, A_I0, "states", rl_one(n), where)
    var answers = WordAnswers(rl_any_there(a, q))
    rl_table_best_on[C](table, states, n, rl_given(a, q, A_STATE), answers.add("actions", rl_one(n), MEMBER_I32), where)
    answers.mint(result)


def _table_values[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_root) + "table_values"
    var table = _table(a, q, where)
    var n = table.whole(TH_S)
    var answers = WordAnswers(rl_any_there(a, q))
    var q_values = answers.add("q_values", [n, table.whole(TH_A)])
    var values = answers.add("values", rl_one(n))
    var policy = answers.add("policy", rl_one(n), MEMBER_I32)
    var ended = answers.add("episodes", List[Int]())
    rl_table_values_on[C](table, rl_given(a, q, A_STATE), q_values, values, policy, ended, answers.add("mean_return", List[Int]()))
    answers.mint(result)


def _table_values_vjp[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_root) + "table_values_vjp"
    var table = _table(a, q, where)
    var n = table.whole(TH_S)
    var of_q = rl_maybe(a, q, A_GRAD, "grad_q_values", [n, table.whole(TH_A)], where)
    var of_values = rl_maybe(a, q, A_GRAD2, "grad_values", rl_one(n), where)
    var of_mean = _one_number(a, q, A_X0, "grad_mean_return", where)
    var answers = WordAnswers(rl_any_there(a, q))
    rl_table_values_bar_on[C](table, rl_given(a, q, A_STATE), of_q, of_values, of_mean, answers.add("gradient", rl_one(table.total())))
    answers.mint(result)


# ---------------------------------------------------------------- agents


def _one_number(a: F5IntPtr, q: F5IntPtr, k: Int, name: String, where: String) raises -> WordGiven:
    """A gradient in one number, of whatever shape a session holds one in; none where it was not given."""
    if a[unsafe_offset=k] == 0:
        return WordGiven()
    var shape = rl_shape(q, k)
    if f5_count(shape) != 1:
        raise Error("ValueError: " + where + ": " + name + " must be one number, got shape " + f5_shape_text(shape))
    return rl_floats(a, q, k, name, shape, where)


def _agent_name(kind: Int) -> String:
    var names: List[String] = ["DQN", "A2C", "PPO", "DDPG", "TD3", "SAC", "APG"]
    return names[kind].copy()


def _widths(a: F5IntPtr, q: F5IntPtr, kind: Int, where: String) raises -> List[Int]:
    """The hidden layers' widths; where they are not given the published ones of the agent."""
    # (an empty array, a linear policy, has a rank and may have no address)
    if a[unsafe_offset=A_WIDTHS] == 0 and q[unsafe_offset=A_WIDTHS] == 0:
        if kind == AK_SAC:
            return [256, 256]
        if kind == AK_DDPG or kind == AK_TD3:
            return [400, 300]
        return [64, 64]
    var shape = rl_shape(q, A_WIDTHS)
    var count = f5_count(shape)
    if len(shape) != 1 or count > RL_MOST_LAYERS:
        raise Error("ValueError: " + where + ": net_arch must hold the widths of at most 8 hidden layers, got shape " + f5_shape_text(shape))
    if count == 0:
        return List[Int]()
    var given = rl_given(a, q, A_WIDTHS)
    var home = lent_home[DType.int32](given.address, count) if given.there else f5_lent[DType.int32](given.address, count)
    var widths = List[Int]()
    for l in range(count):  # small-loop(the hidden layers)
        if home[l] < 1 or home[l] > 65536:
            raise Error("ValueError: " + where + ": net_arch must hold widths from 1 to 65536, got " + String(home[l]))
        widths.append(Int(home[l]))
    return widths^


def _suited(env: RlEnv, kind: Int, where: String) raises:
    """Whether the agent can act in the environment."""
    var numbered = env.whole(EH_ND) > 0
    if kind == AK_DQN and not numbered:
        raise Error("ValueError: " + where + ": DQN values numbered actions one by one, and this environment's action is numbers: take PPO, A2C, SAC, TD3 or "
                    + "DDPG")
    if (agent_has_critic(kind) or kind == AK_APG) and numbered:
        raise Error("ValueError: " + where + ": " + _agent_name(kind) + " moves an action that is numbers, and this environment's are numbered: take DQN, "
                    + "PPO or A2C")
    if agent_has_critic(kind) and env.whole(EH_BOUNDED) == 0:
        raise Error("ValueError: " + where + ": " + _agent_name(kind) + "'s actions lie between bounds: make the environment with action_low and "
                    + "action_high")


def _rate_into(mut s: List[Float64], q: F5IntPtr, f: F5FloatPtr, handle: Int, number: Int, field: Int, schedule: Int, name: String, where: String) raises:
    """A number above 0 that may follow a schedule object: the number, or the schedule's own."""
    if q[unsafe_offset=handle] == 0:
        s[field] = rl_number(f, number, name, 0.0, _endless(), True, where)
        return
    var made = rl_schedule_numbers(q[unsafe_offset=handle], name, where)
    for k in range(RL_SCHEDULE):  # small-loop(the schedule's numbers)
        s[schedule + k] = made[k]


def _make_agent(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """An agent's record. Each agent's own functions give the words it reads; the others hold the schema's defaults, which nothing reads."""
    var kind = q[unsafe_offset=I_KIND]
    var where = String(_root) + _agent_name(kind)
    var env = _env(a, q, where)
    _suited(env, kind, where)
    var s = List[Float64](length=RH_LEN, fill=0.0)
    s[RH_KIND] = Float64(kind)
    var n = rl_count(q, I_N, "n_envs", 1, 1000000, where)
    s[RH_N] = Float64(n)
    s[RH_ACT] = Float64(q[unsafe_offset=I_ACT])
    var optimizer = q[unsafe_offset=I_OPT]
    s[RH_RMS_EPS] = 1e-5
    if kind == AK_A2C:
        s[RH_RMS_EPS] = rl_number(f, N_RMS_EPS, "rms_prop_eps", 0.0, _endless(), True, where)
        var rms = q[unsafe_offset=I_RMS] != 0
        if optimizer == OP_UNSAID:
            optimizer = OP_RMSPROP if rms else OP_ADAM
        elif not rms and optimizer != OP_ADAM:
            raise Error("ValueError: " + where + ": use_rms_prop=False is Adam, and optimizer names another: give one of the two")
    s[RH_OPT] = Float64(optimizer)
    _rate_into(s, q, f, I_LR_SCHEDULE, N_LR, RH_LR, RH_LRS, "learning_rate", where)
    s[RH_GAMMA] = _gamma(f, where)
    s[RH_BASE] = 1.0
    var widths = _widths(a, q, kind, where)
    s[RH_LAYERS] = Float64(len(widths))
    for l in range(len(widths)):  # small-loop(the hidden layers)
        s[RH_WIDTHS + l] = Float64(widths[l])
    s[RH_BATCH] = 1.0
    s[RH_NEPOCHS] = 1.0
    s[RH_TARGET] = 1.0
    s[RH_DELAY] = 1.0
    if kind == AK_DQN or not agent_off_policy(kind):
        s[RH_MAXNORM] = rl_number(f, N_MAXNORM, "max_grad_norm", 0.0, _endless(), False, where)
    if agent_off_policy(kind):
        s[RH_BATCH] = Float64(rl_count(q, I_BATCH, "batch_size", 1, 16777216, where))
        s[RH_CAP] = Float64(rl_count(q, I_CAP, "buffer_size", 1, RL_MOST, where))
        s[RH_START] = Float64(rl_count(q, I_START, "learning_starts", 0, RL_MOST, where))
        s[RH_FREQ] = Float64(rl_count(q, I_FREQ, "train_freq", 1, 1000000, where))
        s[RH_GRADS] = Float64(rl_count(q, I_GRADS, "gradient_steps", 0, 1000000, where))
        s[RH_TAU] = rl_number(f, N_TAU, "tau", 0.0, 1.0, False, where)
        if s[RH_FREQ] * Float64(n) > s[RH_CAP]:
            raise Error("ValueError: " + where + ": buffer_size must hold the transitions of one walk, train_freq n_envs = "
                        + String(Int(s[RH_FREQ]) * n) + ", got " + String(Int(s[RH_CAP])))
    else:
        var name = String("horizon") if kind == AK_APG else String("n_steps")
        s[RH_NSTEPS] = Float64(rl_count(q, I_NSTEPS, name, 1, 16777216, where))
        _fits(Int(s[RH_NSTEPS]) * n * (env.whole(EH_NO) + env.whole(EH_NA) + 6), "a rollout", where)
    if kind == AK_DQN:
        s[RH_TARGET] = Float64(rl_count(q, I_TARGET, "target_update_interval", 1, RL_MOST, where))
        s[RH_DOUBLE] = Float64(q[unsafe_offset=I_DOUBLE])
        s[RH_DUEL] = Float64(q[unsafe_offset=I_DUEL])
        s[RH_EPS0] = rl_number(f, N_EPS0, "exploration_initial_eps", 0.0, 1.0, False, where)
        s[RH_EPS1] = rl_number(f, N_EPS1, "exploration_final_eps", 0.0, 1.0, False, where)
        s[RH_FRACTION] = rl_number(f, N_FRACTION, "exploration_fraction", 0.0, 1.0, False, where)
        s[RH_NSTEPS] = Float64(rl_count(q, I_NSTEPS, "n_steps", 1, 1024, where))
        if q[unsafe_offset=I_PRIOR] != 0:
            s[RH_PRIOR] = 1.0
            s[RH_PALPHA] = rl_number(f, N_PALPHA, "prioritized_replay_alpha", 0.0, 1.0, False, where)
            s[RH_PBETA] = rl_number(f, N_PBETA, "prioritized_replay_beta0", 0.0, 1.0, False, where)
            s[RH_PEPS] = rl_number(f, N_PEPS, "prioritized_replay_eps", 0.0, _endless(), True, where)
            s[RH_PITERS] = Float64(rl_count(q, I_PITERS, "prioritized_replay_beta_iters", 0, _MOST_STEPS, where))
    elif kind == AK_A2C or kind == AK_PPO:
        s[RH_LAMBDA] = rl_number(f, N_LAMBDA, "gae_lambda", 0.0, 1.0, False, where)
        s[RH_ENT] = rl_number(f, N_ENT, "ent_coef", 0.0, _endless(), False, where)
        s[RH_VF] = rl_number(f, N_VF, "vf_coef", 0.0, _endless(), False, where)
        s[RH_NORMAL] = Float64(q[unsafe_offset=I_NORMAL])
        if kind == AK_PPO:
            _rate_into(s, q, f, I_CLIP_SCHEDULE, N_CLIP, RH_CLIP, RH_CLIPS, "clip_range", where)
            if q[unsafe_offset=I_VCLIP_SCHEDULE] != -1:
                _rate_into(s, q, f, I_VCLIP_SCHEDULE, N_VCLIP, RH_VCLIP, RH_VCLIPS, "clip_range_vf", where)
            if q[unsafe_offset=I_KL_GIVEN] != 0:
                s[RH_KL] = rl_number(f, N_KL, "target_kl", 0.0, _endless(), True, where)
            s[RH_BATCH] = Float64(rl_count(q, I_BATCH, "batch_size", 1, 16777216, where))
            s[RH_NEPOCHS] = Float64(rl_count(q, I_NEPOCHS, "n_epochs", 1, 1000000, where))
        else:
            s[RH_BASE] = Float64(q[unsafe_offset=I_BASE])
    if agent_has_critic(kind):
        if q[unsafe_offset=I_NOISE_GIVEN] != 0:
            s[RH_SIGMA] = rl_number(f, N_SIGMA, "action_noise", 0.0, _endless(), False, where)
        if kind == AK_TD3:
            s[RH_DELAY] = Float64(rl_count(q, I_DELAY, "policy_delay", 1, 1000000, where))
            s[RH_TSIGMA] = rl_number(f, N_TSIGMA, "target_policy_noise", 0.0, _endless(), False, where)
            s[RH_TCLIP] = rl_number(f, N_TCLIP, "target_noise_clip", 0.0, _endless(), False, where)
    if kind == AK_SAC:
        s[RH_TARGET] = Float64(rl_count(q, I_TARGET, "target_update_interval", 1, 1000000, where))
        s[RH_AUTO] = Float64(q[unsafe_offset=I_ENT_AUTO])
        # (kept as its logarithm, which is what is learned; a learned one begins at 1)
        if s[RH_AUTO] == 0.0:
            s[RH_ENT] = dv(dlog(dw(rl_number(f, N_ENT, "ent_coef", 0.0, _endless(), True, where))))
        s[RH_TENT] = -Float64(env.whole(EH_NA))
        if q[unsafe_offset=I_TENT_GIVEN] != 0:
            var wanted = f[unsafe_offset=N_TENT]
            if wanted - wanted != 0.0:
                raise Error("ValueError: " + where + ": target_entropy must be a finite number, got " + String(wanted))
            s[RH_TENT] = wanted
    _record(String("state"), rl_agent_begun(s^, rl_seed(q, where), env^, where), result)


def _agent(a: F5IntPtr, q: F5IntPtr, where: String) raises -> RlAgent:
    rl_required(a, A_STATE, "state", where)
    return rl_agent_of(rl_given(a, q, A_STATE), f5_count(rl_shape(q, A_STATE)), where)


def _learn[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_root) + "learn"
    var agent = _agent(a, q, where)
    var steps = rl_count(q, I_STEPS, "total_timesteps", 1, _MOST_STEPS, where)
    var length = agent.total(0)
    if agent_off_policy(agent.kind()):
        length = rl_learned_length(agent, rl_rounds(agent, steps) * agent.whole(RH_FREQ) * agent.whole(RH_N))
    _fits(length, "the agent's record", where)
    var answers = WordAnswers(rl_any_there(a, q))
    rl_learn_on[C](agent^, rl_given(a, q, A_STATE), steps, length, answers.add("state", rl_one(length), MEMBER_F64), where)
    answers.mint(result)


def _observe[C: WordColumn](a: F5IntPtr, q: F5IntPtr, pulls: Bool, result: Int) raises:
    var where = String(_root) + ("observe_vjp" if pulls else "observe")
    var agent = _agent(a, q, where)
    var kind = agent.kind()
    if kind == AK_APG:
        raise Error("NotImplementedError: " + where + ": APG learns through the programs of its environment, which transitions from elsewhere do not hold: "
                    + "take PPO or SAC for an environment that is no program")
    var ring = agent_off_policy(kind)
    if pulls and not ring:
        raise Error("NotImplementedError: " + where + ": " + _agent_name(kind) + " makes its updates of the rollout it is told, and the gradient through an "
                    + "optimizer's steps is not offered: it is for the agents that keep their transitions, DQN, DDPG, TD3 and SAC")
    var no = agent.env.whole(EH_NO)
    var nd = agent.env.whole(EH_ND)
    rl_required(a, A_X0, "observations", where)
    var shape = rl_shape(q, A_X0)
    var rollout = len(shape) == 3
    if (ring and len(shape) != 2) or (not ring and not rollout) or f5_count(shape) < 1 or shape[len(shape) - 1] != no:
        raise Error("ValueError: " + where + ": observations must have the shape " + ("(n, " if ring else "(n_steps, n_envs, ") + String(no) + "), got "
                    + f5_shape_text(shape))
    var steps = 1 if ring else shape[0]
    var n = shape[0] if ring else shape[1]
    var each = rl_one(n)
    if not ring:
        each = [steps, n]
    var of_actions = each.copy()
    if nd == 0:
        of_actions.append(agent.env.whole(EH_NA))
    _fits(steps * n * agent.row(), "a rollout", where)
    var g = RlRollout(steps, n)
    g.seen = rl_floats(a, q, A_X0, "observations", shape, where)
    g.actions = rl_floats(a, q, A_X1, "actions", of_actions, where)
    g.rewards = rl_floats(a, q, A_X2, "rewards", each, where)
    g.ends = rl_maybe(a, q, A_X3, "terminated", each, where)
    g.next_seen = rl_floats(a, q, A_X4, "next_observations", [n, no], where)
    if kind == AK_DQN and agent.whole(RH_NSTEPS) > 1 and n % agent.whole(RH_N) != 0:
        raise Error("ValueError: " + where + ": the targets of this agent sum the rewards of " + String(agent.whole(RH_NSTEPS)) + " steps that follow each "
                    + "other, so it is told whole steps of its n_envs = " + String(agent.whole(RH_N)) + " environments, one step behind another: got "
                    + String(n) + " transitions")
    if ring and n > agent.whole(RH_CAP):
        raise Error("ValueError: " + where + ": " + String(n) + " transitions are more than buffer_size, " + String(agent.whole(RH_CAP)))
    var length = rl_learned_length(agent, n) if ring else agent.total(0)
    _fits(length, "the agent's record", where)
    var answers = WordAnswers(rl_any_there(a, q))
    if pulls:
        var bar = rl_floats(a, q, A_GRAD, "grad_state", rl_one(length), where)
        var in_state = answers.add("grad_state", rl_one(agent.total(agent.whole(RH_ROWS))))
        var in_seen = answers.add("grad_observations", [n, no])
        var in_actions = answers.add("grad_actions", of_actions)
        var in_rewards = answers.add("grad_rewards", each)
        var back = RlTellBar(in_state, in_seen, in_actions, in_rewards, answers.add("grad_next_observations", [n, no]))
        rl_told_bar_on[C](agent^, n, bar, length, back, where)
    else:
        rl_told_on[C](agent^, rl_given(a, q, A_STATE), g, length, answers.add("state", rl_one(length), MEMBER_F64), where)
    answers.mint(result)


def _train[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_root) + "train"
    var agent = _agent(a, q, where)
    if not agent_off_policy(agent.kind()):
        raise Error("ValueError: " + where + ": " + _agent_name(agent.kind()) + " keeps no transitions: it is trained by learn, or by observe with a rollout")
    if agent.whole(RH_TOLD) < 1:
        raise Error("ValueError: " + where + ": the agent holds no transition yet: observe some, or learn")
    var length = agent.total(agent.whole(RH_ROWS))
    var answers = WordAnswers(rl_any_there(a, q))
    rl_train_on[C](agent^, rl_given(a, q, A_STATE), rl_count(q, I_GRADS, "gradient_steps", 1, 1000000, where), length,
                   answers.add("state", rl_one(length), MEMBER_F64), where)
    answers.mint(result)


def _predict[C: WordColumn](a: F5IntPtr, q: F5IntPtr, pulls: Bool, result: Int) raises:
    var where = String(_root) + ("predict_vjp" if pulls else "predict")
    var agent = _agent(a, q, where)
    var no = agent.env.whole(EH_NO)
    var nd = agent.env.whole(EH_ND)
    var n = _rows(a, q, A_X0, "observation", "(n, " + String(no) + ")", where)
    _fits(4 * n * (no + agent.env.whole(EH_NA)), "observation", where)
    var seen = rl_floats(a, q, A_X0, "observation", [n, no], where)
    var of_actions = _action_shape(n, agent.env.whole(EH_NA), nd)
    var answers = WordAnswers(rl_any_there(a, q))
    if pulls:
        if nd > 0:
            raise Error("NotImplementedError: " + where + ": this agent's actions are numbered, and a number steps from one action to another and has no "
                        + "slope between")
        var bar = rl_floats(a, q, A_GRAD, "grad_actions", of_actions, where)
        rl_predict_bar_on[C](agent^, rl_given(a, q, A_STATE), seen, n, bar, answers.add("gradient", [n, no]), where)
    else:
        rl_predict_on[C](agent^, rl_given(a, q, A_STATE), seen, n, q[unsafe_offset=I_FLAG] != 0, rl_count(q, I_FIRST, "first_draw", 0, _MOST_STEPS, where),
                         answers.add("actions", of_actions), where)
    answers.mint(result)


def _episodes[C: WordColumn](a: F5IntPtr, q: F5IntPtr, pulls: Bool, result: Int) raises:
    var where = String(_root) + ("evaluate_policy_vjp" if pulls else "evaluate_policy")
    var agent = _agent(a, q, where)
    var n = rl_count(q, I_N, "n_eval_episodes", 1, 10000000, where)
    var most = rl_count(q, I_LIMIT, "max_episode_steps", 0, 16777216, where)
    var own = agent.env.whole(EH_LIMIT)
    if most == 0:
        most = own
    if most == 0:
        raise Error("ValueError: " + where + ": this environment has no time limit, so an episode may never end: give max_episode_steps")
    var answers = WordAnswers(rl_any_there(a, q))
    if pulls:
        if agent.env.whole(EH_ND) > 0:
            raise Error("NotImplementedError: " + where + ": this agent's actions are numbered, and a number steps from one action to another and has no "
                        + "slope between, so the returns do not move with the learned numbers between its steps")
        _fits(n * most * (agent.words() + agent.env.whole(EH_NS) + agent.env.whole(EH_NA) + 2), "every step of the episodes", where)
        var of_mean = _one_number(a, q, A_GRAD, "grad_mean_reward", where)
        var of_deviation = _one_number(a, q, A_GRAD2, "grad_std_reward", where)
        var of_returns = rl_maybe(a, q, A_X0, "grad_episode_rewards", rl_one(n), where)
        var length = agent.total(agent.whole(RH_ROWS))
        var g = RlEpisodesBar(of_mean, of_deviation, of_returns, answers.add("gradient", rl_one(length)))
        rl_episodes_bar_on[C](agent^, rl_given(a, q, A_STATE), length, n, most, g, where)
        answers.mint(result)
        return
    var mean = answers.add("mean_reward", List[Int]())
    var deviation = answers.add("std_reward", List[Int]())
    var returns = answers.add("episode_rewards", rl_one(n))
    rl_episodes_on[C](agent^, rl_given(a, q, A_STATE), n, most, q[unsafe_offset=I_FLAG] != 0, mean, deviation, returns,
                      answers.add("episode_lengths", rl_one(n)), where)
    answers.mint(result)


def _weights[C: WordColumn](a: F5IntPtr, q: F5IntPtr, sets: Bool, result: Int) raises:
    var where = String(_root) + ("set_parameters" if sets else "get_parameters")
    var agent = _agent(a, q, where)
    var count = agent.weights()
    var length = agent.total(agent.whole(RH_ROWS))
    var given = WordGiven()
    var answers = WordAnswers(rl_any_there(a, q))
    if sets:
        rl_required(a, A_ENV, "parameters", where)
        var shape = rl_shape(q, A_ENV)
        if not rl_same(shape, rl_one(count)):
            raise Error("ValueError: " + where + ": parameters must have the shape " + f5_shape_text(rl_one(count)) + ", that of get_parameters, got "
                        + f5_shape_text(shape))
        given = rl_given(a, q, A_ENV)
    var to = answers.add("state", rl_one(length), MEMBER_F64) if sets else answers.add("parameters", rl_one(count), MEMBER_F64)
    rl_weights_on[C](agent^, rl_given(a, q, A_STATE), given, length, to, where)
    answers.mint(result)


def _weights_vjp[C: WordColumn](a: F5IntPtr, q: F5IntPtr, sets: Bool, result: Int) raises:
    """Of get_parameters, or (`sets`) of set_parameters. The record says where its numbers stand; its own are not read."""
    var where = String(_root) + ("set_parameters_vjp" if sets else "get_parameters_vjp")
    var agent = _agent(a, q, where)
    var count = agent.weights()
    var length = agent.total(agent.whole(RH_ROWS))
    var answers = WordAnswers(rl_any_there(a, q))
    if sets:
        var bar = rl_floats(a, q, A_GRAD, "grad_state", rl_one(length), where)
        var in_state = answers.add("grad_state", rl_one(length))
        rl_weights_set_bar_on[C](agent, bar, length, in_state, answers.add("grad_parameters", rl_one(count)))
    else:
        var bar = rl_floats(a, q, A_GRAD, "grad_parameters", rl_one(count), where)
        rl_weights_bar_on[C](agent, bar, length, answers.add("gradient", rl_one(length)))
    answers.mint(result)


def _line(name: String, value: Float64) raises -> ResultArray:
    var field = f5_field(name.copy(), MEMBER_F32, List[Int](), False)
    f5_fill(field, List[Float32](length=1, fill=Float32(value)))
    return field^


def _statistics(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """The settings' own numbers, which every call that reads a record has on the host."""
    var where = String(_root) + "training_statistics"
    var agent = _agent(a, q, where)
    var ended = agent.numbers[RH_ENDED]
    var fields = List[ResultArray]()
    fields.append(field_i64("timesteps", agent.whole(RH_STEPS) * agent.whole(RH_N)))
    fields.append(field_i64("updates", agent.whole(RH_UPDATES)))
    fields.append(field_i64("episodes", Int(ended)))
    fields.append(_line("mean_return", agent.numbers[RH_RETURNS] / ended if ended > 0.0 else 0.0))
    fields.append(_line("loss", agent.numbers[RH_LOSS]))
    f5_mint(fields^, result)


# ---------------------------------------------------------------- the entry


def _run[C: WordColumn](operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    if operation == RL_FN_MAKE_ENV:
        _make_env(a, q, result)
    elif operation == RL_FN_READY:
        var where = String(_root) + "make"
        var env = rl_env_ready(q[unsafe_offset=I_KIND], rl_count(q, I_LIMIT, "max_episode_steps", 0, _MOST_STEPS, where), where)
        _record(String("env"), env.numbers, result)
    elif operation == RL_FN_RESET:
        _reset[C](a, q, result)
    elif operation == RL_FN_STEP or operation == RL_FN_STEP_VJP:
        _step[C](a, q, operation == RL_FN_STEP_VJP, result)
    elif operation == RL_FN_EVALUATION or operation == RL_FN_EVALUATION_VJP:
        _evaluation[C](a, q, f, operation == RL_FN_EVALUATION_VJP, result)
    elif operation == RL_FN_VALUE_ITERATION or operation == RL_FN_POLICY_ITERATION:
        _optimum[C](a, q, f, operation == RL_FN_POLICY_ITERATION, result)
    elif operation == RL_FN_OPTIMUM_VJP:
        _optimum_vjp[C](a, q, f, result)
    elif operation == RL_FN_RETURNS or operation == RL_FN_RETURNS_VJP:
        _returns[C](a, q, f, True, operation == RL_FN_RETURNS_VJP, result)
    elif operation == RL_FN_GAE or operation == RL_FN_GAE_VJP:
        _returns[C](a, q, f, False, operation == RL_FN_GAE_VJP, result)
    elif operation == RL_FN_TARGET or operation == RL_FN_TARGET_VJP:
        _target[C](a, q, f, operation == RL_FN_TARGET_VJP, result)
    elif operation == RL_FN_CLIPPED or operation == RL_FN_CLIPPED_VJP:
        _clipped[C](a, q, f, operation == RL_FN_CLIPPED_VJP, result)
    elif operation == RL_FN_POLYAK:
        _polyak[C](a, q, f, result)
    elif operation == RL_FN_TABLE:
        _make_table(q, f, result)
    elif operation == RL_FN_TELL or operation == RL_FN_TELL_VJP:
        _tell[C](a, q, operation == RL_FN_TELL_VJP, result)
    elif operation == RL_FN_TABLE_LEARN:
        _learn_table[C](a, q, result)
    elif operation == RL_FN_TABLE_ACTIONS:
        _table_actions[C](a, q, result)
    elif operation == RL_FN_TABLE_VALUES:
        _table_values[C](a, q, result)
    elif operation == RL_FN_AGENT:
        _make_agent(a, q, f, result)
    elif operation == RL_FN_LEARN:
        _learn[C](a, q, result)
    elif operation == RL_FN_OBSERVE or operation == RL_FN_OBSERVE_VJP:
        _observe[C](a, q, operation == RL_FN_OBSERVE_VJP, result)
    elif operation == RL_FN_TRAIN:
        _train[C](a, q, result)
    elif operation == RL_FN_PREDICT or operation == RL_FN_PREDICT_VJP:
        _predict[C](a, q, operation == RL_FN_PREDICT_VJP, result)
    elif operation == RL_FN_EPISODES or operation == RL_FN_EPISODES_VJP:
        _episodes[C](a, q, operation == RL_FN_EPISODES_VJP, result)
    elif operation == RL_FN_WEIGHTS_VJP or operation == RL_FN_WEIGHTS_SET_VJP:
        _weights_vjp[C](a, q, operation == RL_FN_WEIGHTS_SET_VJP, result)
    elif operation == RL_FN_TABLE_VALUES_VJP:
        _table_values_vjp[C](a, q, result)
    elif operation == RL_FN_WEIGHTS or operation == RL_FN_WEIGHTS_SET:
        _weights[C](a, q, operation == RL_FN_WEIGHTS_SET, result)
    elif operation == RL_FN_STATISTICS:
        _statistics(a, q, result)
    else:
        raise Error("RuntimeError: mojolearn rl entry: unknown operation " + String(operation))


def rl_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                   sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.rl.functions.v1" (module note)."""
    try:
        if na != RL_FN_ADDRESSES or np != RL_FN_INTS or nf != RL_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn rl entry: the request layout differs")
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _run[RlHost](operation, f5_ints(aa), f5_ints(pp), f5_floats(ff), result)
        else:
            _run[RlDevice](operation, f5_ints(aa), f5_ints(pp), f5_floats(ff), result)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
