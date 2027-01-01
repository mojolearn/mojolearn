# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""mojolearn.bandits behind the C interface: the table "mojolearn.bandits.functions.v1" (core/schema/functions/bandits.json).

  1 the policies' records (I_KIND)   2 suggest   3 observe   4 arm_scores   5 arm_probabilities   6 arm_statistics   7 best
  8 estimate_policy_value   9 its gradient   10 cumulative_regret   11 its gradient   12 arm_scores_vjp   13 arm_probabilities_vjp
 14 choose_arms   15 its gradient   16 observe_vjp   17 suggest_vjp

THE REQUEST: bandits/admit.mojo names every word. The work is float64 on every column; the answers are float32, arms int32 and a record float64. Of a
call that was lent an array on the device they stay there. Python-free; no state; each function of this file once per call."""
from core.fn_entry_kit import field_i64
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_field, f5_fill, f5_floats, f5_ints, f5_mint, f5_shape_text
from core.d64_words import dto_f32, dto_int
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from optimize.word_given import WordAnswers, WordGiven
from bandits.admit import (
    A_ADVICE, A_AFTER, A_ALONG, A_ARMS, I_ALONG_OF, bd_along_given, A_CHANCES, A_GRAD, A_MODEL, A_REWARDS, A_STATE, A_TABLE, A_X, A_Z, BD_FN_ADDRESSES, BD_FN_FLOATS, BD_FN_INTS, BD_MOST,
    I_BASELINE, I_CLIP_GIVEN, I_D, I_ESTIMATOR, I_ETA_GIVEN, I_EXPERTS, I_K, I_KIND, I_MAXITER, I_PENDING, I_POLICY, I_ROUNDS, I_S, I_VARIANT, I_WRT,
    N_CLIP, N_FIRST, N_SECOND, N_THIRD, bd_after, bd_any_there, bd_count, bd_floats, bd_given, bd_required, bd_seed, bd_shape,
)
from bandits.along import AL_CHANCES, AL_LEARN, AL_SCORES, BdAsked, bd_along_on, bd_along_taken_on
from bandits.cells import BdDevice, BdHost
from bandits.decide import (
    BdRounds, BdTable, bd_choose_bar_on, bd_choose_on, bd_probabilities_bar_on, bd_probabilities_on, bd_scored_bar_on, bd_scored_on, bd_suggest_on,
    bd_thompson_on,
)
from bandits.learn import bd_learn_on
from bandits.pull import bd_learn_bar_on, bd_scored_state_bar_on, bd_thompson_bar_on
from bandits.record import BdHead, bd_begun, bd_head_of
from bandits.value import BdLogged, bd_regret_on, bd_value_bar_on, bd_value_on
from bandits.words import (
    BC_MEANS, BC_TOP, BH_P0, BH_P1, BH_P2, BH_P3, BK_BETA, BK_EXP3, BK_EXP3_IX, BK_EXP4, BK_EXP4_IX, BK_GRADIENT, BK_NORMAL, BK_SOFTMAX,
    F_LEN, OPE_DM, OPE_DR, WRT_ADVICE, WRT_ARM_FEATURES, WRT_CONTEXTS, WRT_PROPENSITIES, WRT_STATE, bd_explores, bd_has_experts, bd_is_linear, bd_is_logistic, bd_is_sampled, bd_is_weighed,
)

comptime BD_FN_ABI = "mojolearn.bandits.functions.v1"
comptime BD_FN_MAKE = 1
comptime BD_FN_SUGGEST = 2
comptime BD_FN_OBSERVE = 3
comptime BD_FN_SCORES = 4
comptime BD_FN_PROBABILITIES = 5
comptime BD_FN_STATISTICS = 6
comptime BD_FN_BEST = 7
comptime BD_FN_VALUE = 8
comptime BD_FN_VALUE_VJP = 9
comptime BD_FN_REGRET = 10
comptime BD_FN_REGRET_VJP = 11
comptime BD_FN_SCORES_VJP = 12
comptime BD_FN_PROBABILITIES_VJP = 13
comptime BD_FN_CHOOSE = 14
comptime BD_FN_CHOOSE_VJP = 15
comptime BD_FN_OBSERVE_VJP = 16
comptime BD_FN_SUGGEST_VJP = 17
comptime BD_FN_OPERATION_COUNT = 18  # one past the highest code
comptime BD_FN_OPERATIONS = "1 make_policy -;2 suggest -;3 observe -;4 arm_scores -;5 arm_probabilities -;6 arm_statistics -;7 best -;8 estimate_policy_value -;9 estimate_policy_value_vjp -;10 cumulative_regret -;11 cumulative_regret_vjp -;12 arm_scores_vjp -;13 arm_probabilities_vjp -;14 choose_arms -;15 choose_arms_vjp -;16 observe_vjp -;17 suggest_vjp -"

comptime _where_root = "mojolearn.bandits."
comptime _MOST_ARMS = 1000000
comptime _MOST_JUDGED = 256  # of a Thompson sampler's probabilities: about 144 K^2 normal probabilities an arm


def _line(name: String, values: List[Float32], shape: List[Int]) raises -> ResultArray:
    var field = f5_field(name, MEMBER_F32, shape, False)
    f5_fill(field, values)
    return field^


def _one(count: Int) -> List[Int]:
    return List[Int](length=1, fill=count)


# ---------------------------------------------------------------- the policies


def _policy_name(kind: Int) -> String:
    var names: List[String] = ["EpsilonGreedy", "UCB", "UCB", "UCB", "BernoulliTS", "GaussianTS", "SoftmaxExplorer", "EXP3", "EXP3", "EXP4",
                               "EXP4", "GradientBandit", "LinUCB", "LinTS", "LinGreedy", "LogisticUCB", "LogisticTS"]
    return names[kind].copy()


def _number(f: F5FloatPtr, place: Int, name: String, least: Float64, most: Float64, open: Bool, where: String) raises -> Float64:
    """A setting from `least` to `most` (infinity: no bound), above it where `open`."""
    var v = f[unsafe_offset=place]
    var fine = v - v == 0.0 and v >= least and v <= most and not (open and v == least)
    if not fine:
        var told = String(" above ") if open else String(" of at least ")
        raise Error("ValueError: " + where + ": " + name + " must be a finite number" + told + String(least)
                    + (" and at most " + String(most) if most - most == 0.0 else String("")) + ", got " + String(v))
    return v


def _make(q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var kind = q[unsafe_offset=I_KIND] + q[unsafe_offset=I_VARIANT]
    var where = String(_where_root) + _policy_name(kind)
    var endless = Float64(1.0) / Float64(0.0)
    var k = bd_count(q, I_K, "n_arms", 1, _MOST_ARMS, where)
    var d = 0
    var s = 0
    var m = k
    if bd_is_linear(kind):
        m = 0
        d = bd_count(q, I_D, "n_features", 0, 65536, where)
        if not bd_is_logistic(kind):
            s = bd_count(q, I_S, "n_arm_features", 0, 65536, where)
        if d + s < 1:
            raise Error("ValueError: " + where + ": n_features must be at least 1" + ("" if bd_is_logistic(kind) else ", or n_arm_features"))
    elif bd_has_experts(kind):
        m = bd_count(q, I_EXPERTS, "n_experts", 1, _MOST_ARMS, where)
    var head = BdHead(kind, k, d, s, m)
    head.set_seed(bd_seed(q, where))
    var first: Float64
    var second = Float64(0.0)
    var third = Float64(1.0)
    if bd_explores(kind):
        first = _number(f, N_FIRST, "epsilon", 0.0, 1.0, False, where)
        third = _number(f, N_THIRD, "decay", 0.0, 1.0, True, where)
    elif kind == BK_BETA:
        first = _number(f, N_FIRST, "prior_a", 0.0, endless, True, where)
        second = _number(f, N_SECOND, "prior_b", 0.0, endless, True, where)
    elif kind == BK_NORMAL:
        first = f[unsafe_offset=N_FIRST]
        if first - first != 0.0:
            raise Error("ValueError: " + where + ": prior_mean must be a finite number, got " + String(first))
        second = _number(f, N_SECOND, "prior_variance", 0.0, endless, True, where)
        third = _number(f, N_THIRD, "noise_variance", 0.0, endless, True, where)
    elif kind == BK_SOFTMAX:
        first = _number(f, N_FIRST, "tau", 0.0, endless, True, where)
    elif kind == BK_EXP3 or kind == BK_EXP3_IX or kind == BK_EXP4 or kind == BK_EXP4_IX:
        first = _number(f, N_FIRST, "gamma", 0.0, 1.0, True, where)
        var implicit = kind == BK_EXP3_IX or kind == BK_EXP4_IX
        # (the papers' own: gamma / K beside an even share gamma, and gamma half of eta where the share is implicit)
        second = 2.0 * first if implicit else first / Float64(k)
        if q[unsafe_offset=I_ETA_GIVEN] != 0:
            second = _number(f, N_SECOND, "eta", 0.0, endless, True, where)
    elif kind == BK_GRADIENT:
        first = _number(f, N_FIRST, "alpha", 0.0, endless, True, where)
        second = 1.0 if q[unsafe_offset=I_BASELINE] != 0 else 0.0
    else:
        first = _number(f, N_FIRST, "alpha", 0.0, endless, False, where)
    if bd_is_linear(kind):
        second = _number(f, N_SECOND, "l2_lambda", 0.0, endless, True, where)
    if bd_is_logistic(kind):
        head.numbers[BH_P3] = Float64(bd_count(q, I_MAXITER, "max_iter", 1, 10000, where))
    head.numbers[BH_P0] = first
    head.numbers[BH_P1] = second
    head.numbers[BH_P2] = third
    var numbers = bd_begun(head, where)
    var field = f5_field(String("state"), MEMBER_F64, _one(len(numbers)), False)
    f5_fill(field, numbers)
    var fields = List[ResultArray]()
    fields.append(field^)
    f5_mint(fields^, result)


# ---------------------------------------------------------------- the rounds of a call


def _rows_of(a: F5IntPtr, q: F5IntPtr, k: Int, name: String, form: String, where: String) raises -> Int:
    """The first extent of an array that brings a row a round."""
    bd_required(a, k, name, where)
    var shape = bd_shape(q, k)
    if len(shape) < 1 or shape[0] < 1:
        raise Error("ValueError: " + where + ": " + name + " must bring its numbers of each round, " + form + ", got shape " + f5_shape_text(shape))
    return shape[0]


def _unused(a: F5IntPtr, k: Int, name: String, head: BdHead, where: String) raises:
    if a[unsafe_offset=k] != 0:
        raise Error("ValueError: " + where + ": " + name + " was given, which this policy, " + _policy_name(head.kind()) + ", does not take")


def _rounds(a: F5IntPtr, q: F5IntPtr, n_given: Int, where: String) raises -> BdRounds:
    """The record and what its policy is shown of each round. `n_given`: the rounds by another argument, -1 where it says none."""
    return _rounds_of(bd_head_of(a, q, where), a, q, n_given, where)


def _rounds_of(var head: BdHead, a: F5IntPtr, q: F5IntPtr, n_given: Int, where: String) raises -> BdRounds:
    """The same where the record's settings have been read."""
    var p = head.places()
    var kind = head.kind()
    var n = -1
    if p.d > 0:
        n = _rows_of(a, q, A_X, "contexts", "(n, " + String(p.d) + ")", where)
    else:
        _unused(a, A_X, "contexts", head, where)
    if p.s > 0:
        var rows = _rows_of(a, q, A_Z, "arm_features", "(n, " + String(p.k) + ", " + String(p.s) + ")", where)
        n = rows if n < 0 else n
    else:
        _unused(a, A_Z, "arm_features", head, where)
    if bd_has_experts(kind):
        n = _rows_of(a, q, A_ADVICE, "advice", "(n, " + String(p.m) + ", " + String(p.k) + ")", where)
    else:
        _unused(a, A_ADVICE, "advice", head, where)
    if n < 0:
        n = n_given if n_given >= 0 else 1
    elif n_given >= 0 and n_given != n:
        raise Error("ValueError: " + where + ": " + String(n_given) + " rounds are asked for or told of, and the arrays bring " + String(n))
    if n < 1 or n > BD_MOST // max(p.k * max(p.s, max(p.m, 1)), max(p.d, 1)):
        raise Error("ValueError: " + where + ": the rounds must be at least 1, and their numbers at most 2147483647, got " + String(n) + " rounds")
    var pending = bd_count(q, I_PENDING, "pending", 0, BD_MOST, where)
    var rounds = BdRounds(head^, n, pending, bd_given(a, q, A_STATE))
    if p.d > 0:
        rounds.x = bd_floats(a, q, A_X, "contexts", [n, p.d], where)
    if p.s > 0:
        rounds.z = bd_floats(a, q, A_Z, "arm_features", [n, p.k, p.s], where)
    if bd_has_experts(kind):
        rounds.advice = bd_floats(a, q, A_ADVICE, "advice", [n, p.m, p.k], where)
    return rounds^


def _asked(q: F5IntPtr, where: String) raises -> Int:
    """n_rounds, -1 for None."""
    if q[unsafe_offset=I_ROUNDS] == -1:
        return -1
    return bd_count(q, I_ROUNDS, "n_rounds", 1, BD_MOST, where)


def _suggest[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_where_root) + "suggest"
    var rounds = _rounds(a, q, _asked(q, where), where)
    if a[unsafe_offset=A_ALONG] != 0:
        if not bd_is_weighed(rounds.head.kind()):
            raise _stepping(rounds.head, where)
        var n = rounds.n
        var asked = BdAsked(AL_CHANCES, -1, rounds^, WordGiven())
        var direction = _direction(a, q, asked, where)
        var made = WordAnswers(bd_any_there(a, q))
        var taken = made.add("arms", _one(n), MEMBER_I32)
        bd_along_taken_on[C](asked, q[unsafe_offset=I_ALONG_OF], direction, taken, made.add("propensities", _one(n)), where)
        made.mint(result)
        return
    var answers = WordAnswers(bd_any_there(a, q))
    var arms = answers.add("arms", _one(rounds.n), MEMBER_I32)
    var chances = WordGiven() if bd_is_sampled(rounds.head.kind()) else answers.add("propensities", _one(rounds.n))
    bd_suggest_on[C](rounds, arms, chances)
    answers.mint(result)


def _arms(a: F5IntPtr, q: F5IntPtr, name: String, where: String) raises -> Int:
    """How many arms were taken."""
    bd_required(a, A_ARMS, name, where)
    var shape = bd_shape(q, A_ARMS)
    if len(shape) != 1 or shape[0] < 1:
        raise Error("ValueError: " + where + ": " + name + " must be the arm taken in each round, (n,), got shape " + f5_shape_text(shape))
    return shape[0]


def _shape_of(rounds: BdRounds, of: Int) -> List[Int]:
    """The shape of an argument (words.mojo WRT_*)."""
    var p = rounds.head.places()
    if of == WRT_STATE:
        return _one(p.total())
    if of == WRT_CONTEXTS:
        return [rounds.n, p.d]
    if of == WRT_ARM_FEATURES:
        return [rounds.n, p.k, p.s]
    return [rounds.n, p.m, p.k] if of == WRT_ADVICE else _one(rounds.n)


def _direction(a: F5IntPtr, q: F5IntPtr, asked: BdAsked, where: String) raises -> WordGiven:
    """The direction given, in an argument the call was given."""
    var names: List[String] = ["rewards", "state", "contexts", "arm_features", "advice", "propensities"]
    var of = q[unsafe_offset=I_ALONG_OF]
    if asked.given(of).address == 0 or asked.count(of) < 1:
        raise Error("ValueError: " + where + ": along_of names " + names[of] + ", which this call was not given")
    return bd_along_given(a, q, _shape_of(asked.rounds, of), names[of], where)


def _along[C: WordColumn](a: F5IntPtr, q: F5IntPtr, mut asked: BdAsked, name: String, shape: List[Int], dtype: Int, where: String, result: Int) raises:
    """The derivative along the direction given, as the one answer `name` (bandits/along.mojo)."""
    var direction = _direction(a, q, asked, where)
    var answers = WordAnswers(bd_any_there(a, q))
    var to = answers.add(name, shape, dtype)
    bd_along_on[C](asked, q[unsafe_offset=I_ALONG_OF], direction, to, where)
    answers.mint(result)


def _observe[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_where_root) + "observe"
    var n = _arms(a, q, "arms", where)
    var rounds = _rounds(a, q, n, where)
    var kind = rounds.head.kind()
    var rewards = bd_floats(a, q, A_REWARDS, "rewards", _one(n), where)
    var chances = WordGiven()
    if a[unsafe_offset=A_CHANCES] != 0:
        if not bd_is_weighed(kind) or kind == BK_SOFTMAX or kind == BK_GRADIENT:
            _unused(a, A_CHANCES, "propensities", rounds.head, where)
        chances = bd_floats(a, q, A_CHANCES, "propensities", _one(n), where)
    if a[unsafe_offset=A_ALONG] != 0:
        var shape = _one(rounds.head.places().total())
        var asked = BdAsked(AL_LEARN, -1, rounds^, WordGiven())
        asked.arms = bd_given(a, q, A_ARMS)
        asked.rewards = rewards
        asked.chances = chances
        _along[C](a, q, asked, "state", shape, MEMBER_F64, where, result)
        return
    var answers = WordAnswers(bd_any_there(a, q))
    var to = answers.add("state",_one(rounds.head.places().total()), MEMBER_F64)
    bd_learn_on[C](rounds, bd_given(a, q, A_ARMS), rewards, chances, to, where)
    answers.mint(result)


def _observe_vjp[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_where_root) + "observe_vjp"
    var n = _arms(a, q, "arms", where)
    var rounds = _rounds(a, q, n, where)
    var kind = rounds.head.kind()
    var p = rounds.head.places()
    var wrt = q[unsafe_offset=I_WRT]
    var rewards = bd_floats(a, q, A_REWARDS, "rewards", _one(n), where)
    var chances = WordGiven()
    if a[unsafe_offset=A_CHANCES] != 0:
        if not bd_is_weighed(kind) or kind == BK_SOFTMAX or kind == BK_GRADIENT:
            _unused(a, A_CHANCES, "propensities", rounds.head, where)
        chances = bd_floats(a, q, A_CHANCES, "propensities", _one(n), where)
    var wanted = _one(n)
    if wrt == WRT_STATE:
        wanted = _one(p.total())
    elif wrt == WRT_CONTEXTS:
        _taken(p.d > 0, "contexts", where)
        wanted = [n, p.d]
    elif wrt == WRT_ARM_FEATURES:
        _taken(p.s > 0, "arm_features", where)
        wanted = [n, p.k, p.s]
    elif wrt == WRT_ADVICE:
        _taken(bd_has_experts(kind), "advice", where)
        wanted = [n, p.m, p.k]
    elif wrt == WRT_PROPENSITIES:
        _taken(chances.address != 0, "propensities", where)
    var bar = _shaped(a, q, "grad_state", _one(p.total()), where)
    var before = bd_given(a, q, A_STATE)
    if a[unsafe_offset=A_ALONG] != 0:
        var asked = BdAsked(AL_LEARN, wrt, rounds^, bar)
        asked.arms = bd_given(a, q, A_ARMS)
        asked.rewards = rewards
        asked.chances = chances
        _along[C](a, q, asked, "gradient", wanted, MEMBER_F32, where, result)
        return
    if bd_is_linear(kind):
        # (the factors that made the coefficients are in the record observe answered)
        bd_required(a, A_AFTER, "new_state, the record observe answered,", where)
        var shape = bd_shape(q, A_AFTER)
        if len(shape) != 1 or shape[0] != p.total():
            raise Error("ValueError: " + where + ": new_state must be the record observe answered, (" + String(p.total()) + ",), got shape "
                        + f5_shape_text(shape))
        rounds.state = bd_after(a, q)
    var answers = WordAnswers(bd_any_there(a, q))
    var to = answers.add("gradient", wanted)
    bd_learn_bar_on[C](rounds, before, bd_given(a, q, A_ARMS), rewards, chances, bar, wrt, to, where)
    answers.mint(result)


def _taken(is_taken: Bool, name: String, where: String) raises:
    """Refuses a gradient in an argument the call was not given."""
    if not is_taken:
        raise Error("ValueError: " + where + ": wrt names " + name + ", of which this policy was given none")


def _scores[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_where_root) + "arm_scores"
    var rounds = _rounds(a, q, _asked(q, where), where)
    if bd_has_experts(rounds.head.kind()):
        raise Error("ValueError: " + where + ": EXP4 judges experts and not arms: arm_probabilities answers what their advice makes of the arms, and "
                    + "arm_statistics their weights")
    if a[unsafe_offset=A_ALONG] != 0:
        var shape: List[Int] = [rounds.n, rounds.head.places().k]
        var asked = BdAsked(AL_SCORES, -1, rounds^, WordGiven())
        _along[C](a, q, asked, "scores", shape, MEMBER_F32, where, result)
        return
    var answers = WordAnswers(bd_any_there(a, q))
    var to = answers.add("scores", [rounds.n, rounds.head.places().k])
    bd_scored_on[C](rounds, to)
    answers.mint(result)


def _judged(head: BdHead, where: String) raises:
    """Refuses a Thompson sampler whose probabilities are not served."""
    var p = head.places()
    if p.k > _MOST_JUDGED:
        raise Error("ValueError: " + where + ": a Thompson sampler's probabilities are served for at most " + String(_MOST_JUDGED) + " arms, whose "
                    + "work grows with the cube of their count, got " + String(p.k))


def _stepping(head: BdHead, where: String) -> Error:
    return Error("NotImplementedError: " + where + ": the probabilities of " + _policy_name(head.kind()) + " step from one arm to another and have no "
                 + "slope between; SoftmaxExplorer, EXP3, EXP4, GradientBandit and the Thompson samplers have probabilities that move with their records")


def _probabilities[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_where_root) + "arm_probabilities"
    var rounds = _rounds(a, q, _asked(q, where), where)
    var sampled = bd_is_sampled(rounds.head.kind())
    if sampled:
        _judged(rounds.head, where)
    if a[unsafe_offset=A_ALONG] != 0:
        if not sampled and not bd_is_weighed(rounds.head.kind()):
            raise _stepping(rounds.head, where)
        var shape: List[Int] = [rounds.n, rounds.head.places().k]
        var asked = BdAsked(AL_CHANCES, -1, rounds^, WordGiven())
        _along[C](a, q, asked, "probabilities", shape, MEMBER_F32, where, result)
        return
    var answers = WordAnswers(bd_any_there(a, q))
    var to = answers.add("probabilities", [rounds.n, rounds.head.places().k])
    if sampled:
        bd_thompson_on[C](rounds, to)
    else:
        bd_probabilities_on[C](rounds, to)
    answers.mint(result)


def _shaped(a: F5IntPtr, q: F5IntPtr, name: String, wanted: List[Int], where: String) raises -> WordGiven:
    """The gradient given, of the shape `wanted`."""
    return bd_floats(a, q, A_GRAD, name, wanted, where)


def _scores_vjp[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_where_root) + "arm_scores_vjp"
    var n = _rows_of(a, q, A_GRAD, "grad_scores", "a row a round", where)
    var rounds = _rounds(a, q, n, where)
    var p = rounds.head.places()
    var kind = rounds.head.kind()
    if q[unsafe_offset=I_WRT] == 2:
        if bd_has_experts(kind):
            raise Error("ValueError: " + where + ": EXP4 judges experts and not arms, and has no scores")
        var given = _shaped(a, q, "grad_scores", [n, p.k], where)
        if a[unsafe_offset=A_ALONG] != 0:
            var asked = BdAsked(AL_SCORES, WRT_STATE, rounds^, given)
            _along[C](a, q, asked, "gradient", _one(p.total()), MEMBER_F32, where, result)
            return
        var made = WordAnswers(bd_any_there(a, q))
        bd_scored_state_bar_on[C](rounds, given, made.add("gradient", _one(p.total())))
        made.mint(result)
        return
    if not bd_is_linear(kind):
        raise Error("ValueError: " + where + ": " + _policy_name(kind) + " is shown no context that its scores could have a gradient in: wrt='state' "
                    + "is the gradient in its record")
    var features = q[unsafe_offset=I_WRT] == 1
    if (p.s if features else p.d) < 1:
        raise Error("ValueError: " + where + ": wrt names " + ("arm_features" if features else "contexts") + ", of which this policy takes none")
    var bar = _shaped(a, q, "grad_scores", [rounds.n, p.k], where)
    if a[unsafe_offset=A_ALONG] != 0:
        var wrt = WRT_ARM_FEATURES if features else WRT_CONTEXTS
        var shape = _shape_of(rounds, wrt)
        var asked = BdAsked(AL_SCORES, wrt, rounds^, bar)
        _along[C](a, q, asked, "gradient", shape, MEMBER_F32, where, result)
        return
    var answers = WordAnswers(bd_any_there(a, q))
    if features:
        bd_scored_bar_on[C](rounds, bar, WordGiven(), answers.add("gradient", [rounds.n, p.k, p.s]))
    else:
        bd_scored_bar_on[C](rounds, bar, answers.add("gradient", [rounds.n, p.d]), WordGiven())
    answers.mint(result)


def _probabilities_vjp[C: WordColumn](a: F5IntPtr, q: F5IntPtr, taken: Bool, result: Int) raises:
    """`taken`: of suggest, whose propensities are the probabilities of the arms it takes."""
    var where = String(_where_root) + ("suggest_vjp" if taken else "arm_probabilities_vjp")
    var name = String("grad_propensities") if taken else String("grad_probabilities")
    var n = _rows_of(a, q, A_GRAD, name, "a row a round", where)
    var head = bd_head_of(a, q, where)
    var sampled = bd_is_sampled(head.kind())
    if sampled and taken:
        raise Error("ValueError: " + where + ": suggest answers no propensities of a Thompson sampler: arm_probabilities has its probabilities, and their "
                    + "gradient")
    if not sampled and not bd_is_weighed(head.kind()):
        raise _stepping(head, where)
    if sampled:
        _judged(head, where)
    var rounds = _rounds_of(head^, a, q, n, where)
    var p = rounds.head.places()
    if q[unsafe_offset=I_WRT] == 2:
        _taken(p.d > 0, "contexts", where)
    elif q[unsafe_offset=I_WRT] == 3:
        _taken(p.s > 0, "arm_features", where)
    if sampled:
        if q[unsafe_offset=I_WRT] == 1:
            _taken(False, "advice", where)
        var wrt = WRT_STATE
        if q[unsafe_offset=I_WRT] > 0:
            wrt = WRT_CONTEXTS if q[unsafe_offset=I_WRT] == 2 else WRT_ARM_FEATURES
        var given = _shaped(a, q, name, [n, p.k], where)
        var shape = _shape_of(rounds, wrt)
        if a[unsafe_offset=A_ALONG] != 0:
            var asked = BdAsked(AL_CHANCES, wrt, rounds^, given)
            _along[C](a, q, asked, "gradient", shape, MEMBER_F32, where, result)
            return
        var made = WordAnswers(bd_any_there(a, q))
        bd_thompson_bar_on[C](rounds, given, wrt, made.add("gradient", shape))
        made.mint(result)
        return
    var advised = q[unsafe_offset=I_WRT] == 1
    if advised:
        _taken(bd_has_experts(rounds.head.kind()), "advice", where)
    var wanted = _one(n)
    if not taken:
        wanted.append(p.k)
    var bar = _shaped(a, q, name, wanted, where)
    if a[unsafe_offset=A_ALONG] != 0:
        var wrt = WRT_ADVICE if advised else WRT_STATE
        var shape = _shape_of(rounds, wrt)
        var asked = BdAsked(AL_CHANCES, wrt, rounds^, bar)
        if not taken:
            _along[C](a, q, asked, "gradient", shape, MEMBER_F32, where, result)
            return
        var direction = _direction(a, q, asked, where)
        var made = WordAnswers(bd_any_there(a, q))
        bd_along_taken_on[C](asked, q[unsafe_offset=I_ALONG_OF], direction, WordGiven(), made.add("gradient", shape), where)
        made.mint(result)
        return
    var answers = WordAnswers(bd_any_there(a, q))
    var to = answers.add("gradient", [n, p.m, p.k]) if advised else answers.add("gradient", _one(p.total()))
    bd_probabilities_bar_on[C](rounds, bar, taken, advised, to)
    answers.mint(result)


# ---------------------------------------------------------------- what a record holds


def _statistics[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """The record's numbers where they lie."""
    var where = String(_where_root) + "arm_statistics"
    var head = bd_head_of(a, q, where)
    var p = head.places()
    var state = bd_given(a, q, A_STATE)
    var answers = WordAnswers(state.there)
    var counts = answers.add("counts", _one(p.k), MEMBER_F64)
    var means = answers.add("mean_rewards", _one(p.k))
    var kind = head.kind()
    var weighed = bd_is_weighed(kind) and kind != BK_SOFTMAX
    var weights = answers.add("log_weights", _one(p.m)) if weighed else WordGiven()
    var theta = answers.add("coef", [p.k, p.d]) if p.d > 0 else WordGiven()
    var beta = answers.add("shared_coef", _one(p.s)) if p.s > 0 else WordGiven()
    var at = F_LEN + p.total()
    var c = C(at + p.k, 1)
    c.put(0, head.frame(F_LEN, 0))
    c.load(F_LEN, state.address, p.total(), state.wide, state.there)
    c.run[BC_MEANS](p.k, 0, 0, 2, QuadArgs(at))
    c.give(F_LEN + p.counts(), p.k, counts.address, True, counts.there)
    c.give(at, p.k, means.address, False, means.there)
    c.give(F_LEN + p.weights(), p.m, weights.address, False, weights.there)
    c.give(F_LEN + p.theta(), p.k * p.d, theta.address, False, theta.there)
    c.give(F_LEN + p.beta(), p.s, beta.address, False, beta.there)
    c.finish()
    answers.mint(result)


def _best[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_where_root) + "best"
    var head = bd_head_of(a, q, where)
    var p = head.places()
    var state = bd_given(a, q, A_STATE)
    var at = F_LEN + p.weights()  # (the counts and the sums alone)
    var c = C(at + 3, 1)
    c.put(0, head.frame(F_LEN, 0))
    c.load(F_LEN, state.address, p.weights(), state.wide, state.there)
    c.run[BC_TOP](1, 0, 0, 2 * p.k, QuadArgs(at))
    var found = c.take(at, 3)
    if dto_int(found[0]) < 0:
        raise Error("ValueError: " + where + ": no round was observed yet")
    var fields = List[ResultArray]()
    fields.append(field_i64("arm", dto_int(found[0])))
    fields.append(_line("mean_reward", List[Float32](length=1, fill=dto_f32(found[1])), List[Int]()))
    fields.append(field_i64("count", dto_int(found[2])))
    f5_mint(fields^, result)


# ---------------------------------------------------------------- the value of a policy, and regret


def _logged(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String) raises -> BdLogged:
    var n = _arms(a, q, "action", where)
    bd_required(a, A_TABLE, "action_dist", where)
    var shape = bd_shape(q, A_TABLE)
    if len(shape) != 2 or shape[0] != n or shape[1] < 1:
        raise Error("ValueError: " + where + ": action_dist must hold the policy's probability of each action in each of the " + String(n) + " rounds, ("
                    + String(n) + ", n_actions), got shape " + f5_shape_text(shape))
    var k = shape[1]
    if n > BD_MOST // (4 * (k + 2)):
        raise Error("ValueError: " + where + ": " + String(n) + " rounds of " + String(k) + " actions pass 2147483647 numbers")
    var clip = Float64(1.0) / Float64(0.0)
    if q[unsafe_offset=I_CLIP_GIVEN] != 0:
        clip = _number(f, N_CLIP, "lambda_", 0.0, clip, True, where)
    var g = BdLogged(n, k, q[unsafe_offset=I_ESTIMATOR], clip)
    g.arms = bd_given(a, q, A_ARMS)
    g.rewards = bd_floats(a, q, A_REWARDS, "reward", _one(n), where)
    g.table = bd_floats(a, q, A_TABLE, "action_dist", [n, k], where)
    if a[unsafe_offset=A_CHANCES] != 0 or g.estimator != OPE_DM:
        g.chances = bd_floats(a, q, A_CHANCES, "pscore", _one(n), where)
    if a[unsafe_offset=A_MODEL] != 0 or g.estimator == OPE_DM or g.estimator == OPE_DR:
        g.model = bd_floats(a, q, A_MODEL, "estimated_rewards_by_reg_model", [n, k], where)
    return g^


def _value[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var where = String(_where_root) + "estimate_policy_value"
    var g = _logged(a, q, f, where)
    var answers = WordAnswers(bd_any_there(a, q))
    var value = answers.add("value", List[Int]())
    var error = answers.add("standard_error", List[Int]())
    bd_value_on[C](g, value, error, where)
    answers.mint(result)


def _value_vjp[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """The four gradients, an empty array for an argument that was not given."""
    var where = String(_where_root) + "estimate_policy_value_vjp"
    var g = _logged(a, q, f, where)
    bd_required(a, A_GRAD, "grad_value", where)
    if f5_count(bd_shape(q, A_GRAD)) != 1:
        raise Error("ValueError: " + where + ": grad_value must be one number, got shape " + f5_shape_text(bd_shape(q, A_GRAD)))
    var bar = _shaped(a, q, "grad_value", bd_shape(q, A_GRAD), where)
    var answers = WordAnswers(bd_any_there(a, q))
    var in_rewards = answers.add("grad_reward", _one(g.n))
    var in_table = answers.add("grad_action_dist", [g.n, g.k])
    var in_chances = answers.add("grad_pscore", _one(g.n if g.chances.address != 0 else 0))
    var in_model = answers.add("grad_estimated_rewards", [g.n if g.model.address != 0 else 0, g.k])
    bd_value_bar_on[C](g, bar, in_rewards, in_chances if g.chances.address != 0 else WordGiven(), in_table,
                       in_model if g.model.address != 0 else WordGiven(), where)
    answers.mint(result)


def _regret[C: WordColumn](a: F5IntPtr, q: F5IntPtr, pulls: Bool, result: Int) raises:
    var where = String(_where_root) + ("cumulative_regret_vjp" if pulls else "cumulative_regret")
    var n = _arms(a, q, "arms", where)
    bd_required(a, A_TABLE, "mean_rewards", where)
    var shape = bd_shape(q, A_TABLE)
    var each = len(shape) == 2
    if (len(shape) != 1 and not each) or shape[len(shape) - 1] < 1 or (each and shape[0] != n):
        raise Error("ValueError: " + where + ": mean_rewards must hold the true mean reward of each arm, (n_arms,), or of each arm in each of the "
                    + String(n) + " rounds, (" + String(n) + ", n_arms), got shape " + f5_shape_text(shape))
    var k = shape[len(shape) - 1]
    if n > BD_MOST // (4 * (k + 2)):
        raise Error("ValueError: " + where + ": " + String(n) + " rounds of " + String(k) + " arms pass 2147483647 numbers")
    var means = bd_floats(a, q, A_TABLE, "mean_rewards", shape, where)
    var bar = _shaped(a, q, "grad_regret", _one(n), where) if pulls else WordGiven()
    var answers = WordAnswers(bd_any_there(a, q))
    var to = answers.add("gradient", shape) if pulls else answers.add("regret", _one(n))
    bd_regret_on[C](n, k, each, means, bd_given(a, q, A_ARMS), bar, to, where)
    answers.mint(result)


# ---------------------------------------------------------------- a choice from expected rewards


def _choose[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, pulls: Bool, result: Int) raises:
    var where = String(_where_root) + ("choose_arms_vjp" if pulls else "choose_arms")
    bd_required(a, A_TABLE, "expected_rewards", where)
    var shape = bd_shape(q, A_TABLE)
    if len(shape) != 2 or shape[0] < 1 or shape[1] < 1:
        raise Error("ValueError: " + where + ": expected_rewards must hold a number for each arm in each round, (n, n_arms), got shape "
                    + f5_shape_text(shape))
    var n = shape[0]
    var k = shape[1]
    if n > BD_MOST // (4 * (k + 2)):
        raise Error("ValueError: " + where + ": " + String(n) + " rounds of " + String(k) + " arms pass 2147483647 numbers")
    var table = bd_floats(a, q, A_TABLE, "expected_rewards", shape, where)
    var softmax = pulls or q[unsafe_offset=I_POLICY] == 1
    var rate: Float64
    if softmax:
        rate = _number(f, N_SECOND, "tau", 0.0, Float64(1.0) / Float64(0.0), True, where)
    else:
        rate = _number(f, N_FIRST, "epsilon", 0.0, 1.0, False, where)
    var answers = WordAnswers(bd_any_there(a, q))
    var t = BdTable(n, k, table, softmax, rate, bd_seed(q, where), bd_count(q, I_PENDING, "first_round", 0, BD_MOST, where))
    if pulls:
        var bar = _shaped(a, q, "grad_propensities", _one(n), where)
        bd_choose_bar_on[C](t, bar, answers.add("gradient", shape))
    else:
        var arms = answers.add("arms", _one(n), MEMBER_I32)
        bd_choose_on[C](t, arms, answers.add("propensities", _one(n)))
    answers.mint(result)


# ---------------------------------------------------------------- the entry


def _run[C: WordColumn](operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    if operation == BD_FN_MAKE:
        _make(q, f, result)
    elif operation == BD_FN_SUGGEST:
        _suggest[C](a, q, result)
    elif operation == BD_FN_OBSERVE:
        _observe[C](a, q, result)
    elif operation == BD_FN_SCORES:
        _scores[C](a, q, result)
    elif operation == BD_FN_PROBABILITIES:
        _probabilities[C](a, q, result)
    elif operation == BD_FN_STATISTICS:
        _statistics[C](a, q, result)
    elif operation == BD_FN_BEST:
        _best[C](a, q, result)
    elif operation == BD_FN_VALUE:
        _value[C](a, q, f, result)
    elif operation == BD_FN_VALUE_VJP:
        _value_vjp[C](a, q, f, result)
    elif operation == BD_FN_REGRET:
        _regret[C](a, q, False, result)
    elif operation == BD_FN_REGRET_VJP:
        _regret[C](a, q, True, result)
    elif operation == BD_FN_SCORES_VJP:
        _scores_vjp[C](a, q, result)
    elif operation == BD_FN_PROBABILITIES_VJP:
        _probabilities_vjp[C](a, q, False, result)
    elif operation == BD_FN_SUGGEST_VJP:
        _probabilities_vjp[C](a, q, True, result)
    elif operation == BD_FN_CHOOSE:
        _choose[C](a, q, f, False, result)
    elif operation == BD_FN_CHOOSE_VJP:
        _choose[C](a, q, f, True, result)
    elif operation == BD_FN_OBSERVE_VJP:
        _observe_vjp[C](a, q, result)
    else:
        raise Error("RuntimeError: mojolearn bandits entry: unknown operation " + String(operation))


def bandits_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                        sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.bandits.functions.v1" (module note)."""
    try:
        if na != BD_FN_ADDRESSES or np != BD_FN_INTS or nf != BD_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn bandits entry: the request layout differs")
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _run[BdHost](operation, f5_ints(aa), f5_ints(pp), f5_floats(ff), result)
        else:
            _run[BdDevice](operation, f5_ints(aa), f5_ints(pp), f5_floats(ff), result)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
