# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF mojolearn.streaming inside a recorded program (autograd/rule_door.mojo THE RULE INTERFACE). With g the gradient that reached
the answer:

  hoeffding_bound     b(n) = R sqrt(ln(1 / delta) / (2 n)) has b'(n) = -b / (2 n): -g b / (2 n) in n. The range and delta are settings
  predict_proba_many  streaming.predict_proba_many_vjp, in the rows X
  predict_values      streaming.predict_values_vjp, in the rows X
  adwin_update        streaming.adwin_update_vjp with the record it answered, in the values x: of estimation, total and variance
  quantile_update     streaming.quantile_update_vjp with the record it was given, in the values x: of value
  test_then_learn_values   streaming.test_then_learn_values_vjp, in the rows X, the targets y and the weights w: of y_pred
  cluster_many        (lane w1419) streaming.cluster_many_vjp, in the rows X and in the model before them: of the model it answers, whose
                      gradient is what micro_clusters' rule gives. Which micro-cluster a row goes to is held
  micro_clusters      (lane w1419) its function's own formula (autograd/function_rule_state.mojo), in the model: a centre is the record's own
                      words, a radius the root of a sum over a weight, a weight the record's times what fading leaves of it; 0 at a place
                      without a micro-cluster. A radius of 0 has no slope and is refused in words

What has none, and what is owed one, stands in core/schema/gradient_reasons.tsv. In a tree's, an ALMA's or a detector's own array none is served:
it is refused in words.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark, RULE_EQ, RULE_NE
from autograd.function_rule_state import RuleStatement
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from autograd.function_rule_steps import _counting, _index
from streaming.micro_cells import MS_D, MU_HEAD, MU_SPREAD, MU_STATE, MU_WEIGHT
from streaming.words import TH_HEAD

comptime STREAMING_BOUND_RULE = 23280  # this family's: 23280 .. 23299
comptime STREAMING_SHARES_RULE = 23281
comptime STREAMING_VALUES_RULE = 23282
comptime STREAMING_WINDOW_RULE = 23283
comptime STREAMING_QUANTILE_RULE = 23284
comptime STREAMING_LEARNED_RULE = 23285
comptime STREAMING_CLUSTERED_RULE = 23286
comptime STREAMING_MICRO_RULE = 23287

comptime _MOST_PLACES = 16777216  # 2^24: the places of a record that float32 counts
comptime _MOST_CELLS = 4194304    # 2^22: a table of 0 and 1 of 16 MiB
comptime _NOT_FINITE = "an answer is not finite, and has no derivative there"


def _pulled_clustered(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The rows and the model before them, from the model cluster_many answers (output 0); where the rows went (output 1) are whole numbers."""
    var at = call.array("X")
    var held = call.array("model")
    if at < 0 or held < 0 or call.output != 0 or call.in_ids[at] or call.in_ids[held]:
        return False
    var kept: List[Int] = [r.keep_input(held), r.keep_input(at)]
    kept.append(r.gradient())
    var members = rule_mark(String("model"), 0) + ", " + rule_mark(String("X"), 1) + ", " + rule_mark(String("grad_model"), 2)
    var part = r.backward.call(String("streaming.cluster_many_vjp"), kept, members, call.in_shapes[at].dims())
    r.give(at, part)
    if r.wants(held):
        var before = r.backward.output(part, 1, call.in_shapes[held].dims())
        r.give(held, before)
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def _told(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """micro_clusters' centers (output 0), weights (1) and radii (2) of the record's words (streaming/micro_cells.mojo `micro_told`); -1 for its
    kinds, which are whole numbers."""
    var m = s.arg(String("model"))
    if m < 0 or s.p.rank(m) != 1 or call.output < 0 or call.output > 2:
        return -1
    var shape = call.out_shape.dims()
    var all = s.p.dim(m, 0)
    if len(shape) < 1 or shape[0] < 1 or all <= TH_HEAD:
        return -1
    var q = shape[0]
    if call.output == 0:  # the features by the answer's shape, whatever stands behind the micro-clusters
        if len(shape) != 2 or shape[1] < 1:
            return -1
        var d = shape[1]
        var each = MU_HEAD + d
        if TH_HEAD + q * each > all:
            return -1
        var body = s.p.reshape(s.p.narrow(m, 0, TH_HEAD, q * each), [q, each])
        var state = s.p.narrow(body, 1, MU_STATE, 1)
        var stands = s.p.compare(RULE_NE, state, s.p.number(state, Float32(0)))  # 1 where a micro-cluster stands
        return s.p.mul(s.p.narrow(body, 1, MU_HEAD, d), stands)
    if all >= _MOST_PLACES:
        return -1
    # neither shape says how wide a micro-cluster of a longer record is (time_gap, n_samples_init): the record does, and the words are read
    # at places made of it
    var wide = s.p.add(s.p.narrow(m, 0, MS_D, 1), s.p.full([1], Float32(MU_HEAD)))
    var starts = s.hold(s.p.add(s.p.mul(_counting(s.p, q), wide), s.p.full([1], Float32(TH_HEAD))))
    var state = _word_of(s, m, starts, q, MU_STATE)
    var stands = s.p.compare(RULE_NE, state, s.p.number(state, Float32(0)))
    var one = s.p.number(state, Float32(1))
    var n = s.p.pick(stands, _word_of(s, m, starts, q, MU_WEIGHT), one)
    if call.output == 1:
        # a DenStream's weight is faded to the last row: by what the answer is of the weight the record holds, a number of the times
        var faded = s.hold(s.p.div(s.p.reshape(s.answer, [q]), n))
        return s.p.mul(s.p.mul(n, faded), stands)
    var spread = s.p.pick(stands, _word_of(s, m, starts, q, MU_SPREAD), one)
    var flat = s.p.mul(stands, s.p.compare(RULE_EQ, spread, s.p.number(spread, Float32(0))))
    s.refuse(flat, String("a micro-cluster whose rows lie at one point has the radius 0, which has no slope"))
    var radius = s.p.sqrt(s.p.div(spread, n))
    return s.p.reshape(s.p.mul(radius, stands), [q])


def _word_of(mut s: RuleStatement, m: Int, starts: Int, q: Int, word: Int) raises -> Int:
    """Word `word` of each of the q micro-clusters of the record m, whose first words stand at `starts`. By the sum of the record with 0 in every
    other place, whose gradient is differentiated again as any sum's; past _MOST_CELLS numbers by a read at the places, whose is not."""
    var at = s.p.add(starts, s.p.full([1], Float32(word)))
    var all = s.p.dim(m, 0)
    if q > _MOST_CELLS // all:
        return _index(s.p, m, [at], [q])
    var here = s.p.compare(RULE_EQ, s.p.reshape(at, [q, 1]), s.p.reshape(_counting(s.p, all), [1, all]))
    var alone = s.p.pick(here, s.p.reshape(m, [1, all]), s.p.full([1, 1], Float32(0)))
    return s.p.reshape(s.p.sum(alone, [1]), [q])


def _pulled_rows(call: RuleCall, mut r: RuleBuild, pull: String, seed: String) raises -> Bool:
    """The rows X, by one call of `pull`, which takes g as `seed`."""
    var at = call.array("X")
    var held = call.array("model")
    if at < 0 or held < 0 or call.output != 0 or call.in_ids[at] or r.wants(held):
        return False
    var kept: List[Int] = [r.keep_input(held), r.keep_input(at)]
    kept.append(r.gradient())
    var members = rule_mark(String("model"), 0) + ", " + rule_mark(String("X"), 1) + ", " + rule_mark(seed, 2)
    var part = r.backward.call(pull, kept, members, call.in_shapes[at].dims())
    r.give(at, part)
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def _pulled_window(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The values x, from the window's mean (output 3), total (5) or variance (6)."""
    var at = call.array("x")
    var held = call.array("state")
    if at < 0 or held < 0 or call.in_ids[at] or r.wants(held):
        return False
    var seed = String("")
    if call.output == 3:
        seed = "grad_estimation"
    elif call.output == 5:
        seed = "grad_total"
    elif call.output == 6:
        seed = "grad_variance"
    else:
        return False
    var kept: List[Int] = [r.keep_output(0, call.in_shapes[held].dims()), r.keep_input(at)]
    kept.append(r.gradient())
    var members = rule_mark(String("state"), 0) + ", " + rule_mark(String("x"), 1) + ", " + rule_mark(seed, 2)
    var part = r.backward.call(String("streaming.adwin_update_vjp"), kept, members, call.in_shapes[at].dims())
    r.give(at, part)
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def _pulled_quantile(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The values x, from the estimate (output 1); the record before them is held."""
    var at = call.array("x")
    var held = call.array("state")
    if at < 0 or held < 0 or call.output != 1 or call.in_ids[at] or r.wants(held):
        return False
    var kept: List[Int] = [r.keep_input(held), r.keep_input(at)]
    kept.append(r.gradient())
    var members = rule_mark(String("state"), 0) + ", " + rule_mark(String("x"), 1) + ", " + rule_mark(String("grad_value"), 2)
    var part = r.backward.call(String("streaming.quantile_update_vjp"), kept, members, call.in_shapes[at].dims())
    r.give(at, part)
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def _pulled_learned(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The rows, the targets and the weights, from what a regression tree answered of each row before it learned it (output 1)."""
    var held = call.array("model")
    var places: List[Int] = [call.array("X"), call.array("y"), call.array("w")]
    if held < 0 or places[0] < 0 or places[1] < 0 or call.output != 1 or r.wants(held):
        return False
    var names: List[String] = ["X", "y", "w"]
    var kept: List[Int] = [r.keep_input(held)]
    var members = rule_mark(String("model"), 0)
    for k in range(3):  # small-loop(the three arrays; w may not be given)
        if places[k] < 0:
            continue
        if call.in_ids[places[k]]:
            return False
        members += ", " + rule_mark(names[k], len(kept))
        kept.append(r.keep_input(places[k]))
    members += ", " + rule_mark(String("grad_y_pred"), len(kept))
    kept.append(r.gradient())
    var made = r.backward.call(String("streaming.test_then_learn_values_vjp"), kept, members, call.in_shapes[places[0]].dims())
    r.give(places[0], made)
    for k in range(1, 3):  # small-loop(the targets and the weights)
        if r.wants(places[k]):
            var part = r.backward.output(made, k, call.in_shapes[places[k]].dims())
            r.give(places[k], part)
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def _pulled_bound(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var at = call.array("n")
    if at < 0 or call.output != 0 or call.in_ids[at]:
        return False
    var n = r.keep_input(at)
    var bound = r.keep_answer()
    var g = r.gradient()
    var slope = r.backward.div(bound, n)
    var half = r.backward.scale(slope, Float32(-0.5))
    var part = r.backward.mul(g, half)
    r.give(at, part)
    r.refuse_answer(False, String("the bound is not finite: n must be above 0"))
    return True


struct StreamingRules(RuleFamily):
    """What the family says of its rules."""

    @staticmethod
    def find(name: String) raises -> Int:
        if name == "streaming.hoeffding_bound":
            return STREAMING_BOUND_RULE
        if name == "streaming.predict_proba_many":
            return STREAMING_SHARES_RULE
        if name == "streaming.predict_values":
            return STREAMING_VALUES_RULE
        if name == "streaming.adwin_update":
            return STREAMING_WINDOW_RULE
        if name == "streaming.quantile_update":
            return STREAMING_QUANTILE_RULE
        if name == "streaming.test_then_learn_values":
            return STREAMING_LEARNED_RULE
        if name == "streaming.cluster_many":
            return STREAMING_CLUSTERED_RULE
        if name == "streaming.micro_clusters":
            return STREAMING_MICRO_RULE
        return -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= STREAMING_BOUND_RULE and rule <= STREAMING_MICRO_RULE

    @staticmethod
    def words(name: String) raises -> String:
        """What a refusal adds. Error path only."""
        if name == "streaming.hoeffding_bound":
            return String(". Its rule serves gradients with respect to n; range_val and delta are settings")
        if name == "streaming.predict_proba_many" or name == "streaming.predict_values":
            return String(". Its rule serves gradients with respect to X; the model is held")
        if name == "streaming.adwin_update":
            return String(". Its rule serves gradients with respect to x, of estimation, total and variance; the window before the call is held")
        if name == "streaming.quantile_update":
            return String(". Its rule serves gradients with respect to x, of value; the record before the call is held")
        if name == "streaming.test_then_learn_values":
            return String(". Its rule serves gradients with respect to X, y and w, of y_pred; the model before the call is held, and its answer model "
                          + "has none")
        if name == "streaming.cluster_many":
            return String(". Its rule serves gradients with respect to X and model, of the model it answers, with the micro-cluster each row "
                          + "goes to and the two that are joined held; labels has none")
        if name == "streaming.micro_clusters":
            return String(". Its rule serves gradients with respect to model, of centers, weights and radii; the radius 0 of rows at one point "
                          + "has no slope, and kinds has none")
        if name == "streaming.learn_many":
            return String(". It answers a model, whose counts and decisions have none. What a HoeffdingTreeRegressor says after learning has one in the "
                          + "rows it learned: streaming.test_then_learn_values over them and, behind them, the rows to ask with a weight of 0")
        if name.startswith("streaming.") and name.endswith("_vjp"):
            return String(". It is itself a gradient, and a second derivative is not offered")
        return String("")

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule == STREAMING_MICRO_RULE

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return _told(call, s)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule == STREAMING_CLUSTERED_RULE:
            return _pulled_clustered(call, r)
        if rule == STREAMING_SHARES_RULE:
            return _pulled_rows(call, r, String("streaming.predict_proba_many_vjp"), String("grad_y_proba"))
        if rule == STREAMING_VALUES_RULE:
            return _pulled_rows(call, r, String("streaming.predict_values_vjp"), String("grad_y_pred"))
        if rule == STREAMING_WINDOW_RULE:
            return _pulled_window(call, r)
        if rule == STREAMING_QUANTILE_RULE:
            return _pulled_quantile(call, r)
        if rule == STREAMING_LEARNED_RULE:
            return _pulled_learned(call, r)
        return _pulled_bound(call, r)


def rule_rows_streaming(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the family's rules to one question of the rule door (module note)."""
    return rule_rows_of[StreamingRules](operation, ask, made)
