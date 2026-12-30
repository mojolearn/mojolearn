# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MULTILAYER PERCEPTRONS' RULE AND ITS ROWS (lane w887, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (f); beside the
class since lane w1110e; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE): `rule_rows_perceptron(operation,
ask, made)`, as autograd/member_family.mojo asks a family of classes. The form `layers`: Y = a multilayer perceptron: the chain rule
over its coefs_ and intercepts_.

WHICH UNIT COMPILES IT: `nnmodels`, which holds the member family MLP. The single library calls it from autograd/rule_rows.mojo.
(The other families of that unit: ARIMA, the theta models and ETS are asked of the unit series, tsa/rule_rows_forecasters.mojo; the
recurrent and convolutional networks' answers are the session's own operations, autograd/member_compose_nets.mojo.)

CARE: built once per binding; nothing here runs per call but the attribute reads, when a recorded call of the method runs. State:
none. Unsafe memory operations: none."""
from core.member_schema_types import SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT
from autograd.function_rule_kit import RuleBuild, RuleCall, RULE_GT
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.member_rule_kit import (
    member_class_pull, member_items, member_kept, member_pair_pull, MR_EXP, MR_RELU, MR_SIGMOID, MR_TANH,
)
from autograd.rule_door import RuleAsk, RuleMade

comptime PERCEPTRON_LINES: StaticString = """
MLPRegressor.predict|layers||hidden_layer_sizes,activation,#text out_activation_|identity
MLPClassifier.predict_proba|layers||hidden_layer_sizes,activation,#text out_activation_,#text n_outputs_|classes
MLPClassifier.predict_log_proba|layers||hidden_layer_sizes,activation,#text out_activation_,#text n_outputs_|log_classes
MLPRegressor.score|score|predict|hidden_layer_sizes,activation,#text out_activation_|r2
"""

#: the estimators that are one network, run as the session's own operations (autograd/member_compose.mojo THE LINE;
#: autograd/member_compose_nets.mojo): the attribute that holds the fitted numbers, and the cell; `classes`: it answers chances
comptime NETWORKS: StaticString = """
LSTMRegressor|params_|recurrent|predict,hidden_sequence,step|lstm
GRURegressor|params_|recurrent|predict,hidden_sequence,step|gru
RNNRegressor|params_|recurrent|predict,hidden_sequence,step|rnn
LSTMClassifier|params_|recurrent|predict_proba,hidden_sequence,step|lstm,classes
GRUClassifier|params_|recurrent|predict_proba,hidden_sequence,step|gru,classes
RNNClassifier|params_|recurrent|predict_proba,hidden_sequence,step|rnn,classes
CNNClassifier|weights|convolutional|predict_proba|classes
"""


def layers_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, link: String, n: Int, d: Int, c: Int) raises -> Bool:
    """H_0 = X, H_l = a(H_{l-1} C_l + b_l), Y = o(H_L C + b): the hidden values computed again, then the chain rule."""
    var hidden: List[Int] = [100]
    var at = call.at("hidden_layer_sizes")
    if at >= 0:
        if call.values[at].kind == SCHEMA_VALUE_INT or call.values[at].kind == SCHEMA_VALUE_FLOAT:
            hidden = [Int(call.values[at].number)]
        else:
            hidden = List[Int]()
            for j in range(len(call.values[at].numbers)):  # small-loop(the hidden layers)
                hidden.append(Int(call.values[at].numbers[j]))
    var activation = call.text("activation", String("relu"))
    if activation != "relu" and activation != "tanh" and activation != "logistic" and activation != "identity":
        return False
    # lane w1106i: fitted on a label indicator the last layer has one logistic output a label, each its own; before, such an
    # answer was differentiated as a softmax over the labels: a wrong gradient. Two classes have one logistic output too, but
    # one output for two columns
    var labels = (link != "identity" and call.text("#text out_activation_", String("")) == "logistic"
                  and call.text("#text n_outputs_", String("")) == String(c))
    var outputs = 1 if link != "identity" and c == 2 and not labels else c  # (two classes: one output, its sigmoid and the rest)
    var weights_dims = List[List[Int]]()
    var offsets_dims = List[List[Int]]()
    var width = d
    for j in range(len(hidden) + 1):  # small-loop(the layers)
        var next = hidden[j] if j < len(hidden) else outputs
        weights_dims.append([width, next])
        offsets_dims.append([1, next])
        width = next
    var weights = member_items(r.forward, call, state, String("coefs_"), weights_dims)
    var offsets = member_items(r.forward, call, state, String("intercepts_"), offsets_dims)
    var held = List[Int]()
    var held_offsets = List[Int]()
    for j in range(len(weights)):  # small-loop(as above)
        held.append(member_kept(r, weights[j]))
        held_offsets.append(member_kept(r, offsets[j]))
    var y = -1
    # (a regressor of loss='poisson' ends in an exponential, whose slope is the answer: lane w1106i)
    var grows = link == "identity" and call.text("#text out_activation_", String("")) == "exp"
    if link != "identity" or grows:
        y = r.keep_answer()
    var given = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    var values = List[Int]()  # each hidden layer's values after its activation
    var h = given
    for j in range(len(hidden)):  # small-loop(as above)
        var product = p.matmul(h, held[j])
        h = p.add(product, held_offsets[j])
        if activation == "relu":
            h = p._unary(MR_RELU, h)
        elif activation == "tanh":
            h = p._unary(MR_TANH, h)
        elif activation == "logistic":
            h = p._unary(MR_SIGMOID, h)
        values.append(h)
    var dz = p.reshape(g, [n, c])
    if grows:
        var slope = p.reshape(y, [n, c])
        dz = p.mul(dz, slope)
    if link != "identity":
        var logs = link == "log_classes"
        if labels:
            # P = s(Z), each label its own: dZ = G P (1 - P); of L = log P: dZ = G (1 - e^L)
            var chance = p._unary(MR_EXP, y) if logs else y
            var one = p.number(chance, Float32(1))
            var rest = p.sub(one, chance)
            dz = p.mul(dz, rest)
            if not logs:
                dz = p.mul(dz, y)
        else:
            dz = member_pair_pull(p, g, y, logs) if c == 2 else member_class_pull(p, g, y, logs)
    for back in range(len(held)):  # small-loop(the layers, the last first)
        var j = len(held) - 1 - back
        var turned = p.transpose(held[j])
        dz = p.matmul(dz, turned)
        if j == 0:
            break
        var a = values[j - 1]
        if activation == "relu":
            var none = p.number(a, Float32(0))
            var on = p.compare(RULE_GT, a, none)
            dz = p.mul(dz, on)
        elif activation == "tanh":
            var square = p.mul(a, a)
            var one = p.number(square, Float32(1))
            var slope = p.sub(one, square)
            dz = p.mul(dz, slope)
        elif activation == "logistic":
            var one = p.number(a, Float32(1))
            var rest = p.sub(one, a)
            var slope = p.mul(a, rest)
            dz = p.mul(dz, slope)
    r.give(x, dz)
    return True


struct PerceptronRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 8 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return PERCEPTRON_LINES

    @staticmethod
    def composed() -> StaticString:
        return NETWORKS

    @staticmethod
    def map_rule(call: RuleCall, mut r: RuleBuild, columns: List[String], x: Int, state: Int, n: Int, d: Int,
                 c: Int) raises -> Bool:
        return columns[1] == "layers" and layers_rule(call, r, x, state, columns[4], n, d, c)


def rule_rows_perceptron(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the perceptrons' classes to one question of the rule door (module note)."""
    return member_rows_of[PerceptronRules](operation, ask, made)
