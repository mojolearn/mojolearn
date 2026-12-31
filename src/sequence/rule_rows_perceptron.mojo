# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MULTILAYER PERCEPTRONS' RULE AND ITS ROWS (lane w887, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (f); beside the
class since lane w1110e; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE): `rule_rows_perceptron(operation,
ask, made)`, as autograd/member_family.mojo asks a family of classes. The form `layers`: Y = a multilayer perceptron: the chain rule
over its coefs_ and intercepts_.

WHICH UNIT COMPILES IT: `nnmodels`, which holds the member family MLP. The single library calls it from autograd/rule_rows.mojo.
(The other families of that unit: ARIMA, the theta models and ETS are asked of the unit series, tsa/rule_rows_forecasters.mojo; the
recurrent and convolutional networks' answers are the session's own operations, autograd/member_compose_nets.mojo.)

THE OPERANDS A PREDICTION MULTIPLIED (lane w1322). A model of a reduced `operand_format` predicts with its weights and each layer's
inputs ROUNDED (sequence/operand_mlp_step.mojo THE SCALING RULE), so the gradient of the prediction it gave is the chain rule over
those numbers, straight through the rounding: dH_{l-1} = dZ_l q(C_l)^T, the hidden values a(q(H_{l-1}) q(C_l) + b_l). Until this
lane the rule read the float32 `coefs_`: the gradient of another network, whose relu units could be on where the prediction's
were off. `_rounded` is the forward's rounding of a tensor: the same float32 numbers, the same group of numbers a scale, the same
element, through the public product whose operands are rounded so (linalg.matmul_int8, matmul_mxfp8, ..), by a 1. No rounding is
written here a second time. The weights are rounded once, in the forward's program; the activations where the backward computes
them again. 'float32' and 'float64' are multiplied as they are.

CARE: built once per binding; nothing here runs per call but the attribute reads, when a recorded call of the method runs, and for
a reduced format one product a layer beside them. A float32 model's programs are what they were. State: none. Unsafe memory
operations: none."""
from core.member_schema_types import SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT
from core.operand_formats import (
    OPERAND_FORMAT_LAST, OPERAND_UNIT_REDUCED, operand_format_blocks, operand_format_forward, operand_format_name,
    operand_format_unit,
)
from core.operand_kinds import (
    OPERAND_KIND_BF16, OPERAND_KIND_E2M1, OPERAND_KIND_E4M3, OPERAND_KIND_F16, OPERAND_KIND_I15, OPERAND_KIND_I4,
    OPERAND_KIND_I8,
)
from gemm.mx_words import MX_BLOCK, mx_blocks  # the elements that share a scale in a block-scaled format (a leaf)
from sequence.xseq_neural_run import MLP_PREDICT_ROWS  # the rows of a prediction that share a tensor's one scale
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, RULE_EQ, RULE_GE, RULE_GT, rule_mark
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.member_rule_kit import (
    member_class_pull, member_items, member_kept, member_pair_pull, MR_EXP, MR_RELU, MR_SIGMOID, MR_TANH,
)
from autograd.rule_door import RuleAsk, RuleMade

comptime PERCEPTRON_LINES: StaticString = """
MLPRegressor.predict|layers||hidden_layer_sizes,activation,operand_format,#text out_activation_|identity
MLPClassifier.predict_proba|layers||hidden_layer_sizes,activation,operand_format,#text out_activation_,#text n_outputs_|classes
MLPClassifier.predict_log_proba|layers||hidden_layer_sizes,activation,operand_format,#text out_activation_,#text n_outputs_|log_classes
MLPRegressor.score|score|predict|hidden_layer_sizes,activation,operand_format,#text out_activation_|r2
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


def _reduced_format(call: RuleCall) -> Int:
    """The word of the state's `operand_format` where it is one whose operands are rounded, else 0."""
    var name = call.text("operand_format", String("float32"))
    for word in range(1, OPERAND_FORMAT_LAST + 1):  # small-loop(the formats)
        if operand_format_name(word) == name:
            return word if operand_format_unit(word) == OPERAND_UNIT_REDUCED else 0
    return 0


def _product_of(kind: Int) raises -> String:
    """The public product a @ b.T that rounds float32 operands to elements of `kind`, each group of them by its own scale."""
    if kind == OPERAND_KIND_E4M3:
        return String("linalg.matmul_mxfp8")
    if kind == OPERAND_KIND_E2M1:
        return String("linalg.matmul_mxfp4")
    if kind == OPERAND_KIND_F16:
        return String("linalg.matmul_fp16")
    if kind == OPERAND_KIND_I8:
        return String("linalg.matmul_int8")
    if kind == OPERAND_KIND_I4:
        return String("linalg.matmul_int4")
    if kind == OPERAND_KIND_I15 or kind == OPERAND_KIND_BF16:
        return String("linalg.matmul_int15")
    raise Error("RuntimeError: mojolearn: internal error in a derivative rule: no product rounds to operand kind " + String(kind))


def _rounded(mut p: RuleProgram, x: Int, word: Int) raises -> Int:
    """The matrix x as a forward of the format `word` read it (module note). Its rows are the rows of the forward's operand.

    A scale for 32 elements of a row: the rows laid out 32 a line (the last block of a row filled with zeros, which move no
    scale), times the identity of order 32.
    One scale for the tensor, the largest magnitude's: each element x_i in a line (x_i, m), m that largest magnitude, times
    (1, 0). The line is the product's own group (a row's exponent, a block's scale), and m gives it the tensor's scale.
    bfloat16 has no scale and keeps 8 significant bits: the line (x_i, 64 |x_i|) in 15-bit integers, whose exponent is then
    seven places below x_i's leading bit: x_i is a whole number from 128 to 255 of that unit, rounded to nearest, ties to
    even, which is the bfloat16 rounding (a magnitude under 2^-126 is 0 here)."""
    var rows = p.dim(x, 0)
    var cols = p.dim(x, 1)
    var kind = operand_format_forward(word)
    var name = _product_of(kind)
    var marks = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
    if operand_format_blocks(word):
        var across = mx_blocks(cols)
        var filled = p.fit(x, 1, MX_BLOCK * across)
        var lines: List[Int] = [rows * across, MX_BLOCK]
        var laid = p.reshape(filled, lines)
        var unit = p.pattern(MX_BLOCK, RULE_EQ)
        var made = p.call(name, [laid, unit], marks, lines)
        var whole: List[Int] = [rows, MX_BLOCK * across]
        var back = p.reshape(made, whole)
        return p.narrow(back, 1, 0, cols)
    if kind == OPERAND_KIND_F16:  # (the one product here that is a @ b)
        marks += ", \"transpose_b\": true"
    var column: List[Int] = [rows * cols, 1]
    var single: List[Int] = [1, 1]
    var line = p.reshape(x, column)
    var sizes = p.abs(line)
    var beside: Int
    if kind == OPERAND_KIND_BF16:
        beside = p.scale(sizes, Float32(64))
    else:
        if kind == OPERAND_KIND_E4M3 or kind == OPERAND_KIND_F16:
            # (these elements hold a NaN, which counts as nothing in the scale: a row of X with a NaN leaves the others theirs.
            # In the other kinds it makes the whole tensor NaN, as `worst` does)
            var zero = p.number(sizes, Float32(0))
            var numbers = p.compare(RULE_GE, sizes, zero)
            sizes = p.pick(numbers, sizes, zero)
        var largest = p.worst(sizes)
        var top = p.reshape(largest, single)
        var ones = p.full(column, Float32(1))
        beside = p.mul(ones, top)
    var pairs = p.join([line, beside], 1)
    var one = p.full(single, Float32(1))
    var first = p.pad(one, 1, 0, 1)
    var made = p.call(name, [pairs, first], marks, column)
    var dims: List[Int] = [rows, cols]
    return p.reshape(made, dims)


def _rounded_inputs(mut p: RuleProgram, h: Int, word: Int) raises -> Int:
    """`_rounded` of a layer's inputs h: a prediction of more rows than one forward takes rounded each forward's rows alone."""
    var rows = p.dim(h, 0)
    if rows <= MLP_PREDICT_ROWS or operand_format_blocks(word) or operand_format_forward(word) == OPERAND_KIND_BF16:
        return _rounded(p, h, word)
    var parts = List[Int]()
    var first = 0
    while first < rows:  # small-loop(the prediction's forwards)
        var count = min(MLP_PREDICT_ROWS, rows - first)
        var part = p.narrow(h, 0, first, count)
        parts.append(_rounded(p, part, word))
        first += count
    return p.join(parts, 0)


def layers_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, link: String, n: Int, d: Int, c: Int) raises -> Bool:
    """H_0 = X, H_l = a(H_{l-1} C_l + b_l), Y = o(H_L C + b): the hidden values computed again, then the chain rule; H and C as
    the prediction multiplied them (module note, THE OPERANDS A PREDICTION MULTIPLIED)."""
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
    var word = _reduced_format(call)
    if word > 0:
        for j in range(len(weights)):  # small-loop(the layers)
            if operand_format_blocks(word):  # (a forward reads the weights by their columns: the blocks lie along them)
                var turned = r.forward.transpose(weights[j])
                var by_columns = _rounded(r.forward, turned, word)
                weights[j] = r.forward.transpose(by_columns)
            else:
                weights[j] = _rounded(r.forward, weights[j], word)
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
        if word > 0:
            h = _rounded_inputs(p, h, word)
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
    def reads_empty() -> StaticString:
        return "hidden_layer_sizes"  # (a network without a hidden layer: `layers_rule` is then the chain rule of one line)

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
