# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FUNCTIONS OF training BESIDE THEIR FORWARDS (lane w1106i, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4);
beside training's functions since lane w1110b, answered by training/rule_rows_training.mojo (neuralops': neuralops/
rules_networks.mojo). Two ways, neither of which writes a derivative that a function of the library already answers:

THEIR OWN GRADIENT (ANSWERED): cross_entropy and chunked_lm_head_loss answer it with return_grad=True; embedding_backward adds
rows into a table, whose adjoint is embedding_forward.

BY THEIR FORMULA (FORMULAS, autograd/function_rule_state.mojo): linear_backward, rms_norm_backward, layer_norm_backward,
residual_dropout_backward, accumulate_grads, mlp_inference_sessions. A ReLU at 0 has the slope 0, as the functions' own.

CARE: `backwards_find` is a pass over two short tables, once per function node per session; the programs are built once per
binding, and the loops are over a call's arrays. State: none. Unsafe memory operations: none."""
from autograd.function_rule_calls import _bent, _dense, _marks, _settings
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from autograd.function_rule_state import RuleStatement
from autograd.rule_text import rule_row

comptime BACKWARDS_FORMULA = 22000
comptime BACKWARDS_ANSWERED = 22002

comptime FORMULAS: StaticString = """
training.linear_backward,training.rms_norm_backward,layer_norm_backward,training.residual_dropout_backward
training.accumulate_grads,training.mlp_inference_sessions
"""
comptime ANSWERED: StaticString = """
cross_entropy,training.chunked_lm_head_loss,training.embedding_backward
"""


def backwards_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    if not (name.startswith("training.") or name == "cross_entropy" or name == "layer_norm_backward"):
        return -1
    var row = String("")
    if rule_row(FORMULAS, name, row) >= 0:
        return BACKWARDS_FORMULA
    return BACKWARDS_ANSWERED if rule_row(ANSWERED, name, row) >= 0 else -1


def backwards_words(name: String) raises -> String:
    """What the refusal of an argument or an output without a rule adds. Error path only."""
    if backwards_find(name) < 0:
        return String("")
    if name == "cross_entropy" or name == "training.chunked_lm_head_loss":
        return String(". Its rule serves the loss, in the logits (the hidden states and the weight of chunked_lm_head_loss); the "
                      + "gradient it answers with return_grad=True has none: the session's own cross_entropy, differentiated "
                      + "twice, has")
    return String(". Its rule serves every array of float values")


def backwards_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of an ANSWERED function for this node into `r`; False: no rule for these arguments."""
    if call.complex or call.output != 0:
        return False
    return _table(call, r) if call.name == "training.embedding_backward" else _loss(call, r)


def backwards_others(call: RuleCall, mut r: RuleBuild) raises:
    """After a formula: accumulate_grads answers one parameter's sum, which has none of another parameter's array."""
    if call.name == "training.accumulate_grads":
        for k in range(len(call.array_keys)):  # small-loop(the microbatches' arrays)
            if _place(call.array_keys[k]) != max(call.output - 1, 0):
                r.give_zero(call.array_inputs[k])


def _place(key: String) raises -> Int:
    """The place j of the array "microbatch_grads.<a>.<j>" among its microbatch's; 0 for "microbatch_grads.<a>", one array."""
    var name = String(key[byte=key.find(".") + 1:])
    var dot = name.find(".")
    return atol(String(name[byte=dot + 1:])) if dot >= 0 else 0


# ------------------------------------------------------------------ a function that answers the gradient


def _loss(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """A loss whose own answer, asked again with return_grad=True, is its gradient: dX = G times it, a row's G to a row where
    the loss answered one a row (reduction='none')."""
    var chunked = call.name == "training.chunked_lm_head_loss"
    var args = List[Int]()
    var members = String("")
    for k in range(len(call.array_keys)):  # small-loop(the node's arrays: two or three)
        if k > 0:
            members += ", "
        members += _marks(args, call.array_keys[k], r.keep_input(call.array_inputs[k]))
    var g = r.gradient()
    var without: List[String] = [String("return_grad")]
    members += _settings(call, without) + ", \"return_grad\": true"
    ref p = r.backward
    var called = p.call(call.name, args, members, call.out_shape.dims())
    var first = call.array("hidden") if chunked else call.array("input")
    if first < 0:
        return False
    # one gradient for the whole call, or one a row of the first array (a token's in a batch of sequences is no row of it, and the
    # weight's own gradient is the sum over the rows: neither can be taken apart)
    var count = call.out_shape.count()
    var lined = List[Int](length=call.in_shapes[first].ndim, fill=1)
    if count > 1:
        if call.in_shapes[first].ndim != 2 or call.in_shapes[first].d[0] != count or (chunked and r.wants(call.array("weight"))):
            return False
        lined[0] = count
    var scale = p.reshape(g, lined)
    if r.wants(first):
        var known = p.output(called, 1, call.in_shapes[first].dims())
        var one = p.mul(known, scale)
        r.give(first, one)
    var weight = call.array("weight")
    if chunked and r.wants(weight):
        var known = p.output(called, 2, call.in_shapes[weight].dims())
        var one = p.mul(known, scale)
        r.give(weight, one)
    return True


def _table(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """embedding_backward adds row k of dy into the table's row ids[k]: dy gets the row its own went to."""
    var into = call.array("dy")
    var ids = call.array("ids")
    if into < 0 or ids < 0 or not call.in_ids[ids]:
        return False
    var which = r.keep_input(ids)
    var g = r.gradient()
    var count: List[Int] = [call.in_shapes[ids].count()]
    var width = call.out_shape.d[call.out_shape.ndim - 1]
    var line = r.backward.reshape(which, count)
    var args = List[Int]()
    var members = _marks(args, String("weight"), g) + ", " + _marks(args, String("input"), line)
    var without: List[String] = [String("vocab")]
    var rows = r.backward.call(String("training.embedding_forward"), args, members + _settings(call, without), [count[0], width])
    var laid = r.backward.reshape(rows, call.in_shapes[into].dims())
    r.give(into, laid)
    return True


# ------------------------------------------------------------------ a function by its formula


def backwards_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.name == "training.mlp_inference_sessions":
        var h = s.p.join(s.items("inputs"), 0)
        h = _dense(s, h, s.arg("weight1"), s.arg("bias1"))
        h = _bent(s, h, False)
        return _dense(s, h, s.arg("weight2"), s.arg("bias2"))
    if call.name == "training.accumulate_grads":
        # the microbatches' arrays of this output's place, added (the tree's order is the function's, its gradient G each)
        var total = -1
        for k in range(len(s.array_keys)):  # small-loop(the microbatches)
            if _place(s.array_keys[k]) != max(call.output - 1, 0):
                continue
            total = s.p.scale(s.given[k], Float32(1)) if total < 0 else s.p.add(total, s.given[k])
        return total
    if call.name == "training.residual_dropout_backward":
        var g = s.arg("gradient")
        if g < 0 or call.output > 1:
            return -1
        if call.output == 1:
            return s.p.scale(g, Float32(1))
        # the mask is the function's own answer on ones, a number: the same seed, stream and offset draw it
        var ones = s.p.full(s.p.dims(g), Float32(1))
        var mask = s.p.call(call.name, [ones], rule_mark(String("gradient"), 0) + _settings(call, List[String]()), s.p.dims(g))
        var held = s.hold(mask)
        return s.p.mul(g, held)
    var linear = call.name == "training.linear_backward"
    var g = s.arg("dc") if linear else s.arg("dy")
    var x = s.arg("input")
    var w = s.arg("weight")
    if g < 0 or x < 0:
        return -1
    if linear:
        var rows = _rows(s, g, s.p.dim(g, -1))
        if call.output == 0:
            return s.p.matmul(rows, w)
        var turned = s.p.transpose(rows)
        var into = _rows(s, x, s.p.dim(x, -1))
        return s.p.matmul(turned, into)
    return _norm_backward(call, s, g, x, w)


def _rows(mut s: RuleStatement, v: Int, width: Int) raises -> Int:
    var dims: List[Int] = [s.p.shapes[v].count() // width, width]
    return s.p.reshape(v, dims)


def _norm_backward(call: RuleCall, mut s: RuleStatement, g: Int, x: Int, w: Int) raises -> Int:
    """The gradients rms_norm_backward and layer_norm_backward answer, over rows of D values, with u = dy w:
      c = x (rms) or x - mean x (layer),  r = 1 / sqrt(mean c^2 + eps)
      dx = r (u - c r^2 mean(c u)), less r mean(u) for a layer norm;   dweight = sum over rows of dy c r;   dbias = sum of dy."""
    var layer = call.name == "layer_norm_backward"
    var width = s.p.dim(x, -1)
    if w >= 0:
        width = s.p.shapes[w].count()
    elif layer:
        var given = call.whole_list("normalized_shape")
        if len(given) > 0:
            width = 1
            for k in range(len(given)):  # small-loop(the normalized axes)
                width *= given[k]
    if width < 1 or s.p.shapes[x].count() % width != 0:
        return -1
    var dy = _rows(s, g, width)
    if call.output == 2:
        return s.p.sum(dy, [0])
    var c = _rows(s, x, width)
    if layer:
        var middle = s.mean(c, [1])
        c = s.p.sub(c, middle)
    var square = s.p.mul(c, c)
    var mean = s.mean(square, [1])
    var eps = s.p.number(mean, Float32(call.real("eps", 1.0e-5)))
    var spread = s.p.add(mean, eps)
    var r = s.p.power(spread, Float32(-0.5))
    if call.output == 1:
        var unit = s.p.mul(c, r)
        var part = s.p.mul(dy, unit)
        return s.p.sum(part, [0])
    var u = dy
    if w >= 0:
        var line = _rows(s, w, width)
        u = s.p.mul(dy, line)
    var along = s.p.mul(c, u)
    var share = s.mean(along, [1])
    var over = s.p.div(share, spread)
    var back = s.p.mul(c, over)
    var left = s.p.sub(u, back)
    if layer:
        var level = s.mean(u, [1])
        left = s.p.sub(left, level)
    return s.p.mul(left, r)
