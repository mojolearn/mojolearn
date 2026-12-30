# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FUNCTIONS OF training AND neuralops BESIDE THEIR FORWARDS (lane w1106i, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md
part (d), T4). Three ways, none of which writes a derivative that a function of the library already answers:

A LAYER'S BACKWARD WHOSE LAYER IS LINEAR IN ITS INPUT AND IN ITS WEIGHTS (LAYERS): y = B(x, W) + b, and its backward answers the
adjoints of B in x and in W. Each adjoint is linear in the incoming gradient G and in the other argument, so with v the gradient
of what the backward answered
  of grad_x        dG = B(v, W)      dW = the backward's own grad_W at (G, v)
  of grad_W        dG = B(x, v)      dx = the backward's own grad_x at (G, v for W)      (of two weights the other is 0)
  of grad_b        dG = v in every row
that is, the layer and its backward themselves: gcn_conv, sage_conv, spectral_conv1d and spectral_conv2d.

THEIR OWN GRADIENT (ANSWERED): cross_entropy and chunked_lm_head_loss answer it with return_grad=True; mpnn has mpnn_backward, a
part of whose answer is a parameter's; embedding_backward adds rows into a table, whose adjoint is embedding_forward.

BY THEIR FORMULA (FORMULAS, autograd/function_rule_state.mojo): linear_backward, rms_norm_backward, layer_norm_backward,
residual_dropout_backward, accumulate_grads, mlp_inference_sessions, deeponet. A ReLU at 0 has the slope 0, as the functions' own.

NOT SERVED, in words: gat_conv_backward, gin_conv_backward, mpnn_backward, deeponet_backward, whose layers are not linear: their
gradient is a second derivative that no function answers.

CARE: `fn_networks_find` is a pass over three short tables, once per function node per session; the programs are built once per
binding, and the loops are over a layer's arrays. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark, RULE_GT
from autograd.function_rule_state import RuleStatement, STATED_NO_RULE, stated_close, stated_open
from autograd.function_rules_expr import rule_cut, rule_row
from autograd.function_rules_maps import _settings

comptime NETWORKS_FIRST = 22000
comptime _FORMULA = 22000
comptime _LAYER = 22001
comptime _ANSWERED = 22002
comptime _TANH = 8  # autograd/ops_api.mojo OPS_TANH, as autograd/function_rule_state.mojo names it

#: a backward | its weights, each with its gradient's number among the outputs | the number of the bias's gradient (empty: none)
comptime LAYERS: StaticString = """
neuralops.gcn_conv_backward|weight:1|2
neuralops.sage_conv_backward|lin_l_weight:1,lin_r_weight:3|2
neuralops.spectral_conv1d_backward,neuralops.spectral_conv2d_backward|weight:1|
"""
comptime FORMULAS: StaticString = """
training.linear_backward,training.rms_norm_backward,layer_norm_backward,training.residual_dropout_backward
training.accumulate_grads,training.mlp_inference_sessions,neuralops.deeponet
"""
comptime ANSWERED: StaticString = """
cross_entropy,training.chunked_lm_head_loss,training.embedding_backward,neuralops.mpnn
"""
#: backwards of layers that are not linear
comptime _SECOND: StaticString = """
neuralops.gat_conv_backward,neuralops.gin_conv_backward,neuralops.mpnn_backward,neuralops.deeponet_backward
"""
#: mpnn's parameters in the order its backward answers their gradients (neuralops/fn_entry.mojo `_mpnn_key`)
comptime _MPNN = "lin0.weight,lin0.bias,conv.nn.weight,conv.nn.bias,conv.lin.weight,conv.bias,gru.weight_ih_l0,gru.weight_hh_l0,gru.bias_ih_l0,gru.bias_hh_l0,set2set.lstm.weight_ih_l0,set2set.lstm.weight_hh_l0,set2set.lstm.bias_ih_l0,set2set.lstm.bias_hh_l0,lin1.weight,lin1.bias,lin2.weight,lin2.bias"


def fn_networks_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    if not (name.startswith("neuralops.") or name.startswith("training.") or name == "cross_entropy"
            or name == "layer_norm_backward"):
        return -1
    var row = String("")
    if rule_row(LAYERS, name, row) >= 0:
        return _LAYER
    if rule_row(FORMULAS, name, row) >= 0:
        return _FORMULA
    return _ANSWERED if rule_row(ANSWERED, name, row) >= 0 else -1


def fn_networks_words(name: String) raises -> String:
    """What the refusal of an argument or an output without a rule adds. Error path only."""
    var row = String("")
    if rule_row(_SECOND, name, row) >= 0:
        return String(". A backward's gradient is a second derivative, and this layer's is answered by no function: compose the "
                      + "layer of the session's own operations and differentiate it twice (backward with create_graph=True)")
    var rule = fn_networks_find(name)
    if rule < 0:
        return String("")
    if name == "cross_entropy" or name == "training.chunked_lm_head_loss":
        return String(". Its rule serves the loss, in the logits (the hidden states and the weight of chunked_lm_head_loss); the "
                      + "gradient it answers with return_grad=True has none: the session's own cross_entropy, differentiated "
                      + "twice, has")
    if name == "neuralops.mpnn":
        return String(". Its rule serves its parameters, params.<state_dict name>")
    if name == "neuralops.deeponet":
        return String(". Its rule serves u, y and the four lists of arrays; its bias is a number of the call")
    if rule == _LAYER:
        return String(". Its rule serves the incoming gradient, x and the weights, not an edge's weight")
    return String(". Its rule serves every array of float values")


def fn_networks_rule(rule: Int, call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of `rule` for this node into `r`; False: no rule for these arguments."""
    if call.complex:
        return False
    if rule == _LAYER:
        return _layer(call, r)
    if rule == _ANSWERED:
        if call.output != 0:
            return False
        if call.name == "training.embedding_backward":
            return _table(call, r)
        return _mpnn(call, r) if call.name == "neuralops.mpnn" else _loss(call, r)
    for side in range(2):  # small-loop(the backward's program, then the guard's)
        var s = stated_open(call, r, side, List[Int](), List[List[Int]]())
        var y = _state(call, s)
        if y < 0:
            return False
        try:
            stated_close(call, r, s, y)
        except e:
            if String(e).startswith(STATED_NO_RULE):
                return False
            raise e^
    if call.name == "training.accumulate_grads":
        for k in range(len(call.array_keys)):  # small-loop(the microbatches' arrays)
            if _place(call.array_keys[k]) != max(call.output - 1, 0):
                r.give_zero(call.array_inputs[k])  # (another parameter's array: this answer has none of it)
    return True


def _place(key: String) raises -> Int:
    """The place j of the array "microbatch_grads.<a>.<j>" among its microbatch's; 0 for "microbatch_grads.<a>", one array."""
    var name = String(key[byte=key.find(".") + 1:])
    var dot = name.find(".")
    return atol(String(name[byte=dot + 1:])) if dot >= 0 else 0


# ------------------------------------------------------------------ a linear layer's backward


def _layer(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var row = String("")
    _ = rule_row(LAYERS, call.name, row)
    var columns = rule_cut(row, ord("|"))
    var weights = List[String]()
    var numbers = List[Int]()
    var parts = rule_cut(columns[1], ord(","))
    var of = -1  # the weight whose gradient this output is (-1: x's, or the bias's)
    for k in range(len(parts)):  # small-loop(a layer's weights: one or two)
        var one = rule_cut(parts[k], ord(":"))
        weights.append(one[0].copy())
        numbers.append(atol(one[1]))
        if numbers[k] == call.output:
            of = k
    var into = call.array("grad_out")
    var x = call.array("x")
    if into < 0 or x < 0:
        return False
    if of < 0 and call.output != 0:
        if columns[2].byte_length() == 0 or atol(columns[2]) != call.output:
            return False
        # the bias's gradient is the sum of the incoming one's rows
        var v = r.gradient()
        var ones = r.backward.full(call.in_shapes[into].dims(), Float32(1))
        var rows = r.backward.mul(ones, v)
        r.give(into, rows)
        return True
    var g = r.keep_input(into)
    var held_x = r.keep_input(x)
    var held = List[Int]()
    for k in range(len(weights)):  # small-loop(as above)
        var i = call.array(weights[k])
        if i < 0:
            return False
        held.append(r.keep_input(i))
    var graph = List[Int]()
    var names = List[String]()
    var graph_names: List[String] = [String("edge_index"), String("edge_weight")]
    for k in range(len(graph_names)):  # small-loop(a graph layer's two arrays)
        var i = call.array(graph_names[k])
        if i >= 0:
            graph.append(r.keep_input(i))
            names.append(graph_names[k].copy())
    var v = r.gradient()
    var here_x = held_x
    if of < 0:
        here_x = v
    for k in range(len(weights) if of >= 0 else 0):  # small-loop(as above): v for the weight asked, 0 for the other
        held[k] = v if k == of else r.backward.full(call.in_shapes[call.array(weights[k])].dims(), Float32(0))
    var without: List[String] = [String("bias")]
    var settings = _settings(call, without)
    var forward = String(call.name[byte=:call.name.rfind("_backward")])
    if r.wants(into):
        var args = List[Int]()
        var members = _marks(args, String("x"), here_x)
        for k in range(len(weights)):  # small-loop(as above)
            members += ", " + _marks(args, weights[k], held[k])
        for k in range(len(graph)):  # small-loop(as above)
            members += ", " + _marks(args, names[k], graph[k])
        var y = r.backward.call(forward, args, members + settings, call.in_shapes[into].dims())
        r.give(into, y)
    var asked = of >= 0 and r.wants(x)
    for k in range(len(weights) if of < 0 else 0):  # small-loop(as above)
        asked = asked or r.wants(call.array(weights[k]))
    if not asked:
        return True
    var args = List[Int]()
    var members = _marks(args, String("grad_out"), g) + ", " + _marks(args, String("x"), here_x)
    for k in range(len(weights)):  # small-loop(as above)
        members += ", " + _marks(args, weights[k], held[k])
    for k in range(len(graph)):  # small-loop(as above)
        members += ", " + _marks(args, names[k], graph[k])
    if columns[2].byte_length() > 0:
        members += String(", \"bias\": false")
    var back = r.backward.call(call.name, args, members + settings, call.in_shapes[x].dims())
    if of >= 0:
        r.give(x, back)
        return True
    for k in range(len(weights)):  # small-loop(as above)
        var i = call.array(weights[k])
        if r.wants(i):
            var one = r.backward.output(back, numbers[k], call.in_shapes[i].dims())
            r.give(i, one)
    return True


def _marks(mut args: List[Int], name: String, v: Int) -> String:
    """The member that names value v, put after the operands `args`, for array argument `name`."""
    args.append(v)
    return rule_mark(name, len(args) - 1)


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
    var lined: List[Int] = [call.out_shape.count(), 1]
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


def _mpnn(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """neuralops.mpnn by mpnn_backward: parameter k's gradient is part k of the one answer."""
    var args = List[Int]()
    var members = String("")
    for k in range(len(call.array_keys)):  # small-loop(the graph's columns and the parameters: 26)
        members += _marks(args, call.array_keys[k], r.keep_input(call.array_inputs[k])) + ", "
    var g = r.gradient()
    members += _marks(args, String("grad_out"), g) + _settings(call, List[String]())
    var names = rule_cut(String(_MPNN), ord(","))
    var called = -1
    for k in range(len(names)):  # small-loop(the parameters: 18)
        var i = call.array(String("params.") + names[k])
        if i < 0:
            return False
        if k == 0:
            called = r.backward.call(String("neuralops.mpnn_backward"), args, members, call.in_shapes[i].dims())
            r.give(i, called)
        elif r.wants(i):
            # (autograd/function_node.mojo `fn_outputs`, THE NUMBERS: part j of the one output of a function is j + 1)
            var one = r.backward.output(called, k + 1, call.in_shapes[i].dims())
            r.give(i, one)
    return True


# ------------------------------------------------------------------ a function by its formula


def _state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.name == "neuralops.deeponet":
        return _deeponet(call, s)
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


def _dense(mut s: RuleStatement, h: Int, weight: Int, bias: Int) raises -> Int:
    """h W' + b, W in torch's layout (outputs, inputs)."""
    var turned = s.p.transpose(weight)
    var y = s.p.matmul(h, turned)
    return s.p.add(y, bias)


def _bent(mut s: RuleStatement, h: Int, tanh: Bool) raises -> Int:
    """The activation: tanh, or a ReLU whose slope at 0 is 0."""
    if tanh:
        return s.p._unary(_TANH, h)
    var none = s.p.number(h, Float32(0))
    var up = s.p.compare(RULE_GT, h, none)
    return s.p.pick(up, h, none)


def _deeponet(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The branch net on u, its last layer linear; the trunk net on y, every layer bent; their product, and the number `bias`."""
    var tanh = call.text("activation", String("relu")) == "tanh"
    var nets: List[Int] = [s.arg("u"), s.arg("y")]
    for net in range(2):  # small-loop(the branch, then the trunk)
        var weights = s.items(String("branch_weights") if net == 0 else String("trunk_weights"))
        var biases = s.items(String("branch_biases") if net == 0 else String("trunk_biases"))
        if nets[net] < 0 or len(weights) != len(biases):
            return -1
        for l in range(len(weights)):  # small-loop(the net's layers)
            nets[net] = _dense(s, nets[net], weights[l], biases[l])
            if net == 1 or l < len(weights) - 1:
                nets[net] = _bent(s, nets[net], tanh)
    var turned = s.p.transpose(nets[1])
    var y = s.p.matmul(nets[0], turned)
    var shift = s.p.number(y, Float32(call.real("bias", 0.0)))
    return s.p.add(y, shift)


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
