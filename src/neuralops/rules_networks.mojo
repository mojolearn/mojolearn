# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FUNCTIONS OF neuralops BESIDE THEIR FORWARDS (lane w1106i, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4);
out of the one module of networks' rules since lane w1110b, unchanged, answered by image/rule_rows_image.mojo. Four ways, none
of which writes a derivative that a function of the library already answers:

A LAYER WHOSE BACKWARD STANDS BESIDE IT (FORWARDS, audit w1097a; here since lane w1110e): gcn_conv and gcn_conv_backward, by
autograd/function_rule_companion.mojo.

A LAYER'S BACKWARD WHOSE LAYER IS LINEAR IN ITS INPUT AND IN ITS WEIGHTS (LAYERS): y = B(x, W) + b, and its backward answers the
adjoints of B in x and in W. Each adjoint is linear in the incoming gradient G and in the other argument, so with v the gradient
of what the backward answered
  of grad_x        dG = B(v, W)      dW = the backward's own grad_W at (G, v)
  of grad_W        dG = B(x, v)      dx = the backward's own grad_x at (G, v for W)      (of two weights the other is 0)
  of grad_b        dG = v in every row
that is, the layer and its backward themselves: gcn_conv, sage_conv and the spectral convolutions.

ITS OWN GRADIENT: mpnn has mpnn_backward, a part of whose answer is a parameter's.

A NETWORK'S ANSWER OR ITS EQUATION'S RESIDUAL (lanes S7 and S7a): network_evaluate by network_evaluate_backward and pino_evaluate by
pino_evaluate_backward, their arguments handed on as they were written (the residual's program among them).

BY ITS FORMULA (autograd/function_rule_state.mojo): deeponet. A ReLU at 0 has the slope 0, as the function's own.

NOT SERVED, in words: gat_conv_backward, gin_conv_backward, mpnn_backward, deeponet_backward, whose layers are not linear: their
gradient is a second derivative that no function answers.

CARE: a `find` is a pass over a short table, once per function node per session; the programs are built once per binding, and the
loops are over a layer's arrays. State: none. Unsafe memory operations: none."""
from autograd.function_rule_calls import _bent, _dense, _marks, _settings, rule_reads_all
from autograd.function_rule_companion import rule_companion
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from autograd.function_rule_state import RuleStatement, stated_checked_by_size
from autograd.rule_text import rule_cut, rule_row
from core.native_json_value import JsonDoc
from optimize.rule_arguments import rule_handed, rule_named_only, rule_opened

comptime NEURALOPS_LAYER = 22001
comptime NEURALOPS_NETWORK = 24000
comptime NEURALOPS_DEEPONET = 22003
comptime NEURALOPS_MPNN = 22004
comptime NEURALOPS_FORWARD = 22005

#: autograd/function_rule_companion.mojo A LINE
comptime FORWARDS: StaticString = """
neuralops.gcn_conv|grad_out|x,edge_index,weight,edge_weight|x:0,weight:1,bias:2|bias
neuralops.sage_conv|grad_out|x,edge_index,lin_l_weight,lin_r_weight|x:0,lin_l_weight:1,lin_l_bias:2,lin_r_weight:3|lin_l_bias
neuralops.gat_conv|grad_out|x,edge_index,weight,att_src,att_dst|x:0,weight:1,att_src:2,att_dst:3,bias:4|bias
neuralops.gin_conv|grad_out|x,edge_index,weight1,bias1,weight2|x:0,weight1:1,bias1:2,weight2:3,bias2:4|
neuralops.spectral_conv1d,neuralops.spectral_conv2d,neuralops.spectral_conv3d|grad_out|x,weight|x:0,weight:1|
"""

#: a backward | its weights, each with its gradient's number among the outputs | the number of the bias's gradient (empty: none)
comptime LAYERS: StaticString = """
neuralops.gcn_conv_backward|weight:1|2
neuralops.sage_conv_backward|lin_l_weight:1,lin_r_weight:3|2
neuralops.spectral_conv1d_backward,neuralops.spectral_conv2d_backward,neuralops.spectral_conv3d_backward|weight:1|
"""
#: backwards of layers that are not linear
comptime _SECOND: StaticString = """
neuralops.gat_conv_backward,neuralops.gin_conv_backward,neuralops.mpnn_backward,neuralops.deeponet_backward
"""
#: mpnn's parameters in the order its backward answers their gradients (neuralops/fn_entry.mojo `_mpnn_key`)
comptime _MPNN = "lin0.weight,lin0.bias,conv.nn.weight,conv.nn.bias,conv.lin.weight,conv.bias,gru.weight_ih_l0,gru.weight_hh_l0,gru.bias_ih_l0,gru.bias_hh_l0,set2set.lstm.weight_ih_l0,set2set.lstm.weight_hh_l0,set2set.lstm.bias_ih_l0,set2set.lstm.bias_hh_l0,lin1.weight,lin1.bias,lin2.weight,lin2.bias"


def neuralops_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    if not name.startswith("neuralops."):
        return -1
    if name == "neuralops.mpnn":
        return NEURALOPS_MPNN
    if name == "neuralops.deeponet":
        return NEURALOPS_DEEPONET
    if (name == "neuralops.network_evaluate" or name == "neuralops.pino_evaluate" or name == "neuralops.network_fit"
            or name == "neuralops.pino_fit"):
        return NEURALOPS_NETWORK
    var row = String("")
    if rule_row(FORWARDS, name, row) >= 0:
        return NEURALOPS_FORWARD
    return NEURALOPS_LAYER if rule_row(LAYERS, name, row) >= 0 else -1


def neuralops_words(name: String) raises -> String:
    """What the refusal of an argument or an output without a rule adds. Error path only."""
    var row = String("")
    if rule_row(_SECOND, name, row) >= 0:
        return String(". A backward's gradient is a second derivative, and this layer's is answered by no function: compose the "
                      + "layer of the session's own operations and differentiate it twice (backward with create_graph=True)")
    if name == "neuralops.mpnn":
        return String(". Its rule serves its parameters, params.<state_dict name>")
    if name == "neuralops.deeponet":
        return String(". Its rule serves u, y, the four lists of arrays and the bias")
    if name == "neuralops.network_evaluate":
        return String(". Its rule serves weights, which must be a tensor of the session, x and functions; the sizes and the derivatives are "
                      + "whole numbers")
    if name == "neuralops.pino_evaluate":
        return String(". Its rule serves weights, which must be a tensor of the session, and x; n_modes is whole numbers")
    if name == "neuralops.network_fit":
        return String(". Its rule serves the first output, the weights after the fit, in weights (a tensor of the session), x, y, "
                      + "sample_weight and functions; the collocation points and the sizes are held")
    if name == "neuralops.pino_fit":
        return String(". Its rule serves the first output, the weights after the fit, in weights (a tensor of the session), x, y "
                      + "and sample_weight")
    if (name == "neuralops.network_evaluate_backward" or name == "neuralops.pino_evaluate_backward"
            or name == "neuralops.network_fit_backward" or name == "neuralops.pino_fit_backward"):
        return String(". It is itself a gradient, and a second derivative is not offered")
    var rule = neuralops_find(name)
    if rule == NEURALOPS_FORWARD:
        return String(". Its rule serves gradients with respect to whichever of x, weight, bias, lin_l_weight, lin_l_bias, lin_r_weight, "
                      + "att_src, att_dst, weight1, bias1, weight2 and bias2 it takes")
    if rule == NEURALOPS_LAYER:
        return String(". Its rule serves gradients with respect to whichever of grad_out, x, weight, lin_l_weight and lin_r_weight it "
                      + "takes, not to an edge's weight")
    return String("")


def neuralops_rule(rule: Int, call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of a layer, of a linear layer's backward or of mpnn into `r`; False: no rule for these arguments."""
    if call.complex:
        return False
    if rule == NEURALOPS_FORWARD:
        if call.output != 0 or not rule_reads_all(call):
            return False
        var row = String("")
        _ = rule_row(FORWARDS, call.name, row)
        return rule_companion(call, r, row)
    if rule == NEURALOPS_LAYER:
        return _layer(call, r)
    return call.output == 0 and _mpnn(call, r)


# ------------------------------------------------------------------ a network's answer, or its equation's residual


def network_rule(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """neuralops.network_evaluate and pino_evaluate by one call of the function's own backward, which answers the gradients in weights, x and
    (the former) functions in that order. Lane w1446: network_fit and pino_fit the same way, by network_fit_backward and
    pino_fit_backward (the steps of Adam transposed: autograd/program_fit_back.mojo), which answer the gradients in weights, x, y,
    sample_weight and (the former) functions in that order."""
    var smooth: List[String] = [String("weights"), String("x")]
    if call.name == "neuralops.network_fit" or call.name == "neuralops.pino_fit":
        smooth.append(String("y"))
        smooth.append(String("sample_weight"))
    if call.name == "neuralops.network_evaluate" or call.name == "neuralops.network_fit":
        smooth.append(String("functions"))
    if call.complex or call.output != 0 or not rule_named_only(call, smooth) or call.array("weights") < 0:
        return False
    var kept = List[Int]()
    var members = String("")
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0 or not rule_handed(call, r, doc, root, List[String](), List[String](), False, kept, members):
        return False
    members += rule_mark(String("grad_out"), len(kept))
    kept.append(r.gradient())
    var called = -1
    for k in range(len(smooth)):  # small-loop(the two or three arguments with a gradient)
        var i = call.array(smooth[k])
        if k == 0:
            called = r.backward.call(call.name + "_backward", kept, members, call.in_shapes[i].dims())
            if r.wants(i):
                r.give(i, called)
        elif i >= 0 and r.wants(i):
            var one = r.backward.output(called, k, call.in_shapes[i].dims())
            r.give(i, one)
    return True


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
        r.zero_rest()  # (no x, no weight and no edge enters it)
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
    # (grad_x reads the weights and not x, a weight's gradient reads x and no weight: 0 for what is not read)
    if of < 0:
        r.give_zero(x)
    for k in range(len(weights) if of >= 0 else 0):  # small-loop(as above)
        r.give_zero(call.array(weights[k]))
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


# ------------------------------------------------------------------ a function that answers the gradient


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


def deeponet_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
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
    var shift = s.p.reshape(s.number_or(call, String("bias"), 0.0), List[Int](length=s.p.rank(y), fill=1))  # (a tensor too: w1187)
    var made = s.p.add(y, shift)
    stated_checked_by_size(s, made, s.answer)
    return made
