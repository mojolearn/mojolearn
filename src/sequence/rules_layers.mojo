# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF A NETWORK LAYER'S NODE (lane w914, 2026-12-25; task W4; docs/plans/SCIENTIFIC_COMPOSITION.md part (f.c)):
the form "net" of sequence/rule_rows_layers.mojo's table. A layer has a derivative of its own, its method `backward`, so the rule
of `X.forward` is ONE node, `X.backward`, over the same state and the incoming gradient G. There is no second derivative of a
layer here: not a formula, only which of the class's arguments takes G.

  dX = X.backward(@state, G)          a layer whose forward kept what its backward reads
  dX = X.backward(@state, x, G)       a block whose backward is a function of its input and weights
  dX = G * input_grad                 Sequential.loss_and_grads(X, y, input_grad=True), which has the gradient already
  dX = Sequential.backward(@state, X, G, of)   a model's forward, predict and predict_proba, `of` the one that ran (lane w1106i)

A LINE of the table is: the methods | net | G's argument, then x's where the backward takes it | the construction parameters
the rule reads | how G is laid out: `as_x` (the forward's answer has its input's shape, and the class takes G in it) or `as_y`.

WHAT THE FORWARD KEEPS IN THE STATE, so that no forward runs twice:
  LayerNorm                       its input (the row statistics are the backward kernel's own first pass)
  Conv1d, Conv2d                  its input (on a GPU library the one upload of it)
  MaxPool, AdaptiveMaxPool        the winners' places;  AvgPool, AdaptiveAvgPool: the input's extents
  BatchNorm1d, BatchNorm2d        its input, and the statistics that call normalized with: the batch's in training mode, the
                                  running ones in evaluation mode, so the mode is the recorded call's
  Dropout2d                       the mask that call drew (none in evaluation mode): the same mask, never a second draw
  BasicBlock                      the same of each of its layers
  GCNConv, SAGEConv               its input, the graph's two orders and, with normalize, the rows' lengths
  Mamba1/2/3Block, MoEBlock, TransformerBlock   nothing: their backward takes x, which the session holds for it

ONE STATE, ONE KEPT CALL. A layer called twice keeps its second call. The session therefore notes the number of the last node
that replaced what a layer's backward reads (`member_net_mark`), and a backward through an older call is refused by name before
any gradient is written (`member_net_moved`); a layer's answer never gets another call's gradient. The blocks that keep nothing
may be called any number of times; new weights between the forward and the backward are refused for every class.

THE PARAMETERS' GRADIENTS go where the class's backward puts them without a session: `grad_weight_`, `weight_grad`, ... of the
state, for the optimizer the caller holds. The Mamba and Transformer blocks answer them beside dX; call their `backward` for
them. Embedding has no line: its input is places in a table, which have no gradient; `Embedding.backward(ids, dy)` is the
table's.

CARE: built once per binding. A recorded forward pays one copy of the state's one word (and, for a block, of x); its backward
is the class's own call. Nothing runs per element here. State: none. Unsafe memory operations: none."""
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT
from core.verify_c import verify_c_method
from autograd.function_node_words import OPS_FUNCTION, fn_node_words
from autograd.function_rule_kit import RuleCall, RuleBuild
from autograd.member_rule_kit import member_path, member_shaped
from autograd.rankn import ShapeN
from autograd.rule_door import RULE_NET_AFTER as MEMBER_NET_AFTER, RULE_NET_MOVES as MEMBER_NET_MOVES
from autograd.rule_door import RULE_NET_NEEDS as MEMBER_NET_NEEDS, RULE_NET_REPLACES as MEMBER_NET_REPLACES
from autograd.rule_text import rule_cut

#: the classes whose forward keeps what their backward reads, and those whose backward takes its input
comptime _KEEPS: StaticString = """
LayerNorm
Conv1d
Conv2d
MaxPool1d
MaxPool2d
AvgPool1d
AvgPool2d
AdaptiveAvgPool2d
AdaptiveMaxPool2d
BatchNorm1d
BatchNorm2d
Dropout2d
BasicBlock
GCNConv
SAGEConv
"""
comptime _TAKES: StaticString = """
Mamba1Block
Mamba2Block
Mamba3Block
TransformerBlock
MoEBlock
"""
#: their methods that change nothing a backward reads (a block's `step` moves the decoding state it is given)
comptime _READS: StaticString = """
backward
backward_tensor
to_device
state_dict
parameters
named_parameters
step
allocate_state
decode_session
session_info
"""

#: a Sequential's methods that change none of what its backward reads (lane w1106i)
comptime _MODEL_READS: StaticString = """
backward
loss_and_grads
evaluate
next_tokens
predict_labels
sliding_window_inference
layers
check
state_dict
parameters
named_parameters
save
"""

# (`member_net_mark` answers autograd/rule_door.mojo's RULE_NET_*, which the session reads: MEMBER_NET_AFTER is a keeping layer's
# `backward` that reads what a forward of the same graph kept, one with no forward before it in its graph being refused by name,
# autograd/ops_api.mojo `_function_run`; MEMBER_NET_MOVES a node that changes a Sequential's weights, layers or mode, which its
# backward reads, the model keeping no words of it)


def member_net_moved() -> String:
    """Why a backward through a call whose kept values are gone is refused. Error path only."""
    return String("the layer was called again, or its weights or mode were changed, after this forward, and a layer keeps "
                  + "the values of its last forward only: run the backward first, or make one layer a call")


def member_net_mark(name: String, array_keys: List[String]) -> Int:
    """What the node of the method `name` ("LayerNorm.forward") has to do with a layer's kept values (MEMBER_NET_*; 0: the
    class is no layer, or the method only reads). Once per node per session."""
    var dot = name.rfind(".")
    if dot <= 0:
        return 0
    if name.startswith("Sequential."):  # lane w1106i: a model keeps no call; its backward reads its weights, mode and step
        var called = String("\n") + String(name[byte=dot + 1:]) + "\n"
        if called == "\nforward\n" or called == "\npredict\n" or called == "\npredict_proba\n":
            return MEMBER_NET_NEEDS
        return 0 if String(_MODEL_READS).find(called) >= 0 else MEMBER_NET_MOVES
    var cls = String("\n") + String(name[byte=:dot]) + "\n"
    var method = String("\n") + String(name[byte=dot + 1:]) + "\n"
    var keeps = String(_KEEPS).find(cls) >= 0
    if not keeps and String(_TAKES).find(cls) < 0:
        return 0
    # (layer(x) is forward(x); transform(X) of a CNN layer is its forward with its values kept, answered as rows, which its
    # backward takes as the gradient's layout: lanes w1106d, w1106i, x_cnn/nn_cnn_layer_member.mojo `_transform`, `_backward`)
    if method == "\nforward\n" or method == "\ncall\n" or method == "\ntransform\n":
        return (MEMBER_NET_NEEDS | MEMBER_NET_REPLACES) if keeps else MEMBER_NET_NEEDS
    if method == "\nbackward\n" and keeps:
        for k in range(len(array_keys)):  # small-loop(the call's arrays: at most three)
            if array_keys[k] == "x":  # (a convolution's backward(grad_out, x): x takes the kept input's place)
                return MEMBER_NET_REPLACES
        return MEMBER_NET_AFTER
    return 0 if String(_READS).find(method) >= 0 else MEMBER_NET_REPLACES


def member_net_moves(name: String) -> Bool:
    """Whether a forward of the layer class `name` moves what the layer holds, so that a later call answers something else (lane
    w941: a batch norm's running statistics and their count, the count a channel dropout draws its next mask from; BasicBlock
    holds batch norms). The class says it: of the layers, those with a training mode, the method `eval` in the schema. One
    text search for every other class, once per saved state per session; never raises."""
    if String(_KEEPS).find(String("\n") + name + "\n") < 0:
        return False
    try:
        _ = verify_c_method(name, String("eval"))
        return True
    except:
        return False  # (no such method: the layer has one mode)


def member_net_admits(name: String, keys: List[String], values: List[SchemaValue]) -> Bool:
    """Whether the named values of a node's call leave the map its rule differentiates. A block's `backward` is that of a call
    from an empty state over whole sequences, so `state` and `lengths` have none; loss_and_grads has the input's gradient
    where it was asked for. True for every method without a net rule. Once per node per session."""
    if name == "Sequential.loss_and_grads":
        for k in range(len(keys)):  # small-loop(the call's named values)
            if keys[k] == "input_grad":
                return values[k].number != 0.0
        return False
    if (member_net_mark(name, List[String]()) & MEMBER_NET_NEEDS) == 0:
        return True
    for k in range(len(keys)):  # small-loop(as above)
        if values[k].kind != SCHEMA_VALUE_NONE:
            return False
    return True


def member_net_words(name: String) -> String:
    """What the refusal of a backward through a layer's method adds ("" for every other method). Error path only."""
    if name == "Sequential.loss_and_grads":
        return String(". It answers the gradient with respect to X where it is asked: loss_and_grads(X, y, input_grad=True); "
                      + "y and the lengths have none")
    if name == "Sequential.sliding_window_inference":  # lane w1106i
        return String(". Its windows are the model's raw outputs in evaluation mode on parts of the volume, weighted and "
                      + "summed: each part taken by the session's narrow, Sequential.forward after eval() as a node on it, and "
                      + "their weighted sum have the gradient")
    if name.startswith("Sequential."):  # lane w1106i
        return String(". Of a Sequential's methods, forward, predict (the values, not a classifier's labels) and "
                      + "predict_proba have a gradient, of a float32 model made in the session, without `lengths`, `graph` "
                      + "and `dtype`: Sequential.backward; and loss_and_grads(X, y, input_grad=True) answers its loss's. A "
                      + "backward's own gradient is a second derivative: the session's operations, differentiated twice, "
                      + "have it")
    if (member_net_mark(name, List[String]()) & MEMBER_NET_NEEDS) != 0:
        return String(". The layer's own backward serves the gradient with respect to its float input, of a call without "
                      + "`state` and without `lengths`")
    if name.startswith("Embedding."):  # lane w1106i
        return String(". Its input is places in a table, whole numbers, which have no gradient; the table's gradient is "
                      + "Embedding.backward(ids, dy), and the session's own `embedding` of a table that is a tensor has it too")
    var dot = name.rfind(".")
    if dot > 0 and member_net_mark(String(name[byte=:dot]) + ".forward", List[String]()) != 0:
        if name.endswith(".backward"):  # lane w1106i
            return String(". A backward's gradient is a second derivative, and the layer has none: the session's own "
                          + "operations, differentiated twice (backward with create_graph=True, hvp), have it")
        if name.endswith(".step"):  # lane w1106i (autograd/member_compose_blocks.mojo)
            return String(". A step has the gradient of the block's forward over every token fed, for a state that the "
                          + "block's allocate_state answered in this graph")
        return String(". Of a layer's methods, `forward` has a gradient, and `transform`, which is the same: the layer's own "
                      + "backward")
    return String("")


def _refuse(mut r: RuleBuild, words: String) raises -> Bool:
    """The rule serves no backward of this call, whatever its numbers: a guard of one constant, so the refusal says `words`
    before a gradient is written."""
    var one = r.guard.full([1], Float32(1))
    r.refuse_if(one, words)
    _ = r.gradient()  # (the custom operation hands its backward one gradient)
    return True


def _float32_block(call: RuleCall) -> Bool:
    """Whether a TransformerBlock computes in float32, as its backward does. Decided when the rule is bound: the class's
    own refusal comes when the backward runs, after gradients of the layers behind it were written."""
    var profile = call.at("numeric_profile")
    return profile < 0 or (call.values[profile].kind == SCHEMA_VALUE_TEXT and call.values[profile].text == "fp32_v1")


def member_net_rule(call: RuleCall, mut r: RuleBuild, columns: List[String]) raises -> Bool:
    """The programs of a layer's forward (module note), from its line `columns`; False: no rule for this call."""
    var state = call.array("@state")
    var x = call.array("X")
    if x < 0:
        x = call.array("x")
    if x < 0 or state < 0 or call.output != 0 or call.complex or call.in_ids[x]:
        return False
    if call.named("@fit"):  # (inputs more: the weights were given as tensors that require a gradient)
        return _refuse(r, String("the layer's weights were given as tensors that require a gradient, and their gradient is "
                                 + "the layer's own (its backward keeps it on the layer): give them detached"))
    for i in range(len(call.in_shapes)):  # small-loop(the node's inputs)
        if i != x and r.wants(i):
            return _refuse(r, String("the layer's backward answers the gradient with respect to its input alone, and another "
                                     + "of the arrays it was given requires one"))
    var extents = call.in_shapes[x].dims()
    if columns[4] == "loss":
        var known = r.keep_output(2, extents)
        var seed = r.gradient()
        var one = r.backward.reshape(seed, List[Int](length=len(extents), fill=1))
        var scaled = r.backward.mul(known, one)
        r.give(x, scaled)
        return True
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        ref key = call.array_keys[k]
        if key != "@state" and call.array_inputs[k] != x and key != "edge_index" and key != "edge_weight":
            return _refuse(r, String("the layer's backward does not read '") + key + "'")
    var like_x = columns[4] == "as_x"
    if like_x and call.out_shape.count() != call.in_shapes[x].count():
        return False
    if call.name == "TransformerBlock.forward" and not _float32_block(call):
        return _refuse(r, String("TransformerBlock.backward requires float32 arithmetic: numeric_profile='fixed15_v1' is "
                                 + "inference only"))
    var names = rule_cut(columns[2], ord(","))
    var held = r.keep_input(state)  # the FIRST thing kept: the session gives it its state back (ops_api.mojo `_member_graph`)
    var args: List[Int] = [held]
    if len(names) > 1:
        args.append(r.keep_input(x))
    var g = r.gradient()
    if like_x:
        g = r.backward.reshape(g, extents)
    args.append(g)
    var text = String("{\"@state\": {\"@input\": 0}")
    if len(names) > 1:
        text += String(", \"") + names[1] + "\": {\"@input\": 1}"
    text += String(", \"") + names[0] + "\": {\"@input\": " + String(len(args) - 1) + "}"
    if call.name.startswith("Sequential."):  # lane w1106i: which of the model's answers G is the gradient of
        text += String(", \"of\": \"") + String(call.name[byte=call.name.rfind(".") + 1:]) + "\""
    text += "}"
    var words = fn_node_words(member_path(call, String("backward")), text)
    var back = r.backward.node(OPS_FUNCTION, args, words, List[Float32](), ShapeN.of(extents))
    var laid = member_shaped(r.backward, back, extents)  # (a class answers rows x width for an input of more axes)
    r.give(x, laid)
    return True
