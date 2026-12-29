# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF A NETWORK LAYER'S NODE (lane w914, 2026-12-25; task W4; docs/plans/SCIENTIFIC_COMPOSITION.md part (f.c)):
the form "net" of autograd/member_rules.mojo's table. A layer has a derivative of its own, its method `backward`, so the rule
of `X.forward` is ONE node, `X.backward`, over the same state and the incoming gradient G. There is no second derivative of a
layer here: not a formula, only which of the class's arguments takes G.

  dX = X.backward(@state, G)          a layer whose forward kept what its backward reads
  dX = X.backward(@state, x, G)       a block whose backward is a function of its input and weights
  dX = G * input_grad                 Sequential.loss_and_grads(X, y, input_grad=True), which has the gradient already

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
from autograd.function_node import OPS_FUNCTION, fn_node_words
from autograd.function_rule_kit import RuleCall, RuleBuild
from autograd.function_rules_expr import rule_cut
from autograd.member_rule_kit import member_path, member_shaped
from autograd.rankn import ShapeN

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

#: `member_net_mark`: the node's gradient reads the state at its backward; the node replaces what a backward reads
comptime MEMBER_NET_NEEDS = 1
comptime MEMBER_NET_REPLACES = 2
#: the node is a keeping layer's `backward` that reads what a forward of the same graph kept (needs F1 of lane w914: one
#: with no forward before it in its graph is refused by name, autograd/ops_api.mojo `_function_run`)
comptime MEMBER_NET_AFTER = 4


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
    var cls = String("\n") + String(name[byte=:dot]) + "\n"
    var method = String("\n") + String(name[byte=dot + 1:]) + "\n"
    var keeps = String(_KEEPS).find(cls) >= 0
    if not keeps and String(_TAKES).find(cls) < 0:
        return 0
    if method == "\nforward\n":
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
    if name.startswith("Sequential."):
        return String(". A Sequential has no backward of a given gradient: loss_and_grads(X, y, input_grad=True) answers its "
                      + "loss's gradient with respect to X, and the layers of mojolearn.nn, each a node, have theirs")
    if (member_net_mark(name, List[String]()) & MEMBER_NET_NEEDS) != 0:
        return String(". The layer's own backward serves the gradient with respect to its float input, of a call without "
                      + "`state` and without `lengths`")
    var dot = name.rfind(".")
    if dot > 0 and member_net_mark(String(name[byte=:dot]) + ".forward", List[String]()) != 0:
        return String(". Of a layer's methods, `forward` has a gradient: the layer's own backward")
    return String("")


def _refuse(mut r: RuleBuild, words: String) raises -> Bool:
    """The rule serves no backward of this call, whatever its numbers: a guard of one constant, so the refusal says `words`
    before a gradient is written."""
    var one = r.guard.full([1], Float32(1))
    r.refuse_if(one, words)
    _ = r.gradient()  # (the custom operation hands its backward one gradient)
    return True


def _near(call: RuleCall, name: String, default: Float64) -> Bool:
    """Whether the block's number `name` is its default in the float32 word the block keeps."""
    return Float32(call.real(name, default)) == Float32(default)


def _default_options(call: RuleCall, width: Int) -> Bool:
    """Whether a TransformerBlock runs with the default float32 options, which are those its backward serves (mamba/
    nn_block_member.mojo `_backward`, `extended`). Decided when the rule is bound: the class's own refusal comes when the
    backward runs, after gradients of the layers behind it were written."""
    if (call.truth("qkv_bias", False) or call.truth("o_bias", False) or call.truth("norm_bias", False)
            or call.truth("mlp_bias", False) or call.truth("qk_norm", False)):
        return False
    if call.at("rope_scaling") >= 0 or call.at("attn_softcap") >= 0:
        return False
    if call.text("norm", String("rmsnorm")) != "rmsnorm" or call.text("mlp", String("swiglu")) != "swiglu":
        return False
    var profile = call.at("numeric_profile")
    if profile >= 0 and (call.values[profile].kind != SCHEMA_VALUE_TEXT or call.values[profile].text != "fp32_v1"):
        return False
    if (not _near(call, "rope_theta", 10000.0) or not _near(call, "norm_eps", 1e-06)
            or call.whole("max_positions", 8192) != 8192):
        return False
    if call.at("rope_dim") < 0:
        return True
    var head = call.whole("head_dim", width // max(call.whole("n_heads", 1), 1))
    return call.whole("rope_dim", head) == head  # (the whole head is the default)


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
    if call.name == "TransformerBlock.forward" and not _default_options(call, extents[len(extents) - 1]):
        return _refuse(r, String("TransformerBlock.backward serves the default float32 block options only; a block with "
                                 + "others is composed of the session's own operations, each with its backward: rms_norm or "
                                 + "layer_norm, linear, rotary, attention(is_causal=True) and silu or gelu"))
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
    text += String(", \"") + names[0] + "\": {\"@input\": " + String(len(args) - 1) + "}}"
    var words = fn_node_words(member_path(call, String("backward")), text)
    var back = r.backward.node(OPS_FUNCTION, args, words, List[Float32](), ShapeN.of(extents))
    var laid = member_shaped(r.backward, back, extents)  # (a class answers rows x width for an input of more axes)
    r.give(x, laid)
    return True
