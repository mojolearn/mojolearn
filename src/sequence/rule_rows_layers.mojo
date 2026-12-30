# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE NETWORK LAYERS, THE BLOCKS AND Sequential (lane w1110e; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE
RULE INTERFACE): `rule_rows_layers(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes. The form `net` is
sequence/rules_layers.mojo's (a layer's own `backward`; A LINE there: the methods | net | G's argument, then x's | the parameters | how
G is laid out).

THE LAYERS' OWN QUESTIONS, beside the family's: what a method has to do with the values a layer keeps (RULE_OP_MEMBER, for every
method of a layer, with a rule or without) and why a backward whose kept values are gone is refused (RULE_WORDS_NET_MOVED).

WHICH UNIT COMPILES IT: `nnlayer`, which holds the member families NN_SEQUENTIAL and NN_LAYER; it answers for the blocks of the unit
nnsession too, whose rule is the same one body (capi/split/front/autograd/rule_rows.mojo `_beside`). The single library calls it from
autograd/rule_rows.mojo.

CARE: as the door's note says of each operation: MEMBER once per estimator node per session. State: none. Unsafe memory operations:
none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade, RULE_OP_MEMBER, RULE_OP_WORDS, RULE_T_MOVES, RULE_WORDS_NET_MOVED
from sequence.rules_layers import (
    member_net_admits, member_net_mark, member_net_moved, member_net_moves, member_net_rule, member_net_words,
)

comptime LAYER_LINES: StaticString = """
LayerNorm.forward|net|X||as_x
LayerNorm.call|net|X||as_x
Conv1d.forward,Conv2d.forward,MaxPool1d.forward,MaxPool2d.forward,AvgPool1d.forward,AvgPool2d.forward,AdaptiveAvgPool2d.forward,AdaptiveMaxPool2d.forward,BatchNorm1d.forward,BatchNorm2d.forward,Dropout2d.forward,BasicBlock.forward|net|grad_out||as_y
GCNConv.forward,SAGEConv.forward|net|grad_out||as_y
Conv1d.transform,Conv2d.transform,MaxPool1d.transform,MaxPool2d.transform,AvgPool1d.transform,AvgPool2d.transform,AdaptiveAvgPool2d.transform,AdaptiveMaxPool2d.transform,BatchNorm1d.transform,BatchNorm2d.transform,Dropout2d.transform,BasicBlock.transform|net|grad_out||as_y
Mamba1Block.forward,Mamba2Block.forward,Mamba3Block.forward|net|y,X||as_x
TransformerBlock.forward|net|y,X|n_heads,head_dim,rope_dim,rope_scaling,rope_theta,max_positions,norm_eps,qkv_bias,o_bias,norm,norm_bias,mlp,mlp_bias,qk_norm,attn_softcap,numeric_profile|as_x
MoEBlock.forward|net|dy,x||as_x
Sequential.loss_and_grads|net|||loss
Sequential.forward,Sequential.predict,Sequential.predict_proba|net|grad_out,X||as_y
"""


struct LayerRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 15 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return LAYER_LINES

    @staticmethod
    def words(name: String) raises -> String:
        return member_net_words(name)  # (lane w914: a layer's method, and a Sequential's, with a rule or without)

    @staticmethod
    def owns(form: String) -> Bool:
        return form == "net"  # (a layer: its input has any number of axes and any argument name)

    @staticmethod
    def whole(call: RuleCall, mut r: RuleBuild, columns: List[String]) raises -> Bool:
        return member_net_rule(call, r, columns)


def rule_rows_layers(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the layers' classes to one question of the rule door (module note)."""
    if operation == RULE_OP_WORDS and ask.name == RULE_WORDS_NET_MOVED:
        made.text += member_net_moved()
        return True
    if operation == RULE_OP_MEMBER:
        # (`ask.table` 1: a saved layer, of which the session asks whether a forward moves what it holds too: lane w941)
        var ruled = member_rows_of[LayerRules](operation, ask, made)
        var admits = member_net_admits(ask.name, ask.keys, ask.values)
        var mark = member_net_mark(ask.name, ask.array_keys)
        var moves = ask.table == 1 and member_net_moves(ask.name)
        if not ruled and admits and mark == 0 and not moves:
            return False  # (no method of a layer that keeps, or replaces, anything: another family's, or the `rules` unit's)
        if moves:
            made.traits |= RULE_T_MOVES
        made.ruled = admits
        if not admits:
            made.names = List[String]()
        made.number = mark
        return True
    return member_rows_of[LayerRules](operation, ask, made)
