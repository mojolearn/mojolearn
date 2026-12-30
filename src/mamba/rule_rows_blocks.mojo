# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BLOCKS THAT ARE FED TOKEN BY TOKEN (lane w1110e; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE):
`rule_rows_blocks(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes. The Mamba and Transformer blocks and
their decode sessions have no rule of their own here: a block's `forward` has the layers' (sequence/rule_rows_layers.mojo), and a
call that feeds or carries a state is that forward of the whole sequence, which the engine puts together (autograd/
member_compose_blocks.mojo). FED_BLOCKS says of each class which block it feeds (autograd/member_compose.mojo THE LINE).

WHICH UNIT COMPILES IT: `nnsession`, which holds the member family NN_BLOCK; the single library calls it from autograd/rule_rows.mojo.

CARE: asked once per class per session. State: none. Unsafe memory operations: none."""
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade

#: class | the block a session feeds ("": the class is the block) | fed | the methods that feed, open, write back or read a state
comptime FED_BLOCKS: StaticString = """
Mamba1Block,Mamba2Block,Mamba3Block,TransformerBlock||fed|allocate_state,step,forward,decode_session|
Mamba1DecodeSession|Mamba1Block|fed|step,decode,forward,sync_state,load_state,close|
Mamba2DecodeSession|Mamba2Block|fed|step,decode,forward,sync_state,load_state,close|
Mamba3DecodeSession|Mamba3Block|fed|step,decode,forward,sync_state,load_state,close|
TransformerDecodeSession|TransformerBlock|fed|step,decode,forward,sync_state,load_state,close|
"""


struct BlockRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 16 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return ""

    @staticmethod
    def composed() -> StaticString:
        return FED_BLOCKS


def rule_rows_blocks(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the fed blocks' classes to one question of the rule door (module note)."""
    return member_rows_of[BlockRules](operation, ask, made)
