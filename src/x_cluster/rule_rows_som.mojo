# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE SELF-ORGANIZING MAPS (lane w1250; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE):
`rule_rows_som(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the methods | the form | the
fitted attribute | the parameters | the statement's word). The statement is x_cluster/rules_som.mojo's.

WHICH UNIT COMPILES IT: `cluster`, which holds the member family XCLUSTER. The single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade
from x_cluster.rules_som import som_reads, som_state

comptime SOM_LINES: StaticString = """
SelfOrganizingMap.codes_,SelfOrganizingMap.distances_,FlowSOM.codes_,FlowSOM.distances_,FlowSOM.mst_lengths_|fitted||xdim,ydim,rlen,mst,alpha,radius,distf,neighborhood,training,init,initf,seed,random_state|map
"""


struct SomRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 31 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return SOM_LINES

    @staticmethod
    def words(name: String) raises -> String:
        if name.startswith("SelfOrganizingMap.") or name.startswith("FlowSOM."):
            return String(". Its rule serves X, the rows of the fit, for codes_, distances_ and mst_lengths_, with the choices of the ") + (
                "training standing; not with given codes, weights of the features, or online training from the PCA grid")
        return String("")

    @staticmethod
    def reads_any_fit(word: String) -> Bool:
        return True

    @staticmethod
    def state_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
        return som_reads(call, names, dims)

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        return som_state(call, s)


def rule_rows_som(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the maps' classes to one question of the rule door (module note)."""
    return member_rows_of[SomRules](operation, ask, made)
