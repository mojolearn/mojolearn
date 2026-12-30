# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF sparse.linalg (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_sparse(operation, ask, made)`, the answers of the derivative rules of sparse.linalg
(spectral/rules_sparse.mojo, each the function's own formula, 21600), as autograd/rule_family.mojo asks a family for them.

WHICH UNIT COMPILES IT: `spectral`, which holds mojolearn.sparse.linalg.v1 and .block.v1 (the iterative solvers, eigsh, eigs,
svds, lobpcg, funm_multiply_krylov); it answers for the functions of the unit `linalgfn` too (mojolearn.sparse.direct.v1 and
mojolearn.linalg.functions.v1: the direct solves, the factors, norm, expm_multiply, the grid's Laplacian; capi/split/front/
autograd/rule_rows.mojo `_beside`). The single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_node_words import FN_EXTENT_PARTS
from autograd.function_rule_kit import RuleCall, rule_constants_of
from autograd.function_rule_parts import SPARSE_FIRST
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade, RULE_OP_BUILD, RULE_T_PARTS
from autograd.rule_family import RuleFamily, family_build, rule_rows_of
from spectral.rules_operator import OperatorRules, operator_given
from spectral.rules_sparse import sparse_find, sparse_outputs, sparse_state, sparse_words

#: THE ARGUMENTS AN ANSWER DOES NOT DEPEND ON (lane w906): a converged solve does not depend on where it started nor on its
#: preconditioner, an eigenvalue not on the vector its iteration began with
comptime SPARSE_CONSTANTS: StaticString = """
sparse.linalg.cg,sparse.linalg.bicgstab,sparse.linalg.gmres,sparse.linalg.minres,sparse.linalg.bicg,sparse.linalg.cgs,sparse.linalg.tfqmr,sparse.linalg.qmr,sparse.linalg.lgmres,sparse.linalg.gcrotmk|x0,M,M.data,M1,M1.data,M2,M2.data
sparse.linalg.lsqr,sparse.linalg.lsmr|x0
sparse.linalg.eigsh,sparse.linalg.eigs,sparse.linalg.svds,sparse.linalg.eigsh#1,sparse.linalg.eigs#1,sparse.linalg.svds#1,sparse.linalg.svds#2|v0,Minv,Minv.data,OPinv,OPinv.data
sparse.linalg.lobpcg,sparse.linalg.lobpcg#1|X,M,M.data
"""


struct SparseRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return sparse_find(name) if name.startswith("sparse.linalg.") else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == SPARSE_FIRST

    @staticmethod
    def words(name: String) raises -> String:
        return sparse_words(name)

    @staticmethod
    def traits(rule: Int) -> Int:
        return RULE_T_PARTS

    @staticmethod
    def extent_kind(rule: Int) -> Int:
        return FN_EXTENT_PARTS

    @staticmethod
    def constants(call: RuleCall) raises -> List[String]:
        return rule_constants_of(SPARSE_CONSTANTS, call)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        return stated_reads_all(call, False)  # (a setting given as a tensor: the refusal names it)

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        sparse_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return sparse_state(call, s)


def rule_rows_sparse(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of sparse.linalg's rules to one question of the rule door (module note). lane w1188: a solver whose A is a
    LinearOperator has the rule of spectral/rules_operator.mojo, which the call's arguments show, once per binding; the
    operators' own products have theirs there too."""
    if operation == RULE_OP_BUILD and ask.rule == SPARSE_FIRST and operator_given(ask.arguments):
        family_build[OperatorRules](ask, made)
        return True
    if rule_rows_of[OperatorRules](operation, ask, made):
        return True
    return rule_rows_of[SparseRules](operation, ask, made)
