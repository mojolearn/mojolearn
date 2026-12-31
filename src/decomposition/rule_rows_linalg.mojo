# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF LINEAR ALGEBRA (lane w1110, 2026-12-30; AGENTS.md "Where a body lives": "A derivative rule lives with
its operation, in that operation's family, and registers through the rule interface"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_linalg(operation, ask, made)`, the answers of the linalg functions' derivative rules, in the
directory that holds the functions' own rows (decomposition/function_rows_f3a.mojo, function_rows_f3b.mojo and the
others), as autograd/rule_family.mojo asks a family for them.

  decomposition/rules_linalg.mojo     solves, factorizations, decompositions, norms (lane w882: 8820 .. 8839)
  decomposition/rules_linalg2.mojo    products, triangular, LU, QR, banded, Toeplitz and circulant systems, matrix functions
                                      and equations (lane w916: 8900 .. 8929)
  decomposition/rules_matrices.mojo   matrix functions, banded matrices, matrix equations by their own formulas (lane w1106:
                                      20700 .. 20799; here since lane w1110b)
  decomposition/rules_forms.mojo      the Schur, QZ, Hessenberg, LDL and cosine-sine forms, eigenvalues of a general matrix, products of
                                      rounded operands (lane w1248: 23100 .. 23110)

WHICH UNIT COMPILES IT: `linalgfn`, which holds mojolearn.linalg.functions.v1, .eig.v1, .tridiag.v1, .matrix.v1 and
.structured.v1; it answers for the linalg functions of the unit `decomposition` too (mojolearn.decomposition.functions.v1: solve,
lstsq, inv, det, slogdet, cond, lu, lu_factor, lu_solve, null_space; capi/split/front/autograd/rule_rows.mojo `_beside`). The
single library calls it from autograd/rule_rows.mojo. No unit that holds a session compiles a line of it: an edit of a linalg
rule rebuilds this library and no other.

THE TWO QUESTIONS OF ITS OWN: EXTENT, the form of a determinant's cofactors, from the call's own host answer; UNMET, a matrix
equation whose call says it moved the coefficients.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none of its own (the call's record is
read through autograd/rule_door.mojo `rule_record_*`)."""
from autograd.function_node_words import FN_EXTENT_DET, FN_EXTENT_NONE, FN_EXTENT_PAIRS
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_constants_of
from autograd.function_rule_state import RuleStatement
from autograd.rule_door import (
    RuleAsk, RuleMade, RULE_OP_EXTENT, RULE_OP_UNMET, RULE_T_PAIRS, RULE_T_WARNED, rule_record_names, rule_record_outs,
    rule_record_notices,
)
from autograd.rule_family import RuleFamily, rule_rows_of
from decomposition.rules_linalg import (
    FN_RULE_LINALG_FIRST, FN_RULE_DET, fn_linalg_find, fn_linalg_rule, fn_linalg_words, fn_det_extent,
)
from decomposition.rules_linalg2 import (
    FN_RULE_LINALG2_FIRST, FN_RULE_LINALG2_LAST, fn_linalg2_find, fn_linalg2_rule, fn_linalg2_pairs, fn_linalg2_words,
    fn_linalg2_unmet,
)
from decomposition.rules_forms import (
    FORMS_FIRST, FORMS_LAST, fn_forms_find, fn_forms_outputs, fn_forms_pairs, fn_forms_state, fn_forms_words,
)
from decomposition.rules_matrices import (
    MATRICES_FIRST, fn_matrices_find, fn_matrices_outputs, fn_matrices_state, fn_matrices_words,
)

#: the last number of the first module's range (signal/rules_linear.mojo's begin at 8840), and of the third's
comptime _LINALG_LAST = 8839
comptime _MATRICES_LAST = MATRICES_FIRST + 99

#: THE ARGUMENTS AN ANSWER DOES NOT DEPEND ON (lane w906): the singular values lstsq answers are those of `a`; the sign of a
#: determinant; the exponential expm_frechet answers beside its derivative does not move with E
comptime LINALG_CONSTANTS: StaticString = """
linalg.lstsq#3|b
linalg.slogdet|a
linalg.expm_frechet|E
"""


struct LinalgRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if not name.startswith("linalg."):
            return -1
        var rule = fn_linalg_find(name)
        if rule < 0:
            rule = fn_linalg2_find(name)  # lane w916
        if rule < 0:
            rule = fn_matrices_find(name)  # lane w1106
        if rule < 0:
            rule = fn_forms_find(name)  # lane w1248
        return rule

    @staticmethod
    def holds(rule: Int) -> Bool:
        return ((rule >= FN_RULE_LINALG_FIRST and rule <= _LINALG_LAST)
                or (rule >= FN_RULE_LINALG2_FIRST and rule <= FN_RULE_LINALG2_LAST)
                or (rule >= MATRICES_FIRST and rule <= _MATRICES_LAST) or (rule >= FORMS_FIRST and rule <= FORMS_LAST))

    @staticmethod
    def words(name: String) raises -> String:
        if not name.startswith("linalg."):
            return String("")
        return fn_linalg_words(name) + fn_linalg2_words(name) + fn_matrices_words(name) + fn_forms_words(name)

    @staticmethod
    def traits(rule: Int) -> Int:
        if fn_forms_pairs(rule):  # (lane w1248: cdf2rdf's complex w and v)
            return RULE_T_PAIRS
        if rule < FN_RULE_LINALG2_FIRST or rule > FN_RULE_LINALG2_LAST:
            return 0
        # (a matrix equation whose call warned: `fn_linalg2_unmet`, "" for the rest)
        return RULE_T_WARNED | RULE_T_PAIRS if fn_linalg2_pairs(rule) else RULE_T_WARNED

    @staticmethod
    def extent_kind(rule: Int) -> Int:
        if rule == FN_RULE_DET:
            return FN_EXTENT_DET  # (`fn_det_extent`)
        var pairs = rule >= FN_RULE_LINALG2_FIRST and rule <= FN_RULE_LINALG2_LAST and fn_linalg2_pairs(rule)
        return FN_EXTENT_PAIRS if pairs or fn_forms_pairs(rule) else FN_EXTENT_NONE

    @staticmethod
    def constants(call: RuleCall) raises -> List[String]:
        return rule_constants_of(LINALG_CONSTANTS, call)

    @staticmethod
    def inlines(rule: Int) -> Bool:
        return rule < MATRICES_FIRST

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule >= FN_RULE_LINALG2_FIRST:  # lane w916
            return fn_linalg2_rule(rule, call, r)
        return fn_linalg_rule(rule, call, r, extent)  # lane w921: a determinant's form (`fn_det_extent`)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule >= MATRICES_FIRST

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if rule >= FORMS_FIRST:
            fn_forms_outputs(rule, call, outputs, dims)
        else:
            fn_matrices_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return fn_forms_state(rule, call, s) if rule >= FORMS_FIRST else fn_matrices_state(rule, call, s)


def rule_rows_linalg(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the linalg rules to one question of the rule door (module note). Each operation as often as
    autograd/rule_door.mojo says; nothing per element."""
    if operation == RULE_OP_EXTENT:
        if not LinalgRules.holds(ask.rule):
            return False
        made.number = fn_det_extent(rule_record_names(ask)[], rule_record_outs(ask)[])
        return True
    if operation == RULE_OP_UNMET:
        if not LinalgRules.holds(ask.rule):
            return False
        made.text = fn_linalg2_unmet(ask.rule, rule_record_notices(ask)[])
        return True
    return rule_rows_of[LinalgRules](operation, ask, made)
