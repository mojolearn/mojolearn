# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF LINEAR ALGEBRA (lane w1110, 2026-12-30; AGENTS.md "Where a body lives": "A derivative rule lives with
its operation, in that operation's family, and registers through the rule interface"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_linalg(operation, ask, made)`, the answers of the linalg functions' derivative rules
(decomposition/rules_linalg.mojo, lane w882, and decomposition/rules_linalg2.mojo, lane w916: both moved here from
autograd/ with `git mv`), in the directory that holds the functions' own rows (decomposition/function_rows_f3a.mojo,
function_rows_f3b.mojo and the others).

WHICH UNITS COMPILE IT: the two that hold a linalg function's entry table. `decomposition` (table
mojolearn.decomposition.functions.v1: solve, lstsq, inv, det, slogdet, cond, lu, lu_factor, lu_solve, null_space) and
`linalgfn` (mojolearn.linalg.functions.v1, .eig.v1, .tridiag.v1, .matrix.v1, .structured.v1: every other one). Each
answers SPLIT_OP_RULE with this function (capi/split/unit_decomposition.mojo, unit_linalgfn.mojo); the single library
calls it from autograd/rule_rows.mojo. No unit that holds a session compiles a line of it, and the `rules` unit no longer
does: an edit of a linalg rule rebuilds these two libraries and no other.

WHAT IT ANSWERS (each the statements autograd/rule_rows_rules.mojo held for these two modules, moved here):
  FIND     the rule's number (8820 .. 8839, 8900 .. 8929: these modules' own ranges, unchanged), FN_EXTENT_DET for a
           determinant, RULE_T_PAIRS and FN_EXTENT_PAIRS for expm and solve_sylvester, RULE_T_WARNED for the second
           module's rules (a matrix equation whose own call warned)
  BUILD    the rule, finished by autograd/function_rule_kit.mojo `rule_built` with this family's own lines of THE
           ARGUMENTS AN ANSWER DOES NOT DEPEND ON (LINALG_CONSTANTS)
  INLINE   the same for a statement of another rule that calls a linalg function (`s.call("linalg.eigh", ..)`)
  EXTENT   the form of a determinant's cofactors, from the call's own host answer
  UNMET    a matrix equation whose call says it moved the coefficients
  WORDS    what a refusal adds for a linalg name
True: the question was this family's (a FIND or an INLINE that found, a number of its ranges); False: another's.

CARE: as the door's note says of each operation; one direct call into the two modules, as the table made. State: none.
Unsafe memory operations: none of its own (the call's record is read through autograd/rule_door.mojo `rule_record_*`)."""
from core.member_dtypes import MEMBER_C64, MEMBER_C128
from autograd.function_node_words import FnGuard, FN_EXTENT_DET, FN_EXTENT_PAIRS
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_built, rule_constants_of, rule_inline_made
from autograd.program import OpsProgram
from autograd.rule_door import (
    RuleAsk, RuleMade, RULE_OP_FIND, RULE_OP_BUILD, RULE_OP_INLINE, RULE_OP_EXTENT, RULE_OP_UNMET, RULE_OP_WORDS,
    RULE_T_PAIRS, RULE_T_WARNED, rule_record_names, rule_record_outs, rule_record_notices,
)
from decomposition.rules_linalg import (
    FN_RULE_LINALG_FIRST, FN_RULE_DET, fn_linalg_find, fn_linalg_rule, fn_linalg_words, fn_det_extent,
)
from decomposition.rules_linalg2 import (
    FN_RULE_LINALG2_FIRST, FN_RULE_LINALG2_LAST, fn_linalg2_find, fn_linalg2_rule, fn_linalg2_pairs, fn_linalg2_words,
    fn_linalg2_unmet,
)

#: the last number of the first module's range (autograd/function_rules_linear.mojo's begin at 8840)
comptime _LINALG_LAST = 8839

#: THE ARGUMENTS AN ANSWER DOES NOT DEPEND ON (lane w906; autograd/rule_rows_rules.mojo RULE_CONSTANTS, whose three lines
#: of linear algebra these are): the singular values lstsq answers are those of `a`; the sign of a determinant; the
#: exponential expm_frechet answers beside its derivative does not move with E
comptime LINALG_CONSTANTS: StaticString = """
linalg.lstsq#3|b
linalg.slogdet|a
linalg.expm_frechet|E
"""


def rule_linalg_holds(rule: Int) -> Bool:
    """Whether `rule` is a number of this family's two ranges."""
    return ((rule >= FN_RULE_LINALG_FIRST and rule <= _LINALG_LAST)
            or (rule >= FN_RULE_LINALG2_FIRST and rule <= FN_RULE_LINALG2_LAST))


def _find(name: String) -> Int:
    var rule = fn_linalg_find(name)
    if rule < 0:
        rule = fn_linalg2_find(name)  # lane w916
    return rule


def _call_of(ask: RuleAsk, complex: Bool) -> RuleCall:
    """The call a BUILD or an INLINE question describes, with the door a statement of the rule asks another family's
    rule through."""
    var call = RuleCall(ask.name, ask.keys, ask.values, ask.array_keys, ask.array_inputs, ask.in_shapes, ask.in_ids,
                        ask.out_shape, ask.output, complex)
    call.door = ask.door
    return call^


def _build(ask: RuleAsk, mut made: RuleMade) raises:
    """RULE_OP_BUILD of a rule of this family (autograd/rule_rows_rules.mojo `_build` and `_built`, their statements for
    these two modules)."""
    var rule = ask.rule
    var complex = ask.out_dtype == MEMBER_C64 or ask.out_dtype == MEMBER_C128
    var call = _call_of(ask, complex)
    call.arguments = ask.arguments.copy()  # lane w937: once per binding
    var pairs = rule >= FN_RULE_LINALG2_FIRST and fn_linalg2_pairs(rule)
    if ask.extent != 0 and pairs:
        # lane w1026 (`extent`: bit i for an input that holds complex numbers as pairs; `RuleCall.in_complex`)
        for i in range(min(len(ask.in_shapes), 62)):  # small-loop(the node's inputs)
            call.in_complex[i] = ((ask.extent >> i) & 1) != 0
    made.ruled = False
    if call.has_empty_list():
        return
    var build = RuleBuild(call, ask.needs)
    var ruled: Bool
    if rule >= FN_RULE_LINALG2_FIRST:  # lane w916
        ruled = fn_linalg2_rule(rule, call, build)
    else:
        ruled = fn_linalg_rule(rule, call, build, ask.extent)  # lane w921: a determinant's form (`fn_det_extent`)
    if not ruled:
        return
    var forward = OpsProgram()
    var backward = OpsProgram()
    var saved = List[Int]()
    var guard = FnGuard()
    ruled = rule_built(call, build, rule_constants_of(LINALG_CONSTANTS, call), ask.arguments, forward, backward, saved,
                       guard)
    made.forward = forward^
    made.backward = backward^
    made.saved = saved^
    made.guard = guard^
    made.ruled = ruled


def _inline(ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """RULE_OP_INLINE of a linalg function a statement calls (autograd/rule_rows_rules.mojo `_inline`, its linalg branch).
    True: this family has a rule for the name (ruled, or not for an array that moves: `made.text` names it)."""
    var rule = _find(ask.name)
    if rule < 0:
        return False
    var call = _call_of(ask, False)
    var build = RuleBuild(call, ask.needs)
    build.backward.tail = ask.tail.copy()
    var ruled: Bool
    if rule >= FN_RULE_LINALG2_FIRST:
        ruled = fn_linalg2_rule(rule, call, build)
    else:
        ruled = fn_linalg_rule(rule, call, build)
    made.ruled = False
    if not ruled:
        return False
    var forward = OpsProgram()
    var backward = OpsProgram()
    var saved = List[Int]()
    var condition = OpsProgram()
    var condition_words = String("")
    var left_out = String("")
    if not rule_inline_made(call, build, forward, backward, saved, condition, condition_words, left_out):
        made.text = String(" in '") + left_out + "'"
        return True
    var guard = FnGuard()
    guard.text = condition_words^
    swap(guard.program, condition)
    made.forward = forward^
    made.backward = backward^
    made.saved = saved^
    made.guard = guard^
    made.ruled = True
    return True


def rule_rows_linalg(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the linalg rules to one question of the rule door (module note). Each operation as often as
    autograd/rule_door.mojo says; nothing per element."""
    if operation == RULE_OP_FIND:
        var rule = _find(ask.name)
        if rule < 0:
            return False
        made.rule = rule
        var traits = 0
        if rule == FN_RULE_DET:
            made.number = FN_EXTENT_DET
        elif rule >= FN_RULE_LINALG2_FIRST and fn_linalg2_pairs(rule):
            traits |= RULE_T_PAIRS
            made.number = FN_EXTENT_PAIRS
        if rule >= FN_RULE_LINALG2_FIRST:
            traits |= RULE_T_WARNED  # (a matrix equation whose call warned: `fn_linalg2_unmet`, "" for the rest)
        made.traits = traits
        return True
    if operation == RULE_OP_BUILD:
        if not rule_linalg_holds(ask.rule):
            return False
        _build(ask, made)
        return True
    if operation == RULE_OP_INLINE:
        if not ask.name.startswith("linalg."):
            return False
        return _inline(ask, made)
    if operation == RULE_OP_EXTENT:
        if not rule_linalg_holds(ask.rule):
            return False
        made.number = fn_det_extent(rule_record_names(ask)[], rule_record_outs(ask)[])
        return True
    if operation == RULE_OP_UNMET:
        if not rule_linalg_holds(ask.rule):
            return False
        made.text = fn_linalg2_unmet(ask.rule, rule_record_notices(ask)[])
        return True
    if operation == RULE_OP_WORDS:
        if ask.name.startswith("linalg."):
            made.text += fn_linalg_words(ask.name) + fn_linalg2_words(ask.name)  # lane w916 (each "" for the other's)
        return False
    return False
