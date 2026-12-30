# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE ROTATIONS (lane w1110, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_rotations(operation, ask, made)`, the answers of the derivative rules of spatial.transform
(astro/rules_rotations.mojo, lane w1106: moved here from autograd/ with `git mv`), in the directory that holds the
functions' own rows (astro/function_rows_rotation.mojo, table mojolearn.rotation.functions.v1).

WHICH UNIT COMPILES IT: `rotations`, the one that holds that table (capi/split/unit_rotations.mojo answers SPLIT_OP_RULE
with this function); the single library calls it from autograd/rule_rows.mojo. No unit that holds a session compiles a
line of it, and the `rules` unit no longer does: an edit of a rotation's rule rebuilds this library alone.

WHAT IT ANSWERS: FIND (the one number of the family, 20500, as autograd/function_rules_stated.mojo found it for a
'spatial.transform.' name); BUILD, THE FRAME OF A RULE WRITTEN AS ITS FUNCTION'S OWN FORMULA
(autograd/function_rule_state.mojo HOW A FAMILY USES IT: the statements autograd/function_rules_stated.mojo
`fn_stated_rule` ran for this family, here whole: every argument stands where a statement reads it, then the backward's
side and the guard's), finished by autograd/function_rule_kit.mojo `rule_built` (no argument of a rotation is held
constant); WORDS. True: the question was this family's.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from core.member_dtypes import MEMBER_C64, MEMBER_C128
from autograd.function_node_words import FnGuard
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_built
from autograd.function_rule_state import STATED_NO_RULE, stated_close, stated_open, stated_reads_all
from autograd.program import OpsProgram
from autograd.rule_door import RuleAsk, RuleMade, RULE_OP_FIND, RULE_OP_BUILD, RULE_OP_WORDS
from astro.rules_rotations import ROTATIONS_FIRST, fn_rotations_find, fn_rotations_state, fn_rotations_words

#: the last number of the family's hundred (autograd/function_rules_stated.mojo: a hundred numbers a family from 20000 on)
comptime _ROTATIONS_LAST = ROTATIONS_FIRST + 99


def _stated(rule: Int, call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of the function's own formula into `r` (autograd/function_rules_stated.mojo `fn_stated_rule`, its
    statements for a rule of this family: it reads no other output of its function and no setting that is a tensor)."""
    if not stated_reads_all(call, True):
        return False
    var outputs = List[Int]()
    var dims = List[List[Int]]()
    for side in range(2):  # small-loop(the backward's program, then the guard's)
        var s = stated_open(call, r, side, outputs, dims)
        var y = fn_rotations_state(rule, call, s)
        if y < 0:
            return False
        try:
            stated_close(call, r, s, y)
        except e:
            if String(e).startswith(STATED_NO_RULE):
                return False  # (a function the formula calls has no derivative in what moves here)
            raise e^
    return True


def _build(ask: RuleAsk, mut made: RuleMade) raises:
    """RULE_OP_BUILD of a rotation's rule (autograd/rule_rows_rules.mojo `_build` and `_built`, their statements for a rule
    of the stated frame)."""
    var complex = ask.out_dtype == MEMBER_C64 or ask.out_dtype == MEMBER_C128
    var call = RuleCall(ask.name, ask.keys, ask.values, ask.array_keys, ask.array_inputs, ask.in_shapes, ask.in_ids,
                        ask.out_shape, ask.output, complex)
    call.door = ask.door  # a statement that calls another family's function asks through it
    call.arguments = ask.arguments.copy()  # lane w937: once per binding
    made.ruled = False
    if call.has_empty_list():
        return
    var build = RuleBuild(call, ask.needs)
    if not _stated(ask.rule, call, build):
        return
    var forward = OpsProgram()
    var backward = OpsProgram()
    var saved = List[Int]()
    var guard = FnGuard()
    var nothing = List[String]()
    var ruled = rule_built(call, build, nothing, ask.arguments, forward, backward, saved, guard)
    made.forward = forward^
    made.backward = backward^
    made.saved = saved^
    made.guard = guard^
    made.ruled = ruled


def rule_rows_rotations(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the rotations' rules to one question of the rule door (module note). Each operation as often as
    autograd/rule_door.mojo says; nothing per element."""
    if operation == RULE_OP_FIND:
        var rule = fn_rotations_find(ask.name)
        if rule < 0:
            return False
        made.rule = rule
        return True
    if operation == RULE_OP_BUILD:
        if ask.rule < ROTATIONS_FIRST or ask.rule > _ROTATIONS_LAST:
            return False
        _build(ask, made)
        return True
    if operation == RULE_OP_WORDS:
        made.text += fn_rotations_words(ask.name)
        return False
    return False
