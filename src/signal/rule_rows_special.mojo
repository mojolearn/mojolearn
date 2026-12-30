# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE SPECIAL FUNCTIONS (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE
RULE INTERFACE): `rule_rows_special(operation, ask, made)`, the answers of the derivative rules of special, as
autograd/rule_family.mojo asks a family for them.

  logsumexp, softmax, log_softmax       the kernels of the session's own operations' backward (autograd/row_adjoint.mojo;
                                        logsumexp's `b` and return_sign have no rule)
  the elementwise functions             autograd/function_rules_expr.mojo `fn_special_programs` over the rows of
                                        function_rules_special.mojo (the differentiator's own vocabulary: an expression of
                                        any family may name a special function)
  signal/rules_orders.mojo              a complex answer, or one for every order (20600)
  signal/rules_special_written.mojo     voigt_profile, zetac, sph_harm_y; utils.extmath.softmax
  signal/rules_running.mojo             cumsum, cumprod (8963), whose table is this unit's too

WHICH UNIT COMPILES IT: `special`, which holds the tables of signal/function_rows_special*.mojo; it answers for the functions of
the unit `tails` too (mojolearn.special.tails.v1: betainc .. gdtrc; capi/split/front/autograd/rule_rows.mojo `_beside`). The
single library calls it from autograd/rule_rows.mojo.

THE FIRST TWO WRITE THEIR PROGRAMS THEMSELVES, over an expression's graph or as one node, and not through a `RuleBuild`: this
module answers BUILD for them (`_direct`). A statement of another rule differentiates an elementwise special function by its
row, without asking (autograd/function_rule_state.mojo).

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from core.member_dtypes import MEMBER_C64, MEMBER_C128
from core.member_schema_types import SCHEMA_VALUE_NONE
from autograd.function_node_words import FnGuard
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.function_rules_expr import fn_row_programs, fn_special_programs, fn_special_rule, fn_special_words
from autograd.nn_cbw import _split_nodes
from autograd.program import OpsProgram
from autograd.rule_door import RuleAsk, RuleMade, RULE_OP_BUILD
from autograd.rule_family import RuleFamily, family_opened, rule_rows_of
from autograd.rule_op_words import ROW_ADJOINT_LOGSUMEXP
from signal.rules_orders import ORDERS_FIRST, fn_orders_find, fn_orders_outputs, fn_orders_state, fn_orders_words
from signal.rules_running import RUNNING_RULE, running_rule
from signal.rules_special_written import (
    FN_RULE_HARMONIC, FN_RULE_SOFTMAX, FN_RULE_VOIGT, FN_RULE_ZETAC, fn_special_written_find, fn_special_written_rule,
    fn_special_written_words,
)

comptime FN_RULE_LOGSUMEXP = 0
#: the elementwise functions' rows from here (lane w881): this number, plus `fn_special_rule`'s
comptime FN_RULE_SPECIAL = 1000000
comptime _SPECIAL_LAST = 1999999


def _is_direct(rule: Int) -> Bool:
    return rule == FN_RULE_LOGSUMEXP or (rule >= FN_RULE_SPECIAL and rule <= _SPECIAL_LAST)


def _is_written(rule: Int) -> Bool:
    return rule == FN_RULE_HARMONIC or rule == FN_RULE_VOIGT or rule == FN_RULE_ZETAC or rule == FN_RULE_SOFTMAX


struct SpecialRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name == "cumsum" or name == "cumprod":
            return RUNNING_RULE
        if not name.startswith("special."):
            return fn_special_written_find(name)  # (utils.extmath.softmax, whose table is special's; -1 for the rest)
        if name == "special.logsumexp":
            return FN_RULE_LOGSUMEXP
        var row = fn_special_rule(name)
        if row >= 0:
            return FN_RULE_SPECIAL + row
        var rule = fn_special_written_find(name)
        return rule if rule >= 0 else fn_orders_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return _is_direct(rule) or _is_written(rule) or rule == ORDERS_FIRST or rule == RUNNING_RULE

    @staticmethod
    def words(name: String) raises -> String:
        if not name.startswith("special."):
            return fn_special_written_words(name)
        return fn_special_words(name) + fn_special_written_words(name) + fn_orders_words(name)

    @staticmethod
    def inlines(rule: Int) -> Bool:
        return _is_written(rule)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return running_rule(call, r) if rule == RUNNING_RULE else fn_special_written_rule(rule, call, r)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule == ORDERS_FIRST

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        fn_orders_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return fn_orders_state(rule, call, s)


def _logsumexp(ask: RuleAsk, mut forward: OpsProgram, mut backward: OpsProgram, mut saved: List[Int]) raises -> Bool:
    """special.logsumexp(a, axis, keepdims): the gradient of a is g times softmax(a) along the reduced axes, by the kernels
    of the session's own logsumexp (autograd/row_adjoint.mojo): 0 on a line whose sum is infinite or not a number. No rule
    (False): weights `b`, return_sign, a scalar a."""
    if ask.output != 0 or ask.out_dtype == MEMBER_C64 or ask.out_dtype == MEMBER_C128:
        return False
    if len(ask.in_shapes) != 1 or len(ask.array_keys) != 1 or ask.array_keys[0] != "a" or ask.in_ids[0]:
        return False
    for k in range(len(ask.keys)):  # small-loop(the node's named values)
        if ask.keys[k] == "return_sign" and ask.values[k].kind != SCHEMA_VALUE_NONE and ask.values[k].integer != 0:
            return False
    return fn_row_programs(ROW_ADJOINT_LOGSUMEXP, ask.keys, ask.values, ask.in_shapes, ask.out_shape, forward, backward, saved)


def _direct(ask: RuleAsk, mut made: RuleMade) raises:
    """RULE_OP_BUILD of logsumexp or of an elementwise function (module note): its programs and its guard."""
    # (the four are locals, handed to `made` whole at the end: one mutable borrow of `made` at a time)
    var forward = OpsProgram()
    var backward = OpsProgram()
    var saved = List[Int]()
    var guard = FnGuard()
    family_opened(ask, forward)
    var ruled = False
    if ask.rule == FN_RULE_LOGSUMEXP:
        ruled = _logsumexp(ask, forward, backward, saved)
    else:
        # lane w893: the rule's guard, where a finite value has no derivative (function_rules_special.mojo SPECIAL_GUARDS)
        var condition = OpsProgram()
        var words = String("")
        ruled = fn_special_programs(ask.name, ask.keys, ask.values, ask.array_keys, ask.array_inputs, ask.in_shapes,
                                    ask.in_ids, ask.needs, ask.output, ask.out_dtype, ask.out_shape, forward,
                                    backward, saved, condition, words)
        if ruled and words.byte_length() > 0:
            guard.text = words^
            swap(guard.program, condition)
            _split_nodes(guard.program, guard.ints, guard.fs)
    made.forward = forward^
    made.backward = backward^
    made.saved = saved^
    made.guard = guard^
    made.ruled = ruled


def rule_rows_special(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the special functions' rules to one question of the rule door (module note)."""
    if operation == RULE_OP_BUILD and _is_direct(ask.rule):
        _direct(ask, made)
        return True
    return rule_rows_of[SpecialRules](operation, ask, made)
