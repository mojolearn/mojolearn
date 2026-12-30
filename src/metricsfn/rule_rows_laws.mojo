# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE DISTRIBUTIONS (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_laws(operation, ask, made)`, the answers of the derivative rules of 'stats.<law>.<function>', as
autograd/rule_family.mojo asks a family for them.

  the density, the mass, the distribution functions   autograd/function_rules_expr.mojo `fn_law_programs` over the rows of
                                                      function_rules_laws.mojo (the differentiator's own vocabulary)
  metricsfn/rules_quantiles.mojo                      ppf, isf, mean, var, std, entropy, median, support, interval, stats
                                                      (8950 .. 8959)
  metricsfn/rules_poisson_binom.mojo                  the Poisson binomial law in its probabilities (8873)
  metricsfn/rules_likelihood.mojo                     nnlf, moment, expect and fit, by their own formulas (20000 .. 20099)
  metricsfn/rules_discrete.mojo                       cdf, sf, mean, var, std and stats of the discrete laws, by their own
                                                      formulas (20100 .. 20199)

WHICH UNITS COMPILE IT: those that hold a table of the laws' functions. tails, tailsmore, tailslast (their densities,
distribution functions and quantiles), dists, distsmore, distslast (their summaries) and statfit (fit and nnlf). A law's
functions are cut between them by its code (core/law_ranges.mojo), so each answers for every law. The single library calls it
from autograd/rule_rows.mojo.

THE FIRST TWO WRITE THEIR PROGRAMS THEMSELVES, over an expression's graph, and not through a `RuleBuild`: this module answers
BUILD and INLINE for them (`_direct`).

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_node_words import FnGuard
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.function_rules_build import rule_input, rule_output
from autograd.function_rules_expr import fn_law_programs, fn_law_rule, fn_rule_words
from autograd.program import OpsProgram
from autograd.rule_door import RuleAsk, RuleMade, RULE_OP_BUILD, RULE_OP_INLINE
from autograd.rule_family import RuleFamily, family_call, rule_rows_of
from core.member_dtypes import MEMBER_C64, MEMBER_C128
from metricsfn.rules_discrete import DISCRETE_FIRST, fn_discrete_find, fn_discrete_state, fn_discrete_words
from metricsfn.rules_likelihood import (
    LIKELIHOOD_FIRST, fn_likelihood_find, fn_likelihood_outputs, fn_likelihood_state, fn_likelihood_words,
)
from metricsfn.rules_poisson_binom import FN_RULE_POISSON_BINOM, fn_poisson_binom_find, fn_poisson_binom_rule
from metricsfn.rules_quantiles import (
    FN_RULE_QUANTILES, FN_RULE_QUANTILES_LAST, fn_quantile_find, fn_quantile_programs, fn_quantile_words,
)

#: the laws' rows from here (lane w881): this number, plus `fn_law_rule`'s
comptime FN_RULE_LAW = 2000000
comptime _DISCRETE_LAST = DISCRETE_FIRST + 99


def _is_direct(rule: Int) -> Bool:
    return rule >= FN_RULE_LAW or (rule >= FN_RULE_QUANTILES and rule <= FN_RULE_QUANTILES_LAST)


struct LawRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if not name.startswith("stats."):
            return -1
        var row = fn_law_rule(name)
        if row >= 0:
            return FN_RULE_LAW + row
        var rule = fn_poisson_binom_find(name)
        if rule < 0:
            rule = fn_quantile_find(name)  # lane w915
        if rule < 0:
            rule = fn_likelihood_find(name)  # lane w1106
        if rule < 0:
            rule = fn_discrete_find(name)
        return rule

    @staticmethod
    def holds(rule: Int) -> Bool:
        return (_is_direct(rule) or rule == FN_RULE_POISSON_BINOM
                or (rule >= LIKELIHOOD_FIRST and rule <= _DISCRETE_LAST))

    @staticmethod
    def words(name: String) raises -> String:
        if not name.startswith("stats."):
            return String("")
        return fn_rule_words(name) + fn_quantile_words(name) + fn_likelihood_words(name) + fn_discrete_words(name)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return fn_poisson_binom_rule(call, r)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule >= LIKELIHOOD_FIRST and rule <= _DISCRETE_LAST

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        # (a law's statements read a number of the call as a number: `stated_number`)
        return not call.complex

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if rule >= DISCRETE_FIRST:
            return
        outputs = fn_likelihood_outputs(rule, call)
        for _ in range(len(outputs)):  # small-loop(a fit's parameters)
            dims.append(List[Int]())

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return fn_discrete_state(rule, call, s) if rule >= DISCRETE_FIRST else fn_likelihood_state(rule, call, s)


def _direct(rule: Int, ask: RuleAsk, called: Bool, mut made: RuleMade) raises:
    """A density's, a distribution function's or a quantile's rule (module note): its programs and its guard. `called`: a
    statement of another rule calls the function (RULE_OP_INLINE), whose arrays are real and all given."""
    # the forward every such rule starts from: the node's inputs in order, then the function's output, which it answers
    var forward = OpsProgram()
    var n = len(ask.in_shapes)
    for i in range(n):  # small-loop(the node's inputs)
        rule_input(forward, ask.in_shapes[i], ask.in_ids[i])
    rule_input(forward, ask.out_shape, False)
    rule_output(forward, n, ask.out_shape)
    var backward = OpsProgram()
    var saved = List[Int]()
    var guard = FnGuard()
    var ruled = False
    if rule >= FN_RULE_LAW:
        ruled = fn_law_programs(ask.name, ask.keys, ask.values, ask.array_keys, ask.array_inputs, ask.in_shapes, ask.in_ids,
                                ask.needs, ask.out_shape, forward, backward, saved)
    else:
        var complex = not called and (ask.out_dtype == MEMBER_C64 or ask.out_dtype == MEMBER_C128)
        var call = family_call(ask, complex)
        if not called:
            call.arguments = ask.arguments.copy()
        if called or not call.has_empty_list():
            ruled = fn_quantile_programs(rule, call, ask.needs, forward, backward, saved, guard)
    made.forward = forward^
    made.backward = backward^
    made.saved = saved^
    made.guard = guard^
    made.ruled = ruled


def rule_rows_laws(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the distributions' rules to one question of the rule door (module note)."""
    if operation == RULE_OP_BUILD and _is_direct(ask.rule):
        _direct(ask.rule, ask, False, made)
        return True
    if operation == RULE_OP_INLINE:
        var rule = LawRules.find(ask.name)
        if not _is_direct(rule):
            return False
        _direct(rule, ask, True, made)
        return made.ruled
    return rule_rows_of[LawRules](operation, ask, made)
