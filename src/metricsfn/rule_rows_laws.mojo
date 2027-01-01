# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE DISTRIBUTIONS (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_laws(operation, ask, made)`, the answers of the derivative rules of 'stats.<law>.<function>', as
autograd/rule_family.mojo asks a family for them.

  metricsfn/rules_laws.mojo                           the density, the mass, the distribution functions (`fn_law_programs`),
                                                      over the rows of metricsfn/rules_laws_table.mojo
  metricsfn/rules_quantiles.mojo                      ppf, isf, mean, var, std, entropy, median, support, interval, stats
                                                      (8950 .. 8959)
  metricsfn/rules_poisson_binom.mojo                  the Poisson binomial law in its probabilities (8992)
  metricsfn/rules_likelihood.mojo                     nnlf, moment, expect and fit, by their own formulas (20000 .. 20099)
  metricsfn/rules_discrete.mojo                       cdf, sf, mean, var, std and stats of the discrete laws, by their own
                                                      formulas (20100 .. 20109)
  metricsfn/rules_series.mojo                         the densities that are a sum or an integral: landau, levy_stable, ksone, kstwo,
                                                      studentized_range, and Wallenius' mass (20110)
  metricsfn/rules_series_fit.mojo                     the fits of the first five of those, for rules_likelihood.mojo
  metricsfn/rules_objects.mojo                        the distribution objects: stats.distribution_* in their arguments and in the
                                                      law's numbers, and what makes a law (20120)

WHICH UNIT COMPILES IT: `statfit` alone. The laws' tables lie in seven units: tails, tailsmore, tailslast (their densities,
distribution functions and quantiles), dists, distsmore, distslast (their summaries), cut between them by a law's code
(core/law_ranges.mojo), and statfit (fit and nnlf). A rule is a body of all of a law's functions, so one of the seven answers
for every one (capi/split/front/autograd/rule_rows.mojo `_beside`), and an edit of a law's rule rebuilds one library and not
seven. The single library calls it from autograd/rule_rows.mojo.

THE FIRST TWO WRITE THEIR PROGRAMS THEMSELVES, over an expression's graph, and not through a `RuleBuild`: this module answers
BUILD and INLINE for them (`_direct`).

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_node_words import FnGuard
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.program import OpsProgram
from autograd.rule_door import RuleAsk, RuleMade, RULE_OP_BUILD, RULE_OP_INLINE
from autograd.rule_family import RuleFamily, family_call, family_opened, rule_rows_of
from core.member_dtypes import MEMBER_C64, MEMBER_C128
from metricsfn.rules_discrete import DISCRETE_FIRST, fn_discrete_find, fn_discrete_state, fn_discrete_words
from metricsfn.rules_laws import fn_law_programs, fn_law_refusal, fn_law_rule
from metricsfn.rules_likelihood import (
    LIKELIHOOD_FIRST, fn_likelihood_find, fn_likelihood_outputs, fn_likelihood_state, fn_likelihood_words,
)
from metricsfn.rules_poisson_binom import fn_poisson_binom_find, fn_poisson_binom_rule, fn_poisson_binom_words
from metricsfn.rules_quantiles import (
    FN_RULE_QUANTILES, FN_RULE_QUANTILES_LAST, fn_quantile_find, fn_quantile_programs, fn_quantile_words,
)
from metricsfn.rules_objects import OBJECTS_RULE, fn_objects_find, fn_objects_state, fn_objects_words
from metricsfn.rules_series import SERIES_RULE, fn_series_find, fn_series_state, fn_series_words

#: the laws' rows from here (lane w881): this number, plus `fn_law_rule`'s
comptime FN_RULE_LAW = 2000000
#: the Poisson binomial law's number (audit w1106j: it was 8873, inside the statistics' range, 8860 .. 8879)
comptime POISSON_BINOM_RULE = 8992
comptime _DISCRETE_LAST = DISCRETE_FIRST + 99


def _is_direct(rule: Int) -> Bool:
    return rule >= FN_RULE_LAW or (rule >= FN_RULE_QUANTILES and rule <= FN_RULE_QUANTILES_LAST)


struct LawRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if not name.startswith("stats."):
            return -1
        var series = fn_series_find(name)  # (before the laws' rows, which say "none" of these densities)
        if series >= 0:
            return series
        var row = fn_law_rule(name)
        if row >= 0:
            return FN_RULE_LAW + row
        if fn_poisson_binom_find(name) >= 0:
            return POISSON_BINOM_RULE
        var rule = fn_quantile_find(name)  # lane w915
        if rule < 0:
            rule = fn_likelihood_find(name)  # lane w1106
        if rule < 0:
            rule = fn_discrete_find(name)
        if rule < 0:
            rule = fn_objects_find(name)
        return rule

    @staticmethod
    def first_alone(name: String) raises -> Bool:
        # lane w1439 (audit w1430, T8): the densities that are a sum or an integral (metricsfn/rules_series.mojo: landau,
        # levy_stable, ksone, kstwo, studentized_range): the rule's guard bounds the slope's error and says nothing of
        # a curvature. Wallenius' mass, the same module's, is a finite expression and is not one of them
        if not name.startswith("stats.") or name.find("wallenius") >= 0:
            return False
        return fn_series_find(name) >= 0

    @staticmethod
    def holds(rule: Int) -> Bool:
        return (_is_direct(rule) or rule == POISSON_BINOM_RULE
                or (rule >= LIKELIHOOD_FIRST and rule <= _DISCRETE_LAST))

    @staticmethod
    def words(name: String) raises -> String:
        if not name.startswith("stats."):
            return String("")
        if fn_series_find(name) >= 0:
            return fn_series_words(name)
        return (fn_law_refusal(name) + fn_quantile_words(name) + fn_likelihood_words(name) + fn_discrete_words(name)
                + fn_poisson_binom_words(name) + fn_objects_words(name))

    @staticmethod
    def inlines(rule: Int) -> Bool:
        # (a sum over Wallenius' masses, a likelihood of a law whose density is an integral)
        return rule == SERIES_RULE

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
        if rule == SERIES_RULE:
            return fn_series_state(call, s)
        if rule == OBJECTS_RULE:
            return fn_objects_state(call, s)
        return fn_discrete_state(rule, call, s) if rule >= DISCRETE_FIRST else fn_likelihood_state(rule, call, s)


def _direct(rule: Int, ask: RuleAsk, called: Bool, mut made: RuleMade) raises:
    """A density's, a distribution function's or a quantile's rule (module note): its programs and its guard. `called`: a
    statement of another rule calls the function (RULE_OP_INLINE), whose arrays are real and all given."""
    var forward = OpsProgram()
    family_opened(ask, forward)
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
            return rule_rows_of[LawRules](operation, ask, made)
        _direct(rule, ask, True, made)
        return made.ruled
    return rule_rows_of[LawRules](operation, ask, made)
