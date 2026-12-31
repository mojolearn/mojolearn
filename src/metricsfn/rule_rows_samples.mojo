# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE STATISTICS (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_samples(operation, ask, made)`, the answers of the derivative rules of the statistics of samples and of
the laws of vectors and matrices, as autograd/rule_family.mojo asks a family for them.

  metricsfn/rules_stats.mojo         the summary statistics (8860 .. 8879)
  metricsfn/rules_samples.mojo       tests, correlations, shapes, order statistics, transforms, kernels, by their own formulas
                                     (20200 .. 20299)
  metricsfn/rules_matrix_laws.mojo   the laws of vectors and matrices, by their own formulas (20300 .. 20399)
  metricsfn/rules_mstats.mojo        the statistics of masked arrays, stats.mstats, by their own formulas (21270; lane w1241)
  metricsfn/rules_samples_further.mojo   probability plots, Shapiro and Wilk, Siegel, Tukey, one-sample Kolmogorov-Smirnov, bins,
                                     frequencies, a clipped sample, an empirical distribution read (22350)
  metricsfn/rules_samples_last.mojo  Dunnett, corrected p-values, Epps and Singleton, the cheapest transport, binomial and Poisson tails,
                                     Sobol' indices, goodness_of_fit, monte_carlo_test, fit, a covariance's parts (22351, 22352)
  metricsfn/rules_powers.mojo        preprocessing.power_transform (21114), stats.boxcox's and stats.yeojohnson's transforms and
                                     best lambda (metricsfn/rules_power_transform.mojo) column by column

WHICH UNIT COMPILES IT: `statfn`, which holds the tables of metricsfn/function_rows_f2a.mojo; it answers for the order statistics
of the unit `prepfn` too (mojolearn.array.order_stats.v1: quantile, percentile, median and their NaN forms) and for its
preprocessing.power_transform (capi/split/front/autograd/rule_rows.mojo `_beside`): the power transforms' rule is compiled once. The single library calls it from autograd/rule_rows.mojo. (The distributions' functions: metricsfn/rule_rows_laws.mojo.)

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_constants_of
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade, RULE_T_VALUES
from autograd.rule_family import RuleFamily, rule_rows_of
from metricsfn.rules_matrix_laws import (
    MATRIX_LAWS_FIRST, fn_matrix_laws_find, fn_matrix_laws_state, fn_matrix_laws_words,
)
from metricsfn.rules_mstats import MSTATS_RULE, fn_mstats_find, fn_mstats_state, fn_mstats_words
from metricsfn.rules_powers import POWERS_RULE, powers_state, powers_words
from metricsfn.rules_samples import SAMPLES_FIRST, fn_samples_find, fn_samples_state, fn_samples_words
from metricsfn.rules_samples_further import (
    FURTHER_RULE, fn_further_find, fn_further_outputs, fn_further_state, fn_further_words,
)
from metricsfn.rules_samples_last import (
    LAST_RULE, LAST_SETTINGS_RULE, fn_last_find, fn_last_outputs, fn_last_state, fn_last_words,
)
from metricsfn.rules_stats import FN_RULE_STATS_FIRST, FN_RULE_STATS_LAST, fn_stats_find, fn_stats_rule

comptime _MATRIX_LAWS_LAST = MATRIX_LAWS_FIRST + 99

#: THE ARGUMENTS AN ANSWER DOES NOT DEPEND ON (lane w906): a central moment of order 1, or of order 0, is a constant
comptime SAMPLE_CONSTANTS: StaticString = """
stats.moment|a
"""


struct SampleRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        var rule = fn_stats_find(name)
        if rule < 0:
            rule = fn_samples_find(name)
        if rule < 0:
            rule = fn_matrix_laws_find(name)
        if rule < 0:
            rule = fn_mstats_find(name)
        if rule < 0:
            rule = fn_further_find(name)
        if rule < 0:
            rule = fn_last_find(name)
        if rule < 0 and name == "preprocessing.power_transform":
            rule = POWERS_RULE
        return rule

    @staticmethod
    def holds(rule: Int) -> Bool:
        return ((rule >= FN_RULE_STATS_FIRST and rule <= FN_RULE_STATS_LAST)
                or (rule >= SAMPLES_FIRST and rule <= _MATRIX_LAWS_LAST) or rule == POWERS_RULE or rule == MSTATS_RULE
                or rule == FURTHER_RULE or rule == LAST_RULE or rule == LAST_SETTINGS_RULE)

    @staticmethod
    def traits(rule: Int) -> Int:
        return RULE_T_VALUES if rule == LAST_SETTINGS_RULE else 0

    @staticmethod
    def words(name: String) raises -> String:
        if fn_stats_find(name) >= 0:  # (a mean's weights are served too)
            return String(". Its rule gives gradients with respect to whichever of a and weights it takes")
        return (fn_samples_words(name) + fn_matrix_laws_words(name) + powers_words(name) + fn_mstats_words(name)
                + fn_further_words(name) + fn_last_words(name))

    @staticmethod
    def constants(call: RuleCall) raises -> List[String]:
        return rule_constants_of(SAMPLE_CONSTANTS, call)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return fn_stats_rule(rule, call, r)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule >= SAMPLES_FIRST

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        # (a setting of power_transform given as a tensor: the refusal names the setting)
        return not call.complex and stated_reads_all(call, rule != POWERS_RULE and rule != LAST_SETTINGS_RULE)

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if (call.name == "stats.boxcox" or call.name == "stats.yeojohnson") and call.output == 0 and call.at("lmbda") < 0:
            outputs.append(1)  # (the lambda the function chose)
            dims.append(List[Int]())
        elif rule == FURTHER_RULE:
            fn_further_outputs(call, outputs, dims)
        elif rule == LAST_RULE:
            fn_last_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if rule == POWERS_RULE:
            return powers_state(call, s)
        if rule == MSTATS_RULE:
            return fn_mstats_state(call, s)
        if rule == FURTHER_RULE:
            return fn_further_state(call, s)
        if rule == LAST_RULE or rule == LAST_SETTINGS_RULE:
            return fn_last_state(call, s)
        if rule >= MATRIX_LAWS_FIRST:
            return fn_matrix_laws_state(rule, call, s)
        return fn_samples_state(rule, call, s)


def rule_rows_samples(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the statistics' rules to one question of the rule door (module note)."""
    return rule_rows_of[SampleRules](operation, ask, made)
