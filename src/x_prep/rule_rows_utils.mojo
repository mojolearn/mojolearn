# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF utils AND THE PREPROCESSING FUNCTIONS (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE):
`rule_rows_utils(operation, ask, made)`, the answers of the derivative rules of utils, as autograd/rule_family.mojo asks a
family for them.

  x_prep/rules_sparsefuncs.mojo   utils.sparsefuncs, each the function's own formula (21740)
  x_prep/rules_extmath.mojo       utils.extmath's dense maps (8971), but softmax (special's table: signal/
                                  rules_special_written.mojo) and fast_logdet (decomposition's: rule_rows_logdet.mojo)
  x_prep/rules_columns.mojo       feature_selection's scores, preprocessing.robust_scale, utils.safe_sqr (21100)
  x_prep/rules_marker_genes.mojo  rank_genes_groups (21752)
  x_prep/rules_quantiles.mojo     preprocessing.quantile_transform (21794)
  x_prep/rules_scales.mojo        preprocessing.scale, minmax_scale, maxabs_scale, normalize, add_dummy_feature (8964)
  x_prep/rules_weights.mojo       utils.extmath.weighted_mode's score, utils.compute_class_weight (22344)

WHICH UNIT COMPILES IT: `prepfn`, the one that holds mojolearn.utils.functions.v1 (x_prep/function_rows_utils.mojo) and
mojolearn.preprocessing.functions.v1 (metricsfn/function_rows_prep_fn.mojo), but for power_transform, whose rule is the statistics'
transforms' (the unit `statfn`: metricsfn/rules_powers.mojo); the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_node_words import FN_EXTENT_NONE, FN_EXTENT_PARTS
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_parts import COLUMNS_FIRST
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade, RULE_T_PARTS
from autograd.rule_family import RuleFamily, rule_rows_of
from x_prep.rules_columns import TABLE_COLUMNS_FIRST, table_columns_find, table_columns_state, table_columns_words
from x_prep.rules_marker_genes import MARKER_GENES, markers_find, markers_outputs, markers_state, markers_words
from x_prep.rules_extmath import FN_RULE_EXTMATH, fn_extmath_find, fn_extmath_rule, fn_extmath_words
from x_prep.rules_quantiles import QUANTILES_RULE, quantiles_state, quantiles_words
from x_prep.rules_scales import SCALES_RULE, scales_find, scales_rule, scales_words
from x_prep.rules_sparsefuncs import columns_find, columns_outputs, columns_state, columns_words
from x_prep.rules_weights import WEIGHTS_RULE, weights_find, weights_outputs, weights_state, weights_words


struct UtilsRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        var rule = fn_extmath_find(name)
        if rule < 0:
            rule = table_columns_find(name)
        if rule < 0:
            rule = markers_find(name)
        if rule < 0 and name == "preprocessing.quantile_transform":
            rule = QUANTILES_RULE
        if rule < 0:
            rule = scales_find(name)
        if rule < 0:
            rule = weights_find(name)
        return rule if rule >= 0 else columns_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return (rule == COLUMNS_FIRST or rule == FN_RULE_EXTMATH or rule == TABLE_COLUMNS_FIRST or rule == MARKER_GENES
                or rule == QUANTILES_RULE or rule == SCALES_RULE or rule == WEIGHTS_RULE)

    @staticmethod
    def words(name: String) raises -> String:
        return (columns_words(name) + fn_extmath_words(name) + table_columns_words(name) + markers_words(name)
                + quantiles_words(name) + scales_words(name) + weights_words(name))

    @staticmethod
    def traits(rule: Int) -> Int:
        return RULE_T_PARTS if rule == COLUMNS_FIRST else 0

    @staticmethod
    def extent_kind(rule: Int) -> Int:
        return FN_EXTENT_PARTS if rule == COLUMNS_FIRST else FN_EXTENT_NONE

    @staticmethod
    def inlines(rule: Int) -> Bool:
        return rule == FN_RULE_EXTMATH

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return scales_rule(call, r) if rule == SCALES_RULE else fn_extmath_rule(call, r)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule != FN_RULE_EXTMATH and rule != SCALES_RULE

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        # (a setting given as a tensor: a score of the columns has no rule then; the others' refusal names the setting)
        return stated_reads_all(call, rule == TABLE_COLUMNS_FIRST or rule == WEIGHTS_RULE)

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if rule == COLUMNS_FIRST:
            columns_outputs(call, outputs, dims)
        elif rule == MARKER_GENES:
            markers_outputs(call, outputs, dims)
        elif rule == WEIGHTS_RULE:
            weights_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if rule == TABLE_COLUMNS_FIRST:
            return table_columns_state(call, s)
        if rule == QUANTILES_RULE:
            return quantiles_state(call, s)
        if rule == WEIGHTS_RULE:
            return weights_state(call, s)
        return markers_state(call, s) if rule == MARKER_GENES else columns_state(call, s)


def rule_rows_utils(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of utils' rules to one question of the rule door (module note)."""
    return rule_rows_of[UtilsRules](operation, ask, made)
