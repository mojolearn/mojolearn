# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE PREPROCESSING AND SELECTION CLASSES (lane w1110e; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE
RULE INTERFACE): `rule_rows_transformers(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the
methods | the form | the fitted attribute | the parameters | the link). The forms `curve`, `polynomial` and `splines` and the
statements sinh, unpowered and named are x_prep/rules_transformers.mojo's; the others are every family's.
RobustScaler.fit_transform is beside the function whose formula it is (x_prep/rule_rows_robust.mojo, unit prepfn).

WHICH UNIT COMPILES IT: `prepsel`, which holds the member families PREP and SELECT (tools/ops/capi_units.json); the functions of
preprocessing are the unit prepfn's (x_prep/rule_rows_utils.mojo). The single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade
from x_prep.rules_fitted_tables import fitted_table_state, fitted_table_words
from x_prep.rules_quantiles import quantile_map_reads, quantile_map_state, quantile_map_words
from x_prep.rules_transformers import (
    curve_rule, polynomial_rule, splines_rule, transformer_reads, transformer_state,
)

comptime TRANSFORMER_LINES: StaticString = """
MaxAbsScaler.transform|over|scale_|clip|
MaxAbsScaler.inverse_transform|times|scale_||
MaxAbsScaler.fit_transform|scaled|||largest
RobustScaler.transform|over|scale_|with_scaling|
RobustScaler.inverse_transform|times|scale_|with_scaling|
ClippedStandardScaler.transform|over|scale_|max_value,zero_center|
VarianceThreshold.transform,SelectKBest.transform,SelectPercentile.transform,SelectFpr.transform,SelectFdr.transform,SelectFwe.transform,GenericUnivariateSelect.transform|matrix|||identity
VarianceThreshold.inverse_transform,SelectKBest.inverse_transform,SelectPercentile.inverse_transform,SelectFpr.inverse_transform,SelectFdr.inverse_transform,SelectFwe.inverse_transform,GenericUnivariateSelect.inverse_transform|matrix|||identity
VarianceThreshold.fit_transform,SelectKBest.fit_transform,SelectPercentile.fit_transform,SelectFpr.fit_transform,SelectFdr.fit_transform,SelectFwe.fit_transform,GenericUnivariateSelect.fit_transform|stated|||chosen
SimpleImputer.transform|matrix||missing_values|kept
RegressOut.transform|same|||
Log1pTransformer.transform,Log1pTransformer.fit_transform|curve||base|log1p
ArcsinhTransformer.transform,ArcsinhTransformer.fit_transform|curve||cofactor|asinh
ArcsinhTransformer.inverse_transform|stated||cofactor|sinh
PowerTransformer.transform|curve||method,standardize,#anchor_|power
PowerTransformer.inverse_transform|stated||method,standardize,#anchor_|unpowered
Normalizer.transform,Normalizer.fit_transform|curve||norm|norm
TotalCountNormalizer.transform|curve||exclude_highly_expressed|total
PolynomialFeatures.transform|polynomial||degree|
SplineTransformer.transform|splines||degree,extrapolation,include_bias,handle_missing,#bsplines_|
FunctionTransformer.transform,FunctionTransformer.fit_transform|stated||func|named
FunctionTransformer.inverse_transform|stated||inverse_func|named
QuantileTransformer.transform|stated||output_distribution,subsample,#quantiles_|placed
QuantileTransformer.inverse_transform|stated||output_distribution,subsample,#quantiles_|unplaced
QuantileTransformer.fit_transform|stated||output_distribution,subsample,n_quantiles|ranked
KBinsDiscretizer.inverse_transform|fitted||n_bins,encode,strategy,quantile_method,subsample|edges
TargetEncoder.transform|fitted||categories,smooth,target_type|encoded
DummyRegressor.predict|fitted||strategy,quantile|dummy
DummyClassifier.predict_proba,DummyClassifier.predict_log_proba|fitted||strategy|dummy
"""


struct TransformerRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 3 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return TRANSFORMER_LINES

    @staticmethod
    def map_rule(call: RuleCall, mut r: RuleBuild, columns: List[String], x: Int, state: Int, n: Int, d: Int,
                 c: Int) raises -> Bool:
        if columns[1] == "curve":
            return curve_rule(call, r, x, state, columns[4], d, c)
        if columns[1] == "polynomial":
            return polynomial_rule(call, r, x, state, d, c)
        return columns[1] == "splines" and splines_rule(call, r, x, state, n, d, c)

    @staticmethod
    def through() -> String:
        return String("QuantileTransformer.transform and inverse_transform (in the fit's X, not subsampled), ") + (
            "KBinsDiscretizer.inverse_transform (encode='ordinal', in the fit's X), TargetEncoder.transform (in a continuous y), "
            "DummyRegressor.predict (in y and sample_weight) and DummyClassifier.predict_proba (strategy='prior', in sample_weight): "
            "fit any other on detached tensors")

    @staticmethod
    def reads_any_fit(word: String) -> Bool:
        return fitted_table_words(word) or word == "placed" or word == "unplaced"

    @staticmethod
    def state_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
        if quantile_map_words(word):
            return quantile_map_reads(call, word, names, dims)
        return True if fitted_table_words(word) else transformer_reads(call, word, names, dims)

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        if fitted_table_words(word):
            return fitted_table_state(call, s, word)
        if quantile_map_words(word):
            return quantile_map_state(call, s, word)
        return transformer_state(call, s, word)


def rule_rows_transformers(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the preprocessing and selection classes to one question of the rule door (module note)."""
    return member_rows_of[TransformerRules](operation, ask, made)
