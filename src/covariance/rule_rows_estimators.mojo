# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE STATISTICS UNIT'S CLASSES (lane w1110e; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_estimators(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the methods |
the form | the fitted attribute | the parameters | the link).

  covariance_, get_precision, precision_   of EmpiricalCovariance, ShrunkCovariance, LedoitWolf and OAS THROUGH THE FIT, in the rows
                                they were fitted on: covariance/rules_covariance.mojo's formula (statements covariance, precision)
  geostat/rules_variogram.mojo  VariogramModel.variogram and .covariance (form `variogram`)
  causal/rules_effects.mojo     the learners' effects of linear models (statement effects)
  mixedmodels/rules_mean.mojo   MixedLM.predict (statement mean)
  the others                    the forms every family has: lines alone

WHICH UNIT COMPILES IT: `stats`, which holds the member families COVARIANCE, GEOSTAT, CAUSAL, MIXEDMODELS and BAYES; the single library
calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import MEMBER_FIRST, MEMBER_FIT_ROWS, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade
from causal.rules_effects import effects_reads, effects_state
from covariance.rules_covariance import tables_shrunk
from geostat.rules_variogram import variogram_rule
from mixedmodels.rules_mean import mean_reads, mean_state

comptime ESTIMATOR_LINES: StaticString = """
EmpiricalCovariance.mahalanobis,ShrunkCovariance.mahalanobis,LedoitWolf.mahalanobis,OAS.mahalanobis,GraphicalLasso.mahalanobis,GraphicalLassoCV.mahalanobis|quadratic|location_||1
EmpiricalCovariance.score,ShrunkCovariance.score,LedoitWolf.score,OAS.score,GraphicalLasso.score,GraphicalLassoCV.score|score|mahalanobis||gaussian
EmpiricalCovariance.error_norm,ShrunkCovariance.error_norm,LedoitWolf.error_norm,OAS.error_norm,GraphicalLasso.error_norm,GraphicalLassoCV.error_norm|distance|||
EmpiricalCovariance.covariance_,LedoitWolf.covariance_,OAS.covariance_|stated||assume_centered|covariance
EmpiricalCovariance.get_precision,EmpiricalCovariance.precision_,LedoitWolf.get_precision,LedoitWolf.precision_,OAS.get_precision,OAS.precision_|stated||assume_centered|precision
ShrunkCovariance.covariance_|stated||assume_centered,shrinkage|covariance
ShrunkCovariance.get_precision,ShrunkCovariance.precision_|stated||assume_centered,shrinkage|precision
VariogramModel.variogram,VariogramModel.covariance|variogram||model,nu,psill,range,nugget,#variogram_model_parameters_|
LogisticRegressionPropensityModel.predict|linear|coef_|clip_bounds|sigmoid
DRLearner.effect,DRLearner.ate|stated||featurizer,#categories_,#coef_|effects
SLearner.effect,SLearner.predict,SLearner.ate,TLearner.effect,TLearner.predict,TLearner.ate,XLearner.effect,XLearner.predict,XLearner.ate|stated||#categories_,#models_coef_|effects
MixedLM.predict|stated|||mean
"""


#: the causal estimates that are made of their models' answers, or of the outcomes (autograd/member_compose.mojo THE LINE)
comptime ESTIMATES: StaticString = """
IPWEstimator|weights_|weighted|estimate_ate|
NearestNeighborMatch|match|paired|estimate_att|
SLearner|models_|effects|effect,predict,ate|beside
TLearner|models_|effects|effect,predict,ate|each
XLearner|models_|effects|effect,predict,ate|crossed
DRLearner|models_final_|effects|effect,ate|final
"""


def _shrinkage_of(name: String) -> String:
    """How the class shrinks: covariance/rules_covariance.mojo `tables_shrunk`'s word."""
    if name.startswith("LedoitWolf."):
        return String("ledoit_wolf")
    if name.startswith("OAS."):
        return String("oas")
    return String("given") if name.startswith("ShrunkCovariance.") else String("none")


struct EstimatorRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 10 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return ESTIMATOR_LINES

    @staticmethod
    def composed() -> StaticString:
        return ESTIMATES

    @staticmethod
    def through() -> String:
        return String("covariance_, get_precision and precision_ of EmpiricalCovariance, ShrunkCovariance, LedoitWolf and OAS, fitted ") + (
            "by fit(X): fit any other on detached tensors. Of settings given as tensors it serves an unfitted VariogramModel's "
            "psill, range and nugget: detach any other")

    @staticmethod
    def owns(form: String) -> Bool:
        return form == "variogram"  # (h of any shape, and the settings that are tensors: lane w1097)

    @staticmethod
    def whole(call: RuleCall, mut r: RuleBuild, columns: List[String]) raises -> Bool:
        return variogram_rule(call, r)

    @staticmethod
    def reads_fit(word: String) -> Bool:
        return word == "covariance" or word == "precision"

    @staticmethod
    def state_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
        if word == "effects":
            return effects_reads(call, names, dims)
        return mean_reads(call, names, dims) if word == "mean" else True

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        if word == "mean":
            return mean_state(call, s)
        var x = s.arg(String("X") if word == "effects" else String(MEMBER_FIT_ROWS))
        if x < 0 or s.p.rank(x) != 2:
            return -1
        if word == "effects":
            return effects_state(call, s, x)
        if call.out_shape.ndim != 2:
            return -1
        var made = tables_shrunk(call, s, x, _shrinkage_of(call.name), call.real("shrinkage", 0.1), 0)
        if made < 0 or word == "covariance":
            return made
        return s.call(String("linalg.inv"), [String("a")], [made], s.p.dims(made))


def rule_rows_estimators(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the statistics unit's classes to one question of the rule door (module note)."""
    return member_rows_of[EstimatorRules](operation, ask, made)
