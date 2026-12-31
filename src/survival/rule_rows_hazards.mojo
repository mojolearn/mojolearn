# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE SURVIVAL FITTERS AND OF ComBat (lane w1110e; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_hazards(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the methods |
the form | the fitted attribute | the parameters | the link).

  survival/rules_hazards.mojo   the curves and expectations (statements proportional, accelerated)
  combat/rules_sites.mojo       ComBat.transform (statement harmonized)
  survival/rules_times.mojo     the Kaplan-Meier and Aalen-Johansen curves in the weights of their fit (statement curve)

WHICH UNIT COMPILES IT: `survival`, which holds the member families SURVIVAL, SURVX and BIOMED; the single library calls it from
autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade
from combat.rules_sites import sites_reads, sites_state
from survival.rules_causes import causes_reads, causes_state, causes_words  # lane w1268
from survival.rules_hazards import hazards_reads, hazards_state
from survival.rules_times import curves_reads, curves_state, curves_words

comptime HAZARD_LINES: StaticString = """
CoxPHFitter.predict_log_partial_hazard|matrix|||identity
CoxPHFitter.predict_partial_hazard|matrix|predict_log_partial_hazard||exp
CoxPHFitter.predict_cumulative_hazard,CoxPHFitter.predict_survival_function,FineGrayFitter.predict_cumulative_incidence|stated||#params_|proportional
CoxPHFitter.predict_expectation|stated||#params_,#timeline_|proportional
CauseSpecificCoxFitter.predict_cumulative_incidence|stated||#causes_,#baseline_timeline_|causes
CoxTimeVaryingFitter.predict_log_partial_hazard|matrix|||identity
CoxTimeVaryingFitter.predict_partial_hazard|matrix|predict_log_partial_hazard||exp
WeibullAFTFitter.predict_survival_function,WeibullAFTFitter.predict_cumulative_hazard,WeibullAFTFitter.predict_percentile,WeibullAFTFitter.predict_median,WeibullAFTFitter.predict_expectation|stated||fit_intercept,#params_|accelerated
ExponentialAFTFitter.predict_survival_function,ExponentialAFTFitter.predict_cumulative_hazard,ExponentialAFTFitter.predict_percentile,ExponentialAFTFitter.predict_median,ExponentialAFTFitter.predict_expectation|stated||fit_intercept,#params_|accelerated
LogNormalAFTFitter.predict_survival_function,LogNormalAFTFitter.predict_cumulative_hazard,LogNormalAFTFitter.predict_percentile,LogNormalAFTFitter.predict_median,LogNormalAFTFitter.predict_expectation|stated||fit_intercept,#params_|accelerated
LogLogisticAFTFitter.predict_survival_function,LogLogisticAFTFitter.predict_cumulative_hazard,LogLogisticAFTFitter.predict_percentile,LogLogisticAFTFitter.predict_median,LogLogisticAFTFitter.predict_expectation|stated||fit_intercept,#params_|accelerated
ComBat.transform|stated||batch_col,categorical_cols,continuous_cols,ref_batch,#batches_|harmonized
KaplanMeierFitter.predict,KaplanMeierFitter.survival_function_at_times,KaplanMeierFitter.cumulative_density_at_times,KaplanMeierFitter.survival_function_,KaplanMeierFitter.cumulative_density_|fitted|||curve
AalenJohansenFitter.predict,AalenJohansenFitter.cumulative_density_at_times,AalenJohansenFitter.cumulative_density_|fitted|||curve
"""


struct HazardRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 7 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return HAZARD_LINES

    @staticmethod
    def words(name: String) raises -> String:
        return curves_words(name) + causes_words(name)

    @staticmethod
    def reads_named_fit(word: String) -> Bool:
        return word == "curve"

    @staticmethod
    def state_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
        if word == "curve":
            return curves_reads(call, names, dims)
        if word == "causes":
            return causes_reads(call, names, dims)
        return sites_reads(call, names, dims) if word == "harmonized" else hazards_reads(call, word, names, dims)

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        if word == "curve":
            return curves_state(call, s)
        var x = s.arg(String("X"))
        if x < 0:
            return -1
        if word == "causes":
            return causes_state(call, s, x)
        return sites_state(call, s, x) if word == "harmonized" else hazards_state(call, s, word, x)


def rule_rows_hazards(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the survival fitters' classes and of ComBat to one question of the rule door (module note)."""
    return member_rows_of[HazardRules](operation, ask, made)
